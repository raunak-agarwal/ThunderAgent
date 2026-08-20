# Scheduler

The scheduler is the core of ThunderAgent's program-aware capacity management. It runs in **TR mode** (`--router tr`) and is responsible for balancing KV-cache usage across backends by pausing and resuming agentic programs.

## Program Lifecycle

Each program (identified by `program_id`) transitions through these states:

```
                  ┌────────────┐
    new request   │            │   last request completed
   ─────────────► │  REASONING │ ─────────────────────►  ACTING
                  │  (on GPU)  │                        (off GPU,
                  │            │                     executing tool)
                  └─────┬──────┘                          │
                        │                                 │
                        │  capacity overflow              │  next request
                        │  (mark for pause)               │  arrives
                        ▼                                 ▼
                  ┌────────────┐                    ┌────────────┐
                  │   MARKED   │──── becomes ──────►│   PAUSED   │
                  │ FOR PAUSE  │     ACTING         │ (in queue) │
                  └────────────┘                    └─────┬──────┘
                                                          │
                                                          │  scheduler resumes
                                                          ▼
                                                    ┌────────────┐
                                                    │  REASONING │
                                                    │  (resumed) │
                                                    └────────────┘
```

### Status vs State

- **ProgramStatus** describes what the program is currently doing:
  - `REASONING` -- On GPU, running inference in the backend
  - `ACTING` -- Off GPU, executing a tool or waiting for the next request

  The REASONING→ACTING transition waits for the program's **last**
  concurrent request: while any request is in flight (parallel calls
  sharing a `program_id`), the program stays REASONING and is never a
  decay or pause candidate — a premature flip would free capacity whose KV
  is physically live. This is unconditional (the former
  `--in-flight-tracking` flag is a deprecated no-op).

- **ProgramState** describes the lifecycle:
  - `ACTIVE` -- Running normally on an assigned backend
  - `PAUSED` -- Waiting in the global paused queue for the scheduler to resume it
  - `TERMINATED` -- Released and cleaned up

## Capacity Model

The scheduler tracks KV-cache capacity per backend:

```
capacity_used = reasoning_tokens + (acting_token_weight * acting_tokens) + buffer
```

Where:
- **reasoning_tokens**: Sum of `total_tokens` across all `REASONING` programs on the backend
- **acting_tokens**: Sum of `total_tokens` across all `ACTING` programs on the backend
- **acting_token_weight**: Configurable weight (default 1.0) for acting programs. Lower values assume acting programs' KV cache will be evicted before they return.
- **base buffer**: `BUFFER_PER_PROGRAM (100)` tokens reserved per active program
- **optional output reserve**: `--ready-output-reserve-tokens R` per live or backend-bound pending request (zero by default)

There is deliberately **no prefix-dedup credit** in the formula — a prefix shared by two programs is counted twice (conservative). The engine's `cached_tokens` attests that dedup happened at one instant, against *whatever* was cached at that moment: another tracked program's KV, a released program's leftover blocks, or an external store (LMCache). It does not prove a currently counted resident still owns the prefix, so subtracting it over-admits — release the source and the recipient's credit keeps "freeing" capacity nobody else is counting; migrate the recipient and the credit follows it to a replica that never held the prefix. (Nor can sharing be inferred from the usage gauge: tracked-minus-resident cannot distinguish deduplication from not-yet-prefilled lag.) Sound credit needs engine-side contributor/refcount attribution; until then, each program's first-request `cached_tokens` is recorded per program (`shared_prefix_tokens`) purely as a diagnostic.

Releasing a program whose request is still in flight leaves a **retired reservation** on its backend: release cannot cancel the backend-side request, so its KV is physically live until it finishes. The reservation (the program's tokens plus its buffer, non-decaying) counts in every capacity formula and is dropped when the last in-flight request finalizes — without it, the release would free fictional capacity and the scheduler could resume queued work into KV the released request still occupies. A released **streaming** request that keeps decoding grows the reservation through its progress callbacks — the release-time snapshot is not assumed sufficient (a non-streaming request has no mid-flight growth signal, for released and live programs alike; its totals land at completion). Exposed in `/metrics` as `retired_program_tokens` / `retired_program_count`.

A backend is **over capacity** when `capacity_used > total_tokens_capacity`.

## Scheduler Loops

Scheduling runs as **two independent tasks**, so urgent placement and slow maintenance can never starve each other:

```
_maintenance_loop():                      # fixed cadence: --scheduler-interval (default 5s)
  1. Fetch fresh metrics (health signal + diagnostics only; capacity comes
     from the cache config and program tracking, never from the usage gauge.
     Works with --metrics off too: the fetch then uses a temporary HTTP
     client, so dead replicas still lose healthy=True)
  2. Release programs whose idle lease expired (_release_expired_programs)
  3. kick_scheduler()

_scheduler_loop():                        # event-driven: waits for kicks
  a. Resume waiting programs (_greedy_resume)     ┐
  b. Pause on capacity overflow (_pause_until_safe) ┘ = _reconcile()
```

The scheduler task wakes whenever scheduling-relevant state changes: a request-ready program is **enqueued**, a program is **released**, a **step completes** (the authoritative usage may correct the estimate downward, and a marked program pauses), a program is **paused/demoted** (a pass that frees capacity kicks its own follow-up, so reconcile iterates to a fixed point — work skipped earlier in the pass is placed by the next one), **weight sync exits** (re-issuing any kick consumed-but-skipped during the sync), and after **every maintenance round** (so placement also runs at least once per interval, on fresh health).

`_reconcile` does **no network I/O** — placement uses tracked state and cached health, so one slow replica's metrics scrape (10s timeout) never delays placement anywhere; symmetrically, the maintenance cadence is a plain sleep that kick traffic cannot reset, so metrics refresh and lease GC run on schedule even under sustained completions. Kicks coalesce into a single event: a quiet system costs no extra passes, and a kick landing mid-pass triggers exactly one follow-up.

### Weight-Sync Barrier

A weight sync (`POST /weight_sync/begin` … `/weight_sync/end`, watchdog-bounded) **closes admission**: no *new* data-plane request may reach a backend while it is active. It does **not** drain — requests already in flight when the sync begins continue to completion. `/weight_sync/begin` reports `requests_in_flight` — a router-global counter that keeps counting a request even after its program is released mid-flight, so it reaches zero only when the backends are actually quiet — and is idempotent, so a caller that needs full backend quiescence stops issuing requests and re-POSTs `begin` until the count reaches zero before touching weights. The count commits atomically with the admission decision (`admit_request`): a request that has passed the barrier is already counted, so `begin` can never report quiescence for a request that then reaches a backend.

Admission is closed at three points: new requests wait at the entry gate of `update_program_before_request` — counted as waiters, with `last_activity` refreshed on arrival, so the idle lease never collects a program whose request is parked at the barrier; arrival also closes the previous step's tool interval and flips the program to REASONING *before* the hold, so barrier time contaminates neither side of the idleness signal and a parked program is never pause/swap-victim fodder for a scheduler pass racing the sync exit (ACTING victim selection additionally excludes any program with live waiters or in-flight requests, as defense in depth); a client that disconnects while parked is handled like the queued-path disconnect — the last waiter with no in-flight sibling releases the program, since nothing was proxied and no finalization path would ever restore the full-weight REASONING reservation it left behind. Detection does not rely on the ASGI server cancelling the handler (Uvicorn never cancels a handler that has not started its response): the route races every admission wait against an `http.disconnect` watcher and cancels the wait itself, so a vanished client cannot leave a zombie waiter that is later resumed into a full generation for nobody; a **resumed waiter re-awaits the sync barrier after its resume** — the resume decision may have been signaled immediately before the sync began, and the entry gate was passed long ago (the waiter stays registered while held, so the idle lease cannot reap it; an explicit release is still caught by the identity check afterwards); and `_greedy_resume` rechecks the sync flag under its lock, aborting rather than signaling waiters into the sync window. Both barrier waits are **generation-safe loops**, not one-shot waits: `Event.set()` completes a pending wait irrevocably, so a waiter woken by sync A's exit re-checks and holds again if sync B began before it ran. Both sync exit paths kick the scheduler, so nothing held at the barrier waits past the sync itself.

### Pause Logic (`_pause_until_safe`)

When a backend exceeds capacity, programs are paused in priority order:

1. **ACTING programs** -- These are off-GPU and can be paused immediately. Victim selection excludes programs with live waiters or in-flight requests, and `_pause_program` itself refuses such a program as a final guard — pausing it would unregister tokens whose KV is physically live.
2. **REASONING programs** -- These are on-GPU; they are *marked* for pause and will be paused when they transition to ACTING (i.e. when their **last** in-flight request finishes — the mark and its pledge survive intermediate sibling completions)

Within each group, ordering follows `--victim-policy`:

- `size` (default): smallest tokens first, minimizing recompute cost
- `idleness`: most idle first (MORI-style, see below), smallest tokens as tie-break

Marking a REASONING program pledges a snapshot of its tokens to `future_paused_tokens` (the snapshot is what gets subtracted back when the mark clears, even if the program's total has since changed), and the pause loop's overflow test credits that projection plus the per-program buffer each victim will free — so one victim whose release covers the overflow is enough, instead of marking every REASONING program on the backend.

### Paused-Pool Tiers (MORI-style)

Every paused-pool entry carries a tier, mirroring where its KV plausibly lives:

- **`cpu`** -- demoted from a backend within the modeled DRAM budget; its KV plausibly still sits in that node's DRAM (LMCache). Keeps origin affinity and top promotion priority.
- **`waiting`** -- discarded: new programs that were never admitted, plus demotions denied CPU admission. No affinity (the KV is gone), full re-prefill on resume.

`--cpu-cache-tokens` bounds the modeled per-backend DRAM, **in logical tokens**. Convert the full backend's node-wide LMCache capacity, including every TP worker that stores a KV shard:

```
tokens ≈ node_GiB × 2³⁰ / aggregate_bytes_per_logical_token
aggregate_bytes_per_logical_token = bytes_per_token_per_worker × storage_workers
```

The formula needs the model's *true* KV layout — **verify empirically** instead of trusting config.json: prefill one prompt of known token count on an empty cache and measure the memory delta on every storing worker. On the production GLM-5.2-NVFP4 FP8-KV stack, the measured **≈50,784 B/token was per TP worker**. With TP=8, one logical token occupies about 406,272 bytes across the node, so the full-node 800 GiB DRAM tier holds **≈2.11M logical tokens**. Use `--cpu-cache-tokens 2000000` to leave margin. The previous 16.9M recommendation omitted the TP factor and over-modeled CPU residency by 8×.

Admission follows MORI §4.3.1's rule — a demotion goes "to the CPU queue if CPU capacity permits, or to the Waiting queue otherwise" — so a demoted program enters the CPU tier **only if it fits**; the consequence is that overflow never displaces a CPU resident. (LMCache's own CPU cache would admit-new/evict-old; the model refuses the newcomer instead and keeps affinity promises already made to residents -- exact residency needs the engine coupling.) `0` (default) models **no offloading layer**: every demotion is discarded, so nothing is presumed CPU-resident without evidence and resume placement stays cross-replica most-available.

### Resume Logic (`_greedy_resume`)

Only **request-ready** programs are resumed — programs with a pending request (status REASONING, set before queueing). A scheduler-paused ACTING program has no request to serve; promoting it would place idle KV straight back under the raw-capacity demotion pass (resume/pause churn every tick). It comes back when its next request arrives, or the idle lease collects it.

Without the optional fairness overlay, candidates use this priority:

1. **CPU-tier request-ready** -- KV still warm on the origin node
2. **Waiting-tier request-ready** -- returning discarded programs
3. **New programs** (step = 1)

Placement follows MORI §4.3.1 — **CPU promotions preserve replica affinity**: a CPU-tier candidate is placed *only* on its origin backend, directly or by an origin-local swap. If the origin cannot be made to fit this tick, the candidate simply **stays in the CPU queue** — failure to promote is not evidence the DRAM copy was evicted, so tier, affinity, and top priority are all kept and the promotion retries next tick. (MORI is internally inconsistent on CPU-tier persistence: §4.3.1's text defines no CPU→Waiting demotion while Fig. 6's caption names one; this repo follows the section text.) (a permanently full origin is eventually escaped by the 30-minute queue-wait timeout). CPU residency is destroyed only by release, or by the origin leaving the configuration — then the DRAM copy is unreachable and the candidate is reclassified to the waiting tier; an unhealthy origin is treated as a transient metrics blip and never destroys residency.

Waiting-tier and new candidates place cross-replica onto the backend with the **most available capacity** — the papers' rule (ThunderAgent App. A.3 routes a resuming program "to the node with the most available capacity", with §4.3.2 stating the same policy loosely; MORI §4.3.1 promotes "selecting the replica with the most available capacity first"), which load-balances across replicas where a tightest-fit rule would concentrate work on the busiest one — then (idleness policy) a swap on any backend. The strict returning-before-new *group* ordering is this repo's choice (MORI-flavored): the ThunderAgent paper's restore score S_restore = 1/c + I(τ=R) (Eq. 10) yields two classes ranked purely by size within each, under which a small new program legitimately outranks a large returner. Under the **`size` policy**, *selection* and *packing* are separate phases. Selection ranks by the paper's 1/c within each group: smallest context first, admitted while the cumulative requirement fits the aggregate remaining capacity — one 1,000-token backend with candidates needing [500, 500, 800] admits both 500s, never the 800 a largest-first walk would take. Budget consumed by a **selected** higher-priority candidate is reserved for it even if fragmentation defeats its placement this tick, but a candidate that does not fit the *current* free aggregate at all is skipped **without** being charged (as is one larger than every replica's total capacity, which can never fit) — a deliberate work-conservation choice: reserving the whole shortfall would idle the fleet behind one large returner. The cost is that under sustained small arrivals a too-large-for-now candidate can be leapfrogged repeatedly; the 30-minute queue-wait timeout is its liveness escape (see below), and it force-registers regardless of capacity. The selected set is then *packed* largest-first — placing in priority order strands large candidates behind fragmentation the small ones cause (two 1,000-token replicas and a selected set needing [200, 300, 700, 800] place only three that way; largest-first onto the most-available replica packs all four). Packing is **planned before it is committed**: the plan is built against shadow capacities, and if the full selected set does not pack, the lowest-priority candidate is trimmed and the plan rebuilt — greedy commit-as-you-pack could not roll back, so it could resume every lower-priority program while stranding the highest-priority one (three 1,000-token replicas and requirements [200, 300, 400, 500, 600, 900] pack fully as [900][600+400][500+300+200], but greedy most-available placement dead-ends with 100 free everywhere and the highest-priority 200 still queued, unswappable because the just-resumed programs are REASONING). The planner is a heuristic, not a bin-packing solver — it can miss exotic packings, but it never trades a higher-ranked candidate for lower-ranked ones. The **`idleness` policy** runs the same three phases with ι as the selection priority (least idle first) — MORI §4.3.1 specifies BFD for waiting-queue promotions too — followed by a **swap fallback** in ι order over everything still unplaced (plan-trimmed and budget-passed-over alike): direct placement is retried, then displacement of strictly-more-idle ACTING residents, trying the most-available replica first so the swap lands where it evicts the least.

**Fast admission (between ticks):** a new program is admitted directly to a backend only if no queued *request-ready* program has a placement claim on it, using the same placement domain the scheduler uses (work conservation — the fast path and the tick must agree on feasibility). A CPU-tier entry claims only its origin: it may legitimately wait there for many ticks and must not tax unrelated new sessions a scheduler tick of TTFT when another replica has room. A waiting-tier or new ready entry places most-free, so it claims every backend. Parked ACTING entries (no pending request) claim nothing. When the gate does hold an arrival — e.g. behind a waiting-tier candidate that currently fits nowhere — enqueueing it **wakes the scheduler immediately**, and the ordered pass arbitrates: the elder is considered first and skipped only if presently unplaceable, then the newcomer is placed. The gate therefore costs one pass, never the tick interval, and never changes the outcome the tick would have produced.

**Swap (demote-to-fit):** under the `idleness` policy, a request-ready candidate that fits nowhere may displace ACTING residents that are *strictly more idle* than itself (most idle first; residents with a request in flight are never victims). Without this, an exactly-full backend never frees itself for ready work — demotion alone only triggers on overflow. Strictness makes the ordinary MORI swap thrash-free: the displaced program is paused-ACTING, hence not request-ready, so it cannot turn around and displace its displacer. CPU-tier candidates swap only on their origin (affinity); waiting/new candidates may swap anywhere. The candidate leaves the paused pool before victims are admitted, so its own CPU reservation never counts against the DRAM budget its swap victim is judged by. Under the `size` policy, ordinary swaps remain disabled and acting-token decay is the paper's mechanism. The optional fairness overlay below adds a separate, time-based escape for either policy.

### Ready-Wait Fairness

`--ready-fairness-halflife H` is an optional service-aging overlay for both
ThunderAgent and MORI-style scheduling. It is off by default. It uses a
second clock that starts only when the next request is ready but blocked at
the router; tool execution earns no service priority. A weight-sync hold does
count, because the request has already arrived.

The existing policy becomes a cost. CPU, waiting, and new tiers use factors
1, 2, and 4. Within each tier, TA uses the request's token requirement;
MORI uses the bounded factor `1 + idleness`. The scheduler compares:

```
effective_cost = base_cost * 2^(-ready_wait / H)   # lower runs first
```

Thus every H seconds halves a request's cost. One half-life crosses one tier
boundary; within TA, a request ten times larger needs about `log2(10) = 3.32`
additional half-lives to overcome the size preference. Within MORI, one
half-life can overcome the complete idleness range. The meaning of H does not
change with queue length, and equal waits preserve the original policy.
Directly placeable winners are still batch-packed largest-first across
replicas. If a higher-ranked request needs a swap, that swap is attempted
before lower-ranked direct work.

`--ready-reservation-after T` sets the separate threshold for exclusive tail
rescue. Before T, fairness changes ordering only: candidates continue through
the normal decay-aware TA or MORI placement path. At T, an unplaceable request
may pin one feasible backend as a capacity reservation. Later arrivals cannot
refill that backend; current REASONING work finishes normally, and each
resulting safe ACTING resident is drained using the configured victim order
until the owner fits the non-decayed scheduler ledger. Other replicas remain
work-conserving. In-flight work is never preempted. A same-program arrival held
behind the reservation can be moved back to the normal queue once its current
in-flight sibling finishes. T defaults to H to preserve the original fairness
behavior; `T=0` disables this rescue without disabling continuous aging.

This is aging plus progressive drain, not a hard deadline. An owner still
waits for non-preemptible generations to finish, and a request larger than a
whole replica never reserves it. Monitor `ready_wait_s` in `GET /programs` and
`capacity_reservation` in `GET /health`; the existing 30-minute force-resume
remains the final liveness escape. `H=0` bypasses the overlay entirely.

### Acting Token Decay

When `--use-acting-token-decay` is enabled, the resume logic uses an optimistic capacity estimate:

```
decayed_tokens = acting_tokens * 2^(-t / halflife)
```

Where `t` is seconds since the program entered ACTING state and the half-life defaults to one scheduler tick (`--acting-token-halflife`). Programs that have been acting longer are assumed more likely to have their KV cache evicted, freeing capacity for resumed programs. Two notes against the paper: its `f(t) = 2^-t` leaves `t`'s units open (Thm. F.1 admits wall-clock seconds or monitor ticks — the per-tick default here is one admissible reading; `--acting-token-halflife 1.0` gives the per-second one), and the paper applies the decayed check to **both** Pause and Restore (§4.3.1) while this repo decays only the resume estimate — the pause-side overflow check stays undecayed, which pauses earlier under pressure (more conservative).

## Idleness Metric (`--victim-policy idleness`)

MORI-style scheduling ([arXiv:2606.00866](https://arxiv.org/abs/2606.00866), router-side half; see `docs/ta-vs-mori.md`). Each program tracks its last 5 completed steps as (reasoning seconds, tool-call seconds) pairs, excluding scheduler-imposed waits — resume-queue time and weight-sync barrier holds count toward neither side: a step's tool call ends when its next request *arrives*, and reasoning starts when the request actually proceeds (a 2s barrier otherwise read as tool time, inflating ι 0.018 → 0.876 live and leaving the program falsely idle for several windows) — and scores

```
idleness = acting_time / (reasoning_time + acting_time)    # 0 = busy, 1 = idle
```

including the ongoing interval, so a long-running tool call raises the score as it runs and abandoned programs drift toward 1. The window stays k = 5 steps wide: an ongoing reasoning interval displaces the oldest completed step rather than extending the window. Under pressure the most idle program is paused first (instead of the smallest); on resume the least idle comes back first. Exposed per program as `idleness` in `GET /programs`. Launch with `mori_serve.py` (which also defaults acting-token decay off — MORI promotes on actual capacity), or pass `--victim-policy idleness` to any launcher.

## Idle Lease

Programs with no request, response, or streaming activity for `--program-lease-seconds` are auto-released each tick. The default is `0` (disabled): programs persist until released, so a legitimate long tool or human wait is never deleted. `thunderagent_serve.py` opts in at 1800s because its clients never call `/programs/release`. Exemption is keyed on a live client coroutine — a request in flight, a waiter blocked on resume, or a request parked at the weight-sync entry barrier (also counted as a waiter) — so a slow non-streaming generation is never reaped mid-request and a sync hold never 503s an active client, while a dead program the scheduler demoted to the paused pool (which has a `waiting_event` but no waiters) remains collectable. A returning client transparently recreates its program at the cost of one re-prefill. In `--router default` mode (no scheduler tick) a dedicated GC loop runs the lease on the same interval.

## Token Estimation

ThunderAgent estimates token counts from payload character length using a global `char_to_token_ratio`:

- Initial value: 5.0 (1 token per 5 characters)
- Updated after each request with momentum: `ratio = 0.2 * sample + 0.8 * old_ratio`
- Used for capacity checks before the backend returns actual token counts

When a response arrives, the backend-reported usage is authoritative and replaces the estimate (in both directions) — unless sibling requests of the same program are still live (in flight or queued), in which case the reservation only grows, folding in the largest actual usage across concurrent branches once the last one finishes.

During a **streaming** generation the reservation grows mid-flight: the proxy requests `stream_options.continuous_usage_stats` and follows the engine's **cumulative `completion_tokens`**, reporting progress every 20 tokens. One SSE event is *not* one token — speculative or batched decoding packs several tokens per chunk (the deployed GLM endpoint averages 3–4), so event counting would underestimate live KV growth by that factor and delay overload detection on long generations. When the backend sends no per-chunk usage, the fallback counts token-bearing events only (a lower bound; role-only and usage-only chunks never count — and "token-bearing" is any truthy delta field other than `role`, since providers disagree on names: vLLM reasoning models emit `reasoning_content`, GLM emits `reasoning`, OpenAI adds `refusal`). Either way the final usage replaces, not adds to, whatever progress reported. Both signals are load-bearing for capacity — event counting is *not* safe mid-flight accounting (a decoding stream under-counted several-fold looks small enough to admit more work into KV it already occupies) — so a client's `stream_options.include_usage: false` changes only the wire, never the accounting: `include_usage` is forced on upstream and `continuous_usage_stats` still defaults on, and every usage the engine sends is stripped from the forwarded stream instead — the usage-only final frame is dropped whole, and regular frames are re-serialized without their `usage` property (deltas untouched). The only coarse path left is a client *explicitly* sending `continuous_usage_stats: false`, which stays honored because some engines reject the option; mid-flight progress then falls back to the event-count lower bound and the forced final usage corrects the totals at completion.

A **non-streaming** generation has no mid-flight growth signal at all: its reservation stays at the admission estimate (plus the per-program buffer) until `usage` lands at completion, so a small prompt with a large `max_tokens` under-counts live KV for the whole decode. The production client streams, which is why this is an accepted boundary rather than a blocker — watch `capacity_overflow` in the canary if non-streaming traffic grows (same signal class as estimator drift).

**Same-ID fan-out caveat**: concurrent branches sharing one `program_id` physically occupy prefix + suffix₁ + suffix₂ in the KV cache, while the router tracks only the largest branch (a sum would double-count the shared prefix, and the router cannot decompose the two without tokenizing). The phase transition is safe — the program stays REASONING until its last request finishes, unconditionally — but this accounting undercount remains, so subagents should use their **own `program_id`** (see `docs/ta-vs-mori.md`; MORI §3.1 similarly collapses parallel tool calls into a single gap of the maximum duration).

## Pause/Resume Coordination

When a program is paused:
1. It is unregistered from its backend
2. Added to the `global_waiting_queue` with metadata (`PausedInfo`)
3. An `asyncio.Event` is created; the request coroutine waits on it
4. When the scheduler resumes the program, it registers it with a target backend and sets the event

Timeout: If a program waits for more than 30 minutes, it is force-resumed to the least-loaded backend.

## Default Mode

When `--router default` is used, no scheduling occurs:
- New programs are assigned to the least-loaded backend (by program count)
- No capacity checks, no pause/resume
- Suitable for simple setups where capacity management is not needed
