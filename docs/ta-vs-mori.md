# ThunderAgent vs. MORI

MORI: *"Idleness is Relative: Exploiting Tool-Call Idle Windows for Offloading in
Agentic Systems with MORI"* — [arXiv:2606.00866](https://arxiv.org/abs/2606.00866)
(May 2026). Implemented on top of ThunderAgent (+3,300 LoC in the router) and
SGLang v0.5.10's HiCache (+500 LoC). No public code release as of Aug 2026.

## ThunderAgent algorithm (this repo)

- **Unit**: a *program* — all requests sharing a `program_id` — with phase
  REASONING (request on GPU) / ACTING (tool call, no request in flight),
  flipped at request boundaries.
- **Tick** (every Δt, default 5 s): demand = Σ reasoning tokens
  + w·Σ acting tokens + per-program buffer, compared against the backend's
  KV pool size — exactly the paper's Eqs. 6–7, which subtract nothing. (A
  `shared_tokens` prefix-dedup credit that this repo's `main` used to
  subtract was a repo invention, not a paper mechanism, and is removed —
  see Status.)
- **Over capacity → pause**: victims are ACTING programs first, then
  REASONING; within each, **smallest context first** (minimizes Σc²
  recompute cost). REASONING victims are only *marked* and pause at their
  next request boundary. Pausing = holding the program's next HTTP request
  in the router; KV is never touched — the engine's own LRU evicts it while
  the program stays quiet.
- **Under capacity → resume** from a global queue: this repo promotes in a
  strict order pending-REASONING > new, smallest context first within each
  group, and never resumes idle paused-ACTING programs (promotion is
  request-ready-only). That is a deliberate deviation: the paper's restore
  score S_restore = 1/c + I(τ=R) (Eq. 10) yields exactly **two** classes —
  τ=R above τ=A, size-ranked within — so a small new program legitimately
  outranks a large returning one there, and paused-ACTING programs are
  ranked (low), not excluded. Placement goes to the node with the most
  available capacity (App. A.3; §4.3.2 states the same rule loosely).
  Capacity is estimated optimistically by decaying each acting program's
  tokens: weight = 2^(−t/halflife), halflife defaulting to one tick (the
  paper's f(t)=2^-t leaves t's units open — Thm. F.1 admits seconds or
  ticks). Exponential is the only memoryless form (Thm. F.1); the decay
  affects *when* pressure registers, never *which* victim is chosen. One
  more deviation: the paper applies the decayed check to **both** Pause and
  Restore (§4.3.1); this repo decays only the resume estimate — the pause
  check stays undecayed, which pauses earlier (more conservative).
- **Memory model is binary**: a program's KV is either on the GPU (counted)
  or discarded (full re-prefill on resume). Any offloading layer (LMCache,
  HiCache) runs underneath, uncoordinated.
- **Lifecycle**: explicit `POST /programs/release`; this repo adds an idle
  lease (auto-release after `--program-lease-seconds`) and error-path
  finalization.

## MORI algorithm

- Same program abstraction, plus a **windowed idleness score**
  ι = T_acting / (T_acting + T_reasoning) over the program's **last k = 5
  steps** (scheduler-imposed queueing excluded). ι≈0 = busy phase (bursts of
  sub-second tool calls), ι≈1 = idle phase (one long call: tests, human
  input, sub-agents). No decay function and no duration prediction — a
  running long tool call raises ι by itself as its elapsed time grows.
- **Three tiers**: per-replica GPU queue (KV in HBM) and CPU queue (KV
  offloaded to DRAM, requests gated until promotion), plus **one global
  waiting queue** shared across replicas (KV discarded; MORI §4.1).
  **Admission control on both memory tiers** — DRAM is bounded too, so
  offloaded programs cannot thrash each other.
- **Sticky rebalancing** each tick: demote only on a capacity violation —
  ACTING before REASONING, **highest ι first**, with *lazy demotion* for
  reasoning victims (finish the current step, move at the boundary);
  promote when space opens — CPU-resident ready programs > returning
  waiting-queue programs > new arrivals (smallest first), **lowest ι
  first**.
- **Engine coupling** (+500 LoC in SGLang HiCache): the router stamps
  busy/idle/inactive labels onto each program's radix-tree KV blocks; the
  engine evicts label-priority-first with LRU as tie-break, order reversed
  per tier (HBM retains busy-labeled blocks, DRAM retains idle-labeled),
  and labels also prioritize batch admission.
- **Multi-replica**: offloaded KV lives in one node's DRAM, so promotions
  preserve replica affinity (0.3–2.9% of programs switch replicas vs.
  14–15% for ThunderAgent at 20 programs per replica; 2.0% vs. 7.6% at 80 —
  §6.2.2).
- **Sub-agents**: each gets its own `program_id`; the parent's wait is one
  long tool call that raises the parent's ι. Parallel tool calls are
  treated as a **single gap of the maximum duration** (§3.1).
- **Lifecycle**: nothing explicit needed — a dead program's ι → 1 and it
  sinks to DRAM, then out.

## Differences at a glance

|                    | ThunderAgent                          | MORI                                      |
| ------------------ | ------------------------------------- | ----------------------------------------- |
| Decides            | *who* may run (admission control)     | who runs **and where each KV cache lives** |
| Memory tiers       | GPU or discarded                      | GPU / CPU DRAM / discarded, both bounded  |
| Eviction key       | phase, then smallest context          | phase, then highest idleness              |
| Tool-time signal   | exponential decay of counted weight   | ranked idleness ratio over last 5 steps   |
| Engine changes     | none (plain OpenAI-compatible proxy)  | +500 LoC typed-label eviction in HiCache  |
| Dead programs      | decay + lease / explicit release      | ι → 1, sinks out naturally                |
| Headline result    | 1.5–3.6× over vLLM/Continuum          | +20–71% throughput, −18–43% TTFT over ThunderAgent+uncoordinated offloading at 80 concurrent programs **per DP replica** (replayed Claude Code traces on SWE-bench Pro) |

## Hybrid and fairness modes in this repo

`mori_serve.py --use-acting-token-decay` is a hybrid, not a third paper
algorithm. ThunderAgent's decay supplies an optimistic resume-capacity
ledger; MORI's idleness chooses resume order, pause victims, and swaps; the
modeled CPU tier still supplies affinity and priority. A request may therefore
enter on decayed capacity and then cause raw overflow that is repaired with
MORI victim ordering. The same tool gap makes a context both cheap in the TA
ledger and highly idle to MORI, so this combination can be more aggressive
than either policy alone.

`--ready-fairness-halflife H` is independent of that choice. It adds a
request-ready service clock to either TA or MORI: every H seconds of router
wait halves admission cost, while tool time earns no priority.
`--ready-reservation-after T` independently controls when an unplaceable
request may pin one feasible backend, prevent later arrivals from refilling
it, and progressively drain safe ACTING state against non-decayed capacity.
Before T, fairness only reorders the normal TA/MORI placement path. T defaults
to H for backward compatibility; zero disables exclusive reservation while
retaining aging. Existing REASONING work is never preempted, and unrelated
replicas remain usable. These are repo extensions for tail latency, not part
of either paper, and they do not promise a fixed wait bound.

`--ready-output-reserve-tokens R` is an optional safety companion for
long-context runs. It reserves R additional KV tokens for every live or
backend-bound pending request, including concurrent siblings, and makes an
existing resident return through the normal token-capacity queue when that
headroom does not fit. It is not a request-count cap: the admitted count rises
or falls with actual context sizes. While siblings overlap under one
`program_id`, their full prompt estimates are also summed conservatively;
request-scoped cleanup removes a cancelled sibling's exact contribution.
This avoids treating independent primary/subagent conversations as one max-sized
KV blob, at the cost of deliberately ignoring any prefix sharing during the
overlap. `0` preserves the previous accounting;
for DeepSWE C48, `4096` is the initial value to test (the earlier runs had
roughly 2.7--3.5K completion-token p95).

## Status in this repo

**Implemented (router-side MORI):** each program tracks its last 5 steps as
(reasoning s, tool-call s) pairs — scheduler-imposed waits (resume queue,
weight-sync barrier holds) excluded from both sides: a tool call ends when
its next request *arrives*, reasoning starts when the request proceeds —
ongoing interval included, window held at k = 5 (an ongoing reasoning
interval displaces the oldest completed step) — and scores idleness ι. With `--victim-policy
idleness` (default in `mori_serve.py`, which also defaults acting-token decay
off, since MORI promotes on actual capacity), pause evicts the most idle
program first and resume brings the least idle back first, size as tie-break.
Dead programs drift to ι ≈ 1 and sink, complementing the idle lease. Lazy
demotion already existed as `marked_for_pause`; demotion is sticky (only on
a capacity violation). ι is exposed per program in `GET /programs`.

The paused pool is **tiered**: a demoted program enters its origin backend's
**CPU tier** only if the modeled DRAM budget still has room, else it is
discarded to the **waiting tier** — MORI §4.3.1's admission rule ("to the
CPU queue if CPU capacity permits, or to the Waiting queue otherwise"),
whose consequence is that the overflow never displaces a CPU resident. The
budget is `--cpu-cache-tokens`, in logical
tokens — convert the backend's node-wide LMCache bytes using the **aggregate**
physical bytes per logical token across every TP worker that stores a KV shard
(see the CLI help); `0` (default) models no offloading layer at all, so
every demotion is discarded and nothing is presumed CPU-resident without
evidence. Prefix-dedup credit is held to the same evidence standard and
**fails it**, so it is disabled: the engine's `cached_tokens` attests that a
prompt deduplicated against *something* cached at that instant (another
tracked program, a released program's leftover blocks, external LMCache) —
not that a currently counted resident still owns the prefix — so
subtracting it over-admits; and the usage gauge cannot be used either
(tracked-minus-resident cannot distinguish sharing from not-yet-prefilled
lag). Each program's first-request `cached_tokens` is recorded purely as a
diagnostic; sound credit needs engine-side attribution. Promotion is
**request-ready-only** (only programs with a pending request; idle paused
programs return when their next request queues or are lease-collected),
ordered **CPU-resident > returning waiting > new** with ι order inside each
group. Placement follows §4.3.1's affinity rule: a CPU-tier candidate lands
**only on its origin** — directly or by an origin-local swap — and if the
origin cannot be made to fit this tick, it **stays in the CPU queue**
(failing to promote is not evidence the DRAM copy was evicted) and retries
next tick. MORI itself is inconsistent on CPU-tier persistence: §4.3.1's
text defines no CPU→Waiting demotion, but Fig. 6's *caption* names one —
this repo follows the section text. Residency is destroyed only
by release or by the origin leaving the configuration, which reclassifies
the entry to the waiting tier; waiting and new programs are selected in ι
order within the capacity budget and the selected set is packed
largest-first onto the backend with the most available capacity — §4.3.1's
BFD for waiting-queue promotions, "selecting the replica with the most
available capacity first". The packing is planned against shadow
capacities and trimmed lowest-priority-first until it fully packs before
anything is committed, so packing order never trades a higher-ranked
candidate for lower-ranked ones. A ready program
still unplaced after packing (fragmented or passed over by the budget) can
**swap**, in ι order: ACTING residents strictly more idle than it are
demoted, most idle first, until it fits. The swap is a **repo addition** —
MORI §4.3.1 defines only demote-on-overflow and promote-on-space, no
displacement primitive — kept in the paper's spirit by the ι-eligibility
rule and made thrash-free by the strict inequality; replicas are tried most-available
first so the swap lands where it evicts the least, and the candidate
leaves the pool first so its own CPU reservation never counts against its
swap victim's admission.

**Known divergences (router side):** exact residency needs the engine
coupling below — DRAM admission is modeled, not enforced against LMCache's
real occupancy, and LMCache's own CPU cache would admit-new/evict-old (LRU)
where the model refuses overflow instead of displacing residents. The
`shared_tokens` dedup credit that `main` subtracted is removed entirely
(capacity counts every program's tokens in full — conservative, and what
the paper's Eqs. 6–7 actually specify): router-side data cannot attribute
a cache hit to a currently counted resident, so any nonzero credit can
over-admit; introducing one soundly needs engine-side contributor
attribution. Pause never touches KV here (the engine's own LRU evicts
quiet programs' blocks), where the paper's Pause "releases its KV cache
for preemption" (§4.3.1). The paper-shaped swap exists under
`--victim-policy idleness`; the optional fairness overlay adds a separate
time-based escape to either policy. Selection also skips a candidate that exceeds the *current*
free aggregate without reserving for it, so under sustained small arrivals
a large returner can wait until the timeout below — work-conservation
chosen over strict priority. And the 30-minute queue-wait timeout still
force-registers a starved request regardless of capacity — a deliberate
liveness escape hatch that violates MORI's hard GPU admission; it is also
what guarantees liveness for a CPU-queue entry whose origin never frees up
(or stays unhealthy forever).

**Future TODO (engine coupling):** MORI's other half — typed busy/idle labels
on KV blocks steering engine eviction and DRAM retention — requires engine
support. vLLM has none yet (open RFCs vllm-project/vllm#37003, #48501), so it
is out of scope while this deployment is vLLM+LMCache; note that vLLM+LMCache
under our router is *analogous to* MORI's "TA+Offloading" baseline — the
paper's TA+O uses SGLang HiCache as the offloading backend, not LMCache
(§6.1), so numbers do not transfer directly. When SGLang is
adopted: SGLang ≥0.5.11 ships `--radix-eviction-policy priority`
(request-supplied priority, settable via the `x-override-priority` header
since v0.5.16, steers both HBM eviction and DRAM retention with LRU
tie-break) and v0.5.17 adds a session-aware radix cache — mapping ι to that
priority header would approximate MORI's engine half with zero engine
patches. Remaining gaps there: no reversed per-tier ordering (MORI retains
*idle* blocks in DRAM preferentially) and priorities are only raised at
insert, never re-stamped on phase change.

## Notes

- MORI has **no public code** (checked Aug 2026: paper, authors' GitHub,
  ThunderAgent org, SGLang PRs); adopting its ideas means reimplementing.
- Relevant to the planned heterogeneous (B200 + MI300X) deployment: MORI
  §7.2 sketches routing the **lowest-ι (busiest) programs to the fastest
  replica** and higher-ι programs to slower ones — described but explicitly
  left unimplemented in the paper.
- Sub-agents should use their **own `program_id`**: `program_id` never
  reaches the engine (prefix-cache matching is content-based), so sharing the
  parent's ID buys no KV reuse — it only merges two programs with different
  phases into one accounting blob, which blurs the idleness signal.
- SGLang, however, already ships adjacent primitives:
  `--radix-eviction-policy priority` (v0.5.11+; a request-supplied
  `priority` — settable via the `x-override-priority` header since v0.5.16 —
  steers both HBM eviction and DRAM retention, with LRU tie-break) and a
  session-aware radix cache (v0.5.17, soft-protects a session's blocks on
  device and host). Gaps vs. MORI: no reversed per-tier ordering (MORI keeps
  *idle* blocks in DRAM preferentially), and priorities are only ever raised
  at insert, never re-stamped when a program changes phase. A router that
  maps idleness to that priority header would approximate MORI's engine
  coupling on SGLang with zero engine patches.
