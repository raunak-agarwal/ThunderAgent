# Deployment Canary

Runbook for canarying the `program-lifecycle` router on the production GLM/vLLM
endpoint. It covers the changes shipped in review rounds 15–20: token-true
streaming accounting, retired capacity reservations, plan-then-commit packing,
weight-sync barrier semantics, client usage stripping, the single metrics
scraper, the unconditional in-flight phase barrier, and admission-wait
disconnect detection. Run it for a few days of representative agentic load before calling
the rollout done. `$ROUTER` below is the router's base URL.

## Continuous signals

Poll these on whatever cadence your monitoring uses (the router's own
`/metrics` is cheap — it reads tracked state, it does not scrape backends).

| Signal | Where | Healthy | Investigate when |
|---|---|---|---|
| `capacity_overflow` | `/metrics` → per backend | `0`; brief blips at admission edges are fine | `> 0` for more than ~2 scheduler intervals: token tracking is under-counting (estimator drift, an unaccounted stream, or the engine restarted with a smaller KV pool) |
| `retired_program_tokens` / `retired_program_count` | `/metrics` → per backend | Nonzero only while a released program's request is still decoding; drains to `0/0` when it finishes | Stuck nonzero after generations end: a finalization path leaked — find the release in the log and check whether its request ever finalized |
| `requests_in_flight` | `/health` | Tracks concurrent load; returns to `0` when traffic stops | A floor that drifts upward under zero traffic: leaked finalization (this counter also gates weight-sync quiescence, so a leak blocks syncs) |
| `paused_count`, `per_backend.*.paused` | `/health` | Transient under bursts | Monotonic growth under steady load: capacity mis-sized or admission too tight — check queue-wait log lines and `capacity_overflow` |
| Router vs engine occupancy | `/metrics`: `active_program_tokens + retired_program_tokens` vs `metrics.kv_cache_usage_perc × cache_config.total_tokens_capacity` | Router ≥ engine most of the time (the router counts every program in full, no dedup credit — conservative by design) | Engine substantially **above** router while `capacity_overflow` is 0: under-counting, treat as a bug. Router far above engine for long stretches is a throughput cost, not a correctness bug — worth noting, not paging |
| `avg_prefill_s`, `avg_decode_s` | `/profiles` | Nonzero, plausible for the model | Zeros on streaming programs: the provider changed its stream shape (this fired once when GLM's `reasoning` delta field wasn't recognized — the predicate is now name-agnostic, but a wholly new shape would surface here first) |

## Log watch

Router log, expected frequencies:

| Line | Expectation |
|---|---|
| `ERROR` / traceback | None. Any occurrence is a bug report. |
| `lease expired, releasing` | Normal for clients that never call `/programs/release`. A spike means clients stopped releasing or the lease is too short for real tool/human waits. |
| `disconnected during admission; abandoning request` | Normal in proportion to client-side timeouts: the route's own disconnect watcher fires it whenever a client vanishes while parked (queue or barrier) — the ASGI stack never cancels pre-response handlers, so this watcher is the only thing standing between a vanished client and a zombie waiter that later burns a full generation. A spike means clients are timing out while queued: look at queue-wait times and `paused_count`. |
| `disconnected at weight-sync barrier; releasing` / `disconnected; releasing` (queued) | Follows the line above when the abandoned waiter was the program's last — the release half of the same event. |
| `Swapped out idle program` | Occasional under the idleness policy = MORI displacement working. Every tick = thrash; look at the ι distribution in `/programs`. |
| `Scheduler paused/marked N programs` | Bursts under pressure are normal; sustained repetition means capacity is chronically over-committed. |
| 30-minute queue-wait force-register | Should be ~never. Any occurrence means a program starved for half an hour — look at what was hogging its placement domain. |

## Suggested alerts

- `capacity_overflow > 0` sustained for 2+ scheduler intervals — page.
- `retired_program_count > 0` for longer than 10 minutes — page (a decode
  that long is possible but worth eyes).
- `requests_in_flight > 0` for 10+ minutes with no client traffic — page.
- Router log `ERROR` count > 0 — ticket.
- `paused_count` growing monotonically for 15 minutes under steady load — ticket.

## One-time spot checks at canary start

Each of these was live-verified during review; re-run them once against the
production deployment.

**Opted-out client sees no usage; router still accounts exactly.**

```bash
curl -sN $ROUTER/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "<model>", "messages": [{"role": "user", "content": "hi"}],
  "stream": true, "max_tokens": 200, "program_id": "canary-optout",
  "stream_options": {"include_usage": false}}' | grep -c '"usage"'
# expect: 0
curl -s $ROUTER/programs   # canary-optout total_tokens == prompt + completion, exactly
```

**Default stream carries continuous usage** (the internal token-true signal):

```bash
curl -sN $ROUTER/v1/chat/completions ... '"stream": true' ... | grep -c '"usage":{'
# expect: roughly one per frame
```

**Mid-flight release reserves, then drains.** Start a long stream, POST
`/programs/release` for it mid-generation, watch `/metrics`:
`retired_program_tokens` holds (and grows with the stream), then drops to 0
when the generation completes.

**Weight sync is idleness-neutral and drains.** Note a busy program's
`idleness` in `/programs`; `POST /weight_sync/begin`; send it another request
(it parks); after ~2s check `idleness` again — it must not jump toward 1;
`POST /weight_sync/end`; the parked request completes. For quiescence, re-POST
`begin` until `requests_in_flight` is 0 (also visible read-only in `/health`).

**Pre-response disconnect leaves no zombie.** `POST /weight_sync/begin`; open
a raw connection, send a completion for a fresh `program_id`, and hard-close
the socket ~2s later (while it is parked at the barrier — e.g. Python:
`socket` + `SO_LINGER 0` for an RST). Within a second the log must show
`disconnected during admission; abandoning request` and the program must be
gone from `/programs`. Then `POST /weight_sync/end` and confirm the backend
log shows **no** completion request for it — before this fix the orphan ran a
full generation for a client that was long gone.

## LMCache-stack validation (2026-08-19, single B200)

Run once against the production vLLM+LMCache stack (800 GiB DRAM L1, 5 TB
SSD L2), in addition to the LMCache-less spot checks above:

- **Offload premise**: a 57k-token prefill cold = 2.74s; same prompt after
  `POST /reset_prefix_cache` (HBM wiped) = 0.43s — LMCache-warm, confirmed
  by `lmcache_mp_lookup_hit_tokens_total` advancing by exactly the prompt
  length. Pause→evict→resume-warm holds.
- **Bytes/token measured**: 50,784 B/token **per TP worker** for
  GLM-5.2-NVFP4 FP8 (LMCache memory delta over a known prefill). TP=8 stores
  about 406,272 B per logical token across the full node, so the node-wide
  800 GiB tier holds ≈2.11M logical tokens; use
  `--cpu-cache-tokens 2000000` to leave margin. The earlier 16.9M conversion
  omitted the TP factor.
- **CPU-tier machinery** (shrunk believed capacity, idleness policy):
  demotion within budget landed `tier=cpu`, budget overflow landed
  `tier=waiting`, budget freed on resume re-admitted the next demotion, and
  the cpu-tier program's resume after an HBM wipe prefilled ~65k tokens
  LMCache-warm (~0.5s; its 1.1s e2e included 0.6s of deliberate
  strict-inequality swap wait).
- **Pressure smoke, branch vs `main`** (40 programs × ~65k tokens × 3
  steps ≈ 1.27× KV oversubscription, identical driver): wall clock and
  step p50s within noise of each other (132s wall both), branch step-2 tail
  max 6.3s vs `main`'s 73.6s straggler, and — the point of the branch —
  `capacity_overflow` stayed **0 in every sample** on the branch while
  `main` ran up to **49,915 tokens over** in 21 of ~65 samples. `main`'s
  `shared_tokens` credit never engaged in this short run (engine usage
  never dropped below counted), so the credit-removal performance question
  is still only answerable by the full C48 DeepSWE replay below.

## Rollback

The router is soft-state. Rolling back is: restart on the previous commit, or
point clients at the engine directly. Program tracking rebuilds on demand — the
cost of a restart is one re-prefill per program (the engine-side prefix cache
is untouched). There is nothing to migrate and no state to preserve.

## Phase 2 — first multi-replica bring-up

The single-backend deployment exercises **none** of the cross-replica code
(most-available placement, plan-then-commit packing, swap displacement). It is
covered by deterministic unit tests but has never run live. When the second site
(MI300X) joins, treat bring-up as its own canary:

- [ ] `/metrics` shows each backend's real `cache_config` — the two sites have
  different KV pool sizes, and every capacity decision keys off these numbers.
- [ ] New programs land on the most-available replica (start from idle: the
  first arrivals should spread, not stack).
- [ ] Under queue pressure, no program sits paused while every replica shows
  enough `remaining` capacity for it — that would be a packing-plan bug.
- [ ] Watch `capacity_overflow` per backend separately.
- [ ] Idleness policy: `Swapped out idle program` lines name the replica that
  evicts the least, not always the first-configured one.
- [ ] Replay the concurrency workload from the single-site validation and
  compare TTFT/queue-wait against the B200-only baseline.
- [ ] If LMCache CPU offload runs on either site, set `--cpu-cache-tokens`
  per the conversion in [Configuration](Configuration.md) — it is tokens, not
  GiB, and the right value differs per site.

## Known residuals (documented, accepted)

| Boundary | Status |
|---|---|
| Engine-side MORI (typed KV labels) | Not implemented; vLLM has no support. This deployment is analogous to MORI's "TA+Offloading" baseline (the paper's TA+O uses SGLang HiCache, not LMCache). See [ta-vs-mori](../docs/ta-vs-mori.md). |
| Same-`program_id` parallel fan-out | Accepted capacity **undercount**: the router tracks the largest branch, not prefix + all suffixes. The phase transition is safe (ACTING only after the last request; never a decay/pause victim while decoding), but the reservation itself under-counts — sub-agents should use their own `program_id`. |
| Non-streaming generations | No mid-flight growth signal: the reservation holds at the admission estimate until completion, so a small prompt with a large `max_tokens` under-counts live KV during decode. Accepted because the production client streams; `capacity_overflow` is the watch signal if non-streaming traffic grows. |
| Client sends explicit `continuous_usage_stats: false` | Honored (some engines reject the option); mid-stream accounting for that stream falls to an event-count lower bound, final totals stay exact. |
| Promotion under tight capacity | A candidate larger than the current free aggregate is skipped without a reservation, so sustained small arrivals can leapfrog a large returner until the 30-minute timeout (work-conservation over strict priority — documented in [Scheduler](Scheduler.md)). |
| Two concurrent *new* requests sharing a `program_id`, both parked at the sync barrier | Can race into a 503 on wake (Step 3 with no backend assigned); a client retry recovers. |
| Packing planner | Heuristic: never trades a higher-priority candidate for lower ones, but can miss exotic packings. |
| 30-minute queue-wait force-register | Deliberate liveness escape hatch; violates MORI's hard admission by design, and registers regardless of capacity. |
| Weight-sync watchdog contract | The 300s auto-exit starts at `/weight_sync/begin` — i.e. drain **plus** update must fit inside it; re-POSTing `begin` to poll quiescence does not renew it, and there is no controller ownership token, so a watchdog expiry (or another controller's `/end`) reopens admission mid-update. Acceptable for a single trusted controller on an isolated control plane; a controller-supplied generation/lease is the Phase-2 fix if syncs ever exceed the budget or a second controller appears. |
| Acting-token decay half-life | `thunderagent-serve` now pins `--acting-token-halflife 1.0`, reproducing `main`'s hardcoded `2^(-t)` curve exactly (production parity). The paper-tick reading (one scheduler interval — 5s counts 50% instead of ~3.1%) admits more aggressively and stays opt-in until the C48 replay A/Bs it. |
