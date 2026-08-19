# Deployment Canary

Runbook for canarying the `program-lifecycle` router on the production GLM/vLLM
endpoint. It covers the changes shipped in review rounds 15–19: token-true
streaming accounting, retired capacity reservations, plan-then-commit packing,
weight-sync barrier semantics, client usage stripping, and the single metrics
scraper. Run it for a few days of representative agentic load before calling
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
| `disconnected at weight-sync barrier; releasing` | ≈0 on the current stack (starlette 1.6 / uvicorn 0.52 do not cancel pre-response handlers on client disconnect). If these appear after a dependency upgrade, disconnect-cancellation semantics changed — the defensive path is working as designed, but re-run the weight-sync spot check below. |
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

## Rollback

The router is soft-state. Rolling back is: restart on the previous commit, or
point clients at the engine directly. Program tracking rebuilds on demand — the
cost of a restart is one re-prefill per program (the engine-side prefix cache
is untouched). There is nothing to migrate and no state to preserve.

## Phase 2 — first multi-replica bring-up

The single-backend deployment exercises **none** of the cross-replica code
(most-available placement, plan-then-commit packing, swap displacement). It is
unit-tested and randomized-tested but has never run live. When the second site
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
| Engine-side MORI (typed KV labels) | Not implemented; vLLM has no support. This deployment is exactly MORI's "TA+Offloading" baseline. See [ta-vs-mori](../docs/ta-vs-mori.md). |
| Same-`program_id` parallel fan-out | Conservative accounting (largest branch, not sum of suffixes). Sub-agents should use their own `program_id`. |
| Client sends explicit `continuous_usage_stats: false` | Honored (some engines reject the option); mid-stream accounting for that stream falls to an event-count lower bound, final totals stay exact. |
| Barrier-cancel release | Defensive on the current stack (no pre-response cancellation on disconnect); load-bearing under shutdown mid-sync or after ASGI stack upgrades. |
| Packing planner | Heuristic: never trades a higher-priority candidate for lower ones, but can miss exotic packings. |
| 30-minute queue-wait force-register | Deliberate liveness escape hatch; violates MORI's hard admission by design. |
