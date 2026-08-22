# Memory-Claim Handover

*2026-08-21. State of the `memory-claim` branch, evidence from the first real run,
and the precise design for the next iteration (changes B, C1, C2, C3).*

---

## 1. Goal

ThunderAgent sits between coding agents and vLLM and decides which agent
conversation ("program") gets GPU KV memory. The **growing memory claim** gives
the longest-waiting request-ready program a growing reservation of real free KV
on one backend so large programs stop starving behind small ones.

**The bar the user set: TTFT p50 AND p95 AND p99 must all beat the
`program-lifecycle` baseline (v2).** The current claim implementation fixes
p99/max spectacularly but regresses p50 (see §4). Changes B/C1/C2/C3 (§5) are
the plan to win all three.

## 2. Branch state

- Branch **`memory-claim`** (off `program-lifecycle`), pushed to
  `origin/memory-claim`, head `50b32d7`, 8 commits.
- **169/169 tests green** (`.venv/bin/python -m pytest tests/ -q`), suite was
  green after every commit.
- Three independent audit cycles converged: cycle 1 found 2 criticals + 2
  others (fixed, pinned in `tests/test_memory_claim_regressions.py`); cycle 2
  (mutation-validated fuzzer, ~30k events) found 1 (fixed, pinned); cycle 3:
  zero defects, "ship-with-notes". `halflife=0` verified **byte-identical** to
  `program-lifecycle` by full state-trace diff.
- Two live smokes against the real GLM backend passed (basic serving; claim
  engagement with pinned 30k capacity — protected curve matched formula to 3
  decimals, owner admitted at 7.4s, smalls flowed above the floor).
- Readiness report artifact:
  https://claude.ai/code/artifact/ccf4c5b1-4c8b-467f-896b-602922307127

### Flags — SUPERSEDED by §7c-final (2026-08-22). Current surface:
- `--memory-claim` float, default 5.0. **Master switch AND activation
  threshold: 0 disables the whole feature (the byte-identity kill
  switch), W > 0 = claim starts after W seconds of waiting.**
- `--memory-claim-halflife` float, default 5.0. Fence shape: > 0 growing
  (ceil closes at ~halflife*log2(need)); **0 = instant full-size fence,
  NOT off.** max-wait/demotion/max-frac are gone (§7c); the internal
  floor cap CLAIM_FLOOR_MAX_FRAC was removed entirely 2026-08-22 (dead
  code: the fence caps at need and the unplaceable-owner guard rejects
  need > capacity).
- `--memory-claim-victim-grace` float, default 0. Unchanged semantics;
  _pause_until_safe now also PREFERS aged victims (see §7c-final).
- `--queue-wait-fallback` float, default 0 (launch 45). See §7c-final.
- `--measured-kv-admission` float in [0,1], default 0 = off (launch
  0.85, commit 872fe5c, see §7d). Engine-truth admission: max() with the
  ledger reading; fence applied by callers on top; owner fast path gains
  the measured door; overbooking guard defers to a fresh scrape.
The historical description below reflects the pre-§7c surface:
- (old) `--memory-claim-halflife` 0 was the kill switch.
- (old) `--memory-claim-max-wait` snapped protected to need.

## 3. Code map (`ThunderAgent/scheduler/router.py` unless noted)

**Wait clock** — `Program.wait_starts` dict (token -> time.time()),
`oldest_wait_start()`, `wait_seconds()` in `ThunderAgent/program/state.py`.
`update_program_before_request` is a thin wrapper owning one wait token per
request; `_admission_flow` (the old body) calls `_claim_wait_begin` at the
weight-sync barrier and both resume-queue wait points; the wrapper's
`_claim_wait_end` removes exactly that token on every exit. Barrier time counts;
tool time never; cancellation removes only its own timestamp.

**Claim engine** (the "Growing Memory Claim" section, ~line 1200-1470):
- `MemoryClaim` dataclass + `ClaimSnapshot` NamedTuple (top of file).
- `memory_claim_enabled` property = scheduling_enabled and halflife > 0.
- `_protected_tokens(need, w)` = ceil(need x (1 - 2^(-w/halflife))), clamped to
  need, exactly need at w >= max_wait; need = total_tokens + BUFFER_PER_PROGRAM
  (=100, from `backend/state.py`).
- `_claim_eligible(state)` — **REASONING + non-empty wait_starts + state ==
  PAUSED**. The PAUSED requirement was added by audit cycle 1: a merely
  barrier-parked or just-admitted program must never own a claim (it demoted
  residents to protect memory the owner already held). Change B slots in here.
- `_claim_snapshot(now)` — pure read; None if claim stale, owner ineligible,
  or need > target total capacity (unplaceable guard).
- `_update_claim(now)` — called from `_reconcile` only (existing direct
  `_greedy_resume` callers stay claim-less). Ends stale claims, re-targets only
  on unhealthy/removed target, starts a claim for the longest-waiting eligible
  program *that fits some backend* (unplaceable candidates are skipped for the
  next-longest — mirrors `_select_within_capacity`'s "never charged" rule),
  logs 25/50/75/100% crossings once each.
- `_choose_claim_backend(state, need)` — CPU-tier origin if plausible, else
  most REAL free; only backends with total capacity >= need qualify.
- `_end_claim(satisfied, ...)` — counters + log + kick. Prompt hooks:
  `_resume_program` (satisfied), `release_program`, `_claim_wait_end` (with a
  registry-identity check so a stale released-and-recreated waiter can't end
  the successor's claim).
- `_claim_enforce_headroom()` — called from `_reconcile` before
  `_greedy_resume`: while real free < protected, pause ACTING victims (no
  in_flight, no waiters — never a generating request) in victim-policy order.
  **C1 replaces this loop's policy.**

**Enforcement** — `_placement_capacity(backend, program_id)` is the single
choke point: no claim or other backend -> `_resume_capacity` (unchanged); owner
on target -> `remaining_capacity()` (REAL, never decayed); non-owner on target
-> min(decayed, real - protected). Integrated into `_choose_replica`,
`_plan_packing` shadows, `_select_within_capacity` budget, `_demote_to_fit`
(reclaim units candidate-aware: counted weight off-target; tool_coefficient x
tokens for owner; min(counted, real) for non-owners — soundness via
min(A+x,B+y) >= min(A,B)+min(x,y)), and the direct-admission floor in
`_select_backend_for_new_program`. Owner fast path at the top of
`_greedy_resume` (inside the lock): admit owner the moment target
`remaining_capacity() >= need`.

**Observability** — `/health` (app.py): claim_active, claim_program_id,
claim_wait_s, claim_protected_tokens, claim_need_tokens, claim_backend,
claims_started, claims_satisfied, claims_active_seconds
(`get_memory_claim_stats()`).

**Tests** — `tests/test_memory_claim_clock.py` (7), `_enforcement.py` (6),
`_lifecycle.py` (4, incl. end-to-end churn), `_regressions.py` (5 audit pins).
Conventions: no pytest-asyncio (`run(asyncio.run)` pattern), `make_router` from
conftest, simulate long waits by aging `state.wait_starts` values, never real
sleeps. **Trap learned:** tests that hand-construct claims must give the owner
PAUSED state + a queue entry, and queued test programs need the backend
actually full (or an oversized payload) or they get admitted directly.

## 4. Run evidence — why B/C1/C2/C3

Three comparable DeepSWE C48 runs in `/data/models/users/agarwal/harbor-test/results/`:

| full runs | orig `nvfp4-c48-kv-offload-thunder__2026-08-16` (main) | v2 `nvfp4-c48-thunder-v2__2026-08-20` (program-lifecycle) |
|---|---|---|
| TTFT p50/p95/p99/max | 0.62 / 8.35 / 219 / **1802s** | 2.50 / 23.7 / 299 / **1792s** |
| requests > 60s | 279 (2.1%) | 485 (3.4%) |
| vLLM preemptions | **369** | 0 |
| goodput / agg tok/s | 0.869 / 1396 | 0.733 / 1119 |

Read: main over-admitted (preemption storms bought low p50, horrific tail); v2
fixed accounting but greedy small-first still starves larges (both hit the
1800s forced-resume timeout).

**Claim run** `nvfp4-c48-thunder-memory-claim__2026-08-21__19-04-30` — killed
at ~45 min (no `analysis/` folder; use `proxy.jsonl`: filter `status==200 and
stream_done and ttft_ms is not None`; the `ok` field is null in live jsonl).
Same-22-minute-window comparison:

| first 22 min | orig | v2 | claim (H=5/60) |
|---|---|---|---|
| p50 | 0.50 | 0.70 | **5.75** |
| p95 | 5.7 | 13.9 | 22.0 |
| p99 | 189 | 293 | **29.9** |
| max | 1400 | 875 | **33.2** |
| >60s | 63 | 83 | **0** |

10-min trend p50: 1.45 -> 13.9 -> 15.6 (worsening, NOT warmup). `/health`
live: claims active **94% of wall time**, ~1.1 claims/s, 1821/1822 satisfied,
protected curve verified in production (91.0% at w=17.4s = formula exactly).
Engine side: 0 waiting queue, KV ~80%, 15 running, TPOT p95 69ms, no
preemptions, in-window throughput ~1966 tok/s (higher than both baselines).

**Diagnosis:** tail is annihilated (33s worst vs 14-23 minutes), but a claim
exists continuously, so admission degenerates into a serial oldest-first queue
and the floor's demotions kick tool-callers off constantly (38/57 programs
paused), forcing nearly every turn through a ~15s claim turn. The tax on the
healthy ~97% pays for insurance only ~3% ever needed. Cycle-3 sims confirmed
retuning halflife/max-wait alone cannot fix this (hl=15 / mw=180 measured ~
identical under saturation; hl=3 is the wrong direction — smaller H = faster
floor = MORE median tax).

## 5. The next iteration: B, C1, C2, C3

User's direction: implement all four. B and C1 are the levers; C2 is
insurance; C3 is a garnish. **This deliberately relaxes the original spec's
"no ordering-policy changes" non-goal (C3) and extends the claim lifecycle
(B) — sanctioned by the user on 2026-08-21.** Keep `--memory-claim-halflife 0`
byte-identical, and make every new knob's default preserve current branch
behavior so the 169 tests stay green unmodified.

### B — activation threshold (primary) — DONE (2026-08-21, commits 3783887 + 053eec4)
New flag `--memory-claim-min-wait W` (float s, default 0.0 = today). A claim
may only exist while its owner's wait >= W. Below W the scheduler is exactly
v2 greedy (no floor, no demotion, no fast path). `protected(w)` stays on FULL
w — at activation the floor jumps to the curve value (e.g. W=10, H=5 -> 75%);
that's intended: the program genuinely starved, carve fast. Validated finite,
>= 0. Prior on value: **8-10s**; sweep {5, 8, 10, 15} in the calibrated
replay before choosing.

**Implementation deviates from the original "single gate in _claim_eligible"
design — deliberately.** The first attempt (3783887) put the wait check
inside `_claim_eligible`, which made claim EXISTENCE clock-dependent; an
adversarial audit found (and deterministically reproduced) two
`_claim_snapshot` reads in one decision disagreeing — `_demote_to_fit`'s
reclaim units at the pass-level `now` saw no claim while
`_placement_capacity`'s fresh `time.time()` enforced the floor, reopening
demote-without-placing. The fix (053eec4): `_claim_eligible` is state-only
again; min-wait is enforced at the claim's TRANSITIONS — start
(`_update_claim` selects only candidates with wait >= W), the
`_claim_wait_end` hook (a cancellation leaving only survivors younger than W
— the one event that shortens a wait — ends the claim on the spot), and a
reconcile-granularity backstop in `_update_claim`'s continuation. Pinned in
`tests/test_memory_claim_min_wait.py` (6 tests incl. the mixed-clock audit
pin); suite 175 green; halflife=0 trace re-verified byte-identical; fuzz
seeds clean. Same lesson applies to C1: never let claim existence or
enforcement branch on a fresh clock read that a pass-level `now` elsewhere
in the same decision would answer differently.

### C1 — demote-to-admit (replaces demote-toward-floor) — DONE (266dbfd + 440b501)
Implemented as designed below (`_claim_demote_to_admit`, flag
`--memory-claim-demotion {floor,admit}` default floor). Audit round on the
delta: one minor finding, fixed in 440b501 — the float reclaim preflight
could overestimate the backend's single aggregate int() truncation by 1
token at exact rounding boundaries (demote-without-admit); a 1-token margin
(provably sufficient: int(S) − int(S − cΣT) >= cΣT − 1) closes it, pinned in
tests. `_demote_to_fit` has the same pre-existing boundary on the base
branch — deliberately untouched (halflife=0 byte-identity).
Rewrite `_claim_enforce_headroom`: never demote to merely maintain the floor.
Compute the victim list in victim-policy order; each ACTING victim's real
reclaim = `tool_coefficient x total_tokens + BUFFER_PER_PROGRAM`. Demote a
prefix of victims **only if** current real free + their summed reclaim >=
owner's full `need` — then demote exactly that prefix so the owner fast path
admits in the same pass; otherwise demote nobody and rely on natural
completions. Every eviction buys an admission; no evicted program re-queues
for nothing (the requeue feedback loop is a large chunk of the convoy).
Passive floor enforcement on non-owner admissions (`_placement_capacity`) is
UNCHANGED. Preserve: never touch in_flight/waiters/REASONING; `_pause_program`
unchanged. Suggest a flag `--memory-claim-demotion {floor,admit}` defaulting
to `floor` (current) so tests stay green and A/B is possible; flip the launcher
to `admit` for the run.

### C2 — floor cap — DONE (ae3832e; user chose 0.75 for the run, default 1.0)
New flag `--memory-claim-max-frac F` (float, default 1.0 = uncapped). Clamp in
`_claim_snapshot`: `protected = min(protected, int(F x
target.cache_config.total_tokens_capacity))`. Owner admission condition (real
free >= need) unchanged — a program with need > cap gets admitted via natural
churn beyond the cap. Validate 0 < F <= 1. At current workload (needs <= ~300k
of 2.05M = 15%) F=0.6 never binds — pure insurance against pathological
estimates. Cheap; do it.

### C3 — aging priority in the resume order (optional; sim first)
Under the size policy, `_selection_order` sorts waiting-tier/new candidates by
`total_tokens` ascending (smallest first). Add wait-time aging: sort key
`total_tokens x 2^(-wait_seconds/tau)` with `--resume-aging-tau` (default 0 =
off = exact current order). A long-waiting large program eventually outranks
small newcomers for freed memory WITHOUT any reservation. Known weakness (why
it can't replace B): priority only helps when a big-enough chunk frees at
once; smalls still fit fragments the big one can't use. Only ship if the
calibrated replay shows it helps p95 without hurting p50; otherwise leave the
flag at 0.

### Order of work
1. B (+ tests: gate blocks claim below W; activates above; default 0 unchanged).
2. C1 behind its flag (+ tests: no demotion when infeasible; exact-prefix
   demotion + same-pass admission when feasible; generating never touched).
3. C2 (+ clamp test). 4. C3 flag, default off.
5. Full suite green -> calibrated replay sweep (§6) -> fresh-context audit
   agent on the delta -> pick config -> relaunch (§7).

## 6. Validation harness (preserved at `audit-harness/`, repo root, untracked)

Copied from the session scratchpad so it survives compaction. Key files:
- `memory-claim-spec.md` — the original spec + deployment context (hand to
  fresh audit agents; note §5's sanctioned deviations).
- `claimlab.py` + `fuzz_claim.py` — virtual-clock simulation driving the REAL
  router (patched time.time, real admit_request coroutines, invariant checks
  after every event). `fuzz_claim.py [seeds...] [--two] [--idleness]
  [--halfweight]`. `mutation_check.py` proves harness sensitivity — rerun it
  after any harness change before trusting "clean".
- `fuzz_realloop.py` (real started scheduler loop), `probe_liveness.py`
  (admission-latency A/B, the template closest to the B/C1 sweep),
  `probe_growth_gradualism.py`, `probe_two_backends_sync.py`,
  `probe_sibling_cancel.py`, `probe_swap_units.py`, `repro_*.py` (audit-1/2
  repros; all must stay non-reproducing), `scenario_trace.py` (byte-identity
  differ vs base branch — rerun for halflife=0 after changes).
- `smoke1_serving.sh`, `smoke2_claim_launcher.py` + `smoke2_driver.py` — live
  smokes vs the GLM endpoint (10.66.200.40:8001, no auth enforced; filler
  calibrated at 3.82 tokens/word for the GLM tokenizer).

**Sweep design:** calibrate a workload (48 sessions, needs drawn from the live
prompt distribution: ~30% <50k, ~60% 50-150k tokens, completion/tool-gap rates
tuned) until (a) halflife=0 reproduces v2's greedy shape (p50 ~1-3s, ~2-3%
>60s) and (b) H=5/60 reproduces the claim run's convoy (p50 ~15s, max ~35s).
Only then trust variant numbers. Sweep: min-wait {5,8,10,15} x halflife {5,10}
x demotion {floor,admit} x aging tau {0, 30}. Winner = best p50 subject to
p99 <= ~60s and >60s ~= 0. Report p50/p95/p99/max + >60s + demotions/hour.

## 7. Ops crib sheet

- **Launch** (user's command, run from the `memory-claim` checkout on the
  serving host): `uv run python thunderagent_serve.py --backends
  http://10.66.200.40:8001/v1 --backend-type vllm --host 0.0.0.0 --port 8000
  --router tr --scheduler-interval 5 --victim-policy size
  --use-acting-token-decay --acting-token-halflife 1.0 --cpu-cache-tokens
  2000000 --program-lease-seconds 1800 --memory-claim-halflife 5.0
  --memory-claim-max-wait 60.0 --profile-dir /data/local/ai/ta-profiles/...`
  (+ new flags from §5 after the sweep). The `/v1` suffix is fine (metrics
  client strips it); profile dir auto-created; TA at :8000, vLLM at :8001.
- **Verify after start:** log shows `total_capacity=2054720`; `curl
  :8000/health` shows `"claim_active": false` + zeroed counters (fields
  missing = wrong branch is serving).
- **Monitor:** `claim_wait_s` well under 60; `claims_satisfied` tracking
  `claims_started`. Overload signature = admission-wait p50 > 60s AND
  claims_started ~= admissions/hour -> remedy is capacity (MI300X), not tuning.
- **Harbor run:** `./scripts/run.sh --tag <tag> --agent opencode --concurrency
  48 --dataset deep-swe --shuffle <seed> --remote http://10.66.200.40:8000
  --metrics-url http://10.66.200.40:8001/metrics --model GLM-NVFP4
  --upstream-model nvidia/GLM-5.2-NVFP4` from
  `/data/models/users/agarwal/harbor-test`.
- **Kill a run:** SIGINT the `harbor run` python PID *and* its `run.sh` parent
  (find via `ps -eo pid,ppid,cmd | grep "[h]arbor run"`); graceful exit ~20s,
  containers unwind themselves (`hbx-node-mirror` stays — it's infra).
  **Never `pkill -f <pattern>` where the pattern appears in your own command
  line — it kills your own shell (bracket-trick: `pkill -f "smoke2_[c]laim"`).**
- **Analyze a run:** `analysis/` (summary.md, requests.csv) appears via the
  hbx post-step; a killed run has only `proxy.jsonl` — one JSON per request
  with ttft_ms/prompt_tokens/wall_start/status/stream_done (filter status==200
  & stream_done; `ok` is null pre-analysis). Compare runs on the SAME elapsed
  window. Manifest gotcha: the 08-16 run's `server_container_cmd` probe
  recorded a stale SGLang container — both baselines actually served
  nvidia/GLM-5.2-NVFP4; also 08-16 upstream was local (0.03ms RTT) vs ~27ms
  remote since, and v2's window had 0 requests >150k vs claim-run's 30.

## 7b. Victim grace window (branch `memory-claim-grace`, 2026-08-21)

Live-run analysis of `admit75-mw5` found the steady-state convoy's true
mechanism: tool gaps are ~0.2s median (98% < 5s; 98% of prompt tokens reload
from LMCache/prefix cache), so a resident is only ever a legal claim victim
during the sub-second window between turns — every rescue evicted a program
whose next request was ~0.2s away, and each evictee became the next queued
claimant (claims active ~69% of wall; big programs returning from a 0.2s gap
paid p50 11.3s TTFT). Neither halflife knob touches this: victim eligibility
was time-blind.

Fix (commit d214145, branch `memory-claim-grace` off `memory-claim`):
`--memory-claim-victim-grace G` — a program ACTING for < G seconds may not
be evicted by either claim demotion path (floor loop, demote-to-admit);
`_pause_until_safe` and `_demote_to_fit` untouched; `acting_since=None`
counts as old; default 0 = previous behavior. 190 tests, both byte-identity
traces hold, fuzz (incl. --grace3) clean, mutation_check re-passed (its
mutation-3 stub needed the new kwarg), 2-lens adversarial audit clean.
Suggested launch value: **3.0** (covers 99% of measured returns). Accepted
trade, pinned in tests: an all-fresh backend gives a rescue no victims —
the owner waits on natural churn. **That trade dominated the grace3 run;
the user has now signed off on the fallback plus a flag consolidation —
see §7c, which is the NEXT WORK.**

## 7c. Grace3 run evidence + APPROVED next change set (2026-08-21 night)

**THIS SECTION IS THE NEXT WORK.** User approved it explicitly; implement
after compaction, on `memory-claim-grace`.

### Run `nvfp4-c48-thunder-grace3__2026-08-21__22-52-57`
(min-wait 5, admit, max-frac 0.75, grace 3; ~30 min observed, user may
have killed or let it finish — check before relaunching)
- Grace WORKED: claims 530 -> 19 in the first 10 min (cascade dead);
  residents never evicted; p50 0.6-1.0s the entire run; in-window p90 1.8
  / p95 2.4 — best of any run.
- The pinned risk took over: eviction supply (post-grace victims) ~1 per
  20s, so the singleton claim became the outsiders' only door and
  re-saturated: 147 claims by min 30, active 90% of wall, ~11s per
  rescue, owners waiting 150-230s at 100% protection. Minute MAXIMA
  150-316s continuously (m3-m26); 25 reqs >60s across 20 users by min 11.
- Terminal proof it is scheduling, not memory: minutes 25-30 show engine
  kv 0.61, running 11, waiting 0, gen 1727 tok/s (was ~2500) — GPU 40%
  empty while dozens queue behind the claim floor. The REAL ledger books
  grace-protected long-idlers at full weight for KV the engine already
  offloaded; books say full, silicon says empty. One retraction burst
  (+22) at min 15-20 when a ~126k rescue landed at kv 0.99; none since.

### Structural facts (measured on mw5; scripts in audit-harness/run-analysis/)
- Tool gaps p50 0.2s, 98% <= 5s; 3303/3317 turns end in tool_calls.
- 98% of prompt tokens reload from cache (74% LMCache DRAM transfer, 24%
  GPU prefix hit, 2% computed) — eviction cost is NOT compute.
- Engine-internal TTFT 0.6s (queue 0.28 + prefill 0.15): ALL queueing is
  router-side.
- `--memory-claim-max-wait` was never a deadline: it only closes the
  protection curve; protection != admission (a fully-protected claim is a
  fence around memory that does not exist yet). The deadline the user
  wants is the fallback. Note: ceil() closes the curve's asymptote
  naturally at ~halflife*log2(need) (~85s), so no snap parameter is
  needed even where the curve survives.

### APPROVED change set (each item user-confirmed)
1. **NEW `--queue-wait-fallback`, launch value 45** (seconds; default 0 =
   off). Any queued program waiting > X is admitted under the DECAYED
   ledger (v2's admission rule) — bypassing the claim floor and the
   owner's strict real-free test. Throttle internally (~2 admissions per
   reconcile pass) so a pile-up cannot slam the engine at once. This
   generalizes the existing 1800s force-resume (keep 1800 as the backstop
   when the flag is 0). An owner admitted this way ends its claim
   satisfied. Add a `fallback_admissions` counter to /health + a log
   line. X=45: worst TTFT ~= 50s (~10s margin under the 60s bar); p99
   will sit just under ~50s whenever queues are deep — that is the flag
   working, not a bug.
2. **DROP `--memory-claim-demotion`**: delete floor mode entirely;
   demote-to-admit is THE behavior.
3. **DROP `--memory-claim-max-frac`**: internal constant 0.9 backstop in
   _claim_snapshot (it never bound at 0.75 all day).
4. **DROP `--memory-claim-max-wait`**: no replacement (see ceil note).
5. **KEEP `--memory-claim-victim-grace`** as a flag (launch 3.0).
6. **KEEP BOTH fence modes** (user decision): growing fence
   (protected = ceil(need x (1 - 2^(-w/halflife)))) AND immediately
   full-size fence, selectable by flag. Proposed encoding — CONFIRM WITH
   USER BEFORE CODING: rename `--memory-claim-min-wait` ->
   `--memory-claim W` (0 = feature OFF; the byte-identity kill switch
   MOVES HERE from halflife=0), which frees `--memory-claim-halflife 0`
   to mean "full-size fence immediately". If the user rejects the
   rename, an alternative sentinel for instant-fence is required. Wait
   clock gating follows the kill switch. Byte-identity contract becomes
   "feature off == program-lifecycle (v2)"; re-verify with
   scenario_trace.py TRACE_MODE=off after the change.

### Implementation notes
- Floor-mode deletion: `_claim_enforce_headroom`'s while-loop goes;
  method reduces to the guard + `_claim_demote_to_admit`.
- Tests: delete/rewrite floor-mode tests in
  test_memory_claim_demotion.py, all of test_memory_claim_floor_cap.py
  (replace with an internal-0.9 pin), and every test referencing
  max_wait/max_frac/demotion kwargs; add fallback tests (admitted past X
  on decayed view; throttle respected; claim ends satisfied; default 0
  off; validation). Suite currently 190 green at d214145.
- Harness: fuzz_claim.py flags (--cap75 dies, add --fallback45); rerun
  mutation_check.py after ANY harness edit; check
  smoke2_claim_launcher.py for removed flags; note in
  audit-harness/memory-claim-spec.md that sanctioned deviations now
  include the flag consolidation + fallback.
- Wiring: config.py, __main__.py, thunderagent_serve.py (BOTH sites),
  app.py — same four places as every prior flag.
- Usual discipline: small commits, suite green each, byte-identity
  trace, fuzz, mutation check, adversarial audit (2-3 refuter lenses),
  push. Audits have caught a real bug in 2 of 4 change sets — do not
  skip.

### Relaunch config (after implementation)
`--memory-claim 5` (or old name if rename rejected),
`--memory-claim-halflife 5` (growing fence; user has NOT chosen a launch
fence mode — ask), `--memory-claim-victim-grace 3`,
`--queue-wait-fallback 45`, plus the standing stack (tr, size policy,
decay on halflife 1.0, cpu-cache 2M, lease 1800). Expected shape: p50
~0.7 (grace keeps residents), p95 ~3-15, p99 just under ~50, >60s ~= 0,
throughput back toward ~2500 (fallback un-wedges the idle-GPU regime).

### Ops topology CHANGED (supersedes §7 where they conflict)
- TA server now runs on THIS machine: tmux session `t`
  (`tmux capture-pane -t t -p -S -20000` for logs), health at
  `localhost:8000/health`. Only vLLM+LMCache remain remote at
  10.66.200.40:8001.
- Profile dir: `/data/models/users/agarwal/ThunderAgent/ta-profiles`
  (step_profiles.csv has per-step pause_s + tool_call_s — rows with
  tool_call_s~0.2 beside pause_s~10 prove eviction-made requeues).
- Run-analysis scripts preserved at `audit-harness/run-analysis/`
  (win_cmp/full_cmp = same-window multi-run comparison tables;
  structure.py = tool-gap + LMCache source analysis; grace_check.py /
  preempt_trend.py = per-run health; repro_*.py = audit repros).

### Process rule (hard, learned 2026-08-21)
ASK BEFORE ANY CODE CHANGE — the user approves each change individually.
C3 (resume-aging in _selection_order, §5) was implemented unprompted and
reverted on request ("atleast ask me first"). Its design stays in §5 for
reference only; do not re-implement unless the user asks.

## 7c-final. §7c IMPLEMENTED (2026-08-22, branch `memory-claim-grace`)

Commits (all pushed): `5102213` flag consolidation (rename to
`--memory-claim` master switch; halflife 0 = instant fence; floor mode
DELETED; max-frac -> internal 0.9; max-wait deleted), `51d89c3`
`--queue-wait-fallback` (decayed-ledger deadline admission), `5286c09` +
`040d5f5` audit-fix rounds. Suite 199 green; byte identity "flags off ==
program-lifecycle (v2)" verified after every round; fuzz 10/10 on all
combos (`--minwait10/--instant/--grace3/--fallback45/--two/--idleness`);
mutation_check now 5 mutations, all caught.

**Adversarial audit found 7 confirmed defects across the two change sets
(audits have now caught real bugs in 4 of 6 change sets — never skip):**
1. Wait clock gated on the claim alone -> `--queue-wait-fallback` was a
   silent no-op at `--memory-claim 0` (both auditors independently).
   Fixed: `_wait_clock_enabled` = either flag > 0.
2. Eager survivor-pruning claim-end in `_claim_wait_end` could kill the
   claim BETWEEN headroom demotions and greedy placement (the awaited
   lock yields there) -> demote-without-placing at default settings, and
   in every prior min-wait>0 production config. Fixed: eager hook
   deleted; `_update_claim`'s backstop (start-of-pass, before demotions)
   is the only under-threshold end. Pinned by
   test_no_orphaned_demotion_when_sibling_cancels_mid_pass.
3. Fallback throttle throttled nothing: admitting the overdue OWNER
   ended the claim mid-pass and the normal phase flooded the whole
   decayed budget in the same reconcile (8/8 in one pass, real -7900;
   kick-chained passes hit 24.5k admissions/s). Fixed: fallback moved to
   the END of the pass + TIME-based pacing (2 per burst, 1 burst/s via
   FALLBACK_BURST_INTERVAL_S).
4. Fallback voided victim grace via `_pause_until_safe` (no grace filter
   there; fallback books real negative by design). Fixed (user-approved):
   the thrash guard PREFERS victims outside the grace window; grace-window
   residents only when nothing else resolves the overbooking (preference,
   never refusal; grace 0 byte-identical).
5. Fallback non-owners ate the owner's floor off the raw decayed reading
   and starved the longest waiter to the 1800s backstop. Fixed
   (user-approved): non-owners onto the claim's target must fit
   decayed - protected (fence lifts when the owner is admitted; owner
   never fenced; production slack is ~100s of thousands of tokens).
6. Three harness scripts still used halflife-0-as-off (ran the instant
   fence as their "off" control). Fixed; repro_unplaceable_owner.py
   converted to a regression pin of the fixed contract (PIN HOLDS).
7. Stale docs: `_placement_capacity` "small work keeps flowing" claim
   (false under admit-only), CLAIM_FLOOR_MAX_FRAC "10% contestable"
   overstatement. Corrected in-place.

**Confirmed NOT regressions:** a fast-path-admitted (satisfiable) owner
still leaves the same pass's normal phase on the plain decayed budget —
v2's own admission rule (repro_f re-run: fallback_admissions=0). The
`claims_satisfied` counter counts fallback-admitted owners as satisfied
(approved semantics; `fallback_admissions` is the separate signal).

**Relaunch command (user-chosen growing fence):** from the
`memory-claim-grace` checkout:
`uv run python thunderagent_serve.py --backends http://10.66.200.40:8001/v1
--backend-type vllm --host 0.0.0.0 --port 8000 --router tr
--scheduler-interval 5 --victim-policy size --use-acting-token-decay
--acting-token-halflife 1.0 --cpu-cache-tokens 2000000
--program-lease-seconds 1800 --memory-claim 5 --memory-claim-halflife 5
--memory-claim-victim-grace 3 --queue-wait-fallback 45
--profile-dir /data/models/users/agarwal/ThunderAgent/ta-profiles`
Verify after start: /health shows `"fallback_admissions": 0` (field
missing = wrong branch), `claim_active` false, kv capacity ~2,054,720.
Watch: fallback_admissions rate (each is a WARNING log line),
claim_wait_s, minute-maxima TTFT. Expected shape: p50 ~0.7, p95 ~3-15,
p99 just under ~50 whenever queues are deep (that is the fallback
working), >60s users ~= 0, throughput back toward ~2500.

## 8. Open items

1. **DONE 2026-08-22: §7c implemented + audited + fixed (see §7c-final).**
   NEXT: relaunch DeepSWE C48 with the §7c-final command (growing fence,
   user-chosen) and judge against the §8.3 success bar.
2. History: B done (3783887 + 053eec4), C1 done (266dbfd + 440b501), C2
   done (ae3832e), victim grace done (d214145, branch memory-claim-grace,
   190 tests) — all pushed, every set byte-identity-verified, fuzzed,
   mutation-checked, adversarially audited (audits found real bugs in B
   and C1). C3 deliberately NOT done (see §7c process rule). Run ledger
   (all 2026-08-21, all same seed, ~comparable windows): minw10 = B-only
   convoy anchor; admit75 = B+C1+C2 @ min-wait 10; admit75-mw5 = min-wait
   5 (structural analysis source); grace3 = +grace 3 (two-tier regime,
   §7c evidence).
3. Success bar (unchanged, judged full-run vs full-run): TTFT p50 < 2.5s
   AND p95 < 23.7s AND p99 < 299s (all beating v2) with >60s users ~= 0
   and goodput > 0.733. Live iteration on real runs has replaced the
   calibrated replay sweep as the working method (user's preference);
   the sweep (§6) remains available if a question needs it.
4. Residual known risks: claim re-target on transient origin-unhealthy
   blip (rare); a big rescue landing at kv~0.99 can cause a small engine
   retraction burst (seen once, +22 — the fallback throttle also guards
   this); with the fallback ON, p99 parks just under X by construction
   whenever queues are deep.
5. Agent-side observation (NOT scheduler work): finished DeepSWE tasks
   are all reward=0 with gen tokens clustering at ~33k and trajectories
   up to 100+ steps — the opencode agent may be burning its token budget.
   Surfaced to keep run-quality expectations honest; do not "fix" this
   in the scheduler.

## 7d. Measured-KV admission + floor-cap removal (2026-08-22 ~02:00, commit 872fe5c)

### Run evidence (nvfp4-c48-thunder-memory-claim-grace-v2__2026-08-22__01-25-38, CANCELLED at ~35 min)
First §7c-final launch (`--memory-claim 5`, halflife 5, grace 3,
fallback 45, lease 300). Warmup clean (engine restarted 01:20, kv peak
0.97-0.99, 0 preemptions all run, retracted 0) — then the claim engine
became the bottleneck:
- 186 claims started in 33 min (~100% fence duty cycle at threshold 5s);
  the fence door closed almost continuously; 26-29 of 49 programs paused.
- **Booked-vs-actual gap (root cause, user-spotted):** TA books each
  resident's full conversation KV; vLLM counts only active-request
  blocks. At min ~14: booked 2,018,903 / 2,044,928 = 0.987 while engine
  kv = 0.57-0.84 and falling, running 17-24 of 48 users, gen ~1.9-2.6k
  tok/s. Decay could not help: 0 ACTING residents (decay only discounts
  ACTING), so decayed == real == "full".
- Owners starved 150-230s against books that said full (54k-97k needs
  vs ~26k ledger free with ~300-668k engine free). 135 fallback rescues
  at the 45s deadline produced a 45-60s TTFT band (17 requests vs v2's
  1 in the matched window).
- Matched-window vs v2 at ~12 min: p99/max 2-4x BETTER (142/230 vs
  247/876), p50 ~2x WORSE (1.27 vs 0.65), >60s drifting above v2 (57 vs
  44), tok/s p50 -20% (eviction recompute: +17% prefill compute, local
  prefix hit 90-92% vs 94-95%, LMCache transfers ramp at m3 vs m6).
  progress.sh at min ~35: TTFT p95 = 57s → user cancelled.
- reward=0 for all 10 early finishers is NORMAL (v2's first 11 were also
  all 0) — verifier fine, not scheduler-caused.

### Changes (both user-approved 2026-08-22, "Both" + "Remove it")
1. **`--measured-kv-admission F`** (default 0 = off; **launch 0.85**):
   admission may also pass when measured engine KV + recently-admitted
   pending stays under F x capacity.
   - `_measured_room` = F*cap − kv_usage_perc*cap − pending; **-inf**
     (never contributes to max()) when off / no scrape / scrape older
     than MEASURED_STALE_S=15 / engine num_requests_waiting > 0.
   - `_resume_capacity` = max(ledger, measured_room); `_ledger_capacity`
     is the old body. Fence UNTOUCHED: `_placement_capacity` non-owner on
     claim target still min(maxed, REAL free − protected); fallback's
     decayed_room subtracts protected from the maxed reading.
   - Owner fast path: real free >= need OR measured_room >= need (kills
     the 150-230s owner starvation).
   - Overbooking guard (`remaining_capacity() < 0` → `_pause_until_safe`)
     SKIPS while `_measured_room >= 0` — ledger overbooking is by design
     under this flag; the guard re-arms on stale metrics or a genuinely
     full engine.
   - `_resume_program`: appends (now, need) to `_measured_pending[url]`
     (window MEASURED_PENDING_WINDOW_S=15, pruned in sum); increments
     `measured_admissions` when ledger < need <= measured room
     (approximate attribution — a fallback admission that measured also
     covers counts too). `/health` gains `measured_admissions`.
2. **CLAIM_FLOOR_MAX_FRAC removed** (was internal 0.9, ex --memory-claim-
   max-frac, ex 0.75 admit75 launch value): dead code — fence caps at
   need; unplaceable-owner guard rejects need > capacity. Test file
   test_memory_claim_floor_cap.py deleted;
   test_throttle_two_per_pass_longest_first re-geometried to a PARTIAL
   fence via memory_claim_halflife=36 (uncapped, a fully-closed fence
   walls off the whole 100k test backend and would starve the trickle
   the test pins).

### Verification
204 tests green (8 new in tests/test_measured_kv_admission.py:
validation, off-inert, ledger-full/engine-empty admission via non-owner
AND owner paths, stale/missing/backlog gates, pending consumption +
window expiry, fence-survives-measured, overbook-guard defer/re-arm).
Byte identity: TRACE_MODE=off vs program-lifecycle base worktree
BYTE-IDENTICAL. Fuzz 10/10 x2 combos. Adversarial audit launched
2026-08-22 ~02:05 (lenses a-g: fence erosion via every placement path,
pending leaks, guard-bypass arithmetic at deep negative ledger,
admit-overshoot oscillation, non-vllm metrics-shape crash, kill-switch
purity, cap-removal fallout) — results to be appended.

### Relaunch (user executing ~02:05)
Same stack flags but: `--memory-claim 20` (was 5 — kills claim churn;
still ahead of the 45s fallback), `--measured-kv-admission 0.85`,
`--program-lease-seconds 1800` (user had 300 on the cancelled run).
Suggested tag nvfp4-c48-thunder-measured85-mc20, same seed. Verify at
start: /health has `measured_admissions` field (missing = old code).
Expected shape: booked may exceed 1.0 (by design), engine kv should ride
~0.80-0.85, running well above 17, claims rare (threshold 20), owner
waits far below 150s, p50 back toward v2's ~0.7 with the tail still
fenced. Watch preemptions/retracted: a preemption storm at kv ~1.0 means
the 0.85 ceiling + 15s pending window are insufficient — fall back to
0.75 or flags-only.

### §7d audit results + overnight fixes (2026-08-22 ~03:00, commits 61e6164 + 887431a)
Adversarial audit of 872fe5c: 6 confirmed defects (2 HIGH), 1
plausible-unproven, kill-switch + cap-removal lenses clean, NO fence
erosion on any placement path. All fixed in 61e6164:
debt bound MEASURED_MAX_OVERBOOK=0.15 (HIGH: unbounded ledger debt at a
steady low gauge, repaid as a mass pause wave — observed LIVE: booked
1.02→1.09x in 15 min); vllm-only isinstance gate (HIGH: sglang
AttributeError killed every reconcile on an idle engine; skyrl 0-100
scale); _demote_to_fit sizes against ledger_only view (demote-without-
place); direct new-program admissions record pending
(_measured_note_admission, bites with lease-300 re-creations); pending
pruned at append; flags-off log parity. Auditor's repro scripts:
scratchpad/repro_m{a,b,c,d,e,f,g}.py. Plausible-unproven kept in mind:
pending window guards materialization latency ~2x up to T≈75-90s prefill
ramps, beyond that the debt bound is the real backstop.
887431a adds MEASURED_OWNER_CEILING_BONUS=0.07 from live evidence:
drain-bound owners (135-240s waits at kv 0.86) may slam to F+0.07;
bulk admissions keep F. 210 tests; byte-identity after every commit.
**Next launch = same flags as measured85-mc20 run, code @ 887431a.**
Live-run watch notes: run rides kv 0.82-0.94, claims ~1/min
(threshold 20 works), measured path very active (37 admissions by min
30), oscillation booked 1.02-1.09 bounded, 0 preemptions throughout.

### §7e. measured85-mc20 full-run verdict (2026-08-22 04:00) + relaunch rec
Run nvfp4-c48-thunder-measured85-mc20__2026-08-22__02-04-42, code 872fe5c,
flags mc20/hl5/grace3/fb45/measured0.85/lease300. 111/113 at eval (2 in
verifier). vs v2 full run: duration 119.6 vs 148.4 min (19% faster);
TTFT p50 1.76 vs 2.50 WIN; p95 76.4 vs 23.7 FAIL (3.2x); p99 172 vs 299
WIN; max 283 vs 1792 WIN; >60s 811/91 users vs 485/56 FAIL; tok/s p50
92.4 vs 88.1 WIN (p05 31.6 vs 34.4 ~par); goodput(SLO) 0.826 vs 0.733
WIN; reward 37 vs 33 WIN. Band shape: 5-45s band crushed (667 vs 2688),
>300s ELIMINATED (0 vs 140), but a 45-300s rotation plateau (811 vs 392)
= fallback rescues at 45s + claim drain waits 60-240s. User bar (all
three percentiles + interactivity + ~zero >60s): NOT MET (p95, >60s).
Dynamics observed: claim churn 4-13/min at threshold 20 (self-sustaining
rotation, 28-33 paused); debt oscillation in the uncapped live code
(booked peaks 1.09->1.52x, kv swings 0.36<->0.99, first preemptions of
the night: 17 total, mild); TA scrape verified fresh — real dynamics.
RELAUNCH REC (not started, per user instruction): code @ 44abcc8
(audit fixes + debt cap 0.15 + owner ceiling +0.07 + guard hysteresis),
flags: --memory-claim 60 --memory-claim-halflife 5
--memory-claim-victim-grace 3 --queue-wait-fallback 45
--measured-kv-admission 0.85 (+ usual stack; lease per user preference).
Targets exactly the failing 45-300s plateau. Analysis + repros:
scratchpad run_observations.md, repro_m*.py.

## 9. Day-2 runs + aged-waiter + measured governor (2026-08-22 daytime)

Three runs on 2026-08-22 (same seed/flags: mc60/hl5/grace3/fb45/measured85):
- memory-claim-fix (11:35, code 44abcc8; killed @74min by user): p50 0.88,
  p95 94.5, goodput 0.878, agg 1668 tok/s, 126 preempts (warmup waves only),
  users>60s 90. Diagnosis: toll doors (fb45/claim60) are the ONLY doors in a
  full engine; smallest-first restore order starves fat waiters into them.
- aged-waiter (12:58, code 2867332; COMPLETE 109.4min — fastest ever): the
  aged-waiter promotion (>20s -> front of line, oldest first) + young debt
  clamp. FINAL: n=14,004, TTFT 0.40/0.88/63.9/169.5, TPOT p95 28.8 / p99
  57.4 (both BEAT v2), goodput 0.900 (best), KV hit 0.86, agg 1352 tok/s,
  duration 109min vs v2 148min, reward 36/110 (3 pending) vs v2 33.
  STILL FAILING: p95 63.9 (v2 23.7), users>60s 97 (47 from the cold-engine
  warmup cohort min 0-20, 50 later), preempts 397 in 4 waves (min 5/10/26/37,
  each = admission wave at gauge 0.92-0.98; prefix hit 96.6% so NOT cold-
  cache prefill cost — the kv-blind doors just have no engine-gauge brake).
  Steady-state windows hit p95 ~2.0s — the promotion works; the doors don't.

CODE READY (untested live), branch head 024ef12:
- 2867332 aged-waiter promotion + young debt clamp + pending scrape-keyed
  expiry + aged_resumes counter (first audit: 8 findings fixed).
- 024ef12 measured GOVERNOR: _measured_gate healthy/backlogged/blind; with a
  fresh scrape, engine truth gates EVERY non-owner door (resume funnel,
  direct new-program door, idleness swap) — grants past fictional-full AND
  denies past gauge>F; pending charges pace each wave. Backlogged engine
  admits no non-owner. Blind = pure-ledger fallback. UNGOVERNED valves:
  queue-wait fallback (decayed rule, paced 2/s — the last-escape guarantee)
  and the claim owner (real-free + F+0.07 ceiling, now PACED 1/s).
  Debt allowance keyed on gate freshness (a preempt storm no longer
  triggers a mass pause INTO the storm). Second audit: 8 findings fixed;
  deferred: mixed-fleet blind-replica placement skew (single-backend today;
  revisit for B200+MI300X — a blind/SGLang replica reads ~15% roomier than
  a governed one and attracts new work).
- Verification: 235 tests, flags-off byte-identical (same-moment traces;
  note claimlab uses REAL sleeps so traces are load-sensitive), fuzz 10/10
  (probe made owner-pacer-aware), both audits' repros re-run and flipped.

NEXT LAUNCH: git pull (-> 024ef12), SAME flags. Verify /health has
aged_resumes. Expected: warmup slam gone (governor holds direct door at
gauge>0.85), preempt waves gone, p95/users>60s from paced+promoted
admission. Watch: aged_resumes rate, preempt deltas, and whether the
governor under-fills the engine (agg tok/s regression >15% => consider
F 0.85->0.88). Escalation levers: F down for preempts, F up for
throughput; promote 20->15s if p95 still toll-bound.

## §10 Governor run (2026-08-22 15:38:59, code 024ef12) and the rotation fixes

Run: nvfp4-c48-thunder-governor__2026-08-22__15-38-59, flags identical to aged-waiter.

What happened, in order:
- Warmup (min 0-9): all 48 programs admitted in <1 min through the direct door — a
  no-history program's measured need is total_tokens(0)+BUFFER(100) = ~100 tokens, so
  the governed check was vacuous at cohort scale. Gauge pinned 0.99; 631 engine
  preemptions of pure in-flight thrash (door counters prove zero admission fuel:
  fallback=0, measured=0 during the storm). TTFT stayed clean THROUGH the storm
  (p50 ~1-4s) — the cost was completion-rate sag (3x) and the queue it built.
- Toll regime (min 6 onward): the storm queue (27-35 paused) could only drain through
  serialized claims (~2/min, 100-460s owner waits) and the 45s fallback. users>60s:
  14 by min 14, 45 by min 27, 78 by min 63 — accruing ~1-2/min ALL RUN, not just
  warmup. p99 242-290s. Meanwhile per-minute p50 0.7-1.2s / p95 1.4-5s — the damage
  is entirely the rotating toll subset.
- Underfill: engine idled at kv 0.44-0.71 with 13-23 running while 30+ queued. Cause
  found: the debt bound reads the REAL ledger, which is structurally 1.05-1.15x under
  time-slicing (between-turn residents stay booked; the engine already reclaimed
  their blocks — same instant showed real booked 1.07x vs decayed 0.44x), so
  debt_room = 0.15cap + remaining ~= 1% of capacity. The measured door was choked to
  a trickle and the ungoverned 45s fallback became the primary door (286 admissions).
- Governor wins confirmed: ZERO preemption waves after warmup (aged run had 4),
  overall p95 5.0 vs v2 23.75, first claim/aged machinery all functioning.

The three fixes (committed on top of 024ef12; flags unchanged). NOTE: the first
design (debt bound on the DECAYED ledger) was REJECTED by the third adversarial
audit — a decayed base is non-monotone in the resident set (melted ACTING
residents "repay" debt with nothing released), which reinstated audit finding 2
verbatim (repro: 6.5x cap booked in 9 cycles, 49-program eviction wave, aged
clamp neutered). Final audited design:
1. MEASURED_MAX_OVERBOOK 0.15 -> 0.30, base stays the REAL ledger (monotone
   bound). 0.30 covers the structural time-slicing overbook (real booked runs
   1.05-1.15x while the engine reclaims between-turn blocks) plus admission
   slack; _measured_debt_allowance tracks the same constant so both sides of
   the band read one ledger.
2. MEASURED_TARGET_WAITING = 3: 'backlogged' only above a small standing engine
   queue (user's idea — vLLM times prefill starts), STORM-GUARDED: while the
   engine preempt counter advanced within the last 15s of scrapes, any
   waiting>0 is backlogged (a preemption FREES blocks — the trough it creates
   plus a parked re-prefill must not read as room; audit defect 5).
3. MEASURED_NEW_PROGRAM_FLOOR_FRAC = 0.03: direct door prices a no-history
   program at ~61k (a mature DeepSWE context) in the measured check and pending
   charge — cold start self-throttles at ~28. Floor prices ONLY on a healthy
   gate (blind = pure-ledger rollback, no phantom charge; audit defect 4) and
   never for the claim owner (charge mirrors the door's carve-out).
Deferred (audit defect 6, single backend live): capacity-scaled floor skews
multi-replica placement (big/governed replicas deprioritized vs small/blind) —
revisit with the B200+MI300X fleet work alongside the earlier blind-replica
skew finding.

Verification: 242 tests (7 new/updated: small-backlog-healthy, monotone-real-
debt-band two-sided, cumulative-booking-across-windows<=1.3x, preempt-trough-
backlogged incl. cool-down, floor-not-priced-when-not-healthy, floor helper,
floor-throttles-cohort==28), flags-off byte-identical same-moment traces, fuzz
10/10 seeds, third adversarial Opus audit (6 defects found, 5 fixed + verified
by re-running the audit's own repros, 1 deferred).

Expected next run: p50 ~0.5-1s, p95 2-5s, p99 tens of seconds, users>60s ~0,
preempts ~0 (watch warmup: should admit ~28 then trickle), kv pinned near 1.7M
under load. Watch items: TPOT/tok-s-per-user at higher live concurrency (F 0.85 is
the counter-lever), admit/pause churn if real-booked sits >1.15x steadily (guard
pauses between-turn programs only — that IS rotation, but verify no oscillation),
fallback_admissions should collapse toward 0 (it firing means waits still reach 45s).
