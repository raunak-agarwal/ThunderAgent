"""Measured governor: with --measured-kv-admission on and a healthy
gate, engine truth GOVERNS non-owner admissions in both directions.

Live aged-waiter run evidence (2026-08-22): the kv-blind decayed/ledger
doors admitted at gauge 0.92-0.98 and every such wave cost an engine
preemption burst (+144/+80/+107/+64 at minutes 5/10/26/37) — pausing
never frees gauge blocks, so a hard-full engine has no decode headroom.
The governor makes a fresh scrape authoritative: admissions must fit
measured room (backpressure + wave pacing via pending), a backlogged
engine admits nobody, and a blind gate (stale/missing/off) falls back
to the pure-ledger scheduler. The claim owner keeps its exemptions.
"""
import asyncio
import time

from conftest import make_router

from ThunderAgent.backend.vllm_metrics import VLLMMetrics
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import AGED_WAITER_PROMOTE_S


URL = "http://backend0"


def run(coro):
    return asyncio.run(coro)


def add_program(router, pid, *, tokens, status, backend_url=None,
                acting_age=0.0):
    s = router.get_or_create_program(pid)
    s.total_tokens = tokens
    s.status = status
    if status == ProgramStatus.ACTING:
        s.acting_since = time.time() - acting_age
    if backend_url is not None:
        s.backend_url = backend_url
        router.backends[backend_url].register_program(pid, s)
    return s


def add_queued_program(router, pid, *, tokens, waited):
    s = router.get_or_create_program(pid)
    s.total_tokens = tokens
    s.step_count = 3
    s.status = ProgramStatus.REASONING
    s.state = ProgramState.PAUSED
    s.waiting_event = asyncio.Event()
    s.wait_starts[object()] = time.time() - waited
    router._add_to_global_waiting_queue_sync(pid, s, backend=None,
                                             tier="waiting")
    router.global_waiting_queue[pid].total_tokens = tokens
    return s


def set_measured(router, *, kv, waiting=0, age=0.0, url=URL, preempt=0):
    router.backends[url].metrics_client.metrics_history.append(
        VLLMMetrics(kv_cache_usage_perc=kv, num_requests_waiting=waiting,
                    num_preemptions=preempt,
                    timestamp=time.time() - age))


async def close(router):
    await router.client.aclose()


def governed_router(**kw):
    kw.setdefault("capacity", 10_000)
    kw.setdefault("memory_claim", 0.0)
    kw.setdefault("queue_wait_fallback", 500.0)
    kw.setdefault("measured_kv_admission", 0.85)
    return make_router(**kw)


# -----------------------------------------------------------------------------
# 1. Backpressure: an EMPTY ledger does not admit into a hot gauge
# -----------------------------------------------------------------------------

def test_hot_gauge_defers_admission_despite_empty_ledger():
    async def body():
        router = governed_router()
        set_measured(router, kv=0.95)  # gauge room 8_500-9_500 < 0
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        # gauge cools -> the same candidate admits immediately
        set_measured(router, kv=0.3)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 2. Backlogged engine admits nobody (previously: ledger door stayed open).
#    Backlogged means MORE than MEASURED_TARGET_WAITING queued engine
#    requests: a small standing queue is healthy — it keeps the engine fed
#    across scheduler ticks and vLLM times the prefill starts (live
#    governor run 2026-08-22: waiting>0 shutting every door idled the
#    gauge at 0.44-0.71 while 30+ programs queued in 45-300s tolls).
# -----------------------------------------------------------------------------

def test_backlogged_engine_admits_nobody():
    async def body():
        router = governed_router()
        set_measured(router, kv=0.3, waiting=4)  # above target: backlogged
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        set_measured(router, kv=0.3, waiting=0)  # backlog clears
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        await close(router)
    run(body())


def test_small_engine_backlog_stays_healthy():
    """waiting == MEASURED_TARGET_WAITING is the fed-engine steady state,
    not a stop signal."""
    async def body():
        router = governed_router()
        set_measured(router, kv=0.3, waiting=3)  # at target: healthy
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 3. Blind gate (stale scrape) = pure-ledger scheduler
# -----------------------------------------------------------------------------

def test_stale_scrape_falls_back_to_ledger():
    async def body():
        router = governed_router()
        set_measured(router, kv=0.95, age=60.0)  # stale: gauge ignored
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE  # ledger empty -> admits
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 4. Governor still GRANTS past a full ledger (the original feature)
# -----------------------------------------------------------------------------

def test_governor_grants_past_full_ledger():
    async def body():
        router = governed_router()
        add_program(router, "blocker", tokens=9_900,
                    status=ProgramStatus.REASONING, backend_url=URL)
        set_measured(router, kv=0.1)
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        assert router.measured_admissions == 1
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 5. Claim owner is exempt: real-free fast path admits at a hot gauge
# -----------------------------------------------------------------------------

def test_owner_exempt_from_governor():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.001,
                             measured_kv_admission=0.85)
        set_measured(router, kv=0.95)  # governor refuses non-owners
        owner = add_queued_program(router, "owner", tokens=1_000, waited=30.0)
        # The claim starts for the longest waiter and — ledger being
        # empty — the owner fast path's real-capacity test admits it in
        # the same pass despite gauge 0.95 (single bounded slam).
        await router._reconcile()
        assert owner.state == ProgramState.ACTIVE
        assert router.claims_satisfied == 1
        await close(router)
    run(body())


def test_owner_exempt_even_when_backlogged():
    """Backlogged shuts every non-owner door (measured room is -inf),
    so ONLY the fast path's real-capacity test can admit the owner —
    the exemption that matters (audit note on test 5)."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.001,
                             measured_kv_admission=0.85)
        set_measured(router, kv=0.5, waiting=4)  # backlogged
        owner = add_queued_program(router, "owner", tokens=1_000, waited=30.0)
        await router._reconcile()
        assert owner.state == ProgramState.ACTIVE
        assert router.claims_satisfied == 1
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 6. Direct new-program door is governed too
# -----------------------------------------------------------------------------

def test_direct_door_governed():
    async def body():
        router = governed_router()
        state = router.get_or_create_program("newp")
        state.total_tokens = 1_000
        set_measured(router, kv=0.95)
        assert router._select_backend_for_new_program(1_000, state) is None
        set_measured(router, kv=0.3, waiting=4)
        assert router._select_backend_for_new_program(1_000, state) is None
        set_measured(router, kv=0.3)
        assert router._select_backend_for_new_program(1_000, state) == URL
        # blind gate: pure-ledger rule readmits
        router.backends[URL].metrics_client.metrics_history.clear()
        set_measured(router, kv=0.95, age=60.0)
        assert router._select_backend_for_new_program(1_000, state) == URL
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 7. The queue-wait fallback is deliberately UNGOVERNED: the paced valve
#    is the documented last escape, even at a hot gauge (governor audit
#    finding 3: governing it starved the --memory-claim 0 rollback
#    config permanently)
# -----------------------------------------------------------------------------

def test_fallback_ungoverned_last_escape():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=45.0,
                             measured_kv_admission=0.85)
        # ACTING blocker: the decayed reading opens with idle time — the
        # v2 rule this valve documents.
        add_program(router, "blocker", tokens=9_900,
                    status=ProgramStatus.ACTING, backend_url=URL,
                    acting_age=600.0)
        set_measured(router, kv=0.95)
        young = add_queued_program(router, "young", tokens=1_000, waited=5.0)
        overdue = add_queued_program(router, "overdue", tokens=1_000,
                                     waited=60.0)
        await router._reconcile()
        # governed normal door refuses both at gauge 0.95; the paced
        # valve rescues ONLY the overdue one, under the decayed rule
        assert overdue.state == ProgramState.ACTIVE
        assert router.fallback_admissions == 1
        assert young.state == ProgramState.PAUSED
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# Governor-audit regressions (2026-08-22 second adversarial audit)
# -----------------------------------------------------------------------------

def test_owner_admissions_are_paced():
    """Audit finding 1: chained claim handoffs drained 20 owners / 1M
    tokens into a gauge-0.95 engine in 9ms through the unpaced fast
    path. At most one owner admission per burst interval."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.001,
                             measured_kv_admission=0.85)
        set_measured(router, kv=0.95)
        for i in range(4):
            add_queued_program(router, f"w{i}", tokens=500,
                               waited=30.0 + i)
        admitted_first = 0
        await router._reconcile()
        admitted_first = sum(
            1 for i in range(4)
            if router.programs[f"w{i}"].state == ProgramState.ACTIVE)
        # chained passes inside the pacing interval admit no further owner
        await router._reconcile()
        await router._reconcile()
        admitted_now = sum(
            1 for i in range(4)
            if router.programs[f"w{i}"].state == ProgramState.ACTIVE)
        assert admitted_first == 1
        assert admitted_now == 1
        # pacer expiry re-opens the door for the next owner
        router._owner_last_admit -= 2.0
        await router._reconcile()
        admitted_later = sum(
            1 for i in range(4)
            if router.programs[f"w{i}"].state == ProgramState.ACTIVE)
        assert admitted_later == 2
        await close(router)
    run(body())


def test_idleness_swap_respects_governor():
    """Audit finding 2: _demote_to_fit sizes on the ledger, so with an
    open ledger it placed the candidate (demoting nobody) at a hot
    gauge — bypassing the veto _choose_replica just applied."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,
                             victim_policy="idleness",
                             measured_kv_admission=0.85)
        add_program(router, "victim", tokens=2_000,
                    status=ProgramStatus.ACTING, backend_url=URL,
                    acting_age=600.0)
        set_measured(router, kv=0.95)
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        victim = router.programs["victim"]
        assert victim.state == ProgramState.ACTIVE  # nobody demoted
        set_measured(router, kv=0.3)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        await close(router)
    run(body())


def test_debt_band_is_a_monotone_real_ledger_bound():
    """Second governor audit (2026-08-22), defects 1-3: the debt bound's
    base must be the REAL ledger. A decayed base is non-monotone in the
    resident set — a melted ACTING resident "repays" debt with nothing
    released — which un-bounds cumulative booking (6.5x cap in 9 cycles)
    and neuters the aged clamp. Two sides pinned: the 0.30 band covers
    the STRUCTURAL time-slicing overbook (a modest waiter admits past a
    ~full real ledger), and it refuses what decay would happily grant (a
    fat waiter behind a fully-booked-but-melted blocker stays queued)."""
    async def body():
        router = governed_router()
        add_program(router, "blocker", tokens=9_900,
                    status=ProgramStatus.ACTING, backend_url=URL,
                    acting_age=600.0)  # melted: decayed weight ~0
        set_measured(router, kv=0.3)
        fat = add_queued_program(router, "fat", tokens=5_000, waited=5.0)
        await router._reconcile()
        # debt_room = 0.30*10_000 + (10_000-9_900-100) = 3_000 < 5_100
        # even though decayed remaining would be ~9_900
        assert fat.state == ProgramState.PAUSED
        set_measured(router, kv=0.3)
        thin = add_queued_program(router, "thin", tokens=2_500, waited=6.0)
        await router._reconcile()
        assert thin.state == ProgramState.ACTIVE  # 2_600 fits the band
        assert fat.state == ProgramState.PAUSED
        await close(router)
    run(body())


def test_debt_band_bounds_cumulative_booking_across_windows():
    """Audit finding 2's actual shape — a steady LOW gauge across many
    pending windows with residents melting between them. The single-shot
    slam case cannot catch a non-monotone base: booking must stop at the
    band no matter how many windows pass (second governor audit repro:
    the decayed base admitted 59 programs / 6.5x cap in 9 cycles)."""
    async def body():
        router = governed_router()
        backend = router.backends[URL]
        for cycle in range(10):
            for p in router.programs.values():
                if p.state == ProgramState.ACTIVE:
                    p.status = ProgramStatus.ACTING
                    p.acting_since = time.time() - 600.0  # melt everyone
            for dq in router._measured_pending.values():
                dq.clear()  # pending window expires
            set_measured(router, kv=0.0)  # gauge never materializes
            for i in range(5):
                add_queued_program(router, f"w{cycle}_{i}",
                                   tokens=1_000, waited=5.0)
            await router._reconcile()
        booked = backend.total_program_tokens
        # ceiling: capacity x (1 + MEASURED_MAX_OVERBOOK), one program of
        # quantization slack
        assert booked <= 13_000 + 1_100, booked
        await close(router)
    run(body())


def test_preemption_trough_is_backlogged():
    """Second governor audit, defect 5: a preemption FREES the victim's
    blocks (the gauge DROPS) while parking its request in waiting with a
    full re-prefill owed that neither the gauge nor pending covers.
    While the preempt counter advanced within the last MEASURED_STALE_S
    of scrapes, a small waiting queue must not read healthy — including
    the trough right AFTER a burst ends, when the counter is flat but
    the owed re-prefill is still parked. Once the cool-down passes, the
    same small queue is a fed engine again."""
    async def body():
        router = governed_router()
        set_measured(router, kv=0.9, preempt=0, age=5.0)
        set_measured(router, kv=0.63, waiting=3, preempt=3)  # storm
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        # burst over (counter flat) but still inside the cool-down window
        set_measured(router, kv=0.63, waiting=3, preempt=3)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        await close(router)

        # cool-down passed: the advance is older than MEASURED_STALE_S,
        # the same small queue reads as a fed engine
        router2 = governed_router()
        set_measured(router2, kv=0.9, preempt=0, age=20.0)
        set_measured(router2, kv=0.63, waiting=3, preempt=3, age=16.0)
        set_measured(router2, kv=0.63, waiting=3, preempt=3)
        p2 = add_queued_program(router2, "p2", tokens=1_000, waited=5.0)
        await router2._reconcile()
        assert p2.state == ProgramState.ACTIVE
        await close(router2)
    run(body())


def test_floor_not_priced_when_gate_not_healthy():
    """Second governor audit, defect 4: on a blind gate the direct door
    admits on the pure ledger (rollback semantics) WITHOUT pricing the
    floor, so charging the floor's fiction against pending booked
    phantom room away from real waiters (75% of capacity in the repro).
    The helper returns the raw need on any non-healthy gate."""
    async def body():
        router = governed_router()
        backend = router.backends[URL]
        set_measured(router, kv=0.05, age=60.0)  # stale -> blind
        assert router._measured_direct_need(backend, 100) == 100
        set_measured(router, kv=0.05, waiting=4)  # backlogged
        assert router._measured_direct_need(backend, 100) == 100
        set_measured(router, kv=0.05)  # healthy
        assert router._measured_direct_need(backend, 100) == 300
        await close(router)
    run(body())


def test_new_program_floor_throttles_cohort():
    """A no-history program's raw need is ~BUFFER_PER_PROGRAM (100
    tokens), which made the direct door's measured check vacuous at
    cohort scale: 48 programs admitted in under a minute (live governor
    run 2026-08-22 15:39: gauge pinned 0.99, 631 preemptions of pure
    in-flight thrash). Priced at the floor (3% of capacity), a cold
    cohort self-throttles at ~F/frac admissions inside one pending
    window."""
    async def body():
        router = governed_router()  # capacity 10_000 -> floor 300
        set_measured(router, kv=0.0)
        backend = router.backends[URL]
        admitted = 0
        for i in range(60):
            s = router.get_or_create_program(f"n{i}")
            s.total_tokens = 0
            url = router._select_backend_for_new_program(0, s)
            if url is None:
                break
            # mirror _admission_flow's direct branch: register + charge
            # the floored need against pending
            backend.register_program(s.program_id, s)
            s.backend_url = url
            router._measured_note_admission(
                backend, router._measured_direct_need(backend, 100))
            admitted += 1
        # gauge term: 8_500 - 300n < 300 stops the door at n == 28
        assert admitted == 28
        await close(router)
    run(body())


def test_direct_need_floor_helper():
    async def body():
        router = governed_router()  # capacity 10_000 -> floor 300
        backend = router.backends[URL]
        set_measured(router, kv=0.1)  # healthy gate: floor prices
        assert router._measured_direct_need(backend, 100) == 300
        assert router._measured_direct_need(backend, 5_000) == 5_000
        await close(router)
        # measured off: raw need passes through (rollback scheduler)
        router2 = make_router(capacity=10_000, memory_claim=0.0)
        backend2 = router2.backends[URL]
        assert router2._measured_direct_need(backend2, 100) == 100
        await close(router2)
    run(body())


def test_backlogged_keeps_debt_allowance():
    """Audit finding 5: a preemption storm (waiting>0) must not
    withdraw the 0.15 debt allowance — that made the guard mass-pause
    decoding residents INTO the storm. Only a blind gate (stale scrape)
    triggers full ledger repair."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        backend = router.backends[URL]
        set_measured(router, kv=0.5, waiting=4)  # storm: backlogged
        assert router._measured_debt_allowance(backend) == 3_000.0
        backend.metrics_client.metrics_history.clear()
        set_measured(router, kv=0.5, waiting=0, age=60.0)  # stale: blind
        assert router._measured_debt_allowance(backend) == 0.0
        await close(router)
    run(body())
