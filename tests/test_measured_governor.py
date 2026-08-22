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


def set_measured(router, *, kv, waiting=0, age=0.0, url=URL):
    router.backends[url].metrics_client.metrics_history.append(
        VLLMMetrics(kv_cache_usage_perc=kv, num_requests_waiting=waiting,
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
# 2. Backlogged engine admits nobody (previously: ledger door stayed open)
# -----------------------------------------------------------------------------

def test_backlogged_engine_admits_nobody():
    async def body():
        router = governed_router()
        set_measured(router, kv=0.3, waiting=3)
        p = add_queued_program(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        set_measured(router, kv=0.3, waiting=0)  # backlog clears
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
        set_measured(router, kv=0.3, waiting=3)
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
        assert router._measured_debt_allowance(backend) == 1_500.0
        backend.metrics_client.metrics_history.clear()
        set_measured(router, kv=0.5, waiting=0, age=60.0)  # stale: blind
        assert router._measured_debt_allowance(backend) == 0.0
        await close(router)
    run(body())
