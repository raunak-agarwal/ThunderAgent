"""Measured-KV admission (--measured-kv-admission).

The booking ledgers charge every resident program its full conversation
KV, but vLLM's kv_cache_usage_perc counts only active-request blocks —
finished requests' prefix blocks are reclaimable and read as free. Under
long-context agent loads the books therefore say full while the engine
runs 60-85% (2026-08-22 C48 run: booked 0.99, engine kv 0.57-0.84, 17
running of 48 users). With the flag on, an admission may also pass when
the ENGINE's measured usage plus recently-admitted pending stays under
F x capacity. The path vouches for itself: it disables entirely (-inf
room) on stale or missing metrics or a non-empty engine waiting queue,
each admission is double-counted against measured room for
MEASURED_PENDING_WINDOW_S, the claim fence is applied by callers ON TOP
of the maxed reading (a non-owner never eats the owner's floor through
it), and the post-pass overbooking guard skips ledger-only overbooking
while a fresh scrape shows the engine at or under the ceiling. Default
0 = off (previous behavior, bit for bit).
"""
import asyncio
import math
import time

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.backend.vllm_metrics import VLLMMetrics
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import (
    MEASURED_PENDING_WINDOW_S,
    MEASURED_STALE_S,
)


URL = "http://backend0"


def run(coro):
    return asyncio.run(coro)


def add_program(router, program_id, *, tokens, status, backend_url=None,
                acting_age=0.0):
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.status = status
    if status == ProgramStatus.ACTING:
        state.acting_since = time.time() - acting_age
    if backend_url is not None:
        state.backend_url = backend_url
        router.backends[backend_url].register_program(program_id, state)
    return state


def add_queued_program(router, program_id, *, tokens, waited):
    """A request-ready program parked in the waiting queue (constructed
    directly, as in test_queue_wait_fallback.py)."""
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.step_count = 3
    state.status = ProgramStatus.REASONING
    state.state = ProgramState.PAUSED
    state.waiting_event = asyncio.Event()
    state.wait_starts[object()] = time.time() - waited
    router._add_to_global_waiting_queue_sync(program_id, state, backend=None,
                                             tier="waiting")
    router.global_waiting_queue[program_id].total_tokens = tokens
    return state


def reasoning_blocker(router, tokens=9_900):
    """A REASONING resident booking the ledger full: unlike an ACTING
    blocker it never decays, so BOTH ledger readings refuse everything
    behind it — only the measured path can admit."""
    return add_program(router, "blocker", tokens=tokens,
                       status=ProgramStatus.REASONING, backend_url=URL)


def set_measured(router, *, kv, waiting=0, age=0.0, url=URL):
    """Install a fake engine scrape as the latest metrics sample."""
    router.backends[url].metrics_client.metrics_history.append(
        VLLMMetrics(kv_cache_usage_perc=kv, num_requests_waiting=waiting,
                    timestamp=time.time() - age))


async def close(router):
    await router.client.aclose()


# -----------------------------------------------------------------------------
# 1. Flag validation
# -----------------------------------------------------------------------------

def test_validation_rejects_out_of_range_and_nan():
    for bad in (-0.1, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError):
            make_router(measured_kv_admission=bad)
    for ok in (0.0, 0.5, 1.0):
        run(close(make_router(measured_kv_admission=ok)))


# -----------------------------------------------------------------------------
# 2. Off (default 0) ignores even a wide-open engine
# -----------------------------------------------------------------------------

def test_off_ignores_measured():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0)
        reasoning_blocker(router)
        set_measured(router, kv=0.1)
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        assert router.measured_admissions == 0
        assert router._measured_pending == {}
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 3. Ledger full, engine empty: measured room admits (non-owner path and
#    claim-owner fast path)
# -----------------------------------------------------------------------------

def test_measured_admits_past_full_ledger():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router)
        set_measured(router, kv=0.1)  # room = 8500 - 1000 = 7500
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        assert router.measured_admissions == 1
        assert len(router._measured_pending[URL]) == 1
        await close(router)
    run(body())


def test_claim_owner_admitted_through_measured_room():
    async def body():
        router = make_router(capacity=10_000, measured_kv_admission=0.85)
        reasoning_blocker(router)
        set_measured(router, kv=0.1)
        owner = add_queued_program(router, "owner", tokens=5_000, waited=60.0)
        await router._reconcile()
        # The claim starts and is satisfied via measured room in the same
        # pass (real free is negative throughout).
        assert owner.state == ProgramState.ACTIVE
        assert router._claim is None
        assert router.claims_satisfied == router.claims_started > 0
        assert router.measured_admissions == 1
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 4. Self-disabling gates: stale scrape, missing scrape, engine backlog
# -----------------------------------------------------------------------------

def test_gates_hold_admissions():
    async def body():
        for gate in ("stale", "missing", "backlog"):
            router = make_router(capacity=10_000, memory_claim=0.0,
                                 measured_kv_admission=0.85)
            reasoning_blocker(router)
            if gate == "stale":
                set_measured(router, kv=0.1, age=MEASURED_STALE_S + 5.0)
            elif gate == "backlog":
                set_measured(router, kv=0.1, waiting=1)
            p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
            await router._reconcile()
            assert p.state == ProgramState.PAUSED, gate
            assert router.measured_admissions == 0, gate
            await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 5. Pending accounting: each admission consumes measured room until the
#    window expires
# -----------------------------------------------------------------------------

def test_pending_consumes_room():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.5)
        reasoning_blocker(router)
        set_measured(router, kv=0.0)  # room = 5000
        p0 = add_queued_program(router, "p0", tokens=2_400, waited=40.0)
        p1 = add_queued_program(router, "p1", tokens=2_400, waited=30.0)
        p2 = add_queued_program(router, "p2", tokens=2_400, waited=20.0)
        await router._reconcile()
        # need = 2500 each: two fit the 5000 room, the third must wait for
        # a fresher scrape (pending blocks it even though the fake scrape
        # still reads kv=0.0).
        assert p0.state == ProgramState.ACTIVE
        assert p1.state == ProgramState.ACTIVE
        assert p2.state == ProgramState.PAUSED
        assert router._measured_pending_sum(URL, time.time()) == 5_000.0

        # Window expiry releases the pending hold: age the entries and the
        # third admission goes through against the same scrape.
        dq = router._measured_pending[URL]
        aged = [(ts - (MEASURED_PENDING_WINDOW_S + 1.0), tok)
                for ts, tok in dq]
        dq.clear()
        dq.extend(aged)
        await router._reconcile()
        assert p2.state == ProgramState.ACTIVE
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 6. The claim fence survives: a non-owner never reaches the owner's floor
#    through measured room
# -----------------------------------------------------------------------------

def test_fence_blocks_nonowner_despite_measured_room():
    async def body():
        router = make_router(capacity=10_000, measured_kv_admission=0.85)
        reasoning_blocker(router)
        set_measured(router, kv=0.0)  # room = 8500
        # Owner too big even for measured room (need 9100 > 8500): the
        # claim stays live with a fully-closed fence.
        owner = add_queued_program(router, "owner", tokens=9_000, waited=60.0)
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        assert router._claim is not None
        assert router._claim.program_id == "owner"
        assert owner.state == ProgramState.PAUSED
        # Placement on the claim target is min(maxed reading, REAL free
        # minus protected) — deeply negative here, so the wide-open
        # measured room must not let the non-owner through.
        assert p.state == ProgramState.PAUSED
        assert router.measured_admissions == 0
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 7. Overbooking guard: ledger-only overbooking is tolerated while a fresh
#    scrape vouches; a stale scrape re-arms the pause
# -----------------------------------------------------------------------------

def test_overbook_guard_defers_to_fresh_measurement():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        victim = add_program(router, "victim", tokens=9_900,
                             status=ProgramStatus.ACTING, backend_url=URL)
        set_measured(router, kv=0.0)
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        # Measured room admitted p; the REAL ledger is now overbooked
        # (11100 > 10000) but the fresh scrape says the engine is fine —
        # the guard must NOT pause the ACTING resident to fix the books.
        assert p.state == ProgramState.ACTIVE
        assert victim.state == ProgramState.ACTIVE
        backend = router.backends[URL]
        assert backend.remaining_capacity() < 0

        # Metrics go stale: the measured path can no longer vouch, so the
        # ordinary overbooking guard fires and pauses the ACTING victim.
        backend.metrics_client.metrics_history.clear()
        set_measured(router, kv=0.0, age=MEASURED_STALE_S + 5.0)
        await router._reconcile()
        assert victim.state == ProgramState.PAUSED
        await close(router)
    run(body())
