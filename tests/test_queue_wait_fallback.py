"""Queue-wait fallback (--queue-wait-fallback).

A hard ceiling on router-side queueing: any request-ready queued program
that has waited longer than the threshold is admitted under the DECAYED
capacity reading — the plain greedy (v2) admission rule — bypassing the
claim floor and the claim owner's strict real-free test, longest wait
first, throttled to FALLBACK_ADMISSIONS_PER_PASS per reconcile pass.

Rationale (grace3 run, 2026-08-21): the strict-real claim path wedged with
the GPU 40% empty — the REAL ledger booked grace-protected long-idlers at
full weight for KV the engine had already offloaded, and owners waited
150-230s against books that said full. The decayed reading is exactly the
signal that discounts those idle holds. The regime is reproduced here in
miniature: one ancient idle ACTING resident with a live request books the
REAL ledger full while the decayed ledger says nearly empty, and a claim
owner too large for the real free capacity pins a floor that blocks every
normal admission. Default 0 = off (previous behavior); the 1800s
force-resume backstop is untouched either way.
"""
import asyncio
import time

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler import MultiBackendRouter
from ThunderAgent.scheduler.router import FALLBACK_ADMISSIONS_PER_PASS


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
    """A request-ready program parked in the waiting queue for `waited`s,
    constructed directly (the coroutine admission path would consult the
    decayed ledger at arrival and never queue against this file's
    stale-ACTING blocker)."""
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


def stale_acting_blocker(router, tokens=9_000):
    """The grace3 terminal regime in one program: an ancient idle ACTING
    resident with a live in-flight request books its full weight on the
    REAL ledger while its decayed weight is ~0. in_flight keeps it off
    every victim list, so only an admission rule that trusts the decayed
    reading can place anything behind it."""
    blocker = add_program(router, "blocker", tokens=tokens,
                          status=ProgramStatus.ACTING, backend_url=URL,
                          acting_age=3_600.0)
    blocker.in_flight = 1
    return blocker


def big_claim_owner(router, *, tokens=8_000, waited=30.0):
    """A claim owner whose need exceeds real free capacity: its floor
    (protected ~= need within seconds at halflife 5) blocks every normal
    non-owner admission on the target, exactly like the grace3 runs."""
    return add_queued_program(router, "owner", tokens=tokens, waited=waited)


async def close(router):
    await router.client.aclose()


# -----------------------------------------------------------------------------
# 1. Overdue non-owner admitted under the decayed ledger past the claim floor
# -----------------------------------------------------------------------------

def test_overdue_admitted_past_claim_floor():
    async def body():
        router = make_router(capacity=10_000, queue_wait_fallback=45.0)
        blocker = stale_acting_blocker(router)   # real free 900, decayed ~9900
        owner = big_claim_owner(router)          # need 8100 pins the floor
        p = add_queued_program(router, "p", tokens=1_000, waited=10.0)

        await router._reconcile()
        assert router._claim is not None and router._claim.program_id == "owner"
        assert p.state == ProgramState.PAUSED, (
            "p was admitted below the threshold — the claim floor should "
            "have blocked the normal path")
        assert router.fallback_admissions == 0

        for k in list(p.wait_starts):
            p.wait_starts[k] -= 40.0             # 50s total > 45
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == URL
        assert router.fallback_admissions == 1
        # Nobody was evicted for this: the fallback admits, never demotes.
        assert blocker.state == ProgramState.ACTIVE
        assert owner.state == ProgramState.PAUSED  # below threshold, waits on
        assert router.get_memory_claim_stats()["fallback_admissions"] == 1

        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 2. An overdue claim OWNER admitted via fallback ends its claim satisfied
# -----------------------------------------------------------------------------

def test_overdue_owner_fallback_ends_claim_satisfied():
    async def body():
        router = make_router(capacity=10_000, queue_wait_fallback=45.0)
        stale_acting_blocker(router)
        owner = add_queued_program(router, "owner", tokens=2_000, waited=50.0)

        await router._reconcile()
        # The claim started this pass and the strict real test (900 free <
        # need 2100) could not admit — the fallback did, under the decayed
        # reading, and the claim ended satisfied in _resume_program.
        assert owner.state == ProgramState.ACTIVE
        assert owner.backend_url == URL
        assert router._claim is None
        assert router.claims_started == 1
        assert router.claims_satisfied == 1
        assert router.fallback_admissions == 1

        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 3. Throttle: at most FALLBACK_ADMISSIONS_PER_PASS per pass, longest first
# -----------------------------------------------------------------------------

def test_throttle_two_per_pass_longest_first():
    async def body():
        assert FALLBACK_ADMISSIONS_PER_PASS == 2  # the pace this file pins
        router = make_router(capacity=10_000, queue_wait_fallback=45.0)
        stale_acting_blocker(router)
        # The claim must survive every pass here, so its owner is the
        # LONGEST waiter (claims go to the longest-waiting eligible
        # program) and too large even for the decayed reading (need 9950 >
        # ~9900 decayed free): overdue, but the fallback still respects
        # the decayed ledger and skips it, so the floor stays pinned.
        owner = add_queued_program(router, "owner", tokens=9_850,
                                   waited=120.0)
        p0 = add_queued_program(router, "p0", tokens=1_000, waited=90.0)
        p1 = add_queued_program(router, "p1", tokens=1_000, waited=70.0)
        p2 = add_queued_program(router, "p2", tokens=1_000, waited=50.0)

        await router._reconcile()
        assert router._claim is not None
        assert router._claim.program_id == "owner"
        # The two longest-waiting ADMITTABLE overdue programs went
        # through; the third held one pass (the trickle that keeps a
        # pile-up off the engine).
        assert p0.state == ProgramState.ACTIVE
        assert p1.state == ProgramState.ACTIVE
        assert p2.state == ProgramState.PAUSED
        assert router.fallback_admissions == 2
        assert owner.state == ProgramState.PAUSED
        assert router._claim is not None

        await router._reconcile()
        assert p2.state == ProgramState.ACTIVE
        assert router.fallback_admissions == 3
        assert owner.state == ProgramState.PAUSED  # decayed ledger says no
        assert router._claim is not None and router._claim.program_id == "owner"

        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 4. The decayed ledger is still respected: a genuinely busy engine admits
#    nobody through the fallback
# -----------------------------------------------------------------------------

def test_no_admission_when_decayed_ledger_full():
    async def body():
        router = make_router(capacity=10_000, queue_wait_fallback=45.0)
        # REASONING books full weight on BOTH ledgers: genuinely busy.
        add_program(router, "busy", tokens=9_800,
                    status=ProgramStatus.REASONING, backend_url=URL)
        p = add_queued_program(router, "p", tokens=1_000, waited=300.0)

        for _ in range(3):
            await router._reconcile()
            assert p.state == ProgramState.PAUSED, (
                "fallback admitted into a genuinely full engine")
        assert router.fallback_admissions == 0

        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 5. Default 0 = off: the same wedge holds forever without the flag
# -----------------------------------------------------------------------------

def test_default_off_never_fires():
    async def body():
        router = make_router(capacity=10_000)  # fallback defaults to 0
        stale_acting_blocker(router)
        owner = big_claim_owner(router)
        p = add_queued_program(router, "p", tokens=1_000, waited=700_000.0)

        for _ in range(3):
            await router._reconcile()
            assert p.state == ProgramState.PAUSED
            assert owner.state == ProgramState.PAUSED
        assert router.fallback_admissions == 0
        assert router.get_memory_claim_stats()["fallback_admissions"] == 0

        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 6. Constructor validation
# -----------------------------------------------------------------------------

def test_queue_wait_fallback_validation():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            MultiBackendRouter(["http://backend0"], queue_wait_fallback=bad)
    for ok in (0.0, 45.0):
        MultiBackendRouter(["http://backend0"], queue_wait_fallback=ok)
