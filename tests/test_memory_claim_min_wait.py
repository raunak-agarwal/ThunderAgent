"""Memory-claim activation threshold (--memory-claim-min-wait).

A claim may only exist while its owner has waited at least min_wait seconds;
below that the scheduler is exactly the claim-less greedy scheduler (no claim
starts, _claim_snapshot reports None so there is no floor, no demotion and no
fast path). The wait CLOCK still runs from the true queue time, so at
activation protected(w) is computed from the FULL wait, not from zero.
Claims only START inside router._reconcile(); these tests drive _reconcile()
directly (the scheduler loop is never started) so every step is deterministic.
"""
import asyncio
import math
import time

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler import MultiBackendRouter
from ThunderAgent.scheduler.router import MemoryClaim


PAYLOAD = {"messages": [{"role": "user", "content": "hello world"}]}


def run(coro):
    return asyncio.run(coro)


def add_program(router, program_id, *, tokens, status, backend_url=None):
    """Register a program directly on a backend, bypassing the HTTP path."""
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.status = status
    if backend_url is not None:
        state.backend_url = backend_url
        router.backends[backend_url].register_program(program_id, state)
    return state


def spec_protected(need, wait_s, halflife, max_wait):
    """The spec formula, independent of the implementation under test."""
    if wait_s >= max_wait:
        return need
    if wait_s <= 0 or need <= 0:
        return 0
    return min(need, math.ceil(need * (1.0 - 2.0 ** (-wait_s / halflife))))


def age_wait(state, seconds):
    """Simulate a long admission wait by aging the wait-start timestamps."""
    for k in list(state.wait_starts):
        state.wait_starts[k] -= seconds


async def queue_waiter(router, program_id, payload=PAYLOAD):
    """Queue a new program's request against a full backend; returns
    (state, task) once the request is actually parked in the waiting queue."""
    state = router.get_or_create_program(program_id)
    task = asyncio.create_task(
        router.update_program_before_request(program_id, state, payload))
    await asyncio.sleep(0.05)
    assert program_id in router.global_waiting_queue, (
        f"{program_id} was admitted directly; expected it to queue")
    assert state.state == ProgramState.PAUSED
    assert state.wait_starts, "queued request must have a wait-start timestamp"
    return state, task


async def cleanup(router, *tasks):
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await router.client.aclose()


def make_gated_router(min_wait=10.0, **kwargs):
    kwargs.setdefault("memory_claim_min_wait", min_wait)
    router = make_router(capacity=1_000, **kwargs)
    add_program(router, "blocker", tokens=850,
                status=ProgramStatus.REASONING,
                backend_url="http://backend0")
    return router


# -----------------------------------------------------------------------------
# 1. Below the threshold there is no claim at all
# -----------------------------------------------------------------------------

def test_no_claim_below_min_wait():
    """A waiter younger than min_wait never gets a claim: repeated
    reconciles start nothing, the snapshot reports no active claim (so no
    floor and no demotion anywhere), and the counters stay zero."""
    async def body():
        router = make_gated_router(min_wait=10.0)
        p1, t1 = await queue_waiter(router, "p1")
        age_wait(p1, 5.0)  # decisively waiting, but below the threshold

        for _ in range(3):
            await router._reconcile()
            assert router._claim is None
            assert router._claim_snapshot() is None
        assert router.claims_started == 0
        assert not t1.done()

        await cleanup(router, t1)
    run(body())


# -----------------------------------------------------------------------------
# 2. At the threshold the claim activates on the FULL wait curve
# -----------------------------------------------------------------------------

def test_claim_activates_with_full_wait_curve():
    """Once the owner's wait crosses min_wait a claim starts, and its
    protected level comes from the full wait (the clock ran the whole
    time), not from time-since-activation."""
    async def body():
        router = make_gated_router(min_wait=10.0)
        p1, t1 = await queue_waiter(router, "p1")
        age_wait(p1, 12.0)

        await router._reconcile()
        assert router._claim is not None
        assert router._claim.program_id == "p1"
        assert router.claims_started == 1

        snap = router._claim_snapshot()
        assert snap is not None
        assert snap.wait_s >= 12.0
        assert snap.protected == spec_protected(
            snap.need, snap.wait_s, router.memory_claim_halflife,
            router.memory_claim_max_wait)
        # Full-wait curve: w~12, H=5 -> ~81% of need. A curve restarted at
        # activation (w-min_wait ~ 2s -> ~24%) would fail this.
        assert snap.protected / snap.need > 0.7

        await cleanup(router, t1)
    run(body())


# -----------------------------------------------------------------------------
# 3. Continuation: a surviving waiter younger than the threshold ends it
# -----------------------------------------------------------------------------

def test_survivor_below_min_wait_ends_claim():
    """Cancelling the owner's oldest request while a younger request of the
    SAME program survives drops the owner's wait below min_wait: the claim
    ends AT the cancellation itself (the _claim_wait_end state-transition
    hook — never a clock re-read in _claim_snapshot), and no new claim
    starts until the survivor itself crosses the threshold."""
    async def body():
        router = make_gated_router(min_wait=10.0)
        p1, t1 = await queue_waiter(router, "p1")
        age_wait(p1, 15.0)              # only t1's timestamp exists yet
        _, t2 = await queue_waiter(router, "p1")  # fresh second request

        await router._reconcile()
        assert router._claim is not None and router._claim.program_id == "p1"

        t1.cancel()
        await asyncio.sleep(0.05)       # let the wait token unwind
        assert p1.wait_starts, "the younger request must still be waiting"
        # The claim RECORD is gone immediately — existence is state-based,
        # so every snapshot (any clock) agrees from this point on.
        assert router._claim is None
        assert router._claim_snapshot() is None
        await router._reconcile()
        assert router._claim is None
        assert router.claims_started == 1

        # The survivor crossing the threshold earns a FRESH claim.
        age_wait(p1, 11.0)
        await router._reconcile()
        assert router._claim is not None and router._claim.program_id == "p1"
        assert router.claims_started == 2

        await cleanup(router, t2)
    run(body())


# -----------------------------------------------------------------------------
# 4. Default 0 preserves current behavior (claim may start immediately)
# -----------------------------------------------------------------------------

def test_default_zero_starts_claim_immediately():
    """With the default min_wait=0 a just-queued waiter gets a claim on the
    very next reconcile — the pre-threshold branch behavior, unchanged."""
    async def body():
        router = make_gated_router(min_wait=0.0)
        p1, t1 = await queue_waiter(router, "p1")

        await router._reconcile()
        assert router._claim is not None
        assert router._claim.program_id == "p1"

        await cleanup(router, t1)
    run(body())


# -----------------------------------------------------------------------------
# 5. Audit pin: claim existence must never depend on which clock reads it
# -----------------------------------------------------------------------------

def test_stale_pass_now_agrees_with_fresh_clock_on_claim_existence():
    """Audit pin (min-wait cycle 1): _demote_to_fit computes reclaim units
    from _claim_snapshot(now) with the PASS-level now while its capacity
    view (_placement_capacity) reads fresh time.time(). When the min-wait
    gate lived inside _claim_eligible, an owner whose wait crossed the
    threshold between those two reads made the stale read say "no claim"
    (base reclaim units) while the fresh read enforced the protected floor
    — overestimating reclaim and demoting victims without placing the
    candidate. Existence is state-only now: both reads must agree, and the
    claim-aware units must make the infeasible swap demote NOTHING."""
    async def body():
        min_wait = 10.0
        router = make_router(
            capacity=10_000,
            victim_policy="idleness",
            acting_token_weight=0.5,  # real reclaim = half the counted weight
            memory_claim_min_wait=min_wait,
        )
        url = "http://backend0"
        b0 = router.backends[url]

        # Two fresh-ACTING tool-callers: decayed weight ~= full tokens, but
        # a demotion only returns tool_coefficient x tokens of REAL space.
        victims = []
        for pid in ("v1", "v2"):
            v = add_program(router, pid, tokens=2000,
                            status=ProgramStatus.ACTING, backend_url=url)
            v.acting_since = time.time()
            v.step_windows.append([0.1, 30.0])  # idle enough to be a victim
            victims.append(v)
        add_program(router, "occ", tokens=4000,
                    status=ProgramStatus.REASONING, backend_url=url)

        # Claim owner whose wait crossed min_wait AFTER the pass captured
        # its now but BEFORE the fresh reads inside _demote_to_fit.
        owner = add_program(router, "owner", tokens=4900,
                            status=ProgramStatus.REASONING)
        owner.state = ProgramState.PAUSED
        owner.waiting_event = asyncio.Event()
        router._add_to_global_waiting_queue_sync("owner", owner, backend=b0)
        fresh = time.time()
        owner.wait_starts[object()] = fresh - (min_wait + 0.2)
        t_pass = fresh - 1.0  # wait(t_pass) = 9.2 < 10 <= wait(fresh)
        router._claim = MemoryClaim(program_id="owner", backend_url=url,
                                    started_at=fresh)

        stale = router._claim_snapshot(t_pass)
        assert stale is not None, (
            "stale-now snapshot disagreed with the fresh clock about the "
            "claim's existence")
        assert router._claim_snapshot() is not None

        # Non-owner swap candidate the claim floor makes infeasible: the
        # preflight must see the claim-aware min(counted, real) units and
        # demote nothing (never demote-without-placing).
        cand = add_program(router, "cand", tokens=2400,
                           status=ProgramStatus.REASONING)
        cand.state = ProgramState.PAUSED
        target = router._demote_to_fit(
            cand, cand.total_tokens + BUFFER_PER_PROGRAM, t_pass, [b0])
        assert target is None
        for v in victims:
            assert v.state == ProgramState.ACTIVE, (
                f"{v.program_id} was demoted without placing the candidate")

        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# 6. Constructor validation
# -----------------------------------------------------------------------------

def test_min_wait_validation():
    for bad in (-1.0, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValueError):
            MultiBackendRouter(["http://backend0"], memory_claim_min_wait=bad)
    for ok in (0.0, 8.0, 10.0):
        MultiBackendRouter(["http://backend0"], memory_claim_min_wait=ok)
