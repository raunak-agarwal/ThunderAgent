"""Memory-claim demotion policy (--memory-claim-demotion floor|admit).

"floor" (default, the original behavior): while a claim is active, demote
tool-call residents until REAL free capacity covers protected(w), banking
freed memory even when the owner cannot yet fit. "admit": demote the
shortest victim-policy-order prefix whose combined REAL reclaim
(tool_coefficient x tokens + BUFFER each) completes the owner's admission in
the same reconcile pass — and demote NOBODY when no prefix suffices, so no
eviction ever merely feeds the floor and requeues work. Claims only start
inside router._reconcile(); these tests drive _reconcile() directly.
"""
import asyncio
import time

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler import MultiBackendRouter


PAYLOAD = {"messages": [{"role": "user", "content": "hello world"}]}


def run(coro):
    return asyncio.run(coro)


def add_program(router, program_id, *, tokens, status, backend_url=None,
                acting_age=0.0):
    """Register a program directly on a backend, bypassing the HTTP path."""
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.status = status
    if status == ProgramStatus.ACTING:
        state.acting_since = time.time() - acting_age
    if backend_url is not None:
        state.backend_url = backend_url
        router.backends[backend_url].register_program(program_id, state)
    return state


def age_wait(state, seconds):
    for k in list(state.wait_starts):
        state.wait_starts[k] -= seconds


async def queue_waiter(router, program_id, *, tokens, payload=PAYLOAD):
    """Queue a new program's request against a full backend and pin its
    token count on both the program and its queue entry."""
    state = router.get_or_create_program(program_id)
    task = asyncio.create_task(
        router.update_program_before_request(program_id, state, payload))
    await asyncio.sleep(0.05)
    assert program_id in router.global_waiting_queue, (
        f"{program_id} was admitted directly; expected it to queue")
    state.total_tokens = tokens
    router.global_waiting_queue[program_id].total_tokens = tokens
    return state, task


async def cleanup(router, *tasks):
    for t in tasks:
        t.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)
    await router.client.aclose()


URL = "http://backend0"


# -----------------------------------------------------------------------------
# 1. admit: exact prefix demoted, owner admitted in the same pass
# -----------------------------------------------------------------------------

def test_admit_demotes_exact_prefix_and_admits_same_pass():
    """Victims are taken in victim-policy order (size: smallest first) only
    until real free + reclaim covers the owner's need: v3(1000) + v1(1400)
    suffice, so v2(1500) must survive and the owner must be resumed within
    the SAME reconcile via the fast path."""
    async def body():
        router = make_router(capacity=10_000,
                             memory_claim_demotion="admit")
        add_program(router, "occ", tokens=5_688,
                    status=ProgramStatus.REASONING, backend_url=URL)
        v3 = add_program(router, "v3", tokens=1_000,
                         status=ProgramStatus.ACTING, backend_url=URL)
        v1 = add_program(router, "v1", tokens=1_400,
                         status=ProgramStatus.ACTING, backend_url=URL)
        v2 = add_program(router, "v2", tokens=1_500,
                         status=ProgramStatus.ACTING, backend_url=URL)
        # free = 10000 - 5788 - 1100 - 1500 - 1600 = 12 < any new program

        owner, t_owner = await queue_waiter(router, "owner", tokens=2_500)
        # need = 2600; free 12 + v3 (1100) = 1112 short; + v1 (1500) = 2612 ok

        await router._reconcile()
        await asyncio.sleep(0.05)

        assert v3.state == ProgramState.PAUSED
        assert v1.state == ProgramState.PAUSED
        assert v2.state == ProgramState.ACTIVE, "v2 was demoted needlessly"
        assert owner.state == ProgramState.ACTIVE
        assert owner.backend_url == URL
        assert t_owner.done(), "owner not admitted in the same pass"
        assert router.claims_satisfied == 1
        assert router._claim is None

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 2. admit: infeasible -> demote NOBODY
# -----------------------------------------------------------------------------

def test_admit_demotes_nothing_when_evictions_cannot_admit():
    """When even every eligible victim's reclaim cannot fit the owner, no
    one is demoted (the eviction would only requeue work), repeatedly."""
    async def body():
        router = make_router(capacity=10_000,
                             memory_claim_demotion="admit")
        add_program(router, "occ", tokens=7_888,
                    status=ProgramStatus.REASONING, backend_url=URL)
        v1 = add_program(router, "v1", tokens=1_000,
                         status=ProgramStatus.ACTING, backend_url=URL)
        v2 = add_program(router, "v2", tokens=800,
                         status=ProgramStatus.ACTING, backend_url=URL)
        # free = 12; max reclaim = 1100 + 900 -> 2012 < need below

        owner, t_owner = await queue_waiter(router, "owner", tokens=4_900)
        age_wait(owner, 30.0)  # protected would be ~98% of 5000 under floor

        for _ in range(3):
            await router._reconcile()
            assert v1.state == ProgramState.ACTIVE
            assert v2.state == ProgramState.ACTIVE
        assert router._claim is not None  # claim persists, waiting on churn
        assert not t_owner.done()

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 3. floor (default) contrast: same infeasible layout DOES demote
# -----------------------------------------------------------------------------

def test_floor_default_still_demotes_toward_floor():
    """Default 'floor' preserves the original branch behavior on the exact
    layout of test 2: victims are demoted toward protected(w) even though
    the owner still cannot be admitted."""
    async def body():
        router = make_router(capacity=10_000)  # demotion defaults to floor
        add_program(router, "occ", tokens=7_888,
                    status=ProgramStatus.REASONING, backend_url=URL)
        v1 = add_program(router, "v1", tokens=1_000,
                         status=ProgramStatus.ACTING, backend_url=URL)
        v2 = add_program(router, "v2", tokens=800,
                         status=ProgramStatus.ACTING, backend_url=URL)

        owner, t_owner = await queue_waiter(router, "owner", tokens=4_900)
        age_wait(owner, 30.0)

        await router._reconcile()
        assert v1.state == ProgramState.PAUSED
        assert v2.state == ProgramState.PAUSED
        assert not t_owner.done()  # freed 2012 < need 5000: not admitted

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 4. admit: generating residents are never victims
# -----------------------------------------------------------------------------

def test_admit_never_touches_generating_programs():
    """Residents with an in-flight request or a live waiter are not
    eligible victims even when evicting either one would fit the owner."""
    async def body():
        router = make_router(capacity=10_000,
                             memory_claim_demotion="admit")
        add_program(router, "occ", tokens=5_600,
                    status=ProgramStatus.REASONING, backend_url=URL)
        g1 = add_program(router, "g1", tokens=2_000,
                         status=ProgramStatus.ACTING, backend_url=URL)
        g1.in_flight = 1
        g2 = add_program(router, "g2", tokens=2_100,
                         status=ProgramStatus.ACTING, backend_url=URL)
        g2.waiters = 1
        # free = 10000 - 5700 - 2100 - 2200 = 0; evicting either (2100 or
        # 2200 real) would cover need = 2000 — but neither may be touched.

        owner, t_owner = await queue_waiter(router, "owner", tokens=1_900)

        for _ in range(3):
            await router._reconcile()
            assert g1.state == ProgramState.ACTIVE
            assert g2.state == ProgramState.ACTIVE
        assert not t_owner.done()

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 5. Audit pin: float reclaim estimate vs the backend's truncated booking
# -----------------------------------------------------------------------------

def test_admit_preflight_immune_to_truncation_boundary():
    """Audit pin (C1 cycle 1): with tool_coefficient=0.35 a 1340-token
    victim's float reclaim (0.35*1340 + 100 = 569.0) rounds up across the
    integer boundary while the backend's aggregate int() booking frees
    only 568 — the unguarded preflight demoted the victim and the owner
    fast path then missed its need=569 by one token (eviction bought no
    admission). The 1-token margin must reject the prefix and demote
    NOBODY."""
    async def body():
        router = make_router(capacity=710,
                             acting_token_weight=0.35,
                             memory_claim_demotion="admit")
        add_program(router, "occ", tokens=42,
                    status=ProgramStatus.REASONING, backend_url=URL)
        v = add_program(router, "v", tokens=1_340,
                        status=ProgramStatus.ACTING, backend_url=URL)
        # free = 710 - int(42 + 0.35*1340) - 200 = 0

        owner, t_owner = await queue_waiter(router, "owner", tokens=469)
        # need = 569 <= capacity 710, so the claim starts

        for _ in range(3):
            await router._reconcile()
            assert v.state == ProgramState.ACTIVE, (
                "victim demoted although its truncated reclaim cannot "
                "cover the owner's need")
        assert not t_owner.done()

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 6. Constructor validation
# -----------------------------------------------------------------------------

def test_demotion_flag_validation():
    for bad in ("", "both", "ADMIT", None):
        with pytest.raises((ValueError, TypeError)):
            MultiBackendRouter(["http://backend0"], memory_claim_demotion=bad)
    for ok in ("floor", "admit"):
        MultiBackendRouter(["http://backend0"], memory_claim_demotion=ok)
