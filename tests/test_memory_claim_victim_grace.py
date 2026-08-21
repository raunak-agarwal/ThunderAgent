"""Claim victim grace window (--memory-claim-victim-grace).

A program that entered ACTING less than `grace` seconds ago may not be
evicted to make room for a claim owner — measured tool gaps are ~0.2s at
the median, so a fresh tool-caller is moments from its next request and
evicting it merely manufactures the next queued claimant (the cascade that
held claims active ~69% of wall in the 2026-08-21 runs). Applies to BOTH
claim demotion paths (floor loop and demote-to-admit); genuinely-away
programs stay evictable; default 0 = previous behavior (pinned by the
existing demotion tests, whose victims are all fresh).
"""
import asyncio
import time

import pytest

from conftest import make_router

from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler import MultiBackendRouter


PAYLOAD = {"messages": [{"role": "user", "content": "hello world"}]}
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


def age_wait(state, seconds):
    for k in list(state.wait_starts):
        state.wait_starts[k] -= seconds


async def queue_waiter(router, program_id, *, tokens, payload=PAYLOAD):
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


def full_backend(router):
    """Occupier + one fresh and one aged tool-caller; real free = 12."""
    add_program(router, "occ", tokens=5_588,
                status=ProgramStatus.REASONING, backend_url=URL)
    v_fresh = add_program(router, "v_fresh", tokens=2_000,
                          status=ProgramStatus.ACTING, backend_url=URL,
                          acting_age=0.0)
    v_old = add_program(router, "v_old", tokens=2_100,
                        status=ProgramStatus.ACTING, backend_url=URL,
                        acting_age=10.0)
    return v_fresh, v_old


# -----------------------------------------------------------------------------
# 1. admit mode: fresh spared, aged evicted, owner admitted same pass
# -----------------------------------------------------------------------------

def test_admit_grace_spares_fresh_evicts_aged():
    async def body():
        router = make_router(capacity=10_000,
                             memory_claim_demotion="admit",
                             memory_claim_victim_grace=3.0)
        v_fresh, v_old = full_backend(router)
        owner, t_owner = await queue_waiter(router, "owner", tokens=2_000)

        await router._reconcile()
        await asyncio.sleep(0.05)

        assert v_fresh.state == ProgramState.ACTIVE, (
            "fresh tool-caller evicted inside its grace window")
        assert v_old.state == ProgramState.PAUSED
        assert owner.state == ProgramState.ACTIVE
        assert t_owner.done()
        assert router.claims_satisfied == 1

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 2. admit mode: only fresh victims exist -> demote nobody, owner waits
# -----------------------------------------------------------------------------

def test_admit_grace_all_fresh_demotes_nothing():
    """The accepted trade of the grace window: with every tool-caller
    inside its grace window the rescue has no victims, so nothing is
    demoted and the owner keeps waiting on natural churn."""
    async def body():
        router = make_router(capacity=10_000,
                             memory_claim_demotion="admit",
                             memory_claim_victim_grace=3.0)
        add_program(router, "occ", tokens=5_588,
                    status=ProgramStatus.REASONING, backend_url=URL)
        v1 = add_program(router, "v1", tokens=2_000,
                         status=ProgramStatus.ACTING, backend_url=URL,
                         acting_age=0.0)
        v2 = add_program(router, "v2", tokens=2_100,
                         status=ProgramStatus.ACTING, backend_url=URL,
                         acting_age=1.0)
        owner, t_owner = await queue_waiter(router, "owner", tokens=2_000)

        for _ in range(3):
            await router._reconcile()
            assert v1.state == ProgramState.ACTIVE
            assert v2.state == ProgramState.ACTIVE
        assert router._claim is not None
        assert not t_owner.done()

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 3. floor mode: the grace filter applies to the headroom loop too
# -----------------------------------------------------------------------------

def test_floor_grace_spares_fresh():
    async def body():
        router = make_router(capacity=10_000,  # demotion defaults to floor
                             memory_claim_victim_grace=3.0)
        v_fresh, v_old = full_backend(router)
        owner, t_owner = await queue_waiter(router, "owner", tokens=2_000)
        age_wait(owner, 30.0)  # protected ~98% of need > real free

        await router._reconcile()
        assert v_old.state == ProgramState.PAUSED
        assert v_fresh.state == ProgramState.ACTIVE, (
            "floor loop evicted a fresh tool-caller inside its grace window")

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 4. A missing acting_since counts as old (no evidence of recent activity)
# -----------------------------------------------------------------------------

def test_missing_acting_since_is_evictable():
    async def body():
        router = make_router(capacity=10_000,
                             memory_claim_demotion="admit",
                             memory_claim_victim_grace=3.0)
        add_program(router, "occ", tokens=5_588,
                    status=ProgramStatus.REASONING, backend_url=URL)
        v_fresh = add_program(router, "v_fresh", tokens=2_000,
                              status=ProgramStatus.ACTING, backend_url=URL)
        v_none = add_program(router, "v_none", tokens=2_100,
                             status=ProgramStatus.ACTING, backend_url=URL)
        v_none.acting_since = None
        owner, t_owner = await queue_waiter(router, "owner", tokens=2_000)

        await router._reconcile()
        await asyncio.sleep(0.05)

        assert v_none.state == ProgramState.PAUSED
        assert v_fresh.state == ProgramState.ACTIVE
        assert t_owner.done()

        await cleanup(router, t_owner)
    run(body())


# -----------------------------------------------------------------------------
# 5. Constructor validation
# -----------------------------------------------------------------------------

def test_victim_grace_validation():
    for bad in (-1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            MultiBackendRouter(["http://backend0"],
                               memory_claim_victim_grace=bad)
    for ok in (0.0, 3.0):
        MultiBackendRouter(["http://backend0"], memory_claim_victim_grace=ok)
