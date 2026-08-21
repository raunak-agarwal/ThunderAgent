"""Memory-claim floor cap (--memory-claim-max-frac).

protected(w) is clamped to max_frac x the target's total capacity, so
however long the owner waits, 1 - max_frac of the backend stays contestable
by non-owners. The owner's own admission condition (real free >= need) is
deliberately NOT capped: an owner needing more than the cap is admitted via
natural churn (or demote-to-admit) beyond it. Default 1.0 = uncapped =
previous behavior.
"""
import asyncio

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler import MultiBackendRouter


PAYLOAD = {"messages": [{"role": "user", "content": "hello world"}]}
URL = "http://backend0"


def run(coro):
    return asyncio.run(coro)


def add_program(router, program_id, *, tokens, status, backend_url=None):
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.status = status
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


def test_protected_clamped_to_max_frac():
    """At a wait past max-wait the uncapped floor would be the full need
    (5000); with max_frac=0.25 on a 10k backend it must clamp to 2500."""
    async def body():
        router = make_router(capacity=10_000, memory_claim_max_frac=0.25)
        add_program(router, "blocker", tokens=9_890,
                    status=ProgramStatus.REASONING, backend_url=URL)
        owner, t_owner = await queue_waiter(router, "owner", tokens=4_900)
        age_wait(owner, 120.0)  # >= max_wait: uncapped protected == need

        await router._reconcile()
        snap = router._claim_snapshot()
        assert snap is not None
        assert snap.need == 4_900 + BUFFER_PER_PROGRAM
        assert snap.protected == 2_500

        await cleanup(router, t_owner)
    run(body())


def test_owner_admission_not_capped():
    """Free capacity above the cap but below need must NOT admit the owner
    (the admission condition stays real free >= need); once churn frees the
    full need, the owner is admitted normally."""
    async def body():
        router = make_router(capacity=10_000, memory_claim_max_frac=0.25)
        add_program(router, "b1", tokens=6_900,
                    status=ProgramStatus.REASONING, backend_url=URL)
        add_program(router, "b2", tokens=2_890,
                    status=ProgramStatus.REASONING, backend_url=URL)
        # free = 10000 - 7000 - 2990 = 10 -> owner queues
        owner, t_owner = await queue_waiter(router, "owner", tokens=4_900)
        age_wait(owner, 120.0)
        await router._reconcile()
        assert router._claim is not None

        await router.release_program("b2")  # free -> 3000: >= cap, < need
        await router._reconcile()
        assert not t_owner.done(), "owner admitted below its full need"

        await router.release_program("b1")  # free -> 10000 >= need
        await router._reconcile()
        await asyncio.sleep(0.05)
        assert t_owner.done()
        assert owner.state == ProgramState.ACTIVE
        assert router.claims_satisfied == 1

        await cleanup(router, t_owner)
    run(body())


def test_default_uncapped_preserves_behavior():
    """max_frac=1.0 (default): protected reaches the full need at long
    waits exactly as before."""
    async def body():
        router = make_router(capacity=10_000)
        add_program(router, "blocker", tokens=9_890,
                    status=ProgramStatus.REASONING, backend_url=URL)
        owner, t_owner = await queue_waiter(router, "owner", tokens=4_900)
        age_wait(owner, 120.0)

        await router._reconcile()
        snap = router._claim_snapshot()
        assert snap is not None
        assert snap.protected == snap.need == 4_900 + BUFFER_PER_PROGRAM

        await cleanup(router, t_owner)
    run(body())


def test_max_frac_validation():
    for bad in (0.0, -0.5, 1.5, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            MultiBackendRouter(["http://backend0"], memory_claim_max_frac=bad)
    for ok in (0.25, 0.75, 1.0):
        MultiBackendRouter(["http://backend0"], memory_claim_max_frac=ok)
