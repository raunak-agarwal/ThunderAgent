"""Memory-claim internal floor cap (CLAIM_FLOOR_MAX_FRAC = 0.9).

protected(w) is clamped to 0.9 x the target's total capacity, so however
long the owner waits, 10% of the backend stays contestable by non-owners —
a huge claim can never wall off an entire replica. The owner's own
admission condition (real free >= need) is deliberately NOT capped: an
owner needing more than the cap is admitted via natural churn (or
demote-to-admit) beyond it. This is an internal backstop, not a flag: the
old --memory-claim-max-frac never bound at its 0.75 launch value across a
full day of C48 runs, so it was folded into the §7c consolidation.
"""
import asyncio

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import CLAIM_FLOOR_MAX_FRAC


PAYLOAD = {"messages": [{"role": "user", "content": "hello world"}]}
URL = "http://backend0"

# Far past the growing fence's closure point (halflife*log2(need) is ~66s
# for the needs used here at the default halflife of 5): the uncapped
# protected level would be the full need.
FULL_WAIT = 1_000.0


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


def test_protected_clamped_to_internal_backstop():
    """An owner needing 9,400 of a 10,000-token backend, waited far past
    the fence's closure: uncapped protected would be the full 9,400, the
    internal 0.9 backstop must clamp it to 9,000."""
    async def body():
        assert CLAIM_FLOOR_MAX_FRAC == 0.9  # the pin this file exists for
        router = make_router(capacity=10_000)
        add_program(router, "blocker", tokens=9_890,
                    status=ProgramStatus.REASONING, backend_url=URL)
        owner, t_owner = await queue_waiter(router, "owner", tokens=9_300)
        age_wait(owner, FULL_WAIT)

        await router._reconcile()
        snap = router._claim_snapshot()
        assert snap is not None
        assert snap.need == 9_300 + BUFFER_PER_PROGRAM
        assert snap.protected == 9_000

        await cleanup(router, t_owner)
    run(body())


def test_owner_admission_not_capped():
    """Free capacity above the 9,000 cap but below need must NOT admit the
    owner (the admission condition stays real free >= need); once churn
    frees the full need, the owner is admitted normally."""
    async def body():
        router = make_router(capacity=10_000)
        add_program(router, "b1", tokens=550,
                    status=ProgramStatus.REASONING, backend_url=URL)
        add_program(router, "b2", tokens=9_240,
                    status=ProgramStatus.REASONING, backend_url=URL)
        # free = 10000 - 650 - 9340 = 10 -> owner queues
        owner, t_owner = await queue_waiter(router, "owner", tokens=9_300)
        age_wait(owner, FULL_WAIT)
        await router._reconcile()
        assert router._claim is not None

        await router.release_program("b2")  # free -> 9350: >= cap, < need
        await router._reconcile()
        assert not t_owner.done(), "owner admitted below its full need"

        await router.release_program("b1")  # free -> 10000 >= need 9400
        await router._reconcile()
        await asyncio.sleep(0.05)
        assert t_owner.done()
        assert owner.state == ProgramState.ACTIVE
        assert router.claims_satisfied == 1

        await cleanup(router, t_owner)
    run(body())


def test_below_backstop_uncapped():
    """A need below 0.9 x capacity is never clamped: protected reaches the
    full need at long waits, exactly as before the consolidation."""
    async def body():
        router = make_router(capacity=10_000)
        add_program(router, "blocker", tokens=9_890,
                    status=ProgramStatus.REASONING, backend_url=URL)
        owner, t_owner = await queue_waiter(router, "owner", tokens=4_900)
        age_wait(owner, FULL_WAIT)

        await router._reconcile()
        snap = router._claim_snapshot()
        assert snap is not None
        assert snap.protected == snap.need == 4_900 + BUFFER_PER_PROGRAM

        await cleanup(router, t_owner)
    run(body())
