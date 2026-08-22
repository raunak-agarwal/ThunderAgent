"""Growing memory claim: wait clock, protected(w) math, and config validation.

Spec pinned here:
- Tool time not counted: the wait clock only runs while a request is
  actually held (resume queue or weight-sync barrier), never during the
  tool gap between requests.
- Barrier time counted: a request parked at the weight-sync barrier is
  waiting from the client's view, so its clock runs there too.
- Sibling minimum: several requests of one program can wait at once; the
  program's wait is measured from the OLDEST live timestamp.
- Cancellation removes only its own timestamp, so a new request never
  inherits a dead request's age.
- protected(w) = ceil(need x (1 - 2^(-w/halflife))), clamped to need; the
  ceil closes the asymptote, so protected == need exactly once
  need x 2^(-w/halflife) < 1, i.e. w > halflife x log2(need).
- --memory-claim 0 disables the whole feature (no wait clock, no claim,
  admission behavior identical to the no-claim scheduler); halflife 0 now
  means an INSTANT full-size fence, not "off".
"""
import asyncio
import math
import time

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.program import ProgramState, ProgramStatus


PAYLOAD = {"messages": [{"role": "user", "content": "hello world"}]}


def run(coro):
    return asyncio.run(coro)


def add_program(router, program_id, *, tokens, status, backend_url=None, acting_age=0.0):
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


# -----------------------------------------------------------------------------
# Wait clock
# -----------------------------------------------------------------------------

def test_tool_time_not_counted_in_wait_clock():
    """A program executing a tool call has no wait-clock entry; when its next
    request arrives and must queue, the wait starts at that arrival — the
    (possibly long) tool gap before it must not inflate the claim's growth."""
    async def body():
        router = make_router(capacity=1_000)
        p1 = add_program(router, "p1", tokens=100, status=ProgramStatus.REASONING,
                         backend_url="http://backend0")
        p1.step_count = 1

        # The request finishes: program transitions to ACTING (tool gap).
        router.update_program_after_request("p1", p1, total_tokens=100)
        assert p1.status == ProgramStatus.ACTING
        # No pending request -> no wait-clock entry during the tool gap.
        assert p1.wait_starts == {}

        # Simulate a LONG tool call (age the acting interval, no real sleep),
        # then the scheduler demotes the idle tool-call resident and a big
        # program fills the backend while p1 is off-GPU.
        p1.acting_since -= 300.0
        router._pause_program("p1", p1)
        add_program(router, "big", tokens=990, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        # The NEXT request arrives and has to wait for resume (backend full).
        task = asyncio.create_task(
            router.update_program_before_request("p1", p1, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()
        assert len(p1.wait_starts) == 1
        # The clock started at the new arrival: seconds, not the 300s tool
        # gap. This is the spec point — tool time is never counted.
        assert p1.wait_seconds() < 1.0

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_barrier_wait_counts_and_clears_on_admission():
    """A request held at the weight-sync barrier is waiting from the client's
    view, so the wait clock runs there; admission removes the entry."""
    async def body():
        router = make_router()
        await router.begin_weight_sync()
        p1 = router.get_or_create_program("p1")
        task = asyncio.create_task(
            router.update_program_before_request("p1", p1, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()
        # Barrier time counts: the entry is live while parked at the barrier.
        assert len(p1.wait_starts) == 1

        await router.end_weight_sync()
        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok is True
        # Admission removed exactly this request's timestamp: an admitted
        # program must not look like it is still waiting.
        assert p1.wait_starts == {}
        assert p1.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_sibling_wait_is_measured_from_oldest_timestamp():
    """Several requests of one program wait at once; the program's wait is
    now - OLDEST live timestamp, whichever entry that is."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "big", tokens=950, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p2 = router.get_or_create_program("p2")
        task1 = asyncio.create_task(
            router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.03)
        assert len(p2.wait_starts) == 1
        task2 = asyncio.create_task(
            router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.03)
        assert len(p2.wait_starts) == 2

        # Age the entries (mutate, never real-sleep): first waiter 10s old,
        # second 4s old. The program's wait must track the oldest.
        tok_a, tok_b = list(p2.wait_starts)
        p2.wait_starts[tok_a] -= 10.0
        p2.wait_starts[tok_b] -= 4.0
        assert p2.oldest_wait_start() == p2.wait_starts[tok_a]
        assert 10.0 <= p2.wait_seconds() < 11.0

        # If the OTHER sibling becomes the elder, the minimum follows it.
        p2.wait_starts[tok_b] -= 20.0
        assert p2.oldest_wait_start() == p2.wait_starts[tok_b]
        assert 24.0 <= p2.wait_seconds() < 25.0

        for t in (task1, task2):
            t.cancel()
        await asyncio.gather(task1, task2, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_cancelled_sibling_removes_only_its_own_timestamp():
    """Cancelling the OLDEST waiter removes only its own entry: the program's
    wait drops to the younger sibling's age (no inherited seniority), and the
    program survives because a sibling is still waiting."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "big", tokens=950, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p2 = router.get_or_create_program("p2")
        task1 = asyncio.create_task(
            router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.03)
        first_token = next(iter(p2.wait_starts))
        task2 = asyncio.create_task(
            router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.03)
        assert len(p2.wait_starts) == 2

        # Make the first request clearly the elder, then kill it.
        p2.wait_starts[first_token] -= 30.0
        assert p2.wait_seconds() >= 30.0
        task1.cancel()
        await asyncio.gather(task1, return_exceptions=True)

        # Only the dead request's entry is gone; the sibling keeps its own
        # young timestamp — nobody inherits the cancelled request's 30s.
        assert len(p2.wait_starts) == 1
        assert first_token not in p2.wait_starts
        assert p2.wait_seconds() < 1.0
        # With a sibling still waiting the program must survive (only the
        # last waiter of a program with no in-flight requests releases it).
        assert router.programs.get("p2") is p2
        assert p2.waiters == 1

        task2.cancel()
        await asyncio.gather(task2, return_exceptions=True)
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# protected(w) math
# -----------------------------------------------------------------------------

def test_protected_tokens_curve():
    """protected(w) = ceil(need x (1 - 2^(-w/halflife))): 0 at w=0, monotone,
    capped at need, and closed by the ceil — protected == need exactly once
    need x 2^(-w/halflife) < 1 (w > halflife x log2(need)), so the full
    requirement is protected in bounded time with no snap parameter."""
    async def body():
        router = make_router()  # default halflife=5
        need = 1_000

        assert router._protected_tokens(need, 0.0) == 0
        assert router._protected_tokens(0, 30.0) == 0  # nothing needed
        # Hand-computed point: w == halflife protects exactly half.
        assert router._protected_tokens(need, 5.0) == math.ceil(need * 0.5) == 500
        assert router._protected_tokens(need, 10.0) == math.ceil(need * 0.75) == 750

        # Monotone in w and never above need.
        samples = [router._protected_tokens(need, w)
                   for w in (0.0, 0.5, 1.0, 2.5, 5.0, 10.0, 20.0, 40.0, 59.9)]
        assert samples == sorted(samples)
        assert all(0 <= v <= need for v in samples)

        # The ceil closes the asymptote: halflife x log2(need) is ~49.83s
        # here, so one token is still uncovered at 49s and the full need is
        # protected from 50s on — no separate max-wait snap required.
        assert router._protected_tokens(need, 49.0) == need - 1
        assert router._protected_tokens(need, 50.0) == need
        assert router._protected_tokens(need, 1e9) == need
        await router.client.aclose()
    run(body())


def test_halflife_zero_is_instant_fence():
    """halflife 0 no longer means "off": with the feature enabled it makes
    the fence full-size the moment the claim exists — protected == need at
    any positive wait, with no growth phase."""
    async def body():
        router = make_router(memory_claim_halflife=0, capacity=1_000)
        assert router.memory_claim_enabled is True
        assert router._protected_tokens(500, 0.001) == 500
        assert router._protected_tokens(500, 1e9) == 500
        assert router._protected_tokens(500, 0.0) == 0   # no claim, no fence
        assert router._protected_tokens(0, 5.0) == 0     # nothing needed

        # End to end: a just-queued waiter's claim starts on the first
        # reconcile and immediately protects its full need.
        add_program(router, "big", tokens=850, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        p2 = router.get_or_create_program("p2")
        task = asyncio.create_task(
            router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()
        p2.total_tokens = 100
        router.global_waiting_queue["p2"].total_tokens = 100

        await router._reconcile()
        snap = router._claim_snapshot()
        assert snap is not None
        assert snap.protected == snap.need == 100 + BUFFER_PER_PROGRAM

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_memory_claim_zero_disables_feature():
    """--memory-claim 0 turns the whole mechanism off: no wait clock is ever
    kept, no claim starts in a reconcile pass, and placement capacity is
    exactly the no-claim resume capacity. (The kill switch moved here from
    halflife=0 in the §7c consolidation.)"""
    async def body():
        router = make_router(memory_claim=0, capacity=1_000)
        assert router.memory_claim_enabled is False

        add_program(router, "big", tokens=950, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        p2 = router.get_or_create_program("p2")
        task = asyncio.create_task(
            router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.05)
        # The request is genuinely queued, yet no wait-clock entry exists:
        # disabled behavior must be identical to the no-claim scheduler.
        assert not task.done()
        assert p2.state == ProgramState.PAUSED
        assert p2.wait_starts == {}

        await router._reconcile()
        assert router._claim is None
        backend = router.backends["http://backend0"]
        assert router._placement_capacity(backend) == router._resume_capacity(backend)

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Constructor validation
# -----------------------------------------------------------------------------

def test_constructor_validation():
    """memory_claim and halflife must each be finite and >= 0 (the
    comparisons are written so NaN fails too). memory_claim 0 is the valid
    explicit off switch; halflife 0 is a valid instant fence; the bare
    router defaults are valid and enabled."""
    async def body():
        for kwargs in (
            {"memory_claim": -1.0},
            {"memory_claim": math.inf},
            {"memory_claim": math.nan},
            {"memory_claim_halflife": -1.0},
            {"memory_claim_halflife": math.inf},
            {"memory_claim_halflife": math.nan},
        ):
            with pytest.raises(ValueError):
                make_router(**kwargs)

        # Valid: the explicit off switch.
        router = make_router(memory_claim=0)
        assert router.memory_claim_enabled is False
        await router.client.aclose()

        # Valid: instant fence with the feature on.
        router = make_router(memory_claim=5.0, memory_claim_halflife=0)
        assert router.memory_claim_enabled is True
        await router.client.aclose()

        # The bare constructor defaults (no conftest override): threshold 5,
        # growing fence at halflife 5, feature enabled.
        from ThunderAgent.scheduler import MultiBackendRouter
        router = MultiBackendRouter(["http://backend0"])
        assert router.memory_claim == 5.0
        assert router.memory_claim_halflife == 5.0
        assert router.memory_claim_enabled is True
    run(body())
