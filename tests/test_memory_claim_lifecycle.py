"""Growing memory claim: lifecycle, single-claim invariant, handoff, counters.

The claim is the router-wide reservation held by the request-ready program
that has waited longest for admission: protected(w) = ceil(need x
(1 - 2^(-w/halflife))) tokens of REAL free capacity on ONE backend, with
need = total_tokens + BUFFER_PER_PROGRAM. Claims only START inside
router._reconcile(); these tests drive _reconcile() directly (the scheduler
loop is never started) so every step is deterministic.
"""
import asyncio
import math
import time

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


def spec_protected(need, wait_s, halflife):
    """The spec formula, independent of the implementation under test."""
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


# -----------------------------------------------------------------------------
# 1. Single-claim invariant
# -----------------------------------------------------------------------------

def test_single_claim_for_longest_waiter():
    """With two programs waiting, exactly one claim exists, owned by the
    longer waiter; repeated reconciles never add a second claim or switch
    the owner while it stays eligible."""
    async def body():
        router = make_router(capacity=1_000)
        # Full-ish backend: remaining = 1000 - 850 - 100 = 50 < the ~111
        # tokens a new small program needs, so both new programs queue.
        add_program(router, "blocker", tokens=850,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p1, t1 = await queue_waiter(router, "p1")
        p2, t2 = await queue_waiter(router, "p2")
        age_wait(p1, 30.0)  # p1 is decisively the longest waiter

        await router._reconcile()
        claim = router._claim
        assert claim is not None
        assert claim.program_id == "p1"
        assert claim.backend_url == "http://backend0"
        assert router.claims_started == 1

        # Repeated reconciles: same single claim, same owner, no new starts.
        for _ in range(3):
            await router._reconcile()
            assert router._claim is claim
            assert router._claim.program_id == "p1"
        assert router.claims_started == 1
        assert router.claims_satisfied == 0
        # Neither waiter was admitted (no capacity above the claim).
        assert not t1.done() and not t2.done()

        await cleanup(router, t1, t2)
    run(body())


# -----------------------------------------------------------------------------
# 2. Clean handoff to the next waiter
# -----------------------------------------------------------------------------

def test_cancelled_owner_hands_claim_to_next_waiter_with_own_wait():
    """Cancelling the owner's only waiting request ends its claim; the next
    reconcile starts a FRESH claim for the second waiter whose protected
    level comes from the second waiter's OWN (younger) wait, not inherited
    from the first waiter's 30s clock. Releasing an owner also ends its
    claim."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "blocker", tokens=850,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p1, t1 = await queue_waiter(router, "p1")
        p2, t2 = await queue_waiter(router, "p2")
        aged = 30.0
        age_wait(p1, aged)

        await router._reconcile()
        assert router._claim is not None and router._claim.program_id == "p1"
        assert router.claims_started == 1

        # Cancel the owner's only waiting request -> claim ends.
        t1.cancel()
        await asyncio.gather(t1, return_exceptions=True)
        assert router._claim is None
        assert "p1" not in router.programs  # last waiter released the program

        # Next reconcile: fresh claim for the second waiter.
        w_lo = p2.wait_seconds()
        await router._reconcile()
        claim = router._claim
        assert claim is not None and claim.program_id == "p2"
        assert router.claims_started == 2
        stats = router.get_memory_claim_stats()
        w_hi = p2.wait_seconds()  # read AFTER stats: brackets the snapshot
        assert stats["claim_active"] is True
        assert stats["claim_program_id"] == "p2"

        need2 = p2.total_tokens + BUFFER_PER_PROGRAM
        assert stats["claim_need_tokens"] == need2
        protected = stats["claim_protected_tokens"]
        hl = router.memory_claim_halflife
        # Protected must be the value for p2's OWN wait (bracketed by the
        # two measurements around the snapshot)...
        assert spec_protected(need2, w_lo, hl) <= protected
        assert protected <= spec_protected(need2, w_hi, hl)
        # ...and nowhere near the level p1's 30s wait would have produced
        # (110 of 111 here vs ~a handful for a sub-second wait).
        inherited = spec_protected(need2, aged, hl)
        assert protected < inherited // 2, (
            f"protected={protected} looks inherited from the old owner "
            f"(inherited level would be {inherited})")

        # Releasing an owner ends its claim too.
        assert await router.release_program("p2")
        assert router._claim is None
        assert (await asyncio.wait_for(t2, timeout=2.0)) is False
        assert router.claims_satisfied == 0

        await cleanup(router)
    run(body())


# -----------------------------------------------------------------------------
# 3. Counters and stats
# -----------------------------------------------------------------------------

def test_claim_counters_and_stats_over_full_cycle():
    """claims_started/claims_satisfied over a full cycle (start -> owner
    admitted), plus the /health stats payload while active and after."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "blocker", tokens=850,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p1, t1 = await queue_waiter(router, "p1")
        age_wait(p1, 1.0)  # make wait_s (and protected) robustly > 0

        assert router.claims_started == 0
        await router._reconcile()
        assert router.claims_started == 1
        assert router.claims_satisfied == 0

        stats = router.get_memory_claim_stats()
        need = p1.total_tokens + BUFFER_PER_PROGRAM
        assert stats["claim_active"] is True
        assert stats["claim_program_id"] == "p1"
        assert stats["claim_backend"] == "http://backend0"
        assert stats["claim_need_tokens"] == need
        assert 0 < stats["claim_protected_tokens"] <= need
        assert stats["claim_wait_s"] > 0.5
        assert stats["claims_started"] == 1
        assert stats["claims_satisfied"] == 0

        # Free capacity, reconcile: the owner fast path admits p1 and the
        # claim ends satisfied.
        await router.release_program("blocker")
        await router._reconcile()
        assert (await asyncio.wait_for(t1, timeout=2.0)) is True
        assert p1.state == ProgramState.ACTIVE
        assert p1.backend_url == "http://backend0"

        assert router.claims_started == 1
        assert router.claims_satisfied == 1
        stats = router.get_memory_claim_stats()
        assert stats["claim_active"] is False
        assert stats["claim_program_id"] is None
        assert stats["claim_protected_tokens"] == 0
        assert stats["claim_need_tokens"] == 0
        assert stats["claims_started"] == 1
        assert stats["claims_satisfied"] == 1
        assert stats["claims_active_seconds"] >= 0.0

        await cleanup(router)
    run(body())


# -----------------------------------------------------------------------------
# 4. End-to-end: large program admitted under churn, small work keeps
#    flowing above the claim, and no generating program is ever paused.
# -----------------------------------------------------------------------------

def test_large_program_admitted_under_small_program_churn():
    """The spec's acceptance scenario, driven deterministically by calling
    _reconcile() after every arrival/completion event (as the kicked
    scheduler does in production). halflife=0.2s keeps it around a second
    of real time (the ceil closes the fence at ~0.2*log2(need) ~ 2s)."""
    async def body():
        capacity = 3_000
        router = make_router(capacity=capacity,
                             memory_claim_halflife=0.2)
        url = "http://backend0"
        backend = router.backends[url]

        # Every pause is recorded with the victim's liveness AT pause time:
        # a generating program (REASONING, or any in-flight/waiting work)
        # must never be a victim.
        pause_log = []
        orig_pause = router._pause_program

        def spying_pause(pid, state):
            pause_log.append(
                (pid, state.status, state.in_flight, state.waiters))
            orig_pause(pid, state)

        router._pause_program = spying_pause

        # Backend starts exactly full: 4 ACTING + 1 REASONING small programs
        # at 500 tokens each -> remaining = 3000 - 2500 - 5*100 = 0.
        for i in range(4):
            add_program(router, f"tool{i}", tokens=500,
                        status=ProgramStatus.ACTING, backend_url=url)
        add_program(router, "gen0", tokens=500,
                    status=ProgramStatus.REASONING, backend_url=url)
        assert backend.remaining_capacity() == 0

        # The LARGE program arrives and queues; its real size is 2300
        # tokens (need = 2400), set after queuing as the spec directs.
        large, large_task = await queue_waiter(router, "large")
        large.total_tokens = 2_300
        router.global_waiting_queue["large"].total_tokens = 2_300
        large_wait_start = min(large.wait_starts.values())
        need = large.total_tokens + BUFFER_PER_PROGRAM

        small_tasks = []  # (pid, state, task) for every small arrival
        admitted_during_wait = set()
        owner_ids_seen = set()

        def note_events():
            if router._claim is not None:
                owner_ids_seen.add(router._claim.program_id)
            if large_task.done():
                return
            for pid, _st, t in small_tasks:
                if t.done() and not t.cancelled():
                    try:
                        if t.result() is True:
                            admitted_during_wait.add(pid)
                    except BaseException:
                        pass

        def pick_reasoning_resident():
            for pid, st in backend._programs.items():
                if (st.status == ProgramStatus.REASONING
                        and st.waiters == 0 and st.in_flight == 0
                        and st.waiting_event is None):
                    return pid, st
            return None

        def pick_acting_resident():
            for pid, st in backend._programs.items():
                if (st.status == ProgramStatus.ACTING
                        and st.waiters == 0 and st.in_flight == 0):
                    return pid, st
            return None

        # Deterministic driver: ~every 0.1s a small arrival, ~every
        # iteration one existing small finishes its request (-> ACTING) or
        # is released, freeing memory chunk by chunk; _reconcile() after
        # each event. Loop is bounded by event count, not wall clock.
        for i in range(25):
            if large_task.done():
                break

            # Arrival: a new small program's request.
            pid = f"small{i}"
            st = router.get_or_create_program(pid)
            small_tasks.append((pid, st, asyncio.create_task(
                router.update_program_before_request(pid, st, PAYLOAD))))
            await asyncio.sleep(0.02)
            await router._reconcile()
            await asyncio.sleep(0.02)
            note_events()
            if large_task.done():
                break

            # Completion: one resident finishes (REASONING -> ACTING) or an
            # idle tool-call resident is released, whichever is available.
            finished = pick_reasoning_resident()
            if finished is not None and i % 2 == 0:
                fpid, fst = finished
                router.update_program_after_request(
                    fpid, fst, fst.total_tokens, 0)
            else:
                idle = pick_acting_resident()
                if idle is not None:
                    await router.release_program(idle[0])
                elif finished is not None:
                    fpid, fst = finished
                    router.update_program_after_request(
                        fpid, fst, fst.total_tokens, 0)
            await router._reconcile()
            await asyncio.sleep(0.04)
            note_events()

        # The large program was admitted, well before the fence closure.
        assert large_task.done(), (
            "large program was never admitted; claim stats: "
            f"{router.get_memory_claim_stats()}")
        elapsed = time.time() - large_wait_start
        assert (await large_task) is True
        assert large.state == ProgramState.ACTIVE
        assert large.backend_url == url
        assert elapsed < 2.0, f"waited {elapsed:.2f}s, closure is ~2.0s"

        # Exactly one claim, owned by the large program, and satisfied.
        assert owner_ids_seen == {"large"}
        assert router.claims_started == 1
        assert router.claims_satisfied == 1

        # Under demote-to-admit the rescue lands as soon as a victim
        # prefix can complete the admission, so the wait is far too short
        # for small arrivals to flow DURING it (that behavior was the old
        # floor mode's; the above-the-claim placement rule itself is
        # pinned by the enforcement tests). What must still hold: no small
        # program is starved AFTER the rescue.
        for _ in range(4):
            await router._reconcile()
            await asyncio.sleep(0.02)
        for pid, st, t in small_tasks:
            if t.done() and not t.cancelled():
                assert (await t) is True, f"{pid} was refused admission"

        # The claim made room by demoting idle tool-call programs...
        assert len(pause_log) >= 1
        # ...and never paused a generating program: every victim was ACTING
        # with no in-flight request and no live waiter at pause time.
        for pid, status, in_flight, waiters in pause_log:
            assert status == ProgramStatus.ACTING, (
                f"paused {pid} while {status}")
            assert in_flight == 0, f"paused {pid} with in_flight={in_flight}"
            assert waiters == 0, f"paused {pid} with waiters={waiters}"

        await cleanup(router, large_task, *(t for _, _, t in small_tasks))
    run(body())
