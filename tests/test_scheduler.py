"""Scheduler behavior: admission, pause/resume, decay, release, idle lease."""
import asyncio
import contextlib
import json
import time

import pytest

from conftest import make_router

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


def add_paused_program(router, program_id, *, tokens, step_count, status,
                       origin_backend=None):
    """Place a program in the global waiting queue as the router would.

    With origin_backend the entry mimics a scheduler demotion (CPU tier,
    origin affinity); without it, a new/spilled program (waiting tier).
    """
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.step_count = step_count
    state.status = status
    state.state = ProgramState.PAUSED
    state.waiting_event = asyncio.Event()
    backend = router.backends.get(origin_backend) if origin_backend else None
    if backend is not None:
        state.origin_backend = origin_backend
    router._add_to_global_waiting_queue_sync(
        program_id, state, backend=backend, tier="cpu" if backend else "waiting")
    return state


# -----------------------------------------------------------------------------
# Admission
# -----------------------------------------------------------------------------

def test_new_program_admitted_with_capacity():
    async def body():
        router = make_router()
        state = router.get_or_create_program("p1")
        ok = await router.update_program_before_request("p1", state, PAYLOAD)
        assert ok
        assert state.backend_url == "http://backend0"
        assert state.status == ProgramStatus.REASONING
        assert "p1" in router.backends["http://backend0"]._programs
        await router.client.aclose()
    run(body())


def test_new_program_queued_when_full_then_resumed():
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "big", tokens=950, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p2 = router.get_or_create_program("p2")
        task = asyncio.create_task(router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.05)
        assert "p2" in router.global_waiting_queue
        assert p2.state == ProgramState.PAUSED

        await router.release_program("big")
        await router._greedy_resume()
        assert await asyncio.wait_for(task, timeout=2.0)
        assert p2.state == ProgramState.ACTIVE
        assert p2.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_cancelled_queued_request_releases_program():
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "big", tokens=950, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p2 = router.get_or_create_program("p2")
        task = asyncio.create_task(router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.05)
        assert "p2" in router.global_waiting_queue

        # Simulate the client disconnecting while queued.
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert "p2" not in router.programs
        assert "p2" not in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_release_during_weight_sync_refuses_request():
    """A request held by weight sync counts as a waiter (so the idle lease
    leaves it alone), but an explicit /programs/release during the hold must
    still refuse it rather than let it proceed and re-register the
    terminated object on a backend."""
    async def body():
        router = make_router()
        await router.begin_weight_sync()
        p1 = router.get_or_create_program("p1")
        task = asyncio.create_task(router.update_program_before_request("p1", p1, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()

        assert await router.release_program("p1")
        await router.end_weight_sync()

        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok is False
        assert "p1" not in router.programs
        assert "p1" not in router.backends["http://backend0"]._programs
        await router.client.aclose()
    run(body())


def test_parked_acting_entry_does_not_block_direct_admission():
    """The fairness gate holds new programs only behind request-ready queued
    work; a parked ACTING entry (no pending request) can sit in the pool
    indefinitely and must not tax every arrival a scheduler tick."""
    async def body():
        router = make_router(capacity=10_000)
        add_paused_program(router, "parked", tokens=100, step_count=3,
                           status=ProgramStatus.ACTING)
        assert router._select_backend_for_new_program(100) == "http://backend0"

        # A request-ready entry restores the FIFO gate.
        add_paused_program(router, "ready", tokens=100, step_count=2,
                           status=ProgramStatus.REASONING)
        assert router._select_backend_for_new_program(100) is None
        await router.client.aclose()
    run(body())


def test_cpu_queue_entry_does_not_block_new_admission_elsewhere():
    """Reviewer repro: a request-ready CPU candidate parked behind its full
    origin claims only that backend. It may legitimately stay queued for
    many ticks, so treating it as globally blocking taxes every unrelated
    new session a scheduler tick of TTFT while an empty replica sits idle
    (non-work-conserving fast path)."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000)
        add_program(router, "hog", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        add_paused_program(router, "p", tokens=500, step_count=3,
                           status=ProgramStatus.REASONING,
                           origin_backend="http://backend0")

        # backend1 is empty: the new program must go there NOW, not next tick.
        assert router._select_backend_for_new_program(100) == "http://backend1"
        await router.client.aclose()
    run(body())


def test_kick_wakes_scheduler_before_tick():
    """kick_scheduler() must trigger a reconcile pass immediately: the
    fairness gate's cost is one ordered pass, never the tick interval.
    (The kicked path runs _reconcile, not the metrics-scraping tick.)"""
    async def body():
        router = make_router(scheduler_interval=3600)
        ran = asyncio.Event()

        async def fake_reconcile():
            ran.set()
        router._reconcile = fake_reconcile

        await router.start()
        router.kick_scheduler()
        await asyncio.wait_for(ran.wait(), timeout=1.0)
        await router.stop()
    run(body())


def test_kick_survives_weight_sync():
    """Round-9 repro: the loop clears the wake flag and then skips the pass
    while weight sync is active — a kick consumed there must be re-issued on
    sync exit, or the queued request silently waits out the full interval."""
    async def body():
        router = make_router(scheduler_interval=3600)
        passes = []

        async def fake_reconcile():
            passes.append(1)
        router._reconcile = fake_reconcile

        await router.start()
        await router.begin_weight_sync()
        router.kick_scheduler()
        await asyncio.sleep(0.05)  # loop consumes the kick, skips the pass
        assert not passes

        await router.end_weight_sync()
        for _ in range(100):
            if passes:
                break
            await asyncio.sleep(0.01)
        assert passes  # the sync exit re-issued the consumed kick
        await router.stop()
    run(body())


def test_resumed_waiter_rechecks_weight_sync_barrier():
    """Round-11 repro: a resume signaled immediately before weight sync
    begins must not let the waiter bypass the barrier — the entry gate was
    passed long ago, so without a recheck the request is proxied mid-sync.
    Driven inline (no scheduler task) so the interleaving is exact: signal
    resume, enter sync before the waiter coroutine runs, then yield."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "hog", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        small = router.get_or_create_program("small")
        task = asyncio.create_task(
            router.update_program_before_request("small", small, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()  # queued behind the full backend

        await router.release_program("hog")
        await router._reconcile()          # resume signaled: waiter now runnable
        await router.begin_weight_sync()   # sync begins before the waiter runs
        await asyncio.sleep(0.05)          # yield to the waiter

        assert not task.done()  # held at the barrier, not proxied mid-sync
        assert small.state == ProgramState.ACTIVE  # resumed and placed, only the request is gated

        await router.end_weight_sync()
        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok
        assert small.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_back_to_back_syncs_hold_entry_barrier():
    """Round-12 repro: Event.set() completes a pending wait() irrevocably,
    so ending sync A and beginning sync B before the woken waiter runs let
    it through B's window. The barrier must re-check per generation."""
    async def body():
        router = make_router()
        await router.begin_weight_sync()

        state = router.get_or_create_program("p")
        task = asyncio.create_task(
            router.update_program_before_request("p", state, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()  # held at the entry barrier by sync A

        await router.end_weight_sync()    # wakes the waiter...
        await router.begin_weight_sync()  # ...but B begins before it runs
        await asyncio.sleep(0.05)
        assert not task.done()  # still held: generation B re-checked

        await router.end_weight_sync()
        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok
        await router.client.aclose()
    run(body())


def test_back_to_back_syncs_hold_resumed_waiter():
    """Round-12 repro at the post-resume barrier: same generation flip, for
    a waiter that was resumed into sync A and woken by A's exit."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "hog", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        small = router.get_or_create_program("small")
        task = asyncio.create_task(
            router.update_program_before_request("small", small, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()  # queued behind the full backend

        await router.release_program("hog")
        await router._reconcile()          # resume signaled
        await router.begin_weight_sync()   # sync A before the waiter runs
        await asyncio.sleep(0.05)
        assert not task.done()  # held at the post-resume barrier

        await router.end_weight_sync()    # wakes the waiter...
        await router.begin_weight_sync()  # ...but B begins before it runs
        await asyncio.sleep(0.05)
        assert not task.done()  # still held through generation B

        await router.end_weight_sync()
        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok
        assert small.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_greedy_resume_aborts_if_sync_begins_before_lock():
    """Defensive: sync beginning between the loop's check and lock
    acquisition must abort the pass — resuming would signal waiters
    straight into the sync window (safe today, load-bearing the moment a
    real await lands before the lock)."""
    async def body():
        router = make_router(capacity=1_000)
        p = add_paused_program(router, "p", tokens=100, step_count=2,
                               status=ProgramStatus.REASONING)
        await router.begin_weight_sync()
        await router._greedy_resume()
        assert p.state == ProgramState.PAUSED  # untouched during sync
        await router.end_weight_sync()
        await router._greedy_resume()
        assert p.state == ProgramState.ACTIVE
        await router.client.aclose()
    run(body())


def test_release_wakes_queued_request():
    """Round-9 repro: freed capacity must reach queued work immediately.
    A queued new request (backend full) is placed the moment the hog is
    released — by the kicked reconcile pass, not the next periodic tick."""
    async def body():
        router = make_router(capacity=1_000, scheduler_interval=3600)
        add_program(router, "hog", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        await router.start()

        small = router.get_or_create_program("small")
        task = asyncio.create_task(
            router.update_program_before_request("small", small, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()  # queued: no capacity, enqueue-kick found none

        await router.release_program("hog")
        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok
        assert small.backend_url == "http://backend0"
        await router.stop()
    run(body())


def test_step_completion_wakes_queued_request():
    """Round-9 repro: a finished step frees capacity when it pauses a marked
    program (or corrects an over-estimate downward) — queued work must be
    placed by the kicked pass, not the next periodic tick."""
    async def body():
        router = make_router(capacity=1_000, scheduler_interval=3600)
        hog = add_program(router, "hog", tokens=900, status=ProgramStatus.REASONING,
                          backend_url="http://backend0")
        await router.start()

        small = router.get_or_create_program("small")
        task = asyncio.create_task(
            router.update_program_before_request("small", small, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()

        router._mark_program_for_pause("hog", hog)
        router.update_program_after_request("hog", hog, total_tokens=900)
        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok
        assert hog.state == ProgramState.PAUSED
        await router.stop()
    run(body())


def test_sustained_kicks_do_not_starve_maintenance():
    """Round-10 repro: the old single loop's timeout restarted on every
    kick, so continuous completion/release kicks starved metrics refresh
    and lease GC indefinitely. Maintenance now runs on its own task with a
    fixed cadence that kick traffic cannot reset."""
    async def body():
        router = make_router(scheduler_interval=0.1)
        rounds = []

        async def fake_maintenance():
            rounds.append(1)
        router._maintenance_check = fake_maintenance

        await router.start()
        for _ in range(12):  # kick every 30ms for ~360ms (> 3 intervals)
            router.kick_scheduler()
            await asyncio.sleep(0.03)
        assert rounds  # maintenance ran despite continuous kicks
        await router.stop()
    run(body())


def test_kick_reconciles_while_maintenance_blocked_on_metrics():
    """Round-10 repro: with one task, a kick arriving while the periodic
    pass sat inside a slow metrics fetch (10s timeout per replica) waited
    for that I/O. The scheduler task is independent: placement must proceed
    while maintenance is blocked."""
    async def body():
        router = make_router(scheduler_interval=0.05)
        gate = asyncio.Event()

        async def blocked_fetch():
            await gate.wait()
            return True
        router.backends["http://backend0"].metrics_client.fetch_metrics = blocked_fetch

        passes = []

        async def spy_reconcile():
            passes.append(1)
        router._reconcile = spy_reconcile

        await router.start()
        await asyncio.sleep(0.12)  # maintenance is now stuck inside the fetch
        before = len(passes)
        router.kick_scheduler()
        for _ in range(100):
            if len(passes) > before:
                break
            await asyncio.sleep(0.01)
        assert len(passes) > before  # reconciled despite blocked maintenance
        gate.set()
        await router.stop()
    run(body())


def test_scheduler_pause_wakes_queued_request():
    """Round-10 repro: the overflow phase pauses an idle ACTING hog and
    frees the whole backend — but _greedy_resume had already run earlier in
    the same pass, skipping the queued small request. The pause must kick a
    follow-up reconcile that places it (fixed-point iteration), not strand
    it until the next external event."""
    async def body():
        router = make_router(capacity=1_000, scheduler_interval=3600)
        hog = add_program(router, "hog", tokens=1_000, status=ProgramStatus.ACTING,
                          backend_url="http://backend0", acting_age=5.0)
        await router.start()

        small = router.get_or_create_program("small")
        ok = await asyncio.wait_for(
            router.update_program_before_request("small", small, PAYLOAD),
            timeout=2.0)

        assert ok
        assert small.backend_url == "http://backend0"
        assert hog.state == ProgramState.PAUSED
        await router.stop()
    run(body())


def test_queued_oversized_candidate_defers_new_arrival_one_pass_not_one_tick():
    """Round-8 repro: a waiting-tier candidate that currently fits nowhere
    claims every backend, so a new arrival queues behind it — but enqueueing
    kicks the scheduler, whose ordered pass considers the elder first, skips
    it as presently unplaceable, and places the newcomer immediately. Same
    outcome the periodic tick would produce, without paying the interval.
    No metrics stubs: the kicked path must not touch the network at all."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000,
                             scheduler_interval=3600)
        # 200 tokens of headroom per backend; the elder (600) fits neither.
        add_program(router, "r0", tokens=700, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        add_program(router, "r1", tokens=700, status=ProgramStatus.REASONING,
                    backend_url="http://backend1")
        big = add_paused_program(router, "big", tokens=600, step_count=3,
                                 status=ProgramStatus.REASONING)
        await router.start()

        small = router.get_or_create_program("small")
        ok = await asyncio.wait_for(
            router.update_program_before_request("small", small, PAYLOAD),
            timeout=2.0)

        assert ok
        assert small.backend_url is not None
        assert big.state == ProgramState.PAUSED  # elder skipped, not displaced
        await router.stop()
    run(body())


def test_cpu_queue_entry_still_claims_its_origin():
    """The flip side: on the contested backend itself the queued CPU
    candidate keeps priority — a new program must not squeeze into the
    origin even when it is the least-loaded backend."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000)
        # Origin (backend0) is the least-loaded backend and has room.
        add_program(router, "r0", tokens=100, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        add_program(router, "r1", tokens=300, status=ProgramStatus.REASONING,
                    backend_url="http://backend1")
        add_paused_program(router, "p", tokens=500, step_count=3,
                           status=ProgramStatus.REASONING,
                           origin_backend="http://backend0")

        assert router._select_backend_for_new_program(100) == "http://backend1"
        await router.client.aclose()
    run(body())


def test_release_while_queued_refuses_request():
    """/programs/release on a queued new program wakes its waiter; the
    request must then be refused (503 at the route), not proxied to the
    default backend outside scheduler accounting."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "big", tokens=950, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p2 = router.get_or_create_program("p2")
        task = asyncio.create_task(router.update_program_before_request("p2", p2, PAYLOAD))
        await asyncio.sleep(0.05)
        assert "p2" in router.global_waiting_queue

        assert await router.release_program("p2")
        ok = await asyncio.wait_for(task, timeout=2.0)
        assert ok is False
        assert "p2" not in router.programs
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Pause under memory pressure
# -----------------------------------------------------------------------------

def test_pause_prefers_smallest_acting_then_marks_reasoning():
    async def body():
        router = make_router(capacity=500)
        url = "http://backend0"
        a_small = add_program(router, "a_small", tokens=200, status=ProgramStatus.ACTING,
                              backend_url=url)
        a_large = add_program(router, "a_large", tokens=400, status=ProgramStatus.ACTING,
                              backend_url=url)
        r1 = add_program(router, "r1", tokens=600, status=ProgramStatus.REASONING,
                         backend_url=url)

        await router._pause_until_safe(router.backends[url])

        # ACTING programs are paused smallest-first; REASONING is only marked.
        assert a_small.state == ProgramState.PAUSED
        assert a_large.state == ProgramState.PAUSED
        assert "a_small" in router.global_waiting_queue
        assert r1.state == ProgramState.ACTIVE
        assert r1.marked_for_pause
        await router.client.aclose()
    run(body())


def test_marking_stops_once_projected_release_covers_overflow():
    """Marking a REASONING victim frees nothing until its next boundary, so
    the pause loop must credit future_paused_tokens — or one overflow marks
    every REASONING program on the backend."""
    async def body():
        router = make_router(capacity=1_000)
        url = "http://backend0"
        for i in range(3):
            add_program(router, f"r{i}", tokens=300, status=ProgramStatus.REASONING,
                        backend_url=url)

        # 900 tokens + 300 buffer = 1200 > 1000: one 300-token victim suffices.
        await router._pause_until_safe(router.backends[url])

        marked = [p for p in router.programs.values() if p.marked_for_pause]
        assert len(marked) == 1
        await router.client.aclose()
    run(body())


def test_cleared_mark_subtracts_pledged_snapshot():
    """total_tokens can drop between mark and clear (authoritative usage);
    subtracting the current value would leave phantom pledged capacity that
    suppresses all future marking."""
    async def body():
        router = make_router(capacity=1_000)
        backend = router.backends["http://backend0"]
        state = add_program(router, "p", tokens=1_000, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")

        router._mark_program_for_pause("p", state)
        assert backend.future_paused_tokens == 1_000

        # Request finishes with real usage far below the estimate; the mark
        # clears and pauses the program on this boundary.
        router.update_program_after_request("p", state, total_tokens=100, prompt_tokens=0)
        assert state.state == ProgramState.PAUSED
        assert backend.future_paused_tokens == 0  # exactly the pledge, no residue
        await router.client.aclose()
    run(body())


def test_mark_projection_includes_freed_buffer():
    """A marked program frees its per-program buffer too when it pauses;
    omitting it from the projection marks unnecessary extra victims."""
    async def body():
        router = make_router(capacity=780)
        url = "http://backend0"
        for i in range(3):
            add_program(router, f"r{i}", tokens=260, status=ProgramStatus.REASONING,
                        backend_url=url)

        # 780 tokens + 300 buffer = 1080 -> 300 over; one victim frees
        # 260 + 100 buffer = 360, which covers it. Tokens alone would not.
        await router._pause_until_safe(router.backends[url])

        marked = [p for p in router.programs.values() if p.marked_for_pause]
        assert len(marked) == 1
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Decay
# -----------------------------------------------------------------------------

def test_decay_discounts_idle_acting_tokens():
    async def body():
        router = make_router()
        backend = router.backends["http://backend0"]
        add_program(router, "idle", tokens=5_000, status=ProgramStatus.ACTING,
                    backend_url="http://backend0", acting_age=60.0)

        raw = backend.remaining_capacity()
        decayed = backend.remaining_capacity_with_decay()
        # Raw counts the full 5000 tokens; decay makes a 60s-idle program ~free.
        assert raw == 10_000 - (5_000 + 100)
        assert decayed > raw
        assert decayed >= 10_000 - 200
        await router.client.aclose()
    run(body())


def test_decay_halflife_configurable():
    async def body():
        router = make_router(acting_token_halflife=60.0)
        backend = router.backends["http://backend0"]
        add_program(router, "idle", tokens=5_000, status=ProgramStatus.ACTING,
                    backend_url="http://backend0", acting_age=60.0)

        # Exactly one half-life elapsed: ~2500 of 5000 tokens still counted.
        r = backend.remaining_capacity_with_decay()
        assert 7_395 <= r <= 7_405  # 10000 - (~2500 + 100 buffer)
        await router.client.aclose()
    run(body())


def test_shared_id_subagent_request_replaces_parent_token_weight():
    """A sub-agent reusing the parent's program_id with a fresh small context:
    the parent's big finished context must NOT stay reserved — the program's
    weight tracks the live request's payload, in-flight tracking or not."""
    async def body():
        router = make_router(capacity=200_000)
        state = add_program(router, "parent", tokens=0, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        state.context_len = 500_000  # parent's last payload was huge
        router.update_program_after_request("parent", state,
                                            total_tokens=100_000, prompt_tokens=99_000)
        assert state.status == ProgramStatus.ACTING
        assert state.total_tokens == 100_000

        small_payload = {"messages": [{"role": "user", "content": "subtask"}]}
        assert await router.update_program_before_request("parent", state, small_payload)
        assert state.status == ProgramStatus.REASONING
        assert state.total_tokens < 1_000  # parent's 100k no longer counted
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Idleness metric and MORI-style victim policy
# -----------------------------------------------------------------------------

def test_idleness_metric():
    from ThunderAgent.program.state import Program

    p = Program(program_id="x")           # default status ACTING, no history
    assert p.idleness(now=1.0) == 0.0     # no history = busy
    p.step_windows.append([1.0, 9.0])     # 1s reasoning, 9s tool call
    assert abs(p.idleness(now=1.0) - 0.9) < 1e-9
    # An ongoing tool call keeps raising the score as it runs.
    p.acting_since = 100.0
    assert abs(p.idleness(now=110.0) - 19.0 / 20.0) < 1e-9


def test_idleness_excludes_ongoing_queue_wait():
    """Time queued for resume is scheduler-imposed, not program behavior: it
    must not count as reasoning, or historically idle programs would rank as
    'least idle' precisely because they have been waiting the longest."""
    from ThunderAgent.program.state import Program

    p = Program(program_id="x", status=ProgramStatus.REASONING)
    p.step_windows.append([1.0, 9.0])   # historically 90% idle
    p.reasoning_since = 0.0
    p.waiting_event = asyncio.Event()   # queued, waiting for resume
    assert abs(p.idleness(now=90.0) - 0.9) < 1e-9  # wait counted for neither side
    p.waiting_event = None              # actually forwarded / decoding
    assert p.idleness(now=90.0) < 0.11  # genuine ongoing reasoning counts


def test_idleness_window_stays_five_steps_during_reasoning():
    """The ongoing reasoning interval replaces the oldest completed step, not
    extends the window to k+1 — otherwise a stale entry (one long-gone tool
    gap) keeps dominating the score and inverts the victim ranking."""
    from ThunderAgent.program.state import Program

    p = Program(program_id="x", status=ProgramStatus.REASONING)
    p.step_windows.append([1.0, 1000.0])  # stale long tool gap, 6 steps ago
    for _ in range(4):
        p.step_windows.append([10.0, 0.0])  # four busy steps since
    p.reasoning_since = 0.0

    # Ongoing reasoning: the [1, 1000] entry has left the last-5 window.
    assert p.idleness(now=10.0) == 0.0
    # Between steps (no ongoing interval) all 5 completed entries count.
    p.reasoning_since = None
    assert p.idleness() > 0.9


def test_resume_stamps_reasoning_since_before_waking_waiter():
    """_resume_program clears waiting_event synchronously but the waiter only
    re-stamps reasoning_since when its coroutine runs; idleness() calls in
    between (same scheduler tick) must not see the queue wait as reasoning."""
    async def body():
        router = make_router()
        state = add_paused_program(router, "p", tokens=100, step_count=3,
                                   status=ProgramStatus.REASONING)
        state.reasoning_since = time.time() - 90.0  # request arrival, 90s queued
        state.step_windows.append([1.0, 9.0])       # historically 90% idle

        router.global_waiting_queue.pop("p", None)
        router._resume_program(state, target_backend=router.backends["http://backend0"])

        assert state.waiting_event is None
        assert time.time() - state.reasoning_since < 1.0
        assert state.idleness() > 0.8  # still ranked idle, not "busy for 90s"
        await router.client.aclose()
    run(body())


def test_idleness_policy_pauses_most_idle_first():
    async def body():
        router = make_router(capacity=500, victim_policy="idleness")
        url = "http://backend0"
        busy = add_program(router, "busy", tokens=100, status=ProgramStatus.ACTING,
                           backend_url=url, acting_age=0.5)
        busy.step_windows.append([5.0, 0.5])
        idle = add_program(router, "idle", tokens=400, status=ProgramStatus.ACTING,
                           backend_url=url, acting_age=60.0)
        idle.step_windows.append([1.0, 30.0])

        await router._pause_until_safe(router.backends[url])

        # Size policy would evict busy (smaller); idleness evicts idle even
        # though it is 4x larger.
        assert idle.state == ProgramState.PAUSED
        assert busy.state == ProgramState.ACTIVE
        await router.client.aclose()
    run(body())


def test_idleness_policy_resumes_least_idle_request_ready_first():
    async def body():
        router = make_router(capacity=700, victim_policy="idleness")
        # Both have a pending request (status REASONING, set before queueing);
        # only one fits.
        busy = add_paused_program(router, "busy", tokens=500, step_count=3,
                                  status=ProgramStatus.REASONING)
        busy.step_windows.append([10.0, 1.0])
        idle = add_paused_program(router, "idle", tokens=100, step_count=3,
                                  status=ProgramStatus.REASONING)
        idle.step_windows.append([1.0, 10.0])

        await router._greedy_resume()

        # Size policy would resume idle (100 tokens) first; idleness resumes
        # the historically busy program even though it is 5x larger.
        assert busy.state == ProgramState.ACTIVE
        assert idle.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_paused_acting_program_not_resumed_without_pending_request():
    """A scheduler-paused ACTING program has no request to serve: promoting
    it just places idle KV back under the raw-capacity demotion pass (resume
    then immediate pause, every tick). It must wait for its next request."""
    async def body():
        router = make_router(capacity=10_000)
        parked = add_paused_program(router, "parked", tokens=100, step_count=3,
                                    status=ProgramStatus.ACTING)
        parked.acting_since = time.time() - 60.0

        await router._greedy_resume()

        assert parked.state == ProgramState.PAUSED
        assert "parked" in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_swap_demotes_idler_resident_for_ready_program():
    """An exactly-full backend must not deadlock ready work behind an idle
    resident: with decay off (MORI default) neither resume (no free room)
    nor demotion (no overflow) would ever fire — the swap displaces the
    more-idle resident."""
    async def body():
        router = make_router(capacity=1_000, use_acting_token_decay=False,
                             victim_policy="idleness")
        resident = add_program(router, "resident", tokens=900,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=300.0)
        resident.step_windows.append([1.0, 10.0])   # historically idle too
        ready = add_paused_program(router, "ready", tokens=700, step_count=3,
                                   status=ProgramStatus.REASONING)
        ready.step_windows.append([10.0, 0.5])      # busy program, pending request

        await router._greedy_resume()

        assert ready.state == ProgramState.ACTIVE
        assert ready.backend_url == "http://backend0"
        assert resident.state == ProgramState.PAUSED
        assert "resident" in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_swap_never_demotes_busier_resident():
    """The swap is strictly idleness-ordered: a resident busier than the
    candidate is never displaced (this also makes the swap thrash-free)."""
    async def body():
        router = make_router(capacity=1_000, use_acting_token_decay=False,
                             victim_policy="idleness")
        resident = add_program(router, "resident", tokens=900,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=0.5)
        resident.step_windows.append([10.0, 0.5])   # busy resident
        lazy = add_paused_program(router, "lazy", tokens=700, step_count=3,
                                  status=ProgramStatus.REASONING)
        lazy.step_windows.append([1.0, 10.0])       # idle candidate

        await router._greedy_resume()

        assert resident.state == ProgramState.ACTIVE
        assert lazy.state == ProgramState.PAUSED
        assert "lazy" in router.global_waiting_queue  # restored after failed swap
        await router.client.aclose()
    run(body())


def test_swap_does_not_count_departing_candidate_against_cpu_budget():
    """The candidate leaves the pool before swap victims are admitted: its
    own CPU reservation must not fill the DRAM budget the victim is judged
    against — that would deny (or, worse, spill) the very cache being
    promoted."""
    async def body():
        router = make_router(capacity=1_000, cpu_cache_tokens=900,
                             use_acting_token_decay=False,
                             victim_policy="idleness")
        url = "http://backend0"
        victim = add_program(router, "victim", tokens=300, status=ProgramStatus.ACTING,
                             backend_url=url, acting_age=60.0)
        victim.step_windows.append([1.0, 10.0])  # idle resident
        candidate = add_paused_program(router, "candidate", tokens=700, step_count=3,
                                       status=ProgramStatus.REASONING,
                                       origin_backend=url)  # CPU tier, 700/900 budget
        candidate.step_windows.append([10.0, 0.5])  # busy, request-ready

        await router._greedy_resume()

        assert candidate.state == ProgramState.ACTIVE
        assert candidate.backend_url == url
        # The victim was admitted against 0/900, not 700/900: it keeps its
        # CPU residency and affinity instead of being discarded.
        demoted = router.global_waiting_queue["victim"]
        assert demoted.tier == "cpu"
        assert demoted.origin_backend == url
        await router.client.aclose()
    run(body())


def test_swap_disabled_under_size_policy():
    """The swap's eligibility rule is inherently idleness-based; under the
    default size policy it must not run (decay is the paper's mechanism
    there), so main's tested victim behavior is unchanged."""
    async def body():
        router = make_router(capacity=1_000, use_acting_token_decay=False)  # size policy
        resident = add_program(router, "resident", tokens=900,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=300.0)
        resident.step_windows.append([1.0, 10.0])
        ready = add_paused_program(router, "ready", tokens=700, step_count=3,
                                   status=ProgramStatus.REASONING)
        ready.step_windows.append([10.0, 0.5])

        await router._greedy_resume()

        assert resident.state == ProgramState.ACTIVE
        assert ready.state == ProgramState.PAUSED
        assert "ready" in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_unplaceable_candidate_does_not_block_smaller_ones():
    """A program larger than every replica's TOTAL capacity is permanently
    unplaceable: no amount of freed memory ever fits it, so it must not
    consume the selection budget and starve placeable candidates behind it
    (two 1K replicas summing to 2K fit no 1.5K program, but must still
    admit a 0.8K one). Candidates that COULD fit later keep their budget
    reservation — that is the anti-starvation rule this exception carves."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000)
        huge = add_paused_program(router, "huge", tokens=1_500, step_count=3,
                                  status=ProgramStatus.REASONING)
        newp = add_paused_program(router, "newp", tokens=800, step_count=1,
                                  status=ProgramStatus.REASONING)

        await router._greedy_resume()

        assert huge.state == ProgramState.PAUSED
        assert newp.state == ProgramState.ACTIVE
        await router.client.aclose()
    run(body())


def test_cpu_tier_ready_promoted_before_waiting_ready():
    """MORI promotion order: CPU-resident ready programs outrank spilled/
    discarded ones — their KV is still warm, so promoting them first
    minimizes re-prefill."""
    async def body():
        router = make_router(capacity=300)
        w = add_paused_program(router, "w", tokens=100, step_count=3,
                               status=ProgramStatus.REASONING)  # waiting tier
        c = add_paused_program(router, "c", tokens=100, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend="http://backend0")  # cpu tier

        await router._greedy_resume()  # capacity fits exactly one

        assert c.state == ProgramState.ACTIVE
        assert w.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_ready_fairness_clock_starts_at_request_not_pause():
    """Tool time describes cache value, not denied service.  A program may
    remain paused/ACTING for a long time without earning fairness debt."""
    async def body():
        router = make_router(ready_fairness_halflife=10.0)
        add_paused_program(router, "p", tokens=100, step_count=3,
                           status=ProgramStatus.ACTING)
        info = router.global_waiting_queue["p"]
        info.paused_at -= 10_000

        assert info.ready_since is None
        assert router._ready_wait_seconds(info) == 0.0

        router._mark_request_ready("p")
        first = info.ready_since
        assert first is not None
        # A sibling waiter shares the first arrival; it cannot erase debt.
        router._mark_request_ready("p")
        assert info.ready_since == first
        await router.client.aclose()
    run(body())


def test_cancelled_oldest_sibling_does_not_age_fresh_waiter():
    """Fairness age belongs to live requests. If the oldest sibling leaves,
    its timestamp must not let a newly arrived sibling force an early swap."""
    async def body():
        router = make_router(
            capacity=1_000,
            victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0,
        )
        resident = add_program(
            router, "resident", tokens=900,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0", acting_age=30.0)
        candidate = add_paused_program(
            router, "candidate", tokens=700, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        old = asyncio.create_task(router._wait_for_resume_or_release(
            "candidate", candidate, ready_since=now - 10.1))
        fresh = asyncio.create_task(router._wait_for_resume_or_release(
            "candidate", candidate, ready_since=now))
        await asyncio.sleep(0)
        assert candidate.waiters == 2
        assert router._ready_wait_seconds(
            router.global_waiting_queue["candidate"]) >= 10.0

        old.cancel()
        await asyncio.gather(old, return_exceptions=True)

        info = router.global_waiting_queue["candidate"]
        assert candidate.waiters == 1
        assert router._ready_wait_seconds(info) < 1.0
        await router._greedy_resume()
        assert candidate.state == ProgramState.PAUSED
        assert resident.state == ProgramState.ACTIVE

        fresh.cancel()
        await asyncio.gather(fresh, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_ready_fairness_counts_weight_sync_hold_from_request_arrival():
    """A request held at the entry barrier is already denied service.  Its
    fairness clock must not start from zero only after a long sync ends."""
    async def body():
        router = make_router(capacity=100, ready_fairness_halflife=0.05)
        p = add_paused_program(router, "p", tokens=100, step_count=3,
                               status=ProgramStatus.ACTING)
        await router.begin_weight_sync()
        task = asyncio.create_task(
            router.update_program_before_request("p", p, PAYLOAD))
        await asyncio.sleep(0.08)

        info = router.global_waiting_queue["p"]
        assert info.ready_since is not None
        assert router._ready_wait_seconds(info) >= 0.05

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_new_queued_program_inherits_prequeue_weight_sync_wait():
    """A new program has no PausedInfo while it is at the entry barrier;
    queue creation must still retain the original monotonic arrival."""
    async def body():
        router = make_router(capacity=100, ready_fairness_halflife=0.05)
        await router.begin_weight_sync()
        p = router.get_or_create_program("new")
        task = asyncio.create_task(
            router.update_program_before_request("new", p, PAYLOAD))
        await asyncio.sleep(0.08)
        assert "new" not in router.global_waiting_queue

        await router.end_weight_sync()
        await asyncio.sleep(0.02)
        info = router.global_waiting_queue["new"]
        assert router._ready_wait_seconds(info) >= 0.08

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_ready_fairness_large_old_request_beats_small_fresh_request():
    """The age overlay can reverse TA's smallest-context-first base order."""
    async def body():
        router = make_router(capacity=700, victim_policy="size",
                             ready_fairness_halflife=10.0)
        large = add_paused_program(router, "large", tokens=500, step_count=3,
                                   status=ProgramStatus.REASONING)
        small = add_paused_program(router, "small", tokens=100, step_count=3,
                                   status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["large"].ready_since = now - 20.0
        router.global_waiting_queue["small"].ready_since = now

        await router._greedy_resume()

        assert large.state == ProgramState.ACTIVE
        assert small.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_ready_fairness_keeps_batch_packing_across_replicas():
    """Turning on fairness must not replace the batch planner with greedy
    priority-order placement when aging has not changed the winner set."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000,
                             victim_policy="size",
                             ready_fairness_halflife=10.0)
        sizes = {"p200": 100, "p300": 200, "p700": 600, "p800": 700}
        now = time.monotonic()
        for pid, tokens in sizes.items():
            add_paused_program(router, pid, tokens=tokens, step_count=2,
                               status=ProgramStatus.REASONING)
            router.global_waiting_queue[pid].ready_since = now

        await router._greedy_resume()

        for pid in sizes:
            assert router.programs[pid].state == ProgramState.ACTIVE, pid
        await router.client.aclose()
    run(body())


def test_prethreshold_blocked_candidate_does_not_fragment_direct_batch():
    """Before it earns a reservation, an unplaceable high-priority CPU
    returner must not fragment the globally packable lower-ranked batch."""
    async def body():
        router = make_router(num_backends=2, capacity=1_500,
                             victim_policy="idleness",
                             use_acting_token_decay=False,
                             ready_fairness_halflife=10.0)
        for index in range(2):
            add_program(router, f"resident-{index}", tokens=400,
                        status=ProgramStatus.REASONING,
                        backend_url=f"http://backend{index}")

        requirements = {
            "p200": 100,
            "blocked1100": 1_000,
            "p300": 200,
            "p600": 500,
            "p800": 700,
        }
        now = time.monotonic()
        for pid, tokens in requirements.items():
            add_paused_program(router, pid, tokens=tokens, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend=(
                                   "http://backend0"
                                   if pid == "blocked1100" else None))
            router.global_waiting_queue[pid].ready_since = now

        base = [(router.programs[pid], router.global_waiting_queue[pid])
                for pid in ("p200", "p300", "p600", "p800", "blocked1100")]
        assert [state.program_id for state, _ in router._fair_ready_order(
            base, now=now)] == [
                "blocked1100", "p200", "p300", "p600", "p800"]

        await router._greedy_resume()

        for pid in ("p200", "p300", "p600", "p800"):
            assert router.programs[pid].state == ProgramState.ACTIVE, pid
        assert router.programs["blocked1100"].state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_ready_fairness_old_idle_request_beats_fresh_busy_request():
    """The age overlay can reverse MORI's least-idle-first base order."""
    async def body():
        router = make_router(capacity=700, victim_policy="idleness",
                             ready_fairness_halflife=10.0)
        idle = add_paused_program(router, "idle", tokens=500, step_count=3,
                                  status=ProgramStatus.REASONING)
        busy = add_paused_program(router, "busy", tokens=100, step_count=3,
                                  status=ProgramStatus.REASONING)
        idle.step_windows.append([1.0, 10.0])
        busy.step_windows.append([10.0, 1.0])
        now = time.monotonic()
        router.global_waiting_queue["idle"].ready_since = now - 20.0
        router.global_waiting_queue["busy"].ready_since = now

        await router._greedy_resume()

        assert idle.state == ProgramState.ACTIVE
        assert busy.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_ready_fairness_can_cross_cpu_tier_priority():
    """A sufficiently old cold returner must not lose forever to a stream of
    fresh CPU-tier returners.  Placement still preserves CPU affinity."""
    async def body():
        router = make_router(capacity=300, ready_fairness_halflife=10.0)
        cold = add_paused_program(router, "cold", tokens=100, step_count=3,
                                  status=ProgramStatus.REASONING)
        warm = add_paused_program(router, "warm", tokens=100, step_count=3,
                                  status=ProgramStatus.REASONING,
                                  origin_backend="http://backend0")
        now = time.monotonic()
        router.global_waiting_queue["cold"].ready_since = now - 20.0
        router.global_waiting_queue["warm"].ready_since = now

        await router._greedy_resume()

        assert cold.state == ProgramState.ACTIVE
        assert warm.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_aged_reservation_blocks_lower_work_until_owner_released():
    """An aged large request keeps the next freed hole; repeated smaller
    arrivals cannot consume it forever. Releasing the owner clears the block."""
    async def body():
        router = make_router(capacity=1_000, ready_fairness_halflife=10.0)
        resident = add_program(router, "resident", tokens=600,
                               status=ProgramStatus.REASONING,
                               backend_url="http://backend0")
        resident.in_flight = 1
        large = add_paused_program(router, "large", tokens=500, step_count=3,
                                   status=ProgramStatus.REASONING)
        small = add_paused_program(router, "small", tokens=100, step_count=3,
                                   status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["large"].ready_since = now - 30.0
        router.global_waiting_queue["small"].ready_since = now

        await router._greedy_resume()

        assert large.state == ProgramState.PAUSED
        assert small.state == ProgramState.PAUSED
        reservation = router._capacity_reservation
        assert reservation is not None
        assert reservation.state is large

        # The owner and target stay pinned across scheduler passes.
        await router._greedy_resume()
        assert router._capacity_reservation is reservation
        assert small.state == ProgramState.PAUSED

        assert await router.release_program("large", expected_state=large)
        assert router._capacity_reservation is None
        await router._greedy_resume()
        assert small.state == ProgramState.ACTIVE
        await router.client.aclose()
    run(body())


def test_reservation_threshold_inherits_fairness_halflife_by_default():
    router = make_router(ready_fairness_halflife=10.0)
    assert router.ready_reservation_after == 10.0
    run(router.client.aclose())


def test_delayed_reservation_keeps_ta_decay_before_threshold():
    """Fairness may reorder a waiter before T, but it must remain on TA's
    normal decayed-capacity path instead of starting an actual-capacity
    drain. This is the v4 split between service aging and tail rescue."""
    async def body():
        router = make_router(
            capacity=1_000,
            victim_policy="size",
            use_acting_token_decay=True,
            acting_token_halflife=1.0,
            ready_fairness_halflife=10.0,
            ready_reservation_after=30.0,
        )
        resident = add_program(
            router, "resident", tokens=900,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0", acting_age=30.0)
        waiting = add_paused_program(
            router, "waiting", tokens=700, step_count=3,
            status=ProgramStatus.REASONING)
        router.global_waiting_queue["waiting"].ready_since = (
            time.monotonic() - 15.0)

        await router._greedy_resume()

        assert waiting.state == ProgramState.ACTIVE
        assert resident.state == ProgramState.ACTIVE
        assert router._capacity_reservation is None
        await router.client.aclose()
    run(body())


def test_delayed_reservation_uses_actual_capacity_at_threshold():
    """At T, the same waiter enters the existing actual-capacity rescue and
    drains only safe ACTING state instead of relying on optimistic decay."""
    async def body():
        router = make_router(
            capacity=1_000,
            victim_policy="size",
            use_acting_token_decay=True,
            acting_token_halflife=1.0,
            ready_fairness_halflife=10.0,
            ready_reservation_after=30.0,
        )
        resident = add_program(
            router, "resident", tokens=900,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0", acting_age=30.0)
        waiting = add_paused_program(
            router, "waiting", tokens=700, step_count=3,
            status=ProgramStatus.REASONING)
        router.global_waiting_queue["waiting"].ready_since = (
            time.monotonic() - 30.1)

        await router._greedy_resume()

        assert waiting.state == ProgramState.ACTIVE
        assert resident.state == ProgramState.PAUSED
        assert router._capacity_reservation is not None
        assert router._capacity_reservation.state is waiting
        await router.client.aclose()
    run(body())


def test_reservation_revalidates_against_separate_threshold():
    """A surviving sibling may retain fairness debt without inheriting an
    older sibling's stronger drain privilege."""
    async def body():
        router = make_router(
            capacity=1_000,
            victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0,
            ready_reservation_after=30.0,
        )
        resident = add_program(
            router, "resident", tokens=600,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        waiting = add_paused_program(
            router, "waiting", tokens=500, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        old_key = object()
        fresh_key = object()
        router._mark_request_ready(
            "waiting", ready_since=now - 31.0, waiter_key=old_key)
        router._mark_request_ready(
            "waiting", ready_since=now - 20.0, waiter_key=fresh_key)

        await router._greedy_resume()
        assert router._capacity_reservation is not None
        assert router._capacity_reservation.state is waiting

        router._unmark_request_ready("waiting", old_key)
        assert router._active_capacity_reservation() is None
        info = router.global_waiting_queue["waiting"]
        assert router._ready_wait_seconds(info) >= 10.0
        assert router._ready_wait_seconds(info) < 30.0
        router._unmark_request_ready("waiting", fresh_key)
        await router.client.aclose()
    run(body())


def test_zero_reservation_threshold_keeps_continuous_fairness_only():
    async def body():
        router = make_router(
            capacity=1_000,
            victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0,
            ready_reservation_after=0.0,
        )
        resident = add_program(
            router, "resident", tokens=600,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        old_large = add_paused_program(
            router, "old-large", tokens=500, step_count=3,
            status=ProgramStatus.REASONING)
        fresh_small = add_paused_program(
            router, "fresh-small", tokens=100, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        old_info = router.global_waiting_queue["old-large"]
        fresh_info = router.global_waiting_queue["fresh-small"]
        old_info.ready_since = now - 30.0
        fresh_info.ready_since = now
        assert router._fair_ready_order(
            [(fresh_small, fresh_info), (old_large, old_info)], now
        )[0][0] is old_large

        await router._greedy_resume()

        assert old_large.state == ProgramState.PAUSED
        assert fresh_small.state == ProgramState.ACTIVE
        assert router._capacity_reservation is None
        await router.client.aclose()
    run(body())


def test_ready_fairness_can_override_mori_swap_after_halflife():
    """A ready user eventually receives service even when every resident is
    historically busier.  Only safe ACTING state is displaced."""
    async def body():
        router = make_router(capacity=1_000, victim_policy="idleness",
                             use_acting_token_decay=False,
                             ready_fairness_halflife=10.0)
        resident = add_program(router, "resident", tokens=900,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=0.1)
        resident.step_windows.append([10.0, 0.1])
        waiting = add_paused_program(router, "waiting", tokens=700, step_count=3,
                                     status=ProgramStatus.REASONING)
        waiting.step_windows.append([1.0, 10.0])
        router.global_waiting_queue["waiting"].ready_since = (
            time.monotonic() - 20.0)

        await router._greedy_resume()

        assert waiting.state == ProgramState.ACTIVE
        assert resident.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_ready_fairness_gives_size_policy_a_safe_swap_escape():
    """TA normally relies on decay and has no swap.  The optional fairness
    overlay may reclaim only idle/no-waiter/no-in-flight ACTING state once a
    request has accumulated enough service debt."""
    async def body():
        router = make_router(capacity=1_000, victim_policy="size",
                             use_acting_token_decay=False,
                             ready_fairness_halflife=10.0)
        resident = add_program(router, "resident", tokens=900,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=30.0)
        waiting = add_paused_program(router, "waiting", tokens=700, step_count=3,
                                     status=ProgramStatus.REASONING)
        router.global_waiting_queue["waiting"].ready_since = (
            time.monotonic() - 20.0)

        await router._greedy_resume()

        assert waiting.state == ProgramState.ACTIVE
        assert resident.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_aged_reservation_uses_actual_capacity_despite_acting_decay():
    """Once fairness reserves capacity, optimistic TA decay cannot admit the
    owner into physically occupied space; enough safe residents are drained
    for the non-decayed ledger to fit it."""
    async def body():
        router = make_router(
            capacity=1_200,
            victim_policy="size",
            use_acting_token_decay=True,
            acting_token_halflife=1.0,
            ready_fairness_halflife=1.0,
        )
        backend = router.backends["http://backend0"]
        small = add_program(
            router, "small-victim", tokens=400,
            status=ProgramStatus.ACTING,
            backend_url=backend.url, acting_age=0.1)
        large = add_program(
            router, "large-victim", tokens=500,
            status=ProgramStatus.ACTING,
            backend_url=backend.url, acting_age=0.1)
        candidate = add_paused_program(
            router, "candidate", tokens=550, step_count=3,
            status=ProgramStatus.REASONING)
        info = router.global_waiting_queue["candidate"]
        info.ready_since = time.monotonic() - 1.1

        await router._greedy_resume()

        assert candidate.state == ProgramState.ACTIVE
        assert candidate.backend_url == backend.url
        assert small.state == ProgramState.PAUSED
        assert large.state == ProgramState.PAUSED
        assert backend.remaining_capacity() >= 0
        await router.client.aclose()
    run(body())


def test_ready_fairness_swap_precedes_lower_ranked_direct_fit():
    """An old request with a valid safe swap must run before a fresh direct
    fit; admitting the fresh request first destroys the old request's fit."""
    async def body():
        router = make_router(capacity=1_000, victim_policy="size",
                             use_acting_token_decay=False,
                             ready_fairness_halflife=10.0)
        resident = add_program(router, "resident", tokens=500,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=30.0)
        old = add_paused_program(router, "old", tokens=600, step_count=3,
                                 status=ProgramStatus.REASONING)
        fresh = add_paused_program(router, "fresh", tokens=300, step_count=3,
                                   status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["old"].ready_since = now - 10.1
        router.global_waiting_queue["fresh"].ready_since = now

        await router._greedy_resume()

        assert old.state == ProgramState.ACTIVE
        assert fresh.state == ProgramState.PAUSED
        assert resident.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_ready_fairness_batch_skip_does_not_hide_higher_ranked_swap():
    """A candidate skipped by aggregate batch packing still keeps priority
    over lower-ranked direct work when it has a safe swap after the higher
    batch prefix.  Every item fits the initial free space individually, so
    this covers the selection-stage variant of the priority inversion."""
    async def body():
        router = make_router(capacity=1_500, victim_policy="size",
                             use_acting_token_decay=False,
                             ready_fairness_halflife=10.0)
        resident = add_program(router, "resident", tokens=500,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=30.0)
        higher = add_paused_program(
            router, "higher", tokens=200, step_count=3,
            status=ProgramStatus.REASONING)
        old_large = add_paused_program(
            router, "old-large", tokens=700, step_count=3,
            status=ProgramStatus.REASONING)
        fresh = add_paused_program(
            router, "fresh", tokens=400, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["higher"].ready_since = now - 20.0
        router.global_waiting_queue["old-large"].ready_since = now - 11.0
        router.global_waiting_queue["fresh"].ready_since = now

        base = [(router.programs[pid], router.global_waiting_queue[pid])
                for pid in ("higher", "old-large", "fresh")]
        assert [state.program_id for state, _ in router._fair_ready_order(
            base, now=now)] == ["higher", "old-large", "fresh"]

        await router._greedy_resume()

        assert higher.state == ProgramState.ACTIVE
        assert old_large.state == ProgramState.ACTIVE
        assert fresh.state == ProgramState.PAUSED
        assert resident.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_higher_ranked_fit_runs_before_lower_aged_reservation():
    """Reservation creation happens at the first fair-order barrier, after
    the fitting prefix; it must never let a lower blocked request jump it."""
    async def body():
        router = make_router(
            capacity=1_000, victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        resident = add_program(
            router, "resident", tokens=400,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        higher = add_paused_program(
            router, "higher", tokens=100, step_count=3,
            status=ProgramStatus.REASONING)
        lower = add_paused_program(
            router, "lower", tokens=600, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["higher"].ready_since = now - 30.0
        router.global_waiting_queue["lower"].ready_since = now - 20.0

        await router._greedy_resume()

        assert higher.state == ProgramState.ACTIVE
        assert lower.state == ProgramState.PAUSED
        assert router._capacity_reservation is not None
        assert router._capacity_reservation.state is lower
        await router.client.aclose()
    run(body())


def test_aged_requests_are_jointly_packed_before_reserving_capacity():
    """Fairness must not invent a drain when a zero-demotion packing exists.

    Greedy most-available placement sends the 600-token requirement to the
    1,000-token hole and strands the later 1,000-token requirement. A joint
    plan uses the 600-token hole for the first request and admits both.
    """
    async def body():
        router = make_router(
            num_backends=2, capacity=1_000,
            victim_policy="size", use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        resident = add_program(
            router, "resident", tokens=300,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        high = add_paused_program(
            router, "high", tokens=500, step_count=3,
            status=ProgramStatus.REASONING)
        low = add_paused_program(
            router, "low", tokens=900, step_count=3,
            status=ProgramStatus.REASONING)
        ready_since = time.monotonic() - 20.0
        router.global_waiting_queue["high"].ready_since = ready_since
        router.global_waiting_queue["low"].ready_since = ready_since

        await router._greedy_resume()

        assert high.state == ProgramState.ACTIVE
        assert high.backend_url == "http://backend0"
        assert low.state == ProgramState.ACTIVE
        assert low.backend_url == "http://backend1"
        assert router._capacity_reservation is None
        await router.client.aclose()
    run(body())


def test_later_reservation_cannot_revoke_resumed_higher_waiter():
    """A fitting higher-ranked waiter is a completed admission decision.

    The scheduler may create a reservation for a lower-ranked request later
    in the same pass, before the resumed coroutine gets an event-loop turn.
    That later reservation must not push the higher request back into the
    queue during the resume-to-admit handoff.
    """
    async def body():
        router = make_router(
            capacity=1_000, victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        resident = add_program(
            router, "resident", tokens=400,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        higher = add_paused_program(
            router, "higher", tokens=100, step_count=3,
            status=ProgramStatus.REASONING)
        lower = add_paused_program(
            router, "lower", tokens=600, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()

        # Use real waiter coroutines rather than observing only the immediate
        # post-scheduler state; the original bug happened when ``higher``
        # woke on the following event-loop turn.
        higher_task = asyncio.create_task(router.admit_request(
            "higher", higher,
            {"messages": [{"role": "user", "content": "h" * 450}]},
            ready_since=now - 30.0))
        lower_task = asyncio.create_task(router.admit_request(
            "lower", lower,
            {"messages": [{"role": "user", "content": "l" * 2_950}]},
            ready_since=now - 20.0))
        await asyncio.sleep(0)

        await router._greedy_resume()
        assert router._capacity_reservation is not None
        assert router._capacity_reservation.state is lower

        assert await asyncio.wait_for(higher_task, timeout=1.0)
        assert higher.state == ProgramState.ACTIVE
        assert higher.backend_url == "http://backend0"
        assert higher.in_flight == 1
        assert not lower_task.done()

        lower_task.cancel()
        await asyncio.gather(lower_task, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_new_sibling_cannot_bypass_resumed_waiter_handoff():
    """A resumed Program still has an ordinary waiter until it commits.

    A same-id arrival in that handoff window must join the refill gate.  It
    cannot assume ``in_flight == 0`` means the resident is safe to pause and
    then proceed when the pause is refused because ``waiters > 0``.
    """
    async def body():
        router = make_router(
            capacity=1_000, victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        resident = add_program(
            router, "resident", tokens=400,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        higher = add_paused_program(
            router, "higher", tokens=100, step_count=3,
            status=ProgramStatus.REASONING)
        lower = add_paused_program(
            router, "lower", tokens=600, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["higher"].ready_since = now - 30.0
        router.global_waiting_queue["lower"].ready_since = now - 20.0
        higher.waiters = 1  # resumed coroutine has not run yet

        await router._greedy_resume()
        assert higher.state == ProgramState.ACTIVE
        assert router._capacity_reservation is not None
        assert router._capacity_reservation.state is lower

        newer = asyncio.create_task(router.update_program_before_request(
            "higher", higher, PAYLOAD))
        await asyncio.sleep(0.02)
        assert not newer.done()
        assert higher.reservation_waiters == 1
        assert higher.state == ProgramState.ACTIVE

        newer.cancel()
        await asyncio.gather(newer, return_exceptions=True)
        higher.waiters = 0
        await router.client.aclose()
    run(body())


def test_cancelled_handoff_waiter_preserves_and_serves_gated_sibling():
    """Disconnecting the grandfathered waiter cannot kill or deadlock a
    newer same-id request held behind the reservation."""
    async def body():
        router = make_router(
            num_backends=2, capacity=1_000,
            victim_policy="size", use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        resident = add_program(
            router, "resident", tokens=200,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        higher = add_paused_program(
            router, "higher", tokens=100, step_count=3,
            status=ProgramStatus.REASONING,
            origin_backend="http://backend0")
        lower = add_paused_program(
            router, "lower", tokens=600, step_count=3,
            status=ProgramStatus.REASONING,
            origin_backend="http://backend0")
        now = time.monotonic()
        router.global_waiting_queue["higher"].ready_since = now - 30.0
        router.global_waiting_queue["lower"].ready_since = now - 20.0
        lower.waiters = 1  # keep the reservation through owner handoff

        handoff = asyncio.create_task(router._wait_for_resume_or_release(
            "higher", higher, ready_since=now - 30.0))
        await asyncio.sleep(0)
        await router._greedy_resume()
        reservation = router._capacity_reservation
        assert reservation is not None and reservation.state is lower

        # Keep the resumed handoff waiter parked so a newer sibling reaches
        # the reservation-specific gate first.
        router._weight_sync_active = True
        router._weight_sync_event.clear()
        gated = asyncio.create_task(router._wait_while_capacity_reserved(
            "higher", higher, now))
        await asyncio.sleep(0)
        assert higher.waiters == 1
        assert higher.reservation_waiters == 1

        handoff.cancel()
        await asyncio.gather(handoff, return_exceptions=True)
        assert router.programs.get("higher") is higher
        assert higher.status == ProgramStatus.ACTING
        assert higher.waiters == 0

        router._weight_sync_active = False
        router._weight_sync_event.set()
        await router._greedy_resume()
        assert lower.state == ProgramState.ACTIVE
        assert higher.state == ProgramState.PAUSED
        await asyncio.sleep(0)
        await router._greedy_resume()

        assert await asyncio.wait_for(gated, timeout=1.0)
        assert higher.state == ProgramState.ACTIVE
        assert higher.backend_url == "http://backend1"
        assert higher.reservation_waiters == 0

        lower.waiters = 0
        router._clear_capacity_reservation(reservation)
        await router.client.aclose()
    run(body())


def test_aged_mori_candidate_uses_native_strict_swap_before_reservation():
    """MORI's legitimate more-idle victim rule remains the first choice;
    fairness reserves only when that normal policy still cannot place work."""
    async def body():
        router = make_router(
            capacity=1_000, victim_policy="idleness",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        resident = add_program(
            router, "resident", tokens=900,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0", acting_age=10.0)
        resident.step_windows.append([1.0, 10.0])
        candidate = add_paused_program(
            router, "candidate", tokens=700, step_count=3,
            status=ProgramStatus.REASONING)
        candidate.step_windows.append([10.0, 1.0])
        router.global_waiting_queue["candidate"].ready_since = (
            time.monotonic() - 10.1)

        await router._greedy_resume()

        assert candidate.state == ProgramState.ACTIVE
        assert resident.state == ProgramState.PAUSED
        assert router._capacity_reservation is None
        await router.client.aclose()
    run(body())


def test_reservation_growth_past_replica_capacity_drains_nothing():
    """A sibling can enlarge queued demand after reservation creation. An
    impossible refreshed requirement is cleared before any safe KV is lost."""
    async def body():
        router = make_router(
            capacity=1_000, victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        resident = add_program(
            router, "resident", tokens=500,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        resident.in_flight = 1
        owner = add_paused_program(
            router, "owner", tokens=500, step_count=3,
            status=ProgramStatus.REASONING)
        router.global_waiting_queue["owner"].ready_since = (
            time.monotonic() - 20.0)
        await router._greedy_resume()
        assert router._capacity_reservation is not None

        owner.total_tokens = 1_000  # requirement 1,100 > replica capacity
        resident.in_flight = 0
        resident.status = ProgramStatus.ACTING
        resident.acting_since = time.time()
        await router._greedy_resume()

        assert router._capacity_reservation is None
        assert resident.state == ProgramState.ACTIVE
        assert owner.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_reservation_vacates_cpu_owner_before_admitting_victim():
    """A CPU-tier owner is about to leave DRAM; a demoted victim may use that
    slot instead of being incorrectly classified as discarded/waiting."""
    async def body():
        router = make_router(
            capacity=1_000, cpu_cache_tokens=700,
            victim_policy="size", use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        victim = add_program(
            router, "victim", tokens=500,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0", acting_age=10.0)
        owner = add_paused_program(
            router, "owner", tokens=600, step_count=3,
            status=ProgramStatus.REASONING,
            origin_backend="http://backend0")
        router.global_waiting_queue["owner"].ready_since = (
            time.monotonic() - 10.1)

        await router._greedy_resume()

        assert owner.state == ProgramState.ACTIVE
        assert victim.state == ProgramState.PAUSED
        victim_info = router.global_waiting_queue["victim"]
        assert victim_info.tier == "cpu"
        assert victim_info.origin_backend == "http://backend0"
        await router.client.aclose()
    run(body())


def test_reservation_blocks_only_its_target_backend():
    """A pinned replica drains, while unrelated replicas remain usable."""
    async def body():
        router = make_router(
            num_backends=2, capacity=1_000,
            victim_policy="size", use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        blocker = add_program(
            router, "blocker", tokens=900,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        blocker.in_flight = 1
        owner = add_paused_program(
            router, "owner", tokens=500, step_count=3,
            status=ProgramStatus.REASONING,
            origin_backend="http://backend0")
        small = add_paused_program(
            router, "small", tokens=100, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["owner"].ready_since = now - 20.0
        router.global_waiting_queue["small"].ready_since = now

        await router._greedy_resume()

        assert owner.state == ProgramState.PAUSED
        assert router._capacity_reservation is not None
        assert router._capacity_reservation.backend_url == "http://backend0"
        assert small.state == ProgramState.ACTIVE
        assert small.backend_url == "http://backend1"
        await router.client.aclose()
    run(body())


def test_unplaceable_aged_request_never_reserves_or_stalls_followers():
    """Demand larger than every replica is skipped, not allowed to reserve a
    backend that can never satisfy it."""
    async def body():
        router = make_router(
            capacity=1_000, victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        huge = add_paused_program(
            router, "huge", tokens=1_000, step_count=3,
            status=ProgramStatus.REASONING)
        small = add_paused_program(
            router, "small", tokens=100, step_count=3,
            status=ProgramStatus.REASONING)
        now = time.monotonic()
        router.global_waiting_queue["huge"].ready_since = now - 30.0
        router.global_waiting_queue["small"].ready_since = now

        await router._greedy_resume()

        assert router._capacity_reservation is None
        assert huge.state == ProgramState.PAUSED
        assert small.state == ProgramState.ACTIVE
        await router.client.aclose()
    run(body())


def test_reservation_gates_active_sibling_without_counting_tool_time():
    """Concurrent same-program arrivals cannot refill a reserved backend.
    The held request is liveness, but its wait is not learned as a tool gap."""
    async def body():
        router = make_router(
            capacity=1_000, victim_policy="size",
            use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        sibling = add_program(
            router, "sibling", tokens=600,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        sibling.in_flight = 1
        add_paused_program(
            router, "owner", tokens=500, step_count=3,
            status=ProgramStatus.REASONING)
        router.global_waiting_queue["owner"].ready_since = (
            time.monotonic() - 20.0)
        await router._greedy_resume()
        assert router._capacity_reservation is not None

        task = asyncio.create_task(router.update_program_before_request(
            "sibling", sibling, PAYLOAD))
        await asyncio.sleep(0.02)
        assert not task.done()
        assert sibling.reservation_waiters == 1
        assert sibling.in_flight == 1

        # The existing request completes. Reservation-gated demand remains
        # max-folded, but phase state becomes a safe drain victim.
        sibling.in_flight = 0
        router.update_program_after_request(
            "sibling", sibling, total_tokens=600)
        assert sibling.status == ProgramStatus.ACTING
        await router._greedy_resume()
        assert sibling.state == ProgramState.PAUSED
        assert sibling.status == ProgramStatus.REASONING
        assert sibling.acting_since is None

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert sibling.reservation_waiters == 0
        await router.client.aclose()
    run(body())


def test_reservation_gate_handoff_migrates_and_serves_on_other_backend():
    """A drained sibling must leave the special refill gate immediately.

    It becomes an ordinary capacity waiter and may use an unrelated replica
    while the original reservation remains pinned.  Merely registering it on
    that replica without waking its request is a counted-capacity ghost.
    """
    async def body():
        router = make_router(
            num_backends=2, capacity=1_000,
            victim_policy="size", use_acting_token_decay=False,
            ready_fairness_halflife=10.0)
        sibling = add_program(
            router, "sibling", tokens=600,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        sibling.in_flight = 1
        owner = add_paused_program(
            router, "owner", tokens=500, step_count=3,
            status=ProgramStatus.REASONING,
            origin_backend="http://backend0")
        # Model the owner's live capacity-wait coroutine so its reservation
        # remains held through the resume-to-admit handoff.
        owner.waiters = 1
        router.global_waiting_queue["owner"].ready_since = (
            time.monotonic() - 20.0)
        await router._greedy_resume()
        reservation = router._capacity_reservation
        assert reservation is not None
        assert reservation.backend_url == "http://backend0"

        gate_task = asyncio.create_task(router.update_program_before_request(
            "sibling", sibling, PAYLOAD))
        await asyncio.sleep(0.02)
        assert sibling.reservation_waiters == 1

        sibling.in_flight = 0
        router.update_program_after_request(
            "sibling", sibling, total_tokens=600)
        await router._greedy_resume()
        assert sibling.state == ProgramState.PAUSED
        await asyncio.sleep(0)
        assert sibling.reservation_waiters == 0
        assert sibling.waiters == 1

        # backend0 stays pinned for owner; backend1 remains work-conserving.
        await router._greedy_resume()
        assert await asyncio.wait_for(gate_task, timeout=1.0)
        assert sibling.state == ProgramState.ACTIVE
        assert sibling.backend_url == "http://backend1"
        assert sibling.waiters == 0
        assert router._capacity_reservation is reservation

        owner.waiters = 0
        router._clear_capacity_reservation(reservation)
        await router.client.aclose()
    run(body())


def test_ready_fairness_eviction_threshold_does_not_shrink_with_population():
    """H has the same meaning with one or 48 cached programs: queue size
    must not turn a ten-second eviction threshold into a sub-second one."""
    async def body():
        router = make_router(capacity=5_000, victim_policy="size",
                             use_acting_token_decay=False,
                             ready_fairness_halflife=10.0)
        residents = []
        for index in range(48):
            residents.append(add_program(
                router, f"resident-{index}", tokens=0,
                status=ProgramStatus.ACTING,
                backend_url="http://backend0", acting_age=30.0))
        waiting = add_paused_program(
            router, "waiting", tokens=200, step_count=3,
            status=ProgramStatus.REASONING)
        info = router.global_waiting_queue["waiting"]
        info.ready_since = time.monotonic() - 9.9

        await router._greedy_resume()
        assert waiting.state == ProgramState.PAUSED
        assert all(state.state == ProgramState.ACTIVE for state in residents)

        info.ready_since = time.monotonic() - 10.1
        await router._greedy_resume()
        assert waiting.state == ProgramState.ACTIVE
        assert sum(state.state == ProgramState.PAUSED
                   for state in residents) == 1
        await router.client.aclose()
    run(body())


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_ready_fairness_rejects_invalid_halflife(value):
    with pytest.raises(ValueError, match="ready_fairness_halflife"):
        make_router(ready_fairness_halflife=value)


@pytest.mark.parametrize("value", [-1.0, float("nan"), float("inf")])
def test_ready_fairness_rejects_invalid_reservation_threshold(value):
    with pytest.raises(ValueError, match="ready_reservation_after"):
        make_router(ready_reservation_after=value)


def test_reservation_threshold_requires_fairness_aging():
    with pytest.raises(
            ValueError, match="requires ready_fairness_halflife"):
        make_router(
            ready_fairness_halflife=0.0,
            ready_reservation_after=30.0)


# -----------------------------------------------------------------------------
# Per-ready-request output headroom
# -----------------------------------------------------------------------------

def test_output_reserve_counts_live_and_pending_request_multiplicity():
    router = make_router(capacity=10_000, ready_output_reserve_tokens=1_000)
    state = add_program(
        router, "p", tokens=1_000, status=ProgramStatus.REASONING,
        backend_url="http://backend0")
    backend = router.backends["http://backend0"]

    # A REASONING state always represents at least the request currently
    # entering admission, even before in_flight is committed.
    assert backend.request_headroom_tokens(state) == 1_000
    state.in_flight = 2
    state.waiters = 1
    state.reservation_waiters = 2
    assert backend.request_headroom_tokens(state) == 5_000

    # A gated request remains real demand when the resident flips ACTING so
    # it can be demoted at a safe boundary.
    state.status = ProgramStatus.ACTING
    state.in_flight = 0
    state.waiters = 0
    assert backend.request_headroom_tokens(state) == 2_000
    run(router.client.aclose())


def test_output_reserve_sums_independent_same_id_prompt_branches():
    async def body():
        router = make_router(
            capacity=80_000,
            scheduler_interval=3_600,
            ready_output_reserve_tokens=4_096,
        )
        router.char_to_token_ratio = 1.0
        state = add_program(
            router, "shared-session", tokens=60_488,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        state.step_count = 1
        state.in_flight = 1
        payload = {
            "messages": [{"role": "user", "content": "x" * 13_700}]
        }
        estimate = int(len(json.dumps(payload, ensure_ascii=False)))
        sibling_key = object()

        sibling = asyncio.create_task(router.admit_request(
            "shared-session", state, payload, request_key=sibling_key))
        await asyncio.sleep(0.05)

        # This mirrors the real failed-run overlap: independent conversations
        # shared one program id (60,488 + roughly 13,815 prompt tokens). A max
        # fold plus 2R would fit in 80K and undercount physical KV; the opt-in
        # path reserves both full prompts and therefore gates the sibling.
        assert state.total_tokens == 60_488 + estimate
        assert state.reservation_waiters == 1
        assert not sibling.done()

        sibling.cancel()
        await asyncio.gather(sibling, return_exceptions=True)
        state.in_flight = 0
        router.update_program_after_request(
            "shared-session", state, total_tokens=60_488)
        # Once the last live branch finishes, authoritative usage removes the
        # conservative overlap reservation rather than leaking it forever.
        assert state.total_tokens == 60_488
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_zero_keeps_legacy_same_id_max_fold():
    async def body():
        router = make_router(capacity=100_000)
        router.char_to_token_ratio = 1.0
        state = add_program(
            router, "shared-session", tokens=60_488,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        state.step_count = 1
        state.in_flight = 1
        payload = {
            "messages": [{"role": "user", "content": "x" * 13_700}]
        }

        assert await router.admit_request("shared-session", state, payload)
        assert state.total_tokens == 60_488
        assert state.in_flight == 2
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_cancelled_prompt_is_removed_for_surviving_waiter():
    async def body():
        router = make_router(
            capacity=2_000,
            scheduler_interval=3_600,
            ready_output_reserve_tokens=100,
        )
        router.char_to_token_ratio = 1.0
        add_program(
            router, "hog", tokens=1_900, status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        payload = {
            "messages": [{"role": "user", "content": "x" * 500}]
        }
        estimate = int(len(json.dumps(payload, ensure_ascii=False)))
        state = router.get_or_create_program("shared-session")
        first_key, cancelled_key = object(), object()
        first = asyncio.create_task(router.admit_request(
            "shared-session", state, payload, request_key=first_key))
        await asyncio.sleep(0.05)
        second = asyncio.create_task(router.admit_request(
            "shared-session", state, payload, request_key=cancelled_key))
        await asyncio.sleep(0.05)
        assert state.waiters == 2
        assert state.total_tokens == 2 * estimate

        second.cancel()
        await asyncio.gather(second, return_exceptions=True)
        assert state.waiters == 1
        assert state.total_tokens == estimate
        assert cancelled_key not in state.request_tokens

        await router.release_program("hog")
        await router._greedy_resume()
        assert await asyncio.wait_for(first, timeout=1.0)
        assert state.in_flight == 1
        state.in_flight = 0
        router.requests_in_flight = 0
        router.update_program_after_request(
            "shared-session", state, estimate, request_key=first_key)
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_intermediate_actual_updates_exact_branch():
    async def body():
        router = make_router(
            capacity=10_000, ready_output_reserve_tokens=100)
        router.char_to_token_ratio = 1.0
        state = router.get_or_create_program("shared-session")
        key_a, key_b = object(), object()
        payload_a = {
            "messages": [{"role": "user", "content": "a" * 100}]
        }
        payload_b = {
            "messages": [{"role": "user", "content": "b" * 100}]
        }
        estimate_a = int(len(json.dumps(payload_a, ensure_ascii=False)))
        estimate_b = int(len(json.dumps(payload_b, ensure_ascii=False)))
        assert await router.admit_request(
            "shared-session", state, payload_a, request_key=key_a)
        assert await router.admit_request(
            "shared-session", state, payload_b, request_key=key_b)
        assert state.total_tokens == estimate_a + estimate_b

        # Completion A was underestimated by 50 tokens. Its exact correction
        # must be added to still-live B rather than max-folded away.
        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, estimate_a + 50,
            prompt_tokens=100, request_key=key_a)
        assert state.total_tokens == estimate_a + 50 + estimate_b

        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, estimate_b + 20,
            prompt_tokens=100, request_key=key_b)
        assert state.total_tokens == max(estimate_a + 50, estimate_b + 20)
        assert not state.request_tokens
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_duplicate_keyed_finalizer_is_idempotent():
    async def body():
        router = make_router(
            capacity=10_000, ready_output_reserve_tokens=100)
        router.char_to_token_ratio = 1.0
        state = router.get_or_create_program("shared-session")
        key_a, key_b = object(), object()
        payload_a = {
            "messages": [{"role": "user", "content": "a" * 200}]
        }
        payload_b = {
            "messages": [{"role": "user", "content": "b" * 100}]
        }
        estimate_a = int(len(json.dumps(payload_a, ensure_ascii=False)))
        estimate_b = int(len(json.dumps(payload_b, ensure_ascii=False)))
        assert await router.admit_request(
            "shared-session", state, payload_a, request_key=key_a)
        assert await router.admit_request(
            "shared-session", state, payload_b, request_key=key_b)

        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, estimate_a,
            prompt_tokens=100, request_key=key_a)
        expected = estimate_a + estimate_b
        assert state.total_tokens == expected

        # A repeated stream teardown callback for A must not remove, shrink,
        # or re-estimate B's still-live accounting entry.
        router.update_program_after_request(
            "shared-session", state, estimate_a,
            prompt_tokens=100, request_key=key_a)
        assert state.total_tokens == expected
        assert set(state.request_tokens) == {key_b}

        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, estimate_b,
            prompt_tokens=100, request_key=key_b)
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_anonymous_direct_siblings_finish_out_of_order_safely():
    async def body():
        router = make_router(
            capacity=10_000, ready_output_reserve_tokens=100)
        router.char_to_token_ratio = 1.0
        state = router.get_or_create_program("shared-session")
        large = {
            "messages": [{"role": "user", "content": "a" * 1_000}]
        }
        small = {
            "messages": [{"role": "user", "content": "b" * 100}]
        }
        large_tokens = int(len(json.dumps(large, ensure_ascii=False)))
        small_tokens = int(len(json.dumps(small, ensure_ascii=False)))
        assert await router.admit_request("shared-session", state, large)
        assert await router.admit_request("shared-session", state, small)

        # Anonymous programmatic callers provide no stable identity with
        # which to match completion order. They therefore keep the legacy
        # max-fold instead of pretending a FIFO maps responses to requests.
        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, small_tokens)
        assert state.total_tokens == large_tokens

        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, large_tokens)
        assert state.total_tokens == large_tokens
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_abandoned_branch_drops_only_its_prompt():
    async def body():
        router = make_router(
            capacity=10_000, ready_output_reserve_tokens=100)
        router.char_to_token_ratio = 1.0
        state = router.get_or_create_program("shared-session")
        key_a, key_b = object(), object()
        payload_a = {
            "messages": [{"role": "user", "content": "a" * 200}]
        }
        payload_b = {
            "messages": [{"role": "user", "content": "b" * 300}]
        }
        estimate_a = int(len(json.dumps(payload_a, ensure_ascii=False)))
        assert await router.admit_request(
            "shared-session", state, payload_a, request_key=key_a)
        assert await router.admit_request(
            "shared-session", state, payload_b, request_key=key_b)

        # B was admitted but the client disconnected before proxying it.
        state.in_flight -= 1
        router.requests_in_flight -= 1
        await router.rollback_abandoned_admission(
            "shared-session", state, request_key=key_b)
        assert state.total_tokens == estimate_a
        assert set(state.request_tokens) == {key_a}
        assert state.branch_peak_tokens == 0

        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, estimate_a, request_key=key_a)
        assert state.total_tokens == estimate_a
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_uses_each_request_context_for_ratio_update():
    async def body():
        router = make_router(
            capacity=10_000, ready_output_reserve_tokens=100)
        router.char_to_token_ratio = 1.0
        state = router.get_or_create_program("shared-session")
        key_a, key_b = object(), object()
        payload_a = {
            "messages": [{"role": "user", "content": "a" * 1_000}]
        }
        payload_b = {
            "messages": [{"role": "user", "content": "b" * 100}]
        }
        context_a = len(json.dumps(payload_a, ensure_ascii=False))
        assert await router.admit_request(
            "shared-session", state, payload_a, request_key=key_a)
        assert await router.admit_request(
            "shared-session", state, payload_b, request_key=key_b)

        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, total_tokens=1_100,
            prompt_tokens=100, request_key=key_a)
        assert router.char_to_token_ratio == pytest.approx(context_a / 100)

        state.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "shared-session", state, total_tokens=200,
            prompt_tokens=100, request_key=key_b)
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_weight_sync_arrivals_do_not_count_old_context():
    async def body():
        router = make_router(
            capacity=10_000, ready_output_reserve_tokens=100)
        router.char_to_token_ratio = 1.0
        state = add_program(
            router, "shared-session", tokens=600,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0")
        state.step_count = 1
        key_a, key_b = object(), object()
        payload_a = {
            "messages": [{"role": "user", "content": "a" * 600}]
        }
        payload_b = {
            "messages": [{"role": "user", "content": "b" * 140}]
        }
        estimate_a = int(len(json.dumps(payload_a, ensure_ascii=False)))
        estimate_b = int(len(json.dumps(payload_b, ensure_ascii=False)))

        await router.begin_weight_sync()
        task_a = asyncio.create_task(router.admit_request(
            "shared-session", state, payload_a, request_key=key_a))
        task_b = asyncio.create_task(router.admit_request(
            "shared-session", state, payload_b, request_key=key_b))
        await asyncio.sleep(0.05)
        assert state.waiters == 2
        await router.end_weight_sync()
        assert await asyncio.wait_for(task_a, timeout=1.0)
        assert await asyncio.wait_for(task_b, timeout=1.0)

        # The old 600-token ACTING context is superseded by A's next prompt;
        # barrier waiter counts must not make it a fictional third branch.
        assert state.total_tokens == estimate_a + estimate_b
        assert state.in_flight == 2
        await router.release_program("shared-session")
        await router.client.aclose()
    run(body())


def test_output_reserve_retired_stream_cannot_mutate_recreated_queue_entry():
    async def body():
        router = make_router(
            capacity=10_000, ready_output_reserve_tokens=100)
        key = object()
        old = router.get_or_create_program("p")
        assert await router.admit_request(
            "p", old, PAYLOAD, request_key=key)
        assert await router.release_program("p")
        assert old.retired_backend == "http://backend0"

        new = add_paused_program(
            router, "p", tokens=321, step_count=2,
            status=ProgramStatus.REASONING)
        info = router.global_waiting_queue["p"]
        router.update_program_tokens_streaming(
            old, 50, request_key=key)
        assert info.total_tokens == 321
        assert new.total_tokens == 321

        old.in_flight -= 1
        router.requests_in_flight -= 1
        router.update_program_after_request(
            "p", old, old.total_tokens, request_key=key)
        await router.release_program("p", expected_state=new)
        await router.client.aclose()
    run(body())


def test_output_reserve_is_opt_in_and_new_admission_is_token_based():
    plain = make_router(capacity=1_000)
    guarded = make_router(
        capacity=1_000, ready_output_reserve_tokens=300)
    for router in (plain, guarded):
        add_program(
            router, "resident", tokens=500, status=ProgramStatus.ACTING,
            backend_url="http://backend0")

    # 100 prompt + 100 normal buffer fits in the 400 free tokens. Adding the
    # 300-token output reservation does not. There is no request-count cap.
    assert plain._select_backend_for_new_program(100) == "http://backend0"
    assert guarded._select_backend_for_new_program(100) is None
    run(plain.client.aclose())
    run(guarded.client.aclose())


def test_output_reserve_queues_existing_returner_until_tokens_fit():
    async def body():
        router = make_router(
            capacity=2_000,
            ready_fairness_halflife=10.0,
            ready_output_reserve_tokens=500,
        )
        add_program(
            router, "resident", tokens=1_200,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0")
        returning = add_program(
            router, "returning", tokens=600,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0")
        returning.step_count = 1
        payload = {
            "messages": [{"role": "user", "content": "x" * 3_000}]
        }

        task = asyncio.create_task(router.admit_request(
            "returning", returning, payload))
        await asyncio.sleep(0.05)
        assert not task.done()
        assert returning.state == ProgramState.PAUSED
        assert "returning" in router.global_waiting_queue

        await router.release_program("resident")
        await router._greedy_resume()
        assert await asyncio.wait_for(task, timeout=2.0)
        assert returning.in_flight == 1
        assert router.backends["http://backend0"].remaining_capacity() >= 0
        await router.client.aclose()
    run(body())


def test_output_reserve_preserves_decay_then_repairs_raw_overflow():
    async def body():
        router = make_router(
            capacity=2_000,
            ready_fairness_halflife=10.0,
            ready_output_reserve_tokens=500,
            acting_token_halflife=1.0,
        )
        idle = add_program(
            router, "idle", tokens=1_200,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0", acting_age=30.0)
        returning = add_program(
            router, "returning", tokens=600,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0")
        returning.step_count = 1
        payload = {
            "messages": [{"role": "user", "content": "x" * 3_000}]
        }

        # Raw occupancy is over capacity, but the long-idle ACTING context is
        # intentionally cheap in TA's resume ledger. Headroom mode must not
        # silently turn TA into a non-decaying scheduler.
        assert await router.admit_request("returning", returning, payload)
        assert returning.in_flight == 1
        assert idle.state == ProgramState.ACTIVE

        # The normal raw reconciliation then demotes only safe ACTING state.
        await router._reconcile()
        assert idle.state == ProgramState.PAUSED
        assert router.backends["http://backend0"].remaining_capacity() >= 0
        await router.client.aclose()
    run(body())


def test_output_reserve_holds_concurrent_sibling_for_incremental_headroom():
    async def body():
        router = make_router(
            capacity=2_400,
            ready_fairness_halflife=10.0,
            ready_output_reserve_tokens=500,
        )
        sibling = add_program(
            router, "siblings", tokens=500,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        sibling.step_count = 1
        sibling.in_flight = 1
        add_program(
            router, "resident", tokens=1_000,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0")

        task = asyncio.create_task(router.admit_request(
            "siblings", sibling, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()
        assert sibling.reservation_waiters == 1

        await router.release_program("resident")
        assert await asyncio.wait_for(task, timeout=2.0)
        assert sibling.in_flight == 2
        backend = router.backends["http://backend0"]
        assert backend.request_headroom_tokens(sibling) == 1_000
        assert backend.remaining_capacity() >= 0
        await router.client.aclose()
    run(body())


def test_output_reserve_intermediate_sibling_completion_wakes_gate():
    async def body():
        sibling_estimate = int(
            len(json.dumps(PAYLOAD, ensure_ascii=False)) / 5.0)
        router = make_router(
            capacity=1_000 + sibling_estimate,
            scheduler_interval=3_600,
            ready_output_reserve_tokens=200,
        )
        siblings = add_program(
            router, "siblings", tokens=500,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        siblings.step_count = 1
        siblings.in_flight = 2

        third = asyncio.create_task(router.admit_request(
            "siblings", siblings, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not third.done()
        assert siblings.reservation_waiters == 1
        router._scheduler_wake.clear()

        # 500 context + 100 buffer + 3*200 headroom cannot fit. Finishing one
        # existing branch releases exactly one R while another branch remains
        # live; that early finalization path must wake the third request now.
        siblings.in_flight -= 1
        router.update_program_after_request("siblings", siblings, 500)
        assert await asyncio.wait_for(third, timeout=1.0)
        assert siblings.in_flight == 2
        assert siblings.reservation_waiters == 0
        assert (router.backends["http://backend0"].remaining_capacity()
                == sibling_estimate)
        await router.client.aclose()
    run(body())


def test_output_reserve_handoff_restores_reasoning_after_sibling_finishes():
    async def body():
        sibling_estimate = int(
            len(json.dumps(PAYLOAD, ensure_ascii=False)) / 5.0)
        router = make_router(
            capacity=1_000 + sibling_estimate,
            ready_output_reserve_tokens=200,
        )
        siblings = add_program(
            router, "siblings", tokens=500,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        siblings.step_count = 1
        siblings.in_flight = 1
        add_program(
            router, "idle", tokens=100,
            status=ProgramStatus.ACTING,
            backend_url="http://backend0")

        gated = asyncio.create_task(router.admit_request(
            "siblings", siblings, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not gated.done()
        assert siblings.reservation_waiters == 1

        # The first branch finishing moves the shared state through ACTING so
        # it is safe to demote.  The admitted successor must restore the
        # non-decaying REASONING phase before its in-flight commit.
        siblings.in_flight -= 1
        router.update_program_after_request("siblings", siblings, 500)
        assert siblings.status == ProgramStatus.ACTING
        assert await asyncio.wait_for(gated, timeout=2.0)
        assert siblings.in_flight == 1
        assert siblings.status == ProgramStatus.REASONING
        assert siblings.acting_since is None
        await router.client.aclose()
    run(body())


def test_output_reserve_handoff_prices_own_context_at_reasoning_weight():
    async def body():
        router = make_router(
            capacity=1_000,
            ready_output_reserve_tokens=200,
            acting_token_halflife=1.0,
        )
        siblings = add_program(
            router, "siblings", tokens=700,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        siblings.step_count = 1
        siblings.in_flight = 1

        gated = asyncio.create_task(router.admit_request(
            "siblings", siblings, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not gated.done()

        # Output growth consumes the remaining raw KV. Once the first branch
        # finishes, the temporary ACTING state looks cheap under decay, but
        # admitting its successor would restore the whole context to full
        # REASONING weight and overflow the replica.
        router.update_program_tokens_streaming(siblings, 100)
        siblings.in_flight -= 1
        router.update_program_after_request("siblings", siblings, 800)
        siblings.acting_since = time.time() - 1.0
        await asyncio.sleep(0.05)

        assert not gated.done()
        assert siblings.state == ProgramState.PAUSED
        backend = router.backends["http://backend0"]
        assert backend.remaining_capacity() >= 0
        gated.cancel()
        await asyncio.gather(gated, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_output_reserve_cancels_pause_marks_made_stale_by_other_completions():
    router = make_router(
        capacity=2_000,
        ready_output_reserve_tokens=200,
    )
    states = [
        add_program(
            router, f"p{i}", tokens=500,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        for i in range(3)
    ]
    for state in states:
        state.in_flight = 1
    router._mark_program_for_pause("p0", states[0])
    router._mark_program_for_pause("p1", states[1])

    # Finishing unmarked p2 and then p0 removes two 200-token live-request
    # reservations, resolving the original overflow before p0's promised
    # demotion is needed.
    states[2].in_flight = 0
    router.update_program_after_request("p2", states[2], 500)
    states[0].in_flight = 0
    router.update_program_after_request("p0", states[0], 500)

    assert states[0].state == ProgramState.ACTIVE
    assert not states[0].marked_for_pause
    assert "p0" not in router.global_waiting_queue
    assert states[1].marked_for_pause
    backend = router.backends["http://backend0"]
    assert backend.remaining_capacity() == 0
    assert backend.future_paused_tokens == (
        states[1].marked_tokens + states[1].marked_headroom_tokens)
    run(router.client.aclose())


def test_output_reserve_waiter_departure_immediately_wakes_survivor():
    async def body():
        router = make_router(
            capacity=800,
            scheduler_interval=3_600,
            ready_output_reserve_tokens=200,
        )
        state = add_paused_program(
            router, "p", tokens=500, step_count=2,
            status=ProgramStatus.REASONING,
        )
        first = asyncio.create_task(
            router._wait_for_resume_or_release("p", state))
        survivor = asyncio.create_task(
            router._wait_for_resume_or_release("p", state))
        await asyncio.sleep(0.05)
        assert state.waiters == 2

        # Two pending requests require 500 context + 100 program buffer +
        # 2*200 headroom, so this state cannot yet fit in 800 tokens.
        await router._greedy_resume()
        assert state.state == ProgramState.PAUSED
        router._scheduler_wake.clear()
        scheduler = asyncio.create_task(router._scheduler_loop())

        # Removing one sibling makes the survivor an exact fit. Its released
        # R must kick the scheduler instead of adding a full tick to TTFT.
        first.cancel()
        await asyncio.gather(first, return_exceptions=True)
        await asyncio.wait_for(survivor, timeout=1.0)
        assert state.state == ProgramState.ACTIVE
        assert state.waiters == 0

        router._scheduler_stop = True
        router._scheduler_wake.set()
        await asyncio.wait_for(scheduler, timeout=1.0)
        await router.client.aclose()
    run(body())


def test_released_inflight_branches_keep_output_headroom_until_last_finalize():
    async def body():
        router = make_router(
            capacity=5_000, ready_output_reserve_tokens=400)
        state = add_program(
            router, "p", tokens=1_000,
            status=ProgramStatus.REASONING,
            backend_url="http://backend0")
        state.in_flight = 2
        backend = router.backends["http://backend0"]
        before = backend.remaining_capacity()

        assert await router.release_program("p")
        assert backend.retired_tokens == 1_800
        assert backend.remaining_capacity() == before

        state.in_flight -= 1
        router.update_program_after_request("p", state, 1_000)
        assert backend.retired_tokens == 1_800
        state.in_flight -= 1
        router.update_program_after_request("p", state, 1_000)
        assert backend.retired_tokens == 0
        assert backend.retired_count == 0
        await router.client.aclose()
    run(body())


@pytest.mark.parametrize("value", [-1, 1.5, True])
def test_output_reserve_rejects_invalid_values(value):
    with pytest.raises(ValueError, match="ready_output_reserve_tokens"):
        make_router(ready_output_reserve_tokens=value)


def test_cpu_admission_denies_newcomer_when_budget_full():
    """MORI §4.3.1: a demoted program enters the CPU tier only if capacity
    permits — residents are never displaced by a newcomer. Admission order
    (not recency) decides who keeps affinity and top promotion priority."""
    async def body():
        router = make_router(capacity=10_000, cpu_cache_tokens=500)
        url = "http://backend0"
        old = add_program(router, "old", tokens=300, status=ProgramStatus.ACTING,
                          backend_url=url, acting_age=10.0)
        router._pause_program("old", old)
        assert router.global_waiting_queue["old"].tier == "cpu"

        new = add_program(router, "new", tokens=300, status=ProgramStatus.ACTING,
                          backend_url=url, acting_age=1.0)
        router._pause_program("new", new)

        resident = router.global_waiting_queue["old"]
        assert resident.tier == "cpu"  # resident keeps its spot
        assert resident.origin_backend == url
        denied = router.global_waiting_queue["new"]
        assert denied.tier == "waiting"
        assert denied.origin_backend is None
        assert new.origin_backend is None
        await router.client.aclose()
    run(body())


def test_demotion_discarded_without_modeled_cpu_cache():
    """cpu_cache_tokens=0 (default) means no offloading layer is configured:
    a demotion must be discarded, not presumed CPU-resident forever — a
    returning program has no evidence of a warm origin cache to prefer."""
    async def body():
        router = make_router(capacity=10_000)  # no cpu_cache_tokens
        p = add_program(router, "p", tokens=300, status=ProgramStatus.ACTING,
                        backend_url="http://backend0", acting_age=10.0)
        router._pause_program("p", p)

        assert router.global_waiting_queue["p"].tier == "waiting"
        assert router.global_waiting_queue["p"].origin_backend is None
        assert p.origin_backend is None
        await router.client.aclose()
    run(body())


def test_resume_prefers_origin_backend_when_it_fits():
    """MORI-style affinity: a CPU-tier program's KV plausibly still lives on
    its origin node (HBM LRU or LMCache DRAM), so resume goes there when it
    has room even if another backend has more."""
    async def body():
        router = make_router(num_backends=2, capacity=10_000)
        # backend1 has strictly more room; plain most-free would pick it.
        add_program(router, "resident", tokens=2_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        p = add_paused_program(router, "p", tokens=500, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend="http://backend0")

        await router._greedy_resume()

        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_cpu_candidate_persists_when_origin_cannot_fit_this_tick():
    """MORI's CPU queue is persistent: failing to promote this tick is not
    evidence the DRAM copy was evicted. The candidate keeps tier, origin,
    and priority — and must NOT migrate to a free replica, which would
    abandon the DRAM copy for a full re-prefill — then promotes onto its
    origin once the origin has room."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000)
        add_program(router, "hog", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        p = add_paused_program(router, "p", tokens=500, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend="http://backend0")

        await router._greedy_resume()

        # backend1 is empty and would fit p — persistence wins over migration.
        assert p.state == ProgramState.PAUSED
        entry = router.global_waiting_queue["p"]
        assert entry.tier == "cpu"
        assert entry.origin_backend == "http://backend0"
        assert not router.backends["http://backend1"]._programs

        await router.release_program("hog")
        await router._greedy_resume()  # next tick: origin has room now

        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_cpu_candidate_survives_transient_origin_unhealthiness():
    """A metrics blip is not an eviction: an unhealthy origin must not
    destroy CPU residency — the candidate stays queued, keeps its tier, and
    promotes onto the origin once health returns."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000)
        p = add_paused_program(router, "p", tokens=500, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend="http://backend0")
        router.backends["http://backend0"].metrics_client.healthy = False

        await router._greedy_resume()

        assert p.state == ProgramState.PAUSED
        entry = router.global_waiting_queue["p"]
        assert entry.tier == "cpu"
        assert entry.origin_backend == "http://backend0"

        router.backends["http://backend0"].metrics_client.healthy = True
        await router._greedy_resume()

        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_cpu_candidate_swaps_on_origin_before_migrating():
    """MORI §4.3.1: CPU promotions preserve replica affinity. A CPU-tier
    candidate whose origin holds a more-idle ACTING victim must displace it
    and stay on its origin — not migrate to an empty replica and abandon its
    warm DRAM copy for a full re-prefill."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000,
                             use_acting_token_decay=False,
                             victim_policy="idleness")
        url = "http://backend0"
        victim = add_program(router, "victim", tokens=900, status=ProgramStatus.ACTING,
                             backend_url=url, acting_age=300.0)
        victim.step_windows.append([1.0, 10.0])  # idle resident on the origin
        p = add_paused_program(router, "p", tokens=700, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend=url)  # CPU tier; backend1 is empty
        p.step_windows.append([10.0, 0.5])

        await router._greedy_resume()

        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == url  # origin, not the empty backend1
        assert victim.state == ProgramState.PAUSED
        assert not router.backends["http://backend1"]._programs
        await router.client.aclose()
    run(body())


def test_cpu_candidate_persists_even_when_swap_finds_no_victim():
    """Under the idleness policy too: no eligible origin victim means no
    promotion this tick, never a CPU→waiting downgrade — inability to
    promote is not evidence the DRAM copy was evicted."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000,
                             use_acting_token_decay=False,
                             victim_policy="idleness")
        # Both backends full of REASONING hogs (not swap victims).
        add_program(router, "hog0", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        add_program(router, "hog1", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend1")
        p = add_paused_program(router, "p", tokens=700, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend="http://backend0")

        await router._greedy_resume()

        assert p.state == ProgramState.PAUSED
        entry = router.global_waiting_queue["p"]
        assert entry.tier == "cpu"
        assert entry.origin_backend == "http://backend0"
        assert p.origin_backend == "http://backend0"
        await router.client.aclose()
    run(body())


def test_cpu_candidate_reclassified_when_origin_leaves_config():
    """The one router-visible eviction event: the origin backend no longer
    exists, so the DRAM copy is unreachable. Only then is CPU residency
    destroyed — the candidate is reclassified to waiting and takes the
    cross-replica path in the same pass."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000)
        p = add_paused_program(router, "p", tokens=500, step_count=3,
                               status=ProgramStatus.REASONING,
                               origin_backend="http://backend0")
        del router.backends["http://backend0"]

        await router._greedy_resume()

        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == "http://backend1"
        await router.client.aclose()
    run(body())


def test_spilled_program_placed_most_available_not_affinity():
    """A waiting-tier (spilled/discarded) program has no resident KV, so
    stickiness buys nothing: placement is the papers' most-available rule —
    here the EMPTIER backend, even though the program's stale origin is the
    loaded one (which also fits and which a tightest-fit rule would pick)."""
    async def body():
        router = make_router(num_backends=2, capacity=10_000)
        add_program(router, "resident", tokens=2_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        # Waiting tier: no origin_backend on the queue entry; the stale
        # Program-level origin points at the loaded backend and must not pull.
        p = add_paused_program(router, "p", tokens=500, step_count=3,
                               status=ProgramStatus.REASONING)
        p.origin_backend = "http://backend0"

        await router._greedy_resume()

        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == "http://backend1"
        await router.client.aclose()
    run(body())


def test_step_windows_recorded_across_request_cycle():
    async def body():
        router = make_router()
        state = router.get_or_create_program("p")
        await router.update_program_before_request("p", state, PAYLOAD)
        router.update_program_after_request("p", state, total_tokens=50, prompt_tokens=40)
        assert len(state.step_windows) == 1
        assert state.step_windows[0][1] == 0.0  # acting half not filled yet

        await asyncio.sleep(0.05)  # simulated tool call
        await router.update_program_before_request("p", state, PAYLOAD)
        assert state.step_windows[0][1] >= 0.04  # filled at next arrival
        assert state.step_windows[0][0] >= 0.0
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Prefix sharing: cached_tokens is recorded as a diagnostic, NEVER a capacity
# credit. It attests that dedup happened at one instant — against whatever the
# engine had cached (another program, a released program's leftovers, external
# LMCache) — not that a currently counted resident still owns the prefix.
# Sound credit needs engine-side attribution; until then capacity counts every
# program's tokens in full.
# -----------------------------------------------------------------------------

def test_first_request_cached_tokens_are_diagnostic_only():
    """cached_tokens on a program's first request is recorded (engine-attested
    evidence that dedup happened) but must not expand capacity: it does not
    say whose cache was hit, so it is not safe headroom."""
    async def body():
        router = make_router()  # capacity 10_000
        backend = router.backends["http://backend0"]
        state = add_program(router, "p", tokens=0, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        await router.update_program_before_request("p", state, PAYLOAD)  # step 1
        router.update_program_after_request("p", state, total_tokens=5_000,
                                            prompt_tokens=4_500, cached_tokens=3_000)
        assert state.shared_prefix_tokens == 3_000
        assert backend.shared_prefix_tokens == 3_000  # surfaced diagnostically

        await router.update_program_before_request("p", state, PAYLOAD)
        state.total_tokens = 5_000
        assert backend.remaining_capacity() == 10_000 - (5_000 + 100)  # no credit
        await router.client.aclose()
    run(body())


def test_later_step_cached_tokens_not_recorded():
    """Step-2+ cache hits are dominated by self-reuse of the program's own
    prior context: they say nothing about cross-program sharing and never
    update the diagnostic."""
    async def body():
        router = make_router()
        backend = router.backends["http://backend0"]
        state = add_program(router, "p", tokens=0, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        state.step_count = 2  # not its first request
        router.update_program_after_request("p", state, total_tokens=5_000,
                                            prompt_tokens=4_500, cached_tokens=4_500)
        assert state.shared_prefix_tokens == 0
        assert backend.shared_prefix_tokens == 0
        await router.client.aclose()
    run(body())


def test_unresident_prefill_earns_no_credit():
    """A 9K program registered before its prefill lands in the engine must
    not create 9K of 'savings' (usage-gauge inference did exactly that and
    admitted a second unrelated 9K request into a 10K backend)."""
    async def body():
        from ThunderAgent.backend.vllm_metrics import VLLMMetrics

        router = make_router()  # capacity 10_000
        backend = router.backends["http://backend0"]
        add_program(router, "p", tokens=9_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        # Engine sample taken before the prefill is resident: usage = 0.
        backend.metrics_client.metrics_history.append(
            VLLMMetrics(kv_cache_usage_perc=0.0, timestamp=time.time()))

        async def fetch_ok():
            return True
        backend.metrics_client.fetch_metrics = fetch_ok
        await router._maintenance_check()

        assert backend.remaining_capacity() == 10_000 - (9_000 + 100)
        assert router._select_backend_for_new_program(9_000) is None
        await router.client.aclose()
    run(body())


def test_metrics_dict_keeps_deprecated_shared_tokens_key():
    """/metrics compat: dashboards reading the old credit field must not
    break on a missing key. It is retained pinned to 0 — the only safe
    value — alongside the shared_prefix_tokens diagnostic."""
    async def body():
        router = make_router()
        backend = router.backends["http://backend0"]
        state = add_program(router, "p", tokens=100, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        state.shared_prefix_tokens = 40
        d = backend.to_dict()
        assert d["shared_tokens"] == 0
        assert d["shared_prefix_tokens"] == 40
        await router.client.aclose()
    run(body())


def test_cached_tokens_never_expand_capacity_after_source_release():
    """Reviewer repro: a recipient's attested hits do not prove a currently
    counted resident owns the prefix. Source 9K seeds recipient 9K (8K
    cached); after the source is released, treating the 8K as headroom would
    report 9,100 free and admit another unrelated 9K program into a 10,200
    backend."""
    async def body():
        router = make_router(capacity=10_200)
        backend = router.backends["http://backend0"]
        add_program(router, "source", tokens=9_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        recipient = add_program(router, "recipient", tokens=9_000,
                                status=ProgramStatus.REASONING,
                                backend_url="http://backend0")
        recipient.shared_prefix_tokens = 8_000  # attested on its first request

        await router.release_program("source")

        assert backend.remaining_capacity() == 10_200 - (9_000 + 100)
        assert router._select_backend_for_new_program(9_000) is None
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# In-flight request counter
# -----------------------------------------------------------------------------

def test_concurrent_finalize_stays_reasoning_until_last_request():
    async def body():
        router = make_router()
        state = add_program(router, "p", tokens=10, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        state.in_flight = 2

        # First of two concurrent requests finishes (app decrements first).
        state.in_flight -= 1
        router.update_program_after_request("p", state, total_tokens=500, prompt_tokens=0)
        assert state.status == ProgramStatus.REASONING
        assert state.total_tokens == 500

        # Last one finishes: now the program leaves the GPU.
        state.in_flight -= 1
        router.update_program_after_request("p", state, total_tokens=300, prompt_tokens=0)
        assert state.status == ProgramStatus.ACTING
        assert state.total_tokens == 500  # max across branches, not last-writer
        await router.client.aclose()
    run(body())


def test_pause_victim_selection_skips_program_with_request_in_flight():
    """Regression: _get_acting_programs_sorted filtered waiters but not
    in_flight, so _pause_until_safe could pause a program whose sibling
    request was still decoding — unregistering tokens whose KV is physically
    live (the swap path already filtered both)."""
    async def body():
        router = make_router(capacity=1_000)
        backend = router.backends["http://backend0"]
        busy = add_program(router, "busy", tokens=800, status=ProgramStatus.ACTING,
                           backend_url="http://backend0")
        busy.in_flight = 1  # a sibling branch is still decoding
        idle = add_program(router, "idle", tokens=700, status=ProgramStatus.ACTING,
                           backend_url="http://backend0")

        assert backend.capacity_overflow() > 0
        await router._pause_until_safe(backend)

        assert idle.state == ProgramState.PAUSED  # the safe victim
        assert busy.state == ProgramState.ACTIVE  # never a victim while decoding
        assert busy.backend_url == "http://backend0"
        assert "busy" not in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_pause_program_refuses_live_work():
    """Defense in depth at the choke point: whatever path reaches
    _pause_program, a program with a request decoding or held must never be
    unregistered."""
    async def body():
        router = make_router(capacity=1_000)
        backend = router.backends["http://backend0"]
        state = add_program(router, "p", tokens=500, status=ProgramStatus.ACTING,
                            backend_url="http://backend0")
        state.in_flight = 1

        router._pause_program("p", state)
        assert state.state == ProgramState.ACTIVE
        assert "p" in backend._programs
        assert "p" not in router.global_waiting_queue

        state.in_flight = 0
        state.waiters = 1
        router._pause_program("p", state)
        assert state.state == ProgramState.ACTIVE

        state.waiters = 0
        router._pause_program("p", state)
        assert state.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_marked_program_pause_waits_for_last_in_flight_request():
    """A REASONING program marked for pause whose branches are still decoding
    must keep its mark (and its pledged future_paused_tokens) until the LAST
    request finalizes; first-response-wins used to pause it under a live
    sibling."""
    async def body():
        router = make_router(capacity=1_000)
        backend = router.backends["http://backend0"]
        state = add_program(router, "p", tokens=500, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        state.in_flight = 2
        router._mark_program_for_pause("p", state)
        assert backend.future_paused_tokens == 500

        # First branch finishes: sibling still decoding — no flip, no pause.
        state.in_flight -= 1
        router.update_program_after_request("p", state, total_tokens=500, prompt_tokens=0)
        assert state.status == ProgramStatus.REASONING
        assert state.marked_for_pause is True
        assert state.state == ProgramState.ACTIVE
        assert backend.future_paused_tokens == 500  # pledge intact

        # Last branch finishes: now the deferred pause lands.
        state.in_flight -= 1
        router.update_program_after_request("p", state, total_tokens=500, prompt_tokens=0)
        assert state.state == ProgramState.PAUSED
        assert state.marked_for_pause is False
        assert backend.future_paused_tokens == 0
        await router.client.aclose()
    run(body())


def test_fetch_metrics_probes_health_without_monitor_client():
    """Regression: with --metrics disabled fetch_metrics() returned before
    touching the network, so the maintenance loop's health probe was a no-op
    and a dead replica stayed healthy=True forever. Without a monitor-owned
    client it must create a temporary one (like fetch_cache_config) and let
    the transport result drive `healthy`."""
    async def body():
        from ThunderAgent.backend.vllm_metrics import VLLMMetricsClient
        client = VLLMMetricsClient("http://127.0.0.1:9")  # discard port: refused
        assert client.healthy is True  # optimistic default
        assert client._client is None  # no monitor running
        ok = await client.fetch_metrics()
        assert ok is False
        assert client.healthy is False
    run(body())


def test_actual_usage_corrects_estimate_for_last_request():
    """With no concurrent branches, the backend-reported usage is
    authoritative — it must be able to lower a char-ratio overestimate, or
    the error persists for the whole tool gap and can pause other programs
    unnecessarily."""
    async def body():
        router = make_router()
        state = add_program(router, "p", tokens=33, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")

        router.update_program_after_request("p", state, total_tokens=25, prompt_tokens=20)
        assert state.total_tokens == 25  # exact, not max(33, 25)
        assert state.status == ProgramStatus.ACTING
        await router.client.aclose()
    run(body())


def test_concurrent_arrival_never_lowers_live_reservation():
    """A small request arriving while a sibling branch of the same program is
    still decoding must not shrink the tracked reservation."""
    async def body():
        router = make_router(capacity=200_000)
        state = add_program(router, "p", tokens=0, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        big = {"messages": [{"role": "user", "content": "x" * 50_000}]}
        small = {"messages": [{"role": "user", "content": "sub"}]}

        assert await router.update_program_before_request("p", state, big)
        state.in_flight = 1  # the route increments after before_request returns
        big_reservation = state.total_tokens
        assert big_reservation > 5_000

        assert await router.update_program_before_request("p", state, small)
        assert state.total_tokens == big_reservation  # max-fold, not overwrite

        # With nothing in flight the estimate tracks the new payload again.
        state.in_flight = 0
        assert await router.update_program_before_request("p", state, small)
        assert state.total_tokens < 1_000
        await router.client.aclose()
    run(body())


def test_queued_sibling_reservation_survives_small_arrival():
    """in_flight only increments after the queue wait completes, so a big
    request that is still queued protects its reservation via the waiters
    count — a small sibling arriving meanwhile must not shrink it to the
    point both get resumed into a backend that fits neither."""
    async def body():
        router = make_router(capacity=200_000)
        state = add_program(router, "p", tokens=0, status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        big = {"messages": [{"role": "user", "content": "x" * 50_000}]}
        small = {"messages": [{"role": "user", "content": "sub"}]}

        assert await router.update_program_before_request("p", state, big)
        big_reservation = state.total_tokens
        assert big_reservation > 5_000

        state.waiters = 1  # the big request is queued, not yet in flight
        assert await router.update_program_before_request("p", state, small)
        assert state.total_tokens == big_reservation
        await router.client.aclose()
    run(body())


def test_cancelled_sibling_waiter_does_not_release_program():
    """Two requests queued on one paused program: one client disconnecting
    must not tear the program down under the other (release sets the shared
    waiting_event, which would wake the sibling into a released program)."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "big", tokens=950, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        p = router.get_or_create_program("p")
        t1 = asyncio.create_task(router.update_program_before_request("p", p, PAYLOAD))
        await asyncio.sleep(0.05)
        assert "p" in router.global_waiting_queue
        t2 = asyncio.create_task(router.update_program_before_request("p", p, PAYLOAD))
        await asyncio.sleep(0.05)
        assert p.waiters == 2

        t1.cancel()
        await asyncio.gather(t1, return_exceptions=True)
        assert "p" in router.programs          # survived the sibling's cancel
        assert "p" in router.global_waiting_queue
        assert p.state == ProgramState.PAUSED

        # Capacity frees up; the surviving request resumes normally.
        await router.release_program("big")
        await router._greedy_resume()
        assert await asyncio.wait_for(t2, timeout=2.0)
        assert p.state == ProgramState.ACTIVE
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Resume priority
# -----------------------------------------------------------------------------

def test_greedy_resume_prioritizes_pending_reasoning():
    async def body():
        router = make_router(capacity=700)
        pa = add_paused_program(router, "pa", tokens=500, step_count=3,
                                status=ProgramStatus.REASONING)
        pb = add_paused_program(router, "pb", tokens=100, step_count=1,
                                status=ProgramStatus.REASONING)

        await router._greedy_resume()

        # Only pa fits (500+100 buffer <= 700); it outranks the new program.
        assert pa.state == ProgramState.ACTIVE
        assert pb.state == ProgramState.PAUSED
        assert "pb" in router.global_waiting_queue
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Release
# -----------------------------------------------------------------------------

def test_release_active_and_paused_programs():
    async def body():
        router = make_router()
        url = "http://backend0"
        add_program(router, "active", tokens=100, status=ProgramStatus.ACTING,
                    backend_url=url)
        paused = add_paused_program(router, "paused", tokens=100, step_count=2,
                                    status=ProgramStatus.REASONING)

        assert await router.release_program("active")
        assert "active" not in router.programs
        assert "active" not in router.backends[url]._programs

        assert await router.release_program("paused")
        assert "paused" not in router.programs
        assert "paused" not in router.global_waiting_queue
        assert paused.waiting_event.is_set()  # any waiting coroutine is unblocked
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Idle lease
# -----------------------------------------------------------------------------

def test_lease_releases_idle_program_and_spares_live_ones():
    async def body():
        router = make_router(program_lease_seconds=100.0)
        url = "http://backend0"
        dead = add_program(router, "dead", tokens=50, status=ProgramStatus.ACTING,
                           backend_url=url, acting_age=200.0)
        dead.last_activity = time.time() - 200.0
        add_program(router, "fresh", tokens=50, status=ProgramStatus.ACTING,
                    backend_url=url, acting_age=1.0)

        # A program with a client coroutine blocked waiting for resume is
        # exempt even when stale.
        waiting = router.get_or_create_program("waiting")
        waiting.last_activity = time.time() - 500.0
        waiting.waiting_event = asyncio.Event()
        waiting.waiters = 1

        await router._maintenance_check()

        assert "dead" not in router.programs
        assert "dead" not in router.backends[url]._programs
        assert "fresh" in router.programs
        assert "waiting" in router.programs
        await router.client.aclose()
    run(body())


def test_lease_disabled_when_zero():
    async def body():
        router = make_router(program_lease_seconds=0.0)
        dead = add_program(router, "dead", tokens=50, status=ProgramStatus.ACTING,
                           backend_url="http://backend0", acting_age=10_000.0)
        dead.last_activity = time.time() - 10_000.0

        await router._maintenance_check()
        assert "dead" in router.programs
        await router.client.aclose()
    run(body())


def test_lease_spares_program_with_request_in_flight():
    """A slow non-streaming request has no activity heartbeat between arrival
    and completion; the lease must not reap the program mid-request."""
    async def body():
        router = make_router(program_lease_seconds=100.0)
        live = add_program(router, "live", tokens=50, status=ProgramStatus.REASONING,
                           backend_url="http://backend0")
        live.last_activity = time.time() - 200.0
        live.in_flight = 1

        await router._release_expired_programs()
        assert "live" in router.programs

        live.in_flight = 0
        await router._release_expired_programs()
        assert "live" not in router.programs
        await router.client.aclose()
    run(body())


def test_lease_collects_scheduler_paused_program_without_waiters():
    """_pause_program creates a waiting_event even when no request is queued;
    the lease exemption is keyed on live client coroutines (waiters), so a
    dead program the scheduler demoted must still be collectable — otherwise
    it survives in the paused pool forever."""
    async def body():
        router = make_router(program_lease_seconds=100.0)
        url = "http://backend0"
        idle = add_program(router, "idle", tokens=300, status=ProgramStatus.ACTING,
                           backend_url=url, acting_age=500.0)
        router._pause_program("idle", idle)  # scheduler demotion, no waiter
        idle.last_activity = time.time() - 500.0

        await router._release_expired_programs()

        assert "idle" not in router.programs
        assert "idle" not in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_lease_gc_runs_in_default_router_mode():
    """--router default has no scheduler tick; the idle lease needs its own
    heartbeat or programs accumulate forever."""
    async def body():
        router = make_router(scheduling_enabled=False, program_lease_seconds=0.05,
                             scheduler_interval=0.05)
        dead = add_program(router, "dead", tokens=50, status=ProgramStatus.ACTING,
                           backend_url="http://backend0", acting_age=10.0)
        dead.last_activity = time.time() - 10.0

        await router.start()
        try:
            for _ in range(40):  # up to ~2s for the GC loop to fire
                if "dead" not in router.programs:
                    break
                await asyncio.sleep(0.05)
            assert "dead" not in router.programs
        finally:
            await router.stop()
    run(body())


def test_released_program_is_recreated_on_next_request():
    async def body():
        router = make_router()
        state = router.get_or_create_program("p1")
        await router.update_program_before_request("p1", state, PAYLOAD)
        await router.release_program("p1")

        # Client comes back after GC: transparently treated as a new program.
        revived = router.get_or_create_program("p1")
        assert revived is not state
        ok = await router.update_program_before_request("p1", revived, PAYLOAD)
        assert ok
        assert revived.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Retired reservations (release while a request is in flight)
# -----------------------------------------------------------------------------

def test_release_mid_flight_keeps_capacity_reserved_until_finalize():
    """Release cannot cancel the backend-side request: unregistering alone
    frees fictional capacity and the kick resumes queued work into KV the
    released request still physically occupies. The retired reservation must
    hold until the last in-flight request finalizes."""
    async def body():
        router = make_router(capacity=1_100)
        backend = router.backends["http://backend0"]
        a = add_program(router, "a", tokens=900, status=ProgramStatus.REASONING,
                        backend_url="http://backend0")
        a.in_flight = 1  # a request is decoding on the backend
        b = add_paused_program(router, "b", tokens=900, step_count=2,
                               status=ProgramStatus.REASONING)

        assert await router.release_program("a")
        assert backend.retired_tokens == 900
        assert backend.retired_count == 1

        # The queued 900-token program must NOT resume into the reservation.
        await router._greedy_resume()
        assert b.state == ProgramState.PAUSED

        # The released request finishes: the app layer decrements in_flight,
        # then finalizes through update_program_after_request.
        a.in_flight = 0
        router.update_program_after_request("a", a, 900)
        assert backend.retired_tokens == 0
        assert backend.retired_count == 0

        await router._greedy_resume()
        assert b.state == ProgramState.ACTIVE
        assert b.backend_url == "http://backend0"
        await router.client.aclose()
    run(body())


def test_retired_reservation_waits_for_last_in_flight_request():
    """With several in-flight requests on one program (tool fan-out), the KV
    is shared: one reservation, dropped only when the LAST request ends."""
    async def body():
        router = make_router(capacity=1_100)
        backend = router.backends["http://backend0"]
        a = add_program(router, "a", tokens=900, status=ProgramStatus.REASONING,
                        backend_url="http://backend0")
        a.in_flight = 2

        assert await router.release_program("a")
        assert backend.retired_tokens == 900

        a.in_flight = 1
        router.update_program_after_request("a", a, 900)
        assert backend.retired_tokens == 900  # a sibling is still decoding

        a.in_flight = 0
        router.update_program_after_request("a", a, 900)
        assert backend.retired_tokens == 0
        # Repeat finalizations (cancellation + teardown both firing) no-op.
        router.update_program_after_request("a", a, 900)
        assert backend.retired_tokens == 0
        assert backend.retired_count == 0
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Cross-replica packing
# -----------------------------------------------------------------------------

def test_size_policy_packs_largest_first_across_replicas():
    """Two 1,000-token replicas, candidates needing [200, 300, 700, 800]
    (tokens + buffer): PLACING in ascending order strands the largest behind
    fragmentation the small ones cause (only three fit that way); selecting
    all four within the aggregate budget and then packing largest-first onto
    the most-available replica places all four."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000, victim_policy="size")
        sizes = {"p200": 100, "p300": 200, "p700": 600, "p800": 700}
        for pid, tokens in sizes.items():
            add_paused_program(router, pid, tokens=tokens, step_count=2,
                               status=ProgramStatus.REASONING)

        await router._greedy_resume()

        for pid in sizes:
            assert router.programs[pid].state == ProgramState.ACTIVE, pid
        await router.client.aclose()
    run(body())


def test_idleness_policy_keeps_priority_order_over_size():
    """Under the idleness policy the promotion order is MORI priority (least
    idle first), never size: when only one candidate fits, the busy small
    program beats the near-dead large one BFD would have placed first."""
    async def body():
        router = make_router(capacity=700, victim_policy="idleness")
        busy = add_paused_program(router, "busy", tokens=200, step_count=3,
                                  status=ProgramStatus.REASONING)
        idle = add_paused_program(router, "idle", tokens=500, step_count=3,
                                  status=ProgramStatus.REASONING)
        busy.step_windows.append([10.0, 0.1])  # mostly reasoning -> low idleness
        idle.step_windows.append([0.1, 10.0])  # mostly tool time -> high idleness

        await router._greedy_resume()

        assert busy.state == ProgramState.ACTIVE
        assert idle.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_size_policy_selects_smallest_first_when_not_all_fit():
    """Restore priority is the paper's S_restore = 1/c: when the backend
    cannot hold everyone, the two 500-token candidates resume, not the one
    800-token candidate a largest-first walk would admit. Selection priority
    and packing order are separate phases — packing largest-first must never
    decide WHO resumes."""
    async def body():
        router = make_router(capacity=1_600, victim_policy="size")
        big = add_paused_program(router, "big", tokens=800, step_count=2,
                                 status=ProgramStatus.REASONING)
        s1 = add_paused_program(router, "s1", tokens=500, step_count=2,
                                status=ProgramStatus.REASONING)
        s2 = add_paused_program(router, "s2", tokens=500, step_count=2,
                                status=ProgramStatus.REASONING)

        await router._greedy_resume()

        assert s1.state == ProgramState.ACTIVE
        assert s2.state == ProgramState.ACTIVE
        assert big.state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_cross_replica_placement_prefers_most_available():
    """Replica choice is the papers' most-available rule (TA §4.3.2, MORI
    §4.3.1): a candidate goes to the empty replica, not packed tightest onto
    the already-loaded one — cross-replica load balancing is the objective."""
    async def body():
        router = make_router(num_backends=2, capacity=2_000)
        add_program(router, "resident", tokens=1_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        p = add_paused_program(router, "p", tokens=300, step_count=2,
                               status=ProgramStatus.REASONING)

        await router._greedy_resume()

        assert p.state == ProgramState.ACTIVE
        assert p.backend_url == "http://backend1"
        await router.client.aclose()
    run(body())


def test_retired_reservation_grows_with_streaming_progress():
    """A program released mid-stream keeps decoding on the backend: its KV
    grows past the release-time snapshot, so the retired reservation must
    grow with the stream's progress callbacks or the fictional-capacity bug
    returns in delta form. Finalization drops the grown total exactly."""
    async def body():
        router = make_router(capacity=2_000)
        backend = router.backends["http://backend0"]
        a = add_program(router, "a", tokens=500, status=ProgramStatus.REASONING,
                        backend_url="http://backend0")
        a.in_flight = 1

        assert await router.release_program("a")
        assert backend.retired_tokens == 500

        # The released stream keeps generating: progress callbacks land on
        # the detached Program object and must reach the reservation.
        router.update_program_tokens_streaming(a, 400)
        assert backend.retired_tokens == 900
        assert backend.remaining_capacity() == 2_000 - 900 - 100

        # The request finishes: the grown reservation drops with no residue.
        a.in_flight = 0
        router.update_program_after_request("a", a, 900)
        assert backend.retired_tokens == 0
        assert backend.retired_count == 0
        await router.client.aclose()
    run(body())


def test_idleness_policy_packs_selected_set_largest_first():
    """MORI §4.3.1 specifies BFD for waiting-queue promotions: ι order picks
    the winning set, but placing IN ι order fragments the replicas — two
    1,000-token replicas with required sizes [200, 300, 700, 800] (ι
    ascending with size here) admit only three that way, stranding the 800.
    Selecting in ι order then packing largest-first places all four; packing
    order cannot weaken priority since placement completes synchronously
    before any waiter runs."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000,
                             victim_policy="idleness")
        sizes = {"p200": (100, 0.1), "p300": (200, 1.0),
                 "p700": (600, 5.0), "p800": (700, 10.0)}
        for pid, (tokens, tool_s) in sizes.items():
            p = add_paused_program(router, pid, tokens=tokens, step_count=3,
                                   status=ProgramStatus.REASONING)
            p.step_windows.append([10.0, tool_s])  # ι ascending with size

        await router._greedy_resume()

        for pid in sizes:
            assert router.programs[pid].state == ProgramState.ACTIVE, pid
        await router.client.aclose()
    run(body())


def test_swap_targets_most_available_replica_first():
    """The swap fallback must follow the same replica-choice rule as direct
    placement (most available first), not configuration order: with replica0
    full (900-token idle resident) and replica1 half-free (400-token idle
    resident), a 600-token candidate should displace the 400 on replica1,
    not the 900 on replica0."""
    async def body():
        router = make_router(num_backends=2, capacity=1_000,
                             victim_policy="idleness",
                             use_acting_token_decay=False)
        big = add_program(router, "big", tokens=900, status=ProgramStatus.ACTING,
                          backend_url="http://backend0")
        small = add_program(router, "small", tokens=400, status=ProgramStatus.ACTING,
                            backend_url="http://backend1")
        big.step_windows.append([0.1, 10.0])    # both residents idle
        small.step_windows.append([0.1, 10.0])
        c = add_paused_program(router, "c", tokens=600, step_count=3,
                               status=ProgramStatus.REASONING)  # ι = 0, busy

        await router._greedy_resume()

        assert c.state == ProgramState.ACTIVE
        assert c.backend_url == "http://backend1"  # least eviction, most free
        assert small.state == ProgramState.PAUSED
        assert big.state == ProgramState.ACTIVE    # 900 tokens NOT evicted
        await router.client.aclose()
    run(body())


def test_barrier_hold_not_counted_as_tool_time():
    """A weight-sync hold is scheduler-imposed, not program behavior: the
    previous step's tool call ends at request ARRIVAL, before the barrier.
    Closing the acting interval only after the barrier recorded the whole
    hold as tool time (live: ι 0.018 → 0.876 across a 2s barrier), leaving
    the program falsely idle for several MORI windows."""
    async def body():
        router = make_router(victim_policy="idleness")
        a = add_program(router, "a", tokens=100, status=ProgramStatus.ACTING,
                        backend_url="http://backend0", acting_age=0.05)
        a.step_windows.append([1.0, 0.0])  # open window from the last step

        await router.begin_weight_sync()
        task = asyncio.create_task(
            router.update_program_before_request("a", a, PAYLOAD))
        await asyncio.sleep(0.3)
        assert not task.done()
        # While parked: the tool interval is already closed at ~0.05s (the
        # real tool gap), the program is REASONING (request pending), and no
        # ongoing-acting time accrues — so idleness stays honest mid-hold.
        assert a.status == ProgramStatus.REASONING
        assert 0.0 < a.step_windows[-1][1] < 0.2
        assert a.idleness() < 0.2

        sync_end = time.time()
        await router.end_weight_sync()
        assert await asyncio.wait_for(task, timeout=2.0)
        assert a.step_windows[-1][1] < 0.2      # hold never leaked in later
        assert a.reasoning_since >= sync_end    # nor counted as reasoning
        await router.client.aclose()
    run(body())


def test_barrier_parked_program_not_a_swap_victim():
    """Race at sync exit: the scheduler can reconcile before a barrier-held
    request's coroutine resumes. The resident must not be pause/swap
    fodder in that window — its request already arrived. Before the fix it
    was still ACTING with waiters > 0, and a competing program displaced
    it before its own held request ran."""
    async def body():
        router = make_router(capacity=1_000, victim_policy="idleness",
                             use_acting_token_decay=False)
        a = add_program(router, "a", tokens=600, status=ProgramStatus.ACTING,
                        backend_url="http://backend0")
        a.step_windows.append([0.1, 10.0])  # looks idle by history
        b = add_paused_program(router, "b", tokens=500, step_count=3,
                               status=ProgramStatus.REASONING)  # needs a swap

        await router.begin_weight_sync()
        task = asyncio.create_task(
            router.update_program_before_request("a", a, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()

        # Simulate the exit race: sync flagged inactive (scheduler runs)
        # while a's coroutine is still parked at the barrier event.
        router._weight_sync_active = False
        await router._greedy_resume()
        assert a.state == ProgramState.ACTIVE   # not displaced
        assert b.state == ProgramState.PAUSED   # swap correctly found no victim

        router._weight_sync_active = True
        await router.end_weight_sync()
        assert await asyncio.wait_for(task, timeout=2.0)
        await router.client.aclose()
    run(body())


def test_packing_plan_never_strands_higher_priority_candidate():
    """Greedy commit-as-you-pack cannot roll back: three 1,000-token replicas
    with requirements [200, 300, 400, 500, 600, 900] pack fully as
    [900][600+400][500+300+200], but most-available placement dead-ends with
    100 free everywhere and the 200 — the best MORI priority here — still
    queued, unswappable because the five just-resumed programs are
    REASONING. The plan must be built against shadow capacities and trimmed
    lowest-priority-first, so the committed set always contains the
    highest-priority candidates."""
    async def body():
        router = make_router(num_backends=3, capacity=1_000,
                             victim_policy="idleness")
        sizes = {"p200": (100, 0.1), "p300": (200, 0.5), "p400": (300, 1.0),
                 "p500": (400, 2.0), "p600": (500, 4.0), "p900": (800, 10.0)}
        for pid, (tokens, tool_s) in sizes.items():
            p = add_paused_program(router, pid, tokens=tokens, step_count=3,
                                   status=ProgramStatus.REASONING)
            p.step_windows.append([10.0, tool_s])  # ι ascending with size

        await router._greedy_resume()

        for pid in ("p200", "p300", "p400", "p500", "p600"):
            assert router.programs[pid].state == ProgramState.ACTIVE, pid
        # The lowest-priority candidate is the one trimmed, not the highest.
        assert router.programs["p900"].state == ProgramState.PAUSED
        await router.client.aclose()
    run(body())


def test_barrier_cancel_releases_abandoned_program():
    """A client disconnect while parked at the weight-sync barrier abandons
    a program that arrival already flipped to REASONING — full, non-decaying
    capacity weight with no finalization path (nothing was proxied, so
    in_flight never increments). The last waiter with no in-flight sibling
    must release it, like the queued-path disconnect rule; leaking it holds
    the reservation until the idle lease, or forever with the lease off."""
    async def body():
        router = make_router(capacity=1_000)
        backend = router.backends["http://backend0"]
        a = add_program(router, "a", tokens=700, status=ProgramStatus.ACTING,
                        backend_url="http://backend0")
        a.step_count = 2

        await router.begin_weight_sync()
        task = asyncio.create_task(
            router.update_program_before_request("a", a, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert "a" not in router.programs
        assert "a" not in backend._programs
        assert backend.remaining_capacity() == 1_000  # nothing leaked
        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_barrier_cancel_with_inflight_sibling_keeps_program():
    """Guard for the other side: with a sibling request still decoding, the
    cancelled barrier waiter must NOT tear the program down — the sibling's
    own finalization restores the phase when it finishes."""
    async def body():
        router = make_router(capacity=1_000)
        a = add_program(router, "a", tokens=700, status=ProgramStatus.ACTING,
                        backend_url="http://backend0")
        a.step_count = 2
        a.in_flight = 1  # sibling decoding

        await router.begin_weight_sync()
        task = asyncio.create_task(
            router.update_program_before_request("a", a, PAYLOAD))
        await asyncio.sleep(0.05)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)

        assert router.programs.get("a") is a  # survives: sibling is live
        assert a.status == ProgramStatus.REASONING
        a.in_flight = 0
        router.update_program_after_request("a", a, 700)
        assert a.status == ProgramStatus.ACTING  # sibling finalize restores
        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_maintenance_defers_to_backend_monitor_for_metrics():
    """With --metrics enabled each backend's monitor loop already scrapes at
    metrics_interval; the maintenance loop fetching again every scheduler
    tick doubles the /metrics request rate for nothing. Maintenance fetches
    only when no monitor is running (metrics disabled)."""
    async def body():
        router = make_router()
        backend = router.backends["http://backend0"]
        calls = 0

        async def counting_fetch():
            nonlocal calls
            calls += 1
            return True
        backend.metrics_client.fetch_metrics = counting_fetch

        backend.metrics_client._monitor_task = object()  # monitor running
        await router._maintenance_check()
        assert calls == 0

        backend.metrics_client._monitor_task = None  # metrics disabled
        await router._maintenance_check()
        assert calls == 1
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Idle lease vs. the weight-sync barrier
# -----------------------------------------------------------------------------

def test_lease_ignores_request_parked_at_sync_barrier():
    """A request parked at the entry barrier is an active client: it must
    count as liveness. Before the fix it registered neither waiters nor a
    last_activity refresh, so a program idle since before the sync began was
    lease-collected out from under its own waiting request (503)."""
    async def body():
        router = make_router(scheduling_enabled=False, program_lease_seconds=60.0)
        p1 = router.get_or_create_program("p1")
        p1.last_activity = time.time() - 3600  # idle since long before the sync

        await router.begin_weight_sync()
        task = asyncio.create_task(
            router.update_program_before_request("p1", p1, PAYLOAD))
        await asyncio.sleep(0.05)
        assert not task.done()

        # Lease GC fires while the request is held at the barrier.
        await router._release_expired_programs()
        assert "p1" in router.programs

        await router.end_weight_sync()
        assert await asyncio.wait_for(task, timeout=2.0)
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Release lifecycle transition is serialized under pause_resume_lock
# -----------------------------------------------------------------------------

def test_release_racing_lock_held_resume_does_not_leak_backend():
    """release must re-read the program's state under pause_resume_lock: a
    PAUSED snapshot taken before the lock, raced by a scheduler pass that
    resumes the program while holding it, used to follow the stale paused
    branch — deleting router state but leaving the resumed program
    registered on its backend as a permanent counted-capacity leak."""
    async def body():
        router = make_router()
        backend = router.get_default_backend()
        state = add_program(router, "p1", tokens=123, status=ProgramStatus.ACTING,
                            backend_url="http://backend0")
        router._pause_program("p1", state)
        state.status = ProgramStatus.REASONING  # request-ready, as a waiter sets it

        async with router.pause_resume_lock:
            task = asyncio.create_task(router.release_program("p1"))
            await asyncio.sleep(0)  # release now blocks on the lock
            # What _greedy_resume does while holding the lock:
            router.global_waiting_queue.pop("p1", None)
            router._resume_program(state, target_backend=backend)
        released = await task

        assert released is True
        assert "p1" not in router.programs
        assert "p1" not in backend._programs        # unregistered, not leaked
        assert backend.active_program_tokens == 0
        await router.client.aclose()
    run(body())


def test_concurrent_releases_are_serialized():
    """Two concurrent releases of the same program must yield one True and
    one False — both used to pass the membership check, the loser dying on
    the missing key (KeyError -> HTTP 500 through the route)."""
    async def body():
        router = make_router()
        state = add_program(router, "p1", tokens=100, status=ProgramStatus.ACTING,
                            backend_url="http://backend0")
        router._pause_program("p1", state)

        async with router.pause_resume_lock:  # both releases queue on the lock
            t1 = asyncio.create_task(router.release_program("p1"))
            t2 = asyncio.create_task(router.release_program("p1"))
            await asyncio.sleep(0)
        results = await asyncio.gather(t1, t2)

        assert sorted(results) == [False, True]
        assert "p1" not in router.programs
        assert "p1" not in router.global_waiting_queue
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Swap preflight reclaims in counted-capacity units
# -----------------------------------------------------------------------------

def test_swap_preflight_counts_coefficient_weighted_reclaim():
    """With decay off, unregistering an ACTING victim frees only its
    tool_coefficient-weighted share of counted capacity. The preflight used
    to value victims at raw tokens, so with acting_token_weight < 1 it
    passed, paused the victim, and still failed to fit the candidate —
    an eviction with nothing placed."""
    async def body():
        router = make_router(capacity=10_000, use_acting_token_decay=False,
                             victim_policy="idleness", acting_token_weight=0.1)
        backend = router.get_default_backend()
        add_program(router, "res", tokens=8_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        victim = add_program(router, "vic", tokens=1_500, status=ProgramStatus.ACTING,
                             backend_url="http://backend0", acting_age=100.0)
        victim.step_windows.append([1.0, 50.0])     # very idle resident
        cand = add_paused_program(router, "cand", tokens=2_900, step_count=3,
                                  status=ProgramStatus.REASONING)
        cand.step_windows.append([10.0, 0.5])       # busy, request-ready

        # remaining = 10000 - (8000 + 0.1*1500 + 2*100) = 1650; the victim's
        # eviction frees 0.1*1500 + 100 = 250, so 2900+100 can never fit.
        assert backend.remaining_capacity() == 1_650
        await router._greedy_resume()

        assert victim.state == ProgramState.ACTIVE   # NOT evicted for nothing
        assert "vic" in backend._programs
        assert cand.state == ProgramState.PAUSED
        assert "cand" in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_swap_proceeds_when_coefficient_weighted_reclaim_suffices():
    """Positive control for the preflight fix: when the coefficient-weighted
    reclaim genuinely covers the candidate, the swap still fires."""
    async def body():
        router = make_router(capacity=10_000, use_acting_token_decay=False,
                             victim_policy="idleness", acting_token_weight=0.1)
        add_program(router, "res", tokens=8_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        victim = add_program(router, "vic", tokens=1_500, status=ProgramStatus.ACTING,
                             backend_url="http://backend0", acting_age=100.0)
        victim.step_windows.append([1.0, 50.0])
        cand = add_paused_program(router, "cand", tokens=1_700, step_count=3,
                                  status=ProgramStatus.REASONING)
        cand.step_windows.append([10.0, 0.5])

        # remaining 1650 < required 1800 <= 1650 + reclaim 250: swap fits.
        await router._greedy_resume()

        assert cand.state == ProgramState.ACTIVE
        assert cand.backend_url == "http://backend0"
        assert victim.state == ProgramState.PAUSED
        assert "vic" in router.global_waiting_queue
        await router.client.aclose()
    run(body())


def test_aged_actual_swap_uses_weighted_reclaim_and_keeps_cpu_budget():
    """The fairness raw/non-decayed path still uses the configured ACTING
    weight. It must not value a victim at full tokens, fail after demotion,
    then restore the CPU owner on top of an over-budget victim."""
    async def body():
        router = make_router(
            capacity=1_000, cpu_cache_tokens=1_000,
            use_acting_token_decay=False, acting_token_weight=0.1,
            victim_policy="idleness", ready_fairness_halflife=10.0)
        backend = router.backends["http://backend0"]
        reasoning = add_program(
            router, "reasoning", tokens=700,
            status=ProgramStatus.REASONING,
            backend_url=backend.url)
        reasoning.in_flight = 1
        victim = add_program(
            router, "victim", tokens=1_000,
            status=ProgramStatus.ACTING,
            backend_url=backend.url, acting_age=20.0)
        victim.step_windows.append([1.0, 20.0])
        owner = add_paused_program(
            router, "owner", tokens=400, step_count=3,
            status=ProgramStatus.REASONING,
            origin_backend=backend.url)
        owner.step_windows.append([10.0, 0.1])
        router.global_waiting_queue["owner"].ready_since = (
            time.monotonic() - 20.0)
        assert backend.remaining_capacity() == 0

        await router._greedy_resume()

        # Partial progressive drain is allowed, but the 1,000-token victim
        # cannot enter the modeled CPU tier while its 400-token owner remains.
        assert owner.state == ProgramState.PAUSED
        assert victim.state == ProgramState.PAUSED
        assert router.global_waiting_queue["victim"].tier == "waiting"
        cpu_load = sum(
            info.total_tokens
            for info in router.global_waiting_queue.values()
            if info.tier == "cpu" and info.origin_backend == backend.url
        )
        assert cpu_load == 400
        assert cpu_load <= router.cpu_cache_tokens
        assert router._capacity_reservation is not None
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Round-3 lifecycle blockers: stale-state resurrection and stale-id release.
# The route resolves its Program object synchronously but admission runs in a
# child task one event-loop turn later; anything in that turn (or during a
# barrier/queue wait) can release the id — and possibly recreate it. Stale
# object references must never mutate live accounting or release by name.
# -----------------------------------------------------------------------------

def test_admit_request_refuses_stale_state_after_release():
    """A release landing between get_or_create_program and the admission
    task's first run terminated the route's state object. Admission then
    mutated the orphan — registering it on a backend as a permanent ghost
    reservation. Admission must re-check identity at entry and refuse (the
    client's retry recreates the program cleanly)."""
    async def body():
        router = make_router()
        state = router.get_or_create_program("p1")
        assert await router.release_program("p1") is True

        ok = await router.admit_request("p1", state, PAYLOAD)

        assert ok is False
        assert router.requests_in_flight == 0
        assert not router.backends["http://backend0"]._programs  # no ghost
        assert "p1" not in router.programs
        await router.client.aclose()
    run(body())


def test_cancelled_barrier_waiter_ignores_recreated_program():
    """CancelledError cleanup at the weight-sync barrier released by string
    id. If the id was explicitly released and then recreated while the old
    waiter was parked, cancelling the old waiter deleted the NEW program.
    The cleanup must release only if the registry still holds ITS object."""
    async def body():
        router = make_router()
        s1 = router.get_or_create_program("p1")
        await router.begin_weight_sync()
        gate = asyncio.create_task(router.admit_request("p1", s1, PAYLOAD))
        await asyncio.sleep(0)  # gate parks at the entry barrier
        assert s1.waiters == 1

        assert await router.release_program("p1") is True
        s2 = router.get_or_create_program("p1")  # same id, new program

        gate.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await gate

        assert router.programs.get("p1") is s2  # survived the stale cleanup
        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_cancelled_queue_waiter_ignores_recreated_program():
    """Same defect on the resume path (_wait_for_resume_or_release). The
    reachable interleaving is the post-resume barrier hold: the waiter is
    resumed into an active weight sync and parks at the barrier RECHECK —
    which an explicit release does not signal (a plain queue wait wakes on
    release and takes the identity-check refusal instead). Release the id
    there, recreate it, then let the parked client disconnect: the stale
    waiter's cleanup released the NEW program."""
    async def body():
        router = make_router(capacity=1_000)
        add_program(router, "big", tokens=900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        s1 = router.get_or_create_program("p2")
        gate = asyncio.create_task(router.admit_request("p2", s1, PAYLOAD))
        await asyncio.sleep(0)  # no capacity: parks in the waiting queue
        assert s1.waiters == 1
        assert "p2" in router.global_waiting_queue

        # Resume decision races weight-sync begin: the waiter wakes into an
        # active sync and holds at the barrier recheck.
        await router.begin_weight_sync()
        claimed = await router._claim_specific_paused("p2")
        router._resume_program(claimed, target_backend=router.backends["http://backend0"])
        await asyncio.sleep(0.05)  # waiter wakes, parks at the barrier recheck
        assert s1.waiters == 1
        assert not gate.done()

        assert await router.release_program("p2") is True
        s2 = router.get_or_create_program("p2")  # same id, new program

        gate.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await gate

        assert router.programs.get("p2") is s2  # survived the stale cleanup
        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_start_fails_closed_without_capacity_in_tr_mode():
    """tr mode with no KV capacity reading does no admission control at all
    (remaining_capacity() is inf with no cache config): the stock CLI then
    fails open, silently serving unscheduled. start() must refuse instead."""
    async def body():
        router = make_router()
        for backend in router.backends.values():
            backend.metrics_client.cache_config = None
        with pytest.raises(RuntimeError, match="capacity"):
            await router.start()
        await router.client.aclose()

        # Default (pure-proxy) mode needs no capacity and must still start.
        router2 = make_router(scheduling_enabled=False)
        for backend in router2.backends.values():
            backend.metrics_client.cache_config = None
        await router2.start()
        await router2.stop()
    run(body())
