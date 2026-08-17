"""Scheduler behavior: admission, pause/resume, decay, release, idle lease."""
import asyncio
import time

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


def add_paused_program(router, program_id, *, tokens, step_count, status):
    """Place a program in the global waiting queue as the router would."""
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.step_count = step_count
    state.status = status
    state.state = ProgramState.PAUSED
    state.waiting_event = asyncio.Event()
    router._add_to_global_waiting_queue_sync(program_id, state, backend=None)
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


def test_idleness_policy_resumes_least_idle_first_and_sinks_dead_programs():
    async def body():
        router = make_router(capacity=700, victim_policy="idleness")
        fresh = add_paused_program(router, "fresh", tokens=500, step_count=3,
                                   status=ProgramStatus.ACTING)
        fresh.acting_since = time.time() - 1.0
        fresh.step_windows.append([10.0, 1.0])
        dead = add_paused_program(router, "dead", tokens=100, step_count=3,
                                  status=ProgramStatus.ACTING)
        dead.acting_since = time.time() - 300.0
        dead.step_windows.append([1.0, 10.0])

        await router._greedy_resume()

        # Size policy would resume dead (100 tokens) first; idleness resumes
        # the busy program and leaves the long-gone one parked.
        assert fresh.state == ProgramState.ACTIVE
        assert dead.state == ProgramState.PAUSED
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
# Prefix-cache savings (shared_tokens)
# -----------------------------------------------------------------------------

def test_shared_tokens_refreshed_by_scheduler_and_expands_capacity():
    async def body():
        from ThunderAgent.backend.vllm_metrics import VLLMMetrics

        router = make_router()
        backend = router.backends["http://backend0"]
        add_program(router, "r1", tokens=5_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        # vLLM reports only 20% of the 10k pool actually resident (prefix
        # dedup): 2000 tokens vs the 5000 we track for this program.
        backend.metrics_client.metrics_history.append(
            VLLMMetrics(kv_cache_usage_perc=0.2, timestamp=time.time()))

        async def fetch_ok():
            return True
        backend.metrics_client.fetch_metrics = fetch_ok  # savings refresh on success

        assert backend.shared_tokens == 0
        before = backend.remaining_capacity()

        await router._scheduled_check()

        assert backend.shared_tokens == 3_000  # 5000 tracked - 2000 resident
        assert backend.remaining_capacity() == before + 3_000
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# In-flight request counter
# -----------------------------------------------------------------------------

def test_concurrent_finalize_stays_reasoning_until_last_request():
    async def body():
        router = make_router(track_in_flight=True)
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


def test_shared_tokens_not_recomputed_from_stale_metrics():
    """A failed metrics fetch must not pair fresh program tokens with an old
    usage sample — that reports phantom savings that grow with every arriving
    token and can mask real capacity pressure."""
    async def body():
        from ThunderAgent.backend.vllm_metrics import VLLMMetrics

        router = make_router()
        backend = router.backends["http://backend0"]
        add_program(router, "r1", tokens=2_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        backend.metrics_client.metrics_history.append(
            VLLMMetrics(kv_cache_usage_perc=0.1, timestamp=time.time()))

        async def fetch_ok():
            return True

        async def fetch_fail():
            return False

        backend.metrics_client.fetch_metrics = fetch_ok
        await router._scheduled_check()
        assert backend.shared_tokens == 1_000  # 2000 tracked - 1000 resident

        # 18k new reasoning tokens arrive, then the backend stops answering.
        # Recomputing against the stale 10%-usage sample would report ~19k of
        # phantom savings; the previous value must be kept instead.
        add_program(router, "r2", tokens=18_000, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        backend.metrics_client.fetch_metrics = fetch_fail
        await router._scheduled_check()
        assert backend.shared_tokens == 1_000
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
        fresh = add_program(router, "fresh", tokens=50, status=ProgramStatus.ACTING,
                            backend_url=url, acting_age=1.0)

        # A program blocked waiting for resume is exempt even when stale.
        waiting = router.get_or_create_program("waiting")
        waiting.last_activity = time.time() - 500.0
        waiting.waiting_event = asyncio.Event()

        await router._scheduled_check()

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

        await router._scheduled_check()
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
