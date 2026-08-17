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
