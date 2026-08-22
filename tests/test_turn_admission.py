"""Turn-level admission (--turn-level-admission): the unit of admission
is one TURN, not a resident program. A program books nothing between
turns; an arriving request is forwarded only if its full context fits
under the measured ceiling (gauge + pending, no ledger term), tiny
requests bypass the queue, and queued turns release strictly
oldest-first (same TURN_WAVE_BUCKET_S window: largest context first).

Background: seven live runs (2026-08-16..22, Run-Ledger.md) traced the
ledger scheduler's failures to booking between-turn residents at full
context — measured booked-vs-gauge gaps of 25-104pp, engines idling at
44-71% while 30+ programs queued in 45-1200s claim/fallback lines, and
resident turns entering the engine with no check at all (every warmup
preemption storm).
"""
import asyncio
import time

from conftest import make_router

from ThunderAgent.backend.vllm_metrics import VLLMMetrics
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import TURN_TINY_FRAC


URL = "http://backend0"


def run(coro):
    return asyncio.run(coro)


def turn_router(**kw):
    kw.setdefault("capacity", 10_000)
    kw.setdefault("memory_claim", 0.0)
    kw.setdefault("queue_wait_fallback", 0.0)
    kw.setdefault("measured_kv_admission", 0.85)
    kw.setdefault("turn_level_admission", True)
    return make_router(**kw)


def set_measured(router, *, kv, waiting=0, age=0.0, url=URL, preempt=0):
    router.backends[url].metrics_client.metrics_history.append(
        VLLMMetrics(kv_cache_usage_perc=kv, num_requests_waiting=waiting,
                    num_preemptions=preempt,
                    timestamp=time.time() - age))


def add_resident(router, pid, *, tokens, url=URL):
    """A between-turns resident: registered, ACTIVE, no live work."""
    s = router.get_or_create_program(pid)
    s.total_tokens = tokens
    s.step_count = 3
    s.status = ProgramStatus.ACTING
    s.acting_since = time.time()
    s.backend_url = url
    router.backends[url].register_program(pid, s)
    return s


def add_queued_turn(router, pid, *, tokens, waited):
    """A held turn: PAUSED + REASONING with a running wait clock."""
    s = router.get_or_create_program(pid)
    s.total_tokens = tokens
    s.step_count = 3
    s.status = ProgramStatus.REASONING
    s.state = ProgramState.PAUSED
    s.waiting_event = asyncio.Event()
    s.wait_starts[object()] = time.time() - waited
    router._add_to_global_waiting_queue_sync(pid, s, backend=None,
                                             tier="waiting")
    router.global_waiting_queue[pid].total_tokens = tokens
    return s


def payload_for(router, tokens):
    import json
    body = {"m": ""}
    pad = int(tokens * router.char_to_token_ratio) - len(
        json.dumps(body, ensure_ascii=False))
    body["m"] = "x" * max(0, pad)
    return body


async def close(router):
    await router.client.aclose()


# -----------------------------------------------------------------------------
# 1. The core: a resident's next turn is gated by the gauge and released
#    when room appears — the unconditional Step-3 pass is gone
# -----------------------------------------------------------------------------

def test_resident_turn_gated_then_released():
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        set_measured(router, kv=0.95)
        task = asyncio.create_task(
            router.update_program_before_request(
                "p", s, payload_for(router, 3_000)))
        await asyncio.sleep(0.05)
        assert s.state == ProgramState.PAUSED
        assert router.turn_holds == 1
        set_measured(router, kv=0.2)
        await router._reconcile()
        assert await task is True
        assert s.state == ProgramState.ACTIVE
        assert s.backend_url == URL
        await close(router)
    run(body())


def test_turn_fits_forwarded_without_queueing():
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        set_measured(router, kv=0.2)
        ok = await router.update_program_before_request(
            "p", s, payload_for(router, 3_000))
        assert ok is True
        assert router.turn_holds == 0
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 2. Tiny requests bypass the queue (the interactive-"hi" fix: on the
#    live runs a 5-token request waited minutes at 60% engine usage)
# -----------------------------------------------------------------------------

def test_tiny_request_bypasses_hot_gauge():
    async def body():
        router = turn_router(capacity=100_000)  # tiny cutoff = 500 tokens
        s = add_resident(router, "hi", tokens=0)
        set_measured(router, kv=0.9)
        ok = await router.update_program_before_request(
            "hi", s, payload_for(router, 50))
        assert ok is True
        assert router.turn_holds == 0
        await close(router)
    run(body())


def test_tiny_bypass_closes_at_the_edge():
    async def body():
        router = turn_router(capacity=100_000)
        s = add_resident(router, "hi", tokens=0)
        set_measured(router, kv=0.96)  # past TURN_TINY_MAX_KV
        backend = router.backends[URL]
        s.total_tokens = 50
        assert router._turn_gate_holds(backend, s)
        await close(router)
    run(body())


def test_tiny_lane_budget_bounds_bursts():
    """Fourth audit, defect 4: the lane must be bounded in AGGREGATE —
    every pass charges pending, and the lane closes once charges reach
    its own ceiling (TURN_TINY_MAX_KV), so a burst of tiny requests
    cannot ride an open lane past the edge."""
    async def body():
        router = turn_router(capacity=100_000)
        s = add_resident(router, "hi", tokens=50)
        backend = router.backends[URL]
        set_measured(router, kv=0.9)  # tiny budget = 5_000
        assert not router._turn_gate_holds(backend, s)
        router._measured_note_admission(backend, 4_900)
        assert router._turn_gate_holds(backend, s)  # budget exhausted
        await close(router)
    run(body())


def test_tiny_lane_shut_when_backlogged():
    """Fourth audit, defect 4: a backlogged/storming engine owes prefill
    its gauge cannot show — nothing rides into that, however small."""
    async def body():
        router = turn_router(capacity=100_000)
        s = add_resident(router, "hi", tokens=50)
        backend = router.backends[URL]
        set_measured(router, kv=0.5, waiting=4)
        assert router._turn_gate_holds(backend, s)
        await close(router)
    run(body())


def test_forwarded_turn_charges_pending():
    """Fourth audit, defect 1: a turn that PASSES the gate is an
    admission and must charge pending, or every turn arriving inside one
    scrape window sees the same room (the double-grant hole)."""
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        set_measured(router, kv=0.2)
        await router.update_program_before_request(
            "p", s, payload_for(router, 3_000))
        assert router._measured_pending_sum(URL, time.time()) == 3_100.0
        # finalize repays the charge (defect 2: no one-way ratchet)
        router.update_program_after_request("p", s, total_tokens=3_000)
        assert router._measured_pending_sum(URL, time.time()) == 0.0
        await close(router)
    run(body())


def test_arriving_turn_does_not_leapfrog_queue():
    """Fourth audit, defect 3: while any request-ready program is
    queued, an arriving (non-tiny) turn joins the queue even if it fits
    — the release pass's ordering is authoritative, mirroring the
    new-program door's fairness gate."""
    async def body():
        router = turn_router()
        add_queued_turn(router, "whale", tokens=6_000, waited=30.0)
        s = add_resident(router, "chatty", tokens=1_000)
        set_measured(router, kv=0.2)  # room 6_500: chatty would fit
        assert router._turn_gate_holds(router.backends[URL], s)
        await close(router)
    run(body())


def test_blocked_head_reserves_without_stalling_other_backends():
    """Fourth audit, defects 5-6: a blocked head RESERVES its need
    instead of stopping the pass, and a CPU-tier entry whose origin is
    blind falls back to another backend rather than pinning the queue."""
    async def body():
        router = turn_router(num_backends=2)
        url1 = "http://backend1"
        head = add_queued_turn(router, "head", tokens=6_000, waited=30.0)
        info = router.global_waiting_queue["head"]
        info.tier = "cpu"
        info.origin_backend = URL  # origin stays blind (no scrape)
        small = add_queued_turn(router, "small", tokens=1_000, waited=5.0)
        set_measured(router, kv=0.0, url=url1)  # backend1 healthy: 8_500
        await router._reconcile()
        # head (6_100) placed on backend1 despite its blind origin;
        # small (1_100) backfills the remaining 2_400
        assert head.state == ProgramState.ACTIVE
        assert head.backend_url == url1
        assert small.state == ProgramState.ACTIVE
        await close(router)
    run(body())


def test_flag_requires_measured_ceiling():
    import pytest
    with pytest.raises(ValueError):
        make_router(capacity=10_000, turn_level_admission=True,
                    measured_kv_admission=0.0)


# -----------------------------------------------------------------------------
# 3. A sibling in flight means the context is already live: no gate
# -----------------------------------------------------------------------------

def test_sibling_in_flight_bypasses():
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=5_000)
        s.in_flight = 1
        set_measured(router, kv=0.99)
        assert not router._turn_gate_holds(router.backends[URL], s)
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 4. Release order: strictly oldest-first (no leapfrogging — the v2
#    whale starvation), with same-window ties largest-context first
# -----------------------------------------------------------------------------

def test_release_strict_head_of_line_and_wave_tiebreak():
    async def body():
        router = turn_router()
        a = add_queued_turn(router, "a", tokens=1_000, waited=25.0)
        b = add_queued_turn(router, "b", tokens=4_000, waited=12.0)
        c = add_queued_turn(router, "c", tokens=1_000, waited=12.0)
        # Phase 1: room 2_300 fits a (1_100) then blocks at b — and c
        # must NOT overtake the blocked head even though it would fit.
        set_measured(router, kv=0.62)
        await router._reconcile()
        assert a.state == ProgramState.ACTIVE
        assert b.state == ProgramState.PAUSED
        assert c.state == ProgramState.PAUSED
        # Phase 2: room 4_400 (8_500 - 3_000 - pending 1_100). b and c
        # share a wait window; the LARGER releases first and exhausts the
        # room — c waiting proves the tie-break.
        set_measured(router, kv=0.3)
        await router._reconcile()
        assert b.state == ProgramState.ACTIVE
        assert c.state == ProgramState.PAUSED
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 5. The pending charge covers scrape lag for released turns
# -----------------------------------------------------------------------------

def test_release_charges_pending():
    async def body():
        router = turn_router()
        add_queued_turn(router, "p", tokens=2_000, waited=5.0)
        set_measured(router, kv=0.0)
        await router._reconcile()
        assert router._measured_pending_sum(URL, time.time()) == 2_100.0
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 6. Backlogged engine and preemption storms hold turns
# -----------------------------------------------------------------------------

def test_backlog_and_storm_hold_turns():
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=1_000)
        backend = router.backends[URL]
        set_measured(router, kv=0.2, waiting=4)  # backlogged
        assert router._turn_gate_holds(backend, s)
        set_measured(router, kv=0.2, waiting=1, preempt=3)  # storm trough
        assert router._turn_gate_holds(backend, s)
        set_measured(router, kv=0.2, waiting=0, preempt=3)  # clean again
        assert not router._turn_gate_holds(backend, s)
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 7. Turn mode replaces the claim/fallback machinery: neither fires even
#    when their flags are on (the live runs: a claim was active ~100% of
#    the time and serialized every admission into one lane)
# -----------------------------------------------------------------------------

def test_no_claims_or_fallback_in_turn_mode():
    async def body():
        router = turn_router(memory_claim=60.0, queue_wait_fallback=45.0)
        p = add_queued_turn(router, "p", tokens=2_000, waited=70.0)
        set_measured(router, kv=0.95)  # no room: nothing may admit
        await router._reconcile()
        assert router.claims_started == 0
        assert router.fallback_admissions == 0
        assert p.state == ProgramState.PAUSED
        set_measured(router, kv=0.2)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 8. Blind gate (no/stale scrape) falls back to the ledger scheduler —
#    the same rollback rule as every measured feature
# -----------------------------------------------------------------------------

def test_blind_falls_back_to_ledger_scheduler():
    async def body():
        router = turn_router()  # no scrape ever recorded
        p = add_queued_turn(router, "p", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE  # ledger admits
        s = add_resident(router, "q", tokens=1_000)
        assert not router._turn_gate_holds(router.backends[URL], s)
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 9. Flag off: the gate does not exist
# -----------------------------------------------------------------------------

def test_flag_off_no_gate():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        s = add_resident(router, "p", tokens=5_000)
        set_measured(router, kv=0.99)
        assert not router._turn_gate_holds(router.backends[URL], s)
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 10. New programs price their real context estimate (no 3% floor):
#     first turns are honest sizes and later turns are gated anyway
# -----------------------------------------------------------------------------

def test_new_program_real_estimate_no_floor():
    async def body():
        router = turn_router()
        set_measured(router, kv=0.0)
        backend = router.backends[URL]
        assert router._measured_direct_need(backend, 2_100) == 2_100
        s = router.get_or_create_program("n1")
        ok = await router.update_program_before_request(
            "n1", s, payload_for(router, 2_000))
        assert ok is True
        assert s.backend_url == URL
        await close(router)
    run(body())
