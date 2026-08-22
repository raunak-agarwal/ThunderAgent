"""Turn-level admission (--turn-level-admission): the unit of admission
is one TURN, not a resident program. A program books nothing between
turns; an arriving request is forwarded only if its full context fits
under the measured ceiling priced against the LIVE-TURN pending account
(no gauge term, no ledger term), tiny requests bypass the queue, and
queued turns release strictly oldest-first (same TURN_WAVE_BUCKET_S
window: largest context first).

Background: seven live runs (2026-08-16..22, Run-Ledger.md) traced the
ledger scheduler's failures to booking between-turn residents at full
context — measured booked-vs-gauge gaps of 25-104pp, engines idling at
44-71% while 30+ programs queued in 45-1200s claim/fallback lines, and
resident turns entering the engine with no check at all (every warmup
preemption storm).

The first turn-gate run (2026-08-22, nvfp4-c48-thunder-turn-gate) then
proved the GAUGE unusable as an admission term: kv_cache_usage_perc
counts allocated blocks, a finished turn's blocks stay counted inside
the prefix cache (evictable, but nothing evicts while admissions are
held), so the reading ratcheted 0.000 -> 0.913 without one decrease and
the gate livelocked — engine at zero running requests, all 48 programs
held, four minutes into the run. Occupancy truth in this mode is the
pending account itself: the full context + buffer of every
forwarded-not-finalized turn, kept until finalize drops it.
"""
import asyncio
import time

from conftest import make_router

from ThunderAgent.backend.vllm_metrics import VLLMMetrics
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import (
    MEASURED_PENDING_WINDOW_S,
    TURN_TINY_FRAC,
)


URL = "http://backend0"


def run(coro):
    return asyncio.run(coro)


def turn_router(**kw):
    kw.setdefault("capacity", 10_000)
    kw.setdefault("memory_claim", 0.0)
    kw.setdefault("queue_wait_fallback", 0.0)
    kw.setdefault("measured_kv_admission", 0.85)
    kw.setdefault("turn_level_admission", True)
    # 0 keeps room arithmetic literal in most tests; the decode-pricing
    # tests pass their own value.
    kw.setdefault("turn_decode_allowance", 0)
    return make_router(**kw)


def set_measured(router, *, kv, waiting=0, age=0.0, url=URL, preempt=0):
    router.backends[url].metrics_client.metrics_history.append(
        VLLMMetrics(kv_cache_usage_perc=kv, num_requests_waiting=waiting,
                    num_preemptions=preempt,
                    timestamp=time.time() - age))


def charge(router, tokens, *, key=None, age=0.0, url=URL):
    """A live turn's pending charge (the turn-mode occupancy account)."""
    router._measured_note_admission(
        router.backends[url], tokens, now=time.time() - age, key=key)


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
# 1. The core: a resident's next turn is gated by the live-turn account
#    and released when a charge is repaid — the unconditional Step-3
#    pass is gone, and the GAUGE plays no part in either direction
# -----------------------------------------------------------------------------

def test_resident_turn_gated_then_released():
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        set_measured(router, kv=0.9)         # ratcheted-high gauge: inert
        charge(router, 6_000, key="other")   # room 2_500 < need 3_100
        task = asyncio.create_task(
            router.update_program_before_request(
                "p", s, payload_for(router, 3_000)))
        await asyncio.sleep(0.05)
        assert s.state == ProgramState.PAUSED
        assert router.turn_holds == 1
        # the other turn finalizes; the gauge STAYS at 0.9 (its blocks
        # moved to the prefix cache, still counted) — release anyway
        router._measured_pending_drop("other")
        set_measured(router, kv=0.9)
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


def test_gauge_ratchet_does_not_block():
    """THE 2026-08-22 turn-gate livelock: kv_cache_usage_perc counts
    allocated blocks, finished turns leave theirs in the prefix cache
    still counted, and the reading never falls without allocation
    pressure (that run: 0.000 -> 0.913 over 469 samples, zero
    decreases, engine idle at gauge 0.9128 with every program held).
    A gauge above F with an EMPTY live-turn account is a full engine's
    ghost, not a full engine — admission must ignore it."""
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        set_measured(router, kv=0.95)  # above F, zero pending
        ok = await router.update_program_before_request(
            "p", s, payload_for(router, 3_000))
        assert ok is True
        assert router.turn_holds == 0
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 2. The pending account IS the occupancy truth: charges persist for the
#    life of the turn and expiry only reaps lost finalizes
# -----------------------------------------------------------------------------

def test_pending_charge_survives_long_turn():
    """A whale decoding past MEASURED_PENDING_WINDOW_S must not vanish
    from the account mid-turn (the old window expiry assumed the gauge
    would take over — there is no gauge term now). The window reaps an
    aged charge only once its program has nothing in flight: a lost
    finalize, not a live turn."""
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        s.in_flight = 1
        charge(router, 3_100, key="p", age=MEASURED_PENDING_WINDOW_S + 15)
        assert router._measured_pending_sum(URL, time.time()) == 3_100.0
        s.in_flight = 0  # finalize was lost: backstop reaps it
        assert router._measured_pending_sum(URL, time.time()) == 0.0
        await close(router)
    run(body())


def test_fresh_scrape_does_not_erase_live_charge():
    """The non-turn materialize rule (scrape_ts - 15s prunes the entry:
    its KV shows in the gauge by then) must NOT apply here — pruning on
    scrape age re-opens room while the turn still runs."""
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        s.in_flight = 1
        charge(router, 3_100, key="p", age=25.0)
        now = time.time()
        assert router._measured_pending_sum(URL, now, now) == 3_100.0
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


# -----------------------------------------------------------------------------
# 3. Tiny requests bypass the queue (the interactive-"hi" fix: on the
#    live runs a 5-token request waited minutes at 60% engine usage)
# -----------------------------------------------------------------------------

def test_tiny_request_bypasses_busy_account():
    async def body():
        router = turn_router(capacity=100_000)  # tiny cutoff = 500 tokens
        s = add_resident(router, "hi", tokens=0)
        set_measured(router, kv=0.9)
        charge(router, 86_000, key="w")  # above F*cap: non-tiny is held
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
        set_measured(router, kv=0.9)
        charge(router, 96_000, key="w")  # past TURN_TINY_MAX_KV * cap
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
        set_measured(router, kv=0.9)
        charge(router, 85_000, key="w")  # tiny budget = 5_000 (0.90 cap)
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


# -----------------------------------------------------------------------------
# 4. Fairness: no leapfrogging the queue (tiny lane is the exception)
# -----------------------------------------------------------------------------

def test_arriving_turn_does_not_leapfrog_queue():
    """Fourth audit, defect 3: while any request-ready program is
    queued, an arriving (non-tiny) turn joins the queue even if it fits
    — the release pass's ordering is authoritative, mirroring the
    new-program door's fairness gate."""
    async def body():
        router = turn_router()
        add_queued_turn(router, "whale", tokens=6_000, waited=30.0)
        s = add_resident(router, "chatty", tokens=1_000)
        set_measured(router, kv=0.2)  # empty account: chatty would fit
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
# 5. A sibling in flight means the context is already live: no gate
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
# 6. Release order: strictly oldest-first (no leapfrogging — the v2
#    whale starvation), with same-window ties largest-context first
# -----------------------------------------------------------------------------

def test_release_strict_head_of_line_and_wave_tiebreak():
    async def body():
        router = turn_router()
        a = add_queued_turn(router, "a", tokens=1_000, waited=25.0)
        b = add_queued_turn(router, "b", tokens=4_000, waited=12.0)
        c = add_queued_turn(router, "c", tokens=1_000, waited=12.0)
        # Phase 1: room 2_300 (8_500 - charge 6_200) fits a (1_100) then
        # blocks at b — and c must NOT overtake the blocked head even
        # though it would fit.
        set_measured(router, kv=0.9)
        charge(router, 6_200, key="x")
        await router._reconcile()
        assert a.state == ProgramState.ACTIVE
        assert b.state == ProgramState.PAUSED
        assert c.state == ProgramState.PAUSED
        # Phase 2: x finalizes, y (3_000) starts elsewhere. Room 4_400
        # (8_500 - a's release charge 1_100 - 3_000). b and c share a
        # wait window; the LARGER releases first and exhausts the room —
        # c waiting proves the tie-break.
        router._measured_pending_drop("x")
        charge(router, 3_000, key="y")
        set_measured(router, kv=0.9)
        await router._reconcile()
        assert b.state == ProgramState.ACTIVE
        assert c.state == ProgramState.PAUSED
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 7. The release pass charges the account for released turns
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
# 8. Backlogged engine and preemption storms hold turns — the scrape's
#    remaining job (freshness, waiting, preemptions; never the gauge)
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
# 9. Turn mode replaces the claim/fallback machinery: neither fires even
#    when their flags are on (the live runs: a claim was active ~100% of
#    the time and serialized every admission into one lane)
# -----------------------------------------------------------------------------

def test_no_claims_or_fallback_in_turn_mode():
    async def body():
        router = turn_router(memory_claim=60.0, queue_wait_fallback=45.0)
        p = add_queued_turn(router, "p", tokens=2_000, waited=70.0)
        set_measured(router, kv=0.9)
        charge(router, 8_000, key="x")  # room 500: nothing may admit
        await router._reconcile()
        assert router.claims_started == 0
        assert router.fallback_admissions == 0
        assert p.state == ProgramState.PAUSED
        router._measured_pending_drop("x")
        set_measured(router, kv=0.9)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 10. Blind gate (no/stale scrape) falls back to the ledger scheduler —
#     the same rollback rule as every measured feature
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
# 11. Flag off: the gate does not exist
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
# 12. New programs: real context estimate (no 3% floor), priced against
#     the pending account — never the gauge, never the resident ledger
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


def test_new_program_admitted_at_ratcheted_gauge():
    """The direct door must not price _measured_room (its gauge term
    ratchets — livelock, see test_gauge_ratchet_does_not_block) NOR the
    resident ledger (between-turn residents keep full-context bookings
    and exhaust remaining_capacity() early in any oversubscribed run)."""
    async def body():
        router = turn_router()
        for i in range(4):  # ledger books 4 x (2_000 + buffer) > cap
            add_resident(router, f"r{i}", tokens=2_000)
        set_measured(router, kv=0.95)
        s = router.get_or_create_program("n1")
        ok = await router.update_program_before_request(
            "n1", s, payload_for(router, 2_000))
        assert ok is True
        assert s.backend_url == URL
        await close(router)
    run(body())


def test_new_tiny_program_rides_fast_lane():
    """A fresh interactive conversation ("hi" mid-run) is a NEW program,
    not a resident's turn — it needs the same budgeted lane, fairness
    exempt, or every live probe queues behind the whale backlog."""
    async def body():
        router = turn_router(capacity=100_000)
        add_queued_turn(router, "whale", tokens=60_000, waited=30.0)
        set_measured(router, kv=0.9)
        charge(router, 86_000, key="w")  # above F*cap: non-tiny refused
        s = router.get_or_create_program("hi")
        ok = await router.update_program_before_request(
            "hi", s, payload_for(router, 50))
        assert ok is True
        assert s.backend_url == URL
        await close(router)
    run(body())


def test_new_program_queues_behind_ready_waiters():
    """The fairness gate holds for non-tiny new programs: with a
    request-ready program queued, the door refuses and the release
    pass's ordering decides."""
    async def body():
        router = turn_router()
        add_queued_turn(router, "whale", tokens=6_000, waited=30.0)
        set_measured(router, kv=0.2)
        assert router._select_backend_for_new_program(2_000) is None
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 13. Fifth audit: the account's bookkeeping under siblings, leaks,
#     decode growth, granted waves, and blind windows
# -----------------------------------------------------------------------------

def test_sibling_finalize_keeps_charge_until_last():
    """Fifth audit, defects 2-3: a sibling admitted through the
    in_flight>0 bypass is uncharged — the program has ONE entry for its
    live context, and neither the first sibling's finalize nor an
    abandoned sibling's rollback may erase it while another request
    still decodes. Only the last live request repays."""
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=6_000)
        charge(router, 6_100, key="p")
        s.in_flight = 1  # one sibling still decoding after A finalized
        router.update_program_after_request("p", s, total_tokens=6_000)
        assert router._measured_pending_sum(URL, time.time()) == 6_100.0
        await router.rollback_abandoned_admission("p", s)
        assert router._measured_pending_sum(URL, time.time()) == 6_100.0
        s.in_flight = 0  # the last request finalizes: repay
        router.update_program_after_request("p", s, total_tokens=6_000)
        assert router._measured_pending_sum(URL, time.time()) == 0.0
        await close(router)
    run(body())


def test_leaked_charge_is_reaped_not_immortal():
    """Fifth audit, defect 1: finalize repays the NEWEST entry for the
    program, so a leaked older charge (waiter cancelled before
    forwarding) keeps its original timestamp and the 45s backstop reaps
    it. Oldest-first repayment left the fresh entry as the phantom and
    restarted the clock on every turn — an immortal leak that rebuilt
    the livelock."""
    async def body():
        router = turn_router()
        add_resident(router, "p", tokens=3_000)
        charge(router, 3_100, key="p",
               age=MEASURED_PENDING_WINDOW_S + 10)   # the leak
        charge(router, 3_100, key="p")               # the live turn
        router._measured_pending_drop("p", URL)      # its finalize
        # the survivor is the AGED leak; the backstop reaps it
        assert router._measured_pending_sum(URL, time.time()) == 0.0
        await close(router)
    run(body())


def test_granted_waiter_shields_charge_from_backstop():
    """Fifth audit, defect 5: a released turn is counted by `waiters`
    until admit_request commits (a weight-sync barrier can hold it
    there past the window) — the backstop must treat it as live."""
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=3_000)
        s.waiters = 1
        charge(router, 3_100, key="p", age=MEASURED_PENDING_WINDOW_S + 15)
        assert router._measured_pending_sum(URL, time.time()) == 3_100.0
        s.waiters = 0
        assert router._measured_pending_sum(URL, time.time()) == 0.0
        await close(router)
    run(body())


def test_decode_allowance_priced_and_charged():
    """Fifth audit, defect 4: with the gauge gone nothing in the account
    sees generated tokens, so every live turn is priced context +
    allowance — in the gate's room check AND the charge (they must
    agree), the release pass, and the new-program door."""
    async def body():
        router = turn_router(turn_decode_allowance=2_000)
        s = add_resident(router, "p", tokens=4_000)
        set_measured(router, kv=0.2)
        charge(router, 3_000, key="x")
        # ctx 4_100 alone fits room 5_500; +2_000 allowance does not
        assert router._turn_gate_holds(router.backends[URL], s)
        router._measured_pending_drop("x", URL)
        ok = await router.update_program_before_request(
            "p", s, payload_for(router, 4_000))
        assert ok is True
        assert router._measured_pending_sum(URL, time.time()) == 6_100.0
        await close(router)
    run(body())


def test_new_program_door_prices_allowance():
    async def body():
        router = turn_router(turn_decode_allowance=2_000)
        set_measured(router, kv=0.2)
        s = router.get_or_create_program("n1")
        ok = await router.update_program_before_request(
            "n1", s, payload_for(router, 2_000))
        assert ok is True
        assert router._measured_pending_sum(URL, time.time()) == 4_100.0
        await close(router)
    run(body())


def test_blind_reconcile_does_not_mass_pause_residents():
    """Fifth audit, defect 6: turn mode overbooks the resident ledger BY
    DESIGN (between-turn residents stay registered at full context), so
    a blind window must not run the overbooking guard — one missed 15s
    scrape paused a cohort of residents on an idle engine to repair
    books this mode does not use."""
    async def body():
        router = turn_router()
        residents = [add_resident(router, f"r{i}", tokens=3_000)
                     for i in range(4)]  # ledger books > capacity
        assert router.backends[URL].remaining_capacity() < 0
        await router._reconcile()  # no scrape ever: blind
        for r in residents:
            assert r.state == ProgramState.ACTIVE
        await close(router)
    run(body())


def test_refused_pause_still_charges():
    """Fifth audit, defect 7: when the gate says HOLD but the pause is
    refused (a barrier waiter is still counted), the request proceeds —
    ungated is the documented compromise, uncharged was the bug."""
    async def body():
        router = turn_router()
        s = add_resident(router, "p", tokens=4_000)
        s.waiters = 1  # a sibling parked at the weight-sync barrier
        set_measured(router, kv=0.2)
        charge(router, 6_000, key="other")  # room 2_500 < need 4_100
        ok = await router.update_program_before_request(
            "p", s, payload_for(router, 4_000))
        assert ok is True
        assert router.turn_holds == 0
        assert router._measured_pending_sum(
            URL, time.time()) == 6_000.0 + 4_100.0
        await close(router)
    run(body())
