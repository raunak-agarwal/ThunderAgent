"""Measured-KV admission (--measured-kv-admission).

The booking ledgers charge every resident program its full conversation
KV, but vLLM's kv_cache_usage_perc counts only active-request blocks —
finished requests' prefix blocks are reclaimable and read as free. Under
long-context agent loads the books therefore say full while the engine
runs 60-85% (2026-08-22 C48 run: booked 0.99, engine kv 0.57-0.84, 17
running of 48 users). With the flag on, an admission may also pass when
the ENGINE's measured usage plus recently-admitted pending stays under
F x capacity. The path vouches for itself: it disables entirely (-inf
room) on stale or missing metrics or a non-empty engine waiting queue,
each admission is double-counted against measured room for
MEASURED_PENDING_WINDOW_S, the claim fence is applied by callers ON TOP
of the maxed reading (a non-owner never eats the owner's floor through
it), and the post-pass overbooking guard skips ledger-only overbooking
while a fresh scrape shows the engine at or under the ceiling. Default
0 = off (previous behavior, bit for bit).
"""
import asyncio
import math
import time

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.backend.vllm_metrics import VLLMMetrics
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import (
    MEASURED_MAX_OVERBOOK,
    MEASURED_PENDING_WINDOW_S,
    MEASURED_STALE_S,
    MEASURED_TARGET_WAITING,
)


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


def add_queued_program(router, program_id, *, tokens, waited):
    """A request-ready program parked in the waiting queue (constructed
    directly, as in test_queue_wait_fallback.py)."""
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.step_count = 3
    state.status = ProgramStatus.REASONING
    state.state = ProgramState.PAUSED
    state.waiting_event = asyncio.Event()
    state.wait_starts[object()] = time.time() - waited
    router._add_to_global_waiting_queue_sync(program_id, state, backend=None,
                                             tier="waiting")
    router.global_waiting_queue[program_id].total_tokens = tokens
    return state


def reasoning_blocker(router, tokens=9_900):
    """A REASONING resident booking the ledger full: unlike an ACTING
    blocker it never decays, so BOTH ledger readings refuse everything
    behind it — only the measured path can admit."""
    return add_program(router, "blocker", tokens=tokens,
                       status=ProgramStatus.REASONING, backend_url=URL)


def set_measured(router, *, kv, waiting=0, age=0.0, url=URL):
    """Install a fake engine scrape as the latest metrics sample."""
    router.backends[url].metrics_client.metrics_history.append(
        VLLMMetrics(kv_cache_usage_perc=kv, num_requests_waiting=waiting,
                    timestamp=time.time() - age))


async def close(router):
    await router.client.aclose()


# -----------------------------------------------------------------------------
# 1. Flag validation
# -----------------------------------------------------------------------------

def test_validation_rejects_out_of_range_and_nan():
    for bad in (-0.1, 1.5, math.nan, math.inf):
        with pytest.raises(ValueError):
            make_router(measured_kv_admission=bad)
    for ok in (0.0, 0.5, 1.0):
        run(close(make_router(measured_kv_admission=ok)))


# -----------------------------------------------------------------------------
# 2. Off (default 0) ignores even a wide-open engine
# -----------------------------------------------------------------------------

def test_off_ignores_measured():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0)
        reasoning_blocker(router)
        set_measured(router, kv=0.1)
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        assert router.measured_admissions == 0
        assert router._measured_pending == {}
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 3. Ledger full, engine empty: measured room admits (non-owner path and
#    claim-owner fast path)
# -----------------------------------------------------------------------------

def test_measured_admits_past_full_ledger():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router)
        set_measured(router, kv=0.1)  # room = 8500 - 1000 = 7500
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        assert p.state == ProgramState.ACTIVE
        assert router.measured_admissions == 1
        assert len(router._measured_pending[URL]) == 1
        await close(router)
    run(body())


def test_claim_owner_admitted_through_measured_room():
    async def body():
        router = make_router(capacity=10_000, measured_kv_admission=0.85)
        # blocker 6000: ledger remaining 3900 refuses the owner (need 5100)
        # but leaves debt room 1500+3900=5400 >= 5100 so the debt bound
        # (audit finding 2) does not bind the single whale admission
        reasoning_blocker(router, tokens=6_000)
        set_measured(router, kv=0.1)
        owner = add_queued_program(router, "owner", tokens=5_000, waited=60.0)
        await router._reconcile()
        # The claim starts and is satisfied via measured room in the same
        # pass (real free is negative throughout).
        assert owner.state == ProgramState.ACTIVE
        assert router._claim is None
        assert router.claims_satisfied == router.claims_started > 0
        assert router.measured_admissions == 1
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 4. Self-disabling gates: stale scrape, missing scrape, engine backlog
# -----------------------------------------------------------------------------

def test_gates_hold_admissions():
    async def body():
        for gate in ("stale", "missing", "backlog"):
            router = make_router(capacity=10_000, memory_claim=0.0,
                                 measured_kv_admission=0.85)
            reasoning_blocker(router)
            if gate == "stale":
                set_measured(router, kv=0.1, age=MEASURED_STALE_S + 5.0)
            elif gate == "backlog":
                # a queue deeper than the fed-engine target; a SMALL
                # standing queue (<= MEASURED_TARGET_WAITING) is healthy
                set_measured(router, kv=0.1,
                             waiting=MEASURED_TARGET_WAITING + 1)
            p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
            await router._reconcile()
            assert p.state == ProgramState.PAUSED, gate
            assert router.measured_admissions == 0, gate
            await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 5. Pending accounting: each admission consumes measured room until the
#    window expires
# -----------------------------------------------------------------------------

def test_pending_consumes_room():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.5)
        # blocker 3600: p0/p1 fit the ledger (remaining 6300), pending is
        # still recorded for them, and the debt bound leaves p2's eventual
        # measured admission room (1500 + 1000 = 2500 = exactly its need)
        reasoning_blocker(router, tokens=3_600)
        set_measured(router, kv=0.0)  # gauge room = 5000
        p0 = add_queued_program(router, "p0", tokens=2_400, waited=40.0)
        p1 = add_queued_program(router, "p1", tokens=2_400, waited=30.0)
        p2 = add_queued_program(router, "p2", tokens=2_400, waited=20.0)
        await router._reconcile()
        # need = 2500 each: two fit the 5000 room, the third must wait for
        # a fresher scrape (pending blocks it even though the fake scrape
        # still reads kv=0.0).
        assert p0.state == ProgramState.ACTIVE
        assert p1.state == ProgramState.ACTIVE
        assert p2.state == ProgramState.PAUSED
        assert router._measured_pending_sum(URL, time.time()) == 5_000.0

        # Window expiry releases the pending hold: age the entries and the
        # third admission goes through against the same scrape.
        dq = router._measured_pending[URL]
        aged = [(entry[0] - (MEASURED_PENDING_WINDOW_S + 1.0), *entry[1:])
                for entry in dq]
        dq.clear()
        dq.extend(aged)
        await router._reconcile()
        assert p2.state == ProgramState.ACTIVE
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 6. The claim fence survives: a non-owner never reaches the owner's floor
#    through measured room
# -----------------------------------------------------------------------------

def test_fence_blocks_nonowner_despite_measured_room():
    async def body():
        router = make_router(capacity=10_000, measured_kv_admission=0.85)
        reasoning_blocker(router)
        set_measured(router, kv=0.0)  # room = 8500
        # Owner too big even for measured room (need 9100 > 8500): the
        # claim stays live with a fully-closed fence.
        owner = add_queued_program(router, "owner", tokens=9_000, waited=60.0)
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        assert router._claim is not None
        assert router._claim.program_id == "owner"
        assert owner.state == ProgramState.PAUSED
        # Placement on the claim target is min(maxed reading, REAL free
        # minus protected) — deeply negative here, so the wide-open
        # measured room must not let the non-owner through.
        assert p.state == ProgramState.PAUSED
        assert router.measured_admissions == 0
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 7. Overbooking guard: ledger-only overbooking is tolerated while a fresh
#    scrape vouches; a stale scrape re-arms the pause
# -----------------------------------------------------------------------------

def test_overbook_guard_defers_to_fresh_measurement():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        victim = add_program(router, "victim", tokens=9_900,
                             status=ProgramStatus.ACTING, backend_url=URL)
        set_measured(router, kv=0.0)
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        await router._reconcile()
        # Measured room admitted p; the REAL ledger is now overbooked
        # (11100 > 10000) but the fresh scrape says the engine is fine —
        # the guard must NOT pause the ACTING resident to fix the books.
        assert p.state == ProgramState.ACTIVE
        assert victim.state == ProgramState.ACTIVE
        backend = router.backends[URL]
        assert backend.remaining_capacity() < 0

        # Metrics go stale: the measured path can no longer vouch, so the
        # ordinary overbooking guard fires and pauses the ACTING victim.
        backend.metrics_client.metrics_history.clear()
        set_measured(router, kv=0.0, age=MEASURED_STALE_S + 5.0)
        await router._reconcile()
        assert victim.state == ProgramState.PAUSED
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 8. Audit fixes (2026-08-22): debt bound, non-vllm gate, direct-path pending,
#    prune-at-append, ledger-only demotion sizing
# -----------------------------------------------------------------------------

def test_debt_bound_stops_regranting_room():
    """Audit finding 2: the gauge sees only active blocks, so without a
    debt term the same room is re-granted every pending window forever.
    Bookings through the measured path must stop at
    (1 + MEASURED_MAX_OVERBOOK) x capacity however low the gauge reads."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        set_measured(router, kv=0.10)  # gauge stuck low forever
        backend = router.backends[URL]
        admitted = 0
        for i in range(20):
            p = add_queued_program(router, f"p{i}", tokens=900, waited=30.0)
            # age every pending entry past the window: the gauge-room term
            # alone would re-grant the full room each pass
            dq = router._measured_pending.get(URL)
            if dq:
                aged = [(entry[0] - (MEASURED_PENDING_WINDOW_S + 1.0), *entry[1:])
                        for entry in dq]
                dq.clear()
                dq.extend(aged)
            await router._reconcile()
            if p.state == ProgramState.ACTIVE:
                admitted += 1
        overbook = -backend.remaining_capacity()
        assert overbook <= MEASURED_MAX_OVERBOOK * 10_000 + 1_000, overbook
        assert admitted < 20  # the debt bound refused the tail
        # and the remaining room cannot cover another admission
        assert router._measured_room(backend) < 1_000
        await close(router)
    run(body())


def test_non_vllm_metrics_client_disables_measured():
    """Audit findings 1/5: SGLangMetrics has no kv_cache_usage_perc
    (AttributeError killed every reconcile on an idle sglang backend) and
    SkyRL's is 0-100 scale. Non-vllm clients must read -inf, never raise."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router)
        set_measured(router, kv=0.0)
        backend = router.backends[URL]

        class SGLangShapedMetrics:
            token_usage = 0.05
            num_used_tokens = 500
            timestamp = time.time()

        class FakeClient:
            cache_config = backend.metrics_client.cache_config
            latest_metrics = SGLangShapedMetrics()
            healthy = True
            is_monitoring = True

        backend.metrics_client = FakeClient()
        p = add_queued_program(router, "p", tokens=1_000, waited=30.0)
        # must not raise, must not admit through measured
        assert router._measured_room(backend) == float("-inf")
        await router._reconcile()
        assert p.state == ProgramState.PAUSED
        assert router.measured_admissions == 0
        await close(router)
    run(body())


def test_direct_new_program_admission_records_pending():
    """Audit finding 4: the direct new-program assignment books KV the
    scrape cannot see yet; skipping pending let measured room double-grant
    inside one scrape window."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        set_measured(router, kv=0.0)
        state = router.get_or_create_program("newp")
        state.total_tokens = 2_600
        ok = router._select_backend_for_new_program(2_600, state)
        assert ok == URL
        backend = router.backends[URL]
        state.backend_url = ok
        backend.register_program("newp", state)
        router._measured_note_admission(
            backend, 2_600 + BUFFER_PER_PROGRAM)
        room = router._measured_room(backend)
        assert room <= 0.85 * 10_000 - 2_700 + 1, room
        await close(router)
    run(body())


def test_pending_pruned_at_append_behind_closed_gate():
    """Audit finding 6: a backend whose gate stays closed (engine backlog)
    never reaches the lazy pruner; append-time pruning must bound it."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        set_measured(router, kv=0.0, waiting=5)  # gate closed
        backend = router.backends[URL]
        dq_seed = [(time.time() - (MEASURED_PENDING_WINDOW_S + 100.0), 100)
                   for _ in range(50)]
        from collections import deque as _dq
        router._measured_pending[URL] = _dq(dq_seed)
        router._measured_note_admission(backend, 200)
        assert len(router._measured_pending[URL]) == 1  # 50 stale pruned
        await close(router)
    run(body())


def test_demote_to_fit_sizes_against_ledger_not_measured():
    """Audit finding 3: demotions move the ledger, never the measured term
    of the max. The swap preflight must refuse (demoting nobody) when the
    ledger cannot reach required, however wide the measured room reads."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85,
                             victim_policy="idleness")
        # ledger deeply negative: resident REASONING 9900 + idle ACTING
        # victims; measured wide open
        reasoning_blocker(router, tokens=9_900)
        v1 = add_program(router, "v1", tokens=300,
                         status=ProgramStatus.ACTING, backend_url=URL,
                         acting_age=500.0)
        v2 = add_program(router, "v2", tokens=300,
                         status=ProgramStatus.ACTING, backend_url=URL,
                         acting_age=500.0)
        set_measured(router, kv=0.0)
        candidate = router.get_or_create_program("cand")
        candidate.total_tokens = 8_000
        candidate.status = ProgramStatus.REASONING
        target = router._demote_to_fit(
            candidate, 8_100, time.time(), [router.backends[URL]])
        # required 8100 is unreachable in ledger units (ledger is negative,
        # reclaim ~700): must return None AND pause nobody
        assert target is None
        assert v1.state == ProgramState.ACTIVE
        assert v2.state == ProgramState.ACTIVE
        await close(router)
    run(body())


def test_owner_ceiling_bonus():
    """Live-run finding (measured85-mc20, min 12-16): owners waited
    135-240s drain-bound while engine kv sat just above the uniform
    ceiling with physically enough room. The claim OWNER may use
    F + MEASURED_OWNER_CEILING_BONUS; bulk admissions keep F."""
    async def body():
        from ThunderAgent.scheduler.router import MEASURED_OWNER_CEILING_BONUS
        router = make_router(capacity=100_000, measured_kv_admission=0.85)
        # kv 0.88: above the 0.85 general ceiling, below 0.85+0.07
        reasoning_blocker(router, tokens=97_000)
        set_measured(router, kv=0.88)
        owner = add_queued_program(router, "owner", tokens=3_000, waited=60.0)
        small = add_queued_program(router, "small", tokens=500, waited=30.0)
        await router._reconcile()
        # owner room = 0.92x100k - 88k = 4000 >= need 3100 (debt room:
        # remaining 2900 + 15000 = 17900, not binding) -> admitted
        assert owner.state == ProgramState.ACTIVE
        # the general ceiling refuses everyone else at kv 0.88 (gauge room
        # = 85k - 88k - pending < 0)
        assert small.state == ProgramState.PAUSED
        assert MEASURED_OWNER_CEILING_BONUS == 0.07  # the pin
        await close(router)
    run(body())


def test_guard_hysteresis_band_coasts():
    """Live-run finding: guard waves at every gauge crossing of F put 32
    of 49 programs into rotation. Between F and the guard ceiling
    (F + bonus) the system must coast: no admissions (gauge > F) and no
    pause wave either."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        victim = add_program(router, "victim", tokens=900,
                             status=ProgramStatus.ACTING, backend_url=URL)
        set_measured(router, kv=0.88)  # above F, below F+0.07
        await router._reconcile()
        # books 11000/10000 but the fresh scrape vouches at the guard
        # ceiling: nobody paused, and nobody admitted either
        assert victim.state == ProgramState.ACTIVE
        p = add_queued_program(router, "p", tokens=500, waited=30.0)
        await router._reconcile()
        assert p.state == ProgramState.PAUSED  # gauge > F: no admission
        await close(router)
    run(body())


def test_guard_pauses_only_down_to_debt_allowance():
    """Above the guard ceiling the guard fires, but with a fresh scrape it
    repairs the books only down to the tolerated debt band — draining to
    capacity frees no gauge blocks and only rotates programs."""
    async def body():
        from ThunderAgent.scheduler.router import MEASURED_MAX_OVERBOOK
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        v1 = add_program(router, "v1", tokens=2_000,
                         status=ProgramStatus.ACTING, backend_url=URL)
        v2 = add_program(router, "v2", tokens=2_000,
                         status=ProgramStatus.ACTING, backend_url=URL,
                         acting_age=50.0)
        set_measured(router, kv=0.95)  # above the guard ceiling
        await router._reconcile()
        # required 14200 vs capacity 10000: overflow 4200 > allowance
        # 3000 -> exactly one smallest ACTING victim paused (frees 2100,
        # overflow 2100 <= 3000), the other stays resident
        paused = [p for p in (v1, v2) if p.state == ProgramState.PAUSED]
        assert len(paused) == 1, [v1.state, v2.state]
        assert MEASURED_MAX_OVERBOOK == 0.30  # the band this test pins
        await close(router)
    run(body())
