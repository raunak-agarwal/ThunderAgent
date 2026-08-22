"""Aged-waiter promotion and debt clamp (AGED_WAITER_PROMOTE_S).

Live memory-claim-fix evidence (2026-08-22 11:35-11:55): the size
policy's smallest-first restore order handed every capacity opening to
small programs while fat waiters aged into the 45s fallback / 60s claim
tolls — 36 distinct programs paid 60-240s within 15 minutes while bulk
p95 sat at 2.4s. Two mechanisms fix that regime:

1. PROMOTION: a candidate whose admission wait passed
   AGED_WAITER_PROMOTE_S goes first within its group, oldest wait first
   — the order itself can no longer starve anyone indefinitely.
2. DEBT CLAMP: while an aged waiter is queued, measured-path admissions
   of YOUNG candidates stop creating ledger debt (max_overbook 0), so
   ledger drains reopen the ordinary door for the promoted waiter
   instead of being re-consumed as fresh young-admission debt. Aged
   candidates keep the full band — their admission is the bounded
   rescue the band exists for.

With no aged waiter, order and debt band are exactly the pre-aging
scheduler (the last test pins that).
"""
import asyncio
import time

import pytest

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.backend.vllm_metrics import VLLMMetrics
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import AGED_WAITER_PROMOTE_S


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


def add_queued_program(router, program_id, *, tokens, waited, step_count=3):
    state = router.get_or_create_program(program_id)
    state.total_tokens = tokens
    state.step_count = step_count
    state.status = ProgramStatus.REASONING
    state.state = ProgramState.PAUSED
    state.waiting_event = asyncio.Event()
    state.wait_starts[object()] = time.time() - waited
    router._add_to_global_waiting_queue_sync(program_id, state, backend=None,
                                             tier="waiting")
    router.global_waiting_queue[program_id].total_tokens = tokens
    return state


def reasoning_blocker(router, tokens):
    """A REASONING resident booking the ledger: never decays, so both
    ledger readings agree."""
    return add_program(router, "blocker", tokens=tokens,
                       status=ProgramStatus.REASONING, backend_url=URL)


def set_measured(router, *, kv, waiting=0, age=0.0, url=URL):
    router.backends[url].metrics_client.metrics_history.append(
        VLLMMetrics(kv_cache_usage_perc=kv, num_requests_waiting=waiting,
                    timestamp=time.time() - age))


async def close(router):
    await router.client.aclose()


# -----------------------------------------------------------------------------
# 1. Promotion: an aged whale beats a young small for the last slot
# -----------------------------------------------------------------------------

def test_aged_whale_promoted_over_young_small():
    """Room fits exactly one candidate. Pure 1/c admits the small young
    one; aging promotes the whale that has waited past the threshold."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0)
        reasoning_blocker(router, tokens=7_000)  # remaining 3_000
        whale = add_queued_program(router, "whale", tokens=2_400,
                                   waited=AGED_WAITER_PROMOTE_S + 10.0)
        small = add_queued_program(router, "small", tokens=500, waited=5.0)
        await router._reconcile()
        assert whale.state == ProgramState.ACTIVE   # need 2_500 <= 3_000
        assert small.state == ProgramState.PAUSED   # 2_500 + 600 > 3_000
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 2. Within the aged group: oldest wait first, not smallest first
# -----------------------------------------------------------------------------

def test_aged_group_ordered_by_wait_not_size():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0)
        reasoning_blocker(router, tokens=7_000)  # remaining 3_000
        older_big = add_queued_program(router, "older_big", tokens=2_400,
                                       waited=AGED_WAITER_PROMOTE_S + 40.0)
        newer_small = add_queued_program(router, "newer_small", tokens=500,
                                         waited=AGED_WAITER_PROMOTE_S + 5.0)
        await router._reconcile()
        assert older_big.state == ProgramState.ACTIVE
        assert newer_small.state == ProgramState.PAUSED
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 3. Debt clamp: while an aged waiter is queued, a young candidate cannot
#    open NEW measured debt; the drain that follows serves the aged one
# -----------------------------------------------------------------------------

def test_young_cannot_open_debt_while_aged_queued():
    """Ledger full (blocker 9_900 of 10_000, REASONING: no decay), engine
    empty. The debt band alone (0.15 x 10_000 + 100 = 1_600) used to admit
    the young 1_100-need candidate; with an aged whale queued whose need
    exceeds the band, the young admission is refused — and succeeds again
    the moment the aged waiter is gone."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,  # wait clock on
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        set_measured(router, kv=0.0)
        whale = add_queued_program(router, "whale", tokens=8_000,
                                   waited=AGED_WAITER_PROMOTE_S + 10.0)
        young = add_queued_program(router, "young", tokens=1_000, waited=5.0)
        await router._reconcile()
        # Whale: gauge room 8_500 but debt room only 1_600 < 8_100 need.
        # Young: clamped debt room 0 + 100 = 100 < 1_100 need.
        assert whale.state == ProgramState.PAUSED
        assert young.state == ProgramState.PAUSED
        assert router.measured_admissions == 0

        # The aged waiter leaves (rescued elsewhere / released): the band
        # is a young-admission resource again.
        router.global_waiting_queue.pop("whale")
        whale.wait_starts.clear()
        router._aged_check_ts = 0.0  # expire the 1s scan memo
        set_measured(router, kv=0.0)
        await router._reconcile()
        assert young.state == ProgramState.ACTIVE
        assert router.measured_admissions == 1
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 4. The aged candidate itself keeps the full debt band
# -----------------------------------------------------------------------------

def test_aged_candidate_keeps_debt_band_young_clamped():
    """Same full ledger; the aged candidate fits the band (need 1_300 <=
    1_600) and is admitted through it while the young one (whose need
    would also have fit: 1_100) is refused by the clamp in the same
    pass."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        set_measured(router, kv=0.0)
        aged = add_queued_program(router, "aged", tokens=1_200,
                                  waited=AGED_WAITER_PROMOTE_S + 10.0)
        young = add_queued_program(router, "young", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert aged.state == ProgramState.ACTIVE
        assert young.state == ProgramState.PAUSED
        assert router.measured_admissions == 1
        assert router.aged_resumes == 1
        assert router.get_memory_claim_stats()["aged_resumes"] == 1
        await close(router)
    run(body())


# -----------------------------------------------------------------------------
# 5. No aged waiter: the band and the order are the pre-aging scheduler
# -----------------------------------------------------------------------------

def test_no_aged_waiter_no_behavior_change():
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        set_measured(router, kv=0.0)
        young = add_queued_program(router, "young", tokens=1_000, waited=5.0)
        await router._reconcile()
        assert young.state == ProgramState.ACTIVE  # band 1_600 >= 1_100
        assert router.aged_resumes == 0
        await close(router)
    run(body())


# NOTE on attribution: the direct new-program path gates on the REAL
# ledger (_select_backend_for_new_program), and the decayed reading is
# always >= real, so a direct admission can never satisfy
# "ledger < need" — measured_admissions attribution lives only on the
# resume path, correctly. (The measured85-mc20 counter reading 0 at
# booked 1.11x was decayed-rule overbooking, not uncounted measured.)


# -----------------------------------------------------------------------------
# Audit regressions (2026-08-22 adversarial audit of the aged-waiter diff)
# -----------------------------------------------------------------------------

def test_unplaceable_waiter_does_not_pin_clamp():
    """Audit finding 1: a program larger than every replica can never be
    admitted by any door; aging it must not shut the measured band for
    every young candidate for its whole life."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        set_measured(router, kv=0.0)
        add_queued_program(router, "giant", tokens=20_000, waited=300.0)
        young = add_queued_program(router, "young", tokens=1_000, waited=5.0)
        assert router._aged_waiter_present() is False  # giant skipped
        await router._reconcile()
        assert young.state == ProgramState.ACTIVE
        assert router.measured_admissions == 1
        await close(router)
    run(body())


def test_packing_shadow_does_not_double_charge_band():
    """Audit finding 2: an aged placement's band spend must re-couple the
    young shadow (min), not be subtracted from room it never held — the
    double charge manufactured an 'infeasible' plan whose trim dropped
    the AGED candidate and admitted the young one."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_700)  # ledger free 200
        set_measured(router, kv=0.0)
        young_w = add_queued_program(router, "young_w", tokens=50, waited=5.0)
        aged_n = add_queued_program(router, "aged_n", tokens=400,
                                    waited=AGED_WAITER_PROMOTE_S + 20.0,
                                    step_count=1)  # new tier
        await router._reconcile()
        assert aged_n.state == ProgramState.ACTIVE   # band: 500 <= 1_700
        assert young_w.state == ProgramState.ACTIVE  # real room: 150 <= 200
        await close(router)
    run(body())


def test_unplaceable_aged_head_does_not_block_pass():
    """Audit finding 3: an aged candidate that fits NO single replica
    (though it fits the aggregate budget) sat at the HEAD of the order;
    the tail-only trim then stripped every placeable candidate and
    admitted nobody. The placeability filter keeps its budget
    reservation but excludes it from the plan."""
    async def body():
        router = make_router(num_backends=2, capacity=5_000,
                             memory_claim=0.0, queue_wait_fallback=500.0)
        add_program(router, "r0", tokens=2_400,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        add_program(router, "r1", tokens=2_400,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend1")
        whale = add_queued_program(router, "whale", tokens=3_000,
                                   waited=AGED_WAITER_PROMOTE_S + 30.0)
        s1 = add_queued_program(router, "s1", tokens=500, waited=1.0)
        s2 = add_queued_program(router, "s2", tokens=500, waited=1.0)
        await router._reconcile()
        assert whale.state == ProgramState.PAUSED  # fits neither replica
        assert s1.state == ProgramState.ACTIVE
        assert s2.state == ProgramState.ACTIVE
        await close(router)
    run(body())


def test_pending_expires_when_scrape_postdates_it():
    """Audit finding 4: a flat 45s pending charge double-counts KV that
    already shows in the gauge and shuts the door under steady load. An
    entry expires once the scrape post-dates it by the materialize
    window; with the scrape stalled, the flat window keeps the charge."""
    async def body():
        from ThunderAgent.scheduler.router import (
            MEASURED_PENDING_MATERIALIZE_S)
        router = make_router(capacity=10_000, memory_claim=0.0,
                             measured_kv_admission=0.85)
        backend = router.backends[URL]
        now = time.time()
        entry_age = MEASURED_PENDING_MATERIALIZE_S + 5.0  # 20s old
        router._measured_pending[URL] = __import__("collections").deque(
            [(now - entry_age, 3_000)])
        # Fresh scrape (post-dates the entry by 20s > 15s): charge gone.
        set_measured(router, kv=0.3)
        assert router._measured_room(backend) == pytest.approx(
            0.85 * 10_000 - 3_000, abs=2)  # gauge only, no pending
        # Lagging scrape (10s after the entry, under the materialize
        # window and fresh enough for the stale gate): charge retained.
        router._measured_pending[URL] = __import__("collections").deque(
            [(now - entry_age, 3_000)])
        backend.metrics_client.metrics_history.clear()
        set_measured(router, kv=0.3, age=10.0)
        room = router._measured_room(backend)
        assert room == pytest.approx(0.85 * 10_000 - 3_000 - 3_000, abs=2)
        await close(router)
    run(body())


def test_fallback_does_not_hand_band_to_young():
    """Audit finding 5: with --queue-wait-fallback below the promote
    threshold, a fallback candidate can be YOUNG — it must not spend
    the debt band while an aged waiter is queued."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=10.0,
                             measured_kv_admission=0.85)
        reasoning_blocker(router, tokens=9_900)
        set_measured(router, kv=0.0)
        add_queued_program(router, "whale", tokens=8_000,
                           waited=AGED_WAITER_PROMOTE_S + 40.0)
        young = add_queued_program(router, "young", tokens=1_000, waited=12.0)
        assert router._aged_waiter_present() is True
        await router._reconcile()
        assert young.state == ProgramState.PAUSED
        assert router.fallback_admissions == 0
        assert router.backends[URL].remaining_capacity() >= 0
        await close(router)
    run(body())


def test_memo_never_delays_clamp_onset():
    """Audit finding 6: only the POSITIVE answer is memoized — a waiter
    crossing the threshold must engage the clamp on the very next check,
    not up to 1s later."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,
                             measured_kv_admission=0.85)
        whale = add_queued_program(router, "whale", tokens=1_000,
                                   waited=AGED_WAITER_PROMOTE_S - 0.5)
        assert router._aged_waiter_present() is False
        token = next(iter(whale.wait_starts))
        whale.wait_starts[token] = time.time() - (AGED_WAITER_PROMOTE_S + 1.0)
        assert router._aged_waiter_present() is True  # no stale False
        await close(router)
    run(body())


def test_idleness_policy_never_clamps():
    """Audit finding 7: idleness has no aging promotion, so the clamp
    would forfeit the band with no fairness gain — it must not engage."""
    async def body():
        router = make_router(capacity=10_000, memory_claim=0.0,
                             queue_wait_fallback=500.0,
                             victim_policy="idleness",
                             measured_kv_admission=0.85)
        add_queued_program(router, "whale", tokens=1_000,
                           waited=AGED_WAITER_PROMOTE_S + 40.0)
        assert router._aged_waiter_present() is False
        await close(router)
    run(body())
