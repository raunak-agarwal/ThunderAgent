"""Growing memory claim: admission floor, owner fast path, demotion policy.

The claim owner is the request-ready program that has waited longest. It
protects protected(w) = ceil(need * (1 - 2^(-w/halflife))) tokens of REAL
free capacity on ONE target backend from non-owner admissions, where
need = total_tokens + BUFFER_PER_PROGRAM. The ceil closes the asymptote:
protected == need exactly once w > halflife * log2(need).

No network, no scheduler task: claims are exercised through _reconcile()
directly, and waits are simulated by writing aged entries into
Program.wait_starts (the admission wait clock).
"""
import asyncio
import math
import time

from conftest import make_router

from ThunderAgent.backend.state import BUFFER_PER_PROGRAM
from ThunderAgent.program import ProgramState, ProgramStatus
from ThunderAgent.scheduler.router import MemoryClaim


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


def start_wait(state, age):
    """Simulate a request that has been waiting for admission for `age`s."""
    token = object()
    state.wait_starts[token] = time.time() - age
    return token


# Far past the growing fence's closure point (halflife * log2(need) — at
# most ~135s for the halflives and needs used here): protected == need.
FULL_WAIT = 1_000.0


def expected_protected(router, need, wait_s):
    """The spec formula: ceil(need * (1 - 2^(-w/halflife))), clamped to
    need. Mirrors the implementation rather than hardcoding."""
    if wait_s <= 0 or need <= 0:
        return 0
    frac = 1.0 - 2.0 ** (-wait_s / router.memory_claim_halflife)
    return min(need, math.ceil(need * frac))


# -----------------------------------------------------------------------------
# 1. Non-owner admissions on the target: blocked below protected, allowed above
# -----------------------------------------------------------------------------

def test_non_owner_blocked_below_protected_allowed_above():
    async def body():
        # halflife=10, default max_wait=60. Owner waited ~10s: protected is a
        # mid value, protected(10) = need/2 and still < need at +5s of drift.
        router = make_router(num_backends=2, capacity=10_000,
                             memory_claim_halflife=10.0)
        b0 = router.backends["http://backend0"]
        b1 = router.backends["http://backend1"]

        # backend0: REASONING occupier -> real free 6000 (decayed == real).
        add_program(router, "occ0", tokens=3900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        # backend1: nearly full so nothing can be placed there.
        add_program(router, "occ1", tokens=9800, status=ProgramStatus.REASONING,
                    backend_url="http://backend1")

        # Claim owner: queued CPU-tier waiter, origin backend0 (claim target).
        # need = 8000 > 6000 real free, so the owner itself cannot be admitted.
        owner = add_paused_program(router, "owner", tokens=7900, step_count=3,
                                   status=ProgramStatus.REASONING,
                                   origin_backend="http://backend0")
        start_wait(owner, 10.0)
        need = owner.total_tokens + BUFFER_PER_PROGRAM
        assert need == 8000

        # protected in [4000, 5172] over the next 5s: free-above-claim on
        # backend0 is in [828, 2000]. big (required 2600) must be blocked,
        # small (required 500) must flow above the claim.
        p_lo = expected_protected(router, need, 10.0)
        p_hi = expected_protected(router, need, 15.0)
        assert 0 < p_lo <= p_hi < 6000

        big = add_paused_program(router, "big", tokens=2500, step_count=3,
                                 status=ProgramStatus.REASONING)
        small = add_paused_program(router, "small", tokens=400, step_count=3,
                                   status=ProgramStatus.REASONING)

        await router._reconcile()

        # Claim started for the longest (only) waiter, on its origin backend.
        assert router._claim is not None
        assert router._claim.program_id == "owner"
        assert router._claim.backend_url == "http://backend0"
        snap = router._claim_snapshot()
        assert snap is not None
        assert p_lo <= snap.protected <= p_hi  # mid value, per the formula

        # small was admitted onto backend0, above the claim.
        assert small.state == ProgramState.ACTIVE
        assert small.backend_url == "http://backend0"
        assert "small" in b0._programs
        # Its admission left real free capacity >= protected.
        assert b0.remaining_capacity() >= snap.protected

        # big would have dipped below protected: not resumed anywhere.
        assert big.state == ProgramState.PAUSED
        assert "big" in router.global_waiting_queue
        assert "big" not in b0._programs and "big" not in b1._programs
        assert big.backend_url is None

        # Owner still queued (real free < need).
        assert owner.state == ProgramState.PAUSED
        assert "owner" in router.global_waiting_queue

        # Non-owner placement capacity == min(resume_capacity, real - protected).
        # protected grows monotonically; bracket the call with two snapshots
        # so timing drift cannot flip the comparison.
        real = b0.remaining_capacity()
        resume = router._resume_capacity(b0)
        before = router._claim_snapshot()
        pc_big = router._placement_capacity(b0, "big")
        after = router._claim_snapshot()
        assert (min(resume, real - after.protected)
                <= pc_big
                <= min(resume, real - before.protected))

        # Exact arithmetic, drift-free: age the owner past the fence's
        # closure so protected == need exactly.
        start_wait(owner, FULL_WAIT)
        assert expected_protected(router, need, FULL_WAIT) == need
        assert router._placement_capacity(b0, "big") == min(
            router._resume_capacity(b0), b0.remaining_capacity() - need)
        # The owner itself always sees REAL free capacity on its target.
        assert router._placement_capacity(b0, "owner") == b0.remaining_capacity()

        # With no claim, _placement_capacity is exactly _resume_capacity.
        router._end_claim(satisfied=False)
        assert router._claim is None
        assert router._placement_capacity(b0) == router._resume_capacity(b0)

        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# 2. Other backends unaffected by the claim
# -----------------------------------------------------------------------------

def test_other_backends_unaffected():
    async def body():
        router = make_router(num_backends=2, capacity=10_000,
                             memory_claim_halflife=10.0)
        b0 = router.backends["http://backend0"]
        b1 = router.backends["http://backend1"]

        # backend0 (claim target): real free 1000 < protected soon.
        add_program(router, "occ0", tokens=8900, status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        owner = add_paused_program(router, "owner", tokens=2000, step_count=3,
                                   status=ProgramStatus.REASONING,
                                   origin_backend="http://backend0")
        start_wait(owner, 10.0)  # protected >= 1050 > 1000 real free on b0

        # Identical non-owner admission: lands on backend1 exactly as it
        # would with no claim at all (backend1 has the most free capacity).
        pn = add_paused_program(router, "pn", tokens=3000, step_count=3,
                                status=ProgramStatus.REASONING)

        await router._reconcile()

        assert router._claim is not None
        assert router._claim.backend_url == "http://backend0"

        assert pn.state == ProgramState.ACTIVE
        assert pn.backend_url == "http://backend1"
        assert "pn" in b1._programs
        assert "pn" not in b0._programs

        # Owner still waiting; the claim did not leak onto backend1's view.
        assert owner.state == ProgramState.PAUSED
        assert router._placement_capacity(b1, "pn") == router._resume_capacity(b1)
        assert router._placement_capacity(b1) == router._resume_capacity(b1)

        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# 3. Owner admitted exactly when REAL free >= need; decayed reading never used
# -----------------------------------------------------------------------------

def test_owner_admitted_on_real_free_never_decayed():
    async def body():
        router = make_router(num_backends=1, capacity=10_000,
                             memory_claim_halflife=10.0)
        b0 = router.backends["http://backend0"]

        # REASONING occupier + an ancient ACTING occupier whose decayed weight
        # is ~0 while its 4000 real tokens still occupy the GPU. in_flight=1
        # keeps it off the demotion victim list (a live request is never
        # touched), isolating the fast-path capacity check.
        occ_a = add_program(router, "occA", tokens=5000,
                            status=ProgramStatus.REASONING,
                            backend_url="http://backend0")
        occ_b = add_program(router, "occB", tokens=4000,
                            status=ProgramStatus.ACTING,
                            backend_url="http://backend0", acting_age=1000.0)
        occ_b.in_flight = 1

        owner = add_paused_program(router, "owner", tokens=2000, step_count=3,
                                   status=ProgramStatus.REASONING,
                                   origin_backend="http://backend0")
        start_wait(owner, 2.0)  # small protected; keeps demotion out of play
        need = owner.total_tokens + BUFFER_PER_PROGRAM

        # Real free = 10000 - (5000 + 4000 + 2*100) = 800 < need = 2100,
        # while the decayed reading is huge (~4800) and would admit the owner.
        assert b0.remaining_capacity() == 800
        assert b0.remaining_capacity_with_decay() >= need + 1000

        await router._reconcile()

        # Not admitted: only REAL free capacity counts for the owner.
        assert router._claim is not None
        assert router._claim.program_id == "owner"
        assert owner.state == ProgramState.PAUSED
        assert "owner" in router.global_waiting_queue
        assert "owner" not in b0._programs
        assert router.claims_satisfied == 0
        # The live occupiers were not harmed to force this through.
        assert "occA" in b0._programs and "occB" in b0._programs

        # Shrink the REASONING occupier so real free >= need.
        occ_a.total_tokens = 200
        assert b0.remaining_capacity() >= need

        await router._reconcile()

        # Fast path admitted the owner onto the target; claim ended satisfied.
        assert owner.state == ProgramState.ACTIVE
        assert owner.backend_url == "http://backend0"
        assert "owner" in b0._programs
        assert "owner" not in router.global_waiting_queue
        assert router._claim is None
        assert router.claims_satisfied == 1

        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# 4. Direct-admission floor (_select_backend_for_new_program)
# -----------------------------------------------------------------------------

def test_direct_admission_floor():
    async def body():
        router = make_router(num_backends=2, capacity=10_000)
        b1_occ = add_program(router, "occ1", tokens=9850,
                             status=ProgramStatus.REASONING,
                             backend_url="http://backend1")

        # Owner: a CPU-tier queued program with origin backend1 whose claim
        # was RE-TARGETED to backend0 (origin unhealthy at claim time).
        # This is the configuration where the direct-admission floor is
        # load-bearing: the fairness gate only claims the owner's placement
        # domain (backend1, via the CPU-tier origin affinity), so new
        # arrivals may still be admitted directly onto backend0 — and only
        # the claim floor keeps them out of the protected zone there.
        # Aged past the fence's closure: protected == need exactly.
        owner = add_paused_program(router, "owner", tokens=7900, step_count=3,
                                   status=ProgramStatus.REASONING,
                                   origin_backend="http://backend1")
        start_wait(owner, FULL_WAIT)
        need = owner.total_tokens + BUFFER_PER_PROGRAM  # 8000 == protected

        router._claim = MemoryClaim(program_id="owner",
                                    backend_url="http://backend0",
                                    started_at=time.time())
        snap = router._claim_snapshot()
        assert snap is not None and snap.protected == need

        # backend0 is empty (real free 10000); backend1 has only 50 free.
        # A non-owner may take at most 10000 - 8000 = 2000 tokens incl.
        # buffer from backend0.
        assert router._select_backend_for_new_program(5000) is None
        assert router._select_backend_for_new_program(1901) is None  # 1 below floor
        assert router._select_backend_for_new_program(1900) == "http://backend0"

        # The owner itself is exempt from the floor.
        assert router._select_backend_for_new_program(
            owner.total_tokens, owner) == "http://backend0"

        # backend1 stays off-limits for a different reason — the fairness
        # gate claims the CPU-tier owner's origin domain — so even with
        # room there a new program is not admitted onto it.
        b1_occ.total_tokens = 3000
        assert router._select_backend_for_new_program(5000) is None

        # Once the claim ends, the floor on backend0 lifts immediately:
        # the same 5000-token program is admitted there (the fairness gate
        # still protects only backend1, the owner's origin).
        router._end_claim(satisfied=False)
        assert router._select_backend_for_new_program(5000) == "http://backend0"

        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# 5. Victim filter + infeasibility: only idle tool-callers are candidates,
#    and an infeasible admission demotes not even them
# -----------------------------------------------------------------------------

def test_only_idle_tool_call_programs_demoted():
    async def body():
        router = make_router(num_backends=1, capacity=10_000)
        b0 = router.backends["http://backend0"]

        victim = add_program(router, "victim", tokens=3000,
                             status=ProgramStatus.ACTING,
                             backend_url="http://backend0", acting_age=5.0)
        reasoning = add_program(router, "reasoning", tokens=4000,
                                status=ProgramStatus.REASONING,
                                backend_url="http://backend0")
        generating = add_program(router, "generating", tokens=2600,
                                 status=ProgramStatus.ACTING,
                                 backend_url="http://backend0", acting_age=5.0)
        generating.in_flight = 1

        # Owner aged past the fence's closure: need == 8100, far above the
        # 100 tokens currently free — and above what demoting the one legal
        # victim (reclaim 3100) could ever free. Demote-to-admit must
        # therefore demote NOBODY: the only candidate prefix cannot
        # complete the admission, and the generating/REASONING residents
        # were never candidates at all.
        owner = add_paused_program(router, "owner", tokens=8000, step_count=3,
                                   status=ProgramStatus.REASONING,
                                   origin_backend="http://backend0")
        start_wait(owner, FULL_WAIT)
        assert b0.remaining_capacity() == 100

        await router._reconcile()

        # Nobody was demoted — not even the idle tool-caller.
        assert victim.state == ProgramState.ACTIVE
        assert "victim" in b0._programs

        # The generating request and the REASONING program were never touched.
        assert "reasoning" in b0._programs
        assert reasoning.state == ProgramState.ACTIVE
        assert reasoning.status == ProgramStatus.REASONING
        assert not reasoning.marked_for_pause
        assert "generating" in b0._programs
        assert generating.state == ProgramState.ACTIVE
        assert generating.in_flight == 1

        # Nothing was freed; the claim persists, waiting on natural churn.
        assert b0.remaining_capacity() == 100
        assert owner.state == ProgramState.PAUSED
        assert "owner" in router.global_waiting_queue
        assert router._claim is not None
        assert router._claim.program_id == "owner"

        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# 6. Demotion order: smallest ACTING first, prefix stops once the
#    evictions complete the owner's admission
# -----------------------------------------------------------------------------

def test_demotion_smallest_first_and_stops_at_floor():
    async def body():
        router = make_router(num_backends=1, capacity=10_000)
        b0 = router.backends["http://backend0"]

        small_acting = add_program(router, "S", tokens=1000,
                                   status=ProgramStatus.ACTING,
                                   backend_url="http://backend0", acting_age=5.0)
        large_acting = add_program(router, "L", tokens=5000,
                                   status=ProgramStatus.ACTING,
                                   backend_url="http://backend0", acting_age=5.0)

        # need == 4800 (aged past the fence's closure). Real free is 3800;
        # demoting S alone frees 1100 -> 4900 >= 4800, so the victim prefix
        # must stop there under the size victim policy (smallest first) and
        # L survives.
        owner = add_paused_program(router, "owner", tokens=4700, step_count=3,
                                   status=ProgramStatus.REASONING,
                                   origin_backend="http://backend0")
        start_wait(owner, FULL_WAIT)
        need = owner.total_tokens + BUFFER_PER_PROGRAM
        assert b0.remaining_capacity() == 3800

        await router._reconcile()

        # Smallest ACTING program demoted; demotion stopped at the floor.
        assert small_acting.state == ProgramState.PAUSED
        assert "S" in router.global_waiting_queue
        assert "S" not in b0._programs
        assert "L" in b0._programs
        assert large_acting.state == ProgramState.ACTIVE
        assert large_acting.status == ProgramStatus.ACTING

        # Freed room covered the full need, so the fast path admitted the
        # owner in the same pass and the claim ended satisfied.
        assert owner.state == ProgramState.ACTIVE
        assert owner.backend_url == "http://backend0"
        assert "owner" in b0._programs
        assert "owner" not in router.global_waiting_queue
        assert router._claim is None
        assert router.claims_started == 1
        assert router.claims_satisfied == 1
        # Exactly one demotion happened: S is the only queued program left.
        assert set(router.global_waiting_queue) == {"S"}
        # After demoting S (freed 1100) and admitting the owner (need 4800):
        # 10000 - (5000 + 4700 + 2*100) = 100.
        assert b0.remaining_capacity() == 3800 + 1100 - need

        await router.client.aclose()
    run(body())
