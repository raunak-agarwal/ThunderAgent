"""Regressions pinned from the memory-claim audit (cycle 1).

Each test encodes a confirmed finding from the independent audit of the
claim engine, so the fix cannot silently regress:

1. A just-admitted owner must not spawn a spurious follow-up claim in the
   event-loop slice before its waiter coroutines run (the kicked reconcile
   after a fast-path admission used to re-claim for the admitted owner and
   demote tool-call residents for memory it already held).
2. A GPU-resident program parked at the weight-sync barrier must never own
   a claim: its admission consumes no new capacity, yet a claim for it
   demoted idle tool-callers on its own backend right after sync exit.
3. An owner whose need exceeds every backend's TOTAL capacity must never
   pin the claim (it used to drain the backend toward an unreachable floor
   and block every admission until the 1800s queue-wait timeout); the
   next-longest placeable waiter claims instead.
4. _demote_to_fit for the owner on its target must count reclaim in real
   capacity units (tool_coefficient x tokens), never raw tokens — the
   overestimate demoted victims without placing the owner.
"""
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


def age_wait(state, seconds):
    """Age every live wait-clock entry by `seconds` (no real sleeping)."""
    for token in list(state.wait_starts):
        state.wait_starts[token] -= seconds


def test_no_spurious_claim_after_fast_path_admission():
    """Finding 1: after the owner is admitted, the immediate follow-up
    reconcile (which runs before the owner's waiter coroutine wakes, so its
    wait_starts entry is still live) must not start a second claim for the
    admitted owner, and must not demote residents for it."""
    async def body():
        router = make_router(capacity=10_000)
        b0 = router.backends["http://backend0"]
        blocker = add_program(router, "blocker", tokens=9_950,
                              status=ProgramStatus.REASONING,
                              backend_url="http://backend0")

        owner = router.get_or_create_program("owner")
        task = asyncio.create_task(
            router.update_program_before_request("owner", owner, PAYLOAD))
        await asyncio.sleep(0.05)
        assert "owner" in router.global_waiting_queue
        owner.total_tokens = 5_000
        age_wait(owner, 30.0)

        await router.release_program("blocker")
        await router._reconcile()  # fast path admits the owner

        assert owner.state == ProgramState.ACTIVE
        assert router._claim is None and router.claims_satisfied == 1
        # The exact bug window: the waiter coroutine has NOT run yet, so the
        # admitted owner still carries a live wait_starts entry.
        assert owner.wait_starts

        fresh_a = add_program(router, "toolA", tokens=1_000,
                              status=ProgramStatus.ACTING,
                              backend_url="http://backend0", acting_age=5.0)
        fresh_b = add_program(router, "toolB", tokens=1_000,
                              status=ProgramStatus.ACTING,
                              backend_url="http://backend0", acting_age=5.0)

        await router._reconcile()  # the kicked follow-up pass

        # No re-claim for the admitted owner, no demotion wave, no
        # double-counted claim cycle.
        assert router._claim is None
        assert "toolA" in b0._programs and "toolB" in b0._programs
        assert fresh_a.state == ProgramState.ACTIVE
        assert fresh_b.state == ProgramState.ACTIVE
        assert router.claims_started == 1 and router.claims_satisfied == 1

        assert await asyncio.wait_for(task, timeout=2.0)
        await router.client.aclose()
    run(body())


def test_resident_barrier_waiter_never_owns_a_claim():
    """Finding 2: a program still registered on a backend, waiting only at
    the weight-sync barrier, is not claim-eligible — a reconcile landing in
    the sync-exit window must not claim (and demote) on its behalf."""
    async def body():
        router = make_router(capacity=10_000)
        b0 = router.backends["http://backend0"]
        resident = add_program(router, "resident", tokens=5_000,
                               status=ProgramStatus.ACTING,
                               backend_url="http://backend0", acting_age=1.0)
        toolcaller = add_program(router, "toolcaller", tokens=3_000,
                                 status=ProgramStatus.ACTING,
                                 backend_url="http://backend0", acting_age=5.0)

        await router.begin_weight_sync()
        task = asyncio.create_task(
            router.update_program_before_request("resident", resident, PAYLOAD))
        await asyncio.sleep(0.05)
        assert resident.wait_starts  # barrier wait counts on the clock
        age_wait(resident, 120.0)    # a long sync

        await router.end_weight_sync()
        # Sync-exit window: barrier waiters are woken but have not run yet;
        # this reconcile used to start a claim for the resident and demote
        # the tool-caller for capacity the resident already occupies.
        await router._reconcile()

        assert router._claim is None
        assert router.claims_started == 0
        assert "toolcaller" in b0._programs
        assert toolcaller.state == ProgramState.ACTIVE

        assert await asyncio.wait_for(task, timeout=2.0)  # Step 3 admission
        await router.client.aclose()
    run(body())


def test_unplaceable_owner_skipped_for_next_waiter():
    """Finding 3: an owner whose need exceeds every backend's total
    capacity never pins the claim; the next-longest placeable waiter claims
    instead and the backend keeps serving."""
    async def body():
        router = make_router(capacity=10_000)
        b0 = router.backends["http://backend0"]
        add_program(router, "occ", tokens=9_950,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend0")

        huge = router.get_or_create_program("huge")
        huge_task = asyncio.create_task(
            router.update_program_before_request("huge", huge, PAYLOAD))
        await asyncio.sleep(0.05)
        huge.total_tokens = 20_000  # need 20,100 > total capacity 10,000
        age_wait(huge, 120.0)

        med = router.get_or_create_program("med")
        med_task = asyncio.create_task(
            router.update_program_before_request("med", med, PAYLOAD))
        await asyncio.sleep(0.05)
        med.total_tokens = 2_000
        age_wait(med, 60.0)

        await router._reconcile()

        # The claim skipped the unplaceable elder and went to med — no
        # full-capacity floor, no drained backend.
        assert router._claim is not None
        assert router._claim.program_id == "med"
        assert "occ" in b0._programs

        # Freeing capacity admits med (the claim works for the placeable
        # waiter); huge stays queued, as on the base branch.
        await router.release_program("occ")
        await router._reconcile()
        assert med.state == ProgramState.ACTIVE
        assert await asyncio.wait_for(med_task, timeout=2.0)
        assert huge.state == ProgramState.PAUSED

        huge_task.cancel()
        await asyncio.gather(huge_task, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_owner_swap_never_demotes_without_placing():
    """Finding 4: with acting_token_weight < 1 under the idleness policy,
    the owner-on-target swap must count each victim's reclaim as
    tool_coefficient x tokens (what remaining_capacity() actually gets
    back); the raw-token overestimate paused victims and then failed to
    place the owner (demote-without-placing).

    The claim is deliberately YOUNG (w ~= 1s) so protected(w) stays far
    below current free capacity and the headroom-enforcement demotion is a
    no-op — the only path that could touch the victims is the swap, whose
    feasibility preflight is exactly what the fix corrected.
    """
    async def body():
        router = make_router(capacity=12_000, victim_policy="idleness",
                             acting_token_weight=0.5,
                             use_acting_token_decay=False)
        b0 = router.backends["http://backend0"]
        # A generating co-resident (never a victim) keeps need <= capacity
        # while making the owner unswappable: real free 4,700 now, and
        # demoting BOTH victims frees only 0.5*6000 + 200 = 3,200 ->
        # 7,900 < need 9,000. Raw-token accounting said 4,700 + 6,200 >=
        # 9,000 and stranded the backend.
        add_program(router, "gen", tokens=4_000,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        add_program(router, "v1", tokens=3_000, status=ProgramStatus.ACTING,
                    backend_url="http://backend0", acting_age=50.0)
        add_program(router, "v2", tokens=3_000, status=ProgramStatus.ACTING,
                    backend_url="http://backend0", acting_age=50.0)
        assert b0.remaining_capacity() == 4_700

        owner = router.get_or_create_program("owner")
        big_payload = {"messages": [{"role": "user", "content": "y" * 60_000}]}
        task = asyncio.create_task(
            router.update_program_before_request("owner", owner, big_payload))
        await asyncio.sleep(0.05)
        assert "owner" in router.global_waiting_queue
        owner.total_tokens = 8_900  # need 9,000 <= capacity: valid owner
        router.global_waiting_queue["owner"].total_tokens = 8_900
        age_wait(owner, 1.0)        # young claim: protected << free

        await router._reconcile()

        # The infeasible swap was skipped outright: victims untouched,
        # owner still queued — never the demote-and-strand outcome.
        assert "v1" in b0._programs and "v2" in b0._programs
        assert owner.state == ProgramState.PAUSED
        assert b0.remaining_capacity() == 4_700

        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        await router.client.aclose()
    run(body())


def test_nonowner_swap_reclaim_uses_min_units_on_claim_target():
    """Cycle-2 finding: for a NON-owner candidate on the claim target the
    capacity view is min(decayed free, real free - protected); a victim
    demotion is only guaranteed to raise a min by the SMALLER of its
    terms' rises (tool_coefficient x tokens on the real side). Crediting
    the decayed counted weight alone overestimated recovery whenever the
    real-unit term binds, demoted every victim, and still placed nothing.

    Setup (capacity 10,000; idleness policy; weight 0.5; decay on):
    REASONING 3,000 generating resident; two just-started ACTING 2,000
    victims; claim owner queued with need 8,100 aged ~5s so protected is
    ~4,000 (< real free 4,700: headroom demotion is a no-op); non-owner
    candidate requiring 3,100. Real-side recovery per victim is only
    0.5*2000+100 = 1,100, so neither the owner (4,700+2,200 < 8,100) nor
    the candidate (700+2,200 < 3,100) can be placed by the swap — the
    correct outcome is to demote NOTHING.
    """
    async def body():
        router = make_router(capacity=10_000, victim_policy="idleness",
                             acting_token_weight=0.5)
        b0 = router.backends["http://backend0"]
        add_program(router, "gen", tokens=3_000,
                    status=ProgramStatus.REASONING,
                    backend_url="http://backend0")
        add_program(router, "v1", tokens=2_000, status=ProgramStatus.ACTING,
                    backend_url="http://backend0", acting_age=1.0)
        add_program(router, "v2", tokens=2_000, status=ProgramStatus.ACTING,
                    backend_url="http://backend0", acting_age=1.0)
        assert b0.remaining_capacity() == 4_700

        big_payload = {"messages": [{"role": "user", "content": "o" * 60_000}]}
        owner = router.get_or_create_program("owner")
        owner_task = asyncio.create_task(
            router.update_program_before_request("owner", owner, big_payload))
        await asyncio.sleep(0.05)
        assert "owner" in router.global_waiting_queue
        owner.total_tokens = 8_000
        router.global_waiting_queue["owner"].total_tokens = 8_000
        age_wait(owner, 5.0)  # protected ~= need/2 ~= 4,000 < free 4,700

        cand = router.get_or_create_program("cand")
        cand_task = asyncio.create_task(
            router.update_program_before_request("cand", cand, big_payload))
        await asyncio.sleep(0.05)
        cand.total_tokens = 3_000
        router.global_waiting_queue["cand"].total_tokens = 3_000

        await router._reconcile()

        # The infeasible swaps were skipped for BOTH candidates: no victim
        # demoted, nobody placed into the floor, capacity untouched.
        assert router._claim is not None and router._claim.program_id == "owner"
        assert "v1" in b0._programs and "v2" in b0._programs
        assert owner.state == ProgramState.PAUSED
        assert cand.state == ProgramState.PAUSED
        assert b0.remaining_capacity() == 4_700

        for t in (owner_task, cand_task):
            t.cancel()
        await asyncio.gather(owner_task, cand_task, return_exceptions=True)
        await router.client.aclose()
    run(body())
