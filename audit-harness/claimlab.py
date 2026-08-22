"""Shared harness for dynamic (runtime) auditing of the memory-claim feature.

- Virtual clock: patches time.time BEFORE importing ThunderAgent so every
  wait/decay/idleness computation is driven deterministically.
- Sim: drives the real admission coroutines (admit_request), emulates the
  app layer's in-flight commit/finalize, weight sync, releases, streaming
  growth, backend health flips, and the event-driven scheduler loop
  (kick -> reconcile to fixed point).
- Hooks: choke-point assertions on BackendState.register_program (claim
  floor / owner-need) and MultiBackendRouter._pause_program (never pause
  live work or REASONING programs).
- Invariant checker: registry<->backend consistency, marked/future_paused,
  retired reservations, claim singleton/eligibility, counter monotonicity,
  /health stats sanity.
"""
import asyncio
import os
import random
import sys

REPO = os.environ.get("THUNDER_REPO", "/data/models/users/agarwal/ThunderAgent")
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, "tests"))

import time
_REAL_TIME = time.time


class _Clock:
    def __init__(self):
        self.t = 1_000_000.0  # fixed epoch: deterministic across processes

    def __call__(self):
        return self.t

    def advance(self, dt):
        self.t += dt


CLOCK = _Clock()
time.time = CLOCK  # must precede ThunderAgent imports (default_factory binding)

from conftest import make_router  # noqa: E402
from ThunderAgent.backend.state import BUFFER_PER_PROGRAM  # noqa: E402
from ThunderAgent.program import ProgramState, ProgramStatus  # noqa: E402


class InvariantViolation(AssertionError):
    pass


class Req:
    _next = 0

    def __init__(self, program_id, chars):
        Req._next += 1
        self.rid = Req._next
        self.program_id = program_id
        self.chars = chars
        self.payload = {"messages": [{"role": "user", "content": "x" * chars}]}
        self.state = None
        self.task = None
        self.result = None  # None=pending, True/False=verdict, "cancelled"


class Sim:
    def __init__(self, seed=0, num_backends=1, capacity=10_000, driven=True,
                 **router_kwargs):
        self.rng = random.Random(seed)
        self.driven = driven  # False: the real started scheduler loop runs
        self.router = make_router(num_backends=num_backends, capacity=capacity,
                                  **router_kwargs)
        self.capacity = capacity
        self.reqs = []          # every Req ever issued
        self.inflight = []      # admitted, not yet finalized
        self.orphans = {}       # id(Program) -> released-with-inflight object
        self.log = []           # event log for shrinking
        self.prev_counters = (0, 0, 0.0, 0)
        self.pause_events = 0
        self.owner_admissions = 0
        self.in_fallback = False   # inside _fallback_admissions_pass
        self.violations = []
        self._install_hooks()

    # ------------------------------------------------------------------ hooks
    def fail(self, msg):
        tail = "\n".join(self.log[-25:])
        raise InvariantViolation(f"{msg}\n--- last events ---\n{tail}")

    def _install_hooks(self):
        r = self.router
        sim = self

        orig_pause = r._pause_program

        def pause_hook(pid, st):
            if st.in_flight > 0 or st.waiters > 0:
                sim.fail(f"_pause_program with live work: {pid} "
                         f"in_flight={st.in_flight} waiters={st.waiters}")
            if st.status == ProgramStatus.REASONING:
                sim.fail(f"_pause_program on REASONING program {pid}")
            sim.pause_events += 1
            return orig_pause(pid, st)

        r._pause_program = pause_hook

        # Mark the queue-wait fallback's admissions: they are SANCTIONED to
        # bypass the claim floor and the owner's strict-real test, but must
        # still fit the decayed reading (reg_hook checks that instead).
        orig_fallback = getattr(r, "_fallback_admissions_pass", None)
        if orig_fallback is not None:
            def fallback_hook(now):
                sim.in_fallback = True
                try:
                    return orig_fallback(now)
                finally:
                    sim.in_fallback = False
            r._fallback_admissions_pass = fallback_hook

        for b in r.backends.values():
            orig_reg = b.register_program

            def reg_hook(pid, program, _b=b, _orig=orig_reg):
                if sim.in_fallback:
                    # Sanctioned bypass (--queue-wait-fallback): no
                    # REAL-ledger claim floor, no strict-real owner test —
                    # but the decayed ledger must still hold the
                    # candidate, and a NON-OWNER onto the claim's target
                    # must additionally clear the owner's fence in decayed
                    # units (decayed - protected >= required).
                    req_cap = program.total_tokens + BUFFER_PER_PROGRAM
                    decayed = r._resume_capacity(_b)
                    if decayed < req_cap:
                        sim.fail(
                            f"fallback admitted {pid} onto {_b.url} with "
                            f"decayed free {decayed:.0f} < required "
                            f"{req_cap}")
                    claim = getattr(r, "_claim", None)
                    if claim is not None and pid == claim.program_id:
                        sim.owner_admissions += 1
                    elif claim is not None and _b.url == claim.backend_url:
                        snap = r._claim_snapshot()
                        if (snap is not None
                                and decayed - snap.protected < req_cap):
                            sim.fail(
                                f"fallback non-owner {pid} ate the owner's "
                                f"decayed fence on {_b.url}: decayed "
                                f"{decayed:.0f} - protected "
                                f"{snap.protected} < required {req_cap} "
                                f"(owner {claim.program_id})")
                    return _orig(pid, program)
                claim = getattr(r, "_claim", None)
                if claim is not None and _b.url == claim.backend_url:
                    snap = r._claim_snapshot()
                    if snap is not None:
                        free = _b.remaining_capacity()
                        if pid == claim.program_id:
                            sim.owner_admissions += 1
                            if free < snap.need:
                                sim.fail(
                                    f"OWNER {pid} admitted onto target "
                                    f"{_b.url} with real free {free} < "
                                    f"need {snap.need}")
                        else:
                            req_cap = program.total_tokens + BUFFER_PER_PROGRAM
                            if free - req_cap < snap.protected:
                                sim.fail(
                                    f"non-owner {pid} admitted onto claim "
                                    f"target {_b.url}: free after "
                                    f"{free - req_cap} < protected "
                                    f"{snap.protected} (owner "
                                    f"{claim.program_id})")
                return _orig(pid, program)

            b.register_program = reg_hook

    # ------------------------------------------------------------- lifecycle
    async def issue(self, program_id, chars):
        """Issue a request through the real admission path."""
        req = Req(program_id, chars)
        self.reqs.append(req)
        self.log.append(f"issue rid={req.rid} pid={program_id} chars={chars}")
        state = self.router.get_or_create_program(program_id)
        req.state = state

        async def _flow():
            try:
                ok = await self.router.admit_request(program_id, state,
                                                     req.payload)
            except asyncio.CancelledError:
                req.result = "cancelled"
                raise
            req.result = ok
            if ok:
                self.inflight.append(req)

        req.task = asyncio.create_task(_flow())
        return req

    def complete(self, req, factor=1.0):
        """Emulate the app layer's finalization funnel for one request."""
        self.log.append(f"complete rid={req.rid} pid={req.program_id} "
                        f"factor={factor:.2f}")
        self.inflight.remove(req)
        st = req.state
        st.in_flight = max(0, st.in_flight - 1)
        self.router.requests_in_flight = max(
            0, self.router.requests_in_flight - 1)
        actual = max(40, int(st.total_tokens * factor))
        self.router.update_program_after_request(
            req.program_id, st, actual, 0)

    async def cancel(self, req):
        self.log.append(f"cancel rid={req.rid} pid={req.program_id}")
        req.task.cancel()
        await asyncio.gather(req.task, return_exceptions=True)

    async def release(self, pid):
        st = self.router.programs.get(pid)
        self.log.append(f"release pid={pid}")
        await self.router.release_program(pid)
        if st is not None and st.retired_backend is not None:
            self.orphans[id(st)] = st

    def stream_grow(self, req, delta):
        self.log.append(f"stream_grow rid={req.rid} pid={req.program_id} "
                        f"delta={delta}")
        self.router.update_program_tokens_streaming(req.state, delta)

    def advance(self, dt):
        self.log.append(f"advance {dt:.3f}s")
        CLOCK.advance(dt)

    async def sync_begin(self):
        self.log.append("weight_sync begin")
        await self.router.begin_weight_sync(timeout=10_000.0)

    async def sync_end(self):
        self.log.append("weight_sync end")
        await self.router.end_weight_sync()

    def set_health(self, url, healthy):
        self.log.append(f"health {url} -> {healthy}")
        self.router.backends[url].metrics_client.healthy = healthy

    # ------------------------------------------------------------ scheduling
    async def drain(self, rounds=8):
        for _ in range(rounds):
            await asyncio.sleep(0)

    async def settle(self, max_passes=10):
        """Emulate the event-driven scheduler loop: honor kicks until quiet.

        Mirrors _scheduler_loop: kicks are skipped (flag cleared) while a
        weight sync is active; sync exit re-kicks.
        """
        r = self.router
        if not self.driven:
            # the real loop task consumes kicks; give it real time
            for _ in range(6):
                await asyncio.sleep(0.02)
            return
        await self.drain()
        for _ in range(max_passes):
            if not r._scheduler_wake.is_set():
                break
            r._scheduler_wake.clear()
            if r._weight_sync_active:
                break
            # Pre-reconcile promptness probe: if the owner's need is already
            # free on a healthy target, this reconcile MUST admit it —
            # unless the owner fast-path pacer (one admission per
            # FALLBACK_BURST_INTERVAL_S, governor audit finding 1) is
            # still cooling down from a previous owner admission; then
            # the deferral is the designed behavior, not a wedge.
            # getattr: the base worktree predates the pacer.
            snap = (r._claim_snapshot()
                    if hasattr(r, "_claim_snapshot") else None)
            probe = None
            pacer_open = (time.time() - getattr(r, "_owner_last_admit", 0.0)
                          >= 1.0)
            if (snap is not None
                    and snap.state.state == ProgramState.PAUSED
                    and snap.state.program_id in r.global_waiting_queue
                    and snap.backend.healthy
                    and pacer_open
                    and snap.backend.remaining_capacity() >= snap.need):
                probe = snap
            await r._reconcile()
            await self.drain()
            if probe is not None and probe.state.state != ProgramState.ACTIVE:
                if r.programs.get(probe.state.program_id) is probe.state:
                    self.fail(
                        f"owner {probe.state.program_id} not admitted by the "
                        f"reconcile although real free "
                        f"{probe.backend.remaining_capacity()} >= need "
                        f"{probe.need} beforehand")
        await self.drain()

    async def tick(self):
        """A periodic tick (maintenance kick + reconcile)."""
        if not self.driven:
            self.router.kick_scheduler()
            await self.settle()
            return
        if not self.router._weight_sync_active:
            self.router._scheduler_wake.clear()
            await self.router._reconcile()
        await self.drain()

    # ------------------------------------------------------------ invariants
    def check(self):
        r = self.router
        # 1. backend registry consistency
        for url, b in r.backends.items():
            for pid, st in list(b._programs.items()):
                if r.programs.get(pid) is not st:
                    self.fail(f"backend {url} holds stale/foreign program {pid}")
                if st.backend_url != url:
                    self.fail(f"program {pid} registered on {url} but "
                              f"backend_url={st.backend_url}")
                if st.state != ProgramState.ACTIVE:
                    self.fail(f"program {pid} registered on {url} in state "
                              f"{st.state}")
            if b.retired_tokens < 0 or b.retired_count < 0:
                self.fail(f"negative retired accounting on {url}")
            if b.future_paused_tokens < 0:
                self.fail(f"negative future_paused_tokens on {url}")
            marked = sum(st.marked_tokens for st in r.programs.values()
                         if st.backend_url == url and st.marked_for_pause)
            if b.future_paused_tokens != marked:
                self.fail(f"future_paused_tokens {b.future_paused_tokens} != "
                          f"sum of marked {marked} on {url}")
            exp_ret = sum(o.retired_tokens for o in self.orphans.values()
                          if o.retired_backend == url)
            exp_cnt = sum(1 for o in self.orphans.values()
                          if o.retired_backend == url)
            if b.retired_tokens != exp_ret or b.retired_count != exp_cnt:
                self.fail(f"retired mismatch on {url}: backend "
                          f"({b.retired_tokens},{b.retired_count}) vs orphans "
                          f"({exp_ret},{exp_cnt})")
        # 2. program registry consistency
        for pid, st in list(r.programs.items()):
            regs = [url for url, b in r.backends.items() if pid in b._programs]
            if st.state == ProgramState.ACTIVE:
                if st.backend_url is None:
                    # a new program pre-assignment (e.g. parked at the
                    # weight-sync barrier before Step 2) is legal, but must
                    # not be registered anywhere
                    if regs:
                        self.fail(f"unassigned ACTIVE {pid} registered on "
                                  f"{regs}")
                elif st.backend_url not in r.backends:
                    self.fail(f"ACTIVE {pid} has backend_url={st.backend_url}")
                elif regs != [st.backend_url]:
                    self.fail(f"ACTIVE {pid} registered on {regs}, "
                              f"backend_url={st.backend_url}")
            elif st.state == ProgramState.PAUSED:
                if regs:
                    self.fail(f"PAUSED {pid} still registered on {regs}")
                if pid not in r.global_waiting_queue:
                    self.fail(f"PAUSED {pid} not in global_waiting_queue")
        for pid in r.global_waiting_queue:
            st = r.programs.get(pid)
            if st is None or st.state != ProgramState.PAUSED:
                self.fail(f"queue entry {pid} maps to "
                          f"{'missing' if st is None else st.state} program")
        # 3. claim invariants
        claim = getattr(r, "_claim", None)
        if claim is not None:
            snap = r._claim_snapshot()
            if snap is not None:
                st = snap.state
                if (st.status != ProgramStatus.REASONING
                        or not st.wait_starts
                        or st.state != ProgramState.PAUSED):
                    self.fail(f"claim owner {claim.program_id} not eligible: "
                              f"status={st.status} state={st.state} "
                              f"waits={len(st.wait_starts)}")
                if not (0 <= snap.protected <= snap.need):
                    self.fail(f"protected {snap.protected} outside "
                              f"[0, need={snap.need}]")
        # 4. counters
        if not hasattr(r, "claims_started"):
            return  # base-branch router: no claim observability
        fb = getattr(r, "fallback_admissions", 0)
        cs, sat, act = (r.claims_started, r.claims_satisfied,
                        r.claims_active_seconds)
        pcs, psat, pact, pfb = self.prev_counters
        if cs < pcs or sat < psat or act < pact - 1e-9 or fb < pfb:
            self.fail(f"counter went backwards: {self.prev_counters} -> "
                      f"{(cs, sat, act, fb)}")
        if sat > cs:
            self.fail(f"claims_satisfied {sat} > claims_started {cs}")
        self.prev_counters = (cs, sat, act, fb)
        # 5. /health stats sanity + purity
        before = r._claim
        stats = r.get_memory_claim_stats()
        if r._claim is not before:
            self.fail("get_memory_claim_stats had side effects on _claim")
        if stats["claim_active"]:
            if stats["claim_program_id"] not in r.programs:
                self.fail("stats name a program that does not exist")
            if stats["claim_backend"] not in r.backends:
                self.fail("stats name a backend that does not exist")
            if not (0 <= stats["claim_protected_tokens"]
                    <= stats["claim_need_tokens"]):
                self.fail("stats protected outside [0, need]")

    async def quiesce_and_final_check(self):
        """End of run: no leaks anywhere."""
        r = self.router
        if r._weight_sync_active:
            await self.sync_end()
        await self.settle()
        for req in self.reqs:
            if req.result is None:
                await self.cancel(req)
        await self.settle()
        while self.inflight:
            self.complete(self.inflight[0], 1.0)
            await self.settle()
        # a couple of aged ticks so lease-free steady state is reached
        for _ in range(4):
            self.advance(5.0)
            await self.tick()
        self.check()
        if r.requests_in_flight != 0:
            self.fail(f"requests_in_flight leaked: {r.requests_in_flight}")
        for url, b in r.backends.items():
            if b.retired_tokens != 0 or b.retired_count != 0:
                self.fail(f"retired reservation leaked on {url}: "
                          f"{b.retired_tokens} tokens, {b.retired_count} count")
        for pid, st in r.programs.items():
            if st.waiters == 0 and getattr(st, "wait_starts", None):
                self.fail(f"wait-clock leak on {pid}: "
                          f"{len(st.wait_starts)} entries, no waiters")
        if (getattr(r, "_claim", None) is not None
                and r._claim_snapshot() is None):
            # a stale claim must clear on the next pass
            await self.tick()
            if r._claim is not None and r._claim_snapshot() is None:
                self.fail("stale claim never cleaned up")

    async def close(self):
        for req in self.reqs:
            if req.task is not None and not req.task.done():
                req.task.cancel()
        await asyncio.gather(*(req.task for req in self.reqs
                               if req.task is not None),
                             return_exceptions=True)
        await self.router.client.aclose()
