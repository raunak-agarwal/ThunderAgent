"""Router with program state tracking - supports multiple backends."""
import asyncio
import contextlib
import json
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Callable, Awaitable, Tuple

import httpx
from fastapi.responses import Response

from ..backend import BackendState, MetricsClient, SGLangMetricsClient, VLLMMetricsClient
from ..backend.skyrl_metrics import SkyRLMetricsClient
from ..program import Program, ProgramStatus, ProgramState
from ..profile.state import ProfileState
from ..config import get_config
from .vllm_request_processor import (
    forward_streaming_request,
    forward_non_streaming_request,
    forward_get_request,
)

logger = logging.getLogger(__name__)


@dataclass
class PausedInfo:
    """Metadata for a paused program stored in the global paused pool."""
    program_id: str
    total_tokens: int
    paused_at: float
    origin_backend: Optional[str]  # None for new programs that haven't been assigned yet
    step_count: int
    # Monotonic timestamp for the first request currently waiting for
    # admission.  This is deliberately distinct from paused_at: a program
    # may sit paused while it is using a tool, and tool time must not earn
    # service priority. Set when the first live request starts waiting and
    # recomputed as sibling waiters arrive or leave.
    ready_since: Optional[float] = None
    # One arrival per live waiter. The cached minimum above is not enough on
    # its own: if the oldest sibling disconnects, a fresh sibling must not
    # inherit that cancelled request's age and immediately force a swap.
    ready_waiter_times: Dict[object, float] = field(
        default_factory=dict, repr=False)
    # "cpu": demoted from a backend within the modeled DRAM budget — KV
    # plausibly still in that node's DRAM (LMCache); keeps origin affinity
    # and top promotion priority.
    # "waiting": discarded — new programs never admitted, plus demotions
    # denied CPU admission (budget full, or no budget configured); resumed
    # by most-free placement, full re-prefill.
    tier: str = "waiting"


@dataclass
class CapacityReservation:
    """Aged request whose backend capacity is being allowed to drain."""

    program_id: str
    state: Program
    backend_url: str
    required_tokens: int
    ready_since: float


@dataclass
class ReservationGateWaiter:
    """One active-program request held while an aged owner drains."""

    key: object
    state: Program
    ready_since: float
    event: asyncio.Event = field(default_factory=asyncio.Event, repr=False)


class MultiBackendRouter:
    """Router with program state tracking, supports multiple backends."""

    @staticmethod
    def _create_metrics_client(backend_type: str, url: str) -> MetricsClient:
        """Create a metrics client for the given backend type.
        
        Args:
            backend_type: Backend type ("vllm" or "sglang")
            url: Backend base URL
        
        Returns:
            MetricsClient implementation for the backend type
        """
        if backend_type == "vllm":
            return VLLMMetricsClient(url)
        if backend_type == "sglang":
            return SGLangMetricsClient(url)
        if backend_type == "skyrl":
            return SkyRLMetricsClient(url)
        raise ValueError(f"Unsupported backend_type: {backend_type}")

    def __init__(
        self, 
        backend_urls: str | List[str], 
        *, 
        profile_enabled: bool = False,
        scheduling_enabled: bool = True,
        scheduler_interval: float = 5.0,
        backend_type: str = "vllm",
        acting_token_weight: float = 1.0,
        use_acting_token_decay: bool = False,
        acting_token_halflife: Optional[float] = None,
        program_lease_seconds: float = 0.0,
        victim_policy: str = "size",
        cpu_cache_tokens: int = 0,
        ready_fairness_halflife: float = 0.0,
        ready_reservation_after: Optional[float] = None,
        ready_output_reserve_tokens: int = 0,
        require_capacity: bool = True,
    ) -> None:
        if victim_policy not in ("size", "idleness"):
            raise ValueError(f"victim_policy must be 'size' or 'idleness', got {victim_policy!r}")
        # "size": smallest-context-first (ThunderAgent paper). "idleness":
        # MORI-style — pause the most idle, resume the least idle, with
        # context size as tie-break.
        self.victim_policy = victim_policy
        if (not math.isfinite(ready_fairness_halflife)
                or ready_fairness_halflife < 0):
            raise ValueError(
                "ready_fairness_halflife must be finite and >= 0, got "
                f"{ready_fairness_halflife!r}")
        # Optional service-aging overlay.  Every H seconds of ready queue
        # wait halves the effective cost assigned by the current TA/MORI
        # ordering.  Zero preserves the original scheduler exactly.
        self.ready_fairness_halflife = ready_fairness_halflife
        if ready_reservation_after is None:
            ready_reservation_after = ready_fairness_halflife
        if (not math.isfinite(ready_reservation_after)
                or ready_reservation_after < 0):
            raise ValueError(
                "ready_reservation_after must be finite and >= 0, got "
                f"{ready_reservation_after!r}")
        if ready_fairness_halflife == 0 and ready_reservation_after > 0:
            raise ValueError(
                "ready_reservation_after requires "
                "ready_fairness_halflife > 0")
        # Keep continuous ready-wait ranking separate from the stronger,
        # exclusive capacity drain. Inheriting H by default preserves the v3
        # behavior; an explicit zero keeps aging but disables reservations.
        self.ready_reservation_after = ready_reservation_after
        if (not isinstance(ready_output_reserve_tokens, int)
                or isinstance(ready_output_reserve_tokens, bool)
                or ready_output_reserve_tokens < 0):
            raise ValueError(
                "ready_output_reserve_tokens must be an integer >= 0, got "
                f"{ready_output_reserve_tokens!r}")
        self.ready_output_reserve_tokens = ready_output_reserve_tokens
        # start() fails closed in tr mode without a KV capacity reading;
        # False is the deliberate, launcher-level escape hatch
        # (thunderagent-serve --no-require-capacity).
        self.require_capacity = require_capacity
        # Support single URL string or list of URLs
        if isinstance(backend_urls, str):
            backend_urls = [url.strip() for url in backend_urls.split(",") if url.strip()]
        if not backend_urls:
            raise ValueError("at least one backend URL is required")

        # Weight for acting tokens in capacity calculation
        self.acting_token_weight = acting_token_weight

        # Half-life (seconds) for acting-token decay; defaults to one
        # scheduler tick, matching the paper's per-tick decay f(k) = 2^-k.
        if acting_token_halflife is None or acting_token_halflife <= 0:
            acting_token_halflife = scheduler_interval
        self.acting_token_halflife = acting_token_halflife

        # All backends (pass acting_token_weight as tool_coefficient)
        self.backends: Dict[str, BackendState] = {}
        for url in backend_urls:
            metrics_client = self._create_metrics_client(backend_type, url)
            self.backends[url] = BackendState(
                url=url,
                tool_coefficient=acting_token_weight,
                metrics_client=metrics_client,
                use_acting_token_decay=use_acting_token_decay,
                acting_token_halflife=acting_token_halflife,
                ready_output_reserve_tokens=ready_output_reserve_tokens,
            )
        
        # All programs (single source of truth)
        # Key: program_id, Value: Program (which includes backend_url)
        self.programs: Dict[str, Program] = {}

        # Global paused pool shared across backends (program_id -> PausedInfo).
        # Each entry is tiered (MORI §4.1): "cpu" — demoted from a backend
        # whose node-local DRAM (LMCache) plausibly still holds its KV; keeps
        # origin affinity and top promotion priority. "waiting" — discarded:
        # new programs never admitted, plus demotions denied CPU admission;
        # placed by most-free capacity, full re-prefill on resume.
        self.global_waiting_queue: Dict[str, PausedInfo] = {}

        # Modeled per-backend CPU DRAM budget in TOKENS (convert LMCache's
        # max_local_cpu_size, which is GiB — see the CLI help). Admission
        # follows MORI §4.3.1: a demotion enters the CPU tier only if it
        # fits; residents are never displaced. 0 (default) models no
        # offloading layer at all: every demotion is discarded to "waiting",
        # so nothing is presumed CPU-resident without evidence.
        self.cpu_cache_tokens = cpu_cache_tokens

        # Lock for atomic claim (select + pop) from global_waiting_queue.
        self.pause_resume_lock = asyncio.Lock()
        
        # Profile configuration
        self.profile_enabled = profile_enabled
        
        # Scheduling mode: True = "tr" (capacity scheduling), False = "default" (pure proxy)
        self.scheduling_enabled = scheduling_enabled

        # Idle lease: auto-release programs with no activity for this long.
        # Backstop for clients that never call /programs/release. 0 (default)
        # disables: programs persist until released, as on main. Production
        # launchers opt in explicitly.
        self.program_lease_seconds = program_lease_seconds

        # Upstream Accept-Encoding is pinned to identity: the streaming
        # proxy parses raw SSE bytes for usage (load-bearing for capacity
        # accounting), and a compressed stream would forward fine but parse
        # as nothing. vLLM never compresses SSE today; this makes the
        # invariant explicit rather than incidental.
        self.client = httpx.AsyncClient(
            timeout=900.0,
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
            headers={"accept-encoding": "identity"},
        )
        
        # Scheduler task (event-driven reconcile) and maintenance task
        # (fixed-cadence metrics + lease GC) — see _scheduler_loop
        self._scheduler_task: Optional[asyncio.Task] = None
        self._maintenance_task: Optional[asyncio.Task] = None
        self._scheduler_stop = False
        self._scheduler_interval = scheduler_interval
        # Event-driven wake-up for the scheduler loop (see kick_scheduler)
        self._scheduler_wake = asyncio.Event()

        # Router-global count of data-plane requests currently proxying.
        # Deliberately NOT a sum over programs: /programs/release deletes a
        # program while its request may still be running against the backend,
        # and the weight-sync quiescence poll must keep counting that request
        # until it actually finishes. Incremented at admission and
        # decremented exactly once per request (completion, error, or
        # cancellation) in the app layer.
        self.requests_in_flight: int = 0
        # At most one aged capacity owner is drained at a time. The target is
        # pinned across reconcile passes to prevent oscillation; unrelated
        # backends remain work-conserving.
        self._capacity_reservation: Optional[CapacityReservation] = None
        self._reservation_gate_waiters: Dict[
            object, ReservationGateWaiter] = {}
        
        # Global char-to-token ratio for token estimation
        # Initial value is 5.0 (1 token ≈ 5 chars), updated with momentum after each request
        self.char_to_token_ratio: float = 5.0
        self._ratio_initialized: bool = False

        # Weight sync coordination: when active, new data-plane requests block
        # on _weight_sync_event and the scheduler loop skips ticks. This lets a
        # trainer pause vLLM backends (e.g. to broadcast new weights) without
        # racing the ThunderAgent scheduler.
        self._weight_sync_active: bool = False
        self._weight_sync_event: asyncio.Event = asyncio.Event()
        self._weight_sync_event.set()  # Not blocking initially
        self._weight_sync_watchdog: Optional[asyncio.Task] = None

    async def start(self):
        """Start the router."""
        logger.info(f"Started router with {len(self.backends)} backend(s): {list(self.backends.keys())}")
        
        # Always fetch cache config (needed for active_program_tokens_ratio)
        for backend in self.backends.values():
            await backend.fetch_cache_config()

        if self.scheduling_enabled and self.require_capacity:
            # Fail CLOSED: with no capacity reading, remaining_capacity()
            # is infinite and tr mode silently does no admission control at
            # all — the stock CLI then serves unscheduled while looking
            # healthy. thunderagent-serve additionally retries the fetch
            # before start; require_capacity=False is the explicit,
            # launcher-level escape hatch (--no-require-capacity).
            missing = [
                url for url, backend in self.backends.items()
                if not backend.cache_config
                or backend.cache_config.total_tokens_capacity <= 0
            ]
            if missing:
                raise RuntimeError(
                    f"tr mode requires a KV capacity reading per backend; got none "
                    f"from {missing}. Without it remaining_capacity() is infinite "
                    f"and tr does no admission control (fails open). Check the "
                    f"backends' metrics endpoints, or run with --router default."
                )

        # Start metrics monitoring on each backend if enabled
        config = get_config()
        if config.metrics_enabled:
            for backend in self.backends.values():
                await backend.start_monitoring(config.metrics_interval)
        
        # Start the scheduler (event-driven) and maintenance (fixed-cadence)
        # tasks if scheduling is enabled — separate tasks so kicked
        # reconciles and the metrics scrape cannot starve each other.
        if self.scheduling_enabled:
            self._scheduler_stop = False
            self._scheduler_task = asyncio.create_task(self._scheduler_loop())
            self._maintenance_task = asyncio.create_task(self._maintenance_loop())
            logger.info(f"Started scheduler + maintenance loops (interval={self._scheduler_interval}s)")
        elif self.program_lease_seconds > 0:
            # Default (pure-proxy) mode has no scheduler tick, but the idle
            # lease still needs a heartbeat or programs accumulate forever.
            self._scheduler_stop = False
            self._scheduler_task = asyncio.create_task(self._lease_loop())
            logger.info(f"Started lease GC loop (interval={self._scheduler_interval}s)")

    async def stop(self):
        """Stop the router."""
        self._scheduler_stop = True
        self._wake_reservation_gate_waiters()
        # Stop the weight sync watchdog if running
        if self._weight_sync_watchdog is not None:
            self._weight_sync_watchdog.cancel()
            try:
                await self._weight_sync_watchdog
            except asyncio.CancelledError:
                pass
            self._weight_sync_watchdog = None

        # Stop the scheduler and maintenance tasks
        for attr in ("_scheduler_task", "_maintenance_task"):
            task = getattr(self, attr)
            if task:
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
                setattr(self, attr, None)
        logger.info("Stopped scheduler loops")
        
        # Stop metrics monitoring on each backend
        for backend in self.backends.values():
            await backend.stop_monitoring()
        
        await self.client.aclose()
        logger.info("Router stopped")

    # -------------------------------------------------------------------------
    # Weight Sync Coordination
    # -------------------------------------------------------------------------

    @property
    def weight_sync_active(self) -> bool:
        return self._weight_sync_active

    async def begin_weight_sync(self, timeout: float = 300.0) -> None:
        """Enter weight sync mode.

        Effects:
        1. Sets weight_sync_active flag
        2. Clears _weight_sync_event so new data-plane requests block
        3. Scheduler loop will skip ticks while flag is set
        4. Starts a watchdog timer that auto-exits after ``timeout`` seconds

        Idempotent: a second begin_weight_sync call while already active logs
        a warning and returns without resetting the watchdog.
        """
        if self._weight_sync_active:
            # Debug, not warning: re-POSTing /weight_sync/begin is the
            # documented way to poll requests_in_flight down to zero.
            logger.debug("begin_weight_sync called while already in weight sync mode")
            return
        self._weight_sync_active = True
        self._weight_sync_event.clear()
        self._weight_sync_watchdog = asyncio.create_task(self._weight_sync_timeout(timeout))
        logger.info("Weight sync mode ENTERED - holding new requests, suspending scheduler")

    async def end_weight_sync(self) -> None:
        """Exit weight sync mode and release any held requests.

        Idempotent: end_weight_sync called while not active logs a warning
        and returns.
        """
        if not self._weight_sync_active:
            logger.warning("end_weight_sync called while not in weight sync mode")
            return
        if self._weight_sync_watchdog is not None:
            self._weight_sync_watchdog.cancel()
            try:
                await self._weight_sync_watchdog
            except asyncio.CancelledError:
                pass
            self._weight_sync_watchdog = None
        self._weight_sync_active = False
        self._weight_sync_event.set()
        # A kick consumed during the sync was skipped, not honored — the loop
        # clears the wake flag before checking _weight_sync_active. Re-issue
        # it so queued work is not stranded until the next periodic tick.
        self.kick_scheduler()
        logger.info("Weight sync mode EXITED - releasing held requests, resuming scheduler")

    async def _await_weight_sync_barrier(self) -> None:
        """Block until no weight sync is active — across sync generations.

        A while-loop, deliberately not a one-shot wait: Event.set() makes a
        pending wait() complete irrevocably, so a waiter woken by sync A's
        exit would sail straight through sync B if B begins before the
        waiter runs (end-A/begin-B back to back). Re-checking after every
        wake holds the barrier through any number of generations. Used at
        both barrier points: request entry and post-resume.
        """
        while not self._weight_sync_event.is_set():
            await self._weight_sync_event.wait()

    async def _weight_sync_timeout(self, timeout: float) -> None:
        """Watchdog: auto-exit weight sync mode if end_weight_sync is never called."""
        try:
            await asyncio.sleep(timeout)
        except asyncio.CancelledError:
            return
        if self._weight_sync_active:
            logger.error(
                "Weight sync watchdog fired after %.0fs - auto-exiting weight sync mode to unblock requests",
                timeout,
            )
            self._weight_sync_active = False
            self._weight_sync_event.set()
            self._weight_sync_watchdog = None
            self.kick_scheduler()  # honor any kick skipped during the sync

    # -------------------------------------------------------------------------
    # Backend Selection
    # -------------------------------------------------------------------------

    def get_backend(self, url: str) -> Optional[BackendState]:
        """Get a backend by URL."""
        return self.backends.get(url)

    def get_default_backend(self) -> BackendState:
        """Get the first backend (for simple single-backend usage)."""
        return next(iter(self.backends.values()))

    def select_backend_for_new_program_default(self) -> BackendState:
        """Select the least loaded backend for a new program."""
        # Count programs per backend
        #### TODO change backend assign logistics
        backend_load: Dict[str, int] = {url: 0 for url in self.backends}
        for state in self.programs.values():
            if state.backend_url in backend_load:
                backend_load[state.backend_url] += 1
        
        # Find the backend with least programs (only consider healthy ones)
        min_load = float('inf')
        best_backend = None
        for url, load in backend_load.items():
            backend = self.backends[url]
            if backend.healthy and load < min_load:
                min_load = load
                best_backend = backend
        
        # Fallback to first backend if all unhealthy
        return best_backend or self.get_default_backend()

    def _clear_capacity_reservation(
        self, expected: Optional[CapacityReservation] = None,
    ) -> None:
        """Clear the current reservation if it is still ``expected``."""
        reservation = self._capacity_reservation
        if reservation is None:
            return
        if expected is not None and reservation is not expected:
            return
        self._capacity_reservation = None
        self._wake_reservation_gate_waiters()
        logger.info(
            "Cleared capacity reservation for program %s on %s",
            reservation.program_id,
            reservation.backend_url,
        )

    def _wake_reservation_gate_waiters(
        self, state: Optional[Program] = None,
    ) -> None:
        """Wake refill-gated requests to re-evaluate live state."""
        for waiter in self._reservation_gate_waiters.values():
            if state is None or waiter.state is state:
                waiter.event.set()

    def _handoff_cancelled_waiter_to_reserved_siblings(
        self, state: Program,
    ) -> None:
        """Leave a safe drain boundary when a handoff waiter disconnects.

        The caller is the last ordinary capacity waiter, but a newer sibling
        is still held by the reservation refill gate.  Releasing the Program
        would kill that live sibling; leaving it REASONING with no in-flight
        request would make it permanently undrainable.  Model the resident KV
        as idle ACTING state and let the reservation move it normally.  The
        gated sibling's original ready timestamp is preserved separately.
        """
        if state.in_flight != 0 or state.reservation_waiters == 0:
            return
        state.status = ProgramStatus.ACTING
        state.reasoning_since = None
        state.acting_since = time.time()
        self.kick_scheduler()

    async def _wait_while_capacity_reserved(
        self,
        program_id: str,
        state: Program,
        ready_since: float,
    ) -> bool:
        """Hold a resident sibling without extending an aged drain.

        This counter is deliberately separate from the ordinary capacity
        waiter count: when the last existing backend request finishes, the
        program must become ACTING so the reservation may safely demote it.
        The original arrival timestamp is passed to the normal paused queue
        if that demotion occurs before the reservation clears.
        """
        key = object()
        waiter = ReservationGateWaiter(
            key=key, state=state, ready_since=ready_since)
        self._reservation_gate_waiters[key] = waiter
        state.reservation_waiters += 1
        try:
            while True:
                if self._scheduler_stop:
                    return False
                if self.programs.get(program_id) is not state:
                    return False
                reservation = self._active_capacity_reservation()
                if (reservation is None
                        or reservation.state is state
                        or state.state == ProgramState.PAUSED
                        or (state.backend_url is not None
                            and reservation.backend_url
                            != state.backend_url)):
                    state.reasoning_since = time.time()
                    state.last_activity = state.reasoning_since
                    return True
                waiter.event.clear()
                await waiter.event.wait()
                # A weight sync may begin while this request is held. The
                # reservation changing is not permission to enter mid-sync.
                if not self._weight_sync_event.is_set():
                    await self._await_weight_sync_barrier()
        except asyncio.CancelledError:
            if (self.programs.get(program_id) is state
                    and state.in_flight == 0
                    and state.waiters == 0
                    and state.reservation_waiters == 1):
                await self.release_program(
                    program_id, expected_state=state)
            raise
        finally:
            self._reservation_gate_waiters.pop(key, None)
            state.reservation_waiters = max(
                0, state.reservation_waiters - 1)
            self._unmark_request_ready(program_id, key)
            if (self.ready_output_reserve_tokens > 0
                    and self.programs.get(program_id) is state):
                # Dropping this waiter's R can make another queued request fit
                # immediately. Do not strand it until the maintenance tick.
                self.kick_scheduler()

    async def _wait_for_output_headroom(
        self,
        program_id: str,
        state: Program,
        ready_since: float,
    ) -> bool:
        """Hold one sibling until its token headroom is genuinely available.

        The waiter is included in ``reservation_waiters`` before testing
        capacity, so the backend ledger already contains the exact headroom
        that this request will retain after the waiter becomes in flight.
        It remains outside ordinary ``waiters`` so a finishing sibling may
        turn the program ACTING and let the scheduler demote it safely.
        """
        key = object()
        waiter = ReservationGateWaiter(
            key=key, state=state, ready_since=ready_since)
        self._reservation_gate_waiters[key] = waiter
        state.reservation_waiters += 1
        # Reconcile the newly represented demand, without waking this waiter
        # before it has even reached its wait below.
        self._scheduler_wake.set()
        try:
            while True:
                if self._scheduler_stop:
                    return False
                if self.programs.get(program_id) is not state:
                    return False
                if state.state == ProgramState.PAUSED:
                    return True
                backend = self.backends.get(state.backend_url)
                if backend is None:
                    return False
                # This waiter is already part of request_headroom_tokens(),
                # so non-negative capacity is the commit condition.  If the
                # last sibling finished while we waited, the shared state is
                # temporarily ACTING and TA decay makes its own context look
                # cheap.  Price the pending handoff at its prospective full
                # REASONING weight before admitting it; otherwise the phase
                # flip below can create an immediate, unrecoverable overflow.
                now = time.time()
                capacity = self._resume_capacity(backend, now)
                if state.status == ProgramStatus.ACTING:
                    capacity -= math.ceil(max(
                        0.0,
                        state.total_tokens
                        - backend.counted_resume_weight(state, now),
                    ))
                if capacity >= 0:
                    # The last in-flight sibling may have completed while
                    # this request was held, temporarily moving the shared
                    # Program to ACTING so it could be demoted safely.  The
                    # admitted waiter is backend-bound again: restore the
                    # non-decaying phase before its in-flight commit.
                    state.status = ProgramStatus.REASONING
                    state.acting_since = None
                    state.reasoning_since = time.time()
                    state.last_activity = state.reasoning_since
                    return True
                if state.in_flight == 0 and state.waiters == 0:
                    if self._pause_program(program_id, state):
                        return True
                waiter.event.clear()
                await waiter.event.wait()
                if not self._weight_sync_event.is_set():
                    await self._await_weight_sync_barrier()
        except asyncio.CancelledError:
            if (self.programs.get(program_id) is state
                    and state.in_flight == 0
                    and state.waiters == 0
                    and state.reservation_waiters == 1):
                await self.release_program(
                    program_id, expected_state=state)
            raise
        finally:
            self._reservation_gate_waiters.pop(key, None)
            state.reservation_waiters = max(
                0, state.reservation_waiters - 1)
            self._unmark_request_ready(program_id, key)
            if (self.ready_output_reserve_tokens > 0
                    and self.programs.get(program_id) is state):
                # Dropping this waiter's R can make another queued request fit
                # immediately. Do not strand it until the maintenance tick.
                self.kick_scheduler()

    def _active_capacity_reservation(
        self,
    ) -> Optional[CapacityReservation]:
        """Return the live reservation, clearing stale ownership safely."""
        reservation = self._capacity_reservation
        if reservation is None:
            return None
        state = self.programs.get(reservation.program_id)
        backend = self.backends.get(reservation.backend_url)
        if (state is not reservation.state
                or state.state == ProgramState.TERMINATED
                or backend is None or not backend.healthy
                or backend.cache_config is None):
            self._clear_capacity_reservation(reservation)
            return None

        if state.state == ProgramState.PAUSED:
            info = self.global_waiting_queue.get(reservation.program_id)
            if info is None or info.ready_since is None:
                self._clear_capacity_reservation(reservation)
                return None
            # The oldest sibling may have disconnected. A fresh surviving
            # waiter must earn the threshold itself rather than inheriting the
            # cancelled request's drain reservation.
            if not self._reservation_wait_reached(info):
                self._clear_capacity_reservation(reservation)
                return None
            reservation.ready_since = info.ready_since
            reservation.required_tokens = self._request_requirement(state)
        elif state.waiters == 0 and state.in_flight == 0:
            # The owner is no longer in either admission stage.
            self._clear_capacity_reservation(reservation)
            return None
        # A sibling can raise the queued program's token estimate after the
        # reservation was created. Revalidate the refreshed requirement before
        # draining anything; otherwise one oversized request evicts every safe
        # ACTING resident and only fails on the following scheduler pass.
        if (reservation.required_tokens
                > backend.cache_config.total_tokens_capacity):
            self._clear_capacity_reservation(reservation)
            return None
        return reservation

    @staticmethod
    def _nondecayed_reclaim(
        backend: BackendState, state: Program,
    ) -> int:
        """Conservative capacity freed by unregistering ``state``.

        ``remaining_capacity`` is the non-decayed scheduler ledger, not
        necessarily raw KV tokens: ACTING state is weighted by
        ``acting_token_weight``.  A raw-token reclaim estimate therefore
        overstates what demotion frees when that weight is below one.  Floor
        the per-program contribution to remain conservative around the
        aggregate integer rounding in ``BackendState.active_program_tokens``.
        """
        from ..backend.state import BUFFER_PER_PROGRAM

        token_weight = (
            state.total_tokens * backend.tool_coefficient
            if state.status == ProgramStatus.ACTING
            else state.total_tokens
        )
        return int(token_weight) + BUFFER_PER_PROGRAM

    @staticmethod
    def _pending_request_count(state: Program) -> int:
        """Requests whose backend handoff a placement must reserve."""
        return max(
            1,
            state.in_flight + state.waiters + state.reservation_waiters,
        )

    def _sync_request_token_total(self, state: Program) -> None:
        """Publish live branches plus the largest completed branch.

        Live primary/subagent prompts are additive.  Completed turns are not:
        a long-running overlap chain can finish many sequential turns while
        another branch remains live, and summing every historical completion
        would make the modeled footprint grow without bound.  Retaining the
        largest completed branch preserves the idle context conservatively
        without charging the same conversation once per historical turn.
        """
        state.total_tokens = (
            state.completed_branch_tokens + sum(state.request_tokens.values())
        )
        info = self.global_waiting_queue.get(state.program_id)
        if (info is not None
                and self.programs.get(state.program_id) is state):
            info.total_tokens = state.total_tokens

    def _record_request_prompt(
        self,
        state: Program,
        request_key: object,
        estimated_tokens: int,
        context_len: int,
    ) -> None:
        """Reserve one exact live prompt in output-headroom safety mode."""
        live = state.in_flight + state.waiters + state.reservation_waiters
        if (live == 0
                or (state.in_flight == 0
                    and not state.request_tokens
                    and state.completed_branch_tokens == 0)):
            # First request after the previous overlap group drained: its full
            # prompt supersedes the old single-program context estimate. The
            # second form covers multiple arrivals held at weight sync: their
            # waiter counters exist before any prompt is recorded, so they do
            # not make the old ACTING context a third live branch.
            state.request_tokens.clear()
            state.request_context_lens.clear()
            state.completed_branch_tokens = 0
        elif not state.request_tokens and state.completed_branch_tokens == 0:
            # Direct tests/embedders may have created an already-live Program
            # without a request key. Preserve that existing branch as a
            # conservative completed/base contribution.
            state.completed_branch_tokens = state.total_tokens
        state.request_tokens[request_key] = estimated_tokens
        state.request_context_lens[request_key] = context_len
        self._sync_request_token_total(state)

    def _drop_request_prompt(
        self, state: Program, request_key: Optional[object],
    ) -> None:
        """Undo one request that left before reaching/finalizing at backend."""
        if request_key is None or request_key not in state.request_tokens:
            return
        state.request_tokens.pop(request_key, None)
        state.request_context_lens.pop(request_key, None)
        if state.request_tokens or state.completed_branch_tokens:
            self._sync_request_token_total(state)
        self.kick_scheduler()

    def _complete_request_prompt(
        self,
        state: Program,
        request_key: Optional[object],
        total_tokens: int,
    ) -> Optional[int]:
        """Fold one request's exact usage without losing live siblings."""
        if request_key is None or request_key not in state.request_tokens:
            return None
        context_len = state.request_context_lens.pop(request_key, None)
        state.request_tokens.pop(request_key, None)
        state.completed_branch_tokens = max(
            state.completed_branch_tokens, max(0, total_tokens))
        if (state.in_flight > 0 or state.waiters > 0
                or state.reservation_waiters > 0):
            self._sync_request_token_total(state)
        else:
            # All requests in this overlap group have reached a completion
            # boundary. Keep its largest authoritative branch during tool
            # time; the next sequential arrival starts a fresh group.
            state.total_tokens = state.completed_branch_tokens
            state.completed_branch_tokens = 0
            state.request_tokens.clear()
            state.request_context_lens.clear()
            state.branch_peak_tokens = 0
        return context_len

    def _request_requirement(self, state: Program) -> int:
        """Non-decayed tokens needed to place all live/pending siblings."""
        from ..backend.state import BUFFER_PER_PROGRAM

        return (
            state.total_tokens
            + BUFFER_PER_PROGRAM
            + self.ready_output_reserve_tokens
            * self._pending_request_count(state)
        )

    def _estimated_request_requirement(self, estimated_tokens: int) -> int:
        from ..backend.state import BUFFER_PER_PROGRAM

        return (estimated_tokens + BUFFER_PER_PROGRAM
                + self.ready_output_reserve_tokens)

    def _reservation_blocks_backend(
        self, backend_url: str, state: Optional[Program] = None,
    ) -> bool:
        reservation = self._active_capacity_reservation()
        return bool(
            reservation is not None
            and reservation.backend_url == backend_url
            and reservation.state is not state
        )

    # -------------------------------------------------------------------------
    # Program State Management
    # -------------------------------------------------------------------------

    @staticmethod
    def _estimate_system_prompt_tokens(payload: Dict[str, Any]) -> int:
        """Estimate system prompt tokens from the first request payload."""
        messages = payload.get("messages")
        if not isinstance(messages, list):
            return 0
        
        parts: List[str] = []
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "system":
                continue
            content = msg.get("content")
            if isinstance(content, str):
                parts.append(content)
            elif isinstance(content, list):
                for item in content:
                    if not isinstance(item, dict):
                        continue
                    text = item.get("text") or item.get("input_text")
                    if isinstance(text, str):
                        parts.append(text)
        
        if not parts:
            return 0
        
        text = "\n".join(parts)
        return max(0, len(text) // 5)

    def get_or_create_program(self, program_id: str) -> Program:
        """Get existing program or create new one.
        
        Only creates the program and estimates token count.
        Backend assignment is deferred to update_program_before_request.
        
        Args:
            program_id: Unique identifier for the program
            payload: Request payload, used to estimate token count for new programs
        """
        if program_id not in self.programs:
            profile = ProfileState(program_id=program_id) if self.profile_enabled else None
            state = Program(
                program_id=program_id,
                backend_url=None,
                status=ProgramStatus.REASONING,  # Request arrived, program is reasoning
                state=ProgramState.ACTIVE,
                profile=profile,
            )
            # Token estimation is done in update_program_before_request
            self.programs[program_id] = state
            logger.debug(f"Created program {program_id}")
        
        return self.programs[program_id]
    
    @staticmethod
    def _placement_domain(info: PausedInfo) -> Optional[List[str]]:
        """The backend URLs a queued entry may ever be placed on.

        The single feasibility predicate shared by scheduled placement
        (_greedy_resume) and fast admission (_select_backend_for_new_program)
        — they must agree, or the fast path blocks arrivals that the tick
        would happily place. A CPU-tier entry lives only on its origin (MORI
        §4.3.1 affinity: its DRAM copy is useless elsewhere); waiting-tier
        and new entries place most-free anywhere (None = every backend).
        """
        if info.tier == "cpu" and info.origin_backend:
            return [info.origin_backend]
        return None

    def _select_backend_for_new_program(self, estimated_tokens: int = 0) -> Optional[str]:
        """Select a backend for a new program (TR mode only).

        This function is only called when scheduling_enabled=True.

        Args:
            estimated_tokens: Estimated token count for the new program

        Returns:
            backend_url if can assign directly (queue empty + has capacity)
            None if should wait in queue
        """
        # Fairness gate: only request-ready queued programs block direct
        # admission. Parked ACTING entries (no pending request) can sit in
        # the pool indefinitely and must not tax every new arrival a
        # scheduler tick when capacity is free. The claim is per backend,
        # via the same placement domain the scheduler uses: a CPU-tier
        # entry may legitimately stay queued for many ticks behind its full
        # origin, and it claims only that backend — it must not delay
        # unrelated new work onto other replicas (work conservation). A
        # waiting-tier or new ready entry places most-free, so admitting a
        # new program anywhere could jump ahead of it: it claims them all.
        claimed: set = set()
        for pid, info in self.global_waiting_queue.items():
            waiting = self.programs.get(pid)
            if waiting is None or waiting.status != ProgramStatus.REASONING:
                continue
            domain = self._placement_domain(info)
            if domain is None:
                return None  # ready work that could take any backend is ahead
            claimed.update(domain)

        # Find backend with least active tokens that has capacity for this program
        best_backend = None
        min_tokens = float('inf')
        required_capacity = self._estimated_request_requirement(
            estimated_tokens)

        for backend in self.backends.values():
            if not backend.healthy:
                continue
            if self._reservation_blocks_backend(backend.url):
                continue
            if backend.url in claimed:
                continue  # a queued CPU-tier program has priority here
            if backend.remaining_capacity() < required_capacity:
                continue  # Not enough capacity for this program
            if backend.active_program_tokens < min_tokens:
                min_tokens = backend.active_program_tokens
                best_backend = backend

        return best_backend.url if best_backend else None

    def get_backend_for_program(
        self, program_id: str, state: Optional[Program] = None,
    ) -> BackendState:
        """Get the backend assigned to a program.

        state: the caller's own Program object, authoritative over the id
        lookup. The data plane must pass it: if the program was released
        (or released and recreated) between admission and this call, the
        registry no longer holds the caller's object — resolving by id
        then silently picked the DEFAULT backend while the released
        request's retired reservation sat on the backend admission
        actually assigned, over-admitting one replica and holding
        fictional capacity on another. Every admission path assigns
        state.backend_url before returning True, and release does not
        clear it, so the orphan still names the reserved backend.
        """
        if state is None:
            state = self.programs.get(program_id)
        if state and state.backend_url in self.backends:
            return self.backends[state.backend_url]
        return self.get_default_backend()

    async def admit_request(
        self, program_id: str, state: Program, payload: Dict[str, Any],
        *, ready_since: Optional[float] = None,
        request_key: Optional[object] = None,
    ) -> bool:
        """Admission plus the in-flight commit, atomically.

        The data-plane entry point (app layer). The counters MUST move in
        the same event-loop slice as the admission decision: everything
        after update_program_before_request's last await (barrier wait,
        resume wait) is synchronous, and awaiting a bare coroutine resumes
        the caller without yielding — so no /weight_sync/begin or
        /programs/release handler can run between the final barrier check
        and the count. Counting in the app layer instead left a
        one-iteration window (its disconnect-watcher teardown) in which
        begin_weight_sync reported quiescence for a request that then
        reached the backend, and release_program deleted a program with no
        retired reservation for its already-admitted request.
        """
        if self.programs.get(program_id) is not state:
            # The route resolved its Program object synchronously, but this
            # task first runs one event-loop turn later — a release (or
            # lease GC) landing in that turn terminated the object the
            # caller holds. Admitting the orphan would resurrect it into
            # live accounting: registered on a backend as a permanent ghost
            # reservation (new program), or proxied with no reservation
            # anywhere (existing program, already unregistered). Refuse;
            # the client's retry recreates the program cleanly. Checked
            # HERE, synchronously at task entry: the in-wait identity
            # checks below only cover releases that land during a wait.
            return False
        if ready_since is None:
            ready_since = time.monotonic()
        committed = False
        try:
            ok = await self.update_program_before_request(
                program_id, state, payload, ready_since=ready_since,
                request_key=request_key)
            if not ok:
                return False
            # Always counted (the idle lease, concurrent-arrival accounting,
            # and the ACTING-transition barrier rely on it). The router-global
            # counter moves in lockstep but outlives program deletion (release
            # while in flight) — the quiescence poll reads it.
            state.in_flight += 1
            self.requests_in_flight += 1
            committed = True
            if self.ready_output_reserve_tokens > 0:
                backend = self.backends.get(state.backend_url)
                if backend is not None and backend.remaining_capacity() < 0:
                    # Acting decay may intentionally admit into raw occupancy
                    # that can be reclaimed from safe ACTING residents. Repair
                    # that overflow immediately instead of waiting up to one
                    # maintenance interval.
                    self.kick_scheduler()
            reservation = self._capacity_reservation
            if reservation is not None and reservation.state is state:
                # The owner now has both KV placement and actual backend
                # service. Reopen its target for normal admissions.
                self._clear_capacity_reservation(reservation)
                self.kick_scheduler()
            return True
        finally:
            if not committed and self.ready_output_reserve_tokens > 0:
                self._drop_request_prompt(state, request_key)

    async def update_program_before_request(
        self, program_id: str, state: Program, payload: Dict[str, Any],
        *, ready_since: Optional[float] = None,
        request_key: Optional[object] = None,
    ) -> bool:
        """Update program state before sending request to vLLM.
        
        If scheduling_enabled=False (default mode): pure proxy, no capacity checks.
        If scheduling_enabled=True (tr mode): wait for scheduler to resume if PAUSED.
        
        Returns: True if can proceed
        """
        # Capture arrival BEFORE any barrier wait: the previous step's tool
        # call factually ends when its next request arrives, and from that
        # moment the program is REASONING (request pending). Closing the
        # acting interval only after the barrier recorded the whole
        # weight-sync hold as tool time — a 2s barrier measured ι
        # 0.018 → 0.876 live, leaving the program falsely "idle" for
        # several MORI windows — and the still-ACTING program was a legal
        # pause/swap victim while its own request waited at the barrier.
        arrival = time.time()
        ready_arrival = (time.monotonic()
                         if ready_since is None else ready_since)
        # A paused return may first be held by weight sync. That hold is
        # denied service, not tool time, so register this waiter before the
        # barrier and remove exactly its timestamp when the hold ends. New
        # programs have no queue entry yet; their eventual entry is seeded
        # with the same arrival timestamp below.
        barrier_waiter_key = None
        if (state.waiting_event is not None
                and not self._weight_sync_event.is_set()):
            barrier_waiter_key = self._mark_request_ready(
                program_id, ready_arrival)
        if (state.status == ProgramStatus.ACTING and state.acting_since is not None
                and state.step_windows):
            state.step_windows[-1][1] = arrival - state.acting_since
        state.status = ProgramStatus.REASONING
        state.acting_since = None
        state.last_activity = arrival

        # Block if weight sync is in progress - new data-plane requests wait here
        if not self._weight_sync_event.is_set():
            logger.debug(f"Program {program_id} waiting for weight sync to complete")
            # A request parked at the barrier IS liveness: count it as a
            # waiter (the idle lease exempts waiters, and a pending sibling
            # request must keep the program REASONING) — otherwise a program
            # idle since before the sync began looks lease-expired while an
            # active client's request is held here, and gets collected out
            # from under it (503).
            state.waiters += 1
            try:
                await self._await_weight_sync_barrier()
            except asyncio.CancelledError:
                # The client disconnected while parked. Arrival already
                # flipped the program REASONING — full, non-decaying
                # capacity weight — and no request was ever proxied, so no
                # finalization path will ever run for this coroutine:
                # abandoning the program here leaks its reservation until
                # the idle lease (forever, with the lease disabled). Mirror
                # _wait_for_resume_or_release: the last waiter with no
                # in-flight sibling releases the program (a returning
                # client recreates it at the cost of one re-prefill); with
                # live siblings, their own finalization restores the phase.
                # waiters still includes this coroutine (the finally below
                # decrements after this block): 1 means we are the last.
                if state.waiters == 1 and state.in_flight == 0:
                    if state.reservation_waiters > 0:
                        self._handoff_cancelled_waiter_to_reserved_siblings(
                            state)
                    else:
                        logger.info(
                            f"Client for program {program_id} disconnected at "
                            f"weight-sync barrier; releasing")
                        # expected_state: if the id was released and
                        # RECREATED while this waiter was parked, releasing
                        # by name would delete the new program out from under
                        # its client.
                        await self.release_program(
                            program_id, expected_state=state)
                raise
            finally:
                state.waiters -= 1
                self._unmark_request_ready(
                    program_id, barrier_waiter_key)
            if self.programs.get(program_id) is not state:
                # Released while held (explicit /programs/release).
                # Proceeding would resurrect the terminated object into
                # backend accounting; refuse and let the client retry.
                return False

        # Reasoning starts when the request actually proceeds: barrier time
        # counts toward neither side of the idleness signal. (Re-set again
        # after any pause wait below, for the same reason.)
        state.reasoning_since = time.time()
        state.last_activity = state.reasoning_since
        state.step_count += 1
        is_new_program = state.step_count == 1
        
        # Update context_len and estimate total_tokens using char_to_token_ratio
        state.context_len = len(json.dumps(payload, ensure_ascii=False))
        estimated_tokens = int(state.context_len / self.char_to_token_ratio)
        if (self.ready_output_reserve_tokens > 0
                and request_key is not None):
            self._record_request_prompt(
                state, request_key, estimated_tokens, state.context_len)
        elif (state.in_flight > 0 or state.waiters > 0
              or state.reservation_waiters > 0):
            # Historical opt-out behavior: a small sibling may not shrink the
            # shared reservation, but independent branch suffixes are not
            # summed unless request-scoped safety accounting is enabled.
            state.total_tokens = max(state.total_tokens, estimated_tokens)
        else:
            state.total_tokens = estimated_tokens
        
        # ---------------------------------------------------------------------
        # Default mode: pure proxy, no scheduling
        # ---------------------------------------------------------------------
        if not self.scheduling_enabled:
            backend = self.backends.get(state.backend_url)
            if not backend:
                # Assign to least loaded backend
                backend = self.select_backend_for_new_program_default()
                state.backend_url = backend.url
            
            if is_new_program:
                backend.register_program(program_id, state)
            # Status change is enough - token stats are computed from program status
            state.status = ProgramStatus.REASONING
            state.acting_since = None
            return True
        
        # ---------------------------------------------------------------------
        # TR mode: scheduler-based capacity management
        # ---------------------------------------------------------------------
        # Step 1: Handle PAUSED programs (wait for resume)
        # Note: waiting_event is created in _pause_program and cleared in _resume_program.
        # If waiting_event is not None, the program is still PAUSED and we must wait.
        # Set status to REASONING before waiting so the scheduler sees the correct
        # priority: REASONING programs (pending request) > ACTING programs (idle).
        if state.waiting_event is not None:
            state.status = ProgramStatus.REASONING
            state.acting_since = None
            await self._wait_for_resume_or_release(
                program_id, state, ready_since=ready_arrival)
            if self.programs.get(program_id) is not state:
                # Released while queued (explicit /programs/release): the
                # release set the shared waiting_event, waking us into a
                # torn-down program. Refuse rather than proxying outside
                # scheduler accounting; a retry recreates the program.
                return False
            # _resume_program already made the scheduler's admission decision
            # and registered this state on its chosen backend.  Honor that
            # handoff directly.  A lower-ranked reservation can be created
            # later in the same synchronous scheduler pass, before this
            # waiter gets an event-loop turn; re-running Step 3 here would let
            # that later reservation revoke the higher-ranked admission and
            # pause it again.  Capacity already includes this registration,
            # so the later reservation will drain around it normally.
            return True
        
        # Step 2: Handle new programs (assign backend or queue)
        if is_new_program and state.backend_url is None:
            backend_url = self._select_backend_for_new_program(state.total_tokens)
            if backend_url:
                # Direct assignment: register program with backend
                state.backend_url = backend_url
                backend = self.backends[backend_url]
                backend.register_program(program_id, state)
                logger.debug(f"Assigned new program {program_id} to {backend_url}")
                state.status = ProgramStatus.REASONING
                state.acting_since = None
                return True
            else:
                # Queue and wait — set REASONING before waiting for priority
                state.status = ProgramStatus.REASONING
                state.acting_since = None
                state.waiting_event = asyncio.Event()
                state.state = ProgramState.PAUSED
                self._add_to_global_waiting_queue_sync(program_id, state, backend=None)
                logger.debug(f"Queued new program {program_id} (tokens={state.total_tokens})")
                await self._wait_for_resume_or_release(
                    program_id, state, ready_since=ready_arrival)
                if self.programs.get(program_id) is not state:
                    # Released while queued: refuse instead of proxying
                    # outside scheduler accounting (see Step 1).
                    return False
                # After resume: program registered with backend by _resume_program
                return True
        
        # Step 3: Normal case - existing ACTIVE program with backend
        backend = self.backends.get(state.backend_url)
        if not backend:
            logger.error(f"Program {program_id} has no valid backend")
            return False

        # An aged request may be draining this backend. Every later returner,
        # including a sibling of an in-flight request, must respect that
        # reservation or fan-out can refill the target forever. With no live
        # sibling we can move the resident straight back to the capacity
        # queue. With a live sibling, hold this arrival separately; once the
        # sibling completes the state becomes ACTING and may be drained, while
        # this request retains its original ready timestamp.
        while self._reservation_blocks_backend(backend.url, state):
            if state.in_flight == 0 and state.waiters == 0:
                if self._pause_program(program_id, state):
                    state.status = ProgramStatus.REASONING
                    state.acting_since = None
                    await self._wait_for_resume_or_release(
                        program_id, state, ready_since=ready_arrival)
                    if self.programs.get(program_id) is not state:
                        return False
                    return True

            if not await self._wait_while_capacity_reserved(
                    program_id, state, ready_arrival):
                return False
            if self.programs.get(program_id) is not state:
                return False
            if state.state == ProgramState.PAUSED:
                state.status = ProgramStatus.REASONING
                state.acting_since = None
                await self._wait_for_resume_or_release(
                    program_id, state, ready_since=ready_arrival)
                if self.programs.get(program_id) is not state:
                    return False
                return True
            backend = self.backends.get(state.backend_url)
            if backend is None:
                return False

        if self.ready_output_reserve_tokens > 0:
            # update_program_before_request has already made this program
            # REASONING, so the first request's R is already in the backend
            # ledger. Only a concurrent sibling adds another R at commit.
            current_headroom = backend.request_headroom_tokens(state)
            live_requests = (
                state.in_flight
                + state.waiters
                + state.reservation_waiters
            )
            committed_headroom = (
                self.ready_output_reserve_tokens
                * max(1, live_requests + 1)
            )
            incremental_headroom = max(
                0, committed_headroom - current_headroom)
            if (self._resume_capacity(backend, time.time())
                    < incremental_headroom):
                if (state.in_flight == 0 and state.waiters == 0
                        and state.reservation_waiters == 0):
                    if not self._pause_program(program_id, state):
                        return False
                else:
                    if not await self._wait_for_output_headroom(
                            program_id, state, ready_arrival):
                        return False
                if self.programs.get(program_id) is not state:
                    return False
                if state.state == ProgramState.PAUSED:
                    state.status = ProgramStatus.REASONING
                    state.acting_since = None
                    await self._wait_for_resume_or_release(
                        program_id, state, ready_since=ready_arrival)
                    if self.programs.get(program_id) is not state:
                        return False
                # Placement/headroom was granted with this request represented
                # as a waiter. admit_request increments in_flight in the same
                # event-loop slice, preserving the reservation atomically.
                return True
        
        state.status = ProgramStatus.REASONING
        state.acting_since = None
        return True

    def update_program_after_request(
        self, program_id: str, state: Program, total_tokens: int, prompt_tokens: int = 0,
        cached_tokens: Optional[int] = None,
        request_key: Optional[object] = None,
    ) -> None:
        """Update program state after receiving response from vLLM.

        Transitions to ACTING (off GPU, executing tool).
        Updates token counts. If marked for pause, pause immediately.
        Also updates the global char_to_token_ratio for future token estimation.

        Args:
            program_id: The program ID
            state: The program state
            total_tokens: Total tokens from vLLM response (prompt + completion)
            prompt_tokens: Prompt/prefill tokens from vLLM response
            cached_tokens: Prefix-cache hits reported for this request's prompt
        """
        if self.programs.get(program_id) is not state:
            # The program was released (or replaced) while this request was
            # in flight; the orphan object must not touch live accounting.
            # If the release left a retired capacity reservation, drop it
            # once the last in-flight request has finalized (the app layer
            # decrements in_flight before calling here).
            self._finalize_retired_reservation(state)
            return

        if (self.ready_output_reserve_tokens > 0
                and request_key is not None
                and request_key not in state.request_tokens):
            # A keyed request owns exactly one accounting entry.  Its absence
            # means this finalizer already ran (or the admission was rolled
            # back); replaying it would corrupt a live sibling's aggregate.
            return

        state.last_activity = time.time()

        # Record first-request cache hits as a diagnostic (never a capacity
        # credit — see the Capacity Check rationale in backend/state.py).
        # Later steps are dominated by self-reuse of the program's own
        # context and never update this.
        if state.step_count == 1 and cached_tokens:
            state.shared_prefix_tokens = int(cached_tokens)

        # Update global char_to_token_ratio based on actual prefill
        # ratio = context_len / prompt_tokens (chars per token)
        request_context_len = (
            state.request_context_lens.get(request_key, state.context_len)
            if request_key is not None else state.context_len
        )
        if prompt_tokens > 0 and request_context_len > 0:
            current_ratio = request_context_len / prompt_tokens
            if not self._ratio_initialized:
                # First request: directly assign
                self.char_to_token_ratio = current_ratio
                self._ratio_initialized = True
                logger.debug(f"Initialized char_to_token_ratio={self.char_to_token_ratio:.2f}")
            else:
                # Subsequent requests: momentum update (0.2 new + 0.8 old)
                self.char_to_token_ratio = 0.2 * current_ratio + 0.8 * self.char_to_token_ratio
                logger.debug(f"Updated char_to_token_ratio={self.char_to_token_ratio:.2f} (sample={current_ratio:.2f})")
        
        # Update total_tokens - token stats are computed from program state.
        if (self.ready_output_reserve_tokens > 0
                and request_key is not None
                and request_key in state.request_tokens):
            self._complete_request_prompt(state, request_key, total_tokens)
        elif (state.in_flight > 0 or state.waiters > 0
              or state.reservation_waiters > 0):
            # Sibling requests are still live (decoding or queued): never
            # lower the reservation out from under them. Branches share a
            # prefix so totals are not additive; remember the largest actual
            # usage for the final, authoritative assignment below.
            state.branch_peak_tokens = max(state.branch_peak_tokens, total_tokens)
            state.total_tokens = max(state.total_tokens, total_tokens)
        else:
            # Last live request of this step: the backend-reported usage is
            # authoritative — it corrects the char-ratio estimate for the
            # whole tool gap — folded with the peak actual usage of any
            # concurrent branches that finished earlier.
            state.total_tokens = max(total_tokens, state.branch_peak_tokens)
            state.branch_peak_tokens = 0

        if state.waiters > 0 or state.in_flight > 0:
            # More requests are live: parallel requests (subagents / tool
            # fan-out sharing a program_id) keep the program REASONING until
            # the last one finishes. Unconditional — a premature ACTING flip
            # while a sibling is still decoding makes the program eligible
            # for decay and pause, freeing capacity whose KV is physically
            # live (first-response-wins was exactly that bug). A queued
            # sibling (waiters) set status REASONING before blocking, and
            # _greedy_resume only promotes request-ready programs — flipping
            # to ACTING here would strand it until the wait timeout.
            if self.ready_output_reserve_tokens > 0:
                # The app decrements in_flight before finalization. Finishing
                # one sibling therefore releases one R even though the shared
                # program remains REASONING; wake output-headroom waiters now
                # instead of making them wait for the maintenance tick.
                self.kick_scheduler()
            return

        # Record the completed reasoning interval for idleness tracking; its
        # acting half is filled in when the next request arrives.
        if state.reasoning_since is not None:
            state.step_windows.append([time.time() - state.reasoning_since, 0.0])
            state.reasoning_since = None

        # Transition to ACTING
        state.status = ProgramStatus.ACTING
        state.acting_since = time.time()

        # If marked for pause, pause now (while in ACTING state)
        if state.marked_for_pause:
            backend = self.backends.get(state.backend_url)
            if (self.ready_output_reserve_tokens > 0
                    and backend is not None
                    and backend.remaining_capacity() >= 0):
                # A burst of live-request headroom can require several
                # future pauses. Other requests may finish first and release
                # enough headroom before this victim reaches its boundary;
                # re-check rather than evicting useful KV for a stale pledge.
                self._clear_pause_mark(state, backend)
                logger.debug(
                    "Cancelled stale pause mark for program %s", program_id)
            else:
                self._clear_mark_and_pause(program_id, state)

        # A finished step can free capacity immediately — the authoritative
        # usage may correct the estimate downward, and a marked program just
        # paused — so let queued work try now instead of at the next tick.
        self.kick_scheduler()

    def _finalize_retired_reservation(self, state: Program) -> None:
        """Drop the retired capacity reservation left by a mid-flight release.

        Idempotent, and waits for the LAST in-flight request: the app layer
        decrements in_flight before finalizing through
        update_program_after_request, so in_flight == 0 here means the
        backend-side KV of the released program is actually gone.
        """
        if state.retired_backend is None or state.in_flight > 0:
            return
        backend = self.backends.get(state.retired_backend)
        state.retired_backend = None
        if backend is not None:
            backend.retired_tokens = max(0, backend.retired_tokens - state.retired_tokens)
            backend.retired_count = max(0, backend.retired_count - 1)
        state.retired_tokens = 0
        # The reservation was real counted capacity; freeing it may unblock
        # queued work right now, not at the next tick.
        self.kick_scheduler()

    async def rollback_abandoned_admission(
        self, program_id: str, state: Program,
        request_key: Optional[object] = None,
    ) -> None:
        """Undo an admission whose request never reached a backend.

        The disconnect/cancellation paths between admit_request and
        proxy_request land here (the app layer decrements the in-flight
        counters first). With no live sibling (in_flight, waiters), the
        program is RELEASED outright — however established it is.
        Finalizing it back to ACTING instead was unsound in both
        directions: admission overwrites total_tokens with the new
        request's char-ratio estimate, counting on the engine's
        authoritative usage to correct it at finalize — usage an abandoned
        request never produces — so a small next request shrank a
        1,000-token exact reservation to its ~13-token estimate while the
        engine still held the KV (over-admission against real retained
        memory); and a program promoted from the paused pool stayed
        counted as GPU-resident though its resumed request never
        re-prefilled anything (purely fictional occupancy). Release is
        conservative and self-correcting: a returning client recreates the
        program at the cost of one re-prefill (cheap under the engine's
        prefix cache), and capacity stays sound. With live siblings, their
        own finalization funnel owns the phase and the max()-folded totals
        (never lowered while a sibling is live).
        """
        if self.ready_output_reserve_tokens > 0:
            self._drop_request_prompt(state, request_key)
        if self.programs.get(program_id) is not state:
            # Released while abandoned: mirror the orphan finalization.
            self._finalize_retired_reservation(state)
            return
        if (state.in_flight == 0 and state.waiters == 0
                and state.reservation_waiters == 0):
            await self.release_program(program_id, expected_state=state)
            return
        if self.ready_output_reserve_tokens > 0:
            # A request that never reached the backend has no authoritative
            # usage to fold. Its exact prompt contribution was removed above;
            # preserve live siblings without copying the old aggregate into
            # branch_peak_tokens (which would make the abandoned prompt
            # permanent after the last real sibling finishes).
            state.last_activity = time.time()
            if state.in_flight > 0 or state.waiters > 0:
                state.status = ProgramStatus.REASONING
                state.acting_since = None
            elif state.reservation_waiters > 0:
                self._handoff_cancelled_waiter_to_reserved_siblings(state)
            self.kick_scheduler()
            return
        self.update_program_after_request(
            program_id, state, state.total_tokens, 0)

    def update_program_tokens_streaming(
        self, state: Program, delta_tokens: int,
        request_key: Optional[object] = None,
    ) -> None:
        """Update program tokens incrementally during streaming.
        
        Called periodically (e.g., every 20 tokens) during streaming to
        update the token counts in real-time. The program is in REASONING
        state during streaming.

        Args:
            state: The program state
            delta_tokens: Number of new tokens since last update
        """
        # Keep concurrent primary/subagent streams separate when request-scoped
        # safety accounting is enabled; otherwise retain the historical shared
        # counter. The aggregate remains conservative even when prefixes share.
        if (self.ready_output_reserve_tokens > 0
                and request_key in state.request_tokens):
            state.request_tokens[request_key] += delta_tokens
            self._sync_request_token_total(state)
        else:
            state.total_tokens += delta_tokens
        if state.retired_backend is not None:
            # Released mid-flight: the program is unregistered, so this growth
            # is invisible to the capacity sums unless the retired reservation
            # grows with the stream — a released request that keeps decoding
            # occupies real KV beyond its release-time snapshot (the original
            # fictional-capacity bug, in delta form). _finalize_retired_
            # reservation subtracts the grown total, so nothing is stranded.
            state.retired_tokens += delta_tokens
            retired_backend = self.backends.get(state.retired_backend)
            if retired_backend is not None:
                retired_backend.retired_tokens += delta_tokens
        # Streaming progress is the liveness heartbeat for long decodes, so the
        # idle lease never releases a program that is actively generating.
        state.last_activity = time.time()

    async def release_program(
        self, program_id: str, expected_state: Optional[Program] = None,
    ) -> bool:
        """Stop a program and release its resources.

        Removes tokens from tracking. Resume of waiting programs is handled by the scheduler.

        expected_state: internal cleanup paths (stale-waiter cancellation,
        lease GC) release on behalf of a state object they hold. If the id
        now names a DIFFERENT object — released and recreated while the
        caller was parked — releasing by name would delete the new, live
        program out from under its own client. Verified INSIDE the lock:
        a check before awaiting the lock would reopen the same window.

        The whole transition runs under pause_resume_lock with the state
        re-read inside it: a stale PAUSED snapshot taken before the lock
        could interleave with a scheduler pass resuming the same program —
        release would then delete router state but leave the resumed
        program registered on its backend, a permanent counted-capacity
        leak (and two concurrent releases could both pass the membership
        check, the loser dying on the missing key). Today no pass yields
        while holding the lock, so the event loop's run-to-completion
        already serializes these; the lock makes release correct by
        construction instead of by accident.
        """
        async with self.pause_resume_lock:
            if program_id not in self.programs:
                return False

            state = self.programs[program_id]
            if expected_state is not None and state is not expected_state:
                return False
            backend = self.backends.get(state.backend_url) if state.backend_url else None
            self._wake_reservation_gate_waiters(state)

            reservation = self._capacity_reservation
            if reservation is not None and reservation.state is state:
                self._clear_capacity_reservation(reservation)

            # Clean up based on current lifecycle state
            if state.state == ProgramState.PAUSED:
                # Remove from waiting queue (inline pop: the lock is held)
                self.global_waiting_queue.pop(program_id, None)
                if state.waiting_event:
                    state.waiting_event.set()  # Unblock any waiting coroutine
            elif backend and state.state == ProgramState.ACTIVE:
                if state.in_flight > 0:
                    # Release cannot cancel the backend-side request: its KV is
                    # physically live until it finishes. Unregistering alone
                    # would free fictional capacity — the kick below could
                    # resume queued work into space the released request still
                    # occupies. Keep a retired reservation on the backend until
                    # the last in-flight request finalizes (dropped by
                    # _finalize_retired_reservation via the app layer's
                    # finalization funnel).
                    state.retired_backend = backend.url
                    state.retired_tokens = (
                        state.total_tokens
                        + self.ready_output_reserve_tokens * state.in_flight
                    )
                    backend.retired_tokens += state.retired_tokens
                    backend.retired_count += 1
                backend.unregister_program(program_id)

            # Clear mark if was marked (subtract the pledged snapshot, not the
            # possibly-drifted current total)
            if backend and state.marked_for_pause:
                backend.future_paused_tokens -= (
                    state.marked_tokens + state.marked_headroom_tokens)
                state.marked_tokens = 0
                state.marked_headroom_tokens = 0
                if backend.future_paused_tokens < 0:
                    backend.future_paused_tokens = 0
                state.marked_for_pause = False

            state.state = ProgramState.TERMINATED

            # Remove from programs dict
            self.programs.pop(program_id, None)

        # Freed capacity (or a vacated queue claim) may unblock queued work
        # right now, not at the next tick. Lease-GC releases fire this during
        # a pass; the coalesced flag just schedules one cheap follow-up.
        self.kick_scheduler()
        logger.info(f"Released and removed program: {program_id}")
        return True

    def get_programs_on_backend(self, backend_url: str) -> Dict[str, Program]:
        """Get all programs assigned to a specific backend."""
        return {
            pid: state for pid, state in self.programs.items()
            if state.backend_url == backend_url
        }

    # -------------------------------------------------------------------------
    # Global Paused Pool
    # -------------------------------------------------------------------------

    def _add_to_global_waiting_queue_sync(
        self, program_id: str, state: Program, backend: Optional[BackendState] = None,
        tier: str = "waiting",
    ) -> None:
        """Add a program to the global waiting queue (synchronous version)."""
        paused_info = PausedInfo(
            program_id=program_id,
            total_tokens=state.total_tokens,
            paused_at=time.time(),
            origin_backend=backend.url if backend else None,
            step_count=state.step_count,
            tier=tier,
        )
        self.global_waiting_queue[program_id] = paused_info

    @staticmethod
    def _ready_wait_seconds(
        info: PausedInfo, now: Optional[float] = None,
    ) -> float:
        """Seconds the current request has waited for scheduler admission.

        Uses the monotonic clock and returns zero for a paused program that
        has no pending request.  In particular, time spent in a tool call
        before the request arrives is never counted as service wait.
        """
        if info.ready_since is None:
            return 0.0
        if now is None:
            now = time.monotonic()
        return max(0.0, now - info.ready_since)

    def _reservation_wait_reached(
        self, info: PausedInfo, now: Optional[float] = None,
    ) -> bool:
        """Whether this live ready wait has earned exclusive tail rescue."""
        return (
            self.ready_fairness_halflife > 0
            and self.ready_reservation_after > 0
            and self._ready_wait_seconds(info, now)
            >= self.ready_reservation_after
        )

    def _mark_request_ready(
        self, program_id: str, ready_since: Optional[float] = None,
        waiter_key: Optional[object] = None,
    ) -> Optional[object]:
        """Start the service clock once for the current queued request.

        ``ready_since`` may precede creation of the queue entry (a new
        request can first wait at the weight-sync barrier).  Sibling
        arrivals retain the earliest live timestamp rather than resetting
        debt. The returned key lets cancellation remove only its own age.
        """
        info = self.global_waiting_queue.get(program_id)
        if info is None:
            return None
        if ready_since is None:
            ready_since = time.monotonic()
        if waiter_key is None:
            waiter_key = object()
        info.ready_waiter_times[waiter_key] = ready_since
        info.ready_since = min(info.ready_waiter_times.values())
        return waiter_key

    def _unmark_request_ready(
        self, program_id: str, waiter_key: Optional[object],
    ) -> None:
        """Remove one departing waiter and recompute the live service age."""
        if waiter_key is None:
            return
        info = self.global_waiting_queue.get(program_id)
        if info is None:
            return
        info.ready_waiter_times.pop(waiter_key, None)
        info.ready_since = min(
            info.ready_waiter_times.values(), default=None)
        reservation = self._capacity_reservation
        if reservation is not None and reservation.program_id == program_id:
            # Re-evaluate promptly: the oldest sibling may have departed and
            # the surviving request may no longer qualify for a drain.
            self.kick_scheduler()

    def _fair_ready_order(
        self,
        base_order: List[Tuple[Program, PausedInfo]],
        now: Optional[float] = None,
    ) -> List[Tuple[Program, PausedInfo]]:
        """Overlay continuous ready-wait aging on TA/MORI admission cost.

        Tier remains a fixed power-of-two factor (CPU=1, waiting=2, new=4).
        Within a tier, TA uses the actual context requirement, so a context
        ten times larger needs log2(10) additional half-lives to overtake a
        small one. MORI keeps its bounded idleness factor because idleness is
        already a dimensionless policy score. V1 normalized TA sizes to
        [1, 2], which made less than one second erase the entire 40K--150K
        ordering at H=10 in the C48 run. H=0 bypasses this helper exactly.
        """
        if self.ready_fairness_halflife <= 0 or len(base_order) < 2:
            return list(base_order)
        if now is None:
            now = time.monotonic()
        wall_now = time.time()
        scored = []
        for rank, item in enumerate(base_order):
            state, info = item
            if state.step_count == 1:
                tier = 2  # new
            elif info.tier == "cpu":
                tier = 0
            else:
                tier = 1  # returning, but no modeled DRAM residency

            if self.victim_policy == "idleness":
                policy_cost = 1.0 + min(
                    1.0, max(0.0, state.idleness(wall_now)))
            else:
                required = self._request_requirement(state)
                policy_cost = max(1, required)
            base_cost = (2.0 ** tier) * policy_cost
            wait = self._ready_wait_seconds(info, now)
            # Compare in log2 space: mathematically identical to multiplying
            # by 2^(-wait/H), without underflow on very long waits.
            effective_cost = (
                math.log2(base_cost)
                - wait / self.ready_fairness_halflife)
            # The original rank is the final tie-break, preserving the exact
            # TA/MORI choice when effective priorities are equal.
            scored.append((effective_cost, rank, item))
        scored.sort(key=lambda entry: (entry[0], entry[1]))
        return [item for _, _, item in scored]

    def _get_paused_programs_sorted(
        self, ascending: bool = True
    ) -> List[Tuple[str, Program, PausedInfo]]:
        """Get paused programs from the global pool, sorted by total_tokens.

        Callers that require consistency should hold pause_resume_lock.
        """
        programs: List[Tuple[str, Program, PausedInfo]] = []
        for pid, info in self.global_waiting_queue.items():
            state = self.programs.get(pid)
            if not state:
                continue
            programs.append((pid, state, info))
        if self.victim_policy == "idleness":
            # Least idle first: busy programs regain the GPU before ones stuck
            # in long tool calls; dead programs (idleness -> 1) sink to the end.
            now = time.time()
            return sorted(programs, key=lambda x: (x[1].idleness(now), x[2].total_tokens))
        return sorted(programs, key=lambda x: x[2].total_tokens, reverse=not ascending)

    def get_paused_counts_by_backend(self) -> Dict[str, int]:
        """Count paused programs per backend using paused pool metadata."""
        counts = {url: 0 for url in self.backends}
        for info in self.global_waiting_queue.values():
            if info.origin_backend in counts:
                counts[info.origin_backend] += 1
        return counts

    # -------------------------------------------------------------------------
    # Capacity-based Scheduling (pause/resume)
    # -------------------------------------------------------------------------

    def _get_acting_programs_sorted(self, backend_url: str, ascending: bool = True) -> List[Tuple[str, Program]]:
        """Get ACTING programs on a backend, sorted by total_tokens.

        Programs with live waiters or in-flight requests are excluded: a
        waiter means a request has already arrived and is merely held
        (resume queue, weight-sync barrier) — pausing it as an "idle" victim
        evicts work that is about to run — and an in-flight request means a
        sibling is still decoding, so the program's KV is physically live
        and unregistering it would free fictional capacity. (Arrival flips
        status to REASONING and the ACTING transition now waits for the last
        in-flight request, so both filters are defense in depth against any
        ACTING-with-live-work window; _demote_to_fit applies the same pair.)

        Args:
            ascending: If True, smallest first. If False, largest first.
        """
        programs = [
            (pid, state) for pid, state in self.programs.items()
            if state.backend_url == backend_url
            and state.status == ProgramStatus.ACTING
            and state.waiters == 0
            and state.in_flight == 0
        ]
        return self._sort_pause_victims(programs, ascending)

    def _get_reasoning_programs_sorted(self, backend_url: str, ascending: bool = True) -> List[Tuple[str, Program]]:
        """Get REASONING programs on a backend, sorted by total_tokens.
        
        Args:
            ascending: If True, smallest first. If False, largest first.
        """
        programs = [
            (pid, state) for pid, state in self.programs.items()
            if state.backend_url == backend_url
            and state.status == ProgramStatus.REASONING
            and not state.marked_for_pause  # Exclude already marked
        ]
        return self._sort_pause_victims(programs, ascending)

    def _sort_pause_victims(
        self, programs: List[Tuple[str, Program]], ascending: bool = True
    ) -> List[Tuple[str, Program]]:
        """Order pause candidates according to the victim policy.

        "size": smallest context first (minimizes recompute cost, paper §4.3).
        "idleness": most idle first (MORI-style) — evict the program most
        likely to stay in its tool call; among equally idle, smallest first.
        """
        if self.victim_policy == "idleness":
            now = time.time()
            return sorted(programs, key=lambda x: (-x[1].idleness(now), x[1].total_tokens))
        return sorted(programs, key=lambda x: x[1].total_tokens, reverse=not ascending)

    def _pause_program(self, program_id: str, state: Program) -> bool:
        """Pause a program: remove from active and total, add to global paused pool.

        Only call this for ACTING programs. REASONING programs should be marked instead.
        Sets backend_url to None and saves origin_backend for resume.
        """
        if state.in_flight > 0 or state.waiters > 0:
            # Final choke-point guard (victim selection already filters
            # both): a request is decoding or held for this program, so its
            # KV is physically live — unregistering it here would hand the
            # scheduler fictional capacity. Refuse; the program is paused
            # normally once its last request finalizes and it is re-chosen.
            logger.warning(
                f"Refusing to pause program {program_id} with live work "
                f"(in_flight={state.in_flight}, waiters={state.waiters})")
            return False
        backend = self.backends.get(state.backend_url)
        if not backend:
            return False

        # A REASONING program may have been marked before a sibling was held
        # for backend service. Once the in-flight sibling finishes, a capacity
        # reservation can move the remaining service-only waiter back to the
        # paused pool.  Clear the old backend's pledge before unregistering;
        # otherwise ``future_paused_tokens`` permanently counts capacity that
        # this demotion has already freed.
        if state.marked_for_pause:
            backend.future_paused_tokens = max(
                0,
                backend.future_paused_tokens
                - state.marked_tokens
                - state.marked_headroom_tokens,
            )
            state.marked_for_pause = False
            state.marked_tokens = 0
            state.marked_headroom_tokens = 0
        
        # Unregister from backend
        backend.unregister_program(program_id)

        # CPU-tier admission (MORI §4.3.1): the demoted program enters the
        # CPU tier only if the modeled DRAM budget still has room — residents
        # are never displaced by a newcomer; otherwise the newcomer itself is
        # discarded to the waiting tier. (LMCache's own CPU cache would
        # admit-new/evict-old; following the paper instead keeps affinity
        # promises already made to residents. The gap closes with engine
        # coupling.) cpu_cache_tokens == 0 means no offloading layer is
        # modeled: every demotion is discarded.
        tier = "waiting"
        if self.cpu_cache_tokens > 0:
            cpu_load = sum(e.total_tokens for e in self.global_waiting_queue.values()
                           if e.tier == "cpu" and e.origin_backend == backend.url)
            if cpu_load + state.total_tokens <= self.cpu_cache_tokens:
                tier = "cpu"
        self._add_to_global_waiting_queue_sync(
            program_id, state, backend if tier == "cpu" else None, tier=tier)
        if state.reservation_waiters > 0:
            # A request really is ready, but was kept outside ``waiters`` so
            # the last sibling completion could make this state a safe ACTING
            # victim. Once demoted, expose the original arrivals to normal
            # fairness and exclude the reservation hold from MORI's tool-time
            # clock. The gate coroutine removes its exact key on departure.
            info = self.global_waiting_queue[program_id]
            for waiter in self._reservation_gate_waiters.values():
                if waiter.state is state:
                    info.ready_waiter_times[waiter.key] = waiter.ready_since
            info.ready_since = min(
                info.ready_waiter_times.values(), default=None)
            state.status = ProgramStatus.REASONING
            state.acting_since = None
            state.reasoning_since = None
            self._wake_reservation_gate_waiters(state)
        # Origin affinity only for CPU-tier entries — a discarded program has
        # no resident KV to return to.
        state.origin_backend = state.backend_url if tier == "cpu" else None
        state.backend_url = None
        state.state = ProgramState.PAUSED

        # Create waiting event if needed
        if state.waiting_event is None:
            state.waiting_event = asyncio.Event()
        else:
            state.waiting_event.clear()

        # A pause frees GPU capacity. When it happens inside a reconcile
        # pass (overflow demotion, swap), work that pass already skipped may
        # now fit — the coalesced kick schedules exactly one follow-up pass,
        # iterating reconcile to a fixed point instead of stranding queued
        # requests until the next external event or maintenance round.
        self.kick_scheduler()
        logger.info(f"Paused program {program_id} from {backend.url} "
                    f"(tokens={state.total_tokens}, tier={tier})")
        return True

    def _mark_program_for_pause(self, program_id: str, state: Program) -> None:
        """Mark a REASONING program for pause. It will be paused on next request.
        
        Adds the program's tokens to future_paused_tokens for capacity calculation.
        """
        backend = self.backends.get(state.backend_url)
        if not backend:
            return

        state.marked_for_pause = True
        # Snapshot the pledge: total_tokens can change before the mark clears
        # (authoritative usage, streaming), and the clear must subtract
        # exactly what was added or phantom pledged capacity accumulates.
        state.marked_tokens = state.total_tokens
        state.marked_headroom_tokens = backend.request_headroom_tokens(state)
        backend.future_paused_tokens += (
            state.marked_tokens + state.marked_headroom_tokens)

        logger.info(f"Marked program {program_id} for pause (tokens={state.marked_tokens}, future_paused={backend.future_paused_tokens})")

    @staticmethod
    def _clear_pause_mark(state: Program, backend: BackendState) -> None:
        """Remove exactly the capacity pledge captured when state was marked."""
        # Clear the mark and subtract exactly the pledged snapshot
        state.marked_for_pause = False
        backend.future_paused_tokens -= (
            state.marked_tokens + state.marked_headroom_tokens)
        state.marked_tokens = 0
        state.marked_headroom_tokens = 0
        if backend.future_paused_tokens < 0:
            backend.future_paused_tokens = 0

    def _clear_mark_and_pause(self, program_id: str, state: Program) -> None:
        """Clear the mark from a program and pause it.
        
        Called when a marked program's next request arrives.
        """
        backend = self.backends.get(state.backend_url)
        if not backend:
            return

        self._clear_pause_mark(state, backend)

        # Now actually pause the program
        self._pause_program(program_id, state)

    def _resume_program(
        self,
        state: Program,
        target_backend: Optional[BackendState] = None,
    ) -> None:
        """Resume a paused program after it has been claimed from the pool.
        
        Args:
            state: The program state (contains program_id, origin_backend, etc.)
            target_backend: Backend to resume to (may differ from origin for migration)
        
        Uses state.origin_backend as fallback if target_backend is not provided.
        """
        # Use origin_backend as fallback (backend_url is None when paused)
        origin_backend = self.backends.get(state.origin_backend) if state.origin_backend else None
        backend = target_backend or origin_backend
        if not backend:
            return

        if state.state != ProgramState.PAUSED:
            return

        # Register with target backend
        backend.register_program(state.program_id, state)
        state.backend_url = backend.url
        state.origin_backend = None  # Clear origin_backend after resume
        state.state = ProgramState.ACTIVE
        
        # Signal waiting event and clear it (resume completes the pause-resume cycle)
        if state.waiting_event:
            # Re-stamp reasoning start before clearing the event: between the
            # clear and the waiter coroutine actually running, idleness()
            # would otherwise see (REASONING, no event) with reasoning_since
            # still at request arrival and count the whole queue wait as
            # reasoning — enough to invert victim ranking within this tick.
            # The waiter re-stamps again when it wakes; both exclude the wait.
            state.reasoning_since = time.time()
            state.waiting_event.set()
            state.waiting_event = None
        
        logger.info(f"Resumed program {state.program_id} to {backend.url} (status={state.status.value}, tokens={state.total_tokens}, active={backend.active_program_tokens})")
        self._wake_reservation_gate_waiters(state)

    async def _claim_specific_paused(
        self, program_id: str
    ) -> Optional[Program]:
        """Claim a specific paused program in a lock-protected way."""
        async with self.pause_resume_lock:
            info = self.global_waiting_queue.get(program_id)
            if info is None:
                return None
            state = self.programs.get(program_id)
            if not state or state.state != ProgramState.PAUSED:
                self.global_waiting_queue.pop(program_id, None)
                return None
            self.global_waiting_queue.pop(program_id, None)
            return state

    # -------------------------------------------------------------------------
    # Scheduler Loop (periodic ticks + kicked reconcile passes)
    # -------------------------------------------------------------------------

    def kick_scheduler(self) -> None:
        """Notify the scheduler that scheduling-relevant state changed.

        Wakes the scheduler task for an immediate reconcile pass. Fired
        whenever queued work might newly be placeable — a request-ready
        program was enqueued (the fairness gate defers arbitration to
        _greedy_resume's ordered pass: elders are considered first and
        skipped only while presently unplaceable), a program was released,
        a step finished (authoritative token correction, possibly pausing a
        marked program), a program was paused/demoted (freed GPU capacity —
        this is how reconcile iterates to a fixed point: a pass that pauses
        kicks its own follow-up), weight sync exited (re-issuing any kick
        consumed-but-skipped during the sync), or a maintenance round ended
        (so reconcile also runs at least once per interval, on fresh
        health). Kicks coalesce (an Event, not a queue), and this is a
        no-op when the loop is not running (default mode).
        """
        self._scheduler_wake.set()
        # Capacity-headroom waiters are data-plane coroutines, not scheduler
        # queue entries until their resident program can be demoted. Every
        # capacity-relevant kick lets them re-check; reservation waiters share
        # this registry and simply go back to sleep while their owner persists.
        self._wake_reservation_gate_waiters()

    async def _scheduler_loop(self):
        """Event-driven scheduler: wait for kicks, reconcile, repeat.

        Deliberately a separate task from _maintenance_loop so the two
        cannot starve each other: a kicked reconcile never waits behind the
        sequential metrics scrape (10s timeout per slow replica), and
        sustained kicks never delay maintenance (the old single-loop
        timeout restarted on every wake, letting continuous completion/
        release kicks starve metrics refresh and lease GC indefinitely).
        All reconciles run on this one task, so they are never concurrent
        with each other. The wake flag is cleared before the pass; a kick
        landing mid-pass triggers exactly one follow-up.
        """
        while not self._scheduler_stop:
            try:
                await self._scheduler_wake.wait()
                self._scheduler_wake.clear()
                if self._weight_sync_active:
                    # Skip during weight sync; both sync exit paths re-kick,
                    # so a consumed wake is re-issued rather than lost.
                    continue
                await self._reconcile()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Scheduler error: {e}", exc_info=True)

    async def _maintenance_loop(self):
        """Fixed-cadence maintenance: metrics + lease GC, then kick.

        Runs every _scheduler_interval seconds regardless of kick traffic.
        It never reconciles itself — it ends each round with a kick so the
        scheduler task reconciles on the fresh health/metrics state.
        """
        while not self._scheduler_stop:
            try:
                await asyncio.sleep(self._scheduler_interval)
                if self._weight_sync_active:
                    continue  # sync exit re-kicks; next round refreshes
                await self._maintenance_check()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Maintenance error: {e}", exc_info=True)

    async def _lease_loop(self):
        """Idle-lease GC heartbeat for default (non-scheduling) router mode."""
        while not self._scheduler_stop:
            try:
                await asyncio.sleep(self._scheduler_interval)
                await self._release_expired_programs()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(f"Lease GC error: {e}", exc_info=True)

    async def _maintenance_check(self):
        """One maintenance round: refresh metrics, run lease GC, then kick."""
        # Fetch fresh metrics (health signal + diagnostics only — capacity
        # comes from the cache config and program tracking; no capacity term
        # is ever derived from the usage gauge or from cached_tokens, see
        # the Capacity Check rationale in backend/state.py). With --metrics
        # enabled, each backend's own monitor loop is already scraping at
        # metrics_interval and owns the same healthy flag — fetching here too
        # would double the request rate for nothing.
        for backend in self.backends.values():
            if not backend.is_monitoring:
                await backend.fetch_metrics()

        # Release programs whose idle lease has expired
        if self.program_lease_seconds > 0:
            await self._release_expired_programs()

        # Let the scheduler task reconcile on the refreshed state.
        self.kick_scheduler()

    async def _reconcile(self):
        """Placement pass on tracked state only — deliberately no network I/O.

        Runs on the scheduler task for every kick. Kicked wakes exist to cut
        queueing latency, and a sequential metrics scrape first (with a slow
        replica timing out at 10s) would erase exactly that — so metrics
        refresh and lease GC live in the maintenance loop, and this pass
        uses cached health with live program tracking. A pass that pauses
        anything kicks its own follow-up (via _pause_program), so freed
        capacity reaches work this pass already skipped: reconcile iterates
        to a fixed point instead of stranding it until the next event.
        """
        # Resume waiting programs (uses decay-adjusted capacity if enabled)
        await self._greedy_resume()

        # Check thrashing and pause if needed (uses original capacity, no decay)
        for url, backend in self.backends.items():
            if backend.cache_config and backend.remaining_capacity() < 0:
                await self._pause_until_safe(backend)

    async def _release_expired_programs(self):
        """Release programs with no activity for program_lease_seconds.

        Nothing forces clients to call /programs/release, so finished programs
        would otherwise stay tracked forever. Any request arrival, response
        completion, or streaming token progress refreshes last_activity.
        Exemption is keyed on a live client coroutine: a request in flight
        (in_flight > 0) or blocked waiting for resume (waiters > 0) — a slow
        non-streaming generation has no heartbeat between arrival and
        completion and must not be reaped mid-request. A scheduler-paused
        idle program also has a waiting_event but no waiters; it stays
        eligible, or dead paused programs would survive forever. If a
        released client comes back later, get_or_create_program transparently
        recreates the program; the cost is at most one re-prefill.
        """
        now = time.time()
        expired = [
            (pid, state) for pid, state in self.programs.items()
            if state.waiters == 0
            and state.reservation_waiters == 0
            and state.in_flight == 0
            and now - state.last_activity > self.program_lease_seconds
        ]
        for pid, state in expired:
            # Re-verify against the LIVE entry before each release: earlier
            # iterations awaited, and an arrival (or a release-and-recreate)
            # can land in between — the snapshot must not reap a program
            # that just came back to life. expected_state pins the release
            # to this object even if the lock acquisition ever yields.
            live = self.programs.get(pid)
            if (live is not state or live.waiters > 0
                    or live.reservation_waiters > 0 or live.in_flight > 0
                    or now - live.last_activity <= self.program_lease_seconds):
                continue
            logger.info(
                f"Program {pid} idle for over {self.program_lease_seconds:.0f}s; "
                f"lease expired, releasing"
            )
            await self.release_program(pid, expected_state=state)

    async def _pause_until_safe(self, backend: BackendState):
        """Pause programs until backend is within capacity.

        Priority: ACTING first (smallest tokens), then REASONING (smallest tokens).

        The loop condition credits future_paused_tokens: marking a REASONING
        victim frees nothing yet, so testing raw remaining_capacity() would
        keep marking until every REASONING program is a victim even when one
        release covers the overflow.
        """
        paused_count = 0

        while backend.capacity_overflow(include_future_release=True) > 0:
            # Priority 1: Pause ACTING programs (smallest first)
            acting_programs = self._get_acting_programs_sorted(backend.url, ascending=True)
            if acting_programs:
                program_id, state = acting_programs[0]
                if not self._pause_program(program_id, state):
                    logger.warning(
                        "Capacity victim %s became ineligible before pause",
                        program_id,
                    )
                    break
                paused_count += 1
                logger.info(f"Scheduler paused ACTING program {program_id} (tokens={state.total_tokens})")
                continue
            
            # Priority 2: Pause REASONING programs (smallest first)
            # Note: REASONING programs are on GPU, we just mark them for pause
            reasoning_programs = self._get_reasoning_programs_sorted(backend.url, ascending=True)
            if reasoning_programs:
                program_id, state = reasoning_programs[0]
                self._mark_program_for_pause(program_id, state)
                paused_count += 1
                logger.info(f"Scheduler marked REASONING program {program_id} for pause (tokens={state.total_tokens})")
                # After marking, we've accounted for future_paused_tokens, continue checking
                continue
            
            # No more programs to pause
            break
        
        if paused_count > 0:
            logger.info(f"Scheduler paused/marked {paused_count} programs on {backend.url}")

    def _resume_capacity(
        self, backend: BackendState, now: Optional[float] = None,
    ) -> float:
        """Remaining capacity as the resume logic sees it (decayed if enabled)."""
        return (backend.remaining_capacity_with_decay(now)
                if backend.use_acting_token_decay
                else backend.remaining_capacity())

    def _healthy_backends(self) -> List[BackendState]:
        return [b for b in self.backends.values() if b.healthy and b.cache_config]

    def _reservation_targets(
        self, info: PausedInfo, healthy: List[BackendState],
    ) -> List[BackendState]:
        domain = self._placement_domain(info)
        if domain is None:
            return healthy
        origin = self.backends.get(domain[0])
        if (origin is None or not origin.healthy
                or origin.cache_config is None):
            return []
        return [origin]

    def _maybe_create_capacity_reservation(
        self,
        state: Program,
        info: PausedInfo,
        healthy: List[BackendState],
        monotonic_now: float,
    ) -> Optional[CapacityReservation]:
        """Pin one already-selected aged candidate to a backend.

        The caller must first commit every higher-ranked direct placement and
        try MORI's native swap.  Keeping that ordering outside this helper is
        load-bearing: scanning ahead for any blocked request can reserve the
        backend for a lower-ranked candidate before a higher-ranked request
        that already fits has been served.
        """
        current = self._active_capacity_reservation()
        if current is not None:
            return current

        wait = self._ready_wait_seconds(info, monotonic_now)
        if not self._reservation_wait_reached(info, monotonic_now):
            return None
        required = self._request_requirement(state)
        targets = [
            backend for backend in self._reservation_targets(info, healthy)
            if backend.cache_config is not None
            and required <= backend.cache_config.total_tokens_capacity
        ]
        if not targets or any(
                backend.remaining_capacity() >= required
                for backend in targets):
            return None

        # Pin the replica with the smallest eventual drain. Actual raw
        # occupancy is intentional: decayed headroom was the mechanism that
        # filled vLLM to 98% and caused 200 preemptions in fairness v1.
        def drain_cost(backend: BackendState) -> tuple:
            reclaimable = sum(
                self._nondecayed_reclaim(backend, program)
                for _, program in self._get_acting_programs_sorted(
                    backend.url, ascending=True)
            )
            shortfall = max(0, required - backend.remaining_capacity())
            can_drain = reclaimable >= shortfall
            return (not can_drain, shortfall, -backend.remaining_capacity())

        target = min(targets, key=drain_cost)
        reservation = CapacityReservation(
            program_id=state.program_id,
            state=state,
            backend_url=target.url,
            required_tokens=required,
            ready_since=info.ready_since or monotonic_now,
        )
        self._capacity_reservation = reservation
        logger.info(
            "Reserved backend %s for aged program %s after %.3fs wait "
            "(required=%d, actual_free=%d)",
            target.url,
            state.program_id,
            wait,
            required,
            target.remaining_capacity(),
        )
        return reservation

    def _advance_capacity_reservation(self) -> bool:
        """Drain safe residents until the owner fits actual capacity.

        Returns True once the owner has been registered. In-flight reasoning
        is never preempted: the reservation blocks later arrivals from
        refilling this backend, completions turn residents ACTING, and
        subsequent kicked passes reclaim only those safe contexts according
        to the configured TA/MORI victim order.
        """
        reservation = self._active_capacity_reservation()
        if reservation is None:
            return False
        state = reservation.state
        info = self.global_waiting_queue.get(reservation.program_id)
        target = self.backends.get(reservation.backend_url)
        if (info is None or target is None or state.state != ProgramState.PAUSED):
            return False

        required = self._request_requirement(state)
        reservation.required_tokens = required
        # If the currently safe victims are sufficient to finish this pass,
        # remove the CPU-tier owner before demoting them. Its DRAM slot is
        # about to be vacated, and charging it throughout the demotions can
        # spill a victim that actually fits that slot. When current victims
        # are insufficient (remaining occupants are still REASONING), keep
        # the owner charged while making partial drain progress; this avoids
        # overcommitting the modeled CPU tier if the reservation persists.
        initial_victims = self._get_acting_programs_sorted(
            target.url, ascending=True)
        can_finish_now = (
            target.remaining_capacity()
            + sum(self._nondecayed_reclaim(target, victim)
                  for _, victim in initial_victims)
            >= required
        )
        owner_popped = False
        if can_finish_now:
            self.global_waiting_queue.pop(state.program_id, None)
            owner_popped = True
        while target.remaining_capacity() < required:
            victims = self._get_acting_programs_sorted(
                target.url, ascending=True)
            if not victims:
                if owner_popped:
                    self.global_waiting_queue[state.program_id] = info
                return False
            victim_id, victim = victims[0]
            if not self._pause_program(victim_id, victim):
                return False
            logger.info(
                "Reservation for %s drained ACTING program %s on %s",
                reservation.program_id,
                victim_id,
                target.url,
            )
        if not owner_popped:
            self.global_waiting_queue.pop(state.program_id, None)
        self._resume_program(state, target_backend=target)
        logger.info(
            "Capacity reservation admitted program %s to %s",
            reservation.program_id,
            target.url,
        )
        # Reservation remains active until this exact request commits its
        # in-flight admission, preventing a handoff race with target returners.
        return True

    async def _greedy_resume(self):
        """Promote request-ready paused programs in priority order.

        Only request-ready programs (status REASONING — a pending request
        sets it before queueing) are promoted: resuming a paused ACTING
        program places idle KV straight back under the demotion pass,
        producing resume/pause churn with no request served. It is promoted
        when its next request queues, or collected by the idle lease.

        Priority (MORI §4.3): CPU-tier ready > waiting-tier ready > new
        programs; within each group, victim-policy order (least idle or
        smallest first).

        Placement (MORI §4.3.1 — CPU promotions preserve replica affinity):
        a CPU-tier candidate is placed ONLY on its origin backend — directly,
        or by an origin-local swap. If the origin cannot be made to fit THIS
        TICK, the candidate simply stays in the CPU queue: MORI's CPU queue
        is persistent, and failure to promote is not evidence that the DRAM
        copy was evicted, so tier, affinity, and top priority are all kept
        and the promotion is retried next tick. (An origin that stays full
        forever is eventually escaped by the queue-wait timeout.) The only
        router-visible eviction event is the origin leaving the config
        entirely — then the DRAM copy is unreachable and the candidate is
        reclassified to the waiting tier. An unhealthy origin is transient
        evidence (a metrics blip) and never destroys residency.
        Waiting-tier and new candidates promote in three phases under both
        policies: selection in priority order (S_restore = 1/c under size,
        ι under idleness) within the aggregate capacity budget; then a
        largest-first packing PLAN of the selected set onto the
        most-available fitting replica, built against shadow capacities and
        trimmed lowest-priority-first until it fully packs, so nothing is
        committed at a higher-ranked candidate's expense (MORI §4.3.1
        specifies BFD for waiting-queue promotions); then — under idleness
        only — a swap fallback in ι order over everything still unplaced
        (see _selection_order / _select_within_capacity / _packing_order /
        _plan_packing / _demote_to_fit).

        Capacities are recomputed from live backend state per candidate, so
        placements, swaps, and decay stay consistent within the pass.

        With ready fairness, service cost decays continuously while a request
        waits. Once it reaches the separately configured reservation threshold
        and cannot fit actual KV capacity, one backend is reserved and
        progressively drained: no later admission or resident refill may
        consume it, in-flight work finishes normally, and only safe ACTING
        residents are demoted by the configured victim policy. This is
        starvation resistance, not a hard wall-clock deadline: a reservation
        still waits for non-preemptible generations to finish.
        """
        if not self._healthy_backends():
            return

        async with self.pause_resume_lock:
            if self._weight_sync_active:
                # Sync began while awaiting the lock (the loop's own check
                # ran earlier). Resuming now would signal waiters straight
                # into the sync window; the sync exit re-kicks, so nothing
                # is stranded by returning here.
                return
            # Every decay and victim calculation in this pass shares one
            # timestamp. Mixing a newer free-capacity reading with an older
            # victim weight can overstate how much a demotion will free.
            now = time.time()
            paused_programs = self._get_paused_programs_sorted(ascending=True)
            if not paused_programs:
                return

            cpu_ready: list[tuple[Program, PausedInfo]] = []
            waiting_ready: list[tuple[Program, PausedInfo]] = []
            new_group: list[tuple[Program, PausedInfo]] = []
            for pid, state, info in paused_programs:
                if state.status != ProgramStatus.REASONING:
                    continue  # no pending request; see docstring
                if state.step_count == 1:
                    new_group.append((state, info))
                elif info.tier == "cpu":
                    cpu_ready.append((state, info))
                else:
                    waiting_ready.append((state, info))

            resumed_count = 0
            cpu_resumed = waiting_resumed = new_resumed = 0

            def _place(state: Program, target: BackendState) -> None:
                self.global_waiting_queue.pop(state.program_id, None)
                self._resume_program(state, target_backend=target)

            if self.ready_fairness_halflife > 0:
                # An origin removed from the configuration cannot still hold
                # a useful DRAM copy.  Reclassify before ranking/planning so
                # the candidate may use any healthy backend.  A merely
                # unhealthy origin remains affinity-pinned and is retried.
                for state, info in list(cpu_ready):
                    if info.origin_backend not in self.backends:
                        cpu_ready.remove((state, info))
                        info.tier = "waiting"
                        info.origin_backend = None
                        state.origin_backend = None
                        waiting_ready.append((state, info))

                # Preserve today's complete policy as the bounded base order:
                # CPU returners, then cold returners, then new requests; TA
                # size or MORI idleness inside each group.  Aging may cross
                # those boundaries after enough denied service.
                base_order = cpu_ready + self._selection_order(
                    waiting_ready, new_group)
                monotonic_now = time.monotonic()
                fair_order = self._fair_ready_order(
                    base_order, now=monotonic_now)

                healthy = self._healthy_backends()
                reservation = self._active_capacity_reservation()
                if (reservation is not None
                        and self._advance_capacity_reservation()):
                    # The owner is registered but keeps the reservation until
                    # its admission commits. Its waiter wakes now; a follow-up
                    # kick handles unrelated work without reopening the target
                    # handoff window.
                    return
                reservation = self._active_capacity_reservation()
                planning_backends = [
                    backend for backend in healthy
                    if reservation is None
                    or backend.url != reservation.backend_url
                ]
                def _targets(
                    state: Program, info: PausedInfo,
                ) -> list[BackendState]:
                    if reservation is not None and state is reservation.state:
                        return []  # owner waits for actual-capacity drain
                    domain = self._placement_domain(info)
                    if not domain:
                        return planning_backends
                    origin = self.backends.get(domain[0])
                    if (origin is None or not origin.healthy
                            or not origin.cache_config):
                        return []
                    if (reservation is not None
                            and origin.url == reservation.backend_url):
                        return []
                    return [origin]

                def _find_actual_placement(
                    state: Program, info: PausedInfo,
                    targets: list[BackendState],
                ) -> Optional[BackendState]:
                    """Place an aged request against the non-decayed ledger.

                    Aged tail work must not consume optimistic TA headroom:
                    that was the v1 path that refilled vLLM to the retraction
                    point. Strict MORI displacement is still attempted before
                    the fairness reservation, but its plan must also leave
                    enough real (non-decayed) capacity for the request.
                    """
                    required = self._request_requirement(state)
                    fitting = [
                        backend for backend in targets
                        if backend.remaining_capacity() >= required
                    ]
                    if fitting:
                        return max(
                            fitting,
                            key=lambda backend: backend.remaining_capacity())
                    if self.victim_policy != "idleness" or not targets:
                        return None
                    self.global_waiting_queue.pop(state.program_id, None)
                    target = self._demote_to_fit(
                        state, required, now, targets,
                        actual_capacity=True)
                    if target is None:
                        self.global_waiting_queue[state.program_id] = info
                    return target

                def _count_and_log(
                    state: Program, info: PausedInfo, target: BackendState,
                ) -> None:
                    nonlocal resumed_count, cpu_resumed
                    nonlocal waiting_resumed, new_resumed
                    was_cpu = info.tier == "cpu" and state.step_count != 1
                    wait = self._ready_wait_seconds(info)
                    _place(state, target)
                    resumed_count += 1
                    if state.step_count == 1:
                        new_resumed += 1
                    elif was_cpu:
                        cpu_resumed += 1
                    else:
                        waiting_resumed += 1
                    logger.info(
                        f"Fairness resumed program {state.program_id} after "
                        f"{wait:.3f}s ready wait")

                def _flush_direct_batch(
                    batch: list[tuple[Program, PausedInfo]],
                    *, actual_capacity: bool = False,
                ) -> None:
                    """Commit a batch already proven fully packable.

                    Batching retains the legacy largest-first packing win;
                    the construction loop below maintains the complete-plan
                    invariant, so there are no selected-set leftovers here.
                    """
                    if not batch:
                        return
                    plan = _direct_batch_plan(
                        batch, actual_capacity=actual_capacity)
                    if plan is None:
                        raise RuntimeError(
                            "fairness direct batch lost its packing plan")
                    for (state, info), target in plan:
                        _count_and_log(state, info, target)

                def _direct_batch_plan(
                    batch: list[tuple[Program, PausedInfo]],
                    *, actual_capacity: bool = False,
                ) -> Optional[
                    list[tuple[tuple[Program, PausedInfo], BackendState]]
                ]:
                    return self._plan_affinity_packing(
                        batch, planning_backends, now=now,
                        actual_capacity=actual_capacity)

                def _shadow_after(
                    plan: list[
                        tuple[tuple[Program, PausedInfo], BackendState]
                    ],
                    *, actual_capacity: bool = False,
                ) -> dict[str, float]:
                    shadow = {
                        backend.url: (
                            backend.remaining_capacity()
                            if actual_capacity
                            else self._resume_capacity(backend, now)
                        )
                        for backend in planning_backends
                    }
                    for (state, _), target in plan:
                        shadow[target.url] -= self._request_requirement(state)
                    return shadow

                # Keep one fair-order batch whose complete affinity-aware
                # packing plan succeeds. If adding a candidate breaks that
                # invariant, it becomes a priority barrier only when a
                # dry-run proves it can fit (directly or via safe demotion)
                # after the pending higher-ranked plan. An unswappable item
                # stays deferred, allowing lower direct work to join the same
                # globally packed batch rather than fragmenting around it.
                # This avoids both failure modes: pure priority-order packing
                # fragments replicas, while direct-plan-first can let a fresh
                # small request destroy an old large request's valid swap.
                direct_batch: list[tuple[Program, PausedInfo]] = []
                # Once an aged candidate joins the pending batch, plan that
                # whole batch against the non-decayed ledger. Committing aged
                # requests one at a time with most-available placement can
                # fragment replicas: free [600, 1000] and requirements
                # [600, 1000] are jointly feasible, but greedily putting the
                # first 600 on the larger replica strands the 1000 request.
                direct_batch_actual = False
                deferred: list[tuple[Program, PausedInfo]] = []
                for state, info in fair_order:
                    targets = _targets(state, info)
                    required = self._request_requirement(state)

                    # Continuous fairness ranking starts immediately, but the
                    # stronger priority barrier starts only after the separate
                    # reservation threshold. Before then, normal TA decay (or
                    # MORI placement) stays work-conserving. At the threshold,
                    # commit the higher-ranked prefix, try actual capacity and
                    # MORI's native strict swap, then persistently drain only if
                    # both fail. This prevents a permanently active reservation
                    # convoy from turning ordinary queueing into universal TTFT.
                    if self._reservation_wait_reached(
                            info, monotonic_now):
                        aged_plan = _direct_batch_plan(
                            direct_batch + [(state, info)],
                            actual_capacity=True)
                        if aged_plan is not None:
                            direct_batch.append((state, info))
                            direct_batch_actual = True
                            continue

                        _flush_direct_batch(
                            direct_batch,
                            actual_capacity=direct_batch_actual)
                        direct_batch = []
                        direct_batch_actual = False
                        targets = _targets(state, info)
                        target = _find_actual_placement(
                            state, info, targets)
                        if target is not None:
                            _count_and_log(state, info, target)
                            continue
                        reservation = self._maybe_create_capacity_reservation(
                            state, info, healthy, monotonic_now)
                        if reservation is not None:
                            if self._advance_capacity_reservation():
                                return
                            # Preserve work conservation on unrelated replicas,
                            # but never refill the pinned target.
                            planning_backends[:] = [
                                backend for backend in healthy
                                if backend.url != reservation.backend_url
                            ]
                        deferred.append((state, info))
                        continue

                    candidate_plan = _direct_batch_plan(
                        direct_batch + [(state, info)],
                        actual_capacity=direct_batch_actual)
                    if candidate_plan is not None:
                        direct_batch.append((state, info))
                        continue
                    pending_plan = _direct_batch_plan(
                        direct_batch,
                        actual_capacity=direct_batch_actual)
                    if pending_plan is None:
                        raise RuntimeError(
                            "fairness direct batch lost its packing plan")
                    shadow = _shadow_after(
                        pending_plan,
                        actual_capacity=direct_batch_actual)
                    direct_after_pending = any(
                        shadow.get(target.url, float("-inf")) >= required
                        for target in targets)
                    demotion_plan = None
                    if targets and not direct_after_pending:
                        demotion_plan = self._plan_demotions(
                            state, required, now, targets,
                            available_by_backend=shadow,
                            actual_capacity=direct_batch_actual,
                        )
                    if not direct_after_pending and demotion_plan is None:
                        deferred.append((state, info))
                        continue
                    _flush_direct_batch(
                        direct_batch,
                        actual_capacity=direct_batch_actual)
                    direct_batch = []
                    direct_batch_actual = False
                    for deferred_state, deferred_info in deferred:
                        deferred_targets = _targets(
                            deferred_state, deferred_info)
                        if not deferred_targets:
                            continue
                        target = self._find_placement(
                            deferred_state, deferred_info, now,
                            deferred_targets)
                        if target is not None:
                            _count_and_log(
                                deferred_state, deferred_info, target)
                    deferred = []
                    targets = _targets(state, info)
                    if targets:
                        target = self._find_placement(
                            state, info, now, targets)
                        if target is not None:
                            _count_and_log(state, info, target)
                _flush_direct_batch(
                    direct_batch,
                    actual_capacity=direct_batch_actual)
                for state, info in deferred:
                    targets = _targets(state, info)
                    if not targets:
                        continue
                    target = self._find_placement(state, info, now, targets)
                    if target is not None:
                        _count_and_log(state, info, target)

                if resumed_count > 0:
                    logger.info(
                        f"Scheduler resumed {resumed_count} programs "
                        f"(cpu={cpu_resumed}, waiting={waiting_resumed}, "
                        f"new={new_resumed}, fairness=on)")
                return

            # --- CPU-tier candidates: origin only (direct, then swap) ---
            for state, info in cpu_ready:
                domain = self._placement_domain(info)
                origin = self.backends.get(domain[0]) if domain else None
                if origin is None:
                    # The origin left the config: the DRAM copy is
                    # unreachable, so residency is genuinely lost —
                    # reclassify to waiting (affinity and top priority
                    # forfeited) and let the cross-replica pass handle it.
                    info.tier = "waiting"
                    info.origin_backend = None
                    state.origin_backend = None
                    waiting_ready.append((state, info))
                    continue
                target: Optional[BackendState] = None
                if origin.healthy and origin.cache_config:
                    target = self._find_placement(state, info, now, [origin])
                if target is None:
                    continue  # persistent CPU queue: retry next tick
                _place(state, target)
                resumed_count += 1
                cpu_resumed += 1

            # --- Waiting-tier and new candidates: cross-replica ---
            # Both policies: select the winning set in priority order (1/c
            # or ι) within the aggregate budget, then pack it largest-first
            # onto the most-available replica — MORI specifies BFD for
            # waiting-queue promotions too, and packing order cannot weaken
            # promotion priority because every placement here lands before
            # any waiter's coroutine runs.

            def _count_resumed(state: Program) -> None:
                nonlocal resumed_count, waiting_resumed, new_resumed
                resumed_count += 1
                if state.step_count == 1:
                    new_resumed += 1
                else:
                    waiting_resumed += 1

            ordered = self._selection_order(waiting_ready, new_group)
            placed_ids: set = set()
            # Plan before committing: greedy packing that commits each
            # placement immediately cannot roll back when a later candidate
            # fails to fit, so largest-first commit order could resume every
            # lower-priority program while stranding the highest-priority
            # one (which the swap cannot rescue — the freshly resumed
            # programs are REASONING, never swap victims). The plan is built
            # against shadow capacities; if the full selected set does not
            # pack, the LOWEST-priority candidate is trimmed and the plan
            # rebuilt, so a lower-ranked candidate is never committed at a
            # higher-ranked one's expense.
            selected = self._select_within_capacity(ordered, now=now)
            plan = self._plan_packing(
                selected, self._healthy_backends(), now=now)
            while plan is None:
                selected = selected[:-1]  # priority-ordered: drop the least
                plan = self._plan_packing(
                    selected, self._healthy_backends(), now=now)
            for (state, info), target in plan:
                _place(state, target)
                placed_ids.add(state.program_id)
                _count_resumed(state)

            if self.victim_policy == "idleness":
                # MORI swap fallback, in ι priority order, over whatever the
                # packing pass did not place — selected-but-fragmented and
                # budget-passed-over candidates alike: direct placement is
                # retried (cheap, and earlier placements may have shifted
                # capacity), then displacement of strictly-more-idle ACTING
                # residents. Under the size policy there is no swap and the
                # unplaced budget stays reserved (anti-starvation).
                for state, info in ordered:
                    if state.program_id in placed_ids:
                        continue
                    target = self._find_placement(
                        state, info, now, self._healthy_backends())
                    if target is None:
                        continue
                    _place(state, target)
                    _count_resumed(state)

            if resumed_count > 0:
                logger.info(
                    f"Scheduler resumed {resumed_count} programs "
                    f"(cpu={cpu_resumed}, waiting={waiting_resumed}, new={new_resumed})"
                )

    def _selection_order(
        self,
        waiting_ready: List[Tuple[Program, PausedInfo]],
        new_group: List[Tuple[Program, PausedInfo]],
    ) -> List[Tuple[Program, PausedInfo]]:
        """Candidate priority for cross-replica promotion (who deserves the
        GPU first). Waiting-tier ready programs come before new programs
        under both policies. Within each group: smallest context first under
        the size policy — the paper's restore score S_restore = 1/c, which
        maximizes how many programs resume (and minimizes recompute) — or
        the incoming ι order under idleness (MORI §4.3, least idle first).
        """
        if self.victim_policy == "idleness":
            return waiting_ready + new_group
        return (sorted(waiting_ready, key=lambda c: c[0].total_tokens)
                + sorted(new_group, key=lambda c: c[0].total_tokens))

    def _select_within_capacity(
        self, candidates: List[Tuple[Program, PausedInfo]], *,
        now: Optional[float] = None,
    ) -> List[Tuple[Program, PausedInfo]]:
        """Selection phase: walk candidates in priority order (1/c under
        size, ι under idleness), admitting each while the cumulative
        requirement fits the aggregate remaining capacity. Distinct from
        packing: one 1,000-token backend with candidates needing
        [500, 500, 800] must admit both 500s (the 1/c priority), not the
        800 a largest-first walk would take.

        Under the size policy, budget consumed by a higher-priority
        candidate is reserved for it even if fragmentation later defeats
        its placement — that reservation is deliberate: it is what keeps a
        large program from being starved forever by a stream of smaller
        late arrivals leapfrogging it. The one exception is a candidate
        larger than every replica's TOTAL capacity: no amount of freed
        memory ever fits it, so reserving for it would starve everyone
        behind it permanently (the queue-wait timeout is its only escape) —
        it is skipped without being charged. (Under idleness the swap
        fallback re-walks unplaced candidates, so nothing placeable is
        reserved against.)
        """
        backends = self._healthy_backends()
        total = sum(
            max(0.0, self._resume_capacity(b, now)) for b in backends)
        largest_replica = max(
            (b.cache_config.total_tokens_capacity for b in backends),
            default=0)
        selected: List[Tuple[Program, PausedInfo]] = []
        cumulative = 0.0
        for state, info in candidates:
            required = self._request_requirement(state)
            if required > largest_replica:
                continue  # permanently unplaceable; never charged
            if cumulative + required <= total:
                selected.append((state, info))
                cumulative += required
        return selected

    def _packing_order(
        self, selected: List[Tuple[Program, PausedInfo]],
    ) -> List[Tuple[Program, PausedInfo]]:
        """Packing phase order for an already-selected set: largest first
        (with most-available placement) under both policies — MORI §4.3.1
        specifies Best-Fit-Decreasing bin packing for waiting-queue
        promotions as well. Placing in priority order instead strands large
        candidates behind fragmentation the small ones cause: two
        1,000-token replicas and a selected set needing [200, 300, 700, 800]
        place only three that way (the 800 fits nowhere), while largest-first
        packs all four. The order is pure placement mechanics — selection
        already decided who resumes, and _plan_packing guarantees packing
        order cannot weaken promotion priority: a set that does not fully
        pack is trimmed lowest-priority-first before anything is committed.
        """
        return sorted(selected, key=lambda c: -c[0].total_tokens)

    def _plan_packing(
        self,
        selected: List[Tuple[Program, PausedInfo]],
        backends: List[BackendState],
        *,
        now: Optional[float] = None,
    ) -> Optional[List[Tuple[Tuple[Program, PausedInfo], BackendState]]]:
        """Pack the whole selected set against SHADOW capacities, committing
        nothing: largest candidate first onto the shadow-most-available
        fitting replica. Returns the placement plan only if EVERY candidate
        places; None otherwise, so the caller can trim the lowest-priority
        candidate and retry rather than commit a partial packing. Committing
        greedily instead resumed every lower-priority program while
        stranding a higher-priority one: three 1,000-token replicas with
        requirements [200, 300, 400, 500, 600, 900] pack fully as
        [900][600+400][500+300+200], but greedy most-available placement
        dead-ends with 100 free on every replica and the 200 — the
        highest-priority candidate — still queued, unswappable because the
        five just-resumed programs are REASONING. (The planner is still a
        heuristic, not a bin-packing solver: it can miss exotic packings,
        but it never trades a higher-ranked candidate for lower-ranked
        ones.)
        """
        shadow = {b.url: self._resume_capacity(b, now) for b in backends}
        plan: List[Tuple[Tuple[Program, PausedInfo], BackendState]] = []
        for state, info in self._packing_order(selected):
            required = self._request_requirement(state)
            fitting = [b for b in backends if shadow[b.url] >= required]
            if not fitting:
                return None
            target = max(fitting, key=lambda b: shadow[b.url])
            shadow[target.url] -= required
            plan.append(((state, info), target))
        return plan

    def _plan_affinity_packing(
        self,
        selected: List[Tuple[Program, PausedInfo]],
        backends: List[BackendState],
        *,
        now: Optional[float] = None,
        actual_capacity: bool = False,
    ) -> Optional[List[Tuple[Tuple[Program, PausedInfo], BackendState]]]:
        """Pack a fairness-selected set while respecting CPU affinity.

        Fixed-origin CPU entries are placed against shadow capacity first;
        flexible waiting/new entries then use the legacy largest-first,
        most-available heuristic.  Nothing is mutated unless the complete
        selected set has a plan.
        """
        by_url = {backend.url: backend for backend in backends}
        shadow = {
            backend.url: (
                backend.remaining_capacity()
                if actual_capacity
                else self._resume_capacity(backend, now)
            )
            for backend in backends
        }
        plan: List[Tuple[Tuple[Program, PausedInfo], BackendState]] = []
        flexible: List[Tuple[Program, PausedInfo]] = []

        fixed = []
        for item in selected:
            state, info = item
            domain = self._placement_domain(info)
            if domain:
                fixed.append(item)
            else:
                flexible.append(item)

        for state, info in sorted(fixed, key=lambda item: -item[0].total_tokens):
            origin = by_url.get(info.origin_backend)
            required = self._request_requirement(state)
            if origin is None or shadow[origin.url] < required:
                return None
            shadow[origin.url] -= required
            plan.append(((state, info), origin))

        for state, info in self._packing_order(flexible):
            required = self._request_requirement(state)
            fitting = [backend for backend in backends
                       if shadow[backend.url] >= required]
            if not fitting:
                return None
            target = max(fitting, key=lambda backend: shadow[backend.url])
            shadow[target.url] -= required
            plan.append(((state, info), target))
        return plan

    def _choose_replica(
        self, required_tokens: float, backends: List[BackendState],
        *, now: Optional[float] = None,
    ) -> Optional[BackendState]:
        """Replica choice: the fitting backend with the MOST available
        capacity — the papers' rule (ThunderAgent §4.3.2 routes a resuming
        program "to the node with the most available capacity"; MORI §4.3.1
        promotes waiting-queue programs "selecting the replica with the most
        available capacity first"). Load-balances across replicas: a
        tightest-fit rule would concentrate work on the busiest replica and
        leave empty ones idle. Returns None if nothing fits.
        """
        fitting = [b for b in backends
                   if self._resume_capacity(b, now) >= required_tokens]
        if not fitting:
            return None
        return max(fitting, key=lambda backend: self._resume_capacity(
            backend, now))

    def _find_placement(
        self, state: Program, info: PausedInfo, now: float,
        backends: List[BackendState],
    ) -> Optional[BackendState]:
        """Find a backend among `backends` that fits the candidate.

        Direct placement first, via _choose_replica (the fitting backend
        with the most available capacity) — then MORI's native swap fallback,
        which may displace only ACTING residents strictly more idle than the
        candidate. Fairness never overrides cache-victim eligibility here;
        its persistent reservation drains a single target under the configured
        victim policy instead of repeatedly forcing opportunistic swaps.

        The caller restricts `backends` (a CPU-tier candidate passes only its
        origin; waiting/new candidates pass all healthy backends). For the
        swap, the candidate is removed from the pool BEFORE victims are
        admitted — its own CPU reservation must not count against the DRAM
        budget while it is leaving — and restored if no swap succeeds.
        Returns the chosen backend, or None having changed nothing.
        """
        required = self._request_requirement(state)
        target = self._choose_replica(required, backends, now=now)
        if target is not None:
            return target
        if self.victim_policy != "idleness" or not backends:
            return None
        self.global_waiting_queue.pop(state.program_id, None)
        target = self._demote_to_fit(
            state, required, now, backends)
        if target is None:
            self.global_waiting_queue[state.program_id] = info
        return target

    def _plan_demotions(
        self, candidate: Program, required_tokens: int, now: float,
        backends: List[BackendState], *,
        available_by_backend: Optional[Dict[str, float]] = None,
        actual_capacity: bool = False,
    ) -> Optional[Tuple[BackendState, List[Tuple[str, Program]]]]:
        """Dry-run the minimum eligible ACTING demotions needed for a fit.

        ``available_by_backend`` lets the fairness batch planner reserve
        higher-ranked direct placements before deciding whether a blocked
        candidate is a real swap barrier. No router state is mutated.
        """
        from ..backend.state import BUFFER_PER_PROGRAM

        def available(backend: BackendState) -> float:
            if available_by_backend is not None:
                return available_by_backend.get(
                    backend.url, self._resume_capacity(backend, now))
            if actual_capacity:
                return backend.remaining_capacity()
            return self._resume_capacity(backend, now)

        candidate_idleness = candidate.idleness(now)
        for backend in sorted(backends, key=available, reverse=True):
            projected = available(backend)
            victims = self._sort_pause_victims([
                (pid, state) for pid, state in self.programs.items()
                if state.backend_url == backend.url
                and state.status == ProgramStatus.ACTING
                and state.in_flight == 0
                and state.waiters == 0
            ], ascending=True)
            selected: List[Tuple[str, Program]] = []
            for pid, victim in victims:
                natural_mori_swap = (
                    self.victim_policy == "idleness"
                    and victim.idleness(now) > candidate_idleness)
                if not natural_mori_swap:
                    continue
                selected.append((pid, victim))
                projected += (
                    self._nondecayed_reclaim(backend, victim)
                    if actual_capacity
                    else (backend.counted_resume_weight(victim, now)
                          + BUFFER_PER_PROGRAM)
                )
                if projected >= required_tokens:
                    return backend, selected
        return None

    def _demote_to_fit(
        self, candidate: Program, required_tokens: int, now: float,
        backends: List[BackendState], *,
        actual_capacity: bool = False,
    ) -> Optional[BackendState]:
        """MORI swap: make room for a request-ready candidate by pausing
        ACTING residents strictly more idle than it (most idle first).

        The MORI eligibility rule admits only residents that are more idle
        than the candidate. Ready-wait fairness does not override this cache
        decision; its aged reservation is handled separately. The caller
        restricts `backends`: a
        CPU-tier candidate may only swap on its origin (replica affinity,
        MORI §4.3.1), while waiting/new candidates may swap anywhere. The
        caller has already removed the candidate from the paused pool, so
        its CPU reservation does not count against the DRAM budget when
        victims are admitted.

        Strict inequality makes the swap thrash-free: a displaced program is
        paused-ACTING, hence not request-ready, so it cannot turn around and
        displace its displacer. Residents with a request in flight or a live
        waiter are never victims (a waiter means a request has arrived and
        is merely held). Backends are tried most-available first — the same
        replica-choice rule as direct placement — so the swap lands where it
        evicts the least (a config-order scan demoted a 900-token resident
        on a full replica while another replica needed only a 400-token
        demotion). Returns the backend that now fits the candidate, or None
        (having demoted nothing) if no backend can free enough.
        """
        candidate_idleness = candidate.idleness(now)
        plan = self._plan_demotions(
            candidate, required_tokens, now, backends,
            actual_capacity=actual_capacity)
        if plan is None:
            return None
        backend, victims = plan
        for pid, victim in victims:
            if not self._pause_program(pid, victim):
                logger.warning(
                    "Swap victim %s became ineligible before pause", pid)
                return None
            logger.info(
                f"Swapped out idle program {pid} (idleness="
                f"{victim.idleness(now):.3f}) for ready program "
                f"{candidate.program_id} "
                f"(idleness={candidate_idleness:.3f})")
        # Defense in depth: never report a successful swap until the exact
        # post-demotion ledger, evaluated at the same decay timestamp as the
        # dry run, can hold the candidate. This should be guaranteed by
        # _plan_demotions; retaining the check prevents a future accounting
        # change from turning an optimistic plan into over-admission.
        capacity = (backend.remaining_capacity() if actual_capacity
                    else self._resume_capacity(backend, now))
        if capacity >= required_tokens:
            return backend
        logger.error(
            "Swap plan for %s did not free its required capacity",
            candidate.program_id,
        )
        return None

    async def _wait_for_resume_or_release(
        self, program_id: str, state: Program,
        ready_since: Optional[float] = None,
    ) -> None:
        """Wait for resume; if the waiting client disconnects, release the program.

        A cancelled wait with no other live request means nobody will ever
        consume the resume: leaving the program queued would let the scheduler
        later resume it as a zombie that occupies capacity but never sends a
        request. But release_program sets the shared waiting_event, so with
        sibling requests still waiting (or proxying), releasing here would
        tear the program down under them — only the last one out releases.
        """
        # Ensure the fairness clock exists now that a real request is blocked.
        # It may already have been seeded at request arrival if weight sync
        # held the request first. A program may have been PAUSED throughout a
        # long tool call; that earlier time describes cache value, not denied
        # service. Sibling waiters retain the first arrival.
        waiter_key = self._mark_request_ready(program_id, ready_since)
        state.waiters += 1
        # A request-ready entry just joined the queue: let the very next
        # ordered pass place it (or whatever the gate held it behind) now,
        # rather than taxing it the remainder of the tick interval.
        self.kick_scheduler()
        try:
            await self._wait_for_resume(program_id, state)
            # Barrier recheck: weight sync may have begun between the resume
            # decision (waiting_event.set() in _resume_program) and this
            # coroutine actually running — the entry gate in
            # update_program_before_request was passed long ago, so without
            # this the request would be proxied mid-sync. Waiting here keeps
            # the waiter registration live (waiters > 0), so the idle lease
            # cannot reap the program at the barrier; the caller's identity
            # check after this call still catches an explicit release.
            if not self._weight_sync_event.is_set():
                logger.debug(f"Program {program_id} resumed into weight sync; holding at barrier")
                await self._await_weight_sync_barrier()
        except asyncio.CancelledError:
            # waiters still includes this coroutine (the finally below
            # decrements after this block): 1 means we are the last waiter.
            if state.waiters == 1 and state.in_flight == 0:
                if state.reservation_waiters > 0:
                    self._handoff_cancelled_waiter_to_reserved_siblings(
                        state)
                else:
                    logger.info(
                        f"Client for queued program {program_id} "
                        f"disconnected; releasing")
                    # expected_state: the id may have been released and
                    # recreated while this waiter was parked (reachably:
                    # resumed into an active weight sync and held at the
                    # barrier recheck, which an explicit release does not
                    # signal). Never delete the recreated program by name.
                    await self.release_program(
                        program_id, expected_state=state)
            raise
        finally:
            state.waiters -= 1
            self._unmark_request_ready(program_id, waiter_key)
            if (self.ready_output_reserve_tokens > 0
                    and self.programs.get(program_id) is state):
                # A cancelled sibling can release exactly the headroom needed
                # by a surviving waiter; schedule that fit without tick delay.
                self.kick_scheduler()
        state.last_activity = time.time()
        # Reasoning starts now, not at arrival: queue wait is excluded
        # from the idleness signal.
        state.reasoning_since = state.last_activity

    async def _wait_for_resume(self, program_id: str, state: Program, timeout: float = 1800.0) -> None:
        """Wait for a paused program to be resumed.
        
        If timeout (30 min), force resume the program regardless of capacity.
        """
        waiting_event = state.waiting_event
        if waiting_event is None:
            return

        # Do not use asyncio.wait_for(Event.wait()) here. On Python 3.10, if
        # the Event completes and the parent is cancelled in the same loop
        # turn, wait_for can consume the parent's cancellation and return
        # normally. In the HTTP path that turns a disconnect into an admitted
        # request with no backend call or finalizer. A child task plus
        # asyncio.wait keeps timeout and parent cancellation unambiguous.
        event_task = asyncio.create_task(waiting_event.wait())
        try:
            done, _ = await asyncio.wait({event_task}, timeout=timeout)
        except BaseException:
            event_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await event_task
            raise
        if event_task in done:
            # Retrieve any unexpected child exception without adding an
            # event-loop handoff after the admission signal.
            await event_task
            return

        event_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await event_task
        logger.warning(
            f"Program {program_id} wait timeout after {timeout}s, forcing resume")
        claimed_state = await self._claim_specific_paused(program_id)
        if claimed_state is None:
            return

        # For new programs without origin backend, force assign to least loaded backend
        target_backend = None
        if claimed_state.origin_backend is None:
            target_backend = self.select_backend_for_new_program_default()
            logger.info(f"Force assigning new program {program_id} to {target_backend.url}")

        self._resume_program(claimed_state, target_backend=target_backend)

    def get_program_stats(self) -> Dict[str, Any]:
        """Get statistics about all programs."""
        reasoning = sum(1 for p in self.programs.values() if p.status == ProgramStatus.REASONING)
        acting = sum(1 for p in self.programs.values() if p.status == ProgramStatus.ACTING)
        paused = len(self.global_waiting_queue)
        marked = sum(1 for p in self.programs.values() if p.marked_for_pause)
        ready_waits = [
            self._ready_wait_seconds(info)
            for pid, info in self.global_waiting_queue.items()
            if info.ready_since is not None
            and (state := self.programs.get(pid)) is not None
            and state.status == ProgramStatus.REASONING
        ]
        gate_waits = [
            max(0.0, time.monotonic() - waiter.ready_since)
            for waiter in self._reservation_gate_waiters.values()
        ]
        reservation = self._active_capacity_reservation()
        
        # Per-backend stats
        paused_counts = self.get_paused_counts_by_backend()
        per_backend = {}
        for url, backend in self.backends.items():
            progs = self.get_programs_on_backend(url)
            per_backend[url] = {
                "total": len(progs),
                "reasoning": sum(1 for p in progs.values() if p.status == ProgramStatus.REASONING),
                "acting": sum(1 for p in progs.values() if p.status == ProgramStatus.ACTING),
                "paused": paused_counts.get(url, 0),
                "marked_for_pause": sum(1 for p in progs.values() if p.marked_for_pause),
                "future_paused_tokens": backend.future_paused_tokens,
            }
        
        return {
            "total": len(self.programs),
            "reasoning": reasoning,
            "acting": acting,
            "paused": paused,
            "marked_for_pause": marked,
            "ready_waiters": len(ready_waits) + len(gate_waits),
            "oldest_ready_wait_s": max(
                ready_waits + gate_waits, default=0.0),
            "capacity_reservation": (
                {
                    "program_id": reservation.program_id,
                    "backend": reservation.backend_url,
                    "required_tokens": reservation.required_tokens,
                    "age_s": max(
                        0.0, time.monotonic() - reservation.ready_since),
                }
                if reservation is not None else None
            ),
            "per_backend": per_backend,
        }

    # -------------------------------------------------------------------------
    # Request Proxying
    # -------------------------------------------------------------------------

    @staticmethod
    def extract_total_tokens(payload: Any) -> Optional[int]:
        """Extract total_tokens from the response."""
        if not isinstance(payload, dict):
            return None
        usage = payload.get("usage")
        if not isinstance(usage, dict):
            return None
        if "total_tokens" in usage:
            val = usage.get("total_tokens")
            if isinstance(val, (int, float)) and math.isfinite(val):
                return int(val)
        return None

    async def proxy_request(
        self,
        backend: BackendState,
        payload: Dict[str, Any],
        *,
        on_usage: Callable[[Optional[int], Optional[int], Optional[int], Optional[int]], Awaitable[None]] | None = None,
        on_first_token: Callable[[], None] | None = None,
        on_token: Callable[[], None] | None = None,
        on_token_progress: Callable[[int], None] | None = None,
        headers: Optional[Dict[str, str]] = None,
    ) -> Response:
        """Proxy request to a specific backend.

        Args:
            backend: Target backend
            payload: Request payload
            on_usage: Callback with (total_tokens, prompt_tokens, completion_tokens, cached_tokens)
            on_first_token: Callback when first token is received (streaming only)
            on_token: Callback for each token (streaming only)
            on_token_progress: Callback with delta token count at intervals (streaming only)
            headers: Extra headers forwarded upstream (e.g. X-Session-ID for
                SkyRL's session-affinity router)
        """
        url = backend.completions_url

        if payload.get("stream"):
            return await forward_streaming_request(
                self.client,
                url,
                payload,
                on_usage=on_usage,
                on_first_token=on_first_token,
                on_token=on_token,
                on_token_progress=on_token_progress,
                headers=headers,
            )
        else:
            return await forward_non_streaming_request(
                self.client,
                url,
                payload,
                on_usage=on_usage,
                headers=headers,
            )

    async def proxy_get(self, backend_url: str, path: str) -> Response:
        """Proxy a GET request to a backend."""
        url = f"{backend_url.rstrip('/')}{path}"
        return await forward_get_request(self.client, url)
