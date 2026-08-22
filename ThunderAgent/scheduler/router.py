"""Router with program state tracking - supports multiple backends."""
import asyncio
import json
import logging
import math
import time
from dataclasses import dataclass, field
from collections import deque
from typing import Any, Deque, Dict, List, NamedTuple, Optional, Callable, Awaitable, Tuple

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

# Queue-wait fallback throttle: at most FALLBACK_ADMISSIONS_PER_PASS
# admissions per burst, and at most one burst per FALLBACK_BURST_INTERVAL_S
# — a sustained ceiling of ~2 admissions/second however fast kicked
# reconcile passes chain. A deep pile of overdue waiters thus reaches the
# engine as a paced trickle instead of one slam (each admission re-loads up
# to a full context's KV; vLLM absorbs a couple at a time gracefully,
# kv 0.99 + a dozen at once forces preemption bursts). Internal,
# deliberately not flags.
FALLBACK_ADMISSIONS_PER_PASS = 2
FALLBACK_BURST_INTERVAL_S = 1.0

# Measured-KV admission (--measured-kv-admission) internals. STALE: a
# scrape older than this cannot vouch for the engine (the monitor polls
# every ~5s; 15s = three missed scrapes) — the measured path disables
# itself rather than admit on stale truth. PENDING: an admission's KV
# materializes over prefill seconds and is invisible to scrapes taken
# before that, so each admission is double-counted against measured room
# for this window (conservative: it may briefly count in both pending and
# the scrape once materialized — under-admission, never over-admission).
MEASURED_STALE_S = 15.0
# 45s, not one scrape interval: a TROUGH admits a whole wave, and the
# wave's aggregate prefill takes far longer than 15s to show in the gauge
# (live 2026-08-22, both measured runs: room re-granted mid-wave at 15s
# re-slammed kv 0.95-1.0 and booked the warmup ledger to 1.11-1.52x in
# minutes). The flat window is only the UPPER bound (stalled scrapes);
# an entry also expires once the latest scrape post-dates it by
# MEASURED_PENDING_MATERIALIZE_S — by then its prefill shows in the
# gauge and keeping the charge double-counts it (audit 2026-08-22
# finding 4: a flat 45s charge on EVERY admission shut the measured
# door entirely at ~1 admission/s of steady load — pending outgrew
# F x capacity with the engine half empty).
MEASURED_PENDING_WINDOW_S = 45.0
MEASURED_PENDING_MATERIALIZE_S = 15.0

# Ceiling on LEDGER overbooking through the measured path, as a fraction
# of capacity above 1.0. The measured gauge only sees active-request
# blocks, so it bounds nothing about the resident set: without this term
# the room re-granted every pending-window handed out unbounded bookings
# (audit 2026-08-22 finding 2: 7.2x capacity booked in 10 passes at a
# steady low gauge; live measured85-mc20 run: booked drifted 1.02 -> 1.09
# in ~15 min), repaid as one mass pause wave when the guard re-armed.
# The base MUST be the REAL ledger: a bound has to be monotone in the
# resident set, and a decayed base is not — a between-turn ACTING
# resident melts back toward zero weight, the ledger "repays" its own
# debt with nothing released, and the next pending window re-grants a
# full capacity (second governor audit 2026-08-22: 6.5x capacity booked
# in 9 cycles at a steady low gauge, repaid as a 49-program eviction
# wave — finding 2 reinstated verbatim).
# 0.30, not 0.15: under time-slicing the real ledger is STRUCTURALLY
# 1.05-1.15x — between-turn residents stay booked while the engine has
# already reclaimed their blocks into prefix/LMCache — so a 0.15 band
# left ~1% of capacity of admission room: the measured door choked, the
# ungoverned 45s fallback became the primary door, and the engine idled
# at kv 0.44-0.71 with 30+ programs queued in 45-300s tolls (live
# governor run 2026-08-22 15:39-16:35, real booked 1.07-1.14x
# throughout). 0.30 of a 2.04M-token backend is ~610k: the structural
# overbook plus a few whale programs of admission slack, and the
# largest single wave the re-armed guard can owe.
MEASURED_MAX_OVERBOOK = 0.30

# A small standing engine queue is HEALTHY, not backlogged. vLLM starts a
# queued prefill the instant blocks free, so holding a few requests at the
# engine keeps it fed across scheduler ticks; requiring waiting == 0 made
# every door slam shut on a single queued turn (live governor run
# 2026-08-22 15:39-16:35: the gauge idled at 0.44-0.71 between turn waves
# while 30+ programs queued behind 45-300s claim/fallback tolls). Above
# this depth the engine owes more prefill than its gauge can show — stop
# admitting. The waiting requests themselves are cheap on-GPU commitments:
# a re-entering turn prefills mostly from prefix/LMCache blocks (96% hit
# on the live runs), so 3 queued turns stage ~10-15k new tokens, not 3
# full contexts. STORM-GUARDED (second governor audit, defect 5): a vLLM
# preemption FREES the victim's blocks — the gauge DROPS — while parking
# its request in waiting with a full re-prefill owed that neither the
# gauge nor pending covers, so the trough a storm creates must not read
# as room. While the preemption counter advanced between the two most
# recent scrapes, ANY waiting > 0 is backlogged.
MEASURED_TARGET_WAITING = 3

# Floor on the measured-path price of a DIRECT (new-program) admission,
# as a fraction of engine capacity. A program with no history books
# total_tokens=0 + BUFFER_PER_PROGRAM = ~100 tokens, so the direct door's
# room check and pending charge were vacuous at cohort scale: 48 arrivals
# priced at 100 tokens each sailed through 2.03M of measured room in
# under a minute (live governor run 2026-08-22 15:39-15:44: gauge pinned
# 0.99, 631 engine preemptions of pure in-flight thrash, and the queue
# that storm built paid 45-300s tolls for the next half hour). The floor
# prices what an agent BECOMES — a mature DeepSWE context, ~3% of a
# 2.04M engine = ~61k — so a cold start self-throttles at ~F/frac (~28)
# programs per pending window and the rest follow in seconds as first
# turns complete. A production trickle (even a burst of ~25 unknown
# programs inside one scrape window) never reaches the floor's bite.
# Ledger-side checks keep the raw need: blind mode stays the rollback
# scheduler.
MEASURED_NEW_PROGRAM_FLOOR_FRAC = 0.03

# Extra measured headroom the claim OWNER may use above the general
# ceiling (a single bounded slam for the longest waiter; bulk admissions
# keep F). Live measured85-mc20 evidence (2026-08-22 02:20-02:50): owners
# needing 46-92k waited 135-240s drain-bound behind marked victims'
# in-flight requests while engine kv sat at 0.86 — physically enough room
# for the owner (0.86 + 46.7k/2.04M = 0.88 < 1.0) but above the uniform
# 0.85 ceiling. At F=0.85 the owner reaches 0.92; vLLM's own preemption
# threshold is ~1.0 and generation growth of ~30 running conversations is
# ~2.5k tok/s against the remaining 8% (~160k). The debt bound applies to
# the owner's room like everyone else's.
MEASURED_OWNER_CEILING_BONUS = 0.07

# Waiter aging (size policy). A queued program whose admission wait
# exceeds this is promoted ahead of the smallest-first restore order
# (oldest wait first), and while any such waiter is queued, measured
# admissions of YOUNG candidates stop creating ledger debt
# (max_overbook 0): ledger drains then reopen the ordinary door for the
# aged waiter instead of being consumed by fresh debt. Aged candidates
# keep the full debt band — their admission is the bounded rescue the
# band exists for. Live memory-claim-fix evidence (2026-08-22
# 11:35-11:55): smallest-first handed every trough's room to small
# programs while fat waiters aged into the 45s fallback / 60s claim
# tolls — 36 distinct programs paid 60-240s within 15 min while bulk
# p95 sat at 2.4s. With nobody aged this changes nothing: order and
# debt band are exactly the pre-aging scheduler.
AGED_WAITER_PROMOTE_S = 20.0

# Turn-level admission (--turn-level-admission). Seven live runs
# (2026-08-16..22, see Run-Ledger.md) located one root defect in the
# ledger scheduler: a RESIDENT program stays booked at its full
# conversation length between turns, when the engine has already freed
# its blocks into prefix/LMCache — measured booked-vs-gauge gaps of
# 25-104 percentage points, engines idling at 44-71% usage while 30+
# programs queued in 45-1200s admission lines, and every compensating
# mechanism (debt bands, claim fences, pause waves) computing from the
# same fiction. Under this mode the unit of admission is one TURN:
# a program books nothing between turns, and an arriving request is
# forwarded only if its full context fits under the measured ceiling
# (gauge + pending; no ledger term — the live turns ARE the occupancy).
# Queued turns release strictly oldest-first — no leapfrogging, which is
# the v2 whale-starvation bug — with one refinement: turns whose waits
# began inside the same TURN_WAVE_BUCKET_S window release
# largest-context first, because evicted whale KV is the most expensive
# thing in the system to rebuild (a 150-200k re-prefill) while a small
# context re-enters in ~1-2s at the measured 0.8+ hit rates.
TURN_TINY_FRAC = 0.005      # requests under 0.5% of capacity skip the queue
TURN_TINY_MAX_KV = 0.90     # ...unless the live-turn account is at the edge
# 0.95 -> 0.90 with the gauge term's removal (fifth audit, defect 4): the
# band above F is physical slack the tiny lane spends, and decode +
# estimate error have first claim on it now that no engine reading backs
# the account.
TURN_WAVE_BUCKET_S = 10.0


@dataclass
class PausedInfo:
    """Metadata for a paused program stored in the global paused pool."""
    program_id: str
    total_tokens: int
    paused_at: float
    origin_backend: Optional[str]  # None for new programs that haven't been assigned yet
    step_count: int
    # "cpu": demoted from a backend within the modeled DRAM budget — KV
    # plausibly still in that node's DRAM (LMCache); keeps origin affinity
    # and top promotion priority.
    # "waiting": discarded — new programs never admitted, plus demotions
    # denied CPU admission (budget full, or no budget configured); resumed
    # by most-free placement, full re-prefill.
    tier: str = "waiting"


@dataclass
class MemoryClaim:
    """The router-wide growing memory claim (at most one at any time).

    Held by the request-ready program that has waited longest for
    admission. The claim binds to one backend and protects
    ceil(need × (1 − 2^(−wait/halflife))) tokens of REAL free capacity
    there (never the decayed reading) from non-owner admissions, growing
    with the owner's wait toward its full requirement — so freed memory
    converts into a reservation gradually instead of being eaten chunk by
    chunk by smaller programs admitted behind the waiter. The protected
    amount is always recomputed live from the owner's current wait; this
    object only pins the owner, the target backend, and bookkeeping.
    """
    program_id: str
    backend_url: str
    started_at: float
    # Protected-level crossings (25/50/75/100% of need) already logged for
    # this claim — each is logged once, as a monotonic ratchet.
    milestones_logged: set = field(default_factory=set)


class ClaimSnapshot(NamedTuple):
    """One consistent read of the active claim: owner, target, and sizes."""
    claim: MemoryClaim
    state: Program
    backend: BackendState
    need: int
    wait_s: float
    protected: int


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
        require_capacity: bool = True,
        memory_claim: float = 5.0,
        memory_claim_halflife: float = 5.0,
        memory_claim_victim_grace: float = 0.0,
        queue_wait_fallback: float = 0.0,
        measured_kv_admission: float = 0.0,
        turn_level_admission: bool = False,
        turn_decode_allowance: int = 8192,
    ) -> None:
        if victim_policy not in ("size", "idleness"):
            raise ValueError(f"victim_policy must be 'size' or 'idleness', got {victim_policy!r}")
        # All three claim thresholds use the negated >= form so NaN fails
        # too (any comparison with NaN is False).
        if not (memory_claim >= 0.0 and math.isfinite(memory_claim)):
            raise ValueError(
                f"memory_claim must be finite and >= 0, "
                f"got {memory_claim!r}")
        if not (memory_claim_halflife >= 0.0 and math.isfinite(memory_claim_halflife)):
            raise ValueError(
                f"memory_claim_halflife must be finite and >= 0, "
                f"got {memory_claim_halflife!r}")
        if not (memory_claim_victim_grace >= 0.0
                and math.isfinite(memory_claim_victim_grace)):
            raise ValueError(
                f"memory_claim_victim_grace must be finite and >= 0, "
                f"got {memory_claim_victim_grace!r}")
        if not (queue_wait_fallback >= 0.0
                and math.isfinite(queue_wait_fallback)):
            raise ValueError(
                f"queue_wait_fallback must be finite and >= 0, "
                f"got {queue_wait_fallback!r}")
        # Negated form again so NaN fails; a ceiling above 1.0 would aim
        # admissions past the engine's whole KV pool.
        if turn_level_admission and not measured_kv_admission > 0:
            # Fail fast: without a measured ceiling the gate would read
            # blind forever and the flag would be silently inert (fourth
            # audit, low finding).
            raise ValueError(
                "--turn-level-admission requires --measured-kv-admission"
                " > 0 (the ceiling every turn is gated against)")
        if not (turn_decode_allowance >= 0
                and math.isfinite(turn_decode_allowance)):
            raise ValueError(
                f"turn_decode_allowance must be finite and >= 0, "
                f"got {turn_decode_allowance!r}")
        if not (0.0 <= measured_kv_admission <= 1.0):
            raise ValueError(
                f"measured_kv_admission must be in [0, 1], "
                f"got {measured_kv_admission!r}")
        # "size": smallest-context-first (ThunderAgent paper). "idleness":
        # MORI-style — pause the most idle, resume the least idle, with
        # context size as tie-break.
        self.victim_policy = victim_policy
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

        # Growing memory claim (see MemoryClaim). `memory_claim` is the
        # MASTER SWITCH and the activation threshold in one flag
        # (--memory-claim W). 0 disables the feature entirely: no wait
        # clock is kept, no claim ever starts, and admission behavior is
        # identical to the no-claim scheduler. W > 0: a claim only starts
        # once its owner has waited >= W seconds, and ends at the
        # waiter-cancellation that leaves only younger survivors (enforced
        # at those transitions, never from a clock read — see
        # _claim_eligible). Below the threshold the scheduler is the plain
        # greedy scheduler: no floor, no demotion, no fast path. The wait
        # CLOCK still runs from the true queue time, so at activation
        # protected(w) starts from the full wait, not zero. (This is the
        # threshold in seconds — distinct from self._claim, the live claim
        # object.)
        self.memory_claim = memory_claim
        # Fence shape. halflife > 0: the protected floor GROWS as
        # ceil(need x (1 - 2^(-w/halflife))); the ceil closes the
        # asymptote at w ~ halflife*log2(need) (~85s for a 126k-token
        # owner at halflife 5), so the full requirement is protected in
        # bounded time with no separate snap parameter. halflife 0: the
        # fence is FULL-SIZE from the moment the claim starts
        # (protected = need immediately). The kill switch no longer lives
        # here — it moved to `memory_claim` above.
        self.memory_claim_halflife = memory_claim_halflife
        # Victim grace window for CLAIM demotions: a program that entered
        # ACTING less than this many seconds ago may not be evicted to
        # make room for a claim owner. Rationale (measured on DeepSWE C48,
        # 2026-08-21): tool gaps are ~0.2s at the median and 98% are under
        # 5s, so an "idle tool-caller" is almost always a fraction of a
        # second from its next request — evicting it just converts a
        # resident with an instant return into the NEXT queued claimant
        # (each rescue manufactured the next starving program; the cascade
        # held claims active ~69% of wall time). Genuinely-away programs
        # (long tool calls) stay evictable. Applies ONLY to the claim
        # demotion path (_claim_demote_to_admit); the negative-capacity
        # thrash guard (_pause_until_safe) is untouched.
        # 0 (default) = no grace (previous behavior).
        self.memory_claim_victim_grace = memory_claim_victim_grace
        # Queue-wait fallback (--queue-wait-fallback): a hard ceiling on
        # router-side queueing. Any request-ready queued program that has
        # waited longer than this many seconds is admitted under the
        # DECAYED ledger — the plain greedy (v2) admission rule — bypassing
        # the claim floor and the claim owner's strict real-free test.
        # Rationale (grace3 run, 2026-08-21): the strict-real claim path
        # wedged with the GPU 40% empty — the REAL ledger booked
        # grace-protected long-idlers at full weight for KV the engine had
        # already offloaded, so owners waited 150-230s against books that
        # said full while the silicon sat empty. The decayed reading is
        # exactly the signal that discounts those idle holds. Throttled to
        # FALLBACK_ADMISSIONS_PER_PASS per pass; an admitted owner's claim
        # ends satisfied (in _resume_program). This generalizes the 1800s
        # force-resume in _wait_for_resume, which remains as the ultimate
        # capacity-blind backstop. 0 (default) = off.
        self.queue_wait_fallback = queue_wait_fallback
        self.fallback_admissions: int = 0
        self._fallback_last_burst: float = 0.0
        # Owner fast-path pacer (governor audit 2026-08-22 finding 1):
        # ending a claim kicks a reconcile, and the next pass can hand
        # the claim to the next overdue waiter immediately — chained
        # passes admitted 20 owners / 1M tokens into a gauge-0.95 engine
        # in 9ms. When the governor makes the claim the only open door,
        # that unpaced drain IS the preemption wave. One owner admission
        # per FALLBACK_BURST_INTERVAL_S bounds it (~1/s), matching the
        # fallback valve's pacing rationale.
        self._owner_last_admit: float = 0.0
        # --measured-kv-admission F (0 = off): admission may also pass on
        # the ENGINE's measured KV usage — room = F x capacity - measured
        # used - recently-admitted pending — taken as max() with the
        # booking-ledger reading in _resume_capacity. The ledgers book each
        # resident's full conversation KV, but vLLM only counts
        # active-request blocks (reclaimable prefix blocks read as free),
        # so under long-context loads the books say full while the engine
        # runs 60-85% (2026-08-22 run: booked 0.99, engine kv 0.57-0.84,
        # 17 running of 48 users). F is the utilization ceiling the
        # override aims at, NOT a target the router drives to: admissions
        # through it stop the moment measured use + pending crosses
        # F x capacity, and the path disables itself entirely on stale
        # metrics or a non-empty engine waiting queue (see _measured_room).
        self.measured_kv_admission = measured_kv_admission
        self.measured_admissions: int = 0
        # Turn-level admission (see the TURN_* constants): requires a
        # measured ceiling to gate against; without one the flag is inert
        # and the ledger scheduler runs unchanged.
        self.turn_level_admission = bool(turn_level_admission)
        self.turn_decode_allowance = int(turn_decode_allowance)
        self.turn_holds: int = 0  # arriving turns held at the gate
        # Per-backend (admit_time, need_tokens) of recent admissions whose
        # KV the next scrape may not include yet; summed into pending for
        # MEASURED_PENDING_WINDOW_S (see _measured_pending_sum).
        self._measured_pending: Dict[str, Deque[Tuple[float, int]]] = {}
        # Aged-waiter scan memo (see _aged_waiter_present) and the count
        # of admissions that happened past AGED_WAITER_PROMOTE_S — every
        # aged resume is a wait the aging machinery existed to shorten,
        # so this trending toward zero is the feature working.
        self._aged_check_ts: float = 0.0
        self._aged_check_val: bool = False
        self.aged_resumes: int = 0
        self._claim: Optional[MemoryClaim] = None
        # Observability counters (spec: claims started / satisfied / total
        # seconds a claim was active). claims_active_seconds accumulates
        # over ENDED claims; get_memory_claim_stats adds the live claim's
        # ongoing duration when reporting.
        self.claims_started: int = 0
        self.claims_satisfied: int = 0
        self.claims_active_seconds: float = 0.0
        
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
        # Stop the weight sync watchdog if running
        if self._weight_sync_watchdog is not None:
            self._weight_sync_watchdog.cancel()
            try:
                await self._weight_sync_watchdog
            except asyncio.CancelledError:
                pass
            self._weight_sync_watchdog = None

        # Stop the scheduler and maintenance tasks
        self._scheduler_stop = True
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

    def _select_backend_for_new_program(
        self, estimated_tokens: int = 0, state: Optional[Program] = None,
    ) -> Optional[str]:
        """Select a backend for a new program (TR mode only).

        This function is only called when scheduling_enabled=True.

        Args:
            estimated_tokens: Estimated token count for the new program
            state: The arriving program, for the memory-claim owner
                exemption. Defense in depth: with eligibility requiring
                PAUSED, a claim owner is always queued and its requests
                never take this direct path today — but if eligibility is
                ever widened again, the floor must not block the owner's
                own admission.

        Returns:
            backend_url if can assign directly (queue empty + has capacity)
            None if should wait in queue
        """
        from ..backend.state import BUFFER_PER_PROGRAM

        if self.turn_level_admission:
            return self._select_backend_for_new_program_turn(estimated_tokens)

        # Memory-claim floor for direct admissions: on the claim's target, a
        # non-owner may only be admitted into free memory ABOVE the claim —
        # real free capacity after the admission must still cover
        # protected(w). Other backends are unaffected. (The fairness gate
        # below already blocks direct admission whenever a request-ready
        # QUEUED program exists; this floor also covers owners that are not
        # queued, e.g. one waiting only at the weight-sync barrier.)
        claim_snap = self._claim_snapshot()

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
        required_capacity = estimated_tokens + BUFFER_PER_PROGRAM

        for backend in self.backends.values():
            if not backend.healthy:
                continue
            if backend.url in claimed:
                continue  # a queued CPU-tier program has priority here
            if backend.remaining_capacity() < required_capacity:
                continue  # Not enough capacity for this program
            # Measured governor: the direct door is where a 48-program
            # warmup lands in one slam, and the real ledger says nothing
            # about the engine's gauge (live aged-waiter run 2026-08-22:
            # +144 preemptions in warmup minute 5 through this door at
            # gauge 0.92+). With a healthy gate, engine truth must also
            # fit the admission; backlogged admits nobody; blind keeps
            # the pure-ledger rule. The claim owner is exempt, mirroring
            # the floor check below (defense in depth: eligibility keeps
            # owners PAUSED today, but the docstring's promise that
            # nothing here blocks the owner's own admission must hold).
            is_owner = (claim_snap is not None and state is not None
                        and state.program_id == claim_snap.claim.program_id)
            if not is_owner:
                gate = self._measured_gate(backend)
                if gate == "backlogged":
                    continue
                if (gate == "healthy"
                        and self._measured_room(backend)
                            < self._measured_direct_need(
                                backend, required_capacity)):
                    continue
            if (claim_snap is not None
                    and backend.url == claim_snap.claim.backend_url
                    and (state is None
                         or state.program_id != claim_snap.claim.program_id)
                    and backend.remaining_capacity() - required_capacity
                        < claim_snap.protected):
                continue  # would dip real free below the claim's floor
            if backend.active_program_tokens < min_tokens:
                min_tokens = backend.active_program_tokens
                best_backend = backend

        return best_backend.url if best_backend else None

    def _select_backend_for_new_program_turn(
            self, estimated_tokens: int) -> Optional[str]:
        """TURN-mode direct door, mirroring _turn_gate_holds for a NEW
        program. The ledger's remaining_capacity() is not consulted on a
        healthy backend (between-turn residents keep their full-context
        bookings and exhaust it early in any oversubscribed run — the
        fiction this mode exists to drop) and neither is _measured_room,
        whose gauge term ratchets (see _turn_room). A tiny new program
        (TURN_TINY_FRAC) rides the same budgeted fast lane as a tiny
        resident turn — the interactive-"hi" path must work for a FRESH
        conversation too, which is the one every live probe actually
        opened — and that lane is the one sanctioned fairness exception.
        Everything else queues whenever a request-ready program waits,
        and otherwise must fit the pending-only room. Blind backends
        keep the pure-ledger rule (rollback behavior); backlogged
        admits nobody."""
        from ..backend.state import BUFFER_PER_PROGRAM
        ctx_required = estimated_tokens + BUFFER_PER_PROGRAM
        required = ctx_required + self.turn_decode_allowance
        now = time.time()
        ready_waiting = False
        for pid in self.global_waiting_queue:
            waiting = self.programs.get(pid)
            if (waiting is not None
                    and waiting.status == ProgramStatus.REASONING):
                ready_waiting = True
                break
        best_backend = None
        min_tokens = float("inf")
        for backend in self.backends.values():
            if not backend.healthy:
                continue
            gate = self._measured_gate(backend, now)
            if gate == "backlogged":
                continue
            if gate == "blind":
                # pure-ledger rollback rule prices what the ledger books
                if (ready_waiting
                        or backend.remaining_capacity() < ctx_required):
                    continue
            else:
                capacity = backend.cache_config.total_tokens_capacity
                # classification by context, budget spent at full price
                # (mirrors _turn_gate_holds)
                tiny = (ctx_required <= TURN_TINY_FRAC * capacity
                        and required <= TURN_TINY_MAX_KV * capacity
                            - self._measured_pending_sum(backend.url, now))
                if not tiny:
                    if ready_waiting:
                        continue
                    if self._turn_room(backend, now) < required:
                        continue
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

    async def admit_request(self, program_id: str, state: Program, payload: Dict[str, Any]) -> bool:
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
        ok = await self.update_program_before_request(program_id, state, payload)
        if ok:
            # Always counted (the idle lease, concurrent-arrival accounting,
            # and the ACTING-transition barrier rely on it). The router-global
            # counter moves in lockstep but outlives program deletion (release
            # while in flight) — the quiescence poll reads it.
            state.in_flight += 1
            self.requests_in_flight += 1
        return ok

    async def update_program_before_request(self, program_id: str, state: Program, payload: Dict[str, Any]) -> bool:
        """Update program state before sending request to vLLM.

        If scheduling_enabled=False (default mode): pure proxy, no capacity checks.
        If scheduling_enabled=True (tr mode): wait for scheduler to resume if PAUSED.

        Returns: True if can proceed
        """
        # Memory-claim wait clock: _admission_flow registers ONE wait-start
        # timestamp for this request the first time it actually blocks
        # (weight-sync barrier or resume queue) and keeps it across both
        # waits, so barrier time counts toward the same continuous wait.
        # This wrapper removes exactly that timestamp on every exit —
        # admission, refusal, error, or cancellation — so a sibling's (or a
        # future request's) wait is never inherited from a dead request.
        wait_token: List[object] = []
        try:
            ok = await self._admission_flow(program_id, state, payload, wait_token)
        except BaseException:
            self._claim_wait_end(state, wait_token, admitted=False)
            raise
        self._claim_wait_end(state, wait_token, admitted=ok)
        return ok

    def _claim_wait_begin(self, state: Program, wait_token: List[object]) -> None:
        """Register this request's wait-start timestamp (once per request).

        The wait clock feeds BOTH the memory claim and the queue-wait
        fallback, so it runs when either is enabled (audit 2026-08-22: it
        was gated on the claim alone, which silently disabled
        --queue-wait-fallback in the --memory-claim 0 rollback config).
        With both features off no clock is kept, keeping disabled behavior
        identical to the no-claim scheduler.
        """
        if not self._wait_clock_enabled or wait_token:
            return
        token = object()
        wait_token.append(token)
        state.wait_starts[token] = time.time()

    def _claim_wait_end(self, state: Program, wait_token: List[object],
                        admitted: bool) -> None:
        """Remove this request's wait-start timestamp and settle the claim.

        Removes ONLY this request's own entry. If the program owns the
        active claim and this was its last live waiting request, the claim
        ends here: satisfied when the request was admitted (e.g. an ACTIVE
        program's request held only at the weight-sync barrier — no resume
        pass runs for it), abandoned when it was cancelled, errored, or
        refused. Owners admitted through _resume_program end their claim
        there instead, before their waiter coroutines run.

        Deliberately NOT handled here: a cancellation that leaves only
        survivors younger than the --memory-claim threshold. Ending the
        claim at that event (as this hook once did) could fire between
        _claim_enforce_headroom's demotions and _greedy_resume's placement
        in the same reconcile — the awaited lock yields control there —
        and a claim that dies in that window orphans the demotions: the
        freed room goes to whichever candidate the claim-less pass picks
        (audit 2026-08-22, a demote-without-placing variant of the mixed-
        clock bug). The under-threshold owner is instead ended by
        _update_claim's backstop at the START of the next pass, before any
        demotion; until then the claim persists with a small protected
        level (the survivor's own short wait drives the curve).
        """
        if not wait_token:
            return
        started = state.wait_starts.pop(wait_token[0], None)
        wait_token.clear()
        claim = self._claim
        # Identity check, not just the id string: a stale waiter of a
        # released-and-RECREATED program must not end the claim the new
        # object earned (the old object's empty wait_starts says nothing
        # about the live program's waiters).
        if (claim is not None and claim.program_id == state.program_id
                and self.programs.get(state.program_id) is state):
            if not state.wait_starts:
                total = (time.time() - started) if started is not None else None
                self._end_claim(satisfied=admitted, total_wait=total,
                                reason="" if admitted else "last waiting request gone")

    async def _admission_flow(self, program_id: str, state: Program,
                              payload: Dict[str, Any],
                              wait_token: List[object]) -> bool:
        """Body of update_program_before_request; see its docstring.

        The wrapper owns wait-clock cleanup; this flow only registers the
        timestamp at the points where the request actually blocks.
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
            # Wait clock starts here: barrier time counts toward the
            # program's admission wait (the tool call factually ended at
            # arrival, and from the client's view the request is waiting).
            self._claim_wait_begin(state, wait_token)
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
                    logger.info(
                        f"Client for program {program_id} disconnected at "
                        f"weight-sync barrier; releasing")
                    # expected_state: if the id was released and RECREATED
                    # while this waiter was parked, releasing by name would
                    # delete the new program out from under its client.
                    await self.release_program(program_id, expected_state=state)
                raise
            finally:
                state.waiters -= 1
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
        if state.in_flight > 0 or state.waiters > 0:
            # A sibling request on the same program_id is still live — either
            # decoding (in_flight) or queued for resume (waiters; it counted
            # its tokens before blocking, and in_flight only increments after
            # the queue wait completes) — so never lower the live reservation
            # (a small sub-request must not shrink the parent's). Still an
            # underestimate — concurrent branches' unique suffixes are
            # additive in the KV cache while max() keeps only the largest.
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
        # Set when this request was released by the scheduler in Step 1:
        # its release WAS its turn admission (charged against pending),
        # so the Step-3 turn gate must not re-price it against itself.
        admitted_by_scheduler = False
        # Step 1: Handle PAUSED programs (wait for resume)
        # Note: waiting_event is created in _pause_program and cleared in _resume_program.
        # If waiting_event is not None, the program is still PAUSED and we must wait.
        # Set status to REASONING before waiting so the scheduler sees the correct
        # priority: REASONING programs (pending request) > ACTING programs (idle).
        if state.waiting_event is not None:
            state.status = ProgramStatus.REASONING
            state.acting_since = None
            # Registered BEFORE the waiter kick inside the wait, so the
            # kicked reconcile already sees this request's wait. A request
            # that already waited at the barrier keeps its original
            # timestamp (begin is once-per-request).
            self._claim_wait_begin(state, wait_token)
            await self._wait_for_resume_or_release(program_id, state)
            if self.programs.get(program_id) is not state:
                # Released while queued (explicit /programs/release): the
                # release set the shared waiting_event, waking us into a
                # torn-down program. Refuse rather than proxying outside
                # scheduler accounting; a retry recreates the program.
                return False
            # After _wait_for_resume returns, _resume_program has been called which:
            # - Registered program with target backend
            # - Set state.state = ACTIVE
            # - Cleared waiting_event = None
            # Fall through to Step 3
            admitted_by_scheduler = True
        
        # Step 2: Handle new programs (assign backend or queue)
        if is_new_program and state.backend_url is None:
            backend_url = self._select_backend_for_new_program(state.total_tokens, state)
            if backend_url:
                # Direct assignment: register program with backend
                state.backend_url = backend_url
                backend = self.backends[backend_url]
                backend.register_program(program_id, state)
                from ..backend.state import BUFFER_PER_PROGRAM
                raw_need = state.total_tokens + BUFFER_PER_PROGRAM
                claim_snap = self._claim_snapshot()
                if (claim_snap is not None
                        and claim_snap.claim.program_id == program_id):
                    # owner exemption mirrors the door's is_owner
                    # carve-out: the check never priced the floor for
                    # the owner, so the charge must not either
                    admit_need = raw_need
                else:
                    admit_need = self._measured_direct_need(backend,
                                                            raw_need)
                self._measured_note_admission(
                    backend, admit_need,
                    key=(program_id if self.turn_level_admission else None))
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
                self._claim_wait_begin(state, wait_token)
                await self._wait_for_resume_or_release(program_id, state)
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

        # Turn-level admission: a resident's next turn must also fit the
        # measured ceiling — this unconditional pass is where every
        # 2026-08-22 warmup slam entered the engine (48 residents' turns
        # forwarded with no check while the gauge climbed to 0.99).
        # A request the scheduler just released skips the gate (its
        # pending charge would double-count against itself).
        if not admitted_by_scheduler and self.turn_level_admission:
            queued = False
            if self._turn_gate_holds(backend, state):
                self._pause_program(program_id, state)
                if state.waiting_event is not None:
                    queued = True
                    self.turn_holds += 1
                    self._claim_wait_begin(state, wait_token)
                    await self._wait_for_resume_or_release(program_id,
                                                           state)
                    if self.programs.get(program_id) is not state:
                        # Released while queued: refuse instead of
                        # proxying outside scheduler accounting (Step 1).
                        return False
                # else: the pause was refused (a sibling raced in and
                # holds live work, or a barrier waiter is still
                # counted) — still registered; proceed, but CHARGED
                # like any other pass (fifth audit, defect 7: the
                # refused-pause fallthrough forwarded ungated AND
                # uncharged).
            if (not queued and self.measured_kv_enabled
                    and state.in_flight == 0):
                # The PASS is an admission and must charge pending like
                # any other door (fourth audit, defect 1: uncharged
                # passes let every turn arriving inside one scrape
                # window see the same room — the double-grant hole of
                # governor-audit finding 4, reopened). Keyed by program
                # so the charge is dropped the moment the turn
                # finalizes. A resumed waiter was charged by
                # _resume_program (queued=True skips this); siblings
                # (in_flight > 0) add only decode growth — their shared
                # context is already charged by the program's live
                # pending entry.
                self._measured_note_admission(
                    backend, self._turn_need(state.total_tokens),
                    key=program_id)

        state.status = ProgramStatus.REASONING
        state.acting_since = None
        return True

    def update_program_after_request(
        self, program_id: str, state: Program, total_tokens: int, prompt_tokens: int = 0,
        cached_tokens: Optional[int] = None,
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
        # Turn-level mode: the finalizing turn's pending charge is repaid
        # here — the engine has freed (or is freeing) its blocks, and
        # keeping the charge for the full materialize window turns
        # pending into a one-way ratchet that caps release throughput at
        # F*capacity per window regardless of the engine (fourth audit,
        # defect 2: gauge 0.000, gate healthy, 24 clients queued, zero
        # admissions). Before the identity check: an orphaned program's
        # KV is freed too. ONLY on the last live request (fifth audit,
        # defect 2: the app layer decrements in_flight before calling
        # here, and an uncharged sibling admitted through the
        # in_flight>0 bypass still holds the program's context — its
        # first-finalizing sibling must not erase the account while it
        # decodes).
        if self.turn_level_admission and state.in_flight == 0:
            self._measured_pending_drop(program_id, state.backend_url)

        if self.programs.get(program_id) is not state:
            # The program was released (or replaced) while this request was
            # in flight; the orphan object must not touch live accounting.
            # If the release left a retired capacity reservation, drop it
            # once the last in-flight request has finalized (the app layer
            # decrements in_flight before calling here).
            self._finalize_retired_reservation(state)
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
        if prompt_tokens > 0 and state.context_len > 0:
            current_ratio = state.context_len / prompt_tokens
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
        if state.in_flight > 0 or state.waiters > 0:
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

    async def rollback_abandoned_admission(self, program_id: str, state: Program) -> None:
        # Turn-level mode: repay the abandoned turn's pending charge —
        # its KV never materializes (see update_program_after_request).
        # ONLY with no live sibling (fifth audit, defect 3: an abandoned
        # request admitted through the in_flight>0 bypass was never
        # charged, and repaying "its" charge here erased a still-
        # decoding request's account).
        if self.turn_level_admission and state.in_flight == 0:
            self._measured_pending_drop(program_id, state.backend_url)
        return await self._rollback_abandoned_admission_body(program_id,
                                                             state)

    async def _rollback_abandoned_admission_body(
            self, program_id: str, state: Program) -> None:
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
        if self.programs.get(program_id) is not state:
            # Released while abandoned: mirror the orphan finalization.
            self._finalize_retired_reservation(state)
            return
        if state.in_flight == 0 and state.waiters == 0:
            await self.release_program(program_id, expected_state=state)
            return
        self.update_program_after_request(
            program_id, state, state.total_tokens, 0)

    def update_program_tokens_streaming(self, state: Program, delta_tokens: int) -> None:
        """Update program tokens incrementally during streaming.
        
        Called periodically (e.g., every 20 tokens) during streaming to
        update the token counts in real-time. The program is in REASONING
        state during streaming.

        Args:
            state: The program state
            delta_tokens: Number of new tokens since last update
        """
        # Just update program's total_tokens - backend stats are computed from program state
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
                    state.retired_tokens = state.total_tokens
                    backend.retired_tokens += state.retired_tokens
                    backend.retired_count += 1
                backend.unregister_program(program_id)

            # Clear mark if was marked (subtract the pledged snapshot, not the
            # possibly-drifted current total)
            if backend and state.marked_for_pause:
                backend.future_paused_tokens -= state.marked_tokens
                state.marked_tokens = 0
                if backend.future_paused_tokens < 0:
                    backend.future_paused_tokens = 0
                state.marked_for_pause = False

            state.state = ProgramState.TERMINATED

            # Remove from programs dict
            self.programs.pop(program_id, None)

            # A released owner's claim ends immediately (spec: release is a
            # claim-lifecycle end); the next-longest waiter may then start a
            # fresh claim from its OWN wait time.
            if self._claim is not None and self._claim.program_id == program_id:
                self._end_claim(satisfied=False, total_wait=state.wait_seconds(),
                                reason="owner released")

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
    # Growing Memory Claim
    #
    # The request-ready program that has waited longest for admission holds
    # a claim: an amount of REAL free capacity on one backend that non-owner
    # admissions must leave untouched. protected(w) grows from 0 with the
    # owner's wait w toward its full requirement, so waiting converts into
    # reserved memory gradually — non-owners may only take real free
    # capacity ABOVE the protected level (rarely available under
    # demote-to-admit), and the owner is admitted the moment real
    # free capacity covers its full need. All claim arithmetic uses
    # remaining_capacity() (real free, with in-flight and retired holds
    # counted); remaining_capacity_with_decay() is never consulted for any
    # claim-related check.
    # -------------------------------------------------------------------------

    @property
    def memory_claim_enabled(self) -> bool:
        """Whether the memory-claim feature is active.

        --memory-claim 0 disables it entirely — no wait clock is kept and
        no claim ever starts, so admission behavior is identical to the
        no-claim scheduler. The claim is a tr-mode (capacity scheduling)
        mechanism; default mode has no admission waits to convert.
        """
        return self.scheduling_enabled and self.memory_claim > 0

    @property
    def _wait_clock_enabled(self) -> bool:
        """The admission wait clock feeds the claim, the queue-wait
        fallback, AND the turn-release ordering; it runs when any
        consumer is on."""
        return self.scheduling_enabled and (
            self.memory_claim > 0 or self.queue_wait_fallback > 0
            or self.turn_level_admission)

    @property
    def measured_kv_enabled(self) -> bool:
        """Whether measured-KV admission is active (--measured-kv-admission
        0 disables it: no pending is recorded and every reading is the
        pure ledger, identical to the pre-feature scheduler)."""
        return self.scheduling_enabled and self.measured_kv_admission > 0

    def _measured_pending_sum(self, url: str, now: float,
                              scrape_ts: Optional[float] = None) -> float:
        """Tokens admitted to `url` recently enough that the latest scrape
        may not include their KV yet; prunes expired entries in place.
        An entry expires at the flat window, or as soon as the scrape at
        `scrape_ts` post-dates it by MEASURED_PENDING_MATERIALIZE_S
        (its KV is in the gauge by then; the charge would double-count).
        With scrapes stalled (scrape_ts old or None) only the flat
        window prunes — the blind interval keeps the full charge.

        TURN-LEVEL mode: pending is not a scrape-lag stopgap, it is the
        occupancy account itself (_turn_room has no gauge term), so an
        entry must live exactly as long as its turn: dropped at finalize
        (_measured_pending_drop), never by scrape age — a whale decoding
        past the window would otherwise vanish from the account mid-turn
        and re-open room the engine does not have. The flat window prunes
        only entries whose program has no request in flight (or is gone):
        a lost finalize, not a live turn."""
        dq = self._measured_pending.get(url)
        if not dq:
            return 0.0
        cutoff = now - MEASURED_PENDING_WINDOW_S
        if self.turn_level_admission:
            # Lost-finalize backstop. A program counts as live while it
            # has a request in flight OR a granted waiter that has not
            # yet forwarded (fifth audit, defect 5: a released turn is
            # counted by `waiters` until admit_request commits, and a
            # weight-sync barrier longer than the window erased a whole
            # released wave from the account mid-grant).
            for entry in [e for e in dq if e[0] < cutoff]:
                key = entry[2] if len(entry) > 2 else None
                prog = self.programs.get(key) if key is not None else None
                if prog is None or (prog.in_flight == 0
                                    and prog.waiters == 0):
                    dq.remove(entry)
            return float(sum(entry[1] for entry in dq))
        if scrape_ts is not None:
            cutoff = max(cutoff, scrape_ts - MEASURED_PENDING_MATERIALIZE_S)
        while dq and dq[0][0] < cutoff:
            dq.popleft()
        return float(sum(entry[1] for entry in dq))

    def _measured_pending_drop(self, key: str,
                               url: Optional[str] = None) -> None:
        """Drop the pending charge keyed to `key` (a program_id) —
        called when the keyed turn FINALIZES (fourth audit, defects 1-2:
        without release-on-finalize, pending is a one-way ratchet that
        caps system-wide turn throughput at F*capacity per materialize
        window and holds phantom charges for KV the engine has provably
        freed; the time-based expiry stays as the backstop for lost
        finalizes).

        NEWEST match first (fifth audit, defect 1): finalize repays the
        entry of the turn that just ended, so a LEAKED older entry — a
        charge whose waiter was cancelled before forwarding — keeps its
        original timestamp and the 45s backstop reaps it. Oldest-first
        repayment shielded the leak behind every later turn of the same
        program: each finalize removed the stale entry and left the
        fresh one as the phantom, restarting the clock forever, and ~10
        leaked whales would pin pending above F on an idle engine — the
        exact livelock this mode replaced. `url` scopes the repayment
        to the finalizing turn's backend (defect 8a: after a
        pause/resume migration a global scan could repay the wrong
        replica's entry); other backends are searched only as a
        fallback for charges recorded before a move."""
        dqs = []
        primary = self._measured_pending.get(url) if url is not None else None
        if primary is not None:
            dqs.append(primary)
        dqs.extend(dq for u, dq in self._measured_pending.items()
                   if dq is not primary)
        for dq in dqs:
            for entry in reversed(dq):
                if len(entry) > 2 and entry[2] == key:
                    dq.remove(entry)
                    return

    def _measured_guard_ceiling(self) -> float:
        """The gauge level above which the overbooking guard re-arms (and
        up to which the claim owner may slam): F + the owner bonus. The
        hysteresis band between F and this keeps the guard from converting
        every gauge crossing of F into a pause wave — admissions already
        stopped at F, so the band coasts: no admits, no evictions, the
        engine drains on its own (live measured85-mc20 evidence: guard
        waves at every 0.85 crossing put 32 of 49 programs into
        pause/resume rotation and doubled median TTFT)."""
        return min(1.0,
                   self.measured_kv_admission + MEASURED_OWNER_CEILING_BONUS)

    def _measured_debt_allowance(self, backend: BackendState) -> float:
        """Ledger overbooking tolerated while a fresh scrape vouches for
        the engine: MEASURED_MAX_OVERBOOK x capacity, else 0. Pausing
        residents frees BOOKINGS, never gauge blocks (a paused ACTING
        program's blocks were already reclaimable), so draining the books
        all the way to capacity buys no engine relief — it only rotates
        programs. The allowance keeps _pause_until_safe from repairing
        fiction the admission-side debt bound already caps."""
        if not self.measured_kv_enabled or backend.cache_config is None:
            return 0.0
        if self._measured_gate(backend) == "blind":
            return 0.0  # stale/missing scrape: full ledger repair
        # 'backlogged' keeps the band (governor audit 2026-08-22 finding
        # 5): a preemption storm sets waiting>0, and withdrawing the
        # allowance at that exact edge made the guard mass-pause
        # actively-decoding residents INTO the storm — pausing frees
        # bookings, never gauge blocks, so it amplified the backlog it
        # was reacting to. A fresh scrape still vouches for the debt
        # bound reasoning either way.
        return MEASURED_MAX_OVERBOOK * backend.cache_config.total_tokens_capacity

    def _measured_note_admission(self, backend: BackendState, need: int,
                                 now: Optional[float] = None,
                                 key: Optional[str] = None) -> None:
        """Record an admission against measured room for the pending
        window. Called on EVERY path that books new KV while the feature
        is on — _resume_program AND the direct new-program assignment
        (audit finding 4: unpended direct admissions let measured room
        double-grant inside one scrape window). Prunes expired entries at
        append time (audit finding 6: a backend whose gate stayed closed —
        engine backlog — never reached the lazy pruner in
        _measured_pending_sum and grew one tuple per admission forever)."""
        if not self.measured_kv_enabled:
            return
        if now is None:
            now = time.time()
        metrics = backend.latest_metrics
        scrape_ts = metrics.timestamp if metrics is not None else None
        self._measured_pending_sum(backend.url, now, scrape_ts)  # prune
        self._measured_pending.setdefault(
            backend.url, deque()).append((now, need, key))

    def _measured_direct_need(self, backend: BackendState,
                              required: int) -> int:
        """Measured-path price of a DIRECT (new-program) admission:
        at least MEASURED_NEW_PROGRAM_FLOOR_FRAC of engine capacity
        (see the constant's comment — a no-history program's raw need
        is ~BUFFER_PER_PROGRAM, which made the direct door's room check
        and pending charge vacuous at cohort scale). Used by BOTH the
        direct door's room comparison and the direct branch's
        _measured_note_admission so the check and the charge agree.
        Returns the raw need unless the gate is HEALTHY: on any other
        gate the direct door never priced the floor (blind is the
        pure-ledger rollback path), so the charge must not book its
        fiction either (second governor audit, defect 4: blind-path
        floor charges booked 75% of capacity in phantom pending and
        starved a 300s-aged waiter once the scrape returned)."""
        cfg = backend.cache_config
        if not self.measured_kv_enabled or cfg is None:
            return required
        if self.turn_level_admission:
            # Turn mode prices every request at its real context estimate
            # plus the decode allowance (no floor: it gates every
            # SUBSEQUENT turn too, so the cold-start blind spot the floor
            # exists for — a cohort of no-history programs whose growth
            # lands ungated — does not arise). The turn door's check
            # uses the same sum, keeping check and charge agreed.
            return required + self.turn_decode_allowance
        if self._measured_gate(backend) != "healthy":
            return required
        return max(required, int(MEASURED_NEW_PROGRAM_FLOOR_FRAC
                                 * cfg.total_tokens_capacity))

    def _measured_gate(self, backend: BackendState,
                       now: Optional[float] = None) -> str:
        """State of the engine-truth gate for `backend`:
        - 'healthy': fresh scrape, no engine backlog — measured room is
          authoritative for non-owner admissions (the GOVERNOR).
        - 'backlogged': fresh scrape shows more than
          MEASURED_TARGET_WAITING queued engine requests — the engine
          already owes more prefill than its gauge can show; no
          non-owner admission until the queue drains to the target
          (a SMALL standing queue is healthy: it keeps the engine fed
          across scheduler ticks and vLLM times the prefill starts).
        - 'blind': feature off, unsupported client, or missing/stale
          scrape — the pure-ledger scheduler (pre-measured behavior).

        vLLM-only for now (audit findings 1 and 5): SGLangMetrics has no
        kv_cache_usage_perc at all (AttributeError killed every reconcile
        pass on an IDLE sglang backend — the waiting>0 gate saved busy
        ones), and SkyRL's field is 0-100 where vLLM's is 0-1 (a 100x
        phantom usage: fail-safe, but a silent no-op). Other engines get
        the pure-ledger scheduler until their clients grow a normalized
        reading."""
        if not self.measured_kv_enabled:
            return "blind"
        if not isinstance(backend.metrics_client, VLLMMetricsClient):
            return "blind"
        cfg = backend.cache_config
        metrics = backend.latest_metrics
        if cfg is None or cfg.total_tokens_capacity <= 0 or metrics is None:
            return "blind"
        if now is None:
            now = time.time()
        if now - metrics.timestamp > MEASURED_STALE_S:
            return "blind"
        if metrics.num_requests_waiting > MEASURED_TARGET_WAITING:
            return "backlogged"
        if (metrics.num_requests_waiting > 0
                and self._preempt_advanced(backend)):
            # A preemption trough is not room (see MEASURED_TARGET_WAITING)
            return "backlogged"
        return "healthy"

    def _preempt_advanced(self, backend: BackendState) -> bool:
        """True when the engine preempted within the last MEASURED_STALE_S
        of scrape history — the storm signal that disqualifies a small
        waiting queue from reading healthy (second governor audit,
        defect 5: the blocks a preemption frees are owed back to the
        parked request's re-prefill, which neither the gauge nor pending
        covers). A WINDOW, not just the newest scrape pair: when a burst
        ends, the counter stops advancing while the owed re-prefill is
        still parked in waiting — the trough right after a burst is the
        most dangerous instant to admit, so small-waiting stays
        backlogged for a cool-down after the last observed preemption.
        A counter reset (engine restart) reads not-advanced."""
        hist = getattr(backend.metrics_client, "metrics_history", None)
        if not hist or len(hist) < 2:
            return False
        latest = hist[-1]
        horizon = latest.timestamp - MEASURED_STALE_S
        base = None
        for m in reversed(hist):
            if m.timestamp < horizon:
                break
            base = m
        if base is None or base is latest:
            return False
        return latest.num_preemptions > base.num_preemptions

    # -------------------------------------------------------------------------
    # Turn-level admission (--turn-level-admission; see the TURN_* constants)
    # -------------------------------------------------------------------------

    def _turn_need(self, context_tokens: int) -> int:
        """Price of one live turn: context estimate + the per-program
        buffer + the decode allowance. With the gauge gone (see
        _turn_room), nothing in the account sees generated tokens — a
        context-only charge let 34 live 50K turns each decode 12K past
        the ceiling into preemption (fifth audit, defect 4). The
        allowance is flat and configurable (--turn-decode-allowance):
        clients here send max_tokens=32000 on every request while turns
        actually decode p50=127 / p90=1.3K / p99=11K (rotation run,
        n=12846), so pricing max_tokens would idle 16-24% of the engine
        for decode that mostly never happens; the default 8192 covers
        p95-p99 and the F-slack absorbs the rare excess."""
        from ..backend.state import BUFFER_PER_PROGRAM
        return context_tokens + BUFFER_PER_PROGRAM + self.turn_decode_allowance

    def _turn_room(self, backend: BackendState,
                   now: Optional[float] = None) -> float:
        """Admission room in TURN-level mode: measured ceiling minus the
        pending charges of live turns — deliberately NO ledger term and,
        as of the 2026-08-22 turn-gate run, NO gauge term either.
        kv_cache_usage_perc counts ALLOCATED blocks, and a finished
        turn's blocks move to the prefix cache still counted as used;
        they are evictable the moment a prefill needs space, but nothing
        creates that pressure while admissions are held against the
        reading — so the gauge ratchets (that run: 0.000 -> 0.913 over
        469 samples, not one decrease, ending at 0.913 with ZERO running
        requests and every program held: permanent livelock the moment
        it first crossed F). The occupancy truth in this mode is TA's
        own account: pending holds the full context + buffer of every
        forwarded-not-finalized turn (fourth-audit defects 1-2), which
        is exactly the set of blocks the engine cannot evict. The gauge
        still matters upstream: _measured_gate reads waiting/preemption
        backpressure and scrape freshness from the same scrape, and
        'backlogged' or 'blind' shuts this room off. -inf unless the
        gate is healthy."""
        if now is None:
            now = time.time()
        if self._measured_gate(backend, now) != "healthy":
            return float("-inf")
        cfg = backend.cache_config
        capacity = cfg.total_tokens_capacity
        pending = self._measured_pending_sum(backend.url, now)
        return self.measured_kv_admission * capacity - pending

    def _turn_gate_holds(self, backend: BackendState, state: Program,
                         now: Optional[float] = None) -> bool:
        """True when an arriving turn must queue instead of being
        forwarded. Passes (returns False) when: the mode is off; the gate
        is blind (stale/missing scrape — the pre-turn scheduler's
        unconditional Step-3 pass is the rollback behavior); a sibling
        request is decoding (the program's context is already live in the
        engine, so this request adds only decode growth); the request is
        tiny (TURN_TINY_FRAC) and the live-turn account is not at the
        edge; or the turn's full context fits the pending-only room."""
        if not self.turn_level_admission or not self.scheduling_enabled:
            return False
        if state.in_flight > 0:
            return False
        if now is None:
            now = time.time()
        gate = self._measured_gate(backend, now)
        if gate == "blind":
            return False
        if gate == "backlogged":
            # Before the tiny bypass (fourth audit, defect 4): a
            # backlogged/storming engine owes prefill its gauge cannot
            # show — nothing rides into that, however small.
            return True
        from ..backend.state import BUFFER_PER_PROGRAM
        ctx_need = state.total_tokens + BUFFER_PER_PROGRAM
        need = self._turn_need(state.total_tokens)
        cfg = backend.cache_config
        capacity = cfg.total_tokens_capacity
        if ctx_need <= TURN_TINY_FRAC * capacity:
            # Tiny fast lane, budgeted against its own higher ceiling
            # (TURN_TINY_MAX_KV, above F): an interactive request must
            # not queue behind whales while the engine is busy but not
            # critical — that is the lane's whole purpose — while the
            # pending charge every pass takes (defect 1 fix) makes a
            # BURST of tiny requests consume this budget and self-close
            # the lane (fourth audit, defect 4). Same pending-only
            # account as _turn_room (no gauge term — see there); the
            # backlogged/storm test above already keeps the lane shut in
            # a preemption trough. Classification is by CONTEXT (the
            # lane is about prefill size); the budget is spent at the
            # full decode-priced need like every other admission.
            tiny_budget = (TURN_TINY_MAX_KV * capacity
                           - self._measured_pending_sum(backend.url, now))
            if need <= tiny_budget:
                return False
        room = self._turn_room(backend, now)
        # Fairness (defect 3, mirroring the new-program door): while any
        # request-ready program is queued, arriving turns join the queue
        # instead of leapfrogging it — the release pass's ordering is
        # authoritative. The tiny lane above is the ONE sanctioned
        # exception.
        for qpid in self.global_waiting_queue:
            qs = self.programs.get(qpid)
            if (qs is not None and qs.state == ProgramState.PAUSED
                    and qs.status == ProgramStatus.REASONING):
                return True
        return room < need

    def _turn_release_pass(self, now: Optional[float] = None) -> None:
        """Release queued turns, strictly oldest-first (same-window ties:
        largest context first — see the TURN_* constants). A blocked
        entry RESERVES its need from its best backend rather than
        stopping the pass: younger entries may spend only room beyond
        every older blocked entry's share. Leapfrogging is the v2
        whale-starvation bug; the reservation keeps its guarantee
        without holding other backends' idle room hostage (fourth
        audit, defects 5-6)."""
        if now is None:
            now = time.time()
        room: Dict[str, float] = {}
        for url, b in self.backends.items():
            if b.healthy:
                r = self._turn_room(b, now)
                if r > float("-inf"):
                    room[url] = r
        if not room:
            return
        entries = []
        for pid, info in self.global_waiting_queue.items():
            state = self.programs.get(pid)
            if state is None or state.state != ProgramState.PAUSED:
                continue
            if state.status != ProgramStatus.REASONING:
                continue  # no pending request: nothing to release
            start = state.oldest_wait_start()
            if start is None:
                start = info.paused_at
            entries.append((math.floor(start / TURN_WAVE_BUCKET_S),
                            -state.total_tokens, start, pid, state, info))
        entries.sort()
        for _, _, _, pid, state, info in entries:
            need = self._turn_need(state.total_tokens)
            candidates = sorted(room, key=lambda u: -room[u])
            if info.tier == "cpu" and info.origin_backend in room:
                # CPU-tier entries prefer their origin (their offloaded
                # KV lives there), but affinity is an optimization, not
                # a correctness constraint: an origin that is blind or
                # full must not pin the entry (fourth audit, defect 6 —
                # a CPU-tier head bound to a blind origin stalled every
                # other backend at 0% usage).
                candidates.remove(info.origin_backend)
                candidates.insert(0, info.origin_backend)
            target = None
            for url in candidates:
                if room.get(url, float("-inf")) >= need:
                    target = url
                    break
            if target is None:
                # RESERVE instead of stalling (fourth audit, defect 5):
                # earmark the head's need from its best backend so later
                # (younger) entries can only spend room BEYOND every
                # older blocked entry's share — no leapfrog, no
                # starvation, and no idle room held hostage on OTHER
                # backends. The reservation is per-pass; the head admits
                # as soon as the engine frees its share.
                if candidates:
                    room[candidates[0]] -= need
                continue
            room[target] -= need
            self.global_waiting_queue.pop(pid, None)
            self._resume_program(state, self.backends[target])

    def _measured_room(self, backend: BackendState,
                       now: Optional[float] = None,
                       ceiling: Optional[float] = None,
                       max_overbook: Optional[float] = None) -> float:
        """Admission room by ENGINE truth: ceiling x capacity (default
        measured_kv_admission) minus the engine's measured KV usage minus
        recently-admitted pending, and never past the ledger debt bound.
        -inf whenever _measured_gate is not 'healthy'. `ceiling` exists
        for the claim owner's bonus (MEASURED_OWNER_CEILING_BONUS); every
        other caller uses F. `max_overbook` narrows the debt bound below
        MEASURED_MAX_OVERBOOK (the aged-waiter clamp passes 0: no NEW
        debt while a promoted waiter needs the ledger door); None keeps
        the full band."""
        if now is None:
            now = time.time()
        if self._measured_gate(backend, now) != "healthy":
            return float("-inf")
        cfg = backend.cache_config
        metrics = backend.latest_metrics
        if ceiling is None:
            ceiling = self.measured_kv_admission
        capacity = cfg.total_tokens_capacity
        used = metrics.kv_cache_usage_perc * capacity
        pending = self._measured_pending_sum(backend.url, now,
                                             metrics.timestamp)
        gauge_room = ceiling * capacity - used - pending
        # Debt bound (audit finding 2): the gauge cannot vouch for bookings
        # it cannot see, so measured admissions also stop once the ledger
        # is MEASURED_MAX_OVERBOOK past capacity. The base is the REAL
        # ledger and must stay so — see the constant's comment: a decayed
        # base is non-monotone in the resident set and un-bounds
        # cumulative booking (second governor audit 2026-08-22, defects
        # 1-3). remaining_capacity() < 0 IS the overbook; this term caps
        # it, bounds the guard-bypass debt, and keeps the downstream
        # real-unit arithmetic (demote-to-admit sizing, non-owner fence
        # terms) within one wave of sanity.
        if max_overbook is None:
            max_overbook = MEASURED_MAX_OVERBOOK
        debt_room = max_overbook * capacity + backend.remaining_capacity()
        return min(gauge_room, debt_room)

    def _protected_tokens(self, need: int, wait_s: float) -> int:
        """The claim fence for a wait of `wait_s` seconds.

        halflife > 0 (growing fence): ceil(need × (1 − 2^(−w/halflife))),
        clamped to need — 0 at w=0, monotone, and exactly need once
        need × 2^(−w/halflife) < 1, i.e. the ceil closes the asymptote at
        w ~ halflife × log2(need) with no separate snap parameter.
        halflife 0 (instant fence): the full need from the first moment a
        claim exists.
        """
        if wait_s <= 0 or need <= 0:
            return 0
        if self.memory_claim_halflife <= 0:
            return need
        frac = 1.0 - 2.0 ** (-wait_s / self.memory_claim_halflife)
        return min(need, math.ceil(need * frac))

    def _end_claim(self, satisfied: bool, total_wait: Optional[float] = None,
                   reason: str = "") -> None:
        """End the active claim (idempotent) and update the counters.

        satisfied=True means the owner was admitted; False covers every
        other end (last waiting request cancelled or errored, program
        released, owner otherwise no longer eligible). Ending always kicks
        the scheduler so the next-longest eligible waiter can start a fresh
        claim — computed from its OWN wait time — without waiting a tick.
        """
        claim = self._claim
        if claim is None:
            return
        self._claim = None
        now = time.time()
        self.claims_active_seconds += max(0.0, now - claim.started_at)
        if satisfied:
            self.claims_satisfied += 1
        if total_wait is None:
            state = self.programs.get(claim.program_id)
            total_wait = state.wait_seconds(now) if state is not None else 0.0
        logger.info(
            f"Memory claim ended for program {claim.program_id} on "
            f"{claim.backend_url}: {'satisfied' if satisfied else 'abandoned'}"
            f"{' (' + reason + ')' if reason else ''}, total wait "
            f"{total_wait:.2f}s, claim active "
            f"{max(0.0, now - claim.started_at):.2f}s")
        self.kick_scheduler()

    def _claim_snapshot(self, now: Optional[float] = None) -> Optional[ClaimSnapshot]:
        """One consistent, side-effect-free read of the active claim.

        Returns None when there is no claim, or when the recorded claim is
        stale — owner gone, no live waiting request, not REASONING, or the
        target backend no longer configured. A stale claim never blocks
        anything; _update_claim (and the prompt hooks) do the actual
        cleanup so read paths like /health stay pure.
        """
        claim = self._claim
        if claim is None:
            return None
        state = self.programs.get(claim.program_id)
        if state is None or not self._claim_eligible(state):
            return None
        backend = self.backends.get(claim.backend_url)
        if backend is None:
            return None
        if now is None:
            now = time.time()
        from ..backend.state import BUFFER_PER_PROGRAM
        need = state.total_tokens + BUFFER_PER_PROGRAM
        if (backend.cache_config
                and need > backend.cache_config.total_tokens_capacity):
            # The owner outgrew what the target can EVER hold (e.g. a wild
            # char-ratio estimate): a floor derived from it could exceed
            # total capacity and freeze the backend behind an unreachable
            # protected level. Report no active claim; _update_claim ends
            # and re-selects promptly.
            return None
        wait_s = state.wait_seconds(now)
        protected = self._protected_tokens(need, wait_s)
        return ClaimSnapshot(claim, state, backend, need, wait_s, protected)

    @staticmethod
    def _claim_eligible(state: Program) -> bool:
        """Whether a program may own the claim: request-ready (REASONING
        with a live waiting request) AND actually queued for capacity
        (PAUSED). Merely holding a wait timestamp is not enough — a
        program parked only at the weight-sync barrier is still
        GPU-resident (its admission consumes no new capacity), and a
        just-admitted owner's waiter coroutines may not have run yet;
        claiming for either demotes tool-call residents to protect memory
        the "owner" already holds. Barrier time still counts toward the
        wait CLOCK; ownership begins when the program actually queues.

        Deliberately STATE-only, never clock-based: claim EXISTENCE must
        read the same everywhere in a scheduling pass, or two
        _claim_snapshot calls inside one decision (e.g. _demote_to_fit's
        reclaim units at the pass-level `now` vs _placement_capacity's
        fresh time.time()) can disagree about whether the claim exists,
        mismatch the reclaim units against the capacity view, and demote
        victims without placing anyone. The --memory-claim activation
        threshold is therefore enforced at the claim's TRANSITIONS
        instead: start (_update_claim only selects owners whose wait >=
        the threshold) and the backstop in _update_claim's continuation
        check, which runs at the START of a reconcile pass — never
        mid-pass, so a claim cannot die between headroom demotions and
        greedy placement (see _claim_wait_end on why the eager
        survivor-pruning hook was removed).
        """
        return (state.status == ProgramStatus.REASONING
                and bool(state.wait_starts)
                and state.state == ProgramState.PAUSED)

    def _choose_claim_backend(self, state: Program, need: int) -> Optional[BackendState]:
        """Target backend for a claim owned by `state`.

        The owner's origin backend if its cached state plausibly lives
        there (a CPU-tier paused entry — DRAM copy on that node),
        otherwise the backend with the most REAL free capacity (never the
        decayed reading). Only backends whose TOTAL capacity can ever hold
        `need` qualify: an owner too large for every replica must never
        pin a claim — its protected floor could exceed total capacity and
        freeze the backend for everyone until the queue-wait timeout (the
        same "permanently unplaceable; never charged" rule
        _select_within_capacity applies). Returns None when no healthy
        backend can ever fit the owner.
        """
        candidates = [
            b for b in self._healthy_backends()
            if b.cache_config.total_tokens_capacity >= need
        ]
        if not candidates:
            return None
        info = self.global_waiting_queue.get(state.program_id)
        if info is not None and info.tier == "cpu" and info.origin_backend:
            origin = self.backends.get(info.origin_backend)
            if origin is not None and origin in candidates:
                return origin
        return max(candidates, key=lambda b: b.remaining_capacity())

    def _update_claim(self, now: Optional[float] = None) -> None:
        """Maintain the claim singleton (called from every reconcile pass).

        Ends a claim whose owner stopped being eligible without hitting a
        prompt hook, re-targets a claim whose backend became unhealthy or
        was removed (the ONLY re-choose triggers), starts a claim for the
        longest-waiting eligible program when none is active, and logs
        protected-level crossings. Eligible = status REASONING with at
        least one live waiting request; a paused program with no pending
        request is never eligible. No awaits: one atomic event-loop slice.
        """
        if not self.memory_claim_enabled:
            return
        if now is None:
            now = time.time()
        from ..backend.state import BUFFER_PER_PROGRAM

        claim = self._claim
        if claim is not None:
            state = self.programs.get(claim.program_id)
            if state is None or not self._claim_eligible(state):
                self._end_claim(satisfied=False, reason="owner no longer eligible")
            elif state.wait_seconds(now) < self.memory_claim:
                # Backstop only: _claim_wait_end already ends the claim at
                # the cancellation that leaves survivors younger than the
                # activation threshold (the only event that shortens a
                # wait). Never enforce the threshold from _claim_snapshot —
                # see _claim_eligible on why existence must stay clock-free.
                self._end_claim(satisfied=False,
                                total_wait=state.wait_seconds(now),
                                reason="owner wait below the activation threshold")
            else:
                need = state.total_tokens + BUFFER_PER_PROGRAM
                backend = self.backends.get(claim.backend_url)
                if (backend is not None and backend.cache_config
                        and need > backend.cache_config.total_tokens_capacity):
                    # The owner outgrew the target's TOTAL capacity: no
                    # amount of freed memory ever satisfies it there, so a
                    # persisting claim would drain the backend toward an
                    # unreachable floor and block every admission. End it;
                    # the selection below immediately reconsiders (same
                    # owner on a bigger replica if one exists, else the
                    # next-longest waiter).
                    self._end_claim(satisfied=False,
                                    total_wait=state.wait_seconds(now),
                                    reason="owner need exceeds target capacity")
                elif backend is None or not backend.healthy:
                    target = self._choose_claim_backend(state, need)
                    if target is not None and target.url != claim.backend_url:
                        logger.info(
                            f"Memory claim for program {claim.program_id} "
                            f"re-targeted {claim.backend_url} -> {target.url} "
                            f"(old target unhealthy or removed)")
                        claim.backend_url = target.url

        if self._claim is None:
            # Longest-waiting eligible program with a viable target wins.
            # Candidates too large for every replica are skipped WITHOUT
            # blocking the ones behind them (the base branch's
            # "permanently unplaceable; never charged" rule): reserving a
            # floor for them would starve everyone else permanently, and
            # the queue-wait timeout remains their only escape.
            candidates = sorted(
                (s for s in self.programs.values()
                 if self._claim_eligible(s)
                 and s.wait_seconds(now) >= self.memory_claim),
                key=lambda s: s.oldest_wait_start())
            for owner in candidates:
                need = owner.total_tokens + BUFFER_PER_PROGRAM
                target = self._choose_claim_backend(owner, need)
                if target is None:
                    logger.debug(
                        f"Memory claim skipping program {owner.program_id}: "
                        f"need={need} fits no healthy backend")
                    continue
                self._claim = MemoryClaim(
                    program_id=owner.program_id,
                    backend_url=target.url,
                    started_at=now,
                )
                self.claims_started += 1
                logger.info(
                    f"Memory claim started for program {owner.program_id} "
                    f"on {target.url} (need={need}, waited "
                    f"{owner.wait_seconds(now):.2f}s so far)")
                break

        # Log protected-level crossings (25/50/75/100% of need), once each.
        snap = self._claim_snapshot(now)
        if snap is not None:
            pct = 100 if snap.protected >= snap.need else int(
                100 * snap.protected / snap.need) if snap.need > 0 else 0
            for level in (25, 50, 75, 100):
                if pct >= level and level not in snap.claim.milestones_logged:
                    snap.claim.milestones_logged.add(level)
                    logger.info(
                        f"Memory claim for program {snap.claim.program_id} "
                        f"crossed {level}% of need: protected="
                        f"{snap.protected}/{snap.need} tokens on "
                        f"{snap.claim.backend_url} (wait {snap.wait_s:.2f}s)")

    def _claim_enforce_headroom(self) -> None:
        """Demote tool-call residents on the claim's target for the owner —
        delegated to _claim_demote_to_admit: demote ONLY when the evictions
        complete the owner's admission in this same pass. (The old "floor"
        policy — demote until real free covers protected(w), banking freed
        memory as the floor grows — is deleted: an eviction that merely fed
        the floor requeued work whose own wait then earned the next claim,
        the convoy feedback loop.)

        Uses the existing pause path and victim ordering (--victim-policy):
        only ACTING programs with no in-flight request, no live waiter, and
        outside the victim grace window are ever demoted — a generating
        request is never cancelled, preempted, or interrupted, and a
        marked-REASONING mechanism is deliberately not used here (marking
        pledges future capacity; the claim protects REAL free memory now).
        If demotion cannot proceed (everyone on the target is generating or
        fresh), enforcement of non-owner admissions still holds and the
        owner is admitted through natural completions.
        """
        snap = self._claim_snapshot()
        if snap is None:
            return
        backend = snap.backend
        if not backend.healthy or not backend.cache_config:
            return
        self._claim_demote_to_admit(snap)

    def _claim_demote_to_admit(self, snap: ClaimSnapshot) -> None:
        """Demote the shortest victim-policy-order prefix of tool-call
        residents whose combined REAL reclaim completes the owner's
        admission — otherwise demote nobody.

        Reclaim is counted in REAL units, the same units the owner fast
        path in _greedy_resume checks (remaining_capacity() >= need): an
        ACTING resident only ever counted its tool_coefficient-weighted
        share, and pausing returns exactly that plus its buffer — never
        the decayed reading (matching _demote_to_fit's owner-swap units).
        One consistent _claim_snapshot from the caller drives the whole
        decision; no clock is re-read (see _claim_eligible).
        """
        from ..backend.state import BUFFER_PER_PROGRAM
        backend = snap.backend
        free = backend.remaining_capacity()
        if free >= snap.need:
            return  # owner fast path admits this pass without evicting
        if snap.state.program_id not in self.global_waiting_queue:
            # Not actually parked in the resume queue (e.g. its waiter
            # coroutine has not run yet): evicting could not buy the
            # admission this pass, so it would only requeue work.
            return
        victims = self._get_acting_programs_sorted(
            backend.url, ascending=True,
            min_acting_age=self.memory_claim_victim_grace)
        prefix: List[Tuple[str, Program]] = []
        reclaim = 0.0
        for pid, victim in victims:
            prefix.append((pid, victim))
            reclaim += (backend.tool_coefficient * victim.total_tokens
                        + BUFFER_PER_PROGRAM)
            # The backend books ACTING weight as ONE aggregate truncation
            # (active_program_tokens = int(reasoning + c*acting)), so the
            # capacity actually freed can fall up to 1 token short of this
            # float sum (int(S) - int(S - c*ΣT) >= c*ΣT - 1). Demand a
            # 1-token margin so the prefix check never passes while the
            # owner fast path then misses by the truncated token — a
            # demotion that buys no admission is exactly what this mode
            # exists to prevent.
            if free + reclaim - 1.0 >= snap.need:
                for vpid, vstate in prefix:
                    self._pause_program(vpid, vstate)
                logger.info(
                    f"Memory claim demote-to-admit on {backend.url}: demoted "
                    f"{len(prefix)} tool-call program(s) (~{int(reclaim)} "
                    f"real tokens) to admit program {snap.claim.program_id} "
                    f"(need={snap.need}, free was {int(free)}, wait "
                    f"{snap.wait_s:.2f}s)")
                return
        # Even every eligible victim would not fit the owner: demote nobody
        # and rely on natural completions (plus the passive floor).

    def get_memory_claim_stats(self) -> Dict[str, Any]:
        """Claim observability for /health (side-effect free)."""
        now = time.time()
        snap = self._claim_snapshot(now)
        active_seconds = self.claims_active_seconds
        if self._claim is not None:
            active_seconds += max(0.0, now - self._claim.started_at)
        return {
            "claim_active": snap is not None,
            "claim_program_id": snap.claim.program_id if snap else None,
            "claim_wait_s": round(snap.wait_s, 3) if snap else 0.0,
            "claim_protected_tokens": snap.protected if snap else 0,
            "claim_need_tokens": snap.need if snap else 0,
            "claim_backend": snap.claim.backend_url if snap else None,
            "claims_started": self.claims_started,
            "claims_satisfied": self.claims_satisfied,
            "claims_active_seconds": round(active_seconds, 3),
            "fallback_admissions": self.fallback_admissions,
            "measured_admissions": self.measured_admissions,
            "aged_resumes": self.aged_resumes,
            "turn_holds": self.turn_holds,
        }

    # -------------------------------------------------------------------------
    # Capacity-based Scheduling (pause/resume)
    # -------------------------------------------------------------------------

    def _get_acting_programs_sorted(self, backend_url: str, ascending: bool = True,
                                    min_acting_age: float = 0.0) -> List[Tuple[str, Program]]:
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
            min_acting_age: Exclude programs that entered ACTING less than
                this many seconds ago (the claim victim grace window —
                a just-finished turn's next request is typically ~0.2s
                away, so a fresh tool-caller is not "idle", it is between
                sentences). 0 = no age filter (every caller except the
                claim demotion paths). A missing acting_since timestamp
                counts as old: no evidence of recent activity.
        """
        programs = [
            (pid, state) for pid, state in self.programs.items()
            if state.backend_url == backend_url
            and state.status == ProgramStatus.ACTING
            and state.waiters == 0
            and state.in_flight == 0
        ]
        if min_acting_age > 0.0:
            now = time.time()
            programs = [
                (pid, state) for pid, state in programs
                if state.acting_since is None
                or now - state.acting_since >= min_acting_age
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

    def _pause_program(self, program_id: str, state: Program) -> None:
        """Pause a program: remove from active and total, add to global paused pool.

        Only call this for programs with no live work: ACTING programs
        (REASONING ones with a request decoding should be marked instead),
        or — turn-level mode — a between-turns program whose newly arrived
        request is being held at the turn gate (in_flight and waiters are
        both 0 there; the arriving request's coroutine parks on the
        waiting_event this creates). Sets backend_url to None and saves
        origin_backend for resume.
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
            return
        backend = self.backends.get(state.backend_url)
        if not backend:
            return
        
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
        backend.future_paused_tokens += state.marked_tokens

        logger.info(f"Marked program {program_id} for pause (tokens={state.marked_tokens}, future_paused={backend.future_paused_tokens})")

    def _clear_mark_and_pause(self, program_id: str, state: Program) -> None:
        """Clear the mark from a program and pause it.
        
        Called when a marked program's next request arrives.
        """
        backend = self.backends.get(state.backend_url)
        if not backend:
            return
        
        # Clear the mark and subtract exactly the pledged snapshot
        state.marked_for_pause = False
        backend.future_paused_tokens -= state.marked_tokens
        state.marked_tokens = 0
        if backend.future_paused_tokens < 0:
            backend.future_paused_tokens = 0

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

        if state.wait_seconds() > AGED_WAITER_PROMOTE_S:
            self.aged_resumes += 1

        if self.measured_kv_enabled:
            # Book this admission against measured room for the pending
            # window (its KV is invisible to scrapes until prefill runs),
            # and count it when the ledger alone would have refused —
            # approximate attribution: a fallback admission that measured
            # room also covers lands here too. Turn mode prices the
            # decode allowance so the charge matches the release pass's
            # room check (_turn_need).
            from ..backend.state import BUFFER_PER_PROGRAM
            if self.turn_level_admission:
                need = self._turn_need(state.total_tokens)
            else:
                need = state.total_tokens + BUFFER_PER_PROGRAM
            admit_now = time.time()
            if (self._ledger_capacity(backend) < need
                    and self._measured_room(backend, admit_now) >= need):
                self.measured_admissions += 1
            self._measured_note_admission(
                backend, need, admit_now,
                key=(state.program_id if self.turn_level_admission
                     else None))

        # Register with target backend
        backend.register_program(state.program_id, state)
        state.backend_url = backend.url
        state.origin_backend = None  # Clear origin_backend after resume
        state.state = ProgramState.ACTIVE

        # The claim ends the moment its owner is admitted — before the
        # waiter coroutines run (their wait-clock entries are removed as
        # each one exits admission; the claim must not linger on them).
        if self._claim is not None and self._claim.program_id == state.program_id:
            self._end_claim(satisfied=True)
        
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
        # Turn-level mode: a single release pass replaces the claim,
        # fallback, selection, and overbooking-guard machinery below —
        # those exist to reconcile the booking ledger with reality, and
        # in this mode the ledger's residents are exactly the live turns
        # (nothing to reconcile). When every healthy backend's gate is
        # blind (stale or missing scrape), the ledger scheduler resumes
        # what the ledger can vouch for — but the OVERBOOKING GUARD must
        # not run (fifth audit, defect 6): turn mode drives
        # remaining_capacity() to ~-3x capacity BY DESIGN (between-turn
        # residents stay registered at full context), so one missed 15s
        # scrape read that fiction as an emergency and paused ~36
        # residents on an idle engine — a cohort-sized eviction to
        # repair books this mode does not use. Blind turn mode:
        # ledger-vouched resumes only, no guard; arriving turns pass
        # Step 3 ungated (the same rollback rule as the gate itself).
        if self.turn_level_admission:
            # A claim that started during a blind window must not
            # survive into turn mode frozen (fourth audit, low
            # finding H): its fence would corrupt diagnostics and a
            # later rollback. Turn mode has no claims.
            if self._claim is not None:
                self._end_claim(satisfied=False,
                                reason="turn-level mode")
            if any(self._measured_gate(b) != "blind"
                   for b in self.backends.values() if b.healthy):
                self._turn_release_pass()
            else:
                await self._greedy_resume()
            return

        # Maintain the growing memory claim first: end/start/re-target, then
        # so the resume pass below can admit the owner (or place small work
        # above the claim) in this same pass.
        # Deliberately here and not in _greedy_resume: existing direct
        # callers of _greedy_resume see claim-less behavior unless a
        # reconcile started a claim.
        self._update_claim()
        self._claim_enforce_headroom()

        # Resume waiting programs (uses decay-adjusted capacity if enabled)
        await self._greedy_resume()

        # Check thrashing and pause if needed (uses original capacity, no decay)
        for url, backend in self.backends.items():
            if backend.cache_config and backend.remaining_capacity() < 0:
                # Measured-KV admissions overbook the ledger BY DESIGN
                # (the books count offloaded/reclaimable KV as resident).
                # While a fresh scrape shows the engine at or under the
                # GUARD ceiling (F + bonus — hysteresis above the admission
                # ceiling F, where the system coasts), pausing residents to
                # fix the books would evict working programs to satisfy
                # fiction; the guard re-arms by itself when metrics go
                # stale (room -> -inf) or the engine genuinely fills past
                # the guard ceiling (room < 0).
                if self._measured_room(
                        backend,
                        ceiling=self._measured_guard_ceiling()) >= 0:
                    continue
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
            if (live is not state or live.waiters > 0 or live.in_flight > 0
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

        Within ACTING, programs outside the victim grace window go first
        (user-approved 2026-08-22): a queue-wait-fallback admission books
        the REAL ledger negative by design, which lands here — and evicting
        a tool-caller ~0.2s from its next request just manufactures the
        next queued claimant (the ambush cascade, through a side door).
        Unlike the claim demotion path the grace filter is a PREFERENCE
        here, never a refusal: when only grace-window programs can resolve
        the overbooking, they are still paused — the guard's guarantee
        (overbooking always resolves if any victim exists) is unchanged,
        and with grace 0 the behavior is byte-identical to before.

        The loop condition credits future_paused_tokens: marking a REASONING
        victim frees nothing yet, so testing raw remaining_capacity() would
        keep marking until every REASONING program is a victim even when one
        release covers the overflow.
        """
        paused_count = 0

        # With a fresh scrape vouching for the engine, tolerate the
        # admission-side debt band instead of draining the books to
        # capacity — see _measured_debt_allowance (0 with the feature off
        # or the scrape stale: byte-identical full repair).
        allowance = self._measured_debt_allowance(backend)

        while (backend.capacity_overflow(include_future_release=True)
               - allowance) > 0:
            # Priority 1: Pause ACTING programs (smallest first; aged/away
            # before grace-window residents)
            acting_programs = self._get_acting_programs_sorted(
                backend.url, ascending=True,
                min_acting_age=self.memory_claim_victim_grace)
            if not acting_programs:
                acting_programs = self._get_acting_programs_sorted(
                    backend.url, ascending=True)
            if acting_programs:
                program_id, state = acting_programs[0]
                self._pause_program(program_id, state)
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

    def _ledger_capacity(self, backend: BackendState) -> float:
        """Remaining capacity by the booking ledger alone (decayed if enabled)."""
        return (backend.remaining_capacity_with_decay()
                if backend.use_acting_token_decay
                else backend.remaining_capacity())

    def _aged_waiter_present(self, now: Optional[float] = None) -> bool:
        """Whether any REQUEST-READY queued program that could ever be
        placed has waited past AGED_WAITER_PROMOTE_S.

        Only the size policy consults this: idleness has no aging
        promotion, so clamping there would forfeit the debt band with
        zero fairness gain (audit 2026-08-22 finding 7). A program
        larger than every replica's total capacity is skipped exactly
        as every admission door skips it — it can never be admitted, so
        it must not pin the clamp for its whole life (finding 1). Only
        the POSITIVE answer is memoized (1s): the scan runs on every
        capacity reading, but a cached negative delayed the clamp's
        onset — relaxing a bound — where a cached positive only extends
        it briefly (finding 6)."""
        if not self._wait_clock_enabled or self.victim_policy != "size":
            return False
        if now is None:
            now = time.time()
        if self._aged_check_val and now - self._aged_check_ts <= 1.0:
            return True
        from ..backend.state import BUFFER_PER_PROGRAM
        cutoff = now - AGED_WAITER_PROMOTE_S
        largest = max(
            (b.cache_config.total_tokens_capacity
             for b in self._healthy_backends()), default=0)
        present = any(
            s.wait_starts and s.oldest_wait_start() < cutoff
            and s.state == ProgramState.PAUSED
            and s.status == ProgramStatus.REASONING
            and s.total_tokens + BUFFER_PER_PROGRAM <= largest
            for pid, s in self.programs.items()
            if pid in self.global_waiting_queue)
        self._aged_check_ts = now
        self._aged_check_val = present
        return present

    def _resume_capacity(self, backend: BackendState,
                         candidate_aged: bool = False) -> float:
        """Remaining capacity as the resume logic sees it.

        With --measured-kv-admission on and a healthy gate, the engine's
        measured room GOVERNS non-owner admissions in both directions:
        it grants room the ledger denies (the fictional-full case the
        flag was built for) AND denies room the ledger grants (live
        aged-waiter run 2026-08-22: the kv-blind decayed/ledger doors
        admitted at gauge 0.92-0.98, and every such wave cost an engine
        preemption burst — +144/+80/+107/+64 at minutes 5/10/26/37 —
        because pausing never frees gauge blocks and decode growth has
        no headroom). 'backlogged' reads as zero room: the engine owes
        prefills its gauge cannot show yet. 'blind' (off / unsupported /
        stale) falls back to the pure ledger — pre-measured behavior.
        The claim fence is applied by the CALLERS on top of this reading
        (_placement_capacity's real-minus-protected term and
        _fallback_admissions_pass's decayed_room), so measured room
        never weakens the owner's floor, and the claim OWNER's own
        admission paths never come through here (fast-path real-capacity
        test and the bonus ceiling are its exemptions).

        `candidate_aged`: the program this reading is FOR has itself
        waited past AGED_WAITER_PROMOTE_S — it keeps the full measured
        debt band. Young candidates lose the band (max_overbook 0) while
        any aged waiter is queued, so drains reach the promoted waiter
        instead of being re-consumed as fresh debt."""
        ledger = self._ledger_capacity(backend)
        if not self.measured_kv_enabled:
            return ledger
        # One clock read for gate AND room: two reads let the scrape
        # cross MEASURED_STALE_S in between, returning the -inf this
        # contract excludes (governor audit 2026-08-22 finding 8).
        now = time.time()
        gate = self._measured_gate(backend, now)
        if gate == "blind":
            return ledger
        if gate == "backlogged":
            return 0.0
        overbook = None
        if not candidate_aged and self._aged_waiter_present(now):
            overbook = 0.0
        return self._measured_room(backend, now, max_overbook=overbook)

    def _placement_capacity(self, backend: BackendState,
                            program_id: Optional[str] = None,
                            ledger_only: bool = False,
                            candidate_aged: Optional[bool] = None) -> float:
        """Resume-side capacity of `backend` as placement must see it for a
        candidate, claim-adjusted. With no active claim, or on any backend
        other than the claim's target, this is _resume_capacity under the
        candidate's aged/young debt-band view (identical for every
        candidate when no aged waiter is queued) — other backends are
        unaffected and disabled behavior is identical.

        `candidate_aged`: None derives the candidate's aging from
        program_id (the aged-waiter debt clamp, see _resume_capacity);
        True/False forces one view — the aggregate budget and packing
        shadow keep a pair of both views because they serve aged and
        young candidates from one walk.

        On the claim's target:
        - the owner sees REAL free capacity (remaining_capacity() with all
          live holds counted — never the decayed reading, which counts a
          long tool call as almost free while its KV is still resident);
        - everyone else sees min(decayed reading, real free − protected):
          a non-owner admission is allowed only if the REAL free capacity
          left after it still covers protected(w). Note that under
          demote-to-admit (the only demotion policy) nothing drives real
          free UP toward the protected level, so for most of a claim's
          life real free < protected and the target is simply closed to
          non-owners; other replicas and --queue-wait-fallback are the
          relief valves.
        """
        # ledger_only: the view for demotion sizing (_demote_to_fit).
        # Demotions move the LEDGER, never the measured term of the max —
        # audit 2026-08-22 (finding 3): with the maxed reading, the swap
        # preflight credited reclaim against a measured number the
        # demotions could not raise, paused every victim, and still failed
        # to place ("we never demote without placing" broken). When
        # measured room already fits the candidate, direct placement has
        # taken it before any swap is consulted.
        if ledger_only:
            capacity = self._ledger_capacity(backend)
        else:
            aged = candidate_aged
            if aged is None:
                s = (self.programs.get(program_id)
                     if program_id is not None else None)
                aged = (s is not None
                        and s.wait_seconds() > AGED_WAITER_PROMOTE_S)
            capacity = self._resume_capacity(backend, candidate_aged=aged)
        snap = self._claim_snapshot()
        if snap is None or backend.url != snap.claim.backend_url:
            return capacity
        if program_id is not None and program_id == snap.claim.program_id:
            return backend.remaining_capacity()
        return min(capacity, backend.remaining_capacity() - snap.protected)

    def _healthy_backends(self) -> List[BackendState]:
        return [b for b in self.backends.values() if b.healthy and b.cache_config]

    def _fallback_admissions_pass(self, now: float) -> None:
        """Queue-wait fallback (--queue-wait-fallback): admit request-ready
        programs whose queue wait exceeds the threshold under the DECAYED
        ledger — v2's admission rule — bypassing the claim floor and the
        claim owner's strict real-free test, longest wait first, at most
        FALLBACK_ADMISSIONS_PER_PASS per burst and one burst per
        FALLBACK_BURST_INTERVAL_S.

        The decayed reading is still respected: a backend whose decayed
        free capacity cannot hold the candidate admits nobody through here
        (that engine is genuinely busy, and slamming it would only convert
        router queueing into engine preemption). A CPU-tier candidate
        prefers its origin when the origin fits — its KV is in that node's
        DRAM, and 98% of reloaded tokens come from cache — but unlike the
        normal CPU pass it falls through to any fitting backend rather
        than stay wedged: past the deadline, placement beats affinity.
        The claim OWNER's floor survives in DECAYED units (user-approved
        2026-08-22): a non-owner admitted here onto the claim's target
        must fit decayed free MINUS protected — the REAL-ledger wedge is
        still fully bypassed (that ledger books offloaded KV as resident),
        but overdue non-owners can no longer eat the floor out from under
        the owner as permanent REASONING weight and starve the longest
        waiter behind shorter ones. The owner itself is never fenced.
        Caller holds pause_resume_lock (called from _greedy_resume only,
        at the END of the pass — see the call-site comment).

        Pacing is TIME-based, not pass-based: kicked reconcile passes can
        chain back-to-back with no sleep (a fallback admission of the
        owner ends the claim, which kicks), so "2 per pass" alone gave no
        spacing at all — audit 2026-08-22 measured 30 admissions in
        1.22ms through chained passes. A burst of up to
        FALLBACK_ADMISSIONS_PER_PASS admissions is allowed at most once
        per FALLBACK_BURST_INTERVAL_S, bounding the sustained drain rate
        at ~2/s however fast passes fire.
        """
        from ..backend.state import BUFFER_PER_PROGRAM

        if now - self._fallback_last_burst < FALLBACK_BURST_INTERVAL_S:
            return
        snap = self._claim_snapshot(now)
        overdue = sorted(
            (s for pid, s in self.programs.items()
             if pid in self.global_waiting_queue
             and s.state == ProgramState.PAUSED
             and s.status == ProgramStatus.REASONING
             and s.wait_starts
             and s.wait_seconds(now) > self.queue_wait_fallback),
            key=lambda s: s.oldest_wait_start())
        admitted = 0
        for state in overdue:
            if admitted >= FALLBACK_ADMISSIONS_PER_PASS:
                break
            need = state.total_tokens + BUFFER_PER_PROGRAM

            def decayed_room(b, _state=state):
                # The LEDGER rule, deliberately ungoverned (governor
                # audit 2026-08-22 finding 3): this valve is the
                # documented last escape for every starvation argument in
                # this file ("the queue-wait timeout is its only
                # escape"), and reading governed room here let a gauge
                # pinned >= F starve the whole queue permanently in the
                # --memory-claim 0 rollback config. Paced at ~2/s, it is
                # a bounded trickle, not a wave; the measured debt band
                # is unreachable through a pure ledger reading, so the
                # young-candidate clamp has nothing to protect here.
                room = self._ledger_capacity(b)
                # Owner fence in decayed units. The identity check on the
                # live claim lifts the fence the moment the owner is
                # admitted mid-loop (its floor is moot then).
                if (snap is not None and self._claim is snap.claim
                        and b.url == snap.claim.backend_url
                        and _state.program_id != snap.claim.program_id):
                    room -= snap.protected
                return room

            fitting = [b for b in self._healthy_backends()
                       if b.cache_config.total_tokens_capacity >= need
                       and decayed_room(b) >= need]
            if not fitting:
                continue
            target = None
            info = self.global_waiting_queue.get(state.program_id)
            if info is not None and info.tier == "cpu" and info.origin_backend:
                origin = self.backends.get(info.origin_backend)
                if origin is not None and origin in fitting:
                    target = origin
            if target is None:
                target = max(fitting, key=decayed_room)
            wait_s = state.wait_seconds(now)
            decayed_free = self._ledger_capacity(target)
            self.global_waiting_queue.pop(state.program_id, None)
            self._resume_program(state, target_backend=target)
            self.fallback_admissions += 1
            admitted += 1
            self._fallback_last_burst = now
            logger.warning(
                f"Queue-wait fallback admitted program {state.program_id} "
                f"to {target.url} after {wait_s:.1f}s queued (need={need}, "
                f"decayed free was {decayed_free:.0f}, real free now "
                f"{target.remaining_capacity():.0f}; claim floor and "
                f"strict-real test bypassed)")

    async def _greedy_resume(self):
        """Promote request-ready paused programs, one at a time in priority order.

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
        """
        if not self._healthy_backends():
            return

        now = time.time()
        async with self.pause_resume_lock:
            if self._weight_sync_active:
                # Sync began while awaiting the lock (the loop's own check
                # ran earlier). Resuming now would signal waiters straight
                # into the sync window; the sync exit re-kicks, so nothing
                # is stranded by returning here.
                return

            # Memory-claim owner fast path: admit the owner the moment REAL
            # free capacity on its target covers its full need — never the
            # decayed reading, and never waiting for its turn in the phases
            # below (capacity-freeing events kick a reconcile, so this runs
            # promptly, not at the next tick). Ends the claim (satisfied)
            # inside _resume_program.
            claim_snap = self._claim_snapshot(now)
            if claim_snap is not None:
                owner, target = claim_snap.state, claim_snap.backend
                # REAL free is the ledger test; the measured reading gives
                # the owner the same engine-truth door as everyone else —
                # the 2026-08-22 run had owners starved 150-230s behind
                # books that said full while the engine held 5x their need.
                owner_ceiling = self._measured_guard_ceiling()
                if (owner.state == ProgramState.PAUSED
                        and owner.program_id in self.global_waiting_queue
                        and target.healthy and target.cache_config
                        # Pacer: at most one owner admission per interval
                        # (see _owner_last_admit) — chained claim
                        # handoffs must not become an unpaced wave.
                        and now - self._owner_last_admit
                            >= FALLBACK_BURST_INTERVAL_S
                        and (target.remaining_capacity() >= claim_snap.need
                             or self._measured_room(
                                 target, now, ceiling=owner_ceiling)
                             >= claim_snap.need)):
                    self.global_waiting_queue.pop(owner.program_id, None)
                    self._owner_last_admit = now
                    self._resume_program(owner, target_backend=target)
                    # Ledger/measured clause only when the feature is on:
                    # with the flag off this log line must match the parent
                    # commit byte for byte (audit finding 8, cosmetic).
                    measured_note = (
                        f", real free {target.remaining_capacity():.0f}, "
                        f"measured room {self._measured_room(target, now):.0f}"
                        if self.measured_kv_enabled else "")
                    logger.info(
                        f"Memory claim satisfied: program {owner.program_id} "
                        f"admitted to {target.url} after waiting "
                        f"{claim_snap.wait_s:.2f}s (need={claim_snap.need}, "
                        f"protected was {claim_snap.protected}{measured_note})")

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

            ordered = self._selection_order(waiting_ready, new_group, now)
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
            selected = self._select_within_capacity(ordered)
            # With an AGED candidate promoted to the head, a candidate
            # that fits NO replica's pass-start capacity cannot be
            # placed by any packing this tick — its budget reservation
            # stands (anti-starvation), but it must not enter the plan:
            # the tail-only trim below would strip every placeable
            # candidate behind it and admit NOBODY (audit 2026-08-22
            # finding 3). Only the aged case needs the filter — with no
            # aged candidate the size order puts the biggest (most
            # fragmentation-prone) candidates last and the tail trim
            # handles them exactly as it always did, preserving
            # pre-aging behavior bit for bit.
            placeable = selected
            if any(s.wait_seconds(now) > AGED_WAITER_PROMOTE_S
                   for s, _ in selected):
                from ..backend.state import BUFFER_PER_PROGRAM as _BUF
                healthy = self._healthy_backends()
                placeable = [
                    (s, i) for s, i in selected
                    if any(self._placement_capacity(b, s.program_id)
                           >= s.total_tokens + _BUF for b in healthy)]
            plan = self._plan_packing(placeable, self._healthy_backends())
            while plan is None:
                placeable = placeable[:-1]  # priority-ordered: drop the least
                plan = self._plan_packing(placeable, self._healthy_backends())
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

            # Queue-wait fallback LAST: overdue waiters jump every gate
            # except the decayed ledger itself (see the constructor
            # comment). Running it after the normal phases matters: a
            # fallback admission of the claim OWNER ends the claim, and if
            # that happened before the phases above, the floor that was
            # fencing the normal budget would vanish MID-PASS and the
            # whole decayed budget would flood out in one slam (audit
            # 2026-08-22: 8/8 admitted in one pass, real ledger -7900).
            # At the end of the pass nothing else runs unfenced; the next
            # pass's _update_claim re-fences for the next-longest waiter
            # before its normal phase.
            if self.queue_wait_fallback > 0:
                self._fallback_admissions_pass(now)

            if resumed_count > 0:
                logger.info(
                    f"Scheduler resumed {resumed_count} programs "
                    f"(cpu={cpu_resumed}, waiting={waiting_resumed}, new={new_resumed})"
                )

    def _selection_order(
        self,
        waiting_ready: List[Tuple[Program, PausedInfo]],
        new_group: List[Tuple[Program, PausedInfo]],
        now: float,
    ) -> List[Tuple[Program, PausedInfo]]:
        """Candidate priority for cross-replica promotion (who deserves the
        GPU first). Waiting-tier ready programs come before new programs
        under both policies. Within each group: smallest context first under
        the size policy — the paper's restore score S_restore = 1/c, which
        maximizes how many programs resume (and minimizes recompute) — or
        the incoming ι order under idleness (MORI §4.3, least idle first).

        Size-policy aging: candidates whose admission wait passed
        AGED_WAITER_PROMOTE_S go FIRST within their group, oldest wait
        first. Pure 1/c let every capacity opening go to small programs
        while fat waiters aged into the fallback/claim tolls (live
        2026-08-22: 36 programs paid 60-240s in 15 min); the promotion
        bounds how long the order itself can starve anyone. With no aged
        candidate (wait clock off, or a healthy queue) the order is
        exactly 1/c."""
        if self.victim_policy == "idleness":
            return waiting_ready + new_group

        def order(group: List[Tuple[Program, PausedInfo]]):
            aged = [c for c in group
                    if c[0].wait_seconds(now) > AGED_WAITER_PROMOTE_S]
            if not aged:
                return sorted(group, key=lambda c: c[0].total_tokens)
            aged_ids = {c[0].program_id for c in aged}
            young = [c for c in group if c[0].program_id not in aged_ids]
            return (sorted(aged, key=lambda c: c[0].oldest_wait_start())
                    + sorted(young, key=lambda c: c[0].total_tokens))

        return order(waiting_ready) + order(new_group)

    def _select_within_capacity(
        self, candidates: List[Tuple[Program, PausedInfo]],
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
        from ..backend.state import BUFFER_PER_PROGRAM

        backends = self._healthy_backends()
        # Non-owner (claim-adjusted) view: budget below a claim's protected
        # floor must not be handed out to the candidates walked here. The
        # owner itself is admitted by the fast path in _greedy_resume, never
        # through this budget, so the conservative view cannot starve it.
        # Two views of the budget (identical with no aged waiter queued):
        # aged candidates spend from the full measured debt band, young
        # candidates only from the clamped view — so the band stays a
        # rescue resource for promoted waiters, never young-admission fuel.
        now = time.time()
        total_full = sum(
            max(0.0, self._placement_capacity(b, candidate_aged=True))
            for b in backends)
        total_young = sum(
            max(0.0, self._placement_capacity(b, candidate_aged=False))
            for b in backends)
        largest_replica = max(
            (b.cache_config.total_tokens_capacity for b in backends),
            default=0)
        selected: List[Tuple[Program, PausedInfo]] = []
        # Two remaining budgets, coupled the same way as the packing
        # shadows: an aged admission spends from the full view and only
        # re-couples the young view (its band spend was never young
        # budget — audit 2026-08-22 finding 2b: charging one cumulative
        # against the young total refused young candidates whose need
        # fit the real ledger room).
        rem_full = total_full
        rem_young = total_young
        for state, info in candidates:
            required = state.total_tokens + BUFFER_PER_PROGRAM
            if required > largest_replica:
                continue  # permanently unplaceable; never charged
            aged = state.wait_seconds(now) > AGED_WAITER_PROMOTE_S
            if required <= (rem_full if aged else rem_young):
                selected.append((state, info))
                rem_full -= required
                if aged:
                    rem_young = min(rem_young, rem_full)
                else:
                    rem_young -= required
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
        from ..backend.state import BUFFER_PER_PROGRAM

        # Shadow capacities start from the non-owner (claim-adjusted) view:
        # on the claim's target that is min(decayed, real − protected), so a
        # plan can never pack non-owners into the protected zone. Both terms
        # of the min shrink by the same amount per shadow placement, so the
        # min stays exact under decrements. The owner-on-target case needs
        # no special shadow: if real free covered its need, the fast path in
        # _greedy_resume already admitted it before planning began (any
        # mid-pass pause that frees more kicks a follow-up pass).
        # Shadow pair mirrors _select_within_capacity's two budget views:
        # aged candidates place against the full measured debt band, young
        # ones against the clamped view; every placement decrements both.
        now = time.time()
        shadow_full = {
            b.url: self._placement_capacity(b, candidate_aged=True)
            for b in backends}
        shadow_young = {
            b.url: self._placement_capacity(b, candidate_aged=False)
            for b in backends}
        plan: List[Tuple[Tuple[Program, PausedInfo], BackendState]] = []
        for state, info in self._packing_order(selected):
            required = state.total_tokens + BUFFER_PER_PROGRAM
            aged = state.wait_seconds(now) > AGED_WAITER_PROMOTE_S
            shadow = shadow_full if aged else shadow_young
            fitting = [b for b in backends if shadow[b.url] >= required]
            if not fitting:
                return None
            target = max(fitting, key=lambda b: shadow[b.url])
            shadow_full[target.url] -= required
            if aged:
                # The young view never held the band an aged placement
                # spends from: subtracting `required` from it charged the
                # band twice, drove the young shadow negative, and the
                # "infeasible" plan then trimmed the AGED candidate to
                # admit a young one (audit 2026-08-22 finding 2).
                # Re-couple instead: young may never exceed full.
                shadow_young[target.url] = min(shadow_young[target.url],
                                               shadow_full[target.url])
            else:
                shadow_young[target.url] -= required
            plan.append(((state, info), target))
        return plan

    def _choose_replica(
        self, required_tokens: float, backends: List[BackendState],
        program_id: Optional[str] = None,
    ) -> Optional[BackendState]:
        """Replica choice: the fitting backend with the MOST available
        capacity — the papers' rule (ThunderAgent §4.3.2 routes a resuming
        program "to the node with the most available capacity"; MORI §4.3.1
        promotes waiting-queue programs "selecting the replica with the most
        available capacity first"). Load-balances across replicas: a
        tightest-fit rule would concentrate work on the busiest replica and
        leave empty ones idle. Returns None if nothing fits.

        program_id identifies the candidate for the memory-claim adjustment
        (see _placement_capacity); with no active claim the behavior is
        exactly the historical most-available rule.
        """
        fitting = [b for b in backends
                   if self._placement_capacity(b, program_id) >= required_tokens]
        if not fitting:
            return None
        return max(fitting, key=lambda b: self._placement_capacity(b, program_id))

    def _find_placement(
        self, state: Program, info: PausedInfo, now: float,
        backends: List[BackendState],
    ) -> Optional[BackendState]:
        """Find a backend among `backends` that fits the candidate.

        Direct placement first, via _choose_replica (the fitting backend
        with the most available capacity) — then, under the idleness policy,
        a swap (demote-to-fit): the candidate may displace ACTING residents
        strictly more idle than itself. Without the swap, an exactly-full
        backend never frees itself for ready work — demotion alone only
        triggers on overflow. Under the size policy the swap is disabled:
        its eligibility rule is inherently ι-based, and acting-token decay
        is the paper's mechanism there.

        The caller restricts `backends` (a CPU-tier candidate passes only its
        origin; waiting/new candidates pass all healthy backends). For the
        swap, the candidate is removed from the pool BEFORE victims are
        admitted — its own CPU reservation must not count against the DRAM
        budget while it is leaving — and restored if no swap succeeds.
        Returns the chosen backend, or None having changed nothing.
        """
        from ..backend.state import BUFFER_PER_PROGRAM

        required = state.total_tokens + BUFFER_PER_PROGRAM
        target = self._choose_replica(required, backends, state.program_id)
        if target is not None:
            return target
        if self.victim_policy != "idleness" or not backends:
            return None
        # Measured governor (audit 2026-08-22 finding 2): the swap sizes
        # against the ledger (demotions only move the ledger), so on a
        # backend whose LEDGER already fits the candidate it demotes
        # nobody and places directly — bypassing the governor that just
        # refused this candidate in _choose_replica. Engine truth vetoes
        # the swap the same way it vetoes direct placement.
        swap_backends = [
            b for b in backends
            if self._measured_gate(b) != "backlogged"
            and not (self._measured_gate(b) == "healthy"
                     and self._measured_room(b) < required)]
        if not swap_backends:
            return None
        self.global_waiting_queue.pop(state.program_id, None)
        target = self._demote_to_fit(state, required, now, swap_backends)
        if target is None:
            self.global_waiting_queue[state.program_id] = info
        return target

    def _demote_to_fit(
        self, candidate: Program, required_tokens: int, now: float,
        backends: List[BackendState],
    ) -> Optional[BackendState]:
        """MORI swap: make room for a request-ready candidate by pausing
        ACTING residents strictly more idle than it (most idle first).

        Called only by _find_placement, under the idleness victim policy —
        the eligibility rule is inherently ι-based; under the size policy
        decay is the paper's mechanism. The caller restricts `backends`: a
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
        from ..backend.state import BUFFER_PER_PROGRAM

        candidate_idleness = candidate.idleness(now)
        snap = self._claim_snapshot(now)

        def _capacity(b: BackendState) -> float:
            # Claim-adjusted LEDGER view of what the candidate may use.
            # Never the measured-maxed reading: demotions raise only the
            # ledger term, so sizing the swap against measured room pauses
            # victims that cannot make the number move (audit finding 3).
            # The claim owner on its own target sees REAL free capacity,
            # so its reclaim must be counted in the same real units below.
            return self._placement_capacity(b, candidate.program_id,
                                            ledger_only=True)

        for backend in sorted(backends, key=_capacity, reverse=True):
            victims = [
                (pid, s) for pid, s in self.programs.items()
                if s.backend_url == backend.url
                and s.status == ProgramStatus.ACTING
                and s.in_flight == 0
                and s.waiters == 0
                and s.idleness(now) > candidate_idleness
            ]
            if not victims:
                continue
            victims.sort(key=lambda x: (-x[1].idleness(now), x[1].total_tokens))
            # Feasibility check before touching anything, in the same units
            # the capacity view uses — a decayed victim frees less counted
            # weight than its raw tokens, and with decay off an ACTING
            # victim frees only its tool_coefficient-weighted share — so we
            # never demote without placing. The reclaim units must match
            # the capacity view for THIS candidate on THIS backend:
            #  - no claim here: counted_resume_weight (decayed under decay,
            #    else coefficient-weighted) — the base behavior;
            #  - claim owner on its target: the view is REAL free capacity
            #    (remaining_capacity()), which rises tool_coefficient ×
            #    tokens + buffer per demotion — NOT the decayed weight, and
            #    not raw tokens either (an ACTING resident only ever
            #    counted the weighted share, so only that much comes back);
            #  - non-owner on the target: the view is min(decayed, real −
            #    protected), and a demotion is only guaranteed to raise a
            #    min by the SMALLER of its terms' rises (min(A+x, B+y) >=
            #    min(A,B) + min(x,y)) — crediting the decayed weight alone
            #    overestimated recovery whenever the real-unit term binds
            #    and demoted victims without placing the candidate.
            claim_on_backend = (
                snap is not None and backend.url == snap.claim.backend_url)
            owner_on_target = (
                claim_on_backend
                and candidate.program_id == snap.claim.program_id)

            def _victim_reclaim(victim: Program) -> float:
                counted = backend.counted_resume_weight(victim, now)
                if not claim_on_backend:
                    return counted + BUFFER_PER_PROGRAM
                real = backend.tool_coefficient * victim.total_tokens
                if owner_on_target:
                    return real + BUFFER_PER_PROGRAM
                return min(counted, real) + BUFFER_PER_PROGRAM

            reclaimable = sum(_victim_reclaim(victim) for _, victim in victims)
            if _capacity(backend) + reclaimable < required_tokens:
                continue
            for pid, victim in victims:
                if _capacity(backend) >= required_tokens:
                    break
                self._pause_program(pid, victim)
                logger.info(
                    f"Swapped out idle program {pid} (idleness="
                    f"{victim.idleness(now):.3f}) for ready program "
                    f"{candidate.program_id} (idleness={candidate_idleness:.3f})"
                )
            if _capacity(backend) >= required_tokens:
                return backend
        return None

    async def _wait_for_resume_or_release(self, program_id: str, state: Program) -> None:
        """Wait for resume; if the waiting client disconnects, release the program.

        A cancelled wait with no other live request means nobody will ever
        consume the resume: leaving the program queued would let the scheduler
        later resume it as a zombie that occupies capacity but never sends a
        request. But release_program sets the shared waiting_event, so with
        sibling requests still waiting (or proxying), releasing here would
        tear the program down under them — only the last one out releases.
        """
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
                logger.info(f"Client for queued program {program_id} disconnected; releasing")
                # expected_state: the id may have been released and recreated
                # while this waiter was parked (reachably: resumed into an
                # active weight sync and held at the barrier recheck, which
                # an explicit release does not signal). Never delete the
                # recreated program by name.
                await self.release_program(program_id, expected_state=state)
            raise
        finally:
            state.waiters -= 1
        state.last_activity = time.time()
        # Reasoning starts now, not at arrival: queue wait is excluded
        # from the idleness signal.
        state.reasoning_since = state.last_activity

    async def _wait_for_resume(self, program_id: str, state: Program, timeout: float = 1800.0) -> None:
        """Wait for a paused program to be resumed.
        
        If timeout (30 min), force resume the program regardless of capacity.
        """
        if state.waiting_event is None:
            return
        
        try:
            await asyncio.wait_for(state.waiting_event.wait(), timeout=timeout)
        except asyncio.TimeoutError:
            logger.warning(f"Program {program_id} wait timeout after {timeout}s, forcing resume")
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
