"""Backend state management."""
import logging
import time
from typing import Optional, Dict, TYPE_CHECKING

from .metrics_base import MetricsClient
from .vllm_metrics import VLLMMetricsClient

if TYPE_CHECKING:
    from ..program.state import Program

from ..program.state import ProgramStatus

logger = logging.getLogger(__name__)

# Buffer tokens reserved per program for decode phase
DECODE_BUFFER = 512

# Default coefficient for acting tokens (can be overridden per backend)
DEFAULT_TOOL_COEFFICIENT = 1.0

# Buffer tokens reserved per active program (for decode headroom)
BUFFER_PER_PROGRAM = 100


class BackendState:
    """State of a single backend with metrics monitoring.
    
    Uses a MetricsClient for backend communication and parsing.
    """
    
    def __init__(
        self,
        url: str,
        tool_coefficient: float = DEFAULT_TOOL_COEFFICIENT,
        metrics_client: Optional[MetricsClient] = None,
        use_acting_token_decay: bool = False,
        acting_token_halflife: float = 5.0,
        ready_output_reserve_tokens: int = 0,
    ):
        self.url = url
        self.tool_coefficient = tool_coefficient
        self.use_acting_token_decay = use_acting_token_decay
        self.acting_token_halflife = acting_token_halflife
        self.ready_output_reserve_tokens = ready_output_reserve_tokens
        
        # Metrics client (handles backend communication and parsing)
        if metrics_client is None:
            metrics_client = VLLMMetricsClient(url)
        self.metrics_client = metrics_client
        
        # Program tracking - all token stats are computed from this dict
        # Key is program_id (str), value is Program object
        self._programs: Dict[str, "Program"] = {}
        
        # Future paused tokens: sum of tokens from REASONING programs marked for pause
        # These will be released when they transition to ACTING
        self.future_paused_tokens: int = 0
        
        # Flag to skip concurrent scheduling (non-blocking, allows temporary overflow)
        self.scheduling_in_progress: bool = False

        # Retired reservations: /programs/release deletes a program while its
        # request may still be decoding here — release cannot cancel the
        # backend-side request, so its KV is physically live until it
        # finishes. Unregistering alone would free fictional capacity and
        # over-admit; these keep the released-but-running footprint counted
        # until the last in-flight request finalizes (see
        # MultiBackendRouter._finalize_retired_reservation).
        self.retired_tokens: int = 0
        self.retired_count: int = 0

    @property
    def api_base_url(self) -> str:
        """OpenAI-compatible API base: the backend URL normalized to end in /v1.

        Every proxied API path must be built on this, not on the raw URL —
        the documented --backends format omits /v1, so raw concatenation
        (url + "/models") misses the prefix and 404s.
        """
        base = self.url.rstrip("/")
        if not base.endswith("/v1"):
            base = f"{base}/v1"
        return base

    @property
    def completions_url(self) -> str:
        """Chat completions API endpoint."""
        return f"{self.api_base_url}/chat/completions"
    
    # Delegate to metrics_client
    @property
    def healthy(self) -> bool:
        """Whether the backend is healthy (from metrics client)."""
        return self.metrics_client.healthy

    @property
    def is_monitoring(self) -> bool:
        """Whether the metrics client's own monitor loop is scraping."""
        return self.metrics_client.is_monitoring
    
    @property
    def cache_config(self):
        """Cache config from metrics client."""
        return self.metrics_client.cache_config
    
    @property
    def latest_metrics(self):
        """Latest metrics from metrics client."""
        return self.metrics_client.latest_metrics
    
    @property
    def metrics_history(self):
        """Metrics history from metrics client."""
        return self.metrics_client.metrics_history
    
    @property
    def reasoning_program_tokens(self) -> int:
        """Sum of tokens from all REASONING programs."""
        return sum(p.total_tokens for p in self._programs.values() 
                   if p.status == ProgramStatus.REASONING)
    
    @property
    def acting_program_tokens(self) -> int:
        """Sum of tokens from all ACTING programs."""
        return sum(p.total_tokens for p in self._programs.values() 
                   if p.status == ProgramStatus.ACTING)
    
    @property
    def active_program_tokens(self) -> int:
        """Computed: reasoning_tokens + tool_coefficient * acting_tokens."""
        return int(self.reasoning_program_tokens + self.tool_coefficient * self.acting_program_tokens)
    
    @property
    def active_program_count(self) -> int:
        """Number of active (REASONING + ACTING) programs."""
        return len(self._programs)

    def request_headroom_tokens(self, program: "Program") -> int:
        """Decode-growth headroom held by one backend-bound program.

        A REASONING program has at least one request about to use the backend.
        Concurrent branches need one reservation each; ordinary and
        reservation-gated waiters are included so waking a group cannot create
        unaccounted demand between placement and the in-flight commit.
        """
        if self.ready_output_reserve_tokens <= 0:
            return 0
        live_requests = (
            program.in_flight
            + program.waiters
            + program.reservation_waiters
        )
        if program.status == ProgramStatus.REASONING:
            multiplicity = max(1, live_requests)
        else:
            # A reservation/headroom-gated sibling deliberately lets the
            # resident flip ACTING so it can be demoted. The pending request
            # remains real backend-bound demand during that handoff.
            multiplicity = live_requests
        return self.ready_output_reserve_tokens * multiplicity

    @property
    def request_headroom_tokens_total(self) -> int:
        return sum(self.request_headroom_tokens(program)
                   for program in self._programs.values())
    
    @property
    def reasoning_program_count(self) -> int:
        """Number of REASONING programs."""
        return sum(1 for p in self._programs.values() if p.status == ProgramStatus.REASONING)
    
    @property
    def acting_program_count(self) -> int:
        """Number of ACTING programs."""
        return sum(1 for p in self._programs.values() if p.status == ProgramStatus.ACTING)
    
    @property
    def total_program_tokens(self) -> int:
        """Sum of tokens from all programs on this backend."""
        return sum(p.total_tokens for p in self._programs.values())
    
    @property
    def shared_prefix_tokens(self) -> int:
        """Diagnostic sum of engine-attested first-request cache hits.

        NEVER a capacity credit — see the Capacity Check section below.
        """
        return sum(p.shared_prefix_tokens for p in self._programs.values())

    @property
    def marked_program_count(self) -> int:
        """Number of programs on this backend marked for pause."""
        return sum(1 for p in self._programs.values() if p.marked_for_pause)

    @property
    def active_program_tokens_ratio(self) -> float:
        """Ratio of active program tokens to total capacity."""
        if not self.cache_config or self.cache_config.total_tokens_capacity == 0:
            return 0.0
        return self.active_program_tokens / self.cache_config.total_tokens_capacity
    
    # -------------------------------------------------------------------------
    # Capacity Check
    #
    # There is deliberately NO prefix-dedup credit in these formulas: a prefix
    # shared by two tracked programs is counted twice (conservative). The
    # engine's cached_tokens attests that dedup happened at one instant —
    # against whatever was cached at that moment: another tracked program's
    # KV, a released program's leftover blocks, or an external store (LMCache)
    # — NOT that a currently counted resident still owns those blocks.
    # Subtracting it over-admits: release the source and the recipient's
    # credit keeps "freeing" capacity nobody else is counting; migrate the
    # recipient and the credit follows it to a replica that never held the
    # prefix. Sound credit needs engine-side contributor/refcount attribution;
    # until that exists, zero credit is the only safe router-side value.
    # First-request cached_tokens is still recorded per program, but purely as
    # a diagnostic (Program.shared_prefix_tokens).
    # -------------------------------------------------------------------------

    def has_capacity(self, extra_tokens: int = 0, extra_count: int = 0) -> bool:
        """Check if adding extra tokens/programs would exceed capacity.

        Constraint: active_tokens + buffer <= total_capacity
        where buffer = (active_count + extra_count) * BUFFER_PER_PROGRAM
        """
        if not self.cache_config:
            return True  # No config, assume ok

        tokens = self.active_program_tokens + self.retired_tokens + extra_tokens
        count = self.active_program_count + self.retired_count + extra_count
        buffer = count * BUFFER_PER_PROGRAM
        request_headroom = (
            self.request_headroom_tokens_total
            + extra_count * self.ready_output_reserve_tokens
        )
        required = tokens + buffer + request_headroom
        return required <= self.cache_config.total_tokens_capacity
    
    def capacity_overflow(self, include_future_release: bool = False) -> int:
        """Return how many tokens we're over capacity (0 if within capacity).

        Formula: active_tokens + buffer - capacity
        where buffer = active_count * BUFFER_PER_PROGRAM
        
        Args:
            include_future_release: If True, subtract future_paused_tokens
                                   plus the per-program buffer each marked
                                   program will free when it actually pauses.
                                   Use this when checking if more programs
                                   need to be paused.
        """
        if not self.cache_config:
            return 0
        buffer = (self.active_program_count + self.retired_count) * BUFFER_PER_PROGRAM
        required = (self.active_program_tokens + self.retired_tokens + buffer
                    + self.request_headroom_tokens_total)
        if include_future_release:
            required -= self.future_paused_tokens + self.marked_program_count * BUFFER_PER_PROGRAM
        overflow = required - self.cache_config.total_tokens_capacity
        return max(0, overflow)
    
    def remaining_capacity(self) -> int:
        """Return remaining capacity for new programs (can be negative if over capacity)."""
        if not self.cache_config:
            return float('inf')
        buffer = (self.active_program_count + self.retired_count) * BUFFER_PER_PROGRAM
        used = (self.active_program_tokens + self.retired_tokens + buffer
                + self.request_headroom_tokens_total)
        return self.cache_config.total_tokens_capacity - used

    def counted_resume_weight(self, program: "Program", now: Optional[float] = None) -> float:
        """Counted capacity weight of a registered program, in the units the
        resume-side arithmetic uses (remaining_capacity_with_decay when
        decay is on, remaining_capacity otherwise), EXCLUDING the
        per-program buffer. For an ACTING program this is exactly what
        unregistering it frees: the decayed value under decay, otherwise
        tool_coefficient × tokens — NOT its raw token count. The swap
        preflight must reclaim in these units, or with acting_token_weight
        < 1 it overestimates what an eviction frees and demotes victims
        without fitting the candidate.
        """
        if program.status != ProgramStatus.ACTING:
            return float(program.total_tokens)
        if self.use_acting_token_decay:
            if program.acting_since is None:
                # Mirrors remaining_capacity_with_decay below: an ACTING
                # program with no timestamp contributes nothing to the
                # decayed sum, so evicting it frees only its buffer.
                return 0.0
            if now is None:
                now = time.time()
            t = now - program.acting_since
            return program.total_tokens * (2.0 ** (-t / self.acting_token_halflife))
        return program.total_tokens * self.tool_coefficient

    def remaining_capacity_with_decay(
        self, now: Optional[float] = None,
    ) -> int:
        """Remaining capacity with exponential decay on acting tokens.

        Each ACTING program's tokens are weighted by 2^(-t/halflife), where t
        is seconds since entering ACTING. The paper (Fig. 6b) measures decay
        per scheduler tick, so the half-life defaults to the scheduler
        interval; the old hardcoded 2^-t behavior corresponds to halflife=1.
        Used by resume logic to optimistically estimate available capacity.
        """
        if not self.cache_config:
            return float('inf')
        if now is None:
            now = time.time()
        acting_decayed = 0.0
        for p in self._programs.values():
            if p.status == ProgramStatus.ACTING:
                acting_decayed += self.counted_resume_weight(p, now)
        # Retired reservations never decay: they cover requests that are
        # actively decoding (REASONING-like), just for a deleted program.
        effective_tokens = int(self.reasoning_program_tokens + acting_decayed
                               + self.retired_tokens)
        buffer = (self.active_program_count + self.retired_count) * BUFFER_PER_PROGRAM
        used = effective_tokens + buffer + self.request_headroom_tokens_total
        return self.cache_config.total_tokens_capacity - used

    # -------------------------------------------------------------------------
    # Program Registration
    # -------------------------------------------------------------------------
    
    def register_program(self, program_id: str, program: "Program") -> None:
        """Register a program with this backend.
        
        All token stats (reasoning_program_tokens, acting_program_tokens, etc.)
        are computed from the registered programs.
        """
        self._programs[program_id] = program
    
    def unregister_program(self, program_id: str) -> None:
        """Unregister a program from this backend."""
        self._programs.pop(program_id, None)
    
    # -------------------------------------------------------------------------
    # Metrics Monitoring (delegated to metrics_client)
    # -------------------------------------------------------------------------
    
    async def start_monitoring(self, interval: float = 5.0):
        """Start background metrics monitoring for this backend."""
        await self.metrics_client.start_monitoring(interval)
    
    async def stop_monitoring(self):
        """Stop background metrics monitoring."""
        await self.metrics_client.stop_monitoring()
    
    async def fetch_metrics(self) -> bool:
        """Fetch metrics from vLLM."""
        return await self.metrics_client.fetch_metrics()
    
    async def fetch_cache_config(self) -> bool:
        """Fetch cache config from vLLM."""
        return await self.metrics_client.fetch_cache_config()
    
    def to_dict(self, *, paused_program_count: Optional[int] = None) -> dict:
        """Convert to dict for API response."""
        if paused_program_count is None:
            paused_program_count = 0
        
        # Program state info
        result = {
            "url": self.url,
            "active_program_tokens": self.active_program_tokens,
            "reasoning_program_tokens": self.reasoning_program_tokens,
            "acting_program_tokens": self.acting_program_tokens,
            "active_program_count": self.active_program_count,
            "reasoning_program_count": self.reasoning_program_count,
            "acting_program_count": self.acting_program_count,
            "active_program_tokens_ratio": round(self.active_program_tokens_ratio, 4),
            "total_program_tokens": self.total_program_tokens,
            "paused_program_count": paused_program_count,
            "future_paused_tokens": self.future_paused_tokens,
            # Released-but-still-running requests (see retired reservation)
            "retired_program_tokens": self.retired_tokens,
            "retired_program_count": self.retired_count,
            "shared_prefix_tokens": self.shared_prefix_tokens,  # diagnostic, not a credit
            # Deprecated compat field: the old capacity credit. Its only safe
            # value is 0 (see the Capacity Check rationale above); kept so
            # existing dashboards reading it don't break on a missing key.
            "shared_tokens": 0,
            "buffer_per_program": BUFFER_PER_PROGRAM,
            "ready_output_reserve_tokens": self.ready_output_reserve_tokens,
            "request_headroom_tokens": self.request_headroom_tokens_total,
            "capacity_overflow": self.capacity_overflow(),
        }
        
        # Merge metrics client info
        result.update(self.metrics_client.to_dict())
        
        return result
