"""ThunderAgent configuration."""
from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class Config:
    """ThunderAgent configuration (set via command line args)."""
    # Backend configuration
    backends: List[str] = field(default_factory=lambda: ["http://localhost:8000"])
    
    # Router mode: "default" (pure proxy) or "tr" (capacity scheduling)
    router_mode: str = "tr"

    # Backend type: "vllm", "sglang", or "skyrl"
    backend_type: str = "vllm"
    
    # Profile configuration
    profile_enabled: bool = False
    profile_dir: str = "/tmp/thunderagent_profiles"
    
    # Metrics monitoring configuration
    metrics_enabled: bool = False
    metrics_interval: float = 5.0  # seconds between metrics fetch
    
    # Scheduler configuration
    scheduler_interval: float = 5.0  # seconds between scheduler checks
    acting_token_weight: float = 1.0  # weight for acting tokens in capacity calculation
    use_acting_token_decay: bool = False  # use exponential decay for acting tokens in resume logic
    # Half-life in seconds for acting-token decay: weight = 2^(-t/halflife).
    # None means one scheduler tick. The paper's f(t) = 2^-t leaves t's
    # units open (Thm. F.1 admits both wall-clock time and monitor ticks);
    # we read it per tick. 1.0 reproduces the old hardcoded 2^-t behavior.
    acting_token_halflife: Optional[float] = None
    # In-flight requests per program are always counted, and a program only
    # transitions to ACTING when its last concurrent request finishes —
    # a premature flip made a still-decoding program eligible for decay and
    # pause (fictional capacity). Not configurable: capacity still tracks
    # the largest branch (max, not the prefix+suffixes sum), so same-ID
    # fan-out remains under-counted — subagents should use their own
    # program_id.
    # Modeled per-backend CPU DRAM budget in TOKENS. LMCache sizes its L1
    # in GiB, not tokens — convert via bytes/token, measured EMPIRICALLY
    # (prefill a known prompt on an empty cache, read LMCache /status
    # memory_used_bytes; the dense-geometry formula can be far off for
    # MoE/MLA models). On the production GLM-5.2-NVFP4 TP=8 stack, the
    # measured ≈50,784 B/token is PER TP worker. An 800 GiB node-wide pool
    # therefore holds 800*2^30/(50,784*8) ≈ 2.11M logical tokens; use
    # 2,000,000 to leave margin. Always account for every TP worker that
    # stores a KV shard rather than treating a per-worker reading as a
    # node-wide reading.
    # A demotion enters the CPU tier only if it fits, else it goes to the
    # waiting tier (MORI §4.3.1's admission rule; the overflow never
    # displaces a CPU resident) and then keeps origin affinity and top
    # resume priority. 0 (default) models no offloading layer: every
    # demotion is discarded to the waiting tier — nothing is presumed
    # CPU-resident without evidence.
    cpu_cache_tokens: int = 0
    # Victim selection for pause/resume ordering:
    #   "size"     — smallest context first (ThunderAgent paper)
    #   "idleness" — most idle first on pause, least idle first on resume
    #                (MORI-style, arXiv:2606.00866; router-side half only)
    victim_policy: str = "size"
    # Optional continuous fairness overlay for request-ready programs waiting
    # on admission. Every H seconds halves the current TA/MORI service cost;
    # tool time does not count. Zero disables the overlay and preserves the
    # paper policies.
    ready_fairness_halflife: float = 0.0
    # Wait before fairness may pin a backend and drain it using non-decayed
    # capacity. None preserves the original fairness behavior by inheriting
    # ready_fairness_halflife; 0 disables the exclusive reservation while
    # retaining continuous fairness ordering.
    ready_reservation_after: Optional[float] = None
    # Optional per-live-request KV headroom in tokens. This protects the
    # prompt reservation from output growth while a request is decoding and
    # makes simultaneous long-context returners queue by token demand rather
    # than by a fixed request-count limit. Zero preserves the old accounting.
    ready_output_reserve_tokens: int = 0
    # Auto-release programs after this many seconds without any request/response
    # activity (idle lease). Covers clients that never call /programs/release.
    # 0 (default) disables: programs persist until released, so legitimate
    # long tool or human waits are never deleted. Production launchers that
    # accept the re-prefill cost opt in explicitly (thunderagent_serve.py
    # uses 1800).
    program_lease_seconds: float = 0.0


# Global config instance (set by __main__.py before app starts)
_config: Config = Config()


def get_config() -> Config:
    """Get the global config instance."""
    return _config


def set_config(config: Config) -> None:
    """Set the global config instance."""
    global _config
    _config = config
