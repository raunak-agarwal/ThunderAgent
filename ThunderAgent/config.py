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
    # Auto-release programs after this many seconds without any request/response
    # activity (idle lease). Covers clients that never call /programs/release.
    # 0 (default) disables: programs persist until released, so legitimate
    # long tool or human waits are never deleted. Production launchers that
    # accept the re-prefill cost opt in explicitly (thunderagent_serve.py
    # uses 1800).
    program_lease_seconds: float = 0.0
    # Growing memory claim (tr mode): the request-ready program that has
    # waited longest holds a claim — an amount of memory on one backend that
    # other programs may not use. The claim starts at zero and grows with
    # waiting time w as protected(w) = ceil(need × (1 − 2^(−w/halflife)))
    # toward the full requirement (need = total_tokens + BUFFER_PER_PROGRAM),
    # so freed memory converts into a reservation gradually instead of being
    # eaten chunk by chunk by smaller programs admitted behind the waiter.
    # 0 disables the feature entirely (admission behavior is then identical
    # to the no-claim scheduler). Must be finite and >= 0.
    memory_claim_halflife: float = 5.0
    # Wait (seconds) at which the claim stops growing asymptotically and
    # covers the owner's full need exactly. Must be >= memory_claim_halflife.
    memory_claim_max_wait: float = 60.0
    # Activation threshold (seconds): a claim only exists while its owner
    # has waited at least this long; shorter waits see the plain greedy
    # scheduler (no floor, no demotions). The wait clock still runs from
    # the true queue time, so at activation protected(w) starts from the
    # full wait, not zero. Must be finite and >= 0; 0 = a claim may start
    # immediately.
    memory_claim_min_wait: float = 0.0
    # Demotion policy while a claim is active. "floor": demote tool-call
    # residents until real free capacity covers protected(w), banking freed
    # memory as the floor grows. "admit": demote only when the evictions
    # complete the owner's admission in the same pass; infeasible passes
    # demote nobody (an eviction that merely feeds the floor requeues work
    # whose own wait then earns the next claim). Non-owner admission
    # enforcement is identical in both modes.
    memory_claim_demotion: str = "floor"
    # Cap on the passive floor as a fraction of the target's total
    # capacity: protected(w) never exceeds max_frac x capacity, so the
    # rest of the backend always stays contestable by non-owners. The
    # owner's admission condition (real free >= need) is not capped.
    # Must be in (0, 1]; 1.0 = uncapped.
    memory_claim_max_frac: float = 1.0
    # Victim grace window (seconds) for claim demotions: a program that
    # entered ACTING less than this long ago may not be evicted for a
    # claim owner — measured tool gaps are ~0.2s at the median, so a
    # fresh tool-caller is moments from its next request and evicting it
    # just creates the next queued claimant. Genuinely-away programs stay
    # evictable; the negative-capacity thrash guard is unaffected.
    # Must be finite and >= 0; 0 = no grace (previous behavior).
    memory_claim_victim_grace: float = 0.0


# Global config instance (set by __main__.py before app starts)
_config: Config = Config()


def get_config() -> Config:
    """Get the global config instance."""
    return _config


def set_config(config: Config) -> None:
    """Set the global config instance."""
    global _config
    _config = config
