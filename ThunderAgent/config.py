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
    # waited longest holds a claim — an amount of memory on one backend
    # that other programs may not use. `memory_claim` is the MASTER SWITCH
    # and the activation threshold in one value (--memory-claim W): 0
    # disables the feature entirely (no wait clock, no claim; admission
    # behavior identical to the no-claim scheduler); W > 0 means a claim
    # only starts once its owner has waited >= W seconds, and shorter
    # waits see the plain greedy scheduler. The wait clock runs from the
    # true queue time, so at activation the fence starts from the full
    # wait, not zero. Must be finite and >= 0.
    memory_claim: float = 5.0
    # Fence shape. > 0: the protected floor grows with waiting time w as
    # protected(w) = ceil(need × (1 − 2^(−w/halflife))) toward the full
    # requirement (need = total_tokens + BUFFER_PER_PROGRAM), so freed
    # memory converts into a reservation gradually instead of being eaten
    # chunk by chunk by smaller programs admitted behind the waiter; the
    # ceil closes the asymptote at w ~ halflife × log2(need), so the full
    # need is protected in bounded time. 0: the fence is full-size the
    # moment the claim starts. Must be finite and >= 0 (the off switch is
    # memory_claim, not this).
    memory_claim_halflife: float = 5.0
    # Victim grace window (seconds) for claim demotions: a program that
    # entered ACTING less than this long ago may not be evicted for a
    # claim owner — measured tool gaps are ~0.2s at the median, so a
    # fresh tool-caller is moments from its next request and evicting it
    # just creates the next queued claimant. Genuinely-away programs stay
    # evictable; the negative-capacity thrash guard is unaffected.
    # Must be finite and >= 0; 0 = no grace (previous behavior).
    memory_claim_victim_grace: float = 0.0
    # Queue-wait fallback (seconds): a hard ceiling on router-side
    # queueing. Any request-ready queued program that has waited longer
    # than this is admitted under the DECAYED capacity reading (the plain
    # greedy admission rule), bypassing the claim floor and the owner's
    # strict real-free test — throttled to ~2 admissions per reconcile
    # pass so a pile-up cannot slam the engine at once. Generalizes the
    # 1800s force-resume, which remains as the capacity-blind backstop.
    # Must be finite and >= 0; 0 (default) = off.
    queue_wait_fallback: float = 0.0
    # Measured-KV admission ceiling (--measured-kv-admission): admission
    # may also pass when the ENGINE's measured KV usage plus
    # recently-admitted pending stays under this fraction of capacity —
    # the booking ledgers count offloaded/reclaimable KV as resident and
    # read full while the engine runs 60-85%. Must be in [0, 1];
    # 0 (default) = off.
    measured_kv_admission: float = 0.0

    # Turn-level admission: admit per TURN, not per resident program — a
    # program books no capacity between turns and every arriving request
    # must fit its full context under the measured ceiling. Requires
    # measured_kv_admission > 0 to have any effect.
    turn_level_admission: bool = False
    turn_decode_allowance: int = 8192


# Global config instance (set by __main__.py before app starts)
_config: Config = Config()


def get_config() -> Config:
    """Get the global config instance."""
    return _config


def set_config(config: Config) -> None:
    """Set the global config instance."""
    global _config
    _config = config
