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
    # None means one scheduler tick (the paper's per-tick decay). 1.0
    # reproduces the old hardcoded 2^-t behavior.
    acting_token_halflife: Optional[float] = None
    # Count in-flight requests per program so programs with parallel LLM calls
    # (subagent fan-out sharing a program_id) only transition to ACTING when
    # the last request finishes. Off by default (first-response-wins).
    track_in_flight: bool = False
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


# Global config instance (set by __main__.py before app starts)
_config: Config = Config()


def get_config() -> Config:
    """Get the global config instance."""
    return _config


def set_config(config: Config) -> None:
    """Set the global config instance."""
    global _config
    _config = config
