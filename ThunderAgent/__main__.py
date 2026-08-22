"""ThunderAgent entry point for `python -m ThunderAgent`."""
import argparse
import sys


def main() -> int:
    parser = argparse.ArgumentParser(
        description="ThunderAgent - Program State Tracking Proxy for vLLM",
        prog="python -m ThunderAgent",
    )
    parser.add_argument("--host", default="0.0.0.0", help="Host to bind to")
    parser.add_argument("--port", type=int, default=8300, help="Port to bind to")
    parser.add_argument("--log-level", default="info", help="Log level")
    parser.add_argument("--backends", default="http://localhost:8000", 
                        help="Comma-separated list of vLLM backend URLs")
    parser.add_argument("--router", default="tr", choices=["default", "tr"],
                        help="Router mode: 'default' (pure proxy) or 'tr' (capacity scheduling)")
    parser.add_argument("--backend-type", default="vllm", choices=["vllm", "sglang", "skyrl"],
                        help="Backend type: 'vllm', 'sglang', or 'skyrl'")
    parser.add_argument("--profile", action="store_true", 
                        help="Enable profiling (track prefill/decode/tool_call times)")
    parser.add_argument("--profile-dir", default="/tmp/thunderagent_profiles", 
                        help="Directory for profile CSV output")
    parser.add_argument("--metrics", action="store_true",
                        help="Enable vLLM metrics monitoring")
    parser.add_argument("--metrics-interval", type=float, default=5.0,
                        help="Interval in seconds between metrics fetches (default: 5.0)")
    parser.add_argument("--scheduler-interval", type=float, default=5.0,
                        help="Interval in seconds between scheduler checks (default: 5.0)")
    parser.add_argument("--acting-token-weight", type=float, default=1.0,
                        help="Weight for acting tokens in capacity calculation (default: 1.0)")
    parser.add_argument("--use-acting-token-decay", action="store_true",
                        help="Use exponential decay for acting tokens in resume capacity calculation")
    parser.add_argument("--acting-token-halflife", type=float, default=None,
                        help="Half-life in seconds for acting-token decay, weight=2^(-t/halflife) "
                             "(default: one scheduler tick; 1.0 reproduces the old 2^-t)")
    parser.add_argument("--in-flight-tracking", dest="track_in_flight",
                        action="store_true", default=True,
                        help="DEPRECATED no-op: in-flight tracking is always on now (a "
                             "program transitions to ACTING only when its last concurrent "
                             "request finishes). Capacity still tracks the largest branch, "
                             "so subagents should use their own program_id")
    parser.add_argument("--cpu-cache-tokens", type=int, default=0,
                        help="Modeled per-backend CPU DRAM budget in TOKENS, not GiB. "
                             "Convert LMCache's L1 size via bytes/token measured "
                             "empirically (prefill a known prompt on an empty cache, "
                             "read LMCache /status memory_used_bytes). On the production "
                             "GLM-5.2-NVFP4 TP=8 stack, ~50,784 B/token is per TP worker, "
                             "so an 800 GiB node-wide pool holds ~2.11M logical tokens "
                             "(use 2000000 with margin). A "
                             "demotion enters the CPU tier only if it fits and then "
                             "keeps origin affinity (0 = no offloading modeled, "
                             "demotions are discarded)")
    parser.add_argument("--victim-policy", default="size", choices=["size", "idleness"],
                        help="Pause/resume ordering: 'size' = smallest context first "
                             "(ThunderAgent paper), 'idleness' = most idle first on pause, "
                             "least idle first on resume (MORI-style)")
    parser.add_argument("--memory-claim", type=float, default=5.0,
                        help="Master switch and activation threshold (seconds) for the "
                             "memory claim: the longest-waiting request-ready program "
                             "earns a claim once it has waited at least this long; the "
                             "fence still grows from the FULL wait at activation. "
                             "0 disables the claim feature entirely (default: 5.0)")
    parser.add_argument("--memory-claim-halflife", type=float, default=5.0,
                        help="Fence shape for the memory claim. > 0: the protected "
                             "floor grows as ceil(need*(1-2^(-wait/halflife))) — the "
                             "ceil reaches the full need at ~halflife*log2(need) "
                             "seconds. 0: the fence is full-size the moment the claim "
                             "starts. The off switch is --memory-claim 0, not this "
                             "(default: 5.0)")
    parser.add_argument("--memory-claim-victim-grace", type=float, default=0.0,
                        help="Grace window in seconds: a program that entered a tool "
                             "call less than this long ago may not be evicted to make "
                             "room for a claim owner (its next request is typically "
                             "moments away; evicting it creates the next queued "
                             "claimant). Genuinely-away programs stay evictable "
                             "(default: 0 = no grace)")
    parser.add_argument("--queue-wait-fallback", type=float, default=0.0,
                        help="Hard ceiling in seconds on router-side queueing: a "
                             "request-ready program waiting longer than this is "
                             "admitted under the DECAYED capacity reading (plain "
                             "greedy rule), bypassing the claim floor and the "
                             "owner's strict real-free test, throttled to ~2 "
                             "admissions per pass (default: 0 = off; the 1800s "
                             "force-resume backstop always remains)")
    parser.add_argument("--measured-kv-admission", type=float, default=0.0,
                        help="Utilization ceiling in [0, 1]: admission may also "
                             "pass when the engine's MEASURED KV usage plus "
                             "recently-admitted pending stays under this fraction "
                             "of capacity — the booking ledgers count offloaded/"
                             "reclaimable KV as resident and can read full while "
                             "the engine runs 60-85%. Disables itself on stale "
                             "metrics or an engine queue deeper than the fed-engine "
                             "target (a small standing queue is healthy) "
                             "(default: 0 = off)")
    parser.add_argument("--turn-level-admission", action="store_true",
                        help="Admit per TURN, not per resident program: a "
                             "program books no capacity between turns, and "
                             "every arriving request must fit its full "
                             "context under the measured ceiling "
                             "(--measured-kv-admission, required) before "
                             "it is forwarded. Queued turns release "
                             "strictly oldest-first; requests under 0.5%% "
                             "of capacity bypass the queue. Replaces the "
                             "claim/fallback/guard machinery while on.")
    parser.add_argument("--turn-decode-allowance", type=int, default=8192,
                        help="Turn-level mode: tokens charged per live "
                             "turn on top of its context estimate, "
                             "covering decode output the account cannot "
                             "see (default 8192).")
    parser.add_argument("--program-lease-seconds", type=float, default=0.0,
                        help="Auto-release programs after this many seconds without "
                             "activity, for clients that never call /programs/release. "
                             "Costs one re-prefill if the client returns; long tool or "
                             "human waits beyond the lease are lost (default: 0 = "
                             "disabled, programs persist until released)")
    args = parser.parse_args()

    # Set config BEFORE importing app
    from .config import Config, set_config
    
    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    config = Config(
        backends=backends,
        router_mode=args.router,
        backend_type=args.backend_type,
        profile_enabled=args.profile,
        profile_dir=args.profile_dir,
        metrics_enabled=args.metrics,
        metrics_interval=args.metrics_interval,
        scheduler_interval=args.scheduler_interval,
        acting_token_weight=args.acting_token_weight,
        use_acting_token_decay=args.use_acting_token_decay,
        acting_token_halflife=args.acting_token_halflife,
        program_lease_seconds=args.program_lease_seconds,
        victim_policy=args.victim_policy,
        cpu_cache_tokens=args.cpu_cache_tokens,
        memory_claim=args.memory_claim,
        memory_claim_halflife=args.memory_claim_halflife,
        memory_claim_victim_grace=args.memory_claim_victim_grace,
        queue_wait_fallback=args.queue_wait_fallback,
        measured_kv_admission=args.measured_kv_admission,
        turn_level_admission=args.turn_level_admission,
        turn_decode_allowance=args.turn_decode_allowance,
    )
    set_config(config)
    
    print(f"🚀 Router mode: {args.router}")
    if args.profile:
        print(f"📊 Profiling enabled - CSV output: {args.profile_dir}/step_profiles.csv")
    
    if args.metrics:
        print(f"📈 Metrics monitoring enabled - interval: {args.metrics_interval}s")
    
    if args.router == "tr":
        print(f"⏱️  Scheduler interval: {args.scheduler_interval}s")
        print(f"⚖️  Acting token weight: {args.acting_token_weight}")
        if args.use_acting_token_decay:
            print("📉 Acting token decay: enabled (2^-t)")

    # Import uvicorn here to avoid import errors if not installed
    try:
        import uvicorn
    except ImportError:
        print("Error: uvicorn is required. Install with: pip install uvicorn", file=sys.stderr)
        return 1

    # Import app after config is set
    from .app import app

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
