"""ThunderAgent launcher.

Builds the router explicitly (rather than through ThunderAgent.app's
config-driven singleton) and adds deployment niceties the stock CLI lacks:
waits for the backend to report KV capacity before starting, refuses to run
tr mode without a capacity reading, and defaults metrics/profiling/decay on.
"""
import argparse
import asyncio
import contextlib
import sys


def main() -> int:
    ap = argparse.ArgumentParser(description="ThunderAgent launcher")
    ap.add_argument("--backends", default="http://127.0.0.1:8001")
    ap.add_argument("--backend-type", default="vllm", choices=["vllm", "sglang", "skyrl"])
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--log-level", default="info")
    ap.add_argument("--router", default="tr", choices=["default", "tr"])
    ap.add_argument("--scheduler-interval", type=float, default=5.0)
    ap.add_argument("--acting-token-weight", type=float, default=1.0)
    ap.add_argument("--use-acting-token-decay", dest="decay", action="store_true", default=True)
    ap.add_argument("--no-acting-token-decay", dest="decay", action="store_false")
    ap.add_argument("--acting-token-halflife", type=float, default=1.0,
                    help="Decay half-life in seconds, weight=2^(-t/halflife). "
                         "Default 1.0 = main's original 2^-t curve, pinned for "
                         "production parity (5s of tool time counts ~3.1%% of the "
                         "tokens, vs 50%% at the paper-tick halflife) until the C48 "
                         "A/B in the canary runbook says otherwise. Pass 0 for the "
                         "paper-tick default (one scheduler interval).")
    ap.add_argument("--in-flight-tracking", dest="track_in_flight",
                    action="store_true", default=True,
                    help="DEPRECATED no-op: in-flight tracking is always on now (a "
                         "program transitions to ACTING only when its last concurrent "
                         "request finishes — the off state let a still-decoding program "
                         "be decayed or paused). Capacity still tracks the largest "
                         "branch; subagents should use their own program_id")
    ap.add_argument("--cpu-cache-tokens", type=int, default=0,
                    help="Modeled per-backend CPU DRAM budget in TOKENS, not GiB. "
                         "Convert LMCache's L1 size via bytes/token measured "
                         "empirically (prefill a known prompt on an empty cache, read "
                         "LMCache /status memory_used_bytes). On the production "
                         "GLM-5.2-NVFP4 TP=8 stack, ~50,784 B/token is per TP worker, "
                         "so an 800 GiB node-wide pool holds ~2.11M logical tokens "
                         "(use 2000000 with margin). A demotion "
                         "enters the CPU tier only if it fits and then keeps origin "
                         "affinity (0 = no offloading modeled, demotions are discarded)")
    ap.add_argument("--victim-policy", default="size", choices=["size", "idleness"],
                    help="'size' = smallest context first (paper), 'idleness' = MORI-style "
                         "most-idle-first pause / least-idle-first resume")
    ap.add_argument("--memory-claim", type=float, default=5.0,
                    help="Master switch and activation threshold (seconds) for the "
                         "memory claim: the longest-waiting request-ready program "
                         "earns a claim once it has waited at least this long; the "
                         "fence still grows from the FULL wait at activation. "
                         "0 disables the claim feature entirely (default: 5.0)")
    ap.add_argument("--memory-claim-halflife", type=float, default=5.0,
                    help="Fence shape for the memory claim. > 0: the protected floor "
                         "grows as ceil(need*(1-2^(-wait/halflife))) — the ceil "
                         "reaches the full need at ~halflife*log2(need) seconds "
                         "(~85s for a 126k-token owner at 5.0). 0: the fence is "
                         "full-size the moment the claim starts. The off switch is "
                         "--memory-claim 0, not this (default: 5.0)")
    ap.add_argument("--memory-claim-victim-grace", type=float, default=0.0,
                    help="Grace window in seconds: a program that entered a tool call "
                         "less than this long ago may not be evicted for a claim "
                         "owner (its next request is typically ~0.2s away; evicting "
                         "it creates the next queued claimant). Genuinely-away "
                         "programs stay evictable (default: 0 = no grace)")
    ap.add_argument("--queue-wait-fallback", type=float, default=0.0,
                    help="Hard ceiling in seconds on router-side queueing: a "
                         "request-ready program waiting longer than this is "
                         "admitted under the DECAYED capacity reading (the plain "
                         "greedy rule), bypassing the claim floor and the owner's "
                         "strict real-free test, throttled to ~2 admissions per "
                         "reconcile pass. Worst-case TTFT ~= this + a few seconds "
                         "whenever queues are deep — that is the flag working. "
                         "(default: 0 = off; the 1800s force-resume backstop "
                         "always remains)")
    ap.add_argument("--measured-kv-admission", type=float, default=0.0,
                    help="Utilization ceiling in [0, 1]: admission may also pass "
                         "when the engine's MEASURED KV usage plus recently-"
                         "admitted pending stays under this fraction of capacity "
                         "— the booking ledgers count offloaded/reclaimable KV "
                         "as resident and can read full while the engine runs "
                         "60-85% (2026-08-22 C48 run: booked 0.99, kv 0.57). "
                         "Disables itself on stale metrics or an engine queue "
                         "deeper than the fed-engine target; a small standing "
                         "queue is healthy (default: 0 = off)")
    ap.add_argument("--turn-level-admission", action="store_true",
                    help="Admit per TURN, not per resident program: a "
                         "program books no capacity between turns, and "
                         "every arriving request must fit its full context "
                         "under the measured ceiling "
                         "(--measured-kv-admission, required) before it is "
                         "forwarded. Queued turns release strictly "
                         "oldest-first; requests under 0.5%% of capacity "
                         "bypass the queue. Replaces the claim/fallback/"
                         "guard machinery while on.")
    ap.add_argument("--turn-decode-allowance", type=int, default=8192,
                    help="Turn-level mode: tokens charged per live turn "
                         "on top of its context estimate, covering decode "
                         "output the account cannot see (default 8192 "
                         "covers the p95-p99 per-turn completion of the "
                         "measured workload; clients' max_tokens=32000 "
                         "would idle the engine).")
    ap.add_argument("--program-lease-seconds", type=float, default=1800.0,
                    help="Auto-release programs idle for this long (0 disables). "
                         "Deliberately ON here (the stock CLI defaults to 0): our "
                         "clients never call /programs/release. Tool or human waits "
                         "longer than the lease cost one re-prefill on return")
    # BooleanOptionalAction so the on-by-default flags are actually
    # disableable (--no-metrics / --no-profile); store_true with default=True
    # made them immutable no-ops.
    ap.add_argument("--metrics", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--metrics-interval", type=float, default=5.0)
    ap.add_argument("--profile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--profile-dir", default="/data/local/ai/ta-profiles")
    ap.add_argument("--no-require-capacity", dest="require_capacity",
                    action="store_false", default=True)
    args = ap.parse_args()

    backends = [b.strip() for b in args.backends.split(",") if b.strip()]
    if not backends:
        print("error: --backends resolved to nothing", file=sys.stderr)
        return 2

    # Clients here never call /programs/release. Decay drops finished programs from the
    # resume math within seconds; the idle lease hard-releases them after quiet time.
    # With both off, acting tokens exceed the KV pool permanently and the run stalls.
    if args.router == "tr" and not args.decay and args.program_lease_seconds <= 0:
        print("WARNING: tr without acting-token decay or a program lease; acting tokens "
              "will exceed the KV pool permanently and stall the run.",
              file=sys.stderr, flush=True)

    from ThunderAgent.config import Config, set_config

    cfg = Config(
        backends=backends,
        router_mode=args.router,
        backend_type=args.backend_type,
        profile_enabled=args.profile,
        profile_dir=args.profile_dir,
        metrics_enabled=args.metrics,
        metrics_interval=args.metrics_interval,
        scheduler_interval=args.scheduler_interval,
        acting_token_weight=args.acting_token_weight,
        use_acting_token_decay=args.decay,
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
    set_config(cfg)

    from ThunderAgent.scheduler import MultiBackendRouter
    from ThunderAgent.app import register_routes
    from fastapi import FastAPI
    import uvicorn

    router = MultiBackendRouter(
        backends,
        profile_enabled=args.profile,
        scheduling_enabled=(args.router == "tr"),
        scheduler_interval=args.scheduler_interval,
        backend_type=args.backend_type,
        acting_token_weight=args.acting_token_weight,
        use_acting_token_decay=args.decay,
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
        # router.start() now also fails closed without a capacity reading in
        # tr mode; keep --no-require-capacity working as the escape hatch.
        require_capacity=args.require_capacity,
    )

    def caps():
        return {u: (b.cache_config.total_tokens_capacity if b.cache_config else 0)
                for u, b in router.backends.items()}

    @contextlib.asynccontextmanager
    async def lifespan(_app: FastAPI):
        # ThunderAgent fetches cache config once at start() and never retries.
        for attempt in range(30):
            await asyncio.gather(*(b.fetch_cache_config() for b in router.backends.values()))
            if all(c > 0 for c in caps().values()):
                break
            if attempt == 0:
                print(f"waiting for backend KV capacity... {caps()}", flush=True)
            await asyncio.sleep(2.0)

        if args.router == "tr" and args.require_capacity and not all(c > 0 for c in caps().values()):
            raise RuntimeError(
                f"tr mode requires a KV capacity per backend, read {caps()}. Without it "
                f"remaining_capacity() is inf and tr does no admission control."
            )

        await router.start()
        for url, cap in caps().items():
            print(f"backend {url}: kv capacity {cap:,} tokens", flush=True)
        print(f"router={args.router} victim_policy={args.victim_policy} decay={args.decay} "
              f"halflife={router.acting_token_halflife:.1f}s "
              f"lease={args.program_lease_seconds:.0f}s "
              f"cpu_cache_tokens={args.cpu_cache_tokens} "
              f"acting_token_weight={args.acting_token_weight} profile={args.profile}", flush=True)
        try:
            yield
        finally:
            await router.stop()

    app = FastAPI(title="ThunderAgent", lifespan=lifespan)
    register_routes(app, router, cfg)

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
