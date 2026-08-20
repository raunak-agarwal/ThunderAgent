# Configuration

ThunderAgent is configured via command-line arguments passed to the `thunderagent` CLI or `python -m ThunderAgent`.

## CLI Arguments

| Argument | Default | Description |
|----------|---------|-------------|
| `--host` | `0.0.0.0` | Host to bind the HTTP server to |
| `--port` | `8300` | Port to bind the HTTP server to |
| `--log-level` | `info` | Log level (`debug`, `info`, `warning`, `error`) |
| `--backends` | `http://localhost:8000` | Comma-separated list of backend URLs |
| `--backend-type` | `vllm` | Backend type: `vllm`, `sglang` (inference serving), or `skyrl` (RL rollout integration) |
| `--router` | `tr` | Router mode: `default` (pure proxy) or `tr` (capacity scheduling) |
| `--profile` | disabled | Enable per-program profiling (timing metrics) |
| `--profile-dir` | `/tmp/thunderagent_profiles` | Directory for profile CSV output |
| `--metrics` | disabled | Enable backend metrics monitoring |
| `--metrics-interval` | `5.0` | Interval in seconds between metrics fetches |
| `--scheduler-interval` | `5.0` | Interval in seconds between scheduler checks |
| `--acting-token-weight` | `1.0` | Weight for acting tokens in capacity calculation |
| `--use-acting-token-decay` | disabled | Exponential decay on acting tokens in resume capacity |
| `--acting-token-halflife` | scheduler interval | Decay half-life in seconds: weight = `2^(-t/halflife)`. `1.0` reproduces the old `2^(-t)`; `thunderagent_serve.py` pins `1.0` for production parity with `main` (see the canary runbook) |
| `--victim-policy` | `size` | Pause/resume ordering: `size` (smallest context first) or `idleness` (MORI-style, see [Scheduler](Scheduler.md)) |
| `--ready-fairness-halflife` | `0` (disabled) | Optional service aging for requests waiting at the router. Every H seconds halves the current TA/MORI admission cost; tool time does not count. See [Scheduler](Scheduler.md#ready-wait-fairness) |
| `--ready-reservation-after` | fairness half-life | Ready-wait time before an unplaceable request may pin and progressively drain one feasible backend using non-decayed capacity. `0` disables this exclusive tail rescue while retaining fairness aging. |
| `--ready-output-reserve-tokens` | `0` (disabled) | Extra KV-token headroom per live or backend-bound pending request. This gates by token demand, not request count; `4096` is the DeepSWE C48 starting value. |
| `--program-lease-seconds` | `0` (disabled) | Auto-release programs after this much inactivity. Off by default -- programs persist until released, so long tool/human waits are safe; `thunderagent_serve.py` opts in at 1800s. Works in both router modes; never fires while a request is in flight or queued |
| `--in-flight-tracking` | always on | DEPRECATED no-op: a program transitions to ACTING only when its last concurrent request finishes, unconditionally (the off state let a still-decoding program be decayed or paused). With output reserve disabled, capacity keeps the historical largest-branch estimate; enabling it conservatively sums overlapping sibling prompts. Distinct `program_id`s remain preferable when clients can provide them. |
| `--cpu-cache-tokens` | `0` (no CPU tier) | Modeled per-backend CPU DRAM budget **in logical tokens**. Convert node-wide bytes using the aggregate bytes per token across every TP worker that stores a KV shard. On the production GLM-5.2-NVFP4 TP=8 stack, ≈50,784 B/token **per worker** means ≈406,272 B/logical token across the node; 800 GiB therefore holds ≈2.11M tokens, and `2000000` leaves margin. A demotion enters the CPU tier only if it fits, else the waiting tier (MORI §4.3.1's admission rule -- overflow never displaces a CPU resident) and then keeps origin affinity and top resume priority. `0` models no offloading: every demotion is discarded |

## Router Modes

### `default` -- Pure Proxy

- No capacity checks or scheduling
- Assigns new programs to the least-loaded backend (by program count)
- Suitable for simple single-backend setups or when capacity management is not needed

### `tr` -- Capacity Scheduling (ThunderRouter)

- Program-aware capacity scheduling across backends
- Tracks KV-cache usage per backend via metrics monitoring
- Pauses programs when backends are overloaded; resumes them by selecting in priority order within capacity — smallest-first (`size` policy) or least idle first (`idleness` policy) — then packing the selected set largest-first onto the most-available replica (idleness adds an ι-ordered swap fallback)
- Requires `--metrics` to be enabled for accurate capacity tracking

## Acting Token Weight

The `--acting-token-weight` controls how acting (tool-executing) programs are weighted in capacity calculations:

- `1.0` (default): Acting programs count at full weight. Conservative -- assumes tool execution returns quickly.
- `0.1`: Acting programs count at 10% weight. Aggressive -- assumes most acting programs' KV cache will be evicted before they return.
- `0.0`: Acting programs are ignored in capacity calculations.

## Acting Token Decay

When `--use-acting-token-decay` is enabled, the resume logic uses exponential decay `2^(-t/halflife)` on acting token weights, where `t` is the number of seconds a program has been in ACTING state. The half-life defaults to one scheduler tick — the paper's `f(t) = 2^(-t)` leaves `t`'s units open (Thm. F.1 admits seconds or monitor ticks), and per-tick is the reading used here; `--acting-token-halflife 1.0` reproduces the old hardcoded per-second `2^(-t)`. This provides an optimistic estimate of available capacity for resuming paused programs.

## Ready-Wait Fairness

`--ready-fairness-halflife H` adds a service clock to either the `size` or
`idleness` policy. It begins when a request reaches the router and actually
has to wait, including a weight-sync hold. It does not run while the agent is
executing a tool. Every H seconds halves that request's effective admission
cost, so older ready work gradually crosses the normal TA/MORI order.

`--ready-reservation-after T` controls the stronger tail rescue separately.
Before T, reordered work still uses the normal TA decayed-capacity or MORI
placement path. At T, an unplaceable request may reserve one feasible backend.
Later arrivals cannot refill that backend while current generations finish and
safe ACTING state is progressively drained against non-decayed capacity. Other
replicas remain usable; REASONING and in-flight work is never preempted. If T
is omitted it inherits H for backward compatibility. `T=0` disables only the
exclusive reservation. A positive T requires `H>0`; omit T (or use zero) when
fairness is disabled to preserve the original scheduler entirely.

The flag improves priority aging and prevents repeated small-request
leapfrogging, but it does not claim a strict maximum wait: the owner still
waits for non-preemptible generations to finish, and an oversized request
that cannot fit a whole replica is never allowed to reserve one. The active
reservation is visible in `GET /health`.

`--ready-output-reserve-tokens R` protects each admitted prompt from decode
growth and prevents a group of long-context returners from crossing raw KV
capacity together. Concurrent requests sharing a program id each consume R;
their full overlapping prompt estimates are also summed because independent
primary/subagent conversations have additive KV. This is deliberately
conservative about shared prefixes and is unwound per request on cancellation
or completion. Tool-time-only programs do not consume R. Existing returners that cannot fit their
prospective headroom join the same fairness queue. This remains compatible
with acting-token decay and imposes no fixed concurrency ceiling. `0` is an
exact opt-out; use `4096` as the first DeepSWE C48 measurement point.

## Program Lifecycle Cleanup

By default programs persist until `POST /programs/release` -- a tool call or human reply can take hours without losing the program. Deployments whose clients never call release can opt into the idle lease (`--program-lease-seconds`, e.g. 1800 in `thunderagent_serve.py`): a program with no request, response, or streaming activity for that long is auto-released, including dead programs sitting in the paused pool; if its client returns later, it is transparently recreated at the cost of one re-prefill. Programs with a request in flight or queued are exempt, and the lease runs in both `tr` and `default` router modes. Error responses and client disconnects also finalize program state, so failed sessions never hold capacity.

## Config Dataclass

Internally, configuration is stored in a `Config` dataclass:

```python
@dataclass
class Config:
    backends: List[str]              # Backend URLs
    router_mode: str                 # "default" or "tr"
    backend_type: str                # "vllm", "sglang" (serving), or "skyrl" (RL rollout)
    profile_enabled: bool            # Enable profiling
    profile_dir: str                 # CSV output directory
    metrics_enabled: bool            # Enable metrics monitoring
    metrics_interval: float          # Metrics fetch interval (seconds)
    scheduler_interval: float        # Scheduler check interval (seconds)
    acting_token_weight: float       # Weight for acting tokens
    use_acting_token_decay: bool     # Exponential decay on acting tokens
    acting_token_halflife: float     # Decay half-life in seconds (None = one tick)
    victim_policy: str               # "size" or "idleness"
    ready_fairness_halflife: float   # Ready-wait service aging (0 disables)
    ready_reservation_after: Optional[float] # Drain threshold (None = H)
    ready_output_reserve_tokens: int # Per-live-request output KV headroom
    program_lease_seconds: float     # Idle lease before auto-release (0 disables)
    cpu_cache_tokens: int            # Modeled CPU DRAM budget per backend (0 = no CPU tier)
```

The config is set once at startup (in `__main__.py`) and accessed globally via `get_config()`.
