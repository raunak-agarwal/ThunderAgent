# API Reference

ThunderAgent exposes an OpenAI-compatible API plus additional management endpoints. All endpoints are served by a FastAPI application.

## Inference Endpoints

### `POST /v1/chat/completions`

Main inference endpoint. Proxies chat completion requests to the assigned backend.

**Request Body**: Standard OpenAI chat completions payload, with an additional `program_id` field.

```json
{
  "model": "Qwen/Qwen3-32B",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ],
  "stream": true,
  "program_id": "my-agent-1",
  "extra_body": {
    "program_id": "my-agent-1"
  }
}
```

`program_id` can be provided either as a top-level field or inside `extra_body` (the latter is compatible with the OpenAI Python client's `extra_body` parameter). If omitted, defaults to `"default"`.

**Response**: Standard OpenAI chat completions response (streaming or non-streaming). The `program_id` is stripped before forwarding to the backend.

**Behavior**:
- Creates a new program if `program_id` is not yet tracked
- In TR mode, may pause the request until capacity is available
- Updates program token counts from the response usage info
- Transitions program status from `REASONING` to `ACTING` after response
- Streaming requests always carry `stream_options.include_usage` (and, by default, `continuous_usage_stats`) upstream — the router's capacity accounting needs the engine's totals both mid-stream and final, so an explicit client `include_usage: false` changes only the wire: the usage-only final frame is dropped and regular frames are re-serialized without their `usage` property (deltas untouched). An explicit client `continuous_usage_stats` value is always honored (some engines reject the option).

### `GET /v1/models`

Lists available models. Proxied to the first backend.

**Response**: Standard OpenAI models list response.

## Program Management

### `GET /programs`

Lists all tracked programs with their current state.

**Response**:

```json
{
  "my-agent-1": {
    "backend": "http://localhost:8000",
    "context_len": 4096,
    "total_tokens": 1234,
    "step_count": 5,
    "status": "acting",
    "state": "active",
    "profile": {
      "step_count": 5,
      "avg_prefill_s": 0.15,
      "avg_decode_s": 2.3,
      "avg_pause_s": 0.0,
      "avg_tool_call_s": 1.2,
      "avg_prompt_tokens": 132.4,
      "avg_completion_tokens": 26.2,
      "avg_cached_tokens": 98.6,
      "avg_kv_hit_rate": 0.85
    }
  }
}
```

Fields:
- `backend`: Assigned backend URL
- `context_len`: Estimated context length (characters)
- `total_tokens`: Total tokens tracked for this program
- `step_count`: Number of inference steps completed
- `status`: Current activity -- `reasoning` or `acting`
- `state`: Lifecycle state -- `active`, `paused`, or `terminated`
- `profile`: Timing metrics (only if `--profile` is enabled)

### `POST /programs/release`

Releases a program and frees its tracked resources.

**Request Body**:

```json
{
  "program_id": "my-agent-1"
}
```

**Response**:

```json
{
  "program_id": "my-agent-1",
  "released": true
}
```

Releasing a program whose request is still in flight does not cancel the backend-side request: the router keeps a **retired capacity reservation** on the backend (visible in `/metrics` as `retired_program_tokens` / `retired_program_count`) until that request finishes, and the request keeps counting in `requests_in_flight`. If the released request is streaming, the reservation grows with its streaming progress — the release-time token snapshot is not assumed sufficient.

## Weight Sync

### `POST /weight_sync/begin`

Closes admission for a weight sync: new requests and resumed waiters are held at the barrier until `/weight_sync/end` (a watchdog auto-exits after 300s as a safety net). Requests already in flight are **not** drained.

**Response**:

```json
{
  "status": "ok",
  "weight_sync_active": true,
  "requests_in_flight": 2
}
```

Idempotent — a caller that needs full backend quiescence stops issuing requests and re-POSTs until `requests_in_flight` is `0` before touching weights (see [Scheduler](Scheduler.md)). The counter is router-global: a request whose program was released mid-flight keeps counting until it actually finishes.

### `POST /weight_sync/end`

Exits weight sync mode and releases every request held at the barrier.

**Response**:

```json
{
  "status": "ok",
  "weight_sync_active": false
}
```

## Monitoring

### `GET /health`

Health check endpoint with system overview.

**Response**:

```json
{
  "status": "ok",
  "router_mode": "tr",
  "scheduling_enabled": true,
  "backends": ["http://localhost:8000"],
  "programs_count": 10,
  "reasoning_count": 3,
  "acting_count": 5,
  "paused_count": 2,
  "per_backend": {
    "http://localhost:8000": {
      "total": 8,
      "reasoning": 3,
      "acting": 5,
      "paused": 2,
      "marked_for_pause": 0,
      "future_paused_tokens": 0
    }
  },
  "requests_in_flight": 2,
  "profile_enabled": true
}
```

`requests_in_flight` is a read-only mirror of the weight-sync drain counter — the same number `/weight_sync/begin` reports, without closing admission. Useful for monitoring (see [Deployment Canary](Deployment-Canary.md)); a value that will not drain to zero also blocks weight-sync quiescence.

### `GET /metrics`

Returns backend metrics from all backends.

**Response**:

```json
{
  "metrics_enabled": true,
  "metrics_interval": 5.0,
  "backends": {
    "http://localhost:8000": {
      "url": "http://localhost:8000",
      "healthy": true,
      "monitoring": true,
      "active_program_tokens": 50000,
      "reasoning_program_tokens": 30000,
      "acting_program_tokens": 20000,
      "active_program_count": 8,
      "active_program_tokens_ratio": 0.4,
      "retired_program_tokens": 0,
      "retired_program_count": 0,
      "cache_config": {
        "block_size": 16,
        "num_gpu_blocks": 27283,
        "total_tokens_capacity": 436528
      },
      "metrics": {
        "num_requests_running": 3,
        "num_requests_waiting": 0,
        "kv_cache_usage_perc": 0.35,
        "prefix_cache_hit_rate": 0.82
      }
    }
  }
}
```

## Profiling

### `GET /profiles`

Lists profiling data for all programs. Returns 400 if profiling is not enabled.

**Response**:

```json
{
  "my-agent-1": {
    "step_count": 5,
    "avg_prefill_s": 0.15,
    "avg_decode_s": 2.3,
    "avg_pause_s": 0.0,
    "avg_tool_call_s": 1.2,
    "avg_prompt_tokens": 132.4,
    "avg_completion_tokens": 26.2,
    "avg_cached_tokens": 98.6,
    "avg_kv_hit_rate": 0.85
  }
}
```

### `GET /profiles/{program_id}`

Returns profiling data for a specific program. Returns 404 if the program or profile is not found.
