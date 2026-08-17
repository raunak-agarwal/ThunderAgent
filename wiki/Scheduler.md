# Scheduler

The scheduler is the core of ThunderAgent's program-aware capacity management. It runs in **TR mode** (`--router tr`) and is responsible for balancing KV-cache usage across backends by pausing and resuming agentic programs.

## Program Lifecycle

Each program (identified by `program_id`) transitions through these states:

```
                  ┌────────────┐
    new request   │            │   request completed
   ─────────────► │  REASONING │ ─────────────────────►  ACTING
                  │  (on GPU)  │                        (off GPU,
                  │            │                     executing tool)
                  └─────┬──────┘                          │
                        │                                 │
                        │  capacity overflow              │  next request
                        │  (mark for pause)               │  arrives
                        ▼                                 ▼
                  ┌────────────┐                    ┌────────────┐
                  │   MARKED   │──── becomes ──────►│   PAUSED   │
                  │ FOR PAUSE  │     ACTING         │ (in queue) │
                  └────────────┘                    └─────┬──────┘
                                                          │
                                                          │  scheduler resumes
                                                          ▼
                                                    ┌────────────┐
                                                    │  REASONING │
                                                    │  (resumed) │
                                                    └────────────┘
```

### Status vs State

- **ProgramStatus** describes what the program is currently doing:
  - `REASONING` -- On GPU, running inference in the backend
  - `ACTING` -- Off GPU, executing a tool or waiting for the next request

- **ProgramState** describes the lifecycle:
  - `ACTIVE` -- Running normally on an assigned backend
  - `PAUSED` -- Waiting in the global paused queue for the scheduler to resume it
  - `TERMINATED` -- Released and cleaned up

## Capacity Model

The scheduler tracks KV-cache capacity per backend:

```
capacity_used = reasoning_tokens + (acting_token_weight * acting_tokens) - shared_tokens + buffer
```

Where:
- **reasoning_tokens**: Sum of `total_tokens` across all `REASONING` programs on the backend
- **acting_tokens**: Sum of `total_tokens` across all `ACTING` programs on the backend
- **acting_token_weight**: Configurable weight (default 1.0) for acting programs. Lower values assume acting programs' KV cache will be evicted before they return.
- **shared_tokens**: Prefix cache savings (difference between program-tracked tokens and actual vLLM KV-cache usage)
- **buffer**: `BUFFER_PER_PROGRAM (100)` tokens reserved per active program for decode headroom

A backend is **over capacity** when `capacity_used > total_tokens_capacity`.

## Periodic Scheduler

The scheduler runs a background loop every `--scheduler-interval` seconds (default 5s):

```
_scheduled_check():
  1. Fetch fresh metrics; on success refresh shared_tokens (a failed fetch
     keeps the previous value — recomputing against a stale usage sample
     would report phantom savings)
  2. Release programs whose idle lease expired (_release_expired_programs)
  3. Resume waiting programs (_greedy_resume)
  4. Check each backend for capacity overflow (_pause_until_safe)
```

### Pause Logic (`_pause_until_safe`)

When a backend exceeds capacity, programs are paused in priority order:

1. **ACTING programs** -- These are off-GPU and can be paused immediately
2. **REASONING programs** -- These are on-GPU; they are *marked* for pause and will be paused when they transition to ACTING

Within each group, ordering follows `--victim-policy`:

- `size` (default): smallest tokens first, minimizing recompute cost
- `idleness`: most idle first (MORI-style, see below), smallest tokens as tie-break

Marking a REASONING program accounts for its tokens in `future_paused_tokens` so the scheduler doesn't over-pause.

### Resume Logic (`_greedy_resume`)

Paused programs are resumed using **Best Fit Decreasing (BFD)** bin-packing:

1. Compute remaining capacity across all healthy backends
2. Select programs to resume in priority order:
   - **REASONING programs** (step > 1) -- highest priority (have a pending request waiting)
   - **New programs** (step = 1) -- medium priority
   - **ACTING programs** -- lowest priority

   Within each group, candidates are ordered smallest-first (`size` policy) or
   least-idle-first (`idleness` policy).
3. Sort selected programs by token count (largest first)
4. Place each program on the backend with the most remaining capacity
5. Re-sort backends after each placement

This maximizes the number of programs that can run concurrently while respecting capacity constraints.

### Acting Token Decay

When `--use-acting-token-decay` is enabled, the resume logic uses an optimistic capacity estimate:

```
decayed_tokens = acting_tokens * 2^(-t / halflife)
```

Where `t` is seconds since the program entered ACTING state and the half-life defaults to one scheduler tick (`--acting-token-halflife`). Programs that have been acting longer are assumed more likely to have their KV cache evicted, freeing capacity for resumed programs.

## Idleness Metric (`--victim-policy idleness`)

MORI-style scheduling ([arXiv:2606.00866](https://arxiv.org/abs/2606.00866), router-side half; see `docs/ta-vs-mori.md`). Each program tracks its last 5 completed steps as (reasoning seconds, tool-call seconds) pairs, excluding scheduler-imposed queue waits, and scores

```
idleness = acting_time / (reasoning_time + acting_time)    # 0 = busy, 1 = idle
```

including the ongoing interval, so a long-running tool call raises the score as it runs and abandoned programs drift toward 1. Under pressure the most idle program is paused first (instead of the smallest); on resume the least idle comes back first. Exposed per program as `idleness` in `GET /programs`. Launch with `mori_serve.py`, or pass `--victim-policy idleness` to any launcher.

## Idle Lease

Programs with no request, response, or streaming activity for `--program-lease-seconds` (default 1800s, `0` disables) are auto-released each tick. Programs with a request in flight or queued waiting for resume are exempt, so a slow non-streaming generation is never reaped mid-request. This replaces the need for clients to call `/programs/release`; a returning client transparently recreates its program at the cost of one re-prefill. In `--router default` mode (no scheduler tick) a dedicated GC loop runs the lease on the same interval.

## Token Estimation

ThunderAgent estimates token counts from payload character length using a global `char_to_token_ratio`:

- Initial value: 5.0 (1 token per 5 characters)
- Updated after each request with momentum: `ratio = 0.2 * sample + 0.8 * old_ratio`
- Used for capacity checks before the backend returns actual token counts

## Pause/Resume Coordination

When a program is paused:
1. It is unregistered from its backend
2. Added to the `global_waiting_queue` with metadata (`PausedInfo`)
3. An `asyncio.Event` is created; the request coroutine waits on it
4. When the scheduler resumes the program, it registers it with a target backend and sets the event

Timeout: If a program waits for more than 30 minutes, it is force-resumed to the least-loaded backend.

## Default Mode

When `--router default` is used, no scheduling occurs:
- New programs are assigned to the least-loaded backend (by program count)
- No capacity checks, no pause/resume
- Suitable for simple setups where capacity management is not needed
