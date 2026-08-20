"""ThunderAgent FastAPI application entry point."""
import asyncio
import contextlib
import logging
import time
from typing import Any, Dict, Mapping, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, Response

from .config import Config, get_config
from .scheduler import MultiBackendRouter

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def get_program_id(payload: Dict[str, Any], headers: Optional[Mapping[str, str]] = None) -> str:
    """Extract program_id from the request.

    Resolution order:
      1. ``payload["program_id"]``
      2. ``payload["extra_body"]["program_id"]``
      3. ``X-Session-ID`` request header (case-insensitive), if ``headers`` is
         provided. This lets clients that already route by session id (e.g.
         SkyRL) reuse the session id as the ThunderAgent program id without
         needing to inject ``program_id`` into the payload.
      4. ``"default"`` as a last-resort fallback.

    Empty and null ids are treated as absent and fall through (the release
    endpoint applies the same rule): honoring ``program_id: ""`` (or turning
    ``null`` into the literal program ``"None"``) would create a program no
    client can ever release by name. Falsy-but-real ids (``0``) survive
    str() normalization on both endpoints.
    """
    pid = payload.get("program_id")
    if pid is not None and str(pid) != "":
        return str(pid)
    extra_body = payload.get("extra_body", {})
    if isinstance(extra_body, dict):
        pid = extra_body.get("program_id")
        if pid is not None and str(pid) != "":
            return str(pid)
    if headers is not None:
        session_id = headers.get("X-Session-ID") or headers.get("x-session-id")
        if session_id:
            return str(session_id)
    return "default"


def register_routes(app: FastAPI, ta_router: MultiBackendRouter, config: Optional[Config] = None) -> None:
    """Register all ThunderAgent HTTP routes on the given FastAPI app.

    This is the shared route bundle used by both the standalone ThunderAgent
    server (see bottom of this module) and external FastAPI apps that embed
    ThunderAgent (e.g. an RL training framework that wraps the router with
    its own integration layer).

    Args:
        app: FastAPI application to register routes on.
        ta_router: ThunderAgent MultiBackendRouter instance. The caller is
            responsible for ``await ta_router.start()`` / ``stop()`` on the
            app lifecycle.
        config: Optional config override. If None, uses ``get_config()`` at
            request time.
    """

    def _get_config() -> Config:
        return config if config is not None else get_config()

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        """Handle chat completions request."""
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc
        if not isinstance(payload, dict):
            # Valid JSON that is not an object (null, a list) is the
            # client's error, not a 500.
            raise HTTPException(status_code=400, detail="Payload must be a JSON object")
        # Get or create program state (new programs go to waiting queue)
        program_id = get_program_id(payload, request.headers)
        program_state = ta_router.get_or_create_program(program_id)
        ready_since = time.monotonic()
        request_key = object()
        # Stamp arrival liveness NOW, synchronously: admission runs in a
        # child task one event-loop turn from here, and in that turn the
        # lease GC would still see the pre-arrival last_activity — reaping
        # an idle-looking program whose request has already arrived (the
        # admission task's identity check then refuses a live client, 503).
        program_state.last_activity = time.time()

        # Profile: record request arrival BEFORE pause check (for accurate tool_call_time)
        if program_state.profile:
            program_state.profile.on_request_arrive()

        # Callback to update state after response, defined before admission:
        # the abandoned-after-admission path below needs it. total_tokens is
        # None when the response carried no usage (backend error, client
        # disconnect); fall back to the current estimate so the program
        # still transitions to ACTING and can be reached by decay and the
        # idle lease.
        finalized = False

        async def on_usage(
            total_tokens: int | None,
            prompt_tokens: int | None,
            completion_tokens: int | None,
            cached_tokens: int | None,
        ) -> None:
            # Decrement exactly once per request, however many finalization
            # paths fire (stream teardown + cancellation can both land here).
            nonlocal finalized
            if finalized:
                return
            finalized = True
            program_state.in_flight = max(0, program_state.in_flight - 1)
            ta_router.requests_in_flight = max(
                0, ta_router.requests_in_flight - 1)
            ta_router.update_program_after_request(
                program_id,
                program_state,
                (total_tokens if total_tokens is not None else
                 program_state.request_tokens.get(
                     request_key, program_state.total_tokens)),
                prompt_tokens or 0,
                cached_tokens=cached_tokens,
                request_key=request_key,
            )
            # Profile: record request end with KV cache info
            if program_state.profile:
                program_state.profile.on_request_end(
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    cached_tokens=cached_tokens,
                )

        async def abandon_admitted() -> None:
            # The admitted request never reached a backend (disconnect or
            # handler cancellation during admission): undo the admission
            # instead of recording a completed step — with no live sibling
            # the program is released outright, because admission already
            # overwrote the exact reservation with this request's estimate
            # and no engine usage will ever correct it (see
            # rollback_abandoned_admission). Shares on_usage's once-only
            # flag: whichever finalizer runs first owns the decrement.
            nonlocal finalized
            if finalized:
                return
            finalized = True
            program_state.in_flight = max(0, program_state.in_flight - 1)
            ta_router.requests_in_flight = max(
                0, ta_router.requests_in_flight - 1)
            await ta_router.rollback_abandoned_admission(
                program_id, program_state, request_key=request_key)

        async def _client_disconnected() -> None:
            # The body was fully read by request.json(), so the next message
            # on the receive channel is http.disconnect when the client goes
            # away (any stray http.request frames are skipped defensively).
            while True:
                message = await request.receive()
                if message["type"] == "http.disconnect":
                    return

        # Update state: check capacity, may pause and wait (max 30 min, then
        # force resume). The admission wait races a disconnect watcher:
        # Uvicorn never cancels a handler that has not started its response,
        # so a client that gives up while parked here (resume queue,
        # weight-sync barrier) would otherwise leave a zombie waiter — the
        # lease exempts waiters, and the scheduler would later resume the
        # program and run a full generation for a client that is gone.
        # Cancelling the gate task triggers the same CancelledError cleanup
        # a mid-flight disconnect does (the last waiter releases the
        # program). The watcher runs ONLY during admission: it is torn down
        # before proxying so it never competes with the response's own
        # receive-channel handling.
        gate = asyncio.create_task(
            ta_router.admit_request(
                program_id, program_state, payload,
                ready_since=ready_since, request_key=request_key))
        watcher = asyncio.create_task(_client_disconnected())
        try:
            try:
                await asyncio.wait({gate, watcher}, return_when=asyncio.FIRST_COMPLETED)
            finally:
                # Tear down the watcher via asyncio.wait, NOT a bare await:
                # wait() absorbs the child's cancellation and stores a
                # receive-channel failure on the task (the fallback below
                # exists precisely for a failed watcher), while a
                # CancelledError raised at THIS await can only be the
                # handler's own cancellation (server shutdown, ASGI
                # teardown) and propagates to the handler below. A bare
                # await under suppress(CancelledError) conflated the two —
                # swallowing the handler's cancellation outright, then
                # proxying a full generation into a torn-down connection.
                watcher.cancel()
                await asyncio.wait({watcher})
        except asyncio.CancelledError:
            gate.cancel()
            if watcher.done() and not watcher.cancelled():
                watcher.exception()  # retrieved; the verdict is moot now
            if (gate.done() and not gate.cancelled()
                    and gate.exception() is None and gate.result()):
                # Admission already committed the in-flight count (it is
                # atomic with the decision — see admit_request) but this
                # handler is being torn down before proxying: roll the
                # admission back.
                await abandon_admitted()
            raise
        if not watcher.cancelled() and watcher.exception() is None:
            # A CLEAN watcher return means the client disconnected during
            # admission. Honor it even when admission completed in the same
            # event-loop turn — checking only gate.done() let the tie proxy
            # the request, and a client that sends and immediately hangs up
            # lands exactly there (both tasks finish in their first slice).
            # A non-streaming response is never cancelled mid-flight, so
            # the tie burned a full generation for a client that is gone.
            if gate.done():
                if (not gate.cancelled() and gate.exception() is None
                        and gate.result()):
                    # Admission already committed the in-flight count; the
                    # request never reached a backend, so roll the admission
                    # back — the program must not survive on this request's
                    # estimate (admission overwrote the exact reservation).
                    await abandon_admitted()
            else:
                gate.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await gate
            logger.info(f"Client for program {program_id} disconnected "
                        f"during admission; abandoning request")
            # 499 (client closed request); never delivered, but visible
            # in access logs.
            return Response(status_code=499)
        if not gate.done():
            # The watcher died (cancelled by teardown it cannot be — wait()
            # only returned because one task finished, and it was not the
            # gate — so it failed: exotic ASGI server). No disconnect
            # verdict must never abandon a live client's request; fall back
            # to plainly awaiting admission.
            logger.warning(
                f"disconnect watcher failed for program {program_id}; "
                f"proceeding without disconnect detection")
            ok = await gate
        else:
            ok = gate.result()
        if not ok:
            # The program was torn down while this request was queued
            # (released or lease-expired). Refuse rather than silently
            # proxying outside scheduler accounting; a retry recreates it.
            raise HTTPException(status_code=503,
                                detail=f"program {program_id} was released; retry")
        # The in-flight count was committed inside admit_request, in the
        # same event-loop slice as the admission decision — counting here
        # instead left a one-iteration window (the watcher teardown above)
        # where /weight_sync/begin reported quiescence for a request that
        # then reached the backend, and /programs/release deleted a program
        # without a retired reservation for its already-admitted request.

        # Profile: record request start AFTER pause (captures pause_time)
        if program_state.profile:
            program_state.profile.on_request_start()

        # Resolve backend after any pause/resume to honor migrations —
        # from this handler's own state object, not the id: a release in
        # the teardown window above deletes the registry entry, and an id
        # lookup would silently fall back to the default backend while the
        # retired reservation sits on the one admission assigned.
        backend = ta_router.get_backend_for_program(program_id, program_state)

        # Callback for streaming token progress updates (every 20 tokens)
        def on_token_progress(delta_tokens: int) -> None:
            ta_router.update_program_tokens_streaming(
                program_state, delta_tokens, request_key=request_key)

        # Forward X-Session-ID upstream: SkyRL's inner router keys engine
        # affinity on it — consuming it as the program id without passing it
        # through would round-robin successive turns onto different engines.
        upstream_headers = None
        session_id = request.headers.get("X-Session-ID")
        if session_id:
            upstream_headers = {"X-Session-ID": session_id}

        # Forward to vLLM (sticky unless rescheduled from the global paused pool)
        # Pass profile callbacks for token timing
        try:
            return await ta_router.proxy_request(
                backend, payload,
                on_usage=on_usage,
                on_first_token=program_state.profile.on_first_token if program_state.profile else None,
                on_token=program_state.profile.on_token if program_state.profile else None,
                on_token_progress=on_token_progress,
                headers=upstream_headers,
            )
        except asyncio.CancelledError:
            # Client disconnected mid-request: finalize so the program leaves
            # REASONING (which never decays) instead of leaking capacity.
            await on_usage(None, None, None, None)
            raise
        except Exception as exc:
            # Transport failure reaching the backend (connect error, timeout).
            await on_usage(None, None, None, None)
            raise HTTPException(status_code=502, detail=f"backend request failed: {exc}") from exc

    @app.get("/programs")
    async def list_programs():
        """List all programs (includes profile data if profiling enabled)."""
        result = {}
        for pid, state in ta_router.programs.items():
            program_data = {
                "backend": state.backend_url,
                "context_len": state.context_len,
                "total_tokens": state.total_tokens,
                "step_count": state.step_count,
                "status": state.status.value,
                "state": state.state.value,
                "idleness": round(state.idleness(), 4),
            }
            paused_info = ta_router.global_waiting_queue.get(pid)
            if paused_info is not None:
                program_data["tier"] = paused_info.tier
                program_data["ready_wait_s"] = round(
                    ta_router._ready_wait_seconds(paused_info), 3)
            # Include profile data if available
            if state.profile:
                program_data["profile"] = state.profile.to_dict()
            result[pid] = program_data
        return JSONResponse(result)

    @app.post("/programs/release")
    async def release_program(request: Request):
        """Release a program."""
        try:
            payload = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Invalid JSON") from exc
        if not isinstance(payload, dict):
            raise HTTPException(status_code=400, detail="Payload must be a JSON object")

        # Same normalization as get_program_id: any id whose str() is
        # non-empty is a real id (chat accepts program_id 0 — rejecting it
        # here made that program unreleasable by name).
        program_id = payload.get("program_id")
        if program_id is None or str(program_id) == "":
            raise HTTPException(status_code=400, detail="Missing program_id")
        program_id = str(program_id)

        released = await ta_router.release_program(program_id)
        return JSONResponse({"program_id": program_id, "released": released})

    @app.get("/health")
    async def health_check():
        """Health check endpoint."""
        cfg = _get_config()
        stats = ta_router.get_program_stats()
        return JSONResponse({
            "status": "ok",
            "router_mode": cfg.router_mode,
            "scheduling_enabled": ta_router.scheduling_enabled,
            "backends": list(ta_router.backends.keys()),
            "programs_count": stats["total"],
            "reasoning_count": stats["reasoning"],
            "acting_count": stats["acting"],
            "paused_count": stats["paused"],
            "ready_fairness_halflife": ta_router.ready_fairness_halflife,
            "ready_reservation_after": ta_router.ready_reservation_after,
            "ready_output_reserve_tokens": (
                ta_router.ready_output_reserve_tokens),
            "capacity_reservation": stats["capacity_reservation"],
            "ready_waiters": stats["ready_waiters"],
            "oldest_ready_wait_s": round(stats["oldest_ready_wait_s"], 3),
            "per_backend": stats["per_backend"],
            # Read-only mirror of the weight-sync drain counter: the only
            # other place it is visible is the /weight_sync/begin response,
            # which is not a passive probe (it closes admission).
            "requests_in_flight": ta_router.requests_in_flight,
            "profile_enabled": ta_router.profile_enabled,
        })

    @app.get("/profiles")
    async def list_profiles():
        """List all program profiles (timing metrics)."""
        if not ta_router.profile_enabled:
            return JSONResponse({"error": "Profiling not enabled. Start with --profile flag."}, status_code=400)
        result = {}
        for pid, state in ta_router.programs.items():
            if state.profile:
                result[pid] = state.profile.to_dict()
        return JSONResponse(result)

    @app.get("/profiles/{program_id}")
    async def get_profile(program_id: str):
        """Get profile for a specific program."""
        if not ta_router.profile_enabled:
            return JSONResponse({"error": "Profiling not enabled. Start with --profile flag."}, status_code=400)
        state = ta_router.programs.get(program_id)
        if state is None or state.profile is None:
            raise HTTPException(status_code=404, detail=f"Profile not found for program: {program_id}")
        return JSONResponse(state.profile.to_dict())

    @app.get("/v1/models")
    async def list_models():
        """List available models (proxy to first backend)."""
        # Forward to the first available backend
        if not ta_router.backends:
            return JSONResponse({"object": "list", "data": []})

        # Build on the /v1-normalized base, like completions — the documented
        # --backends format omits /v1, so url + "/models" would 404.
        backend = next(iter(ta_router.backends.values()))
        try:
            return await ta_router.proxy_get(backend.api_base_url, "/models")
        except Exception as exc:
            # Transport failure reaching the backend is an upstream error
            # (502), not an internal one (500).
            raise HTTPException(status_code=502,
                                detail=f"backend request failed: {exc}") from exc

    @app.get("/metrics")
    async def get_metrics():
        """Get vLLM metrics from all backends."""
        cfg = _get_config()
        paused_counts = ta_router.get_paused_counts_by_backend()
        return JSONResponse({
            "metrics_enabled": cfg.metrics_enabled,
            "metrics_interval": cfg.metrics_interval if cfg.metrics_enabled else None,
            "backends": {
                url: backend.to_dict(paused_program_count=paused_counts.get(url, 0))
                for url, backend in ta_router.backends.items()
            },
        })

    # -- Weight sync coordination --

    @app.post("/weight_sync/begin")
    async def weight_sync_begin():
        """Close admission for a weight sync.

        Holds new requests and resumed waiters at the barrier. Requests
        already in flight are NOT drained — the response reports how many
        remain, and the call is idempotent, so a caller needing full
        backend quiescence re-POSTs to poll requests_in_flight down to 0.
        """
        await ta_router.begin_weight_sync()
        # Router-global counter, not a sum over programs: a released
        # program's request can still be running, and it must keep counting
        # until it finishes or the poll lies about quiescence.
        return JSONResponse({"status": "ok", "weight_sync_active": True,
                             "requests_in_flight": ta_router.requests_in_flight})

    @app.post("/weight_sync/end")
    async def weight_sync_end():
        """Notify ThunderAgent that weight sync has completed. Releases held requests."""
        await ta_router.end_weight_sync()
        return JSONResponse({"status": "ok", "weight_sync_active": False})


# =============================================================================
# Standalone FastAPI Application
# =============================================================================

def _create_router() -> MultiBackendRouter:
    """Create router with current config."""
    config = get_config()
    return MultiBackendRouter(
        config.backends,
        profile_enabled=config.profile_enabled,
        scheduling_enabled=(config.router_mode == "tr"),
        scheduler_interval=config.scheduler_interval,
        backend_type=config.backend_type,
        acting_token_weight=config.acting_token_weight,
        use_acting_token_decay=config.use_acting_token_decay,
        acting_token_halflife=config.acting_token_halflife,
        program_lease_seconds=config.program_lease_seconds,
        victim_policy=config.victim_policy,
        cpu_cache_tokens=config.cpu_cache_tokens,
        ready_fairness_halflife=config.ready_fairness_halflife,
        ready_reservation_after=config.ready_reservation_after,
        ready_output_reserve_tokens=config.ready_output_reserve_tokens,
    )


def _build_standalone() -> None:
    """Build the module-level `router` and `app` singletons from the current config."""
    if "app" in globals():
        return
    ta_router = _create_router()
    ta_app = FastAPI(title="ThunderAgent - Program State Tracking Proxy")

    @ta_app.on_event("startup")
    async def startup_event():
        await ta_router.start()

    @ta_app.on_event("shutdown")
    async def shutdown_event():
        await ta_router.stop()

    register_routes(ta_app, ta_router)
    globals()["router"] = ta_router
    globals()["app"] = ta_app


def __getattr__(name: str):
    # `router` and `app` are built on first access, not at import time:
    # `python -m ThunderAgent` (and the `thunderagent` console script) import
    # this module via the package __init__ BEFORE main() calls set_config(),
    # so an import-time build would freeze the default config and silently
    # discard every CLI flag.
    if name in ("router", "app"):
        _build_standalone()
        return globals()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


if __name__ == "__main__":
    import uvicorn
    _build_standalone()
    uvicorn.run(globals()["app"], host="0.0.0.0", port=8300, log_level="info")
