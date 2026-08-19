"""End-to-end tests through the FastAPI routes with a mocked vLLM backend."""
import asyncio
import json
import subprocess
import sys
from pathlib import Path

import httpx
from fastapi import FastAPI

from conftest import make_router

from ThunderAgent.app import get_program_id, register_routes
from ThunderAgent.config import Config
from ThunderAgent.program import ProgramStatus


def run(coro):
    return asyncio.run(coro)


# -----------------------------------------------------------------------------
# get_program_id resolution order
# -----------------------------------------------------------------------------

def test_get_program_id_resolution_order():
    assert get_program_id({"program_id": "a"}) == "a"
    assert get_program_id({"extra_body": {"program_id": "b"}}) == "b"
    assert get_program_id({}, {"X-Session-ID": "c"}) == "c"
    assert get_program_id({}, {}) == "default"
    # payload wins over header
    assert get_program_id({"program_id": "a"}, {"X-Session-ID": "c"}) == "a"


# -----------------------------------------------------------------------------
# /v1/chat/completions state transitions
# -----------------------------------------------------------------------------

def make_app(backend_handler, config=None):
    cfg = config if config is not None else Config()
    # Mirror production wiring (_create_router): the transition gate lives on
    # the router, not in the routes.
    router = make_router(track_in_flight=cfg.track_in_flight)
    router.client = httpx.AsyncClient(transport=httpx.MockTransport(backend_handler))
    app = FastAPI()
    register_routes(app, router, cfg)
    return app, router


async def post_chat(app, payload):
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        return await client.post("/v1/chat/completions", json=payload)


def test_successful_request_transitions_to_acting_with_real_usage():
    async def body():
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "done"}}],
                "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10},
            })

        app, router = make_app(handler)
        resp = await post_chat(app, {"program_id": "p1",
                                     "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200

        state = router.programs["p1"]
        assert state.status == ProgramStatus.ACTING
        assert state.acting_since is not None
        assert state.total_tokens == 30  # exact usage, not the char estimate
        await router.client.aclose()
    run(body())


def test_first_request_cached_tokens_recorded_as_shared_prefix():
    """cached_tokens from the response's prompt_tokens_details must reach the
    program on its first request — engine-attested evidence of prefix
    sharing, kept as a diagnostic (deliberately never a capacity credit)."""
    async def body():
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "done"}}],
                "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10,
                          "prompt_tokens_details": {"cached_tokens": 12}},
            })

        app, router = make_app(handler)
        resp = await post_chat(app, {"program_id": "p1",
                                     "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        assert router.programs["p1"].shared_prefix_tokens == 12
        await router.client.aclose()
    run(body())


def test_v1_models_proxies_to_v1_path():
    """The documented --backends format omits /v1; /v1/models must hit the
    backend's /v1/models (raw url + "/models" 404s on a real vLLM)."""
    async def body():
        seen = {}

        def handler(request):
            seen["path"] = request.url.path
            if request.url.path == "/v1/models":
                return httpx.Response(200, json={
                    "object": "list",
                    "data": [{"id": "m", "object": "model"}],
                })
            return httpx.Response(404, json={"detail": "Not Found"})

        app, router = make_app(handler)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport,
                                     base_url="http://test") as client:
            resp = await client.get("/v1/models")
        assert seen["path"] == "/v1/models"
        assert resp.status_code == 200
        assert resp.json()["data"][0]["id"] == "m"
        await router.client.aclose()
    run(body())


def test_backend_error_does_not_leak_reasoning_program():
    """Regression: a 4xx/5xx response used to leave the program in REASONING
    forever, where it never decays and permanently holds capacity."""
    async def body():
        def handler(request):
            return httpx.Response(400, json={"error": "context length exceeded"})

        app, router = make_app(handler)
        resp = await post_chat(app, {"program_id": "p1",
                                     "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 400  # backend status passes through

        state = router.programs["p1"]
        assert state.status == ProgramStatus.ACTING
        assert state.acting_since is not None
        assert router.requests_in_flight == 0  # decremented exactly once
        await router.client.aclose()
    run(body())


def test_transport_failure_returns_502_and_finalizes_program():
    async def body():
        def handler(request):
            raise httpx.ConnectError("connection refused")

        app, router = make_app(handler)
        resp = await post_chat(app, {"program_id": "p1",
                                     "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 502

        state = router.programs["p1"]
        assert state.status == ProgramStatus.ACTING
        assert router.requests_in_flight == 0  # decremented exactly once
        await router.client.aclose()
    run(body())


def test_parallel_requests_transition_only_after_all_complete():
    """Two concurrent requests under one program_id (subagent fan-out): the
    program must stay REASONING until the last response finishes."""
    async def body():
        gate: asyncio.Queue = asyncio.Queue()

        async def handler(request):
            usage = await gate.get()
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": usage,
            })

        app, router = make_app(handler, config=Config(track_in_flight=True))
        transport = httpx.ASGITransport(app=app)
        payload = {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]}
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            t1 = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
            t2 = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
            await asyncio.sleep(0.05)
            state = router.programs["p1"]
            assert state.in_flight == 2

            await gate.put({"total_tokens": 500, "prompt_tokens": 400, "completion_tokens": 100})
            done, pending = await asyncio.wait({t1, t2}, timeout=2.0,
                                               return_when=asyncio.FIRST_COMPLETED)
            assert done and pending
            assert state.status == ProgramStatus.REASONING  # one still decoding
            assert state.in_flight == 1

            await gate.put({"total_tokens": 300, "prompt_tokens": 250, "completion_tokens": 50})
            await asyncio.wait_for(list(pending)[0], timeout=2.0)
            assert state.status == ProgramStatus.ACTING
            assert state.in_flight == 0
            assert state.total_tokens == 500  # max across branches
        await router.client.aclose()
    run(body())


def test_parent_and_child_both_generating_shared_id():
    """Parent and child decoding concurrently under one program_id (tracking
    on): the program stays REASONING and its weight tracks the largest live
    branch; it flips to ACTING only after both responses finish."""
    async def body():
        gate: asyncio.Queue = asyncio.Queue()

        async def handler(request):
            usage = await gate.get()
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": usage,
            })

        app, router = make_app(handler, config=Config(track_in_flight=True))
        transport = httpx.ASGITransport(app=app)
        parent = {"program_id": "fam", "messages": [{"role": "user", "content": "parent " * 100}]}
        child = {"program_id": "fam", "messages": [{"role": "user", "content": "sub"}]}
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            t1 = asyncio.create_task(client.post("/v1/chat/completions", json=parent))
            t2 = asyncio.create_task(client.post("/v1/chat/completions", json=child))
            await asyncio.sleep(0.05)
            state = router.programs["fam"]
            # Both branches decoding: program reserved as one REASONING blob.
            assert state.status == ProgramStatus.REASONING
            assert state.in_flight == 2
            assert state.total_tokens > 0

            # Big branch finishes first: stay REASONING, weight keeps the max.
            await gate.put({"total_tokens": 50_000, "prompt_tokens": 49_000,
                            "completion_tokens": 1_000})
            done, pending = await asyncio.wait({t1, t2}, timeout=2.0,
                                               return_when=asyncio.FIRST_COMPLETED)
            assert done and pending
            assert state.status == ProgramStatus.REASONING
            assert state.in_flight == 1
            assert state.total_tokens >= 50_000

            # Small branch finishes: now the whole program leaves the GPU.
            await gate.put({"total_tokens": 300, "prompt_tokens": 250,
                            "completion_tokens": 50})
            await asyncio.wait_for(list(pending)[0], timeout=2.0)
            assert state.status == ProgramStatus.ACTING
            assert state.in_flight == 0
            assert state.total_tokens == 50_000  # max across branches
        await router.client.aclose()
    run(body())


def test_in_flight_tracking_disabled_restores_first_response_wins():
    """With track_in_flight=False the first finished response flips the
    program to ACTING even while a second request is still running."""
    async def body():
        gate: asyncio.Queue = asyncio.Queue()

        async def handler(request):
            usage = await gate.get()
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": usage,
            })

        app, router = make_app(handler, config=Config(track_in_flight=False))
        transport = httpx.ASGITransport(app=app)
        payload = {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]}
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            t1 = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
            t2 = asyncio.create_task(client.post("/v1/chat/completions", json=payload))
            await asyncio.sleep(0.05)
            state = router.programs["p1"]
            # The counter is always maintained (lease/accounting rely on it);
            # the flag only gates the phase transition below.
            assert state.in_flight == 2

            await gate.put({"total_tokens": 500, "prompt_tokens": 400, "completion_tokens": 100})
            done, pending = await asyncio.wait({t1, t2}, timeout=2.0,
                                               return_when=asyncio.FIRST_COMPLETED)
            assert done and pending
            assert state.status == ProgramStatus.ACTING  # pre-flag behavior

            await gate.put({"total_tokens": 300, "prompt_tokens": 250, "completion_tokens": 50})
            await asyncio.wait_for(list(pending)[0], timeout=2.0)
        await router.client.aclose()
    run(body())


def test_request_for_torn_down_program_returns_503():
    """A request holding a stale Program object (released while it was being
    handled) must be refused, not silently proxied outside accounting."""
    async def body():
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "done"}}],
                "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10},
            })

        app, router = make_app(handler)
        state = router.get_or_create_program("p1")
        state.step_count = 1  # not new on next request, and no backend assigned
        resp = await post_chat(app, {"program_id": "p1",
                                     "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 503
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Stock CLI configuration path
# -----------------------------------------------------------------------------

def test_cli_import_order_honors_set_config():
    """Regression: ThunderAgent.app used to build its router at import time,
    so `python -m ThunderAgent` (which imports the package before main() calls
    set_config) silently discarded every CLI flag. The router/app singletons
    must be built lazily, on first attribute access."""
    code = (
        "import ThunderAgent\n"  # package import precedes set_config, as in the CLI
        "from ThunderAgent.config import Config, set_config\n"
        "set_config(Config(backends=['http://flagged:9'], router_mode='default',\n"
        "                  program_lease_seconds=42.0, victim_policy='idleness',\n"
        "                  track_in_flight=True, cpu_cache_tokens=7777))\n"
        "from ThunderAgent.app import router\n"
        "assert list(router.backends) == ['http://flagged:9'], list(router.backends)\n"
        "assert router.scheduling_enabled is False\n"
        "assert router.program_lease_seconds == 42.0\n"
        "assert router.victim_policy == 'idleness'\n"
        "assert router.track_in_flight is True\n"
        "assert router.cpu_cache_tokens == 7777\n"
    )
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run([sys.executable, "-c", code], cwd=repo_root,
                          capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


def test_release_endpoint_removes_program():
    async def body():
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "done"}}],
                "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10},
            })

        app, router = make_app(handler)
        await post_chat(app, {"program_id": "p1",
                              "messages": [{"role": "user", "content": "hi"}]})
        assert "p1" in router.programs

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/programs/release", json={"program_id": "p1"})
        assert resp.status_code == 200
        assert resp.json() == {"program_id": "p1", "released": True}
        assert "p1" not in router.programs
        await router.client.aclose()
    run(body())


def test_health_reports_requests_in_flight():
    """/health mirrors the weight-sync drain counter read-only: the only
    other place it appears is the /weight_sync/begin response, which is not
    a passive probe (it closes admission) — a canary needs to watch the
    counter without touching the sync state."""
    async def body():
        def handler(request):
            return httpx.Response(200, json={})

        app, router = make_app(handler)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).json()["requests_in_flight"] == 0
            router.requests_in_flight = 2
            assert (await client.get("/health")).json()["requests_in_flight"] == 2
        await router.client.aclose()
    run(body())


def test_weight_sync_begin_reports_in_flight_and_is_pollable():
    """/weight_sync/begin closes admission but does not drain: it reports
    requests_in_flight, and being idempotent it can be re-POSTed to poll
    the count down to zero when full backend quiescence is required."""
    async def body():
        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "done"}}],
                "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10},
            })

        app, router = make_app(handler)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/weight_sync/begin")
            assert resp.status_code == 200
            assert resp.json()["requests_in_flight"] == 0

            # Idempotent re-POST recomputes the count (the poll path).
            router.requests_in_flight = 2
            resp = await client.post("/weight_sync/begin")
            assert resp.json()["requests_in_flight"] == 2
            router.requests_in_flight = 0

            resp = await client.post("/weight_sync/end")
            assert resp.json() == {"status": "ok", "weight_sync_active": False}
        await router.client.aclose()
    run(body())


def test_requests_in_flight_survives_release():
    """Round-13 repro: /programs/release deletes the program while its
    request is still running against the backend. The quiescence poll must
    keep counting that request until it actually finishes — a per-program
    sum reports zero and makes 'poll to zero, then touch weights' unsafe."""
    async def body():
        gate = asyncio.Event()

        async def handler(request):
            await gate.wait()
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "done"}}],
                "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10},
            })

        app, router = make_app(handler)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            req = asyncio.create_task(client.post("/v1/chat/completions", json={
                "program_id": "p1",
                "messages": [{"role": "user", "content": "hi"}]}))
            await asyncio.sleep(0.05)  # admitted, blocked inside the backend

            resp = await client.post("/weight_sync/begin")
            assert resp.json()["requests_in_flight"] == 1

            resp = await client.post("/programs/release", json={"program_id": "p1"})
            assert resp.json()["released"] is True
            assert "p1" not in router.programs

            resp = await client.post("/weight_sync/begin")  # poll
            assert resp.json()["requests_in_flight"] == 1  # still running

            gate.set()
            assert (await req).status_code == 200
            resp = await client.post("/weight_sync/begin")
            assert resp.json()["requests_in_flight"] == 0

            await client.post("/weight_sync/end")
        await router.client.aclose()
    run(body())


def test_stream_header_failure_does_not_leak_in_flight():
    """Round-14 repro end-to-end: the ASGI send fails at http.response.start,
    so the streaming body iterator never starts and its finally never runs.
    The response-lifecycle finalizer must still fire — otherwise the program
    stays REASONING forever (in_flight > 0 exempts it from the idle lease)
    and the weight-sync drain poll never reaches zero until restart."""
    async def body():
        def handler(request):
            return httpx.Response(
                200,
                content=b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\ndata: [DONE]\n\n',
                headers={"content-type": "text/event-stream"})

        app, router = make_app(handler)

        payload = json.dumps({"program_id": "p1", "stream": True,
                              "messages": [{"role": "user", "content": "hi"}]}).encode()
        sent = {"body": False}

        async def receive():
            if not sent["body"]:
                sent["body"] = True
                return {"type": "http.request", "body": payload, "more_body": False}
            await asyncio.Event().wait()  # no disconnect ever arrives

        async def failing_send(message):
            raise RuntimeError("client vanished before headers")

        scope = {"type": "http", "http_version": "1.1", "method": "POST",
                 "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
                 "root_path": "", "query_string": b"", "scheme": "http",
                 "headers": [(b"content-type", b"application/json")],
                 "server": ("test", 80), "client": ("test", 1)}
        try:
            await app(scope, receive, failing_send)
        except BaseException:
            pass  # the send failure propagates; the accounting is the point

        state = router.programs["p1"]
        assert state.in_flight == 0
        assert router.requests_in_flight == 0
        assert state.status == ProgramStatus.ACTING  # finalized, lease-collectable
        await router.client.aclose()
    run(body())
