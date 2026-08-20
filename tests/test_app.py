"""End-to-end tests through the FastAPI routes with a mocked vLLM backend."""
import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from conftest import make_router

from ThunderAgent.app import get_program_id, register_routes
from ThunderAgent.config import Config
from ThunderAgent.program import ProgramState, ProgramStatus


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
    router = make_router()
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

        app, router = make_app(handler)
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


def test_parallel_no_usage_responses_keep_request_scoped_estimates():
    async def body():
        release = asyncio.Event()

        async def handler(request):
            await release.wait()
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}],
            })

        router = make_router(
            capacity=100_000, ready_output_reserve_tokens=100)
        router.client = httpx.AsyncClient(
            transport=httpx.MockTransport(handler))
        app = FastAPI()
        register_routes(app, router, Config())
        transport = httpx.ASGITransport(app=app)
        payload_a = {
            "program_id": "p1",
            "messages": [{"role": "user", "content": "a" * 1_000}],
        }
        payload_b = {
            "program_id": "p1",
            "messages": [{"role": "user", "content": "b" * 100}],
        }
        estimate_a = int(len(json.dumps(payload_a, ensure_ascii=False)) / 5.0)
        estimate_b = int(len(json.dumps(payload_b, ensure_ascii=False)) / 5.0)

        async with httpx.AsyncClient(
                transport=transport, base_url="http://test") as client:
            task_a = asyncio.create_task(client.post(
                "/v1/chat/completions", json=payload_a))
            task_b = asyncio.create_task(client.post(
                "/v1/chat/completions", json=payload_b))
            await asyncio.sleep(0.05)
            state = router.programs["p1"]
            assert state.in_flight == 2
            assert state.total_tokens == estimate_a + estimate_b
            release.set()
            response_a, response_b = await asyncio.gather(task_a, task_b)
            assert response_a.status_code == response_b.status_code == 200

        # Each missing-usage fallback uses its own request estimate. Using the
        # shared aggregate for each response would compound it to 2A+B or A+2B.
        # Once both overlap branches finish, the resident program keeps the
        # largest authoritative branch rather than summing historical turns.
        assert state.total_tokens == max(estimate_a, estimate_b)
        assert not state.request_tokens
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

        app, router = make_app(handler)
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


def test_first_finished_response_never_flips_program_with_sibling_decoding():
    """Regression: first-response-wins flipped the shared program to ACTING
    while a sibling request was still decoding, making it eligible for decay
    and pause — freeing capacity whose KV was physically live. The barrier
    is unconditional now (there is no flag to turn it off)."""
    async def body():
        gate: asyncio.Queue = asyncio.Queue()

        async def handler(request):
            usage = await gate.get()
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": usage,
            })

        app, router = make_app(handler)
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
            # Sibling still decoding: the program must not leave REASONING,
            # and must not be a pause victim.
            assert state.status == ProgramStatus.REASONING
            assert router._get_acting_programs_sorted("http://backend0") == []

            await gate.put({"total_tokens": 300, "prompt_tokens": 250, "completion_tokens": 50})
            await asyncio.wait_for(list(pending)[0], timeout=2.0)
            assert state.status == ProgramStatus.ACTING
        await router.client.aclose()
    run(body())


# -----------------------------------------------------------------------------
# Pre-response client disconnects
# -----------------------------------------------------------------------------

def make_asgi_channel(path="/v1/chat/completions", payload=None):
    """Drive the app as a raw ASGI callable so http.disconnect can be
    injected — httpx's ASGITransport cannot simulate a client vanishing
    mid-request. Returns (scope, receive, send, inbox, sent)."""
    body = json.dumps(payload or {}).encode()
    inbox: asyncio.Queue = asyncio.Queue()
    sent = []

    async def receive():
        return await inbox.get()

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": path,
        "raw_path": path.encode(),
        "root_path": "",
        "query_string": b"",
        "headers": [(b"content-type", b"application/json"),
                    (b"content-length", str(len(body)).encode())],
        "client": ("127.0.0.1", 41000),
        "server": ("testserver", 80),
    }
    inbox.put_nowait({"type": "http.request", "body": body, "more_body": False})
    return scope, receive, send, inbox, sent


def test_pre_response_disconnect_releases_queued_program():
    """Uvicorn never cancels a handler that has not started its response, so
    a client that gives up while its request waits in the resume queue used
    to leave a zombie waiter: lease-exempt, and later resumed into a full
    generation for nobody. The disconnect watcher must release the program
    and abandon the request."""
    async def body():
        def handler(request):
            raise AssertionError("request must never reach the backend")

        app, router = make_app(handler)
        # Tiny fake capacity: any new program is queued, not admitted.
        from ThunderAgent.backend.vllm_metrics import VLLMCacheConfig
        for backend in router.backends.values():
            backend.metrics_client.cache_config = VLLMCacheConfig(
                block_size=1, num_gpu_blocks=10)
        big = {"program_id": "gone",
               "messages": [{"role": "user", "content": "x" * 5000}]}
        scope, receive, send, inbox, sent = make_asgi_channel(payload=big)

        task = asyncio.create_task(app(scope, receive, send))
        await asyncio.sleep(0.1)
        state = router.programs["gone"]
        assert state.waiters == 1  # parked in the resume queue

        await inbox.put({"type": "http.disconnect"})
        await asyncio.wait_for(task, timeout=2.0)

        # 499 recorded (never delivered), program released, nothing leaked.
        start = next(m for m in sent if m["type"] == "http.response.start")
        assert start["status"] == 499
        assert "gone" not in router.programs
        assert router.requests_in_flight == 0
        await router.client.aclose()
    run(body())


def test_pre_response_disconnect_releases_program_at_weight_sync_barrier():
    """Same zombie, different parking spot: a request held at the weight-sync
    entry barrier whose client disconnects must not be proxied to the backend
    after /weight_sync/end (verified live: the orphan ran a full generation)."""
    async def body():
        reached = []

        def handler(request):
            reached.append(request)
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "ok"}}],
                "usage": {"total_tokens": 3, "prompt_tokens": 2, "completion_tokens": 1},
            })

        app, router = make_app(handler)
        await router.begin_weight_sync()
        scope, receive, send, inbox, sent = make_asgi_channel(
            payload={"program_id": "zombie",
                     "messages": [{"role": "user", "content": "hi"}]})
        task = asyncio.create_task(app(scope, receive, send))
        await asyncio.sleep(0.1)
        assert router.programs["zombie"].waiters == 1  # parked at the barrier

        await inbox.put({"type": "http.disconnect"})
        await asyncio.wait_for(task, timeout=2.0)
        assert "zombie" not in router.programs

        await router.end_weight_sync()
        await asyncio.sleep(0.05)
        assert reached == []  # the orphan was never proxied
        assert router.requests_in_flight == 0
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
        "                  cpu_cache_tokens=7777, ready_fairness_halflife=15.0,\n"
        "                  ready_reservation_after=45.0))\n"
        "from ThunderAgent.app import router\n"
        "assert list(router.backends) == ['http://flagged:9'], list(router.backends)\n"
        "assert router.scheduling_enabled is False\n"
        "assert router.program_lease_seconds == 42.0\n"
        "assert router.victim_policy == 'idleness'\n"
        "assert router.cpu_cache_tokens == 7777\n"
        "assert router.ready_fairness_halflife == 15.0\n"
        "assert router.ready_reservation_after == 45.0\n"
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


def test_health_reports_requests_in_flight_and_ready_wait():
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
            initial = (await client.get("/health")).json()
            assert initial["requests_in_flight"] == 0
            assert initial["ready_waiters"] == 0
            assert initial["oldest_ready_wait_s"] == 0.0
            assert initial["ready_reservation_after"] == 0.0
            router.requests_in_flight = 2
            assert (await client.get("/health")).json()["requests_in_flight"] == 2

            state = router.get_or_create_program("queued")
            state.state = ProgramState.PAUSED
            state.status = ProgramStatus.REASONING
            state.waiting_event = asyncio.Event()
            router._add_to_global_waiting_queue_sync("queued", state)
            router.global_waiting_queue["queued"].ready_since = (
                time.monotonic() - 0.05)
            health = (await client.get("/health")).json()
            assert health["ready_waiters"] == 1
            assert health["oldest_ready_wait_s"] >= 0.05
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


# -----------------------------------------------------------------------------
# Admission atomicity: the in-flight commit happens in the same event-loop
# slice as the admission decision (admit_request), so nothing can observe an
# admitted-but-uncounted request. These drive the route over raw ASGI with a
# controllable receive channel: the hook fires inside the disconnect
# watcher's teardown — exactly the one-iteration window in which the count
# used to be missing.
# -----------------------------------------------------------------------------

USAGE_RESP = {"choices": [{"message": {"content": "x"}}],
              "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10}}


async def raw_chat(app, payload, on_watcher_cancel=None, receive_error=None,
                   instant_disconnect=False, disconnect_event=None):
    """POST /v1/chat/completions over raw ASGI; returns the response status.

    on_watcher_cancel: awaited inside the watcher's CancelledError — i.e.
    after the gate committed admission, before the handler resumes.
    receive_error: raised on the watcher's first receive() call instead.
    instant_disconnect: the watcher's first receive() returns
    http.disconnect immediately — a client that sent the request and hung
    up, so watcher and gate complete in the same event-loop turn (the tie).
    disconnect_event: the watcher's first receive() waits for this event,
    then returns http.disconnect — a client that hangs up at a chosen
    moment while the request is parked (barrier, resume queue).
    """
    body = json.dumps(payload).encode()
    sent_body = {"v": False}
    statuses = []

    async def receive():
        if not sent_body["v"]:
            sent_body["v"] = True
            return {"type": "http.request", "body": body, "more_body": False}
        if receive_error is not None:
            raise receive_error
        if instant_disconnect:
            return {"type": "http.disconnect"}
        if disconnect_event is not None:
            await disconnect_event.wait()
            return {"type": "http.disconnect"}
        try:
            await asyncio.Event().wait()  # no disconnect ever arrives
        except asyncio.CancelledError:
            if on_watcher_cancel is not None:
                await on_watcher_cancel()
            raise

    async def send(message):
        if message["type"] == "http.response.start":
            statuses.append(message["status"])

    scope = {"type": "http", "http_version": "1.1", "method": "POST",
             "path": "/v1/chat/completions", "raw_path": b"/v1/chat/completions",
             "root_path": "", "query_string": b"", "scheme": "http",
             "headers": [(b"content-type", b"application/json")],
             "server": ("test", 80), "client": ("test", 1)}
    await app(scope, receive, send)
    return statuses[0]


def test_weight_sync_begin_in_admission_window_counts_admitted_request():
    """A /weight_sync/begin landing between admission and proxying must see
    the admitted request in requests_in_flight. It used to report 0 —
    quiescence — while the request then reached the backend mid-sync,
    because the count was committed after the watcher-teardown yield."""
    async def body():
        def handler(request):
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        seen = {}

        async def hook():
            await router.begin_weight_sync()
            seen["in_flight_at_begin"] = router.requests_in_flight

        status = await raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            on_watcher_cancel=hook)
        assert status == 200
        assert seen["in_flight_at_begin"] == 1  # truthful: never reports quiescence
        assert router.requests_in_flight == 0   # finalized after the response
        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_release_in_admission_window_keeps_retired_reservation():
    """A release landing between admission and proxying must see the
    admitted request (in_flight already committed) and keep a retired
    capacity reservation for it. It used to see in_flight == 0 and delete
    the program outright — the request was then served entirely outside
    scheduler accounting."""
    async def body():
        def handler(request):
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        backend = router.get_default_backend()
        seen = {}

        async def hook():
            seen["released"] = await router.release_program("p1")
            seen["retired_count"] = backend.retired_count
            seen["retired_tokens"] = backend.retired_tokens

        status = await raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            on_watcher_cancel=hook)
        assert status == 200
        assert seen["released"] is True
        # Mid-flight: the released-but-admitted request stayed counted...
        assert seen["retired_count"] == 1
        assert seen["retired_tokens"] > 0
        # ...and the reservation dropped once it finalized.
        assert backend.retired_count == 0
        assert backend.retired_tokens == 0
        assert router.requests_in_flight == 0
        assert "p1" not in router.programs
        await router.client.aclose()
    run(body())


def test_watcher_failure_falls_back_to_awaiting_admission():
    """A receive-channel failure must not escape the watcher teardown: it
    used to re-raise out of the handler (500) and orphan the gate — a live
    task that later registered a program no request would ever use. The
    documented fallback (proceed without disconnect detection) must run."""
    async def body():
        def handler(request):
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        await router.begin_weight_sync()  # park the gate at the entry barrier

        task = asyncio.create_task(raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            receive_error=RuntimeError("asgi receive failed")))
        await asyncio.sleep(0.05)
        # The watcher already failed; the handler must be waiting on the
        # gate (fallback), not dead with the gate still parked behind it.
        assert not task.done()
        assert router.programs["p1"].waiters == 1

        await router.end_weight_sync()
        status = await asyncio.wait_for(task, timeout=2.0)
        assert status == 200
        assert router.requests_in_flight == 0
        assert router.programs["p1"].status == ProgramStatus.ACTING
        await router.client.aclose()
    run(body())


def test_clean_disconnect_wins_admission_tie_and_rolls_back_new_program():
    """A client that sends and immediately hangs up makes watcher and gate
    complete in the same event-loop turn. Checking only gate.done() let
    admission win that tie and proxy the request — burning a full
    generation (non-streaming responses are never cancelled mid-flight)
    for a client that is gone. A clean disconnect must win: 499 and no
    backend call. And a BRAND-NEW program whose only request never reached
    a backend must be rolled back, not recorded as a completed ACTING step:
    with the stock lease disabled (0), every unique disconnected id would
    otherwise hold estimated capacity forever."""
    async def body():
        backend_calls = {"n": 0}

        def handler(request):
            backend_calls["n"] += 1
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        status = await raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            instant_disconnect=True)

        assert status == 499
        assert backend_calls["n"] == 0
        assert router.requests_in_flight == 0
        assert "p1" not in router.programs  # rolled back, not an ACTING ghost
        assert not router.get_default_backend()._programs
        await router.client.aclose()
    run(body())


def test_clean_disconnect_releases_established_program():
    """An abandoned admission must release even an ESTABLISHED program:
    admission overwrote total_tokens with the new request's char-ratio
    estimate (counting on the engine's authoritative usage to correct it
    at finalize — which an abandoned request never produces), so
    finalizing it back to ACTING retained a tiny estimate over the exact
    prior reservation. A 1,000-token program shrank to the ~13-token
    estimate while the engine still held its KV: over-admission against
    real retained memory. Release is conservative and self-correcting —
    the retry recreates the program at the cost of one re-prefill."""
    async def body():
        def handler(request):
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        first = await post_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]})
        assert first.status_code == 200
        # Established, with an engine-exact reservation much larger than
        # the next request's estimate.
        router.programs["p1"].total_tokens = 1_000

        status = await raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            instant_disconnect=True)

        assert status == 499
        assert "p1" not in router.programs  # released, not kept at the estimate
        assert not router.get_default_backend()._programs
        assert router.requests_in_flight == 0
        await router.client.aclose()
    run(body())


def test_clean_disconnect_releases_promoted_paused_program():
    """A paused established program is promoted (registered, ACTIVE), but
    its resumed request is abandoned before reaching the backend: nothing
    was re-prefilled, so keeping it counted as GPU-resident holds purely
    fictional capacity — at the admission-clobbered estimate, no less. It
    must be released like any other abandoned admission."""
    async def body():
        def handler(request):
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        state = router.get_or_create_program("p1")
        state.total_tokens = 800
        state.step_count = 3
        state.state = ProgramState.PAUSED
        state.waiting_event = asyncio.Event()
        router._add_to_global_waiting_queue_sync("p1", state, backend=None)

        disconnect = asyncio.Event()
        task = asyncio.create_task(raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            disconnect_event=disconnect))
        await asyncio.sleep(0.05)
        assert state.waiters == 1  # parked awaiting promotion

        claimed = await router._claim_specific_paused("p1")
        router._resume_program(claimed, target_backend=router.get_default_backend())
        disconnect.set()  # hangs up in the same turn the promotion lands
        status = await asyncio.wait_for(task, timeout=2.0)

        assert status == 499
        assert "p1" not in router.programs  # not a phantom GPU resident
        assert not router.get_default_backend()._programs
        assert router.requests_in_flight == 0
        await router.client.aclose()
    run(body())


def test_disconnect_at_resume_then_weight_sync_does_not_lose_cancellation():
    """Python 3.10 wait_for could consume cancellation when resume and
    disconnect landed together. If weight sync began in that handoff, the
    orphan gate later committed admission although the route had returned
    499, leaking in-flight counts forever without a backend request."""
    async def body():
        backend_calls = {"n": 0}

        def handler(request):
            backend_calls["n"] += 1
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        state = router.get_or_create_program("p1")
        state.total_tokens = 800
        state.step_count = 3
        state.state = ProgramState.PAUSED
        state.waiting_event = asyncio.Event()
        router._add_to_global_waiting_queue_sync("p1", state, backend=None)

        disconnect = asyncio.Event()
        task = asyncio.create_task(raw_chat(
            app, {"program_id": "p1",
                  "messages": [{"role": "user", "content": "hi"}]},
            disconnect_event=disconnect))
        await asyncio.sleep(0.05)
        assert state.waiters == 1

        claimed = await router._claim_specific_paused("p1")
        router._resume_program(
            claimed, target_backend=router.get_default_backend())
        # Both coroutines are now runnable but neither has received another
        # event-loop turn. Close the next barrier and disconnect in this exact
        # handoff window.
        await router.begin_weight_sync()
        disconnect.set()

        done, _ = await asyncio.wait({task}, timeout=1.0)
        assert task in done
        assert await task == 499
        assert backend_calls["n"] == 0
        assert router.requests_in_flight == 0
        assert state.in_flight == 0
        assert "p1" not in router.programs
        assert not router.get_default_backend()._programs

        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_concurrent_same_id_disconnects_leave_no_ghost():
    """Two fresh same-id requests, both abandoned: the first rollback sees
    a live sibling and defers; the second is the last one out and must
    release — its step_count is already 2, so a program-age condition
    (step_count <= 1) left a registered ACTING ghost here."""
    async def body():
        backend_calls = {"n": 0}

        def handler(request):
            backend_calls["n"] += 1
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        payload = {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]}
        t1 = asyncio.create_task(raw_chat(app, payload, instant_disconnect=True))
        t2 = asyncio.create_task(raw_chat(app, payload, instant_disconnect=True))
        s1, s2 = await asyncio.gather(t1, t2)

        assert (s1, s2) == (499, 499)
        assert backend_calls["n"] == 0
        assert "p1" not in router.programs
        assert not router.get_default_backend()._programs
        assert router.requests_in_flight == 0
        await router.client.aclose()
    run(body())


def test_release_before_admission_task_refuses_stale_state():
    """Round-3 P0: the route resolves its Program object synchronously, but
    admission starts in a child task one event-loop turn later. A release
    landing in that turn terminates the object the route holds; admission
    then mutated the orphan and registered it on a backend — response 200,
    global program absent, backend holding a terminated ghost's capacity
    forever. Admission must re-check identity at entry and refuse (503);
    the client's retry recreates the program cleanly."""
    async def body():
        backend_calls = {"n": 0}

        def handler(request):
            backend_calls["n"] += 1
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        seen = {}

        async def do_release():
            # Queued on the loop BEFORE the request coroutine first yields
            # (its first yield is the admission wait, after
            # get_or_create_program ran) — so this runs deterministically in
            # the create-task window.
            seen["released"] = await router.release_program("p1")

        rel = asyncio.create_task(do_release())
        status = await raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]})
        await rel

        assert seen["released"] is True  # the release really hit the window
        assert status == 503
        assert backend_calls["n"] == 0
        assert router.requests_in_flight == 0
        assert not router.get_default_backend()._programs  # no terminated ghost
        assert "p1" not in router.programs
        await router.client.aclose()
    run(body())


def test_handler_cancellation_during_watcher_teardown_propagates():
    """Round-3 P1: the watcher teardown used a bare `await watcher` under
    contextlib.suppress(CancelledError) — but at that await, cancellation
    of the HANDLER itself (server shutdown, ASGI teardown) is delivered as
    the very same CancelledError. Suppressing it swallowed the parent's
    cancellation: the handler proceeded to proxy, started a backend
    generation for a torn-down connection, and returned 200. The
    cancellation must propagate, with the committed admission rolled back."""
    async def body():
        backend_calls = {"n": 0}

        def handler(request):
            backend_calls["n"] += 1
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        holder = {}

        async def hook():
            # Runs inside the watcher's CancelledError handler — i.e. while
            # the request handler is parked on the teardown await.
            holder["task"].cancel()

        holder["task"] = asyncio.create_task(raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            on_watcher_cancel=hook))
        with pytest.raises(asyncio.CancelledError):
            await holder["task"]

        assert backend_calls["n"] == 0
        assert router.requests_in_flight == 0
        assert "p1" not in router.programs  # abandoned admission rolled back
        await router.client.aclose()
    run(body())


def test_cancelled_stale_waiter_does_not_release_recreated_program():
    """Round-3 P0/P1 end-to-end: a request parks at the weight-sync barrier;
    the program is explicitly released and the id recreated; then the
    parked client hangs up. The old waiter's CancelledError cleanup
    released by string id — deleting the NEW program. Cleanup must verify
    the registry still holds its own state object (inside the release
    lock) before releasing."""
    async def body():
        def handler(request):
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        await router.begin_weight_sync()
        disconnect = asyncio.Event()
        task = asyncio.create_task(raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            disconnect_event=disconnect))
        await asyncio.sleep(0.05)
        assert router.programs["p1"].waiters == 1  # parked at the barrier

        assert await router.release_program("p1") is True
        state2 = router.get_or_create_program("p1")  # same id, new program
        state2.step_count = 3

        disconnect.set()
        status = await asyncio.wait_for(task, timeout=2.0)

        assert status == 499
        assert router.programs.get("p1") is state2  # survived the stale cleanup
        await router.end_weight_sync()
        await router.client.aclose()
    run(body())


def test_non_object_json_returns_400():
    """Valid JSON that is not an object (null, a list) used to escape as an
    AttributeError — a 500 for a malformed request. It must be a 400."""
    async def body():
        app, router = make_app(lambda request: httpx.Response(200, json=USAGE_RESP))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for body_bytes in (b"null", b"[]", b'"x"'):
                resp = await client.post(
                    "/v1/chat/completions", content=body_bytes,
                    headers={"content-type": "application/json"})
                assert resp.status_code == 400, body_bytes
                resp = await client.post(
                    "/programs/release", content=body_bytes,
                    headers={"content-type": "application/json"})
                assert resp.status_code == 400, body_bytes
        await router.client.aclose()
    run(body())


def test_release_accepts_the_ids_chat_accepts():
    """Chat normalizes program ids through str(); release rejected falsy
    ones outright, so a program admitted as id 0 could never be released
    by name. Both endpoints must accept the same ids."""
    async def body():
        app, router = make_app(lambda request: httpx.Response(200, json=USAGE_RESP))
        resp = await post_chat(
            app, {"program_id": 0, "messages": [{"role": "user", "content": "hi"}]})
        assert resp.status_code == 200
        assert "0" in router.programs

        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post("/programs/release", json={"program_id": 0})
            assert resp.status_code == 200
            assert resp.json()["released"] is True
        assert "0" not in router.programs
        await router.client.aclose()
    run(body())


def test_x_session_id_forwarded_upstream():
    """SkyRL's inner router keys engine affinity on X-Session-ID. The proxy
    consumes it as the program id but must also forward it, or successive
    turns of one session round-robin onto different engines."""
    async def body():
        seen_headers = {}

        def handler(request):
            seen_headers.update(request.headers)
            return httpx.Response(200, json=USAGE_RESP)

        app, router = make_app(handler)
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            resp = await client.post(
                "/v1/chat/completions",
                json={"messages": [{"role": "user", "content": "hi"}]},
                headers={"X-Session-ID": "sess-42"})
            assert resp.status_code == 200
        assert seen_headers.get("x-session-id") == "sess-42"
        assert "sess-42" in router.programs
        await router.client.aclose()
    run(body())


def test_release_in_admission_window_proxies_to_reserved_backend():
    """With multiple backends, a release landing in the admission window
    deletes the registry entry; resolving the backend by id then silently
    fell back to the DEFAULT backend while the retired reservation sat on
    the backend admission assigned — over-admitting one replica and
    holding fictional capacity on another. The request must go to the
    reserved backend."""
    async def body():
        proxied_urls = []

        def handler(request):
            proxied_urls.append(str(request.url))
            return httpx.Response(200, json=USAGE_RESP)

        router = make_router(num_backends=2)
        router.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        app = FastAPI()
        register_routes(app, router, Config())

        # Existing program assigned to the NON-default backend.
        state = router.get_or_create_program("p1")
        state.step_count = 1
        state.total_tokens = 50
        state.backend_url = "http://backend1"
        router.backends["http://backend1"].register_program("p1", state)
        seen = {}

        async def hook():
            seen["released"] = await router.release_program("p1")
            seen["retired_on_b1"] = router.backends["http://backend1"].retired_count

        status = await raw_chat(
            app, {"program_id": "p1", "messages": [{"role": "user", "content": "hi"}]},
            on_watcher_cancel=hook)

        assert status == 200
        assert seen["released"] is True
        assert seen["retired_on_b1"] == 1        # reservation on the assigned replica
        assert proxied_urls[0].startswith("http://backend1")  # request ran there too
        for backend in router.backends.values():  # reservation dropped after finalize
            assert backend.retired_count == 0
        assert router.requests_in_flight == 0
        await router.client.aclose()
    run(body())


def test_get_program_id_ignores_empty_and_null_ids():
    """Falsy ids must fall through the resolution chain: the release
    endpoint rejects them, so honoring program_id "" (or stringifying null
    into a program literally named "None") creates a program no client can
    ever release by name."""
    assert get_program_id({"program_id": ""}, {}) == "default"
    assert get_program_id({"program_id": None}, {}) == "default"
    assert get_program_id({"extra_body": {"program_id": ""}}, {}) == "default"
    assert get_program_id({"extra_body": {"program_id": None}}, {}) == "default"
    # ...but they yield to the later stages, not straight to "default"...
    assert get_program_id({"program_id": ""}, {"X-Session-ID": "s"}) == "s"
    assert get_program_id({"program_id": None,
                           "extra_body": {"program_id": "e"}}, {}) == "e"
    # ...and only true emptiness is absent: falsy-but-real ids survive.
    assert get_program_id({"program_id": 0}, {}) == "0"
