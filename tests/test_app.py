"""End-to-end tests through the FastAPI routes with a mocked vLLM backend."""
import asyncio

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

def make_app(backend_handler):
    router = make_router()
    router.client = httpx.AsyncClient(transport=httpx.MockTransport(backend_handler))
    app = FastAPI()
    register_routes(app, router, Config())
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
        await router.client.aclose()
    run(body())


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
