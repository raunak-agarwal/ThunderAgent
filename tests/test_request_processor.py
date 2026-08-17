"""Data-plane forwarding: usage extraction and the no-usage fallback.

The critical invariant: on_usage fires exactly once per request, with
total_tokens=None when the response carried no usage (error responses,
streams that end early). Without that, programs stay REASONING forever.
"""
import asyncio
import json

import httpx

from conftest import make_router  # noqa: F401  (ensures sys.path setup)

from ThunderAgent.scheduler.vllm_request_processor import (
    forward_non_streaming_request,
    forward_streaming_request,
)


def run(coro):
    return asyncio.run(coro)


def collect_usage():
    calls = []

    async def on_usage(total, prompt, completion, cached):
        calls.append((total, prompt, completion, cached))

    return calls, on_usage


def sse(*events: dict) -> bytes:
    body = b""
    for e in events:
        body += b"data: " + json.dumps(e).encode() + b"\n\n"
    return body + b"data: [DONE]\n\n"


class ByteStream(httpx.AsyncByteStream):
    """Async byte stream so MockTransport responses are actually streamable."""

    def __init__(self, data: bytes):
        self._data = data

    async def __aiter__(self):
        yield self._data


def streaming_response(data: bytes) -> httpx.Response:
    return httpx.Response(200, stream=ByteStream(data),
                          headers={"content-type": "text/event-stream"})


def test_non_streaming_success_reports_usage():
    async def body():
        calls, on_usage = collect_usage()

        def handler(request):
            return httpx.Response(200, json={
                "choices": [{"message": {"content": "hi"}}],
                "usage": {"total_tokens": 30, "prompt_tokens": 20, "completion_tokens": 10},
            })

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_non_streaming_request(
                client, "http://backend/v1/chat/completions", {}, on_usage=on_usage)
        assert resp.status_code == 200
        assert calls == [(30, 20, 10, None)]
    run(body())


def test_non_streaming_error_still_finalizes_with_none():
    async def body():
        calls, on_usage = collect_usage()

        def handler(request):
            return httpx.Response(500, json={"error": "boom"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_non_streaming_request(
                client, "http://backend/v1/chat/completions", {}, on_usage=on_usage)
        assert resp.status_code == 500
        assert calls == [(None, None, None, None)]
    run(body())


def test_streaming_success_reports_usage():
    async def body():
        calls, on_usage = collect_usage()
        payload_bytes = sse(
            {"choices": [{"delta": {"content": "hi"}}]},
            {"usage": {"total_tokens": 42, "prompt_tokens": 40, "completion_tokens": 2}},
        )

        def handler(request):
            return streaming_response(payload_bytes)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage)
            async for _ in resp.body_iterator:
                pass
        assert calls == [(42, 40, 2, None)]
    run(body())


def test_streaming_without_usage_still_finalizes_with_none():
    async def body():
        calls, on_usage = collect_usage()
        payload_bytes = sse({"choices": [{"delta": {"content": "hi"}}]})

        def handler(request):
            return streaming_response(payload_bytes)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage)
            async for _ in resp.body_iterator:
                pass
        assert calls == [(None, None, None, None)]
    run(body())
