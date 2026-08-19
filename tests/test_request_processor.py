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


def test_streaming_finalizes_when_response_start_fails():
    """Round-14 repro: if the ASGI server raises while sending
    http.response.start, the body iterator is never started — and Python
    runs no finally in a generator whose body was never entered. The
    finalizer owned by the response lifecycle must fire instead."""
    async def body():
        calls, on_usage = collect_usage()

        def handler(request):
            return streaming_response(sse({"choices": [{"delta": {"content": "hi"}}]}))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage)

            async def receive():
                await asyncio.Event().wait()  # no disconnect ever arrives

            async def failing_send(message):
                raise RuntimeError("client vanished before headers")

            try:
                await resp({"type": "http"}, receive, failing_send)
            except BaseException:
                pass  # the send failure propagates; finalization is the point
        assert calls == [(None, None, None, None)]  # exactly once, no usage
    run(body())


class ExplodingCloseStream(httpx.AsyncByteStream):
    """Two-chunk stream whose close fails (broken upstream teardown).

    Two chunks matter: a fully consumed httpx stream short-circuits
    aclose(), so the failing close only fires on PARTIAL-stream teardown —
    the client-disconnect-mid-generation case."""

    def __init__(self, *chunks: bytes):
        self._chunks = chunks

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        raise RuntimeError("upstream close failed")


def test_streaming_finalizes_when_upstream_close_fails():
    """Round-14 repro: the upstream close used to run before on_usage with
    nothing between them — a close that raises during partial-stream
    teardown skipped finalization and leaked the request forever. on_usage
    must fire even then."""
    async def body():
        calls, on_usage = collect_usage()

        def handler(request):
            return httpx.Response(200, stream=ExplodingCloseStream(
                b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n',
                b"data: [DONE]\n\n"),
                headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage)
            await resp.body_iterator.__anext__()  # first chunk only...
            try:
                await resp.body_iterator.aclose()  # ...then client disconnects
            except BaseException:
                pass  # the close failure propagates; finalization is the point
        assert calls == [(None, None, None, None)]  # exactly once despite the raise
    run(body())
