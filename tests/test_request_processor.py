"""Data-plane forwarding: usage extraction and the no-usage fallback.

The critical invariant: on_usage fires exactly once per request, with
total_tokens=None when the response carried no usage (error responses,
streams that end early). Without that, programs stay REASONING forever.
"""
import asyncio
import gzip
import json

import httpx

from conftest import make_router  # noqa: F401  (ensures sys.path setup)

from ThunderAgent.scheduler.vllm_request_processor import (
    forward_get_request,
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


def test_streaming_requests_continuous_usage_for_progress():
    """Progress tracking needs cumulative usage in every chunk
    (stream_options.continuous_usage_stats): event counting is not token
    counting once speculative/batched decoding packs several tokens into one
    SSE event. Without on_token_progress the request stays as before."""
    async def body():
        seen_payloads = []

        def handler(request):
            seen_payloads.append(json.loads(request.content))
            return streaming_response(sse(
                {"choices": [{"delta": {"content": "hi"}}]}))

        calls, on_usage = collect_usage()
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage, on_token_progress=lambda d: None)
            async for _ in resp.body_iterator:
                pass
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage)
            async for _ in resp.body_iterator:
                pass
        assert seen_payloads[0]["stream_options"] == {
            "include_usage": True, "continuous_usage_stats": True}
        assert seen_payloads[1]["stream_options"] == {"include_usage": True}
    run(body())


def test_streaming_progress_uses_cumulative_usage_not_event_count():
    """Speculative-decoding repro: one SSE event carrying six tokens. Per-event
    counting sees ~1 "token" and reports no progress; cumulative usage
    (continuous_usage_stats) reports all six. Overwrite-latest extraction also
    matters here — extract-once would freeze final usage at the first chunk's
    cumulative snapshot (completion=0) instead of the final totals."""
    async def body():
        calls, on_usage = collect_usage()
        progress = []
        payload_bytes = sse(
            {"choices": [{"delta": {"role": "assistant"}}],
             "usage": {"total_tokens": 10, "prompt_tokens": 10, "completion_tokens": 0}},
            {"choices": [{"delta": {"content": "six tokens in one event"}}],
             "usage": {"total_tokens": 16, "prompt_tokens": 10, "completion_tokens": 6}},
            {"choices": [],
             "usage": {"total_tokens": 16, "prompt_tokens": 10, "completion_tokens": 6}},
        )

        def handler(request):
            return streaming_response(payload_bytes)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage, on_token_progress=progress.append,
                token_progress_interval=4)
            async for _ in resp.body_iterator:
                pass
        assert progress == [6]              # all six tokens, from cumulative usage
        assert calls == [(16, 10, 6, None)]  # final chunk wins, not the first
    run(body())


def test_streaming_progress_ignores_role_and_usage_only_events():
    """Role-only and usage-only chunks carry no tokens; counting them inflated
    short streams (a 1-token stream counted as 3)."""
    async def body():
        calls, on_usage = collect_usage()
        progress = []
        payload_bytes = sse(
            {"choices": [{"delta": {"role": "assistant"}}]},
            {"choices": [{"delta": {"content": "hi"}}]},
            {"choices": [],
             "usage": {"total_tokens": 11, "prompt_tokens": 10, "completion_tokens": 1}},
        )

        def handler(request):
            return streaming_response(payload_bytes)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage, on_token_progress=progress.append,
                token_progress_interval=3)
            async for _ in resp.body_iterator:
                pass
        assert progress == []               # 1 real token < interval of 3
        assert calls == [(11, 10, 1, None)]
    run(body())


def test_streaming_reasoning_deltas_count_as_output():
    """GLM repro: the deployed model streams `{"delta": {"reasoning": ...}}`
    chunks — a key allow-list dropped them entirely, so a reasoning-only
    generation fired neither first-token timing (prefill/decode recorded as
    0.0) nor fallback progress (zero events counted). Any truthy non-role
    delta field must count as output, whatever a provider names it."""
    async def body():
        first, tokens, progress = [], [], []
        payload_bytes = sse(
            {"choices": [{"delta": {"role": "assistant", "content": ""}}]},
            {"choices": [{"delta": {"reasoning": "thinking about it"}}]},
            {"choices": [{"delta": {"reasoning": "still thinking"}}]},
        )

        def handler(request):
            return streaming_response(payload_bytes)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_first_token=lambda: first.append(1),
                on_token=lambda: tokens.append(1),
                on_token_progress=progress.append,
                token_progress_interval=2)
            async for _ in resp.body_iterator:
                pass
        assert first == [1]        # prefill timing has a first token
        assert len(tokens) == 2    # both reasoning events, role-only still ignored
        assert progress == [2]     # fallback event counting sees them too
    run(body())


def test_client_usage_optout_cannot_disable_internal_accounting():
    """A client sending stream_options.include_usage=false must not blind the
    router: without the engine's final totals the program stays tracked at
    the char-ratio estimate forever (live repro: an 80-token generation held
    at 27). Usage is forced upstream for accounting, and the usage-only
    frame the client explicitly declined is stripped from the wire. With the
    production token-progress callback present, continuous_usage_stats stays
    defaulted ON — event-count fallback under-counts batched decoding
    several-fold mid-stream, which over-admitted work while an opted-out
    stream was decoding; the per-frame usage it produces is stripped from
    the forwarded bytes instead (see the wire test below)."""
    async def body():
        seen_payloads = []
        calls, on_usage = collect_usage()

        def handler(request):
            seen_payloads.append(json.loads(request.content))
            return streaming_response(sse(
                {"choices": [{"delta": {"content": "hi"}}]},
                {"choices": [], "usage": {"total_tokens": 16, "prompt_tokens": 10,
                                          "completion_tokens": 6}},
            ))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions",
                {"stream": True, "stream_options": {"include_usage": False}},
                on_usage=on_usage, on_token_progress=lambda d: None)
            client_bytes = b""
            async for chunk in resp.body_iterator:
                client_bytes += chunk
        assert seen_payloads[0]["stream_options"] == {
            "include_usage": True, "continuous_usage_stats": True}
        assert calls == [(16, 10, 6, None)]          # accounting still exact
        assert b'"usage"' not in client_bytes        # declined frame stripped
        assert b'"content": "hi"' in client_bytes    # content frames intact
        assert b"data: [DONE]" in client_bytes
    run(body())


def test_usage_optout_keeps_regular_frames_usage_free_on_wire():
    """Reviewer repro: a client sending ONLY include_usage=false, through the
    production callbacks. The upstream mock behaves like vLLM — cumulative
    usage rides on every regular frame iff continuous_usage_stats was
    requested — so this pins both halves of the contract at once: continuous
    usage MUST still be requested (event-count fallback under-counted
    batched decoding several-fold, over-admitting work mid-stream), and no
    usage may reach the opted-out client on ANY frame — regular frames are
    re-serialized without their usage property, deltas intact."""
    async def body():
        calls, on_usage = collect_usage()
        progress = []

        def handler(request):
            opts = json.loads(request.content).get("stream_options") or {}
            continuous = bool(opts.get("continuous_usage_stats"))
            def u(completion):
                return {"total_tokens": 10 + completion, "prompt_tokens": 10,
                        "completion_tokens": completion}
            frames = [
                {"choices": [{"delta": {"reasoning": "hm"}}],
                 **({"usage": u(3)} if continuous else {})},
                {"choices": [{"delta": {"content": "hi"}}],
                 **({"usage": u(6)} if continuous else {})},
                {"choices": [], "usage": u(6)},
            ]
            return streaming_response(sse(*frames))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions",
                {"stream": True, "stream_options": {"include_usage": False}},
                on_usage=on_usage, on_token_progress=progress.append,
                token_progress_interval=2)
            client_bytes = b""
            async for chunk in resp.body_iterator:
                client_bytes += chunk

        assert b'"usage"' not in client_bytes   # nothing usage-shaped at all
        assert b"data: [DONE]" in client_bytes
        frames = [json.loads(line[5:]) for line in client_bytes.split(b"\n")
                  if line.startswith(b"data:") and b"[DONE]" not in line]
        deltas = [c["delta"] for f in frames for c in f["choices"]]
        assert {"reasoning": "hm"} in deltas    # rewritten frames stay valid
        assert {"content": "hi"} in deltas      # JSON with deltas untouched
        assert all("usage" not in f for f in frames)
        # Mid-stream accounting is token-true from the continuous usage the
        # client never sees: cumulative 3 then 6 (deltas 3, 3) — not the
        # 2-event count a fallback would report while decoding.
        assert progress == [3, 3]
        assert calls == [(16, 10, 6, None)]     # forced final frame, internal only
    run(body())


def sse_crlf(*events: dict) -> bytes:
    """CRLF-framed SSE — valid per spec; some stacks emit it (vLLM uses LF)."""
    body = b""
    for e in events:
        body += b"data: " + json.dumps(e).encode() + b"\r\n\r\n"
    return body + b"data: [DONE]\r\n\r\n"


def test_crlf_framed_stream_parses_usage():
    """Reviewer repro: the parser only recognized LF-LF frame boundaries, so
    a valid CRLF-framed stream produced no usage callback at all — the
    program fell back to the char-ratio estimate and mid-flight progress
    went blind."""
    async def body():
        calls, on_usage = collect_usage()
        payload_bytes = sse_crlf(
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


def test_crlf_framed_stream_usage_optout_strips_usage_on_wire():
    """Second half of the reviewer repro: with suppression on, an unparsed
    CRLF stream was buffered whole and flushed at EOF with the client's
    declined usage still in it. Stripped frames must be re-emitted with the
    stream's own CRLF framing."""
    async def body():
        calls, on_usage = collect_usage()

        def handler(request):
            return streaming_response(sse_crlf(
                {"choices": [{"delta": {"content": "hi"}}],
                 "usage": {"total_tokens": 13, "prompt_tokens": 10,
                           "completion_tokens": 3}},
                {"choices": [], "usage": {"total_tokens": 16, "prompt_tokens": 10,
                                          "completion_tokens": 6}},
            ))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions",
                {"stream": True, "stream_options": {"include_usage": False}},
                on_usage=on_usage)
            client_bytes = b""
            async for chunk in resp.body_iterator:
                client_bytes += chunk

        assert b'"usage"' not in client_bytes
        assert b"data: [DONE]\r\n\r\n" in client_bytes  # framing preserved
        frames = [json.loads(line[5:]) for line in client_bytes.split(b"\r\n")
                  if line.startswith(b"data:") and b"[DONE]" not in line]
        assert [c["delta"] for f in frames for c in f["choices"]] == [{"content": "hi"}]
        assert calls == [(16, 10, 6, None)]  # internal accounting still exact
    run(body())


def test_client_continuous_usage_optout_is_honored():
    """continuous_usage_stats stays client-overridable (some engines reject
    the option); progress then falls back to event counting and the forced
    final usage corrects the totals at completion."""
    async def body():
        seen_payloads = []
        calls, on_usage = collect_usage()

        def handler(request):
            seen_payloads.append(json.loads(request.content))
            return streaming_response(sse(
                {"choices": [{"delta": {"content": "hi"}}]},
                {"choices": [], "usage": {"total_tokens": 16, "prompt_tokens": 10,
                                          "completion_tokens": 6}},
            ))

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions",
                {"stream": True,
                 "stream_options": {"continuous_usage_stats": False}},
                on_usage=on_usage, on_token_progress=lambda d: None)
            async for _ in resp.body_iterator:
                pass
        assert seen_payloads[0]["stream_options"] == {
            "continuous_usage_stats": False, "include_usage": True}
        assert calls == [(16, 10, 6, None)]
    run(body())


def test_non_streaming_strips_content_encoding_after_decode():
    """httpx decodes resp.content; forwarding the upstream Content-Encoding
    with the decoded body makes clients try to un-gzip plain JSON."""
    async def body():
        calls, on_usage = collect_usage()
        body_json = {"choices": [{"message": {"content": "hi"}}],
                     "usage": {"total_tokens": 30, "prompt_tokens": 20,
                               "completion_tokens": 10}}
        compressed = gzip.compress(json.dumps(body_json).encode())

        def handler(request):
            return httpx.Response(200, stream=ByteStream(compressed), headers={
                "content-encoding": "gzip", "content-type": "application/json"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_non_streaming_request(
                client, "http://backend/v1/chat/completions", {}, on_usage=on_usage)
        assert "content-encoding" not in {k.lower() for k in resp.headers}
        assert json.loads(resp.body) == body_json  # body really is decoded
        assert calls == [(30, 20, 10, None)]
    run(body())


def test_get_proxy_strips_content_encoding_after_decode():
    """Same header/body mismatch on the GET proxy path (/v1/models, etc.)."""
    async def body():
        body_json = {"object": "list", "data": [{"id": "m"}]}
        compressed = gzip.compress(json.dumps(body_json).encode())

        def handler(request):
            return httpx.Response(200, stream=ByteStream(compressed), headers={
                "content-encoding": "gzip", "content-type": "application/json"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_get_request(client, "http://backend/v1/models")
        assert "content-encoding" not in {k.lower() for k in resp.headers}
        assert json.loads(resp.body) == body_json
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


class SlowCloseStream(httpx.AsyncByteStream):
    """Two-chunk stream whose close suspends until `gate` is set.

    Models an asynchronous upstream teardown; two chunks for the same
    reason as ExplodingCloseStream (a fully consumed httpx stream
    short-circuits aclose)."""

    def __init__(self, gate: asyncio.Event, *chunks: bytes):
        self._gate = gate
        self._chunks = chunks
        self.closed = False

    async def __aiter__(self):
        for chunk in self._chunks:
            yield chunk

    async def aclose(self):
        await self._gate.wait()
        self.closed = True


def test_streaming_finalize_survives_cancellation_mid_close():
    """A caller cancelled DURING the upstream close (ASGI disconnect landing
    mid-aclose) must neither abandon the close nor mark finalization done:
    a boolean done-flag set before the close await did exactly that — the
    lifecycle safety net then no-op'd and the upstream teardown never
    finished. The retained shielded task lets the other lifecycle path await
    the same finalization to completion."""
    async def body():
        calls, on_usage = collect_usage()
        gate = asyncio.Event()
        stream = SlowCloseStream(
            gate,
            b'data: {"choices": [{"delta": {"content": "hi"}}]}\n\n',
            b"data: [DONE]\n\n")

        def handler(request):
            return httpx.Response(200, stream=stream,
                                  headers={"content-type": "text/event-stream"})

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            resp = await forward_streaming_request(
                client, "http://backend/v1/chat/completions", {"stream": True},
                on_usage=on_usage)
            await resp.body_iterator.__anext__()  # partial consumption
            close_task = asyncio.create_task(resp.body_iterator.aclose())
            await asyncio.sleep(0.01)  # let it block inside the upstream close
            close_task.cancel()
            await asyncio.gather(close_task, return_exceptions=True)

            gate.set()  # the upstream close can now complete
            await resp._finalize()  # the response-lifecycle path (outer finally)
            assert stream.closed  # the cancelled caller did not abandon the close
        assert calls == [(None, None, None, None)]  # exactly once, after the close
    run(body())
