"""vLLM request processing utilities.

Handles HTTP communication with vLLM backends, including:
- Streaming and non-streaming request forwarding
- SSE (Server-Sent Events) parsing
- Usage info extraction from responses
"""
import asyncio
import json
import logging
import math
from typing import Any, Awaitable, Callable, Dict, Optional, Tuple

import httpx
from fastapi.responses import Response, StreamingResponse

logger = logging.getLogger(__name__)


def extract_usage_info(
    payload: Any,
) -> Tuple[Optional[int], Optional[int], Optional[int], Optional[int]]:
    """Extract usage info from a vLLM response.
    
    Returns:
        (total_tokens, prompt_tokens, completion_tokens, cached_tokens)
        - cached_tokens is None if prompt_tokens_details is null or missing
        - All None if usage is not available
    """
    if not isinstance(payload, dict):
        return None, None, None, None
    usage = payload.get("usage")
    if not isinstance(usage, dict):
        return None, None, None, None
    
    total_tokens = None
    prompt_tokens = None
    completion_tokens = None
    cached_tokens = None
    
    if "total_tokens" in usage:
        val = usage.get("total_tokens")
        if isinstance(val, (int, float)) and math.isfinite(val):
            total_tokens = int(val)
    
    if "prompt_tokens" in usage:
        val = usage.get("prompt_tokens")
        if isinstance(val, (int, float)) and math.isfinite(val):
            prompt_tokens = int(val)

    if "completion_tokens" in usage:
        val = usage.get("completion_tokens")
        if isinstance(val, (int, float)) and math.isfinite(val):
            completion_tokens = int(val)
    
    # Extract cached_tokens from prompt_tokens_details
    prompt_details = usage.get("prompt_tokens_details")
    if isinstance(prompt_details, dict):
        ct = prompt_details.get("cached_tokens")
        if isinstance(ct, (int, float)) and math.isfinite(ct):
            cached_tokens = int(ct)

    # Derive missing fields for compatibility across backends.
    if (
        completion_tokens is None
        and total_tokens is not None
        and prompt_tokens is not None
    ):
        completion_tokens = max(0, total_tokens - prompt_tokens)
    if (
        total_tokens is None
        and prompt_tokens is not None
        and completion_tokens is not None
    ):
        total_tokens = prompt_tokens + completion_tokens

    return total_tokens, prompt_tokens, completion_tokens, cached_tokens


def filtered_headers(headers: httpx.Headers, *, content_decoded: bool = False) -> Dict[str, str]:
    """Filter out hop-by-hop headers that shouldn't be forwarded.

    content_decoded: the body being forwarded is httpx's DECODED
    resp.content, so an upstream Content-Encoding no longer describes it —
    forwarding it makes clients try to un-gzip plain JSON (DecodingError).
    The streaming path forwards aiter_raw() (undecoded) bytes and must NOT
    set this, or compressed streams lose the header they still need.
    """
    hop_by_hop = {"content-length", "transfer-encoding", "connection"}
    if content_decoded:
        hop_by_hop.add("content-encoding")
    return {k: v for k, v in headers.items() if k.lower() not in hop_by_hop}


def _delta_carries_tokens(payload_obj: Any) -> bool:
    """Whether a parsed SSE chunk carries generated output.

    Any truthy delta field other than "role" counts: providers disagree on
    field names (vLLM reasoning models emit `reasoning_content`, GLM emits
    `reasoning`, OpenAI adds `refusal`) and an allow-list silently drops
    whole streams — a reasoning-only generation would register zero output,
    so no first-token timing and no fallback progress. Role-only chunks
    (start of stream, content "") and usage-only chunks (end of stream
    under include_usage, empty choices) still carry none; counting them
    over-counts short streams — and one event is not one token anyway once
    speculative or batched decoding packs several tokens into a single
    chunk, which is why event counting is only the fallback progress signal.
    """
    if not isinstance(payload_obj, dict):
        return False
    for choice in payload_obj.get("choices") or []:
        if not isinstance(choice, dict):
            continue
        delta = choice.get("delta")
        if isinstance(delta, dict) and any(
                v for k, v in delta.items() if k != "role"):
            return True
    return False


def remove_program_id(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Remove program_id from payload before forwarding to vLLM.
    
    vLLM doesn't recognize program_id, so we need to strip it.
    """
    payload = payload.copy()
    payload.pop("program_id", None)
    if "extra_body" in payload and isinstance(payload["extra_body"], dict):
        payload["extra_body"] = payload["extra_body"].copy()
        payload["extra_body"].pop("program_id", None)
        if not payload["extra_body"]:
            del payload["extra_body"]
    return payload


# Default interval for token progress updates during streaming
DEFAULT_TOKEN_PROGRESS_INTERVAL = 20


async def forward_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    payload: Dict[str, Any],
    *,
    on_usage: Callable[[Optional[int], Optional[int], Optional[int], Optional[int]], Awaitable[None]] | None = None,
    on_first_token: Callable[[], None] | None = None,
    on_token: Callable[[], None] | None = None,
    on_token_progress: Callable[[int], None] | None = None,
    token_progress_interval: int = DEFAULT_TOKEN_PROGRESS_INTERVAL,
    headers: Optional[Dict[str, str]] = None,
) -> StreamingResponse:
    """Forward a streaming request to vLLM and return a StreamingResponse.
    
    This function handles:
    - SSE (Server-Sent Events) parsing
    - Usage info extraction from the stream
    - Token timing callbacks (on_first_token, on_token)
    - Token progress updates at regular intervals (on_token_progress)
    - Calling on_usage when stream ends
    
    Args:
        client: httpx AsyncClient to use
        url: vLLM endpoint URL
        payload: Request payload (program_id will be removed)
        on_usage: Called with (total_tokens, prompt_tokens, completion_tokens, cached_tokens) when stream ends
        on_first_token: Called when first token is received
        on_token: Called for each token received
        on_token_progress: Called with cumulative token count at regular intervals
        token_progress_interval: How often to call on_token_progress (default: 20 tokens)
    
    Returns:
        FastAPI StreamingResponse that forwards the vLLM stream to client
    """
    # Remove program_id before forwarding
    payload = remove_program_id(payload)
    
    # Ask for usage in the stream: include_usage puts authoritative totals in
    # the final chunk (needed by on_usage); continuous_usage_stats puts
    # cumulative usage in EVERY chunk — the only per-token-accurate progress
    # signal when speculative/batched decoding packs several tokens into one
    # SSE event (needed by on_token_progress).
    #
    # include_usage is FORCED when on_usage is set: the router's capacity
    # accounting needs the engine's final totals, and a client opt-out must
    # not disable internal accounting (the program would stay tracked at the
    # char-ratio estimate forever). The client still gets the stream it asked
    # for — every usage the engine sends is stripped from the forwarded
    # bytes below: the usage-only final frame is dropped whole, and regular
    # frames have their "usage" property removed (rewritten JSON, deltas
    # untouched). continuous_usage_stats therefore stays defaulted on even
    # for opted-out clients — falling back to event counting there was NOT
    # safe capacity accounting: batched/speculative decoding under-counts
    # several-fold mid-stream, so a decoding opted-out stream looked small
    # enough to admit more work into KV it already occupied. An explicit
    # client continuous_usage_stats value still wins (some engines reject
    # the option; some clients want per-chunk usage themselves).
    suppress_usage_frames = False
    if on_usage is not None or on_token_progress is not None:
        stream_options = payload.get("stream_options")
        if stream_options is None:
            stream_options = {}
            payload["stream_options"] = stream_options
        if isinstance(stream_options, dict):
            if on_usage is not None:
                if stream_options.get("include_usage") is not True:
                    # OpenAI's default for include_usage is FALSE: an
                    # omitted option must behave exactly like an explicit
                    # false — the internally forced usage frames are
                    # stripped from the forwarded bytes either way. Only an
                    # explicit true opts the client in.
                    suppress_usage_frames = True
                stream_options["include_usage"] = True
            else:
                stream_options.setdefault("include_usage", True)
            if on_token_progress is not None:
                stream_options.setdefault("continuous_usage_stats", True)

    resp_cm = client.stream("POST", url, json=payload, headers=headers)
    resp = await resp_cm.__aenter__()
    headers = filtered_headers(resp.headers)
    status = resp.status_code
    media_type = resp.headers.get("content-type")

    # Usage extracted from the stream, shared with the finalizer. A mutable
    # box because the finalizer may run from the response lifecycle even
    # when the body iterator never started. Overwrite-latest: with
    # continuous_usage_stats every chunk carries cumulative usage and the
    # final chunk is authoritative; with plain include_usage only the final
    # chunk has usage at all — both end with the right totals.
    usage: Dict[str, Optional[int]] = {
        "total": None, "prompt": None, "completion": None, "cached": None}
    finalize_task: Optional[asyncio.Task] = None

    async def _do_finalize():
        # Upstream close in try/finally so on_usage runs even when closing
        # raises — otherwise the request leaks: the program stays REASONING
        # (immune to the idle lease while counted in-flight) and the
        # weight-sync drain poll never reaches zero.
        try:
            await resp_cm.__aexit__(None, None, None)
        finally:
            if on_usage is not None:
                await on_usage(usage["total"], usage["prompt"],
                               usage["completion"], usage["cached"])

    async def finalize():
        """Idempotent, cancellation-safe stream finalizer.

        Owned by the response lifecycle, not just the body iterator — a
        generator that is never started (the ASGI server fails while
        sending http.response.start) runs no finally at all, so the
        _FinalizingStreamingResponse below calls this again as a safety net.

        One retained task + shield: every caller awaits the SAME task, so a
        caller cancelled mid-close (an ASGI disconnect landing during an
        asynchronous aclose) neither cancels the close nor marks
        finalization done-but-unfinished — the other lifecycle path awaits
        the task to completion. A boolean flag set before the close await
        had exactly that hole.
        """
        nonlocal finalize_task
        if finalize_task is None:
            finalize_task = asyncio.create_task(_do_finalize())
        await asyncio.shield(finalize_task)

    async def iterator():
        buffer = b""
        first_token_seen = False
        # Progress: prefer the engine's cumulative completion_tokens
        # (continuous_usage_stats) — the only per-token-accurate signal when
        # speculative/batched decoding packs several tokens into one SSE
        # event. Fallback: count token-bearing events (a lower bound then).
        usage_completion: Optional[int] = None
        token_events = 0
        last_reported = 0
        try:
            async for chunk in resp.aiter_raw():
                buffer += chunk
                # With suppression on, forwarding switches from raw chunks
                # to reassembled frames (lines rejoined with the same
                # separator they were split on, so untouched frames are
                # byte-identical) so every usage the client declined can be
                # removed from the wire: the usage-only final frame is
                # dropped whole, and a regular frame carrying continuous
                # usage is re-serialized without its "usage" property,
                # deltas untouched.
                forward = bytearray() if suppress_usage_frames else None
                while True:
                    # SSE frames may be LF- or CRLF-terminated (both are
                    # valid per spec; vLLM emits LF). Take whichever
                    # delimiter occurs first so a CRLF stream is parsed —
                    # not buffered whole until EOF with its usage invisible
                    # to accounting (and unstripped for opted-out clients).
                    lf = buffer.find(b"\n\n")
                    crlf = buffer.find(b"\r\n\r\n")
                    if crlf != -1 and (lf == -1 or crlf < lf):
                        event, buffer = buffer[:crlf], buffer[crlf + 4:]
                        line_sep = b"\r\n"
                    elif lf != -1:
                        event, buffer = buffer[:lf], buffer[lf + 2:]
                        line_sep = b"\n"
                    else:
                        break
                    drop_event = False
                    out_lines = [] if forward is not None else None
                    for line in event.split(line_sep):
                        if not line.startswith(b"data:"):
                            if out_lines is not None:
                                out_lines.append(line)
                            continue
                        data = line[5:].strip()
                        if not data or data == b"[DONE]":
                            if out_lines is not None:
                                out_lines.append(line)
                            continue

                        try:
                            payload_obj = json.loads(data)
                        except Exception:
                            payload_obj = None

                        tt, pt, comp_t, ct = extract_usage_info(payload_obj)
                        if tt is not None:
                            usage["total"] = tt
                            usage["prompt"] = pt
                            usage["completion"] = comp_t
                            usage["cached"] = ct
                            if comp_t is not None:
                                usage_completion = max(usage_completion or 0, comp_t)

                        # Token timing callbacks fire only for chunks that
                        # carry output (an unparseable chunk is assumed to).
                        carries_tokens = (payload_obj is None
                                          or _delta_carries_tokens(payload_obj))
                        if carries_tokens:
                            token_events += 1
                            if not first_token_seen:
                                first_token_seen = True
                                if on_first_token is not None:
                                    on_first_token()
                            if on_token is not None:
                                on_token()

                        if (suppress_usage_frames
                                and isinstance(payload_obj, dict)
                                and "usage" in payload_obj):
                            if (not carries_tokens
                                    and payload_obj.get("usage") is not None
                                    and not payload_obj.get("choices")):
                                # The usage-only frame exists because the
                                # router forced include_usage over the
                                # client's explicit opt-out; drop it whole.
                                drop_event = True
                            else:
                                # Regular frame: remove the usage property
                                # the client declined, keep everything else.
                                stripped = {k: v for k, v in payload_obj.items()
                                            if k != "usage"}
                                line = b"data: " + json.dumps(
                                    stripped, ensure_ascii=False,
                                    separators=(",", ":")).encode("utf-8")

                        if out_lines is not None:
                            out_lines.append(line)

                        if on_token_progress is not None:
                            progress = (usage_completion
                                        if usage_completion is not None
                                        else token_events)
                            # Deltas only ever reported forward; the final
                            # on_usage totals are authoritative and replace
                            # (not add to) whatever progress reported.
                            if progress - last_reported >= token_progress_interval:
                                on_token_progress(progress - last_reported)
                                last_reported = progress
                    if forward is not None and not drop_event:
                        forward += line_sep.join(out_lines) + line_sep + line_sep
                if forward is None:
                    yield chunk
                elif forward:
                    yield bytes(forward)
            if suppress_usage_frames and buffer:
                # Trailing bytes with no frame terminator (normally empty).
                yield buffer
        finally:
            # Always finalize the step, even when the stream ends without usage
            # (client disconnect, backend error): total_tokens=None tells the
            # caller to fall back to its own estimate so the program still
            # leaves REASONING instead of holding full capacity weight forever.
            await finalize()

    return _FinalizingStreamingResponse(
        iterator(),
        finalize=finalize,
        status_code=status,
        headers=headers,
        media_type=media_type,
    )


class _FinalizingStreamingResponse(StreamingResponse):
    """StreamingResponse whose finalizer is owned by the response lifecycle.

    The body iterator's finally alone is not enough: if the ASGI server
    raises while sending http.response.start, the iterator is never
    started, and Python runs no finally in a generator whose body was never
    entered — the upstream stream and the usage callback would leak. The
    outer finally here calls the same idempotent finalizer, so it is a
    no-op on the normal path and the safety net on the never-started one.
    """

    def __init__(self, *args, finalize: Callable[[], Awaitable[None]], **kwargs):
        super().__init__(*args, **kwargs)
        self._finalize = finalize

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            try:
                await self._finalize()
            except Exception:
                # An upstream-close failure was already surfaced through the
                # iterator path (and on_usage has run regardless, inside the
                # finalizer's own finally); re-raising it from this finally
                # would mask the primary exception leaving the try block.
                logger.debug("stream finalizer raised in lifecycle safety net",
                             exc_info=True)


async def forward_non_streaming_request(
    client: httpx.AsyncClient,
    url: str,
    payload: Dict[str, Any],
    *,
    on_usage: Callable[[Optional[int], Optional[int], Optional[int], Optional[int]], Awaitable[None]] | None = None,
    headers: Optional[Dict[str, str]] = None,
) -> Response:
    """Forward a non-streaming request to vLLM and return a Response.
    
    Args:
        client: httpx AsyncClient to use
        url: vLLM endpoint URL
        payload: Request payload (program_id will be removed)
        on_usage: Called with (total_tokens, prompt_tokens, completion_tokens, cached_tokens) after response
    
    Returns:
        FastAPI Response with vLLM response content
    """
    # Remove program_id before forwarding
    payload = remove_program_id(payload)
    
    resp = await client.post(url, json=payload, headers=headers)
    
    # Extract usage info
    total_tokens: Optional[int] = None
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    cached_tokens: Optional[int] = None
    try:
        payload_obj = resp.json()
    except Exception:
        payload_obj = None
    tt, pt, comp_t, ct = extract_usage_info(payload_obj)
    if tt is not None:
        total_tokens = tt
        prompt_tokens = pt
        completion_tokens = comp_t
        cached_tokens = ct
    
    # Always finalize the step: error responses (4xx/5xx) carry no usage, and
    # total_tokens=None tells the caller to fall back to its own estimate so
    # the program still leaves REASONING.
    if on_usage is not None:
        await on_usage(total_tokens, prompt_tokens, completion_tokens, cached_tokens)
    
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        # resp.content is httpx-decoded: the upstream Content-Encoding must go
        headers=filtered_headers(resp.headers, content_decoded=True),
        media_type=resp.headers.get("content-type"),
    )


async def forward_get_request(client: httpx.AsyncClient, url: str) -> Response:
    """Forward a GET request to vLLM backend.

    Args:
        client: httpx AsyncClient to use
        url: Full URL to request

    Returns:
        FastAPI Response with vLLM response content
    """
    resp = await client.get(url)
    return Response(
        content=resp.content,
        status_code=resp.status_code,
        # resp.content is httpx-decoded: the upstream Content-Encoding must go
        headers=filtered_headers(resp.headers, content_decoded=True),
        media_type=resp.headers.get("content-type"),
    )
