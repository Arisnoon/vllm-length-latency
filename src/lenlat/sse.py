"""Server-sent-event parsing for OpenAI-compatible chat streams.

Pure functions (no I/O) so first-token detection can be unit-tested.

"First token" here means the first chunk whose `delta.content` is a NON-EMPTY
string. Role-only chunks, empty deltas, keep-alive comments and usage-only
chunks never count.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass
class StreamState:
    """Accumulates one streamed chat completion. Timestamps are caller-supplied
    monotonic seconds."""
    first_chunk_at: float | None = None      # any parsed data chunk (may be role-only)
    first_content_at: float | None = None    # first NON-EMPTY delta.content
    last_content_at: float | None = None
    done_at: float | None = None             # when `data: [DONE]` was seen
    n_chunks: int = 0
    n_content_chunks: int = 0
    text_parts: list[str] = field(default_factory=list)
    finish_reason: str | None = None
    usage: dict | None = None
    server_metrics: dict | None = None       # vLLM --enable-per-request-metrics payload
    saw_done: bool = False
    stream_error: str | None = None
    malformed_lines: int = 0

    @property
    def text(self) -> str:
        """The generated text so far: every non-empty `delta.content`, concatenated."""
        return "".join(self.text_parts)


def parse_sse_line(raw: bytes | str) -> tuple[str, object]:
    """Classify one SSE line.

    Returns (kind, payload) with kind in:
      "blank" | "comment" | "done" | "data" (payload = dict) | "other" | "malformed"
    """
    line = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    line = line.rstrip("\r\n")
    if not line.strip():
        return "blank", None
    if line.startswith(":"):
        return "comment", None
    if not line.startswith("data:"):
        return "other", line
    body = line[5:].strip()
    if body == "[DONE]":
        return "done", None
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return "malformed", body
    if not isinstance(obj, dict):
        return "malformed", body
    return "data", obj


def content_of(chunk: dict) -> str:
    """Non-empty generated text carried by a chunk, else ''."""
    choices = chunk.get("choices") or []
    if not choices:
        return ""
    delta = choices[0].get("delta") or {}
    c = delta.get("content")
    return c if isinstance(c, str) else ""


def feed(state: StreamState, raw: bytes | str, now: float) -> None:
    """Update `state` with one raw SSE line observed at monotonic time `now`."""
    kind, payload = parse_sse_line(raw)
    if kind in ("blank", "comment", "other"):
        return
    if kind == "malformed":
        state.malformed_lines += 1
        return
    if kind == "done":
        state.saw_done = True
        state.done_at = now
        return
    chunk: dict = payload  # type: ignore[assignment]
    if "error" in chunk and not chunk.get("choices"):
        state.stream_error = json.dumps(chunk["error"])[:2000]
        return
    state.n_chunks += 1
    if state.first_chunk_at is None:
        state.first_chunk_at = now
    text = content_of(chunk)
    if text:
        state.n_content_chunks += 1
        state.text_parts.append(text)
        if state.first_content_at is None:
            state.first_content_at = now
        state.last_content_at = now
    choices = chunk.get("choices") or []
    if choices and choices[0].get("finish_reason"):
        state.finish_reason = choices[0]["finish_reason"]
    if chunk.get("usage"):
        state.usage = chunk["usage"]
    if isinstance(chunk.get("metrics"), dict):
        state.server_metrics = chunk["metrics"]
