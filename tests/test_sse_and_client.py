"""Stream handling and timestamps: first *content* token, open-loop dispatch, failures."""
import asyncio
import json
import time

import pytest
from aiohttp import web

from lenlat import client as cl
from lenlat.sse import StreamState, content_of, feed, parse_sse_line


def _chunk(delta=None, finish=None, usage=None, choices=True):
    """One newline-terminated SSE `data:` line with a chat.completion.chunk; with
    `choices=False` it is a usage-only chunk."""
    d = {"id": "x", "object": "chat.completion.chunk"}
    d["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []
    if usage:
        d["usage"] = usage
    return "data: " + json.dumps(d) + "\n"


def test_parse_line_kinds():
    """parse_sse_line must classify blank, comment, [DONE], other, malformed and data
    lines correctly."""
    assert parse_sse_line(b"\n")[0] == "blank"
    assert parse_sse_line(b": keep-alive\n")[0] == "comment"
    assert parse_sse_line(b"data: [DONE]\n")[0] == "done"
    assert parse_sse_line(b"event: x\n")[0] == "other"
    assert parse_sse_line(b"data: {not json\n")[0] == "malformed"
    assert parse_sse_line(_chunk({"content": "a"}).encode())[0] == "data"


def test_role_only_and_empty_chunks_are_not_first_token():
    """Only the first non-empty content may count as the first token (not role-only
    chunks, empty or null content, or comments), and text, chunk counts, finish reason,
    usage and [DONE] must be recorded."""
    st = StreamState()
    feed(st, _chunk({"role": "assistant", "content": ""}), 1.0)   # role chunk, empty content
    feed(st, _chunk({"role": "assistant"}), 1.1)                   # role only
    feed(st, _chunk({"content": ""}), 1.2)                         # empty delta
    feed(st, _chunk({"content": None}), 1.3)
    feed(st, b": ping\n", 1.4)
    assert st.first_chunk_at == 1.0 and st.first_content_at is None
    feed(st, _chunk({"content": "Par"}), 2.0)
    feed(st, _chunk({"content": "is"}), 2.5)
    feed(st, _chunk({}, finish="stop"), 2.6)
    feed(st, _chunk(usage={"prompt_tokens": 10, "completion_tokens": 2}, choices=False), 2.7)
    feed(st, b"data: [DONE]\n", 2.8)
    assert st.first_content_at == 2.0 and st.last_content_at == 2.5 and st.done_at == 2.8
    assert st.text == "Paris" and st.n_content_chunks == 2
    assert st.finish_reason == "stop" and st.usage["completion_tokens"] == 2 and st.saw_done


def test_first_chunk_may_carry_content():
    """A first chunk that already carries content must set the first-token time."""
    st = StreamState()
    feed(st, _chunk({"role": "assistant", "content": "Yes"}), 3.0)
    assert st.first_content_at == 3.0


def test_content_of_handles_odd_shapes():
    """content_of must return '' for a chunk without choices, with a null delta or with
    non-string content."""
    assert content_of({}) == "" and content_of({"choices": []}) == ""
    assert content_of({"choices": [{"delta": None}]}) == ""
    assert content_of({"choices": [{"delta": {"content": 5}}]}) == ""


def test_stream_error_and_malformed_are_recorded():
    """An error chunk must be kept as stream_error and a malformed line counted, and
    neither may count as a first token."""
    st = StreamState()
    feed(st, 'data: {"error": {"message": "boom"}}\n', 1.0)
    feed(st, "data: {broken\n", 1.1)
    assert st.stream_error and "boom" in st.stream_error
    assert st.malformed_lines == 1 and st.first_content_at is None


# ---- end-to-end against a local fake OpenAI server -------------------------------

async def _fake_server(behaviour):
    """behaviour(dataset tag in body) -> (first_token_delay, n_tokens, mode)"""
    seen = []

    async def handler(request: web.Request):
        """Record the request's tag and arrival time, then reply as `behaviour` says: HTTP 500,
        or a role chunk, the delay and n tokens, ending normally or (mode 'no_done') cut off."""
        body = await request.json()
        tag = body["messages"][0]["content"]
        seen.append((tag, time.monotonic()))
        delay, n_tok, mode = behaviour(tag)
        if mode == "http500":
            return web.Response(status=500, text="nope")
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(_chunk({"role": "assistant", "content": ""}).encode())  # role chunk first
        await asyncio.sleep(delay)
        for i in range(n_tok):
            await resp.write(_chunk({"content": f"t{i} "}).encode())
            await asyncio.sleep(0.01)
        if mode == "no_done":
            return resp
        await resp.write(_chunk({}, finish="stop").encode())
        await resp.write(_chunk(usage={"prompt_tokens": 7, "completion_tokens": n_tok},
                                choices=False).encode())
        await resp.write(b"data: [DONE]\n\n")
        return resp

    app = web.Application()
    app.router.add_post("/v1/chat/completions", handler)
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}", seen


def _rows(sched):
    """Probe trace rows for (dataset_id, scheduled_at) pairs, as the replay client expects."""
    return [{"occ_id": f"o{i}", "dataset_id": did, "role": "probe", "group": "short",
             "phase": "baseline", "slot_kind": "probe", "slot_index": i, "scheduled_at": t,
             "n_prompt_tokens": 7, "prompt_sha256": "h", "is_terminal_long": False}
            for i, (did, t) in enumerate(sched)]


def _bodies(ids):
    """Pre-encoded request bodies whose user message is the id itself, so the fake server
    can read its tag from the request."""
    gen = {"max_tokens": 8, "temperature": 0.0, "seed": 0}
    return {i: cl.make_body("m", [{"role": "user", "content": i}], gen) for i in ids}


async def test_open_loop_dispatch_is_not_blocked_by_slow_requests():
    """Requests must leave on schedule while a slow earlier one is still open, TTFT must run
    to the first non-empty content, and schedule- and request-relative times must differ
    by exactly the dispatch lag."""
    # "slow" takes 0.6 s to its first token; later requests must still leave on schedule.
    runner, url, seen = await _fake_server(lambda tag: (0.6 if tag == "slow" else 0.05, 3, "ok"))
    try:
        rows = _rows([("slow", 0.0), ("fast", 0.10), ("fast", 0.20), ("fast", 0.30)])
        recs, meta = await cl.replay(base_url=url, rows=rows, bodies=_bodies(["slow", "fast"]),
                                     timeout_s=5, lead_s=0.2)
    finally:
        await runner.cleanup()
    assert len(recs) == 4 and all(r["ok"] for r in recs)
    assert max(abs(r["dispatch_lag"]) for r in recs) < 0.05        # fired on schedule
    assert meta["peak_client_in_flight"] >= 2                       # overlap => open loop
    slow, fast = recs[0], recs[1]
    assert slow["ttft_req"] >= 0.6 and fast["ttft_req"] < 0.4
    # first token is the first NON-EMPTY content, later than the role-only chunk
    assert slow["first_chunk_at"] < slow["first_content_at"]
    for r in recs:
        assert r["ttft_sched"] == pytest.approx(r["ttft_req"] + r["dispatch_lag"], abs=1e-9)
        assert r["e2e_sched"] == pytest.approx(r["e2e_req"] + r["dispatch_lag"], abs=1e-9)
        assert r["e2e_req"] >= r["ttft_req"]
        assert r["usage_completion_tokens"] == 3 and r["finish_reason"] == "stop"
        assert r["response_text"] == "t0 t1 t2 " and r["attempts"] == 1


async def test_failures_and_timeouts_are_recorded_not_retried():
    """HTTP errors, timeouts and streams without [DONE] must be recorded as failures with
    their error (latencies null where undefined), and each request must be sent once."""
    def beh(tag):
        """Per tag: 'err' is HTTP 500, 'hang' takes 3 s to its first token (past the 0.5 s
        timeout), 'cut' ends without [DONE], 'ok' is normal."""
        return {"err": (0, 0, "http500"), "hang": (3, 1, "ok"),
                "cut": (0.01, 2, "no_done"), "ok": (0.01, 1, "ok")}[tag]
    runner, url, seen = await _fake_server(beh)
    try:
        rows = _rows([("err", 0.0), ("hang", 0.05), ("cut", 0.10), ("ok", 0.15)])
        recs, _ = await cl.replay(base_url=url, rows=rows,
                                  bodies=_bodies(["err", "hang", "cut", "ok"]),
                                  timeout_s=0.5, lead_s=0.2)
    finally:
        await runner.cleanup()
    by = {r["dataset_id"]: r for r in recs}
    assert by["err"]["http_status"] == 500 and by["err"]["error"].startswith("http_500")
    assert by["hang"]["error"] == "client_timeout" and by["hang"]["ttft_sched"] is None
    assert by["cut"]["error"] == "stream_ended_without_done" and by["cut"]["e2e_sched"] is None
    assert by["cut"]["ttft_sched"] is not None            # it did produce a first token
    assert by["ok"]["ok"] and by["ok"]["error"] is None
    assert not by["err"]["ok"] and not by["hang"]["ok"] and not by["cut"]["ok"]
    # exactly one HTTP request per scheduled request: no hidden retries
    assert sorted(t for t, _ in seen) == ["cut", "err", "hang", "ok"]


async def test_busy_poll_mode_dispatches_on_time_and_records_itself():
    """With busy polling every request must leave within 10 ms of schedule, and the replay
    meta must record busy_poll and its loop iterations."""
    runner, url, seen = await _fake_server(lambda tag: (0.02, 2, "ok"))
    try:
        rows = _rows([("a", 0.0), ("a", 0.4), ("a", 0.9), ("a", 1.3)])
        recs, meta = await cl.replay(base_url=url, rows=rows, bodies=_bodies(["a"]), timeout_s=5,
                                     lead_s=0.2, busy_poll=True)
    finally:
        await runner.cleanup()
    assert all(r["ok"] for r in recs) and len(recs) == 4
    assert max(r["dispatch_lag"] for r in recs) < 0.01
    assert meta["busy_poll"] is True and meta["busy_poll_iterations"] > 1000
