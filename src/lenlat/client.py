"""Open-loop trace replay client (async, streaming, no retries).

Clock: every timestamp is `time.monotonic()` (CLOCK_MONOTONIC on Linux, which is
system-wide, so values are comparable with the telemetry process on this host).
`t0` is the monotonic instant of schedule time 0. We also store one wall-clock
reading for humans; it is never subtracted from a monotonic value.

Open loop: each request is fired by a timer at `t0 + scheduled_at`, regardless of
whether earlier requests have finished. There is NO semaphore and the connector
has no connection limit, so the client cannot silently turn the workload into a
closed loop. `dispatch_lag = actual_dispatch - scheduled` is logged per request
and is the only client-side queueing that exists.

Busy polling (protocol v2): with `busy_poll=True` the event loop never sleeps in
epoll while a replay is running (a task that only yields keeps it spinning, one CPU
core at 100 %). On this WSL2 machine a sleeping loop was woken up to ~20 ms late after
idle stretches, which delayed dispatches (and would equally delay the timestamps of
arriving chunks). Spinning removes that wake-up latency from both.

Latency definitions (seconds):
    ttft_req   = first_content_at - dispatch_at     (request-relative)
    ttft_sched = first_content_at - scheduled_abs   (schedule-relative, primary)
    e2e_req    = done_at - dispatch_at
    e2e_sched  = done_at - scheduled_abs
`done_at` is the arrival of `data: [DONE]`. A request that errors or times out has
null E2E latencies and is a deadline miss. Its TTFT stays finite if content had
already arrived, and is null only when no content arrived. Null counts as +inf in
percentiles.

Server-side per-request timings (vLLM `--enable-per-request-metrics`, read from the
final usage chunk; definitions from vllm 0.34.0 `entrypoints/generate/base/serving.py`
and `v1/metrics/stats.py`, all on the engine-core clock):
    server_queue_s   = first SCHEDULED event - QUEUED event  (waiting for admission)
    server_prefill_s = first output token   - first SCHEDULED (vLLM calls it
                       `time_to_first_token_ms`; it EXCLUDES queueing and the API server)
    server_decode_s  = last output token    - first output token
These are durations reported by the server. They are stored as-is and only ever
compared with client DURATIONS, never subtracted from client timestamps.
"""
from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path

import aiohttp

from .sse import StreamState, feed


def make_body(model: str, messages: list[dict], gen: dict) -> bytes:
    """Request body, pre-encoded once so JSON encoding never sits in the timed path."""
    payload = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": int(gen["max_tokens"]),
        "temperature": float(gen["temperature"]),
        "top_p": float(gen.get("top_p", 1.0)),
        "seed": int(gen["seed"]),
        "n": 1,
    }
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def _server_timings(m: dict | None) -> dict:
    """Server-reported durations in seconds (None when the server did not send them)."""
    def sec(key):
        """Milliseconds field `key` of the payload in seconds, or None if it is absent."""
        v = (m or {}).get(key)
        return None if v is None else float(v) / 1000.0
    # vLLM 0.34 names: queue_time_ms = first scheduled - queued; time_to_first_token_ms =
    # first output token - first scheduled (stored as server_prefill_s: "first scheduled ->
    # first token", which includes steps shared with other requests' chunks);
    # generation_time_ms = last - first output token; mean_itl_ms needs >= 2 output tokens.
    return {"server_queue_s": sec("queue_time_ms"), "server_prefill_s": sec("time_to_first_token_ms"),
            "server_decode_s": sec("generation_time_ms"), "server_mean_itl_s": sec("mean_itl_ms")}


async def _one(session: aiohttp.ClientSession, url: str, row: dict, body: bytes,
               t0: float, timeout_s: float) -> dict:
    """Send one streaming request now, read it to the end and return its flat record.

    Called when the request is due; it never waits for its planned time itself. The
    record copies the trace fields of `row` and adds client timestamps in seconds relative
    to `t0` (monotonic schedule time 0), the latencies defined in the module docstring,
    usage counts, the response text and the server-reported durations. `timeout_s` bounds
    the whole exchange, streaming included. Errors and timeouts are recorded in `error`
    and never retried; a cancellation propagates and no record is returned. TTFT is None
    only when no content chunk arrived; E2E is None whenever the request did not complete
    normally.
    """
    scheduled_abs = t0 + row["scheduled_at"]
    st = StreamState()
    rec: dict = {k: row[k] for k in ("occ_id", "dataset_id", "role", "group", "phase",
                                     "slot_kind", "slot_index", "scheduled_at",
                                     "n_prompt_tokens", "prompt_sha256", "is_terminal_long")}
    rec.update(http_status=None, error=None, attempts=1, resp_headers_at=None)
    dispatch_at = time.monotonic()   # actual dispatch: request-relative latencies start here
    try:
        async with asyncio.timeout(timeout_s):
            async with session.post(url, data=body,
                                    headers={"Content-Type": "application/json"}) as resp:
                rec["http_status"] = resp.status
                rec["resp_headers_at"] = time.monotonic() - t0
                if resp.status != 200:
                    rec["error"] = f"http_{resp.status}: " + (await resp.text())[:1000]
                else:
                    # the body is iterated line by line; each SSE line is stamped on arrival
                    async for raw in resp.content:
                        feed(st, raw, time.monotonic())
                    if st.stream_error:
                        rec["error"] = "stream_error: " + st.stream_error
                    elif not st.saw_done:
                        rec["error"] = "stream_ended_without_done"
    except TimeoutError:
        rec["error"] = "client_timeout"
    except asyncio.CancelledError:
        rec["error"] = "cancelled"
        raise
    except Exception as e:  # connection errors etc. — recorded, never retried
        rec["error"] = f"{type(e).__name__}: {e}"[:1000]
    finally:
        end_at = time.monotonic()
        rel = lambda x: None if x is None else x - t0  # noqa: E731
        ok = rec["error"] is None
        rec.update(
            scheduled_abs_mono=scheduled_abs,
            dispatch_at=dispatch_at - t0,
            dispatch_lag=dispatch_at - scheduled_abs,
            first_chunk_at=rel(st.first_chunk_at),
            first_content_at=rel(st.first_content_at),
            last_content_at=rel(st.last_content_at),
            done_at=rel(st.done_at),
            client_end_at=end_at - t0,
            ttft_req=None if st.first_content_at is None else st.first_content_at - dispatch_at,
            ttft_sched=None if st.first_content_at is None else st.first_content_at - scheduled_abs,
            e2e_req=None if not (ok and st.done_at) else st.done_at - dispatch_at,
            e2e_sched=None if not (ok and st.done_at) else st.done_at - scheduled_abs,
            n_chunks=st.n_chunks, n_content_chunks=st.n_content_chunks,
            malformed_lines=st.malformed_lines,
            finish_reason=st.finish_reason,
            usage_prompt_tokens=(st.usage or {}).get("prompt_tokens"),
            usage_completion_tokens=(st.usage or {}).get("completion_tokens"),
            # partial text is kept when some content arrived before an error
            response_text=st.text if st.n_content_chunks or ok else None,
            ok=ok,
            **_server_timings(st.server_metrics),
        )
    return rec


async def _keep_awake(stop: asyncio.Event) -> int:
    """Yield to the loop forever so it never blocks in the selector (see module doc)."""
    n = 0
    while not stop.is_set():
        await asyncio.sleep(0)
        n += 1
    return n


async def replay(*, base_url: str, rows: list[dict], bodies: dict[str, bytes],
                 timeout_s: float, lead_s: float = 2.0, busy_poll: bool = False,
                 on_t0=None) -> tuple[list[dict], dict]:
    """Replay a trace open-loop. Returns (per-request records in schedule order, timing meta).

    `bodies` maps dataset_id -> pre-encoded request body.
    `busy_poll` keeps the event loop spinning for the whole replay (module doc).
    `on_t0(t0_mono, t0_wall)` is called once the origin is fixed (before any dispatch).
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    loop = asyncio.get_running_loop()
    # limit=0: no connection-pool limit, which would otherwise queue requests on the client
    connector = aiohttp.TCPConnector(limit=0, limit_per_host=0, ttl_dns_cache=3600)
    # no aiohttp total timeout: the per-request deadline is asyncio.timeout() in _one
    timeout = aiohttp.ClientTimeout(total=None, sock_connect=30)
    in_flight = 0
    peak_in_flight = 0
    results: list[dict | None] = [None] * len(rows)
    tasks: list[asyncio.Task] = []
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        # schedule time 0 lies lead_s ahead, so every timer is armed before the first is due
        t0 = time.monotonic() + lead_s
        t0_wall = time.time() + lead_s
        if on_t0 is not None:
            on_t0(t0, t0_wall)

        async def runner(i: int, row: dict) -> None:
            """Task body of one request: count it in flight, run `_one`, store the record.

            The record goes to `results[i]`, so the output keeps the order of `rows`.
            """
            nonlocal in_flight, peak_in_flight
            in_flight += 1
            peak_in_flight = max(peak_in_flight, in_flight)
            at_dispatch = in_flight  # requests open on the client, including this one
            try:
                rec = await _one(session, url, row, bodies[row["dataset_id"]], t0, timeout_s)
                rec["client_in_flight_at_dispatch"] = at_dispatch
                results[i] = rec
            finally:
                in_flight -= 1

        def fire(i: int, row: dict) -> None:
            """Timer callback at the planned send time: start the request as its own task."""
            tasks.append(loop.create_task(runner(i, row)))

        # loop.time() is time.monotonic() for the default event loop.
        assert abs(loop.time() - time.monotonic()) < 0.05
        stop = asyncio.Event()
        # Busy poll (module docstring): a task that only yields keeps the loop out of the
        # selector, so neither timers nor chunk timestamps suffer a late wake-up.
        spinner = loop.create_task(_keep_awake(stop)) if busy_poll else None
        try:
            # Open loop: every timer is armed up front on the loop's monotonic clock, so no
            # dispatch ever waits for an earlier request.
            handles = [loop.call_at(t0 + row["scheduled_at"], fire, i, row)
                       for i, row in enumerate(rows)]
            last_sched = max(r["scheduled_at"] for r in rows)
            # sleep until just past the last planned send, then check that every timer fired
            await asyncio.sleep(max(0.0, t0 + last_sched - time.monotonic()) + 0.05)
            assert len(tasks) == len(handles), "not every scheduled request was dispatched"
            await asyncio.gather(*tasks)  # drain: wait for every request to finish or time out
            t_drained = time.monotonic()
        finally:
            stop.set()
            spins = await spinner if spinner is not None else 0
    meta = {
        "t0_mono": t0, "t0_wall": t0_wall, "lead_s": lead_s,
        "last_scheduled_at": last_sched,
        "drained_at": t_drained - t0,
        "peak_client_in_flight": peak_in_flight,
        "request_timeout_s": timeout_s,
        "busy_poll": bool(busy_poll), "busy_poll_iterations": int(spins),
    }
    # A row has no record only if its task was cancelled; runner.execute_run flags the
    # count mismatch as a protocol violation.
    return [r for r in results if r is not None], meta


def write_records(path: Path, records: list[dict]) -> None:
    """Write per-request records as JSON lines in the given order, creating parent
    directories; an existing file is overwritten."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
