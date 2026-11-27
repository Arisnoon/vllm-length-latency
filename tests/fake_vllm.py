#!/usr/bin/env python3
"""A FAKE OpenAI/vLLM-shaped server used ONLY to test the harness end to end.

It is a deterministic single-queue FCFS simulator: one "GPU" loop serves requests
in arrival order, prefilling `budget` tokens per step, then streams a few tokens.
It exposes just enough of the vLLM surface for the client, runner and telemetry:
/health, /metrics, /tokenize, /v1/chat/completions (stream and non-stream).

Nothing produced with this server is an experimental result. The integration test
writes its output into pytest's temporary directory, never into runs/ or results/.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import time

from aiohttp import web


class FakeEngine:
    """Simulated engine: serves one request at a time in arrival order and keeps the
    counters /metrics reports."""
    def __init__(self, tokens_by_prompt: dict[str, int], sec_per_token: float, budget: int,
                 out_tokens: int, decode_s: float):
        """Store the timing parameters and zero the queue state and counters.

        `tokens_by_prompt` maps the SHA-256 of a prompt text to its token count. Prefill
        costs `sec_per_token` per token, in chunks of at most `budget` tokens; each request
        then streams `out_tokens` tokens, `decode_s` apart.
        """
        self.tokens_by_prompt = tokens_by_prompt
        self.sec_per_token = sec_per_token
        self.budget = budget
        self.out_tokens = out_tokens
        self.decode_s = decode_s
        self.queue: asyncio.Queue = asyncio.Queue()
        self.waiting = 0
        self.running = 0
        self.kv_tokens = 0
        self.queue_sum = self.queue_count = 0.0
        self.prefill_sum = self.prefill_count = 0.0
        self.prompt_tokens_total = self.generation_tokens_total = 0.0

    def n_tokens(self, payload: dict) -> int:
        """Prompt tokens of a chat request: the known count for the SHA-256 of the last
        message's text, else len(text) // 4 (at least 1)."""
        text = payload["messages"][-1]["content"]
        h = hashlib.sha256(text.encode("utf-8")).hexdigest()
        return self.tokens_by_prompt.get(h, max(1, len(text) // 4))

    async def submit(self, n_prompt: int) -> asyncio.Queue:
        """Queue a request of `n_prompt` tokens; returns the queue on which its output tokens,
        a timing dict and a final None will arrive."""
        out: asyncio.Queue = asyncio.Queue()
        self.waiting += 1
        await self.queue.put((n_prompt, out, time.monotonic()))
        return out

    async def loop(self) -> None:
        """Serve queued requests forever, one at a time in arrival order: sleep through the
        chunked prefill, emit the output tokens, then the per-request timings and None."""
        while True:
            n_prompt, out, t_arr = await self.queue.get()
            self.waiting -= 1
            self.running += 1
            t_sched = time.monotonic()
            self.queue_sum += t_sched - t_arr
            self.queue_count += 1
            done = 0
            while done < n_prompt:                      # chunked prefill, FCFS, no interleaving
                chunk = min(self.budget, n_prompt - done)
                await asyncio.sleep(chunk * self.sec_per_token)
                done += chunk
                self.kv_tokens = done
            self.prefill_sum += time.monotonic() - t_sched
            self.prefill_count += 1
            self.prompt_tokens_total += n_prompt
            t_first = None
            for i in range(self.out_tokens):
                await asyncio.sleep(self.decode_s)
                t_first = t_first or time.monotonic()
                await out.put(f"tok{i} ")
                self.generation_tokens_total += 1
            await out.put({"queue_time_ms": 1e3 * (t_sched - t_arr),
                           "time_to_first_token_ms": 1e3 * (t_first - t_sched),
                           "generation_time_ms": 1e3 * (time.monotonic() - t_first)})
            await out.put(None)
            self.kv_tokens = 0
            self.running -= 1

    def metrics(self) -> str:
        """Current gauges and counters as Prometheus text, with vLLM's metric names and labels."""
        lab = '{engine="0",model_name="fake"}'
        rows = {
            "vllm:num_requests_running": self.running, "vllm:num_requests_waiting": self.waiting,
            "vllm:kv_cache_usage_perc": min(1.0, self.kv_tokens / 200000.0),
            "vllm:num_preemptions_total": 0.0,
            "vllm:prompt_tokens_total": self.prompt_tokens_total,
            "vllm:generation_tokens_total": self.generation_tokens_total,
            "vllm:request_queue_time_seconds_sum": self.queue_sum,
            "vllm:request_queue_time_seconds_count": self.queue_count,
            "vllm:request_prefill_time_seconds_sum": self.prefill_sum,
            "vllm:request_prefill_time_seconds_count": self.prefill_count,
        }
        return "".join(f"{k}{lab} {float(v)}\n" for k, v in rows.items())


def chunk(delta: dict | None = None, finish=None, usage=None, choices=True, metrics=None) -> bytes:
    """One SSE event (`data: ...` and a blank line) holding a chat.completion.chunk; with
    `choices=False` it has no choices (usage-only), and `metrics` adds vLLM's
    per-request timings."""
    d: dict = {"id": "fake", "object": "chat.completion.chunk", "model": "fake"}
    d["choices"] = [{"index": 0, "delta": delta or {}, "finish_reason": finish}] if choices else []
    if usage is not None:
        d["usage"] = usage
    if metrics is not None:
        d["metrics"] = metrics
    return ("data: " + json.dumps(d) + "\n\n").encode()


def make_app(engine: FakeEngine) -> web.Application:
    """aiohttp app serving /health, /metrics, /tokenize and /v1/chat/completions from
    `engine`; the engine loop runs from app startup until cleanup."""
    async def health(_):
        """GET /health: always 'ok'."""
        return web.Response(text="ok")

    async def metrics(_):
        """GET /metrics: the engine's Prometheus text."""
        return web.Response(text=engine.metrics())

    async def tokenize(request: web.Request):
        """POST /tokenize: token count, dummy ids 0..n-1 and a fixed max_model_len (20480)."""
        payload = await request.json()
        n = engine.n_tokens(payload)
        return web.json_response({"count": n, "max_model_len": 20480, "tokens": list(range(n))})

    async def chat(request: web.Request):
        """POST /v1/chat/completions: one JSON completion without `stream`; with it, an SSE
        stream of a role-only chunk, one chunk per token, a finish chunk, a usage chunk
        carrying the per-request metrics, and `data: [DONE]`."""
        payload = await request.json()
        n_prompt = engine.n_tokens(payload)
        out = await engine.submit(n_prompt)
        usage = {"prompt_tokens": n_prompt, "completion_tokens": engine.out_tokens,
                 "total_tokens": n_prompt + engine.out_tokens}
        metrics = None
        if not payload.get("stream"):
            parts = []
            while (tok := await out.get()) is not None:
                if isinstance(tok, str):
                    parts.append(tok)
            return web.json_response({"choices": [{"index": 0, "finish_reason": "stop",
                                                   "message": {"role": "assistant", "content": "".join(parts)}}],
                                      "usage": usage})
        resp = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await resp.prepare(request)
        await resp.write(chunk({"role": "assistant", "content": ""}))   # role-only chunk first
        while (tok := await out.get()) is not None:
            if isinstance(tok, dict):
                metrics = tok
            else:
                await resp.write(chunk({"content": tok}))
        await resp.write(chunk({}, finish="stop"))
        await resp.write(chunk(usage=usage, choices=False, metrics=metrics))
        await resp.write(b"data: [DONE]\n\n")
        return resp

    async def start(app):
        """Startup hook: run the engine loop as a background task."""
        app["loop_task"] = asyncio.create_task(engine.loop())

    async def stop(app):
        """Cleanup hook: cancel the engine loop task."""
        app["loop_task"].cancel()

    app = web.Application(client_max_size=64 * 2**20)
    app.add_routes([web.get("/health", health), web.get("/metrics", metrics),
                    web.post("/tokenize", tokenize), web.post("/v1/chat/completions", chat)])
    app.on_startup.append(start)
    app.on_cleanup.append(stop)
    return app


def main() -> int:
    """Command-line entry point: read token counts from --manifest (prompt_sha256 ->
    n_prompt_tokens) and serve on 127.0.0.1:--port until stopped."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--manifest", default=None, help="jsonl with prompt_sha256 + n_prompt_tokens")
    ap.add_argument("--sec-per-token", type=float, default=2e-6)
    ap.add_argument("--budget", type=int, default=2048)
    ap.add_argument("--out-tokens", type=int, default=3)
    ap.add_argument("--decode-s", type=float, default=0.002)
    a = ap.parse_args()
    tokens = {}
    if a.manifest:
        with open(a.manifest, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                tokens[r["prompt_sha256"]] = r["n_prompt_tokens"]
    engine = FakeEngine(tokens, a.sec_per_token, a.budget, a.out_tokens, a.decode_s)
    web.run_app(make_app(engine), host="127.0.0.1", port=a.port, print=None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
