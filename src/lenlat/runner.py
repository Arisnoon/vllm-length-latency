"""Execute one timed run: warm-up -> telemetry on -> open-loop replay -> drain -> score.

Ground-truth answers are read from the data manifest ONLY in `score_records`,
after every request has finished. They never reach the prompt or the client.
"""
from __future__ import annotations

import asyncio
import gc
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from . import client as cl
from . import data as dt
from . import evaluator as ev
from . import server as sv

ROOT = Path(__file__).resolve().parents[2]


class PromptStore:
    """Renders request bodies from the raw dataset and checks them against the manifest."""

    def __init__(self, cfg: dict, manifest_rows: list[dict]):
        """Index the manifest by dataset id and load the task's prompt template and raw
        examples (keyed by their LongBench `_id`, which is the dataset id)."""
        self.cfg = cfg
        self.manifest = {r["dataset_id"]: r for r in manifest_rows}
        self.template = dt.load_prompt_template(cfg["task"])
        self.examples = {ex["_id"]: ex for ex in dt.load_examples(cfg["task"])}
        self._bodies: dict[str, bytes] = {}

    def messages(self, dataset_id: str) -> list[dict]:
        """Chat messages for one dataset id, rendered from the raw example.

        Raises AssertionError if the rendered prompt or the raw text no longer hashes to
        the value recorded in the manifest.
        """
        ex = self.examples[dataset_id]
        prompt = dt.render_user_prompt(self.template, ex)
        m = self.manifest[dataset_id]
        assert dt.sha256_text(prompt) == m["prompt_sha256"], f"prompt hash drift for {dataset_id}"
        assert dt.raw_text_hash(ex) == m["raw_text_sha256"], f"raw text drift for {dataset_id}"
        return dt.build_messages(prompt)

    def body(self, dataset_id: str) -> bytes:
        """Pre-encoded request body (served model, messages, generation settings) for one
        dataset id, built once and cached."""
        if dataset_id not in self._bodies:
            self._bodies[dataset_id] = cl.make_body(
                self.cfg["model"]["served_name"], self.messages(dataset_id), self.cfg["generation"])
        return self._bodies[dataset_id]

    def bodies_for(self, rows: list[dict]) -> dict[str, bytes]:
        """Bodies for every distinct dataset id in `rows`, keyed by dataset id."""
        return {did: self.body(did) for did in {r["dataset_id"] for r in rows}}


def score_records(records: list[dict], manifest: dict[str, dict]) -> None:
    """Attach parsed answer / EM / F1 in place (post-hoc; uses references)."""
    for r in records:
        refs = manifest[r["dataset_id"]]["answers"]
        # a response is only scorable if the stream completed normally
        text = r["response_text"] if r["ok"] else None
        r.update(ev.score_response(text, refs))


def blocking_chat(base_url: str, body: bytes, timeout: float = 300.0) -> dict:
    """Non-streaming request used for warm-up only (never part of timed results)."""
    payload = json.loads(body)
    payload["stream"] = False
    payload.pop("stream_options", None)
    t = time.monotonic()
    out = sv.http_json(base_url + "/v1/chat/completions", payload, timeout=timeout)
    return {"elapsed_s": time.monotonic() - t,
            "prompt_tokens": out["usage"]["prompt_tokens"],
            "completion_tokens": out["usage"]["completion_tokens"],
            "finish_reason": out["choices"][0]["finish_reason"]}


def warmup(base_url: str, store: PromptStore, ids: list[str]) -> list[dict]:
    """Send untimed, non-streaming warm-up requests one after another.

    Returns one dict per id (elapsed seconds, token counts, finish reason, dataset id).
    Nothing here enters the timed results.
    """
    out = []
    for did in ids:
        r = blocking_chat(base_url, store.body(did))
        r["dataset_id"] = did
        out.append(r)
    return out


class Telemetry:
    """Context manager that runs the telemetry side-car (`python -m lenlat.telemetry`)
    as a separate process for the duration of a `with` block."""

    def __init__(self, base_url: str, out: Path, interval: float):
        """Build the side-car command (sampling `base_url`/metrics every `interval` seconds
        into `out`); nothing is started yet."""
        self.cmd = [sys.executable, "-m", "lenlat.telemetry", "--metrics-url",
                    base_url + "/metrics", "--out", str(out), "--interval", str(interval)]
        self.proc: subprocess.Popen | None = None

    def __enter__(self):
        """Start the side-car in its own session with src/ on PYTHONPATH, then wait 1 s so
        that sampling is already running when the block starts."""
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
        self.proc = subprocess.Popen(self.cmd, cwd=str(ROOT), env=env, start_new_session=True)
        time.sleep(1.0)
        return self

    def __exit__(self, *exc):
        """Stop the side-car: SIGTERM, up to 10 s to exit, then SIGKILL. Exceptions from
        the block are not suppressed."""
        if self.proc and self.proc.poll() is None:
            self.proc.send_signal(signal.SIGTERM)
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        return False


def dispatch_stats(records: list[dict]) -> dict:
    """Dispatch lag of a run (actual minus planned send, seconds): n, max, p99, p50, min.

    The percentiles are numpy's interpolated ones (rule 13 is checked on max and p99),
    not the nearest-rank rule used for latencies. Raises ValueError for no records.
    """
    lag = np.array([r["dispatch_lag"] for r in records], dtype=float)
    return {"n": int(len(lag)), "max_s": float(lag.max()), "p99_s": float(np.percentile(lag, 99)),
            "p50_s": float(np.percentile(lag, 50)), "min_s": float(lag.min())}


def execute_run(*, cfg: dict, base_url: str, trace: dict, store: PromptStore, out_dir: Path,
                run_meta: dict, warmup_ids: list[str], limits: dict) -> dict:
    """Run one trace and return the status dict.

    Writes into `out_dir`: requests.jsonl, telemetry.jsonl, warmup.jsonl, meta.json,
    status.json, and the /metrics snapshots metrics_before.prom and metrics_after.prom.

    `limits`: request_timeout_s, dispatch_lag_max_s, dispatch_lag_p99_s, telemetry_interval_s
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)   # never writes into an existing run directory
    rows = trace["rows"]
    bodies = store.bodies_for(rows)
    status = {"status": "started", "violations": [], "started_wall": time.time()}
    (out_dir / "status.json").write_text(json.dumps(status, indent=2))

    poll_s = float(limits.get("idle_poll_s", 1.0))
    pre_idle = sv.wait_idle(base_url, poll_s=poll_s)
    wu = warmup(base_url, store, warmup_ids)
    dt.write_jsonl(out_dir / "warmup.jsonl", wu)
    idle_before = sv.wait_idle(base_url, poll_s=poll_s)
    # raw Prometheus snapshot of the idle server (and again after the drain, below)
    (out_dir / "metrics_before.prom").write_text(sv.http_text(base_url + "/metrics"))

    with Telemetry(base_url, out_dir / "telemetry.jsonl", limits["telemetry_interval_s"]):
        # No garbage-collector pauses in the timed replay: collect now, move the survivors
        # to the permanent generation, and switch automatic collection off until it returns.
        gc.collect()
        gc.freeze()
        gc.disable()
        try:
            records, timing = asyncio.run(cl.replay(
                base_url=base_url, rows=rows, bodies=bodies,
                timeout_s=limits["request_timeout_s"], lead_s=3.0,
                busy_poll=bool(cfg.get("client", {}).get("busy_poll", False))))
        finally:
            gc.enable()
            gc.unfreeze()
        t_idle = time.monotonic()
        idle_after = sv.wait_idle(base_url, poll_s=poll_s)
        timing["server_idle_confirmed_at"] = time.monotonic() - timing["t0_mono"]
        timing["server_idle_wait_s"] = time.monotonic() - t_idle
        time.sleep(1.0)   # one more second of telemetry on the idle engine
    (out_dir / "metrics_after.prom").write_text(sv.http_text(base_url + "/metrics"))

    score_records(records, store.manifest)
    cl.write_records(out_dir / "requests.jsonl", records)

    # ---- protocol checks (never silently "fixed") ----
    ds = dispatch_stats(records)
    if ds["max_s"] > limits["dispatch_lag_max_s"]:
        status["violations"].append(f"dispatch_lag max {ds['max_s']:.4f}s > {limits['dispatch_lag_max_s']}")
    if ds["p99_s"] > limits["dispatch_lag_p99_s"]:
        status["violations"].append(f"dispatch_lag p99 {ds['p99_s']:.4f}s > {limits['dispatch_lag_p99_s']}")
    if len(records) != len(rows):
        status["violations"].append(f"{len(records)} records for {len(rows)} scheduled requests")
    # the server's usage.prompt_tokens must equal the manifest count (where usage was sent)
    tok_mismatch = [r["occ_id"] for r in records
                    if r["usage_prompt_tokens"] is not None
                    and r["usage_prompt_tokens"] != r["n_prompt_tokens"]]
    if tok_mismatch:
        status["violations"].append(f"prompt token mismatch vs manifest: {tok_mismatch[:5]}")
    n_fail = sum(1 for r in records if not r["ok"])
    meta = {
        **run_meta,
        "trace_meta": trace["meta"],
        "timing": timing,
        "dispatch": ds,
        "n_requests": len(records), "n_failed": n_fail,
        "errors": sorted({(r["error"] or "")[:80] for r in records if not r["ok"]}),
        "idle_before": idle_before, "idle_after": idle_after, "pre_warmup_idle": pre_idle,
        "warmup_ids": warmup_ids, "limits": limits,
        "generation": cfg["generation"],
        "client": cfg.get("client", {}),
        "clock": "time.monotonic (CLOCK_MONOTONIC); t0_mono is schedule time 0",
    }
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    status.update(status="protocol_violation" if status["violations"] else "completed",
                  finished_wall=time.time(), n_failed=n_fail, dispatch=ds,
                  drained_at_s=timing["drained_at"])
    (out_dir / "status.json").write_text(json.dumps(status, indent=2))
    return status
