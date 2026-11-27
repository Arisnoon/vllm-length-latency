"""Calibration (feasibility only) and the mechanical decision rules of protocol.md, section 6.

Calibration never looks at whether clustering hurts. It measures what the server can
do (tokenizer agreement, answer quality, solo service times, backlog-drain capacity,
memory) on CALIBRATION ids only, and turns those measurements into the workload
parameters with fixed rules. Every rule constant is defined once, below.

Workflow (CLI: scripts/04_calibrate.py):
    calibrate      per token budget: smoke checks, one pass over every calibration id,
                   backlog-drain bursts
    summarize      -> results/pilot/calibration_summary.json
    derive         rules 1, 4-6, 9, 11 -> results/pilot/derived_parameters.json
    apply-derived  write those values into configs/study.yaml (refused once frozen)
    (stability-check runs: scripts/07_run.py --stage pilot ...)
    check          rules 7, 10, 13 on the stability-check runs -> pilot_checks.json
    apply-check    write the tolerances, or step "high" down one level (exit 3)

Directory names keep the historical stage name "pilot" (runs/pilot, results/pilot).
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import aiohttp
import numpy as np

from . import client as cl
from . import data as dt
from . import server as sv
from .config import ROOT, config_hash, set_config_values
from .runner import PromptStore, Telemetry, score_records, warmup
from .telemetry import metric_value, read_telemetry
from .util import gpu_snapshot, host_snapshot, log

# ---- rule constants (protocol.md section 6) ---------------------------------------------
MIN_MEAN_F1 = 0.15                     # model-quality gate (section 2)
OUTPUT_CAP_DEFAULT, OUTPUT_CAP_FALLBACK = 32, 64
MAX_TRUNCATED_FRACTION = 0.01          # rule 1
PROBE_MAX_SHARE_OF_CAPACITY = 0.15     # rule 5
PROBE_PERIOD_STEP_S, PROBE_PERIOD_MIN_S, PROBE_PERIOD_MAX_S = 0.5, 1.5, 4.0
LOAD_LEVELS = (("low", 0.35), ("high", 0.70), ("high_fallback_0.60", 0.60), ("high_fallback_0.50", 0.50))
HIGH_LADDER = ("high", "high_fallback_0.60", "high_fallback_0.50")   # rule 7 step-down order
BG_PERIOD_STEP_S = 0.05                # rule 6
WINDOW_PROBE_PERIODS = 4               # rule 9
DEADLINE_FLOOR_S, DEADLINE_MULTIPLIER = 3, 3   # rule 11
STABLE_MAX_WAITING_AT_END = 2          # rule 7
STABLE_MAX_P95_DRIFT = 2.0             # rule 7
TOL_FLOOR, TOL_CAP, TOL_STEP, TOL_NOISE_MULTIPLIER = 1.10, 1.50, 0.05, 3   # rule 10
BURST_LONG_REQUESTS = 8                # rule 4: 8 long + 24 short per drain burst
BURST_REPETITIONS = 2

EXIT_STABLE, EXIT_STEPPED_DOWN, EXIT_GIVE_UP = 0, 3, 4


@dataclass
class CalibrationPaths:
    """Where calibration reads and writes (tests point these at a scratch directory)."""
    runs: Path                  # calibration and stability-check runs
    smoke: Path                 # stand-alone smoke sessions
    results: Path               # summaries and rule outputs
    frozen: Path                # protocol_frozen.json (rules refuse to edit after the freeze)
    tokenizer_alignment: Path   # summary of the server-vs-manifest token check

    @classmethod
    def default(cls) -> "CalibrationPaths":
        """The repository locations: runs/pilot, runs/smoke, results/pilot,
        configs/protocol_frozen.json and data/tokenizer_alignment.json."""
        return cls(runs=ROOT / "runs" / "pilot", smoke=ROOT / "runs" / "smoke",
                   results=ROOT / "results" / "pilot", frozen=ROOT / "configs" / "protocol_frozen.json",
                   tokenizer_alignment=ROOT / "data" / "tokenizer_alignment.json")

    @property
    def state(self) -> Path:
        """applied_state.json: what the rules have applied so far (the "high" ladder
        level, values written, stability history)."""
        return self.results / "applied_state.json"


def _rel(p: Path) -> str:
    """Path relative to the repo root when possible, otherwise unchanged."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return str(p)


def _next_session_dir(parent: Path, stem: str) -> Path:
    """The first `parent/<stem>.<n>` (n = 0, 1, ...) that does not exist yet; not created here."""
    n = 0
    while (parent / f"{stem}.{n}").exists():
        n += 1
    return parent / f"{stem}.{n}"


def _ceil_to(x: float, step: float) -> float:
    """`x` rounded up to a multiple of `step`, returned rounded to 6 decimals."""
    # - 1e-9: a value that is already a multiple (up to float error) is not bumped up a step
    return round(math.ceil(x / step - 1e-9) * step, 6)


# ---- requests -------------------------------------------------------------------------------

def request_row(did: str, manifest: dict, occ: str, sched: float = 0.0) -> dict:
    """A trace row for an ad-hoc calibration request."""
    m = manifest[did]
    return {"occ_id": occ, "dataset_id": did, "role": "pilot", "group": m["group"], "phase": "pilot",
            "slot_kind": "pilot", "slot_index": 0, "scheduled_at": sched,
            "n_prompt_tokens": m["n_prompt_tokens"], "prompt_sha256": m["prompt_sha256"],
            "is_terminal_long": False}


async def sequential(base_url: str, store: PromptStore, ids: list[str], timeout_s: float) -> list[dict]:
    """One request at a time (solo service times). Same streaming code path as the main client."""
    url = base_url + "/v1/chat/completions"
    out = []
    async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as session:
        for i, did in enumerate(ids):
            # t0 = now and scheduled_at = 0: the request is due at once, so schedule- and
            # request-relative latencies differ only by the time to reach the send
            t0 = time.monotonic()
            out.append(await cl._one(session, url, request_row(did, store.manifest, f"seq{i:03d}"),
                                     store.body(did), t0, timeout_s))
    return out


async def raw_stream(base_url: str, body: bytes, n_lines: int = 12) -> list[str]:
    """The first SSE lines of one response, verbatim (documents first-token detection)."""
    lines = []
    async with aiohttp.ClientSession() as s:
        async with s.post(base_url + "/v1/chat/completions", data=body,
                          headers={"Content-Type": "application/json"}) as r:
            async for raw in r.content:
                if raw.strip():
                    lines.append(raw.decode("utf-8", "replace").rstrip("\n")[:400])
                if len(lines) >= n_lines:
                    break
    return lines


# ---- smoke checks ---------------------------------------------------------------------------

def smoke_checks(cfg: dict, server: sv.VllmServer, store: PromptStore, manifest_rows: list[dict],
                 session_dir: Path, paths: CalibrationPaths) -> dict:
    """Checks that must pass before any timing is trusted (server must be up):
    server token counts == manifest for every prompt, token ids == local tokenizer on a
    sample, usage.prompt_tokens == manifest on real generations, and the raw stream shape."""
    report: dict = {"budget": server.budget, "config_hash": config_hash(cfg)}
    report["models"] = sv.http_json(server.base_url + "/v1/models")
    prom = sv.http_text(server.base_url + "/metrics")
    (session_dir / "metrics_idle.prom").write_text(prom)
    report["metric_names"] = sorted({l.split()[2] for l in prom.splitlines() if l.startswith("# TYPE")})

    max_prompt = cfg["server"]["max_model_len"] - cfg["generation"]["max_tokens"]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(ROOT / cfg["model"]["local_dir"]), local_files_only=True)
    checked, id_checks, mismatches = 0, 0, []
    for r in manifest_rows:
        if r["n_prompt_tokens"] > max_prompt:
            continue
        msgs = store.messages(r["dataset_id"])
        res = sv.server_tokenize(server.base_url, cfg["model"]["served_name"], msgs)
        checked += 1
        if res["count"] != r["n_prompt_tokens"]:
            mismatches.append({"dataset_id": r["dataset_id"], "manifest": r["n_prompt_tokens"],
                               "server": res["count"]})
        if id_checks < 12:
            local = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            if list(res["tokens"]) != list(tok(local, add_special_tokens=False)["input_ids"]):
                mismatches.append({"dataset_id": r["dataset_id"], "token_ids_differ": True})
            id_checks += 1
    report["tokenizer_alignment"] = {"n_checked": checked, "n_mismatch": len(mismatches),
                                     "n_full_id_comparisons": id_checks, "mismatches": mismatches[:20]}
    log(f"tokenizer alignment: {checked} prompts, {len(mismatches)} mismatches")

    cal = sorted((r for r in manifest_rows if r["split"] == "calibration"), key=lambda r: r["n_prompt_tokens"])
    sample = [cal[0], cal[len(cal) // 2], cal[-1]]
    recs = asyncio.run(sequential(server.base_url, store, [r["dataset_id"] for r in sample], 300))
    score_records(recs, store.manifest)
    keys = ("dataset_id", "n_prompt_tokens", "usage_prompt_tokens", "usage_completion_tokens", "finish_reason",
            "ttft_req", "e2e_req", "response_text", "f1", "em", "n_chunks", "n_content_chunks",
            "first_chunk_at", "first_content_at", "error")
    report["usage_check"] = [{k: r[k] for k in keys} for r in recs]
    report["usage_matches_manifest"] = all(r["usage_prompt_tokens"] == r["n_prompt_tokens"] for r in recs)

    lines = asyncio.run(raw_stream(server.base_url, store.body(sample[0]["dataset_id"])))
    (session_dir / "raw_stream_example.txt").write_text("\n".join(lines) + "\n")
    report["raw_stream_first_lines"] = lines[:4]
    report["gpu_after_requests"] = gpu_snapshot()
    (session_dir / "smoke_report.json").write_text(json.dumps(report, indent=2))
    paths.tokenizer_alignment.write_text(json.dumps({
        "source": _rel(session_dir / "smoke_report.json"),
        **report["tokenizer_alignment"], "usage_matches_manifest": report["usage_matches_manifest"]}, indent=2))
    if mismatches or not report["usage_matches_manifest"]:
        raise RuntimeError(f"tokenizer/usage mismatch: see {session_dir / 'smoke_report.json'}")
    return report


def run_smoke(cfg: dict, budget: int, paths: CalibrationPaths) -> dict:
    """Stand-alone smoke test (the same checks also run inside `calibrate`)."""
    paths.smoke.mkdir(parents=True, exist_ok=True)
    sdir = _next_session_dir(paths.smoke, "session")
    manifest_rows = dt.read_jsonl(ROOT / "data" / "manifest.jsonl")
    store = PromptStore(cfg, manifest_rows)
    server = sv.VllmServer(cfg, budget, sdir)
    try:
        info = server.start()
        log(f"server ready after {info['ready_after_s']:.0f}s")
        eff = sv.parse_startup_log(server.log_path)
        report = smoke_checks(cfg, server, store, manifest_rows, sdir, paths)
    finally:
        server.stop()
    return {"ready_after_s": info["ready_after_s"], "effective_config": eff, **report}


# ---- capacity bursts ------------------------------------------------------------------------

def burst_rows(ids: list[str], manifest: dict, tag: str) -> list[dict]:
    """All requests scheduled at t=0 (1 ms apart to fix the arrival order)."""
    return [request_row(did, manifest, f"{tag}{i:03d}", sched=0.001 * i) for i, did in enumerate(ids)]


def run_burst(base_url: str, store: PromptStore, ids: list[str], out_dir: Path, tag: str,
              timeout_s: float, interval: float) -> dict:
    """Release `ids` at once and measure how fast the engine drains the backlog."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = burst_rows(ids, store.manifest, tag)
    sv.wait_idle(base_url)
    with Telemetry(base_url, out_dir / f"{tag}_telemetry.jsonl", interval):
        recs, _timing = asyncio.run(cl.replay(base_url=base_url, rows=rows, bodies=store.bodies_for(rows),
                                              timeout_s=timeout_s, lead_s=1.0))
        sv.wait_idle(base_url)
    score_records(recs, store.manifest)
    cl.write_records(out_dir / f"{tag}_requests.jsonl", recs)
    _, samples = read_telemetry(out_dir / f"{tag}_telemetry.jsonl")

    def peak(name: str):
        """Largest value of metric `name` over the burst's samples (absent counts as 0);
        None without samples."""
        return max((metric_value(s["metrics"], name) or 0.0) for s in samples) if samples else None

    ok = [r for r in recs if r["ok"]]
    # drain time: schedule time 0 (the release) to the last completed request's [DONE]
    T = max(r["done_at"] for r in ok) if ok else float("nan")
    in_tok = sum(r["n_prompt_tokens"] for r in ok)
    out_tok = sum(r["usage_completion_tokens"] or 0 for r in ok)
    return {"tag": tag, "n": len(recs), "n_ok": len(ok), "drain_s": T, "input_tokens": in_tok,
            "output_tokens": out_tok, "input_tok_per_s": in_tok / T, "req_per_s": len(ok) / T,
            "ttft_p50": float(np.median([r["ttft_req"] for r in ok])) if ok else None,
            "ttft_max": max(r["ttft_req"] for r in ok) if ok else None,
            "peak_running": peak("vllm:num_requests_running"),
            "peak_waiting": peak("vllm:num_requests_waiting"),
            "peak_kv_usage": peak("vllm:kv_cache_usage_perc"),
            "preemptions_total_end": (metric_value(samples[-1]["metrics"], "vllm:num_preemptions_total")
                                      if samples else None),
            "gpu": gpu_snapshot()}


def _cycle(pool: list[str], n: int) -> list[str]:
    """The first `n` items of `pool` repeated cyclically, in pool order (no shuffling)."""
    return [pool[i % len(pool)] for i in range(n)]


def calibration_mix(shorts: list[str], longs: list[str], long_fraction: float,
                    k_long: int = BURST_LONG_REQUESTS) -> list[str]:
    """The exposure mix for the capacity burst: k_long long requests interleaved evenly
    with round(k_long * (1-f)/f) short ones (8 long + 24 short for f = 0.25)."""
    k_short = int(round(k_long * (1 - long_fraction) / long_fraction))
    s_it, l_it = iter(_cycle(shorts, k_short)), iter(_cycle(longs, k_long))
    per = k_short // k_long   # shorts before each long; any remainder goes at the end
    mix: list[str] = []
    for _ in range(k_long):
        mix.extend(next(s_it) for _ in range(per))
        mix.append(next(l_it))
    mix.extend(s_it)
    return mix


def calibrate(cfg: dict, budgets: list[int], paths: CalibrationPaths, skip_smoke: bool = False) -> None:
    """Per budget: start the server, smoke checks (first budget), session warm-up, one
    sequential pass over every calibration id, then the drain bursts."""
    manifest_rows = dt.read_jsonl(ROOT / "data" / "manifest.jsonl")
    store = PromptStore(cfg, manifest_rows)
    cal = sorted((r for r in manifest_rows if r["split"] == "calibration"), key=lambda r: r["dataset_id"])
    shorts = [r["dataset_id"] for r in cal if r["group"] == "short"]
    longs = [r["dataset_id"] for r in cal if r["group"] == "long"]
    wu, lim = cfg["warmup"], cfg["limits"]
    mix = calibration_mix(shorts, longs, cfg["workload"]["long_fraction"])
    k_long = BURST_LONG_REQUESTS
    k_short = len(mix) - k_long
    for budget in budgets:
        out_dir = paths.runs / f"calib_b{budget}"
        if (out_dir / "calibration.json").exists():
            log(f"budget {budget}: already calibrated, skipping")
            continue
        sdir = _next_session_dir(paths.runs / "_sessions", f"calib_b{budget}")
        server = sv.VllmServer(cfg, budget, sdir)
        result: dict = {"budget": budget, "config_hash": config_hash(cfg), "gpu_before": gpu_snapshot(),
                        "host_before": host_snapshot()}
        try:
            info = server.start()
            result["ready_after_s"] = info["ready_after_s"]
            result["effective_config"] = sv.parse_startup_log(server.log_path)
            result["gpu_after_load"] = gpu_snapshot()
            result["host_after_load"] = host_snapshot()
            log(f"budget {budget}: ready after {info['ready_after_s']:.0f}s, {result['gpu_after_load']}")
            if not skip_smoke and (budget == budgets[0] or not paths.tokenizer_alignment.exists()):
                result["smoke"] = smoke_checks(cfg, server, store, manifest_rows, sdir, paths)
            swu = warmup(server.base_url, store, shorts[:wu["session_short_n"]] + longs[:wu["session_long_n"]])
            dt.write_jsonl(sdir / "session_warmup.jsonl", swu)

            t = time.monotonic()
            recs = asyncio.run(sequential(server.base_url, store, shorts + longs, lim["request_timeout_s"]))
            score_records(recs, store.manifest)
            out_dir.mkdir(parents=True, exist_ok=True)
            cl.write_records(out_dir / "sequential_requests.jsonl", recs)
            log(f"budget {budget}: sequential pass over {len(recs)} calibration ids in {time.monotonic() - t:.0f}s")

            bursts = []
            for rep in range(BURST_REPETITIONS):
                bursts.append(run_burst(server.base_url, store, mix, out_dir, f"mix{rep}",
                                        lim["request_timeout_s"], lim["telemetry_interval_s"]))
                log(f"budget {budget}: mix burst {rep}: {bursts[-1]['input_tok_per_s']:.0f} tok/s, "
                    f"drain {bursts[-1]['drain_s']:.1f}s, peak running {bursts[-1]['peak_running']}")
            bursts.append(run_burst(server.base_url, store, _cycle(longs, k_long), out_dir, "long",
                                    lim["request_timeout_s"], lim["telemetry_interval_s"]))
            bursts.append(run_burst(server.base_url, store, _cycle(shorts, k_short), out_dir, "short",
                                    lim["request_timeout_s"], lim["telemetry_interval_s"]))
            result["bursts"] = bursts
            result["gpu_after"] = gpu_snapshot()
            result["host_after"] = host_snapshot()
        finally:
            server.stop()
        (out_dir / "calibration.json").write_text(json.dumps(result, indent=2))
        log(f"budget {budget}: done")
        time.sleep(5)


# ---- summaries and rules --------------------------------------------------------------------

def summarize(cfg: dict, paths: CalibrationPaths) -> dict:
    """Per budget: quality, solo latency, output lengths and drain capacity."""
    import pandas as pd
    paths.results.mkdir(parents=True, exist_ok=True)
    summary: dict = {"budgets": {}}
    texts: dict[int, dict] = {}
    for budget in cfg["workload"]["budgets"]:
        d = paths.runs / f"calib_b{budget}"
        if not (d / "calibration.json").exists():
            continue
        cal = json.loads((d / "calibration.json").read_text())
        df = pd.read_json(d / "sequential_requests.jsonl", lines=True, dtype=False)
        texts[budget] = dict(zip(df["dataset_id"], df["response_text"]))
        b: dict = {"effective_config": cal["effective_config"], "ready_after_s": cal["ready_after_s"],
                   "gpu_after_load": cal["gpu_after_load"], "gpu_after": cal["gpu_after"],
                   "host_after_load": cal["host_after_load"], "host_after": cal["host_after"]}
        for g, s in df.groupby("group"):
            tps = s["n_prompt_tokens"] / s["ttft_req"]
            b[g] = {
                "n": int(len(s)), "n_ok": int(s["ok"].sum()),
                "prompt_tokens_median": float(s["n_prompt_tokens"].median()),
                "solo_ttft_p50": float(s["ttft_req"].median()), "solo_ttft_p95": float(s["ttft_req"].quantile(0.95)),
                "solo_e2e_p50": float(s["e2e_req"].median()), "solo_e2e_p95": float(s["e2e_req"].quantile(0.95)),
                "solo_prefill_tok_per_s_median": float(tps.median()),
                "em": float(s["em"].mean()), "f1": float(s["f1"].mean()),
                "finish_reasons": s["finish_reason"].fillna("none").value_counts().to_dict(),
                "completion_tokens": {"median": float(s["usage_completion_tokens"].median()),
                                      "p95": float(s["usage_completion_tokens"].quantile(0.95)),
                                      "max": float(s["usage_completion_tokens"].max())},
                "usage_matches_manifest": bool((s["usage_prompt_tokens"] == s["n_prompt_tokens"]).all()),
            }
        b["finish_length_frac"] = float((df["finish_reason"] == "length").mean())
        b["bursts"] = {x["tag"]: {k: x[k] for k in ("n", "n_ok", "drain_s", "input_tokens", "input_tok_per_s",
                                                    "req_per_s", "ttft_p50", "ttft_max", "peak_running",
                                                    "peak_waiting", "peak_kv_usage", "preemptions_total_end")}
                       for x in cal["bursts"]}
        b["mix_capacity_tok_per_s"] = float(np.mean([x["input_tok_per_s"] for x in cal["bursts"]
                                                      if x["tag"].startswith("mix")]))
        summary["budgets"][str(budget)] = b
    if len(texts) == 2:
        a, b2 = [texts[k] for k in sorted(texts)]
        same = [a[k] == b2[k] for k in a if k in b2]
        summary["identical_response_text_across_budgets"] = {"n": len(same), "n_identical": int(sum(same))}
    caps = [v["mix_capacity_tok_per_s"] for v in summary["budgets"].values()]
    if caps:
        summary["common_capacity_tok_per_s"] = min(caps)
    (paths.results / "calibration_summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def derive(cfg: dict, paths: CalibrationPaths) -> dict:
    """Rules 1, 4-6, 9, 11: capacity, probe period, loads, window, deadline, output cap."""
    summ = json.loads((paths.results / "calibration_summary.json").read_text())
    manifest = dt.read_jsonl(ROOT / "data" / "manifest.jsonl")
    ev = [r for r in manifest if r["split"] == "evaluation"]

    def mean_tokens(rows: list[dict]) -> float:
        """Mean prompt length (tokens) of manifest rows."""
        return float(np.mean([r["n_prompt_tokens"] for r in rows]))

    # mean lengths of the EVALUATION ids the main traces will replay
    s_probe = mean_tokens([r for r in ev if r["role"] == "probe"])
    s_bg = mean_tokens([r for r in ev if r["role"] == "background" and r["group"] == "short"])
    l_bg = mean_tokens([r for r in ev if r["group"] == "long"])
    f = cfg["workload"]["long_fraction"]
    mean_bg = f * l_bg + (1 - f) * s_bg
    # rule 4: the conservative common capacity C is the smaller of the two budgets'
    caps = {b: v["mix_capacity_tok_per_s"] for b, v in summ["budgets"].items()}
    C = min(caps.values())
    slow = min(caps, key=caps.get)
    # rule 5: smallest multiple of 0.5 s with probe tokens <= 15 % of C, clamped to [1.5, 4] s
    probe_period = min(PROBE_PERIOD_MAX_S, max(PROBE_PERIOD_MIN_S,
                                               _ceil_to(s_probe / (PROBE_MAX_SHARE_OF_CAPACITY * C),
                                                        PROBE_PERIOD_STEP_S)))
    probe_rate = s_probe / probe_period
    out = {"capacity_tok_per_s": caps, "common_capacity_C": C, "slower_budget": slow,
           "mean_tokens": {"probe": s_probe, "bg_short": s_bg, "bg_long": l_bg, "bg_mix": mean_bg},
           "probe_period_s": probe_period, "probe_only_utilisation": probe_rate / C,
           "recovery_window_s": WINDOW_PROBE_PERIODS * probe_period, "loads": {}}
    for name, u in LOAD_LEVELS:
        # rule 6: background requests per second that bring probes + background to u * C;
        # the period is rounded to the NEAREST multiple of 0.05 s (not up)
        bg_rate = (u * C - probe_rate) / mean_bg
        period = round(round((1.0 / bg_rate) / BG_PERIOD_STEP_S) * BG_PERIOD_STEP_S, 2)
        n_bg = int(cfg["workload"]["exposure_s"] // period)
        n_long = int(round(f * n_bg))
        realised = probe_rate + mean_bg / period
        out["loads"][name] = {
            "target_utilisation": u, "bg_period_s": period, "n_bg_slots": n_bg, "n_long": n_long,
            "realised_exposure_tok_per_s": realised, "realised_utilisation": realised / C,
            "burst_tok_per_s_in_B": probe_rate + l_bg / period,
            "burst_utilisation_in_B": (probe_rate + l_bg / period) / C,
            "burst_duration_s_in_B": n_long * period}
    # rule 11: deadline from the solo long-request E2E P95 on the slower budget
    long_p95 = summ["budgets"][slow]["long"]["solo_e2e_p95"]
    out["deadline_s"] = float(max(DEADLINE_FLOOR_S, math.ceil(DEADLINE_MULTIPLIER * long_p95)))
    out["solo_long_e2e_p95_slower_budget"] = long_p95
    out["finish_length_frac"] = {b: v["finish_length_frac"] for b, v in summ["budgets"].items()}
    # rule 1: output cap from the share of truncated (finish_reason=length) answers
    out["output_cap_rule"] = (f"keep {OUTPUT_CAP_DEFAULT}"
                              if max(out["finish_length_frac"].values()) <= MAX_TRUNCATED_FRACTION
                              else f"use {OUTPUT_CAP_FALLBACK}")
    out["quality_rule_f1"] = {b: {g: v[g]["f1"] for g in ("short", "long")} for b, v in summ["budgets"].items()}
    (paths.results / "derived_parameters.json").write_text(json.dumps(out, indent=2))
    return out


def stability_checks(cfg: dict, paths: CalibrationPaths) -> dict:
    """Rules 7, 10, 13 on the stability-check runs (results/pilot must be up to date)."""
    import pandas as pd
    from . import analysis as an
    from .recovery import fit_baseline_length_model, length_adjusted, median_with_misses, percentile_with_misses
    rc = cfg["analysis"]["recovery"]
    win = rc["window_s"]
    out: dict = {"runs": [], "window_s": win}
    spreads: dict[str, list] = {"adjusted": [], "raw": []}
    for rd in an.list_runs(paths.runs, status=None):
        if not (rd / "meta.json").exists():
            continue
        meta, df = an.load_run(rd)
        tm = meta["trace_meta"]
        t0e, t1e, tend = tm["t_exposure_start"], tm["t_exposure_end"], tm["t_end_of_schedule"]
        p = df[df.role == "probe"]
        ex = p[p.phase == "exposure"]
        third = (t1e - t0e) / 3
        first = ex[ex.scheduled_at < t0e + third]["ttft_sched"]
        last = ex[ex.scheduled_at >= t1e - third]["ttft_sched"]
        tel = an.telemetry_frame(rd, meta["timing"]["t0_mono"])
        at_end = tel[tel["t"] <= t1e].tail(1)
        rec = {"run_id": meta["run_id"], "arm": meta["arm"], "load": meta["load"], "budget": meta["budget"],
               "n_failed": int((~df["ok"]).sum()),
               "waiting_at_exposure_end": float(at_end["waiting"].iloc[0]) if len(at_end) else None,
               "p95_first_third": percentile_with_misses(first.tolist(), 95),
               "p95_last_third": percentile_with_misses(last.tolist(), 95),
               "dispatch_lag_max_ms": 1e3 * meta["dispatch"]["max_s"],
               "dispatch_lag_p99_ms": 1e3 * meta["dispatch"]["p99_s"],
               "drained_at": meta["timing"]["drained_at"], "schedule_end": tend,
               "peak_waiting": float(tel["waiting"].max()), "peak_running": float(tel["running"].max()),
               "peak_kv_usage": float(tel["kv_usage"].max()),
               "gpu_mem_max_mib": float(tel["gpu_mem_used_mib"].max()),
               "gpu_temp_max_c": float(tel["gpu_temp_c"].max())}
        rec["drift_ratio"] = rec["p95_last_third"] / rec["p95_first_third"]
        if meta["arm"] == "A_distributed":
            # rule 7: no failures, little left waiting at exposure end, bounded P95 drift
            rec["stable"] = bool(rec["n_failed"] == 0
                                 and (rec["waiting_at_exposure_end"] or 0) <= STABLE_MAX_WAITING_AT_END
                                 and rec["drift_ratio"] <= STABLE_MAX_P95_DRIFT)
            # noise of window medians in probe-only phases: baseline (after skip) + second half of recovery
            base = p[(p.phase == "baseline") & (p.scheduled_at >= rc["baseline_skip_s"])]
            model = fit_baseline_length_model(base["n_prompt_tokens"].tolist(), base["ttft_sched"].tolist())
            quiet = p[((p.phase == "baseline") & (p.scheduled_at >= rc["baseline_skip_s"]))
                      | (p.scheduled_at >= t1e + (tend - t1e) / 2)].copy()
            quiet["adj"] = length_adjusted(model, quiet["n_prompt_tokens"].tolist(), quiet["ttft_sched"].tolist())
            quiet["w"] = (quiet["scheduled_at"] // win).astype(int)
            for sig, col in (("adjusted", "adj"), ("raw", "ttft_sched")):
                meds = np.array([median_with_misses(g[col].tolist()) for _, g in quiet.groupby("w")
                                 if len(g) >= rc["min_probes"]], dtype=float)
                spreads[sig].append((meds / np.median(meds)).tolist())
            rec["baseline_model"] = {k: model.get(k) for k in ("a", "b", "kind", "r2", "resid_rel_sd", "n_points")}
        out["runs"].append(rec)
    # rule 10 on the relative window medians pooled over all arm-A runs, per signal
    for sig, groups in spreads.items():
        rel = np.array([x for g in groups for x in g], dtype=float)
        if len(rel):
            s_rob = float(1.4826 * np.median(np.abs(rel - np.median(rel))) / np.median(rel))
            value = min(TOL_CAP, max(TOL_FLOOR, _ceil_to(1 + TOL_NOISE_MULTIPLIER * s_rob, TOL_STEP)))
            out[f"tolerance_{sig}"] = {"n_windows": int(len(rel)), "robust_rel_spread": s_rob,
                                       "max_rel": float(rel.max()), "rule_value": float(value)}
    summ_path = paths.results / "run_summary.csv"
    if summ_path.exists():
        sm = pd.read_csv(summ_path)
        cols = ["run_id", "recovered", "recovery_time_s", "recovered_raw", "recovery_time_raw_s",
                "probe_exposure_ttft_sched_p95", "probe_baseline_ttft_sched_p50", "all_long_done_after_arrival_s"]
        out["recovery_in_pilot"] = sm[[c for c in cols if c in sm]].to_dict("records")
    (paths.results / "pilot_checks.json").write_text(json.dumps(out, indent=2))
    return out


def _require_unfrozen(paths: CalibrationPaths) -> None:
    """Exit with SystemExit once the protocol is frozen, so no rule edits the config after it."""
    if paths.frozen.exists():
        raise SystemExit("protocol already frozen; calibration values can no longer be applied")


def apply_derived(cfg: dict, paths: CalibrationPaths) -> dict:
    """Write the rule-derived values into the config (mechanical; refused after the freeze)."""
    _require_unfrozen(paths)
    d = json.loads((paths.results / "derived_parameters.json").read_text())
    f1 = d["quality_rule_f1"]
    if any(v < MIN_MEAN_F1 for b in f1.values() for v in b.values()):
        raise SystemExit(f"quality rule failed (mean F1 < {MIN_MEAN_F1}): {f1}; model fallback needed, not applying")
    state = json.loads(paths.state.read_text()) if paths.state.exists() else {"high_level": 0}
    high = d["loads"][HIGH_LADDER[state["high_level"]]]
    cap = OUTPUT_CAP_DEFAULT if d["output_cap_rule"] == f"keep {OUTPUT_CAP_DEFAULT}" else OUTPUT_CAP_FALLBACK
    # each key is a regex for the text in front of the value, including its YAML indentation
    changed = set_config_values(cfg["_path"], {
        r"  probe_period_s: ": d["probe_period_s"],
        r"    low: \{bg_period_s: ": d["loads"]["low"]["bg_period_s"],
        r"    high: \{bg_period_s: ": high["bg_period_s"],
        r"    window_s: ": d["recovery_window_s"],
        r"  deadline_s: ": d["deadline_s"],
        r"  max_tokens: ": cap,
    })
    state.update(high_target_utilisation=high["target_utilisation"], applied_derived=changed)
    paths.state.write_text(json.dumps(state, indent=2))
    return state


def apply_check(cfg: dict, paths: CalibrationPaths) -> int:
    """Apply rules 7, 10, 13. Returns EXIT_STABLE (tolerances written), EXIT_STEPPED_DOWN
    ('high' lowered one level; re-run the check) or EXIT_GIVE_UP."""
    _require_unfrozen(paths)
    chk = json.loads((paths.results / "pilot_checks.json").read_text())
    state = json.loads(paths.state.read_text())
    runs = [r for r in chk["runs"] if r["arm"] == "A_distributed"]
    if not runs:
        raise SystemExit("no stability-check runs found")
    lim = cfg["limits"]
    # rule 13 is checked first: any dispatch-lag breach gives up before stability is looked at
    lag_bad = [r["run_id"] for r in runs if r["dispatch_lag_max_ms"] > 1e3 * lim["dispatch_lag_max_s"]
               or r["dispatch_lag_p99_ms"] > 1e3 * lim["dispatch_lag_p99_s"]]
    if lag_bad:
        log(f"dispatch fidelity violated in {lag_bad}")
        return EXIT_GIVE_UP
    state.setdefault("stability_history", []).append(
        {"high_level": state["high_level"], "runs": [{k: r[k] for k in (
            "run_id", "stable", "n_failed", "waiting_at_exposure_end", "drift_ratio",
            "p95_first_third", "p95_last_third")} for r in runs]})
    if not all(r["stable"] for r in runs):
        if state["high_level"] + 1 >= len(HIGH_LADDER):
            paths.state.write_text(json.dumps(state, indent=2))
            log("unstable at every level of the ladder")
            return EXIT_GIVE_UP
        state["high_level"] += 1
        paths.state.write_text(json.dumps(state, indent=2))
        log(f"unstable -> stepping 'high' down to {HIGH_LADDER[state['high_level']]}")
        return EXIT_STEPPED_DOWN
    changed = set_config_values(cfg["_path"], {
        r"    tolerance: ": f"{chk['tolerance_adjusted']['rule_value']:.2f}",
        r"    tolerance_raw: ": f"{chk['tolerance_raw']['rule_value']:.2f}",
        r"protocol_version: ": "1",
    })
    state.update(applied_check=changed, stable=True)
    paths.state.write_text(json.dumps(state, indent=2))
    return EXIT_STABLE
