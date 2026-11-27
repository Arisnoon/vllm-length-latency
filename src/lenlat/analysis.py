"""Per-run summaries, matched (paired) comparisons and block-level resampling.

Statistical unit: the SEED BLOCK. Within one (seed, load, budget) block the three
arms replay identical requests at identical times, so comparisons are paired.
Replays of a dataset id are not independent observations; uncertainty is therefore
expressed (a) as the per-seed spread of the paired effect and (b) by a two-stage
bootstrap that resamples seed blocks and, inside each block, whole probe dataset
ids (all of their replays together, the same draw for both arms).
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from .recovery import (INF, as_latency, compute_recovery, fit_baseline_length_model,
                       length_adjusted, median_with_misses, percentile_with_misses)
from .telemetry import metric_value, read_telemetry

BASE_ARM = "A_distributed"
ROBUSTNESS_TOLERANCES = (1.10, 1.25, 1.50)


# ---------------------------------------------------------------- loading

def load_run(run_dir: Path) -> tuple[dict, pd.DataFrame]:
    """Read one run directory: (meta.json as a dict, requests.jsonl as a DataFrame).

    One row per request in schedule order; times are seconds relative to the run's t0
    (schedule time 0). pandas dtype inference is off (dtype=False).
    """
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "meta.json").read_text())
    df = pd.read_json(run_dir / "requests.jsonl", lines=True, dtype=False)
    return meta, df


def list_runs(stage_dir: Path, status: str = "completed") -> list[Path]:
    """Run directories directly under `stage_dir` whose status.json has `status`, sorted.

    `status=None` accepts any status. A status.json that is not valid JSON is skipped,
    and runs moved to `_archive/` are not listed.
    """
    out = []
    for p in sorted(Path(stage_dir).glob("*/status.json")):
        try:
            s = json.loads(p.read_text())
        except json.JSONDecodeError:
            continue
        if status is None or s.get("status") == status:
            out.append(p.parent)
    return out


# ---------------------------------------------------------------- telemetry

def telemetry_frame(run_dir: Path, t0_mono: float) -> pd.DataFrame:
    """Time series relative to schedule time 0, one row per telemetry sample. The column set
    is fixed. A metric the installed vLLM does not expose becomes an all-NaN column; it is
    never invented."""
    header, samples = read_telemetry(Path(run_dir) / "telemetry.jsonl")
    names = {
        "running": "vllm:num_requests_running",
        "waiting": "vllm:num_requests_waiting",
        "kv_usage": "vllm:kv_cache_usage_perc",
        "preemptions": "vllm:num_preemptions_total",
        "prompt_tokens": "vllm:prompt_tokens_total",
        "generation_tokens": "vllm:generation_tokens_total",
        "queue_sum": "vllm:request_queue_time_seconds_sum",
        "queue_count": "vllm:request_queue_time_seconds_count",
        "prefill_sum": "vllm:request_prefill_time_seconds_sum",
        "prefill_count": "vllm:request_prefill_time_seconds_count",
        "decode_sum": "vllm:request_decode_time_seconds_sum",
        "decode_count": "vllm:request_decode_time_seconds_count",
        "ttft_sum": "vllm:time_to_first_token_seconds_sum",
        "ttft_count": "vllm:time_to_first_token_seconds_count",
    }
    rows = []
    for s in samples:
        # telemetry and client share CLOCK_MONOTONIC, so this is schedule time directly
        r = {"t": s["mono"] - t0_mono, "scrape_s": s["scrape_s"],
             "scrape_error": s["scrape_error"]}
        for k, n in names.items():
            v = metric_value(s["metrics"], n)   # summed over label sets
            r[k] = np.nan if v is None else v
        g = s.get("gpu") or {}
        for k in ("util_gpu_pct", "mem_used_mib", "temp_c", "power_w", "clock_graphics_mhz"):
            r["gpu_" + k] = g.get(k, np.nan) if g else np.nan
        rows.append(r)
    df = pd.DataFrame(rows)
    df.attrs["header"] = header
    return df


def _delta(tel: pd.DataFrame, col: str, lo: float, hi: float) -> float:
    """Counter increase between schedule times lo and hi, from the last sample at or before
    each bound."""
    if tel.empty or col not in tel or tel[col].isna().all():
        return float("nan")
    s = tel[["t", col]].dropna()
    # the last sample at or before each bound; if lo precedes every sample, the first
    # sample stands in for it
    a = s[s["t"] <= lo]
    b = s[s["t"] <= hi]
    if b.empty:
        return float("nan")
    start = a[col].iloc[-1] if not a.empty else s[col].iloc[0]
    return float(b[col].iloc[-1] - start)


# ---------------------------------------------------------------- GPU idle gaps

IDLE_GAP_BINS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, float("inf"))   # fixed before the main run
QUEUE_CLEAR_S = 0.050                                           # server queue time counted as "queued"


def idle_gaps(df: pd.DataFrame) -> pd.Series:
    """Client-side estimate of how long the server had been idle when a request was sent:
    dispatch time minus the latest completion among earlier requests, or 0.0 if another
    request was still in flight. NaN for the first request of the run (unknown history).

    Motivation: on this machine the GPU drops to a low-power clock after ~2 s without
    work and the next request prefills markedly slower. That is a hardware nuisance
    factor, so it is measured and reported instead of being silently mixed into TTFT.
    """
    d = df.sort_values("dispatch_at")
    # client_end_at = when the client finished with a request (any outcome), on the same
    # t0-relative clock as dispatch_at
    ends = d["client_end_at"].to_numpy(dtype=float)
    disp = d["dispatch_at"].to_numpy(dtype=float)
    out = np.full(len(d), np.nan)
    for i in range(len(d)):
        earlier_end = ends[:i]
        if len(earlier_end) == 0:
            continue
        if (earlier_end > disp[i]).any():
            out[i] = 0.0
        else:
            out[i] = disp[i] - earlier_end.max()
    return pd.Series(out, index=d.index).reindex(df.index)


def idle_gap_table(df: pd.DataFrame) -> pd.DataFrame:
    """Server prefill speed of short requests by idle gap before dispatch (one run)."""
    d = df.copy()
    d["idle_gap_s"] = idle_gaps(d)
    s = d[(d["group"] == "short") & d["ok"] & d["server_prefill_s"].notna() & d["idle_gap_s"].notna()].copy()
    if s.empty:
        return pd.DataFrame()
    s["prefill_tok_per_s"] = s["usage_prompt_tokens"] / s["server_prefill_s"]
    labels = ["busy (0)"] + [f"({a:g}, {b:g}]" for a, b in zip(IDLE_GAP_BINS[:-1], IDLE_GAP_BINS[1:])]
    # label 0 = no idle gap (another request was in flight); otherwise the right-closed
    # bin (a, b] that holds the gap, e.g. 0.5 s -> "(0, 0.5]"
    idx = np.where(s["idle_gap_s"] <= 0, 0, np.digitize(s["idle_gap_s"], IDLE_GAP_BINS[1:], right=True) + 1)
    s["idle_bin"] = [labels[i] for i in idx]
    g = s.groupby("idle_bin").agg(n=("prefill_tok_per_s", "size"),
                                  prefill_tok_per_s_median=("prefill_tok_per_s", "median"),
                                  prefill_tok_per_s_p10=("prefill_tok_per_s", lambda x: x.quantile(0.10)),
                                  prefill_tok_per_s_p90=("prefill_tok_per_s", lambda x: x.quantile(0.90)),
                                  server_queue_s_median=("server_queue_s", "median")).reset_index()
    g["idle_bin"] = pd.Categorical(g["idle_bin"], categories=labels, ordered=True)
    return g.sort_values("idle_bin").reset_index(drop=True)


# ---------------------------------------------------------------- per-run summary

def _lat(df: pd.DataFrame, col: str) -> list[float]:
    """Values of a latency column with None/NaN turned into +inf (deadline misses)."""
    return [as_latency(x) for x in df[col].tolist()]


def _pcts(df: pd.DataFrame, col: str, prefix: str) -> dict:
    """Four summaries of one latency column, keyed `<prefix>_p50`, `_p95`, `_mean_ok`, `_p95_ok`.

    p50 is `median_with_misses` (mean of the two middle values) and p95 the nearest-rank
    percentile, both with misses as +inf. The `_ok` variants use only the finite values
    (NaN when there are none).
    """
    v = _lat(df, col)
    ok = [x for x in v if not math.isinf(x)]
    return {
        f"{prefix}_p50": median_with_misses(v), f"{prefix}_p95": percentile_with_misses(v, 95),
        f"{prefix}_mean_ok": float(np.mean(ok)) if ok else float("nan"),
        f"{prefix}_p95_ok": percentile_with_misses(ok, 95) if ok else float("nan"),
    }


def summarize_run(run_dir: Path, proto: dict) -> tuple[dict, dict]:
    """Summarize one run and return (row, recoveries).

    `row` is the run's outcomes, one row of run_summary.csv. `recoveries` is
    {"adjusted": RecoveryResult, "raw": RecoveryResult}. `proto` holds the frozen
    analysis parameters (deadline, recovery, ...)."""
    meta, df = load_run(run_dir)
    tm = meta["trace_meta"]
    t_exp0, t_exp1, t_end = tm["t_exposure_start"], tm["t_exposure_end"], tm["t_end_of_schedule"]
    t_last_long = tm["t_last_long_scheduled"]
    out: dict = {
        "run_id": meta["run_id"], "run_dir": str(run_dir), "arm": meta["arm"], "seed": meta["seed"],
        "load": meta["load"], "budget": meta["budget"], "exec_index": meta.get("exec_index"),
        "session_id": meta.get("session_id"), "protocol_hash": meta.get("protocol_hash"),
        "n_requests": int(len(df)), "n_failed": int((~df["ok"]).sum()),
        "dispatch_lag_max": meta["dispatch"]["max_s"], "dispatch_lag_p99": meta["dispatch"]["p99_s"],
        "drained_at": meta["timing"]["drained_at"],
        "input_tokens_scheduled": int(df["n_prompt_tokens"].sum()),
    }
    probes = df[df["role"] == "probe"]
    for phase in ("baseline", "exposure", "recovery"):
        p = probes[probes["phase"] == phase]
        out[f"probe_{phase}_n"] = int(len(p))
        out[f"probe_{phase}_n_miss"] = int(p["ttft_sched"].isna().sum())
        for col in ("ttft_sched", "ttft_req", "e2e_sched", "e2e_req"):
            out.update(_pcts(p, col, f"probe_{phase}_{col}"))
    # server-reported per-request durations (None if the server did not send them)
    if "server_queue_s" in df and df["server_queue_s"].notna().any():
        ex = probes[probes["phase"] == "exposure"]
        # pandas' interpolated quantiles over the probes that HAVE server timings: a
        # request without them is dropped here, not counted as +inf
        for col, name in (("server_queue_s", "server_queue"), ("server_prefill_s", "server_prefill")):
            v = ex[col].dropna().astype(float)
            out[f"probe_exposure_{name}_p50"] = float(v.median()) if len(v) else float("nan")
            out[f"probe_exposure_{name}_p95"] = float(v.quantile(0.95)) if len(v) else float("nan")
        # frontend residual: client TTFT from dispatch minus the two server durations, i.e.
        # what happens outside the engine core (HTTP, API server, tokenization, streaming)
        resid = (ex["ttft_req"] - ex["server_queue_s"] - ex["server_prefill_s"]).dropna().astype(float)
        out["probe_exposure_frontend_residual_p50"] = float(resid.median()) if len(resid) else float("nan")
        out["probe_exposure_frontend_residual_p95"] = float(resid.quantile(0.95)) if len(resid) else float("nan")
        out["server_timing_coverage"] = float(df["server_queue_s"].notna().mean())
    else:
        out["server_timing_coverage"] = 0.0
    # the run's own baseline: baseline-phase probes after the first baseline_skip_s seconds
    base_start = proto["recovery"]["baseline_skip_s"]
    base = probes[(probes["phase"] == "baseline") & (probes["scheduled_at"] >= base_start)]

    # ---- recovery (predeclared definition; see lenlat.recovery) ----
    rc = proto["recovery"]
    # shared by every call below: same windows, anchor (scheduled arrival of the last long)
    # and probes; only the signal and the tolerance differ
    kw = dict(window_s=rc["window_s"], min_probes=rc["min_probes"], consecutive=rc["consecutive"],
              horizon_s=rc["horizon_s"], t_anchor=t_last_long, probe_sched=probes["scheduled_at"].tolist())
    model = fit_baseline_length_model(base["n_prompt_tokens"].tolist(), base["ttft_sched"].tolist())
    adj_all = length_adjusted(model, probes["n_prompt_tokens"].tolist(), probes["ttft_sched"].tolist())
    adj_base = length_adjusted(model, base["n_prompt_tokens"].tolist(), base["ttft_sched"].tolist())
    rec = compute_recovery(probe_ttft=adj_all, baseline_ttft=adj_base, tolerance=rc["tolerance"], **kw)
    rec_raw = compute_recovery(probe_ttft=probes["ttft_sched"].tolist(),
                               baseline_ttft=base["ttft_sched"].tolist(),
                               tolerance=rc["tolerance_raw"], **kw)
    out.update(recovered=rec.recovered, recovery_time_s=rec.recovery_time_s,
               recovery_onset_s=rec.onset_s, recovery_threshold=rec.threshold_s,
               baseline_adjusted_median=rec.baseline_median_s, n_baseline_probes=rec.n_baseline_probes,
               baseline_model_a_s=model["a"], baseline_model_b_s_per_token=model["b"],
               baseline_model_kind=model["kind"], baseline_model_r2=model.get("r2", float("nan")),
               baseline_model_resid_rel_sd=model.get("resid_rel_sd", float("nan")),
               recovered_raw=rec_raw.recovered, recovery_time_raw_s=rec_raw.recovery_time_s,
               recovery_onset_raw_s=rec_raw.onset_s, baseline_median_ttft=rec_raw.baseline_median_s,
               recovery_threshold_raw_s=rec_raw.threshold_s)
    # Finer-grained descriptive companion (probe-period resolution, no confirmation rule):
    # scheduled time, after the last long arrival, of the last probe inside the horizon whose
    # length-adjusted TTFT is still above the threshold (0 if none; a miss counts as above).
    thr_adj = rec.threshold_s
    late = [(t - t_last_long) for t, v in zip(kw["probe_sched"], adj_all)
            if 0 <= t - t_last_long < rc["horizon_s"] and as_latency(v) > thr_adj]
    out["last_elevated_probe_s"] = float(max(late)) if late else 0.0
    out["n_elevated_probes_after_last_long"] = int(len(late))
    # Mechanism-level companion that does not depend on GPU power state or prompt length:
    # the last probe after the last long arrival that the SERVER reports as having waited
    # in its queue (server_queue_s > QUEUE_CLEAR_S). NaN if the server sent no timings.
    if "server_queue_s" in probes and probes["server_queue_s"].notna().any():
        after = probes[(probes["scheduled_at"] >= t_last_long)
                       & (probes["scheduled_at"] < t_last_long + rc["horizon_s"])]
        # a probe without a server queue time (e.g. it failed) counts as queued
        queued = after[after["server_queue_s"].isna() | (after["server_queue_s"] > QUEUE_CLEAR_S)]
        out["last_queued_probe_s"] = (float(queued["scheduled_at"].max() - t_last_long) if len(queued) else 0.0)
        out["n_queued_probes_after_last_long"] = int(len(queued))
    else:
        out["last_queued_probe_s"] = float("nan")
    gaps = idle_gaps(df)
    for phase in ("baseline", "exposure", "recovery"):
        gp = gaps[probes.index][probes["phase"] == phase].dropna()
        out[f"probe_{phase}_idle_gap_median_s"] = float(gp.median()) if len(gp) else float("nan")
        out[f"probe_{phase}_frac_idle_gt_2s"] = float((gp > 2.0).mean()) if len(gp) else float("nan")
    # descriptive robustness table only (protocol rule 10): never used to pick the tolerance
    for tol in ROBUSTNESS_TOLERANCES:
        r = compute_recovery(probe_ttft=adj_all, baseline_ttft=adj_base, tolerance=tol, **kw)
        out[f"recovered_tol{int(round(tol * 100))}"] = r.recovered
        out[f"recovery_time_tol{int(round(tol * 100))}_s"] = r.recovery_time_s

    # ---- long-request backlog after the last long ARRIVAL ----
    longs = df[df["group"] == "long"]
    term = df[df["is_terminal_long"]].iloc[0]
    # done_at is t0-relative like t_last_long; an unfinished long (NaN) makes "all done" +inf
    done = longs["done_at"].astype(float)
    out.update(
        t_last_long_scheduled=t_last_long,
        last_long_dispatch_lag=float(term["dispatch_lag"]),
        last_long_actual_dispatch_at=float(term["dispatch_at"]),
        terminal_long_done_after_arrival_s=(float(term["done_at"]) - t_last_long
                                            if pd.notna(term["done_at"]) else INF),
        all_long_done_after_arrival_s=(float(done.max()) - t_last_long
                                       if done.notna().all() else INF),
        n_long_unfinished_at_last_long_arrival=int((done.isna() | (done > t_last_long)).sum()),
        n_long_unfinished_at_exposure_end=int((done.isna() | (done > t_exp1)).sum()),
        n_long=int(len(longs)),
    )

    # ---- throughput: measurement interval = schedule time 0 .. last completion (drain included)
    T = float(meta["timing"]["drained_at"])
    okdf = df[df["ok"]]
    out.update(
        measure_interval_s=T, schedule_duration_s=t_end,
        throughput_req_s=len(okdf) / T,
        throughput_input_tok_s=float(okdf["usage_prompt_tokens"].sum()) / T,
        throughput_output_tok_s=float(okdf["usage_completion_tokens"].sum()) / T,
        output_tokens_total=float(okdf["usage_completion_tokens"].sum()),
        input_tokens_served=float(okdf["usage_prompt_tokens"].sum()),
    )

    # ---- quality, deadlines, output lengths ----
    D = proto["deadline_s"]
    e2e = df["e2e_sched"].map(as_latency)
    on_time = df["ok"] & (e2e <= D)   # completed normally AND schedule-relative E2E <= deadline
    correct = df["em"].astype(bool)
    # the per-second rates divide by the schedule length t_end, not the drain interval T
    out.update(
        deadline_s=D,
        on_time_frac=float(on_time.mean()),
        correct_on_time_frac=float((on_time & correct).mean()),
        correct_on_time_per_s=float((on_time & correct).sum()) / t_end,
        on_time_per_s=float(on_time.sum()) / t_end,
        completion_frac=float(df["ok"].mean()),
        em_all=float(correct.mean()), f1_all=float(df["f1"].mean()),
    )
    for role in ("probe", "background"):
        for group in ("short", "long"):
            s = df[(df["role"] == role) & (df["group"] == group)]
            if len(s) == 0:
                continue
            k = f"{role}_{group}"
            st = on_time[s.index]
            out.update({
                f"{k}_n": int(len(s)), f"{k}_em": float(s["em"].astype(bool).mean()),
                f"{k}_f1": float(s["f1"].mean()), f"{k}_on_time_frac": float(st.mean()),
                f"{k}_correct_on_time_frac": float((st & s["em"].astype(bool)).mean()),
                f"{k}_completion_frac": float(s["ok"].mean()),
                f"{k}_out_tok_mean": float(s["usage_completion_tokens"].mean()),
                f"{k}_out_tok_max": float(s["usage_completion_tokens"].max()),
            })
    fr = df["finish_reason"].fillna("none").value_counts().to_dict()
    out["finish_reasons"] = json.dumps(fr, sort_keys=True)
    out["finish_length_frac"] = float((df["finish_reason"] == "length").mean())
    for group in ("short", "long"):
        s = df[(df["group"] == group) & (df["role"] == "background")]
        for col in ("ttft_sched", "e2e_sched"):
            out.update(_pcts(s, col, f"bg_{group}_{col}"))

    # ---- server telemetry (whatever this vLLM exposes) ----
    tel = telemetry_frame(run_dir, meta["timing"]["t0_mono"])
    if not tel.empty:
        w = tel[(tel["t"] >= 0)]
        ex = tel[(tel["t"] >= t_exp0) & (tel["t"] < t_exp1)]
        post = tel[tel["t"] >= t_last_long]
        out.update(
            peak_waiting=float(w["waiting"].max()), peak_running=float(w["running"].max()),
            peak_kv_usage=float(w["kv_usage"].max()),
            mean_waiting_exposure=float(ex["waiting"].mean()),
            preemptions_delta=_delta(tel, "preemptions", 0.0, T),
            telemetry_scrape_p99_s=float(tel["scrape_s"].dropna().quantile(0.99)),
            telemetry_scrape_errors=int(tel["scrape_error"].notna().sum()),
            gpu_temp_max_c=float(w["gpu_temp_c"].max()) if w["gpu_temp_c"].notna().any() else float("nan"),
            gpu_mem_max_mib=float(w["gpu_mem_used_mib"].max()) if w["gpu_mem_used_mib"].notna().any() else float("nan"),
            gpu_util_mean_exposure=float(ex["gpu_util_gpu_pct"].mean()) if ex["gpu_util_gpu_pct"].notna().any() else float("nan"),
        )
        # mean server-side durations per window, from the increase of each histogram's
        # _sum and _count counters
        for name in ("queue", "prefill", "decode", "ttft"):
            for label, lo, hi in (("exposure", t_exp0, t_exp1), ("run", 0.0, T)):
                dsum = _delta(tel, f"{name}_sum", lo, hi)
                dcnt = _delta(tel, f"{name}_count", lo, hi)
                out[f"server_{name}_mean_{label}_s"] = dsum / dcnt if dcnt and dcnt > 0 else float("nan")
        # queue drain: first time after the last long arrival with nothing waiting / running
        # (resolution = the telemetry interval; +inf if it never happens in the log)
        zero_w = post[post["waiting"] == 0]
        zero_r = post[(post["waiting"] == 0) & (post["running"] == 0)]
        out["queue_empty_after_arrival_s"] = (float(zero_w["t"].iloc[0]) - t_last_long
                                              if len(zero_w) else INF)
        out["engine_idle_after_arrival_s"] = (float(zero_r["t"].iloc[0]) - t_last_long
                                              if len(zero_r) else INF)
        at_end = tel[tel["t"] <= t_exp1].tail(1)
        if len(at_end):
            out["waiting_at_exposure_end"] = float(at_end["waiting"].iloc[0])
            out["running_at_exposure_end"] = float(at_end["running"].iloc[0])
    # a pair: the summary row and both RecoveryResult objects (report.py writes their
    # windows to recovery_windows.csv)
    return out, {"adjusted": rec, "raw": rec_raw}


# ---------------------------------------------------------------- paired effects

def paired_effects(summary: pd.DataFrame, metric: str, treat: str = "B_clustered",
                   base: str = BASE_ARM) -> pd.DataFrame:
    """Per matched block (seed, load, budget): treat - base and treat / base."""
    # one run per (block, arm), so "first" only unpacks the single value
    piv = summary.pivot_table(index=["budget", "load", "seed"], columns="arm", values=metric,
                              aggfunc="first")
    out = pd.DataFrame({"base": piv[base], "treat": piv[treat]})
    out["diff"] = out["treat"] - out["base"]
    out["ratio"] = out["treat"] / out["base"]
    out["metric"] = metric
    out["contrast"] = f"{treat} vs {base}"
    return out.reset_index()


def aggregate_effects(eff: pd.DataFrame) -> pd.DataFrame:
    """Across seed blocks per (budget, load). No p-values: with 3-5 blocks we report
    the per-seed spread and sign consistency instead."""
    rows = []
    for (budget, load), g in eff.groupby(["budget", "load"]):
        r = g["ratio"].to_numpy(dtype=float)
        d = g["diff"].to_numpy(dtype=float)
        fin = np.isfinite(r) & (r > 0)   # geometric mean only if EVERY block's ratio is usable
        rows.append({
            "budget": budget, "load": load, "metric": g["metric"].iloc[0],
            "contrast": g["contrast"].iloc[0], "n_blocks": int(len(g)),
            "base_mean": float(np.mean(g["base"])), "treat_mean": float(np.mean(g["treat"])),
            "diff_mean": float(np.mean(d)), "diff_min": float(np.min(d)), "diff_max": float(np.max(d)),
            "ratio_geomean": float(np.exp(np.mean(np.log(r[fin])))) if fin.all() and len(r) else float("nan"),
            "ratio_min": float(np.min(r)), "ratio_max": float(np.max(r)),
            "n_blocks_treat_worse": int(np.sum(d > 0)), "n_blocks_treat_better": int(np.sum(d < 0)),
            "n_nonfinite": int(np.sum(~np.isfinite(d))),
        })
    return pd.DataFrame(rows)


def two_stage_bootstrap(records: dict, *, treat: str, base: str, phase: str = "exposure",
                        col: str = "ttft_sched", q: float = 95.0, n_boot: int = 4000,
                        seed: int = 12345) -> dict:
    """Bootstrap the geometric-mean ratio and mean difference of a probe percentile.

    `records`: {seed_block: {arm: DataFrame of that run's requests}} for ONE (budget, load).
    Stage 1 resamples seed blocks with replacement. Stage 2, inside each drawn block,
    resamples probe DATASET IDS with replacement and takes every replay of a drawn id,
    using the same draw for both arms (probes are identical across arms). This keeps
    replay dependence and the pairing; it does NOT treat requests as IID.

    With only a handful of blocks the interval is coarse and should be read together
    with the per-seed values.
    """
    rng = np.random.default_rng(seed)
    blocks = sorted(records)   # sorted, so a given seed always gives the same draws
    prepared = {}
    for b in blocks:
        per_arm = {}
        for arm in (treat, base):
            df = records[b][arm]
            p = df[(df["role"] == "probe") & (df["phase"] == phase)]
            per_arm[arm] = {did: np.array([as_latency(x) for x in g[col]], dtype=float)
                            for did, g in p.groupby("dataset_id")}
        ids = sorted(set(per_arm[treat]) & set(per_arm[base]))
        prepared[b] = (ids, per_arm)

    def stat(vals: np.ndarray) -> float:
        """The statistic being bootstrapped: nearest-rank q-th percentile, misses as +inf."""
        return percentile_with_misses(vals, q)

    ratios, diffs = [], []
    for _ in range(n_boot):
        lr, dd = [], []
        for b in rng.choice(len(blocks), size=len(blocks), replace=True):   # stage 1: seed blocks
            ids, per_arm = prepared[blocks[b]]
            # stage 2: dataset ids, ONE draw used for both arms (keeps the pairing)
            draw = rng.choice(len(ids), size=len(ids), replace=True)
            t = stat(np.concatenate([per_arm[treat][ids[i]] for i in draw]))
            a = stat(np.concatenate([per_arm[base][ids[i]] for i in draw]))
            lr.append(np.log(t / a) if np.isfinite(t) and np.isfinite(a) and a > 0 and t > 0 else np.nan)
            dd.append(t - a if np.isfinite(t) and np.isfinite(a) else np.nan)
        # a non-finite percentile in any drawn block makes the whole replicate NaN; such
        # replicates are left out of the intervals (n_boot_nonfinite counts them for the ratio)
        ratios.append(np.exp(np.mean(lr)) if not np.any(np.isnan(lr)) else np.nan)
        diffs.append(np.mean(dd) if not np.any(np.isnan(dd)) else np.nan)
    ratios, diffs = np.array(ratios), np.array(diffs)
    ok = np.isfinite(ratios)
    def ci(x):
        """Central 95 % percentile interval of the replicates (numpy interpolation);
        [nan, nan] when there are none."""
        return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))] if len(x) else [float("nan")] * 2
    return {"n_blocks": len(blocks), "n_boot": n_boot, "n_boot_nonfinite": int((~ok).sum()),
            "ratio_ci95": ci(ratios[ok]), "diff_ci95": ci(diffs[np.isfinite(diffs)]),
            "ratio_boot_median": float(np.median(ratios[ok])) if ok.any() else float("nan")}
