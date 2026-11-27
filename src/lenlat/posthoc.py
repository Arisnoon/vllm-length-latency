"""POST HOC diagnostics for the main experiment.

Everything in this module was chosen after the main results had been seen
(2026-11-27, after the matrix finished at 22:05). None of it replaces a predeclared
outcome of protocol.md section 7. These analyses check or explain those outcomes.
Tables go to results/posthoc/ and figures to figures/posthoc/. Every table title and
caption says "post hoc".

Naming. vLLM 0.34 per-request metrics, engine-core monotonic clock:
  queue                    = first scheduling - entering the scheduler queue
  first scheduled -> first token = first output token - first scheduling.
    vLLM calls this "prefill time". It also contains time spent sharing engine
    steps with other requests' chunks, so it is not pure GPU compute.
  residual                 = client TTFT - queue - (first scheduled -> first token):
                             HTTP, chat template, tokenization, IPC, output
                             processing, streaming.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as an
from . import calibration as cb
from . import plotstyle as ps
from .recovery import as_latency, fit_baseline_length_model, length_adjusted, median_with_misses

ARMS = ("A_distributed", "B_clustered", "C_shuffled")
IDLE_SLOW_S = 2.0          # GPU clock-down threshold seen on this machine (protocol amendment 15:05)
BACKLOG_BUSY_TOKENS = 35_000   # > two of the longest prompts (17,425): not explainable by in-flight prefills
MIN_BUSY_S = 20.0              # a service rate is only estimated over a saturated stretch at least this long


def completed_runs(stage_dir: Path) -> dict[tuple[int, int, str, str], Path]:
    """{(seed, budget, load, arm): run_dir} for the completed runs of a stage."""
    out = {}
    for rd in an.list_runs(stage_dir):
        meta = json.loads((rd / "meta.json").read_text())
        out[(int(meta["seed"]), int(meta["budget"]), str(meta["load"]), str(meta["arm"]))] = rd
    return out


# ---------------------------------------------------------------- 1. where the tail probe's time goes

def tail_decomposition(df: pd.DataFrame, q: float = 95.0) -> dict:
    """Decompose the exposure probe that IS the P95 (nearest rank, same rule as the
    primary outcome), and the probes at or above it, into queue / first scheduled ->
    first token / residual / dispatch lag. Per request, not by subtracting percentiles."""
    p = df[(df["role"] == "probe") & (df["phase"] == "exposure")].copy()
    p["lat"] = p["ttft_sched"].map(as_latency)
    p["resid"] = p["ttft_req"] - p["server_queue_s"] - p["server_prefill_s"]
    p["lag"] = p["ttft_sched"] - p["ttft_req"]   # = dispatch lag (actual minus planned send)
    n = len(p)
    # 1-based nearest rank, the same index as recovery.percentile_with_misses
    rank = max(1, min(n, int(math.ceil(q / 100.0 * n))))
    # stable sort: tied latencies keep schedule order, so the chosen probe is deterministic
    order = p.sort_values("lat", kind="mergesort")
    k = order.iloc[rank - 1]
    tail = order.iloc[rank - 1:]
    share = tail["server_queue_s"] / tail["ttft_req"]
    return {
        "n_exposure_probes": int(n), "p95_rank": int(rank),
        "p95_ttft_sched_s": float(k["ttft_sched"]), "p95_probe_occ_id": str(k["occ_id"]),
        "p95_probe_queue_s": float(k["server_queue_s"]),
        "p95_probe_sched_to_first_token_s": float(k["server_prefill_s"]),
        "p95_probe_residual_s": float(k["resid"]), "p95_probe_dispatch_lag_s": float(k["lag"]),
        "tail_n": int(len(tail)),
        "tail_queue_share_min": float(share.min()), "tail_queue_share_median": float(share.median()),
        "exposure_queue_share_of_ttft_sum": float(p["server_queue_s"].sum() / p["ttft_req"].sum()),
        "exposure_residual_median_ms": 1e3 * float(p["resid"].median()),
        "exposure_residual_max_ms": 1e3 * float(p["resid"].max()),
    }


# ---------------------------------------------------------------- 2. deadline accounting in integers

def deadline_counts(df: pd.DataFrame, deadline_s: float) -> dict:
    """Integer counts (denominators explicit). On time = ok and schedule-relative E2E <= D."""
    on_time = df["ok"].astype(bool) & (df["e2e_sched"].map(as_latency) <= deadline_s)
    em = df["em"].astype(bool)
    pr = df["role"] == "probe"
    late = pr & ~on_time
    out = {
        "n_probe": int(pr.sum()), "probe_em": int((pr & em).sum()),
        "probe_on_time": int((pr & on_time).sum()),
        "probe_correct_on_time": int((pr & on_time & em).sum()),
        "probe_late": int(late.sum()), "probe_late_and_correct": int((late & em).sum()),
        "n_all": int(len(df)), "all_correct_on_time": int((on_time & em).sum()),
        "all_on_time": int(on_time.sum()),
    }
    for ph in ("baseline", "exposure", "recovery"):
        m = pr & (df["phase"] == ph)
        out[f"probe_{ph}_n"] = int(m.sum())
        out[f"probe_{ph}_late"] = int((m & ~on_time).sum())
    return out


def paired_deadline_losses(counts: pd.DataFrame) -> pd.DataFrame:
    """Per matched block: correct-on-time probe answers lost vs A (integers first;
    percentage points and relative loss computed from the integers)."""
    rows = []
    for (seed, budget, load), g in counts.groupby(["seed", "budget", "load"]):
        g = g.set_index("arm")
        if not set(ARMS) <= set(g.index):
            continue
        a = g.loc["A_distributed"]
        for treat in ("B_clustered", "C_shuffled"):
            t = g.loc[treat]
            lost = int(a["probe_correct_on_time"] - t["probe_correct_on_time"])
            rows.append({
                "seed": seed, "budget": budget, "load": load, "contrast": f"{treat} vs A_distributed",
                "n_probe": int(a["n_probe"]), "A_correct_on_time": int(a["probe_correct_on_time"]),
                "treat_correct_on_time": int(t["probe_correct_on_time"]), "lost": lost,
                "lost_pp": 100.0 * lost / int(a["n_probe"]),
                "lost_relative": lost / int(a["probe_correct_on_time"]) if a["probe_correct_on_time"] else np.nan,
                "treat_late": int(t["probe_late"]), "treat_late_exposure": int(t["probe_exposure_late"]),
                "treat_late_recovery": int(t["probe_recovery_late"]),
                "treat_late_and_correct": int(t["probe_late_and_correct"]),
            })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 3. are the outputs the same?

def output_identity(dfs: dict[str, pd.DataFrame]) -> list[dict]:
    """Responses that differ between arms for the same occurrence id (same prompt, same
    planned time), per role/group. Input: {arm: requests DataFrame} of one block."""
    idx = {a: d.set_index("occ_id") for a, d in dfs.items()}
    A = idx["A_distributed"]
    # A missing response (a request that failed before any content) never compares equal,
    # so it counts as a difference, even when the request failed in both arms.
    rows = []
    for (role, group), g in A.groupby(["role", "group"]):
        ids = g.index
        r = {"role": role, "group": group, "n": int(len(ids))}
        for x, y in (("A_distributed", "B_clustered"), ("A_distributed", "C_shuffled"),
                     ("B_clustered", "C_shuffled")):
            r[f"differ_{x[0]}{y[0]}"] = int((idx[x].loc[ids, "response_text"] != idx[y].loc[ids, "response_text"]).sum())
        r["identical_all_three"] = int(((idx["A_distributed"].loc[ids, "response_text"] == idx["B_clustered"].loc[ids, "response_text"])
                                        & (idx["A_distributed"].loc[ids, "response_text"] == idx["C_shuffled"].loc[ids, "response_text"])).sum())
        rows.append(r)
    return rows


# ---------------------------------------------------------------- 4. recovery windows, annotated

def recovery_window_table(run_dir: Path, proto: dict) -> pd.DataFrame:
    """The predeclared recovery windows of one run (exactly as summarize_run computes
    them). Each window is annotated with three things:

    - the number of probes the server reports as queued > 50 ms;
    - the number of probes sent after > 2 s of client-observed idleness;
    - the median first scheduled -> first token time of all probes in the window."""
    summary, recs = an.summarize_run(run_dir, proto)
    meta, df = an.load_run(run_dir)
    rec = recs["adjusted"]
    tll = meta["trace_meta"]["t_last_long_scheduled"]
    gaps = an.idle_gaps(df)
    pr = df[df["role"] == "probe"]
    rows = []
    for w in rec.windows:
        lo, hi = tll + w["start_s"], tll + w["end_s"]
        inw = pr[(pr["scheduled_at"] >= lo) & (pr["scheduled_at"] < hi)]
        g = gaps[inw.index]
        rows.append({
            "run_id": meta["run_id"], "seed": meta["seed"], "budget": meta["budget"], "load": meta["load"],
            "arm": meta["arm"], "window": w["index"], "start_s": w["start_s"], "end_s": w["end_s"],
            "n_probes": w["n_probes"], "valid": w["valid"],
            "median_ratio": w["median_ttft_s"] / rec.baseline_median_s if w["n_probes"] else np.nan,
            "threshold_ratio": rec.threshold_s / rec.baseline_median_s,
            "above_threshold": bool(w["valid"] and not w["below_threshold"]),
            "n_queued_gt_50ms": int((inw["server_queue_s"] > an.QUEUE_CLEAR_S).sum()),
            "n_idle_gt_2s": int((g > IDLE_SLOW_S).sum()),
            "median_sched_to_first_token_s": float(inw["server_prefill_s"].median()) if len(inw) else np.nan,
            "run_recovered": bool(summary["recovered"]), "run_recovery_time_s": float(summary["recovery_time_s"]),
        })
    return pd.DataFrame(rows)


def quiet_phase_noise(run_dir: Path, proto: dict) -> list[float]:
    """Rule 10's noise measure, applied post hoc to a MAIN run: window medians of the
    length-adjusted probe TTFT in the probe-only parts (baseline after the skip, second
    half of recovery), divided by their run median. This is the same computation as
    calibration.stability_checks, duplicated here: keep the two in sync."""
    rc = proto["recovery"]
    meta, df = an.load_run(run_dir)
    tm = meta["trace_meta"]
    t1e, tend = tm["t_exposure_end"], tm["t_end_of_schedule"]
    p = df[df["role"] == "probe"]
    base = p[(p["phase"] == "baseline") & (p["scheduled_at"] >= rc["baseline_skip_s"])]
    model = fit_baseline_length_model(base["n_prompt_tokens"].tolist(), base["ttft_sched"].tolist())
    quiet = p[((p["phase"] == "baseline") & (p["scheduled_at"] >= rc["baseline_skip_s"]))
              | (p["scheduled_at"] >= t1e + (tend - t1e) / 2)].copy()
    quiet["adj"] = length_adjusted(model, quiet["n_prompt_tokens"].tolist(), quiet["ttft_sched"].tolist())
    # windows on absolute schedule time (not anchored at the last long arrival); windows
    # with fewer than min_probes probes are skipped
    quiet["w"] = (quiet["scheduled_at"] // rc["window_s"]).astype(int)
    meds = np.array([median_with_misses(g["adj"].tolist()) for _, g in quiet.groupby("w")
                     if len(g) >= rc["min_probes"]], dtype=float)
    return (meds / np.median(meds)).tolist()


def rule10_value(rel: list[float]) -> dict:
    """Rule 10's tolerance formula applied to relative window medians `rel`.

    s = 1.4826 * MAD(rel) / median(rel) (robust relative spread), and the rule value is
    min(TOL_CAP, max(TOL_FLOOR, 1 + TOL_NOISE_MULTIPLIER * s)) rounded up to TOL_STEP,
    with the constants of `calibration`. Also returns the number of windows, the share of
    windows above 1.10 and above 1.25, and the largest value.
    """
    rel = np.asarray(rel, dtype=float)
    s = float(1.4826 * np.median(np.abs(rel - np.median(rel))) / np.median(rel))
    value = min(cb.TOL_CAP, max(cb.TOL_FLOOR, cb._ceil_to(1 + cb.TOL_NOISE_MULTIPLIER * s, cb.TOL_STEP)))
    return {"n_windows": int(len(rel)), "robust_rel_spread": s, "rule_value": float(value),
            "share_windows_above_1.10": float((rel > 1.10).mean()),
            "share_windows_above_1.25": float((rel > 1.25).mean()), "max_rel": float(rel.max())}


# ---------------------------------------------------------------- 5. request-level backlog

def backlog_series(df: pd.DataFrame, t_grid: np.ndarray) -> pd.DataFrame:
    """REQUEST-LEVEL progress, not chunk-level: a request's whole prompt is counted as
    'arrived' at its planned send time and as 'done' at its first content token. vLLM 0.34
    exports no chunk-level progress (its prompt-token counters are also credited at
    prefill completion), so backlog = arrived - done overstates the true outstanding
    prefill work by the already-processed part of in-flight prefills, and the curve
    moves in steps."""
    tok = df["n_prompt_tokens"].to_numpy(float)

    def cumulative_at(times: np.ndarray) -> np.ndarray:
        """Cumulative prompt tokens of the requests whose event time is <= each grid time
        (an event at +inf never counts)."""
        order = np.argsort(times, kind="mergesort")
        cum = np.cumsum(tok[order])
        k = np.searchsorted(times[order], t_grid, side="right")      # events with time <= t
        return np.where(k > 0, cum[np.maximum(k - 1, 0)], 0.0)

    arrived = cumulative_at(df["scheduled_at"].to_numpy(float))
    done = cumulative_at(df["first_content_at"].map(as_latency).to_numpy(float))   # misses = +inf, never done
    return pd.DataFrame({"t": t_grid, "arrived": arrived, "done": done, "backlog": arrived - done})


def service_check(df: pd.DataFrame, meta: dict, capacity: float, dt: float = 0.25) -> dict:
    """Fluid-queue check of the backlog explanation (post hoc):
    service rate = slope of request-level 'done' tokens over the busy interval (backlog
    above BACKLOG_BUSY_TOKENS); predicted drain after the last long arrival =
    backlog at that moment / (service rate - probe arrival rate after it)."""
    tm = meta["trace_meta"]
    tll, tend = tm["t_last_long_scheduled"], tm["t_end_of_schedule"]
    grid = np.arange(0.0, float(meta["timing"]["drained_at"]) + dt, dt)
    s = backlog_series(df, grid)
    # the step curve is sampled every dt seconds; values between grid points are linear
    # interpolations of those samples
    out = {"peak_backlog_tokens": float(s["backlog"].max()),
           "t_peak_backlog_s": float(s.loc[s["backlog"].idxmax(), "t"]),
           "backlog_at_last_long_arrival": float(np.interp(tll + 1e-6, s["t"], s["backlog"]))}
    # the contiguous stretch around the peak with backlog >= BACKLOG_BUSY_TOKENS (engine saturated)
    above = (s["backlog"] >= BACKLOG_BUSY_TOKENS).to_numpy()
    i_peak = int(s["backlog"].to_numpy().argmax())
    busy = None
    if above[i_peak]:
        lo = i_peak
        while lo > 0 and above[lo - 1]:
            lo -= 1
        hi = i_peak
        while hi < len(above) - 1 and above[hi + 1]:
            hi += 1
        busy = s.iloc[lo:hi + 1]
    if busy is not None and float(busy["t"].iloc[-1] - busy["t"].iloc[0]) >= MIN_BUSY_S:
        t1, t2 = float(busy["t"].iloc[0]), float(busy["t"].iloc[-1])
        d1, d2 = (float(np.interp(t, s["t"], s["done"])) for t in (t1, t2))
        rate = (d2 - d1) / (t2 - t1) if t2 > t1 else np.nan
        # new probe work arriving after the last long competes with draining the backlog
        probes_after = df[(df["role"] == "probe") & (df["scheduled_at"] > tll) & (df["scheduled_at"] <= tend)]
        probe_rate = float(probes_after["n_prompt_tokens"].sum()) / (tend - tll)
        # in the fluid model the backlog only drains if service outpaces that inflow
        pred = out["backlog_at_last_long_arrival"] / (rate - probe_rate) if rate > probe_rate else np.inf
        out.update(busy_start_s=t1, busy_end_s=t2, busy_duration_s=t2 - t1,
                   service_rate_tok_s=rate, calibrated_capacity_tok_s=float(capacity),
                   service_over_capacity=rate / capacity, probe_rate_after_last_long_tok_s=probe_rate,
                   predicted_drain_after_last_long_s=float(pred))
    else:
        out.update(busy_start_s=np.nan, busy_end_s=np.nan,
                   busy_duration_s=(float(busy["t"].iloc[-1] - busy["t"].iloc[0]) if busy is not None else 0.0),
                   service_rate_tok_s=np.nan,
                   calibrated_capacity_tok_s=float(capacity), service_over_capacity=np.nan,
                   probe_rate_after_last_long_tok_s=np.nan, predicted_drain_after_last_long_s=np.nan)
    return out


def fig_backlog(runs: dict, budgets: list[int], seeds: list[int], out_dir: Path, base_caption: str,
                show_seed: int) -> list[Path]:
    """Post hoc figure: request-level backlog (all seeds) and per-probe server queue time
    (one seed) at high load, A/B/C, per token budget."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    ps.apply_style()
    fig, axes = plt.subplots(2, len(budgets), figsize=(11.0, 6.6), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.0, 1.0]}, squeeze=False)
    tll_any = None
    for j, b in enumerate(budgets):
        ax0, ax1 = axes[0, j], axes[1, j]
        for arm in ARMS:
            col = ps.ARM_COLOR[arm]
            for seed in seeds:
                rd = runs.get((seed, b, "high", arm))
                if rd is None:
                    continue
                meta, df = an.load_run(rd)
                grid = np.arange(0.0, float(meta["timing"]["drained_at"]) + 0.5, 0.5)
                s = backlog_series(df, grid)
                ax0.plot(s["t"], s["backlog"] / 1000.0, color=col, linewidth=1.4 if seed == show_seed else 0.9,
                         alpha=1.0 if seed == show_seed else 0.55,
                         label=ps.ARM_LABEL[arm] if seed == show_seed else None)
                tm = meta["trace_meta"]
                tll_any = tm["t_last_long_scheduled"]
                if seed == show_seed:
                    p = df[df["role"] == "probe"]
                    ax1.scatter(p["scheduled_at"], p["server_queue_s"], s=13, color=col, marker=ps.ARM_MARKER[arm],
                                edgecolor=ps.SURFACE, linewidth=0.5, zorder=3, label=ps.ARM_LABEL[arm])
        for ax in (ax0, ax1):
            # exposure band of the main protocol (baseline 60 s, exposure 240 s), hard-coded
            ax.axvspan(60.0, 300.0, color="#f3f3f3", zorder=0, linewidth=0)
            # last-long line from the last run loaded: identical for the arms of a block,
            # but jitter makes it differ slightly between seeds
            if tll_any is not None:
                ax.axvline(tll_any, color=ps.INK, linewidth=1.0, zorder=2)
        ax0.set_title(f"high load · budget {b}", loc="left")
        ax0.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}k"))
        ax1.set_xlabel("schedule time (s)")
        ax0.text(tll_any - 2, 0.97, "last long arrives", transform=ax0.get_xaxis_transform(), ha="right",
                 va="top", fontsize=7.5, color=ps.INK)
    top = max(ax.get_ylim()[1] for ax in axes[0])
    axes[0, 0].set_ylim(top=top * 1.12)          # headroom so the "last long arrives" label clears the peak
    axes[0, 0].set_ylabel("backlog, input tokens\n(arrived − first token seen)")
    axes[1, 0].set_ylabel(f"probe server queue (s)\nseed {show_seed}")
    axes[0, -1].legend(loc="upper left", fontsize=8)
    fig.suptitle("Post hoc: request-level backlog and probe queueing, high load", x=0.01, ha="left",
                 fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    ps.caption(fig, "POST HOC diagnostic, chosen after the main results were seen. Row 1: input tokens that have arrived "
                    "(planned send time) minus input tokens of requests whose first content token has been seen. "
                    "Request-level, not chunk-level: a prompt counts as done only when its first token appears, so the "
                    "curve moves in steps and overstates the outstanding prefill work by the processed part of in-flight "
                    "prefills (one long prompt ≈ 16k tokens). It is not a continuous GPU processing rate. Thick line = "
                    f"seed {show_seed}, thin = other seed blocks. Row 2: vLLM-reported queue time (first scheduling − "
                    "arrival in the engine) per short probe. Grey band = exposure. " + base_caption + ".", y=0.05)
    return ps.save(fig, out_dir, "figP1_backlog_high_load")
