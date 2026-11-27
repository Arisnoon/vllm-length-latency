"""Figures from raw logs and result tables (PNG + SVG + PDF).

  fig1_length_histogram   identical input-length distribution in A/B/C
  fig2_timeline_*         representative block (PREDECLARED: first seed, high load, each budget)
  timelines/...           the same timeline for EVERY matched block
  fig3_p95_ttft           P95 probe TTFT by arm, load, budget, with per-seed points
  fig4_recovery           recovery time, censored runs drawn as censored
  fig5_quality_deadline   completion, on-time, correct-and-on-time, EM, F1
  fig6_probe_ttft_decomposition  server-reported queue vs first-scheduled→first-token time of probes

No synthetic numbers: everything is read from the run directories and result tables.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as an
from . import data as dt
from . import plotstyle as ps
from .traces import ARMS, token_rate_profile

import matplotlib.pyplot as plt  # noqa: E402  (backend selected in plotstyle)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

REPRESENTATIVE_LOAD = "high"   # predeclared: first seed, high load, each budget


@dataclass
class Dirs:
    """Input and output directories of one experiment phase's figures."""
    runs: Path       # run directories of one experiment phase
    traces: Path     # trace manifests of that phase
    results: Path    # result tables of that phase
    out: Path        # where figures are written
    env: Path        # environment.json


def context(cfg: dict, dirs: Dirs, seeds: list[int]) -> dict:
    """Inputs shared by every figure: hardware string and vLLM version (from
    environment.json; placeholders if it is missing), model and dtype, the trace index
    with the size of the id pool, the seeds and the directories."""
    env = json.loads(dirs.env.read_text()) if dirs.env.exists() else {}
    idx = json.loads((dirs.traces / "index.json").read_text())
    # nvidia-smi query "name, memory.total, driver_version, pci.bus_id": the hardware
    # string below uses the first two fields
    gpu = (env.get("gpu", {}).get("nvidia_smi_query") or "GPU n/a").split(",")
    ids = set(idx["pool_ids"]["probe"]) | set(idx["pool_ids"]["bg_short"]) | set(idx["pool_ids"]["bg_long"])
    return {
        "hw": f"{gpu[0].strip()} {gpu[1].strip() if len(gpu) > 1 else ''}".strip(),
        "vllm": env.get("packages", {}).get("vllm", "?"),
        "model": cfg["model"]["hf_id"], "dtype": cfg["model"]["dtype"],
        "n_ids_pool": len(ids), "index": idx, "seeds": list(seeds), "dirs": dirs,
    }


def base_caption(ctx: dict) -> str:
    """Caption tail shared by all figures: hardware, vLLM version, model, dtype and task.

    The engine settings at the end (chunked prefill on, prefix caching off) are fixed
    text, not read from the config.
    """
    return (f"{ctx['hw']} · vLLM {ctx['vllm']} · {ctx['model']} ({ctx['dtype']}) · LongBench-E hotpotqa_e · "
            f"chunked prefill on, prefix caching off")


def kfmt(x, _=None):
    """Compact thousands (0, 5K, 10K): one style for the whole axis."""
    if x == 0:
        return "0"
    return f"{x / 1000:g}K"


# ------------------------------------------------------------------ fig 1

def fig1(cfg, ctx, out):
    """Figure 1: input-length histograms (short vs long) per load and arm for the first
    seed, read from the trace files; returns the written paths."""
    idx = ctx["index"]
    seed = ctx["seeds"][0]
    loads = list(cfg["workload"]["loads"])
    fig, axes = plt.subplots(len(loads), 3, figsize=(10.2, 2.5 * len(loads) + 0.5), sharex=True, sharey="row",
                             squeeze=False)
    all_tok = []
    data = {}
    for load in loads:
        for arm in ARMS:
            rows = dt.read_jsonl(ctx["dirs"].traces / f"s{seed}_{load}_{arm}.jsonl")
            data[(load, arm)] = rows
            all_tok += [r["n_prompt_tokens"] for r in rows]
    # 40 equal bins from 0 to the longest prompt rounded up to 1,000 tokens, same for all panels
    bins = np.linspace(0, math.ceil(max(all_tok) / 1000) * 1000, 41)
    for i, load in enumerate(loads):
        for j, arm in enumerate(ARMS):
            ax = axes[i, j]
            rows = data[(load, arm)]
            for group in ("short", "long"):
                v = [r["n_prompt_tokens"] for r in rows if r["group"] == group]
                ax.hist(v, bins=bins, color=ps.GROUP_COLOR[group], edgecolor=ps.SURFACE, linewidth=0.8,
                        label=f"{group} requests")
            n = len(rows)
            tot = sum(r["n_prompt_tokens"] for r in rows)
            uniq = len({r["dataset_id"] for r in rows})
            ax.set_title(f"{ps.ARM_LABEL[arm]} · {load} load", loc="left")
            ax.text(0.98, 0.95, f"{n} requests\n{uniq} unique ids\n{tot:,} input tokens",
                    transform=ax.transAxes, ha="right", va="top", fontsize=8.2, color=ps.INK)
            ax.set_xticks(np.arange(0, bins[-1] + 1, 5000))
            ax.xaxis.set_major_formatter(FuncFormatter(kfmt))
            if j == 0:
                ax.set_ylabel("requests")
            if i == len(loads) - 1:
                ax.set_xlabel("prompt tokens (chat template applied)")
    axes[0, 0].legend(loc="center right", handlelength=1.0)
    fig.suptitle("Same requests, same input tokens in every arm — only the arrival order differs",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.03, 1, 1))   # tight_layout reserves the suptitle itself
    ps.caption(fig, f"Trace seed {seed} (first seed, predeclared). Histograms of the three arms are identical by "
                    f"construction and verified by assertion for every seed block. {base_caption(ctx)}.", y=0.03)
    return ps.save(fig, out, "fig1_length_histogram")


# ------------------------------------------------------------------ fig 2 (timeline)

def timeline(cfg, ctx, seed, load, budget, out, name, summary):
    """Timeline figure of one matched block (seed, load, budget), one column per arm.

    Rows: scheduled input tokens per second, schedule-relative probe TTFT (log scale),
    requests waiting, KV-cache use; all against schedule time. The recovery outcome
    comes from `summary` (run_summary.csv). Returns the written paths, or None when a run
    directory of the block has no meta.json.
    """
    proto = cfg["analysis"]
    runs = {}
    for arm in ARMS:
        rd = ctx["dirs"].runs / f"s{seed}_b{budget}_{load}_{arm}"
        if not (rd / "meta.json").exists():
            return None
        meta, df = an.load_run(rd)
        runs[arm] = (meta, df, an.telemetry_frame(rd, meta["timing"]["t0_mono"]))
    tm = runs[ARMS[0]][0]["trace_meta"]
    t0e, t1e, tend, tll = tm["t_exposure_start"], tm["t_exposure_end"], tm["t_end_of_schedule"], tm["t_last_long_scheduled"]
    xmax = max(tend, max(m["timing"]["drained_at"] for m, _, _ in runs.values())) + 2
    win = 10.0   # bin width (s) of the token-rate row
    fig, axes = plt.subplots(4, 3, figsize=(11.5, 8.2), sharex=True, sharey="row",
                             gridspec_kw={"height_ratios": [1.0, 1.5, 1.0, 1.0]})
    ymax_ttft = 0.0
    thr_by_arm: dict = {}
    for j, arm in enumerate(ARMS):
        meta, df, tel = runs[arm]
        col = ps.ARM_COLOR[arm]
        rows = df.to_dict("records")
        prof = token_rate_profile(rows, win, tend)
        ax = axes[0, j]
        ax.bar(np.arange(len(prof)) * win + win / 2, np.array(prof) / win, width=win - 1.2, color=col)
        ax.set_title(ps.ARM_LABEL[arm], loc="left")
        ax.yaxis.set_major_formatter(FuncFormatter(kfmt))

        ax = axes[1, j]
        p = df[df["role"] == "probe"]
        ok = p[p["ttft_sched"].notna()]
        ax.scatter(ok["scheduled_at"], ok["ttft_sched"], s=14, color=col, marker=ps.ARM_MARKER[arm],
                   edgecolor=ps.SURFACE, linewidth=0.5, zorder=3)
        miss = p[p["ttft_sched"].isna()]
        # misses (no first token) are drawn as x at the largest finite TTFT so far (running
        # maximum over this arm and the arms already drawn)
        ymax_ttft = max(ymax_ttft, float(ok["ttft_sched"].max()) if len(ok) else 0.0)
        if len(miss):
            ax.scatter(miss["scheduled_at"], [ymax_ttft] * len(miss), s=20, marker="x", color=ps.INK, zorder=4)
        ps.log_axis(ax)

        s = summary[(summary.run_id == meta["run_id"])]
        rec_t = float(s["recovery_time_s"].iloc[0]) if len(s) else float("nan")
        recovered = bool(s["recovered"].iloc[0]) if len(s) else False
        # the grey line is the run's raw baseline median TTFT, not the recovery threshold
        # (that one applies to the length-adjusted signal)
        thr = float(s["baseline_median_ttft"].iloc[0]) if len(s) else float("nan")
        if not math.isnan(thr):
            ax.axhline(thr, color=ps.NEUTRAL, linewidth=1.0, zorder=1)
            thr_by_arm[arm] = thr

        if not tel.empty:
            axes[2, j].plot(tel["t"], tel["waiting"], color=col, linewidth=1.6)
            axes[3, j].plot(tel["t"], 100 * tel["kv_usage"], color=col, linewidth=1.6)
        for i in range(4):
            a = axes[i, j]
            a.axvspan(t0e, t1e, color="#f3f3f3", zorder=0, linewidth=0)
            a.axvline(tll, color=ps.INK, linewidth=1.0, zorder=2)
            if recovered:
                a.axvline(tll + rec_t, color=ps.INK2, linewidth=1.0, zorder=2)
            a.set_xlim(0, xmax)
        # Two label lines above the panel so they can never collide: the (shared) last-long
        # arrival on the first line, this arm's recovery outcome on the second, each ending at
        # the vertical line it names.
        top = axes[1, j]
        top.annotate("last long arrives", xy=(tll, 1.0), xycoords=("data", "axes fraction"),
                     xytext=(-3, 3), textcoords="offset points", ha="right", va="bottom", fontsize=7.5,
                     color=ps.INK)
        if recovered:
            top.annotate(f"recovered +{rec_t:.0f}s", xy=(tll + rec_t, 1.0), xycoords=("data", "axes fraction"),
                         xytext=(-3, 14), textcoords="offset points", ha="right", va="bottom", fontsize=7.5,
                         color=ps.INK2)
        else:
            top.annotate(f"not recovered within {proto['recovery']['horizon_s']:.0f}s", xy=(1.0, 1.0),
                         xycoords="axes fraction", xytext=(0, 14), textcoords="offset points",
                         ha="right", va="bottom", fontsize=7.5, color=ps.INK2)
        axes[0, j].text(t0e + 2, 0.97, "exposure", transform=axes[0, j].get_xaxis_transform(),
                        va="top", ha="left", fontsize=7.5, color=ps.INK2)
        axes[3, j].set_xlabel("schedule time (s)")
    if ARMS[-1] in thr_by_arm:   # direct label for the grey line, outside the last panel (never over points)
        axes[1, -1].annotate("baseline\nmedian", xy=(1.0, thr_by_arm[ARMS[-1]]), xycoords=("axes fraction", "data"),
                             xytext=(4, 0), textcoords="offset points", ha="left", va="center", fontsize=7.5,
                             color=ps.INK2, annotation_clip=False)
    axes[0, 0].set_ylabel("input tokens\nscheduled / s")
    axes[1, 0].set_ylabel("probe TTFT (s)\nlog scale")
    axes[2, 0].set_ylabel("requests\nwaiting")
    axes[3, 0].set_ylabel("KV cache\nused (%)")
    n_req = len(runs[ARMS[0]][1])
    n_ids = runs[ARMS[0]][1]["dataset_id"].nunique()
    fig.suptitle(f"Timeline — {load} load, max_num_batched_tokens={budget}, trace seed {seed}",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.035, 1, 1))
    ps.caption(fig, f"Row 1: scheduled input tokens per second in {win:.0f}s bins (the treatment). Row 2: one point per short probe, "
                    f"schedule-relative TTFT (same request at the same scheduled time in all three arms); × = no first token before "
                    f"the client timeout; grey line = this run's baseline median. Rows 3-4: vllm:num_requests_waiting and "
                    f"vllm:kv_cache_usage_perc sampled every {cfg['limits']['telemetry_interval_s']:g}s. Grey band = exposure phase. "
                    f"{n_req} requests, {n_ids} unique ids per arm. {base_caption(ctx)}.", y=0.035)
    return ps.save(fig, out, name)


# ------------------------------------------------------------------ fig 3 / 4 / 5 helpers

def cell_axes(cfg, title, ylabel, logy=False, figsize=(10.2, 3.6)):
    """A row of panels, one per (load, budget) cell, with the arms on the x axis and a
    shared y axis (log scale if `logy`). Returns (fig, axes, cells)."""
    budgets = sorted(cfg["workload"]["budgets"])
    loads = list(cfg["workload"]["loads"])
    cells = [(load, b) for load in loads for b in budgets]
    fig, axes = plt.subplots(1, len(cells), figsize=figsize, sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (load, b) in zip(axes, cells):
        ax.set_title(f"{load} load · budget {b}", loc="left")
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([ps.ARM_LABEL[a].replace(" ", "\n") for a in ARMS])
        ax.set_xlim(-0.6, len(ARMS) - 0.4)
        if logy:
            ps.log_axis(ax)
    axes[0].set_ylabel(ylabel)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    return fig, axes, cells


PAIR_LINE = "#d0d0d0"   # grey line joining the runs of one seed block across arms
SEED_DODGE = 0.12       # sideways offset between seed blocks, in arm units
MISS_Y = 0.97           # axes-fraction height at which a miss (+inf) is pinned


def seed_points(ax, g, metric, seeds, censor_col=None, horizon=None, summary="mean"):
    """Per-seed points joined across arms (pairing), plus a black summary tick per arm.

    Seed blocks are dodged sideways so near-equal values stay visible. `summary="mean"`
    labels the across-seed mean (omitted when any value is a miss); `summary="median"`
    labels the median with right-censored runs (`censor_col` False) counted as above
    `horizon`. A miss (+inf, e.g. a P95 beyond the client timeout) is never dropped: it is
    drawn hollow, pinned to the top edge of the panel, with a "> timeout" note.
    """
    piv = g.pivot_table(index="seed", columns="arm", values=metric, aggfunc="first").reindex(columns=list(ARMS))
    # dodge order: the given seeds first (in that order), then any other seed found in g
    order = [s for s in seeds if s in piv.index] + [s for s in piv.index if s not in seeds]
    dodge = {s: (i - (len(order) - 1) / 2) * SEED_DODGE for i, s in enumerate(order)}
    allv = g[metric].to_numpy(dtype=float)
    finite = allv[np.isfinite(allv)]
    if np.isinf(allv).any() and len(finite):
        # Headroom so pinned miss markers never sit on the largest finite points. Extending the
        # data limits (not set_ylim) keeps autoscaling, which is shared across sharey panels.
        top, bottom = float(finite.max()), float(finite.min())
        head = top * 4.0 if ax.get_yscale() == "log" else top + 0.35 * max(top - bottom, abs(top), 1e-9)
        ax.update_datalim([(0.0, head)])
    for seed in piv.index:
        y = piv.loc[seed].to_numpy(dtype=float)
        # pairing line; NaN breaks it at a miss instead of drawing to infinity
        ax.plot(np.arange(len(ARMS)) + dodge[seed], np.where(np.isfinite(y), y, np.nan),
                color=PAIR_LINE, linewidth=1.0, zorder=1)
    for k, arm in enumerate(ARMS):
        sub = g[g.arm == arm]
        n_miss = 0
        for _, r in sub.iterrows():
            x = k + dodge.get(r["seed"], 0.0)
            y = float(r[metric])
            if np.isinf(y):
                ax.plot([x], [MISS_Y], transform=ax.get_xaxis_transform(), linestyle="none",
                        marker=ps.ARM_MARKER[arm], markersize=8, markerfacecolor=ps.SURFACE,
                        markeredgecolor=ps.ARM_COLOR[arm], markeredgewidth=1.8, clip_on=False, zorder=5)
                n_miss += 1
            elif censor_col is not None and not bool(r[censor_col]):
                ax.scatter([x], [horizon], s=64, marker=ps.ARM_MARKER[arm], facecolor=ps.SURFACE,
                           edgecolor=ps.ARM_COLOR[arm], linewidth=1.8, zorder=3)
            else:
                ax.scatter([x], [y], s=64, marker=ps.ARM_MARKER[arm], color=ps.ARM_COLOR[arm],
                           edgecolor=ps.SURFACE, linewidth=1.5, zorder=3)
        if n_miss:
            ax.annotate("> timeout", xy=(k + 0.2, MISS_Y), xycoords=("data", "axes fraction"), xytext=(2, 0),
                        textcoords="offset points", va="center", ha="left", fontsize=7, color=ps.INK2)
        vals = sub[metric].to_numpy(dtype=float)
        if not len(vals):
            continue
        if summary == "median":
            if censor_col is not None:
                vals = np.where(sub[censor_col].astype(bool).to_numpy(), vals, np.inf)
            m = float(np.median(vals))
            text = f"{m:.0f}s" if np.isfinite(m) else f"> {horizon:g}s"
            m = m if np.isfinite(m) else float(horizon)
        elif np.all(np.isfinite(vals)):
            m = float(np.mean(vals))
            text = f"{m:.2f}" if m < 10 else f"{m:.1f}"
        else:
            continue
        ax.plot([k - 0.28, k + 0.28], [m, m], color=ps.INK, linewidth=2.0, zorder=4)
        ax.annotate(text, xy=(k + 0.3, m), xytext=(2, 0), textcoords="offset points",
                    va="center", ha="left", fontsize=8, color=ps.INK)


TITLE_BAND_IN = 0.30    # inches from the figure top to the legend row (the suptitle sits above it)
LEGEND_BAND_IN = 0.28   # inches for one legend row


def layout_with_legend(fig, handles, bottom: float, ncol=None) -> None:
    """tight_layout leaving one legend row under the figure title, then place the legend in
    that row (outside every panel, so it never covers data or value labels).
    Note: tight_layout itself already reserves room for the suptitle (matplotlib >= 3.8)."""
    h = fig.get_figheight()
    fig.tight_layout(rect=(0, bottom, 1, 1 - LEGEND_BAND_IN / h))
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.01, 1 - TITLE_BAND_IN / h),
               ncol=ncol or len(handles), fontsize=8, handlelength=1.6, columnspacing=1.8, borderaxespad=0.0)


def fig3(cfg, ctx, summary, out):
    """Figure 3 (primary outcome): P95 schedule-relative probe TTFT during exposure, one
    point per run, by arm in each (load, budget) cell, log scale; returns the paths."""
    metric = "probe_exposure_ttft_sched_p95"
    fig, axes, cells = cell_axes(cfg, "P95 time-to-first-token of short probes during exposure (schedule-relative)",
                                 "P95 probe TTFT (s), log scale", logy=True)
    for ax, (load, b) in zip(axes, cells):
        g = summary[(summary.load == load) & (summary.budget == b)]
        seed_points(ax, g, metric, ctx["seeds"])
    n_probe = int(summary["probe_exposure_n"].median()) if len(summary) else 0
    handles = [Line2D([], [], color=ps.INK, linewidth=2, label="mean over seed blocks"),
               Line2D([], [], color=PAIR_LINE, linewidth=1, label="same seed block (paired)")]
    layout_with_legend(fig, handles, bottom=0.06)
    ps.caption(fig, f"One point per run = P95 over {n_probe} probe requests (identical probes at identical scheduled times in "
                    f"A/B/C; misses would count as +inf). Seed blocks: {ctx['seeds']}. Probes drawn from "
                    f"{len(ctx['index']['pool_ids']['probe'])} unique short ids (replayed; replays are not independent). "
                    f"{base_caption(ctx)}.", y=0.06)
    return ps.save(fig, out, "fig3_p95_ttft")


def fig4(cfg, ctx, summary, out):
    """Figure 4: recovery time per run by arm in each cell. Censored runs are drawn hollow
    at the horizon and the median label counts them as above it; returns the paths."""
    rc = cfg["analysis"]["recovery"]
    H = rc["horizon_s"]
    # earliest possible recovery time: confirmation at the end of the `consecutive`-th window
    floor = rc["consecutive"] * rc["window_s"]
    fig, axes, cells = cell_axes(cfg, "Recovery time of short-probe latency after the last long prompt arrives",
                                 "seconds after last long arrival", figsize=(11.0, 3.8))
    for ax, (load, b) in zip(axes, cells):
        g = summary[(summary.load == load) & (summary.budget == b)]
        ax.axhline(H, color=ps.NEUTRAL, linewidth=1.0, zorder=0)
        ax.axhline(floor, color=ps.NEUTRAL, linewidth=1.0, linestyle=(0, (3, 3)), zorder=0)
        seed_points(ax, g, "recovery_time_s", ctx["seeds"], censor_col="recovered", horizon=H, summary="median")
        ax.set_ylim(0, H * 1.1)
        ax.set_yticks(np.arange(0, H + 1, 20))
    # direct labels for the two reference lines, outside the last panel (never over data)
    for y, text in ((H, "horizon"), (floor, f"earliest\npossible\n({rc['consecutive']} × {rc['window_s']:.0f}s)")):
        axes[-1].annotate(text, xy=(1.0, y), xycoords=("axes fraction", "data"), xytext=(4, 0),
                          textcoords="offset points", ha="left", va="center", fontsize=7.6, color=ps.INK2,
                          annotation_clip=False)
    handles = [Line2D([], [], linestyle="none", marker="o", markersize=7, color=ps.NEUTRAL,
                      markeredgecolor=ps.SURFACE, label="recovered (time it was confirmed)"),
               Line2D([], [], linestyle="none", marker="o", markersize=7, markerfacecolor=ps.SURFACE,
                      markeredgecolor=ps.NEUTRAL, markeredgewidth=1.8,
                      label=f"not recovered within {H:.0f}s (drawn at {H:.0f})"),
               Line2D([], [], color=ps.INK, linewidth=2, label="median of seed blocks"),
               Line2D([], [], color=PAIR_LINE, linewidth=1, label="same seed block")]
    layout_with_legend(fig, handles, bottom=0.07)
    ps.caption(fig, f"Recovered = median length-adjusted probe TTFT ≤ {rc['tolerance']:.2f} × the run's own baseline for "
                    f"{rc['consecutive']} consecutive {rc['window_s']:.0f}s windows (≥ {rc['min_probes']} probes each); the "
                    f"time shown is when that is confirmed (end of the third window), not back-dated, so "
                    f"{floor:.0f}s is the earliest possible value. Median label: not-recovered runs count as > {H:.0f}s. "
                    f"Seed blocks: {ctx['seeds']}. {base_caption(ctx)}.", y=0.07)
    return ps.save(fig, out, "fig4_recovery")


def fig5(cfg, ctx, summary, out):
    """Figure 5: completion, on-time, correct-and-on-time, EM and F1 fractions per run,
    one row per measure, by arm in each cell; returns the paths."""
    D = cfg["analysis"]["deadline_s"]
    measures = [("completion_frac", "completed"), ("on_time_frac", f"on time (E2E ≤ {D:g}s)"),
                ("correct_on_time_frac", "correct (EM) and on time"), ("em_all", "exact match"),
                ("f1_all", "F1 (LongBench)")]
    budgets = sorted(cfg["workload"]["budgets"])
    loads = list(cfg["workload"]["loads"])
    cells = [(load, b) for load in loads for b in budgets]
    fig, axes = plt.subplots(len(measures), len(cells), figsize=(10.2, 9.4), sharex=True, sharey="row",
                             squeeze=False)
    for i, (metric, label) in enumerate(measures):
        for j, (load, b) in enumerate(cells):
            ax = axes[i, j]
            g = summary[(summary.load == load) & (summary.budget == b)]
            seed_points(ax, g, metric, ctx["seeds"])
            ax.set_xticks(range(len(ARMS)))
            ax.set_xticklabels([ps.ARM_LABEL[a].replace(" ", "\n") for a in ARMS])
            ax.set_xlim(-0.6, len(ARMS) - 0.25)
            if i == 0:
                ax.set_title(f"{load} load · budget {b}", loc="left")
            if j == 0:
                ax.set_ylabel(label)
        vmin, vmax = float(summary[metric].min()), float(summary[metric].max())
        pad = max(0.02, 0.15 * (vmax - vmin))
        # rows share y (sharey="row"), so this sets the whole row: zoomed to the data,
        # clamped to [0, 1], with a hair of headroom so points at 1.0 are not clipped
        axes[i, 0].set_ylim(max(0.0, vmin - pad), min(1.0, vmax + pad) + 0.004)
    fig.suptitle("Completion, deadlines and answer quality — all scheduled requests",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.045, 1, 1))
    n_req = int(summary["n_requests"].median()) if len(summary) else 0
    ps.caption(fig, f"Fractions of ALL scheduled requests in a run (probes + background; failures count as misses). Deadline is "
                    f"schedule-relative end-to-end time. Black tick = mean over seed blocks {ctx['seeds']}; grey lines join runs of "
                    f"the same seed block. Median {n_req} requests per run. Y-axes are zoomed per row. {base_caption(ctx)}.", y=0.045)
    return ps.save(fig, out, "fig5_quality_deadline")


def fig6(cfg, ctx, summary, out):
    """Server-reported split of probe TTFT during exposure: time in vLLM's waiting queue
    vs time from first scheduling to first token (vLLM's per-request field; it includes
    sharing engine steps with other requests' chunks, so it is not pure GPU compute)."""
    if "probe_exposure_server_queue_p95" not in summary or summary["probe_exposure_server_queue_p95"].isna().all():
        return None
    measures = [("probe_exposure_server_queue_p95", "P95 server queue\ntime (s)"),
                ("probe_exposure_server_prefill_p95", "P95 first scheduled\n→ first token (s)"),
                ("probe_exposure_ttft_req_p95", "P95 client\nTTFT (s)")]
    budgets = sorted(cfg["workload"]["budgets"])
    loads = list(cfg["workload"]["loads"])
    cells = [(load, b) for load in loads for b in budgets]
    fig, axes = plt.subplots(len(measures), len(cells), figsize=(10.2, 7.4), sharex=True, sharey="row",
                             squeeze=False)
    for i, (metric, label) in enumerate(measures):
        for j, (load, b) in enumerate(cells):
            ax = axes[i, j]
            g = summary[(summary.load == load) & (summary.budget == b)]
            seed_points(ax, g, metric, ctx["seeds"])
            ax.set_xticks(range(len(ARMS)))
            ax.set_xticklabels([ps.ARM_LABEL[a].replace(" ", "\n") for a in ARMS])
            ax.set_xlim(-0.6, len(ARMS) - 0.25)
            if i == 0:
                ax.set_title(f"{load} load · budget {b}", loc="left")
            if j == 0:
                ax.set_ylabel(label)
        axes[i, 0].set_ylim(bottom=0)
    fig.suptitle("Where the short probes' first-token time goes during exposure (server-reported)",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    ps.caption(fig, "vLLM 0.34 per-request metrics (--enable-per-request-metrics), engine-core timestamps: queue = first "
                    "scheduling − arrival in the engine; first scheduled → first token = vLLM's time_to_first_token_ms "
                    "(first output token − first scheduling). The latter includes time spent sharing engine steps with other "
                    "requests' chunks, so it is not pure GPU compute. Client TTFT is measured from the HTTP send. One point per "
                    f"run (P95 over its exposure probes); black tick = mean over seed blocks {ctx['seeds']}. P95s of the parts "
                    f"do not add up to the P95 of the whole. {base_caption(ctx)}.", y=0.05)
    return ps.save(fig, out, "fig6_probe_ttft_decomposition")


def make_all(cfg: dict, dirs: Dirs, seeds: list[int]) -> list[Path]:
    """Render every figure. Returns the written paths."""
    ps.apply_style()
    ctx = context(cfg, dirs, seeds)
    summary = pd.read_csv(dirs.results / "run_summary.csv")
    made: list = [fig1(cfg, ctx, dirs.out)]
    for budget in sorted(cfg["workload"]["budgets"]):
        made.append(timeline(cfg, ctx, seeds[0], REPRESENTATIVE_LOAD, budget, dirs.out,
                             f"fig2_timeline_{REPRESENTATIVE_LOAD}_b{budget}", summary))
    # one timeline per (budget, load, seed) present in the summary; a figure function that
    # returns None (missing run directory, no server timings) is filtered out below
    for (budget, load, seed), _ in summary.groupby(["budget", "load", "seed"]):
        made.append(timeline(cfg, ctx, int(seed), load, int(budget), dirs.out / "timelines",
                             f"timeline_s{seed}_{load}_b{budget}", summary))
    made += [fig3(cfg, ctx, summary, dirs.out), fig4(cfg, ctx, summary, dirs.out),
             fig5(cfg, ctx, summary, dirs.out), fig6(cfg, ctx, summary, dirs.out)]
    return [p for group in made if group for p in group]
