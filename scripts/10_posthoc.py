#!/usr/bin/env python3
"""POST HOC diagnostics, chosen after the main results were seen (see lenlat.posthoc).

    uv run python scripts/10_posthoc.py --stage main

Writes results/posthoc/*.csv, results/posthoc/posthoc.md and figures/posthoc/. None of
it changes or replaces a predeclared outcome (protocol.md section 7). These checks
explain those outcomes or test their stated mechanism.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat import analysis as an  # noqa: E402
from lenlat import posthoc as ph  # noqa: E402
from lenlat.config import load_config  # noqa: E402

HEADER = ("> **POST HOC.** Everything in this file was chosen after the main results had been seen. "
          "It checks or explains the predeclared outcomes in `results/main/tables.md`; it never replaces "
          "them. Integers are counts with their denominators; percentages are computed from the integers.\n")


def md_table(df: pd.DataFrame, floatfmt: str = "{:.3f}") -> str:
    """Render `df` as a Markdown table; floats use `floatfmt` and NaN becomes an empty cell."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("" if np.isnan(v) else floatfmt.format(v))
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def main() -> int:
    """Compute the post hoc diagnostics for the completed runs of a stage (default main).

    Reads the run directories under runs/<stage>/, configs/study.yaml (always this
    file), results/pilot/derived_parameters.json (calibrated capacity),
    results/<stage>/run_summary.csv and environment.json. Writes eight CSV files and
    posthoc.md to results/posthoc/ and figP1_backlog_high_load (PNG, SVG, PDF) to
    figures/posthoc/, whatever the stage. Returns 1 if there is no completed run, else 0.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="main")
    ap.add_argument("--show-seed", type=int, default=None, help="seed block drawn thick in the figure")
    a = ap.parse_args()
    cfg = load_config(ROOT / "configs" / "study.yaml")
    proto = cfg["analysis"]
    D = float(proto["deadline_s"])
    out = ROOT / "results" / "posthoc"
    fig_dir = ROOT / "figures" / "posthoc"
    out.mkdir(parents=True, exist_ok=True)
    runs = ph.completed_runs(ROOT / "runs" / a.stage)
    if not runs:
        print("no completed runs", file=sys.stderr)
        return 1
    # calibrated mix capacity per budget (tok/s) from the pilot, the reference for service_check
    derived = json.loads((ROOT / "results" / "pilot" / "derived_parameters.json").read_text())
    capacity = {int(k): float(v) for k, v in derived["capacity_tok_per_s"].items()}
    seeds = sorted({k[0] for k in runs})
    budgets = sorted({k[1] for k in runs})

    tails, counts, services, windows, noise_rows = [], [], [], [], []
    dfs: dict = {}
    for (seed, budget, load, arm), rd in sorted(runs.items()):
        meta, df = an.load_run(rd)
        dfs[(seed, budget, load, arm)] = df
        key = {"seed": seed, "budget": budget, "load": load, "arm": arm}
        tails.append({**key, **ph.tail_decomposition(df)})
        counts.append({**key, **ph.deadline_counts(df, D)})
        services.append({**key, **ph.service_check(df, meta, capacity[budget])})
        windows.append(ph.recovery_window_table(rd, proto))
        for x in ph.quiet_phase_noise(rd, proto):
            noise_rows.append({**key, "rel_window_median": x})

    tails = pd.DataFrame(tails)
    counts = pd.DataFrame(counts)
    services = pd.DataFrame(services)
    windows = pd.concat(windows, ignore_index=True)
    noise = pd.DataFrame(noise_rows)
    losses = ph.paired_deadline_losses(counts)

    # output identity is compared only in blocks where all three arms completed
    ident = []
    for seed in seeds:
        for budget in budgets:
            for load in ("low", "high"):
                block = {arm: dfs.get((seed, budget, load, arm)) for arm in ph.ARMS}
                if any(v is None for v in block.values()):
                    continue
                for r in ph.output_identity(block):
                    ident.append({"seed": seed, "budget": budget, "load": load, **r})
    ident = pd.DataFrame(ident)

    # windows after the backlog has cleared: is "above threshold" related to idle-gap mix?
    quiet_w = windows[(windows["valid"]) & (windows["n_queued_gt_50ms"] == 0)].copy()
    quiet_w["idle_share"] = quiet_w["n_idle_gt_2s"] / quiet_w["n_probes"]
    quiet_w["idle_share_bin"] = pd.cut(quiet_w["idle_share"], [-0.01, 0.5, 0.75, 1.0],
                                       labels=["<=50%", "51-75%", ">75%"])
    xt = (quiet_w.groupby("idle_share_bin", observed=False)["above_threshold"]
          .agg(n_windows="size", n_above="sum").reset_index())
    xt["share_above"] = xt["n_above"] / xt["n_windows"]

    # rule 10's tolerance formula on the quiet-phase window medians, overall and per subset
    noise_summary = []
    for label, sel in (("all 36 runs", noise), ("arm A runs only", noise[noise["arm"] == "A_distributed"]),
                       ("low load", noise[noise["load"] == "low"]), ("high load", noise[noise["load"] == "high"])):
        if len(sel):
            noise_summary.append({"subset": label, **ph.rule10_value(sel["rel_window_median"].tolist())})
    noise_summary = pd.DataFrame(noise_summary)

    tails.to_csv(out / "probe_tail_decomposition.csv", index=False)
    counts.to_csv(out / "deadline_counts.csv", index=False)
    losses.to_csv(out / "deadline_losses_paired.csv", index=False)
    ident.to_csv(out / "output_identity.csv", index=False)
    services.to_csv(out / "backlog_service_check.csv", index=False)
    windows.to_csv(out / "recovery_windows_annotated.csv", index=False)
    noise.to_csv(out / "quiet_phase_window_noise.csv", index=False)
    noise_summary.to_csv(out / "quiet_phase_noise_rule10.csv", index=False)

    # seed block drawn thick in figP1 (default: the first seed)
    show_seed = a.show_seed if a.show_seed is not None else seeds[0]
    env = json.loads((ROOT / "environment.json").read_text()) if (ROOT / "environment.json").exists() else {}
    gpu = (env.get("gpu", {}).get("nvidia_smi_query") or "GPU n/a").split(",")
    base_caption = (f"{gpu[0].strip()} · vLLM {env.get('packages', {}).get('vllm', '?')} · "
                    f"{cfg['model']['hf_id']} ({cfg['model']['dtype']}) · LongBench-E hotpotqa_e")
    figs = ph.fig_backlog(runs, budgets, seeds, fig_dir, base_caption, show_seed)

    # ---------------- markdown summary
    hi = tails[tails["load"] == "high"].copy()
    t1 = hi[["budget", "seed", "arm", "p95_ttft_sched_s", "p95_probe_queue_s", "p95_probe_sched_to_first_token_s",
             "p95_probe_residual_s", "tail_queue_share_min", "tail_queue_share_median",
             "exposure_residual_median_ms", "exposure_residual_max_ms"]].sort_values(["budget", "seed", "arm"])
    t2 = losses.sort_values(["load", "budget", "contrast", "seed"])
    t2 = t2[["load", "budget", "contrast", "seed", "n_probe", "A_correct_on_time", "treat_correct_on_time", "lost",
             "lost_pp", "lost_relative", "treat_late", "treat_late_exposure", "treat_late_recovery",
             "treat_late_and_correct"]]
    t3 = (ident.groupby(["role", "group"])
          .agg(blocks=("n", "size"), n_per_block=("n", "first"), max_differ_AB=("differ_AB", "max"),
               max_differ_AC=("differ_AC", "max"), max_differ_BC=("differ_BC", "max"),
               total_differ_AB=("differ_AB", "sum"), total_n=("n", "sum")).reset_index())
    t4 = services[(services["load"] == "high")][["budget", "seed", "load", "arm", "peak_backlog_tokens",
                                                 "backlog_at_last_long_arrival", "busy_duration_s",
                                                 "service_rate_tok_s", "calibrated_capacity_tok_s",
                                                 "service_over_capacity", "predicted_drain_after_last_long_s"]]
    # the predeclared observed drain times (results/<stage>/run_summary.csv), joined per run
    obs = pd.read_csv(ROOT / "results" / a.stage / "run_summary.csv")[
        ["seed", "budget", "load", "arm", "all_long_done_after_arrival_s", "queue_empty_after_arrival_s",
         "last_queued_probe_s"]]
    t4 = t4.merge(obs, on=["seed", "budget", "load", "arm"], how="left", validate="one_to_one")
    t4 = t4.drop(columns=["load"]).sort_values(["budget", "arm", "seed"])
    t5 = (windows.groupby(["load", "budget", "arm"])
          .apply(lambda g: pd.Series({
              "windows": len(g), "above_threshold": int(g["above_threshold"].sum()),
              "above_with_queued_probe": int((g["above_threshold"] & (g["n_queued_gt_50ms"] > 0)).sum()),
              "above_without_queued_probe": int((g["above_threshold"] & (g["n_queued_gt_50ms"] == 0)).sum())}),
                 include_groups=False).reset_index())

    md = ["# Post hoc diagnostics (main)\n", HEADER,
          "## 1. The P95 probe itself: where its time goes (exposure, high load)\n",
          "One row per run. `p95_*` = the probe that is the nearest-rank P95 of the 80 exposure probes; "
          "`tail_*` = the probes at or above it (5 of 80). queue = first scheduling − engine arrival; "
          "sched→first token = vLLM's per-request 'prefill time' (includes sharing steps with other "
          "requests' chunks; not pure GPU compute); residual = client TTFT − both (HTTP, template, "
          "tokenization, IPC, streaming).\n", md_table(t1),
          "\n## 2. Correct answers delivered within the deadline (probes, integer counts)\n",
          f"Denominator: all {int(counts['n_probe'].iloc[0])} probes of a run (20 baseline + 80 exposure + "
          f"40 recovery). Deadline {D:g} s, schedule-relative end-to-end. `lost` = A's correct-on-time count "
          "minus the treatment's; `lost_pp` = lost / n_probe; `lost_relative` = lost / A's count.\n",
          md_table(t2),
          "\n## 3. Do the arms produce the same answers? (same occurrence id = same prompt, same planned time)\n",
          md_table(t3, "{:.0f}"),
          "\n## 4. Backlog check (request-level; see caveat in figP1)\n",
          "Service rate = slope of request-level completed input tokens while the backlog exceeded "
          f"{ph.BACKLOG_BUSY_TOKENS:,} tokens. Predicted drain = backlog at the last long arrival / (service "
          "rate − probe arrival rate afterwards). Observed columns are the predeclared descriptive times.\n",
          md_table(t4),
          "\n## 5. Recovery windows above the threshold, with and without a queued probe\n",
          "Counts of 12 s windows (10 per run) whose length-adjusted median exceeds the predeclared "
          "threshold, split by whether any probe in the window waited > 50 ms in the server queue.\n",
          md_table(t5, "{:.0f}"),
          "\nWindows with no queued probe, by the share of their probes sent after > 2 s of idleness "
          "(GPU clock-down):\n", md_table(xt),
          "\n## 6. Was the 1.10 tolerance inside the noise? (rule 10 applied to the main runs' quiet phases)\n",
          "Rule 10 set the tolerance from 6 windows of the shortened stability check (robust spread "
          "0.024 → 1.10). The same formula on the probe-only parts of the main runs:\n",
          md_table(noise_summary),
          "\nThis does not change the primary recovery outcome (reported at the predeclared tolerance). "
          "It is the reason the predeclared robustness table (1.10 / 1.25 / 1.50) matters when reading it.\n",
          "\nFigures: " + ", ".join(str(p.relative_to(ROOT)) for p in figs) + "\n"]
    (out / "posthoc.md").write_text("\n".join(md))
    print("wrote", out.relative_to(ROOT), "and", fig_dir.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
