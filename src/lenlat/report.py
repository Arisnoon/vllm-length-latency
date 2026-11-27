"""Result tables from raw run logs (every number traces back to a run directory).

Outputs written by `build_tables`:
  run_inventory.csv        every run directory incl. archived / violating ones
  run_summary.csv          one row per completed run (all metrics)
  recovery_windows.csv     the recovery windows behind each recovery time
  invariants_verified.json realised-workload checks from the logs (not the plan)
  paired_effects.csv       per matched block: B vs A and C vs A
  aggregate_effects.csv    across seed blocks per (budget, load)
  budget_effects.csv       small vs large token budget per (seed, load, arm)
  interaction_effects.csv  clustering effect at each budget and its change (budget x arm)
  probe_decomposition.csv  probe TTFT split into server queue / prefill / frontend residual
  output_lengths.csv       observed output lengths and finish reasons per run and group
  idle_gap_effect*.csv     prefill speed by GPU idle time before dispatch (nuisance factor)
  bootstrap_primary.json   two-stage block bootstrap for the primary outcome
  tables.md                the tables above rendered for humans
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import analysis as an
from .config import config_hash
from .traces import ARMS

ROOT = Path(__file__).resolve().parents[2]


def _rel(p: Path) -> str:
    """Path relative to the repo root when possible (keeps user paths out of tables)."""
    try:
        return str(Path(p).resolve().relative_to(ROOT))
    except ValueError:
        return os.path.basename(str(p))


PRIMARY = "probe_exposure_ttft_sched_p95"
PAIRED_METRICS = [
    PRIMARY, "probe_exposure_ttft_sched_p50", "probe_exposure_ttft_req_p95", "probe_exposure_ttft_req_p50",
    "probe_exposure_e2e_sched_p95", "probe_exposure_e2e_sched_p50", "probe_exposure_e2e_req_p95",
    "probe_exposure_e2e_req_p50", "probe_recovery_ttft_sched_p95", "probe_recovery_ttft_sched_p50",
    "recovery_time_s", "recovery_time_raw_s", "last_elevated_probe_s", "last_queued_probe_s",
    "all_long_done_after_arrival_s",
    "queue_empty_after_arrival_s", "probe_exposure_server_queue_p95", "probe_exposure_server_prefill_p95",
    "peak_waiting", "peak_kv_usage", "on_time_frac", "correct_on_time_frac", "correct_on_time_per_s",
    "probe_short_on_time_frac", "probe_short_correct_on_time_frac", "em_all", "f1_all",
    "throughput_req_s", "throughput_input_tok_s", "throughput_output_tok_s", "output_tokens_total",
    "bg_long_ttft_sched_p50", "bg_short_ttft_sched_p95", "server_queue_mean_exposure_s",
    "server_prefill_mean_exposure_s",
]


def inventory(stage_dir: Path) -> pd.DataFrame:
    """One row per run directory under `stage_dir` and `stage_dir/_archive`, whatever its
    status: path (repo-relative when possible), archived flag, status, violations and
    failure count.

    A status.json that is not valid JSON is listed with status "corrupt".
    """
    rows = []
    for p in sorted(stage_dir.glob("*/status.json")) + sorted(stage_dir.glob("_archive/*/status.json")):
        try:
            s = json.loads(p.read_text())
        except json.JSONDecodeError:
            s = {"status": "corrupt"}
        rows.append({"run_dir": _rel(p.parent), "archived": "_archive" in p.parts,
                     "status": s.get("status"), "violations": "; ".join(s.get("violations", [])),
                     "n_failed": s.get("n_failed")})
    return pd.DataFrame(rows)


def verify_invariants(runs: dict[str, tuple[dict, pd.DataFrame]]) -> dict:
    """Checks on what was ACTUALLY sent and served, block by block."""
    out: dict = {"blocks": [], "all_ok": True}
    blocks: dict = {}
    for rid, (meta, df) in runs.items():
        blocks.setdefault((meta["budget"], meta["load"], meta["seed"]), {})[meta["arm"]] = (meta, df)
    for key, arms in sorted(blocks.items()):
        rec: dict = {"budget": key[0], "load": key[1], "seed": key[2], "arms_present": sorted(arms)}
        if set(arms) != set(ARMS):
            rec["complete"] = False
            out["blocks"].append(rec)
            out["all_ok"] = False
            continue
        ref = arms[ARMS[0]][1]
        def ms(df):
            """Multiset of (occ_id, dataset_id, n_prompt_tokens, prompt_sha256) of one run's records."""
            return Counter(zip(df["occ_id"], df["dataset_id"], df["n_prompt_tokens"], df["prompt_sha256"]))
        checks = {}
        for arm in ARMS:
            df = arms[arm][1]
            served = df["usage_prompt_tokens"].dropna()   # only requests whose usage was reported
            checks[arm] = {
                "same_request_multiset": ms(df) == ms(ref),
                "same_scheduled_timestamps": sorted(df["scheduled_at"]) == sorted(ref["scheduled_at"]),
                "same_probe_schedule": (df[df.role == "probe"].sort_values("occ_id")[["occ_id", "dataset_id", "scheduled_at"]]
                                        .reset_index(drop=True)
                                        .equals(ref[ref.role == "probe"].sort_values("occ_id")[["occ_id", "dataset_id", "scheduled_at"]]
                                                .reset_index(drop=True))),
                "scheduled_input_tokens": int(df["n_prompt_tokens"].sum()),
                "served_prompt_tokens_match_manifest": bool(
                    (df.loc[served.index, "n_prompt_tokens"] == served).all()),
                "n_requests": int(len(df)), "n_ok": int(df["ok"].sum()),
                "served_input_tokens": int(served.sum()),
                "output_tokens": int(df["usage_completion_tokens"].fillna(0).sum()),
                "terminal_long_dataset_id": str(df[df.is_terminal_long]["dataset_id"].iloc[0]),
                "terminal_long_scheduled_at": float(df[df.is_terminal_long]["scheduled_at"].iloc[0]),
                "dispatch_lag_max_s": float(df["dispatch_lag"].max()),
            }
        rec["arms"] = checks
        vals = list(checks.values())
        rec["input_tokens_equal"] = len({v["scheduled_input_tokens"] for v in vals}) == 1
        rec["output_tokens_equal"] = len({v["output_tokens"] for v in vals}) == 1
        rec["total_tokens_equal"] = len({v["served_input_tokens"] + v["output_tokens"] for v in vals}) == 1
        rec["terminal_equal"] = (len({v["terminal_long_dataset_id"] for v in vals}) == 1
                                 and len({v["terminal_long_scheduled_at"] for v in vals}) == 1)
        rec["complete"] = True
        # Output (and hence total) token equality is reported but not required: generated
        # lengths may differ between arms.
        ok = (rec["input_tokens_equal"] and rec["terminal_equal"]
              and all(v["same_request_multiset"] and v["same_scheduled_timestamps"] and v["same_probe_schedule"]
                      and v["served_prompt_tokens_match_manifest"] for v in vals))
        rec["invariants_ok"] = ok
        out["all_ok"] &= ok
        out["blocks"].append(rec)
    out["n_blocks"] = len(out["blocks"])
    out["n_blocks_output_tokens_equal"] = sum(1 for b in out["blocks"] if b.get("output_tokens_equal"))
    out["n_blocks_total_tokens_equal"] = sum(1 for b in out["blocks"] if b.get("total_tokens_equal"))
    return out


def budget_effects(summary: pd.DataFrame, metric: str, budgets: list[int]) -> pd.DataFrame:
    """Per (load, arm, seed): `metric` at the smaller and the larger of exactly two token
    budgets, their difference (small - large) and ratio (small / large)."""
    lo, hi = sorted(budgets)
    piv = summary.pivot_table(index=["load", "arm", "seed"], columns="budget", values=metric, aggfunc="first")
    out = pd.DataFrame({f"b{lo}": piv[lo], f"b{hi}": piv[hi]})
    out["diff_small_minus_large"] = out[f"b{lo}"] - out[f"b{hi}"]
    out["ratio_small_over_large"] = out[f"b{lo}"] / out[f"b{hi}"]
    out["metric"] = metric
    return out.reset_index()


def interaction_effects(summary: pd.DataFrame, metric: str, budgets: list[int],
                        treat: str = "B_clustered", base: str = "A_distributed") -> pd.DataFrame:
    """Does the token budget change the clustering effect? Per (load, seed):
    ratio treat/base at each budget, their quotient, and the difference of differences."""
    lo, hi = sorted(budgets)
    piv = summary.pivot_table(index=["load", "seed"], columns=["budget", "arm"], values=metric, aggfunc="first")
    out = pd.DataFrame(index=piv.index)
    for b in (lo, hi):
        out[f"base_b{b}"] = piv[(b, base)]
        out[f"treat_b{b}"] = piv[(b, treat)]
        out[f"ratio_b{b}"] = piv[(b, treat)] / piv[(b, base)]
        out[f"diff_b{b}"] = piv[(b, treat)] - piv[(b, base)]
    out[f"ratio_b{lo}_over_ratio_b{hi}"] = out[f"ratio_b{lo}"] / out[f"ratio_b{hi}"]
    out[f"diff_b{lo}_minus_diff_b{hi}"] = out[f"diff_b{lo}"] - out[f"diff_b{hi}"]
    out["metric"] = metric
    out["contrast"] = f"{treat} vs {base}"
    return out.reset_index()


def fmt(x, nd=3):
    """One table cell: floats with `nd` decimals, NaN as "n/a", +-inf as "> timeout"
    (a deadline miss); anything else (ints, bools, strings) via str()."""
    if isinstance(x, (float, np.floating)):
        if np.isnan(x):
            return "n/a"
        if np.isinf(x):
            return "> timeout"
        return f"{x:.{nd}f}"
    return str(x)


def md_table(df: pd.DataFrame, nd=3) -> str:
    """A DataFrame as a Markdown pipe table, every cell formatted by `fmt`."""
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(r[c], nd) for c in cols) + " |")
    return "\n".join(lines)


# Metrics compared between budgets (budget_effects.csv) and in the budget x arm interaction.
BUDGET_METRICS = (PRIMARY, "probe_exposure_ttft_sched_p50", "probe_exposure_e2e_sched_p95",
                  "probe_baseline_ttft_sched_p50", "recovery_time_s", "throughput_input_tok_s",
                  "correct_on_time_frac")
INTERACTION_METRICS = (PRIMARY, "probe_exposure_ttft_sched_p50", "probe_exposure_e2e_sched_p95",
                       "recovery_time_s", "last_queued_probe_s", "probe_exposure_server_queue_p95")
CONTRASTS = ("B_clustered", "C_shuffled")
DECOMPOSITION_COLS = ("probe_exposure_ttft_req_p50", "probe_exposure_server_queue_p50",
                      "probe_exposure_server_prefill_p50", "probe_exposure_frontend_residual_p50",
                      "probe_exposure_ttft_req_p95", "probe_exposure_server_queue_p95",
                      "probe_exposure_server_prefill_p95", "probe_exposure_frontend_residual_p95",
                      "probe_exposure_idle_gap_median_s", "probe_exposure_frac_idle_gt_2s")


def _summarise_runs(stage_dir: Path, proto: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One summary row per completed run, the recovery windows behind each recovery time,
    and the raw logs keyed by run id."""
    rows, windows, runs = [], [], {}
    for rd in an.list_runs(stage_dir, status="completed"):
        s, recs = an.summarize_run(rd, proto)
        s["run_dir"] = _rel(rd)
        rows.append(s)
        for signal, rec in recs.items():
            for w in rec.windows:
                windows.append({"run_id": s["run_id"], "arm": s["arm"], "seed": s["seed"], "load": s["load"],
                                "budget": s["budget"], "signal": signal, "threshold": rec.threshold_s, **w})
        runs[s["run_id"]] = an.load_run(rd)
    summary = pd.DataFrame(rows).sort_values(["budget", "load", "seed", "arm"]).reset_index(drop=True)
    return summary, pd.DataFrame(windows), runs


def _idle_gap_tables(runs: dict, out_dir: Path) -> pd.DataFrame | None:
    """Short-request prefill speed by GPU idle time before dispatch: per run, then pooled
    per budget. None if no run has server timings."""
    idle = []
    for rid, (meta, df) in runs.items():
        t = an.idle_gap_table(df)
        if len(t):
            idle.append(t.assign(run_id=rid, budget=meta["budget"], load=meta["load"], arm=meta["arm"],
                                 seed=meta["seed"]))
    if not idle:
        return None
    idle_all = pd.concat(idle, ignore_index=True)
    idle_all.to_csv(out_dir / "idle_gap_effect_per_run.csv", index=False)
    pooled = (idle_all.groupby(["budget", "idle_bin"], observed=True)
              .apply(lambda g: pd.Series({
                  "n_requests": int(g["n"].sum()), "n_runs": int(g["run_id"].nunique()),
                  "prefill_tok_per_s_median_of_runs": float(g["prefill_tok_per_s_median"].median()),
                  "min_run_median": float(g["prefill_tok_per_s_median"].min()),
                  "max_run_median": float(g["prefill_tok_per_s_median"].max())}), include_groups=False)
              .reset_index())
    pooled.to_csv(out_dir / "idle_gap_effect.csv", index=False)
    return pooled


def _matched_blocks(summary: pd.DataFrame) -> tuple[pd.DataFrame, pd.Index]:
    """Rows of the (budget, load, seed) blocks in which every arm completed."""
    complete = summary.groupby(["budget", "load", "seed"])["arm"].nunique()
    full_blocks = complete[complete == len(ARMS)].index   # every arm has a completed run
    matched = (summary.set_index(["budget", "load", "seed"]).loc[full_blocks].reset_index()
               if len(full_blocks) else summary.iloc[0:0])
    return matched, full_blocks


def _paired_tables(matched: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Per-block paired effects (each contrast vs A) and their aggregate over seed blocks."""
    effs, aggs = [], []
    for contrast in CONTRASTS:
        for m in PAIRED_METRICS:
            if m not in matched:
                continue
            e = an.paired_effects(matched, m, treat=contrast)
            effs.append(e)
            aggs.append(an.aggregate_effects(e))
    eff = pd.concat(effs, ignore_index=True)
    agg = pd.concat(aggs, ignore_index=True)
    eff.to_csv(out_dir / "paired_effects.csv", index=False)
    agg.to_csv(out_dir / "aggregate_effects.csv", index=False)
    return eff, agg


def _budget_tables(summary: pd.DataFrame, matched: pd.DataFrame, budgets: list[int],
                   out_dir: Path) -> pd.DataFrame | None:
    """Small vs large budget per (seed, load, arm), and the budget x arm interaction.
    None when no (load, arm, seed) was run at both budgets."""
    both = summary.groupby(["load", "arm", "seed"])["budget"].nunique()
    if not (both == 2).any():
        return None
    be = pd.concat([budget_effects(summary, m, budgets) for m in BUDGET_METRICS], ignore_index=True)
    be.to_csv(out_dir / "budget_effects.csv", index=False)
    inter = pd.concat([interaction_effects(matched, m, budgets, treat=t)
                       for t in CONTRASTS for m in INTERACTION_METRICS if m in matched], ignore_index=True)
    inter.to_csv(out_dir / "interaction_effects.csv", index=False)
    return inter


def _bootstrap_table(matched: pd.DataFrame, runs: dict, n_boot: int, out_dir: Path) -> dict:
    """Two-stage block bootstrap of the primary outcome, per (budget, load) and contrast."""
    boot = {}
    for (budget, load), g in matched.groupby(["budget", "load"]):
        recs = {}
        for _, r in g.iterrows():
            recs.setdefault(int(r["seed"]), {})[r["arm"]] = runs[r["run_id"]][1]
        for contrast in CONTRASTS:
            boot[f"b{budget}_{load}_{contrast}_vs_A"] = an.two_stage_bootstrap(
                recs, treat=contrast, base=an.BASE_ARM, n_boot=n_boot)
    (out_dir / "bootstrap_primary.json").write_text(json.dumps(boot, indent=2))
    return boot


def _decomposition_table(summary: pd.DataFrame, out_dir: Path) -> pd.DataFrame | None:
    """Probe TTFT during exposure split into server queue / prefill / frontend residual."""
    dec_cols = [c for c in DECOMPOSITION_COLS if c in summary]
    if not dec_cols:
        return None
    dec = summary.groupby(["budget", "load", "arm"])[dec_cols].mean().reset_index()
    dec.to_csv(out_dir / "probe_decomposition.csv", index=False)
    return dec


def _output_length_table(runs: dict, out_dir: Path) -> pd.DataFrame:
    """Observed output lengths and finish reasons per run and (role, group); returns the
    summary over seeds."""
    out_len = []
    for rid, (meta, df) in runs.items():
        for (role, group), g in df.groupby(["role", "group"]):
            ct = g["usage_completion_tokens"].dropna()
            out_len.append({"budget": meta["budget"], "load": meta["load"], "arm": meta["arm"],
                            "seed": meta["seed"], "role": role, "group": group, "n": int(len(g)),
                            "out_tok_mean": float(ct.mean()) if len(ct) else float("nan"),
                            "out_tok_p95": float(ct.quantile(0.95)) if len(ct) else float("nan"),
                            "out_tok_max": float(ct.max()) if len(ct) else float("nan"),
                            "finish_stop": int((g["finish_reason"] == "stop").sum()),
                            "finish_length": int((g["finish_reason"] == "length").sum()),
                            "finish_other": int((~g["finish_reason"].isin(["stop", "length"])).sum())})
    out_len = pd.DataFrame(out_len)
    out_len.to_csv(out_dir / "output_lengths.csv", index=False)
    return out_len.groupby(["budget", "load", "arm", "role", "group"]).agg(
        n=("n", "sum"), out_tok_mean=("out_tok_mean", "mean"), out_tok_p95=("out_tok_p95", "max"),
        out_tok_max=("out_tok_max", "max"), finish_stop=("finish_stop", "sum"),
        finish_length=("finish_length", "sum"), finish_other=("finish_other", "sum")).reset_index()


def _quality_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Answer quality and deadline measures per (budget, load, arm), mean over seed blocks."""
    return summary.groupby(["budget", "load", "arm"]).agg(
        em_all=("em_all", "mean"), f1_all=("f1_all", "mean"),
        probe_em=("probe_short_em", "mean"), probe_f1=("probe_short_f1", "mean"),
        bg_short_em=("background_short_em", "mean"), bg_long_em=("background_long_em", "mean"),
        bg_long_f1=("background_long_f1", "mean"),
        completion=("completion_frac", "mean"), on_time=("on_time_frac", "mean"),
        correct_on_time=("correct_on_time_frac", "mean"),
        correct_on_time_per_s=("correct_on_time_per_s", "mean"),
        finish_length=("finish_length_frac", "mean"),
        out_tok_total=("output_tokens_total", "mean")).reset_index()


def _telemetry_table(summary: pd.DataFrame) -> pd.DataFrame:
    """Server telemetry and throughput per (budget, load, arm): means over seed blocks,
    except preemptions (sum), GPU temperature (max) and dispatch lag (max, in ms)."""
    return summary.groupby(["budget", "load", "arm"]).agg(
        peak_waiting=("peak_waiting", "mean"), peak_running=("peak_running", "mean"),
        peak_kv_usage=("peak_kv_usage", "mean"), preemptions=("preemptions_delta", "sum"),
        server_queue_mean_s=("server_queue_mean_exposure_s", "mean"),
        server_prefill_mean_s=("server_prefill_mean_exposure_s", "mean"),
        input_tok_s=("throughput_input_tok_s", "mean"), output_tok_s=("throughput_output_tok_s", "mean"),
        req_s=("throughput_req_s", "mean"), gpu_temp_max=("gpu_temp_max_c", "max"),
        lag_max_ms=("dispatch_lag_max", lambda x: 1e3 * x.max())).reset_index()


def _markdown_sections(summary: pd.DataFrame, eff: pd.DataFrame, agg: pd.DataFrame, boot: dict,
                       pooled: pd.DataFrame | None, dec: pd.DataFrame | None,
                       inter: pd.DataFrame | None, ol: pd.DataFrame, proto: dict) -> list[str]:
    """The human-readable tables.md body, in a fixed order."""
    per_run = summary[["budget", "load", "seed", "arm", "probe_exposure_n", "probe_exposure_n_miss",
                       PRIMARY, "probe_exposure_ttft_sched_p50", "probe_exposure_e2e_sched_p95",
                       "probe_baseline_ttft_sched_p50", "recovered", "recovery_time_s",
                       "all_long_done_after_arrival_s", "peak_waiting", "n_failed"]]
    out = ["## Per-run (probe latencies in seconds; schedule-relative)\n", md_table(per_run), "\n"]
    prim = eff[(eff.metric == PRIMARY)][["contrast", "budget", "load", "seed", "base", "treat", "diff", "ratio"]]
    out += ["## Primary outcome, per matched block: P95 schedule-relative probe TTFT in exposure\n",
            md_table(prim), "\n"]
    pa = agg[agg.metric == PRIMARY][["contrast", "budget", "load", "n_blocks", "base_mean", "treat_mean",
                                     "diff_mean", "diff_min", "diff_max", "ratio_geomean", "ratio_min",
                                     "ratio_max", "n_blocks_treat_worse"]]
    out += ["## Primary outcome, aggregated over seed blocks\n", md_table(pa), "\n",
            "## Two-stage block bootstrap (seed blocks x probe dataset ids), primary outcome\n",
            md_table(pd.DataFrame([{"cell": k, **{kk: (str([round(x, 3) for x in vv]) if isinstance(vv, list) else vv)
                                                  for kk, vv in v.items()}} for k, v in boot.items()])), "\n"]
    rec_t = summary[["budget", "load", "seed", "arm", "baseline_median_ttft", "recovered",
                     "recovery_time_s", "recovery_onset_s", "last_elevated_probe_s", "last_queued_probe_s",
                     "recovered_raw",
                     "recovery_time_raw_s", "terminal_long_done_after_arrival_s",
                     "all_long_done_after_arrival_s", "queue_empty_after_arrival_s",
                     "n_long_unfinished_at_last_long_arrival", "n_long_unfinished_at_exposure_end"]]
    out += ["## Recovery (seconds after the scheduled arrival of the last long request)\n", md_table(rec_t, 2), "\n"]
    if pooled is not None:
        out += ["## Short-request prefill speed by idle time before dispatch (GPU power state nuisance factor)\n",
                md_table(pooled, 0), "\n"]
    tol_cols = [c for c in summary.columns if c.startswith(("recovered_tol", "recovery_time_tol"))]
    out += ["## Recovery robustness to the tolerance (descriptive only; length-adjusted signal)\n",
            md_table(summary[["budget", "load", "seed", "arm"] + sorted(tol_cols)], 1), "\n"]
    out += [f"## Quality and deadlines (mean over seeds; deadline = {proto['deadline_s']} s schedule-relative E2E)\n",
            md_table(_quality_table(summary)), "\n"]
    out += ["## Server telemetry and throughput (mean over seeds unless noted)\n",
            md_table(_telemetry_table(summary)), "\n"]
    if dec is not None:
        out += ["## Where probe TTFT goes during exposure (seconds; server-reported queue and prefill, "
                "mean over seeds of per-run percentiles)\n", md_table(dec), "\n"]
    if inter is not None:
        ip = inter[inter.metric == PRIMARY]
        out += ["## Does the token budget change the clustering effect? (primary outcome, per seed block)\n",
                md_table(ip[[c for c in ip.columns if c != "metric"]]), "\n"]
    out += ["## Observed output lengths and finish reasons (summed / max over seeds)\n", md_table(ol, 1), "\n"]
    return out


def build_tables(cfg: dict, stage_dir: Path, out_dir: Path, n_boot: int = 4000,
                 label: str = "main") -> dict:
    """Summarise every completed run under `stage_dir` into tables in `out_dir`."""
    proto = cfg["analysis"]
    stage_dir, out_dir = Path(stage_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    inv = inventory(stage_dir)
    inv.to_csv(out_dir / "run_inventory.csv", index=False)
    print(inv.groupby(["archived", "status"]).size())

    summary, windows, runs = _summarise_runs(stage_dir, proto)
    pooled = _idle_gap_tables(runs, out_dir)
    summary.to_csv(out_dir / "run_summary.csv", index=False)
    windows.to_csv(out_dir / "recovery_windows.csv", index=False)
    print(f"{len(summary)} completed runs summarised")

    invs = verify_invariants(runs)
    (out_dir / "invariants_verified.json").write_text(json.dumps(invs, indent=2))
    print("realised invariants ok:", invs["all_ok"],
          "| blocks with equal OUTPUT tokens:", invs["n_blocks_output_tokens_equal"], "/", invs["n_blocks"])

    matched, full_blocks = _matched_blocks(summary)
    tables = [f"# Result tables ({label})\n", f"protocol hash `{config_hash(cfg)}`\n",
              f"completed runs: {len(summary)}; complete matched blocks: {len(full_blocks)}\n"]
    if len(matched):
        eff, agg = _paired_tables(matched, out_dir)
        inter = _budget_tables(summary, matched, cfg["workload"]["budgets"], out_dir)
        boot = _bootstrap_table(matched, runs, n_boot, out_dir)
        dec = _decomposition_table(summary, out_dir)
        ol = _output_length_table(runs, out_dir)
        tables += _markdown_sections(summary, eff, agg, boot, pooled, dec, inter, ol, proto)
    (out_dir / "tables.md").write_text("\n".join(tables))
    print("wrote", _rel(out_dir))
    return {"n_runs": int(len(summary)), "n_matched_blocks": int(len(full_blocks)),
            "invariants_ok": bool(invs["all_ok"])}
