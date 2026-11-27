#!/usr/bin/env python3
"""Build and verify the trace manifests for every (seed, load) block and arm.

    uv run python scripts/06_build_traces.py --stage main
    uv run python scripts/06_build_traces.py --stage pilot      # calibration ids only

Each block is checked with `traces.check_block_invariants` (same multiset, same
token histogram and sum, same timestamps, same probes, same terminal long slot).
Files: traces/<stage>/s<seed>_<load>_<arm>.jsonl and traces/<stage>/index.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat import data as dt  # noqa: E402
from lenlat import traces as tr  # noqa: E402
from lenlat.config import config_hash, load_config, sha256_file  # noqa: E402


def pools(manifest: list[dict], stage: str) -> tuple[list[dict], list[dict], list[dict]]:
    """Deterministic pools (sorted by dataset id).

    main : evaluation split, roles as assigned in the manifest.
    pilot: calibration split only (evaluation ids are never touched before the main run);
           calibration shorts are split alternately into probe/background pools.
    """
    rows = sorted((r for r in manifest if r["group"]), key=lambda r: r["dataset_id"])
    if stage == "main":
        ev = [r for r in rows if r["split"] == "evaluation"]
        return ([r for r in ev if r["role"] == "probe"],
                [r for r in ev if r["role"] == "background" and r["group"] == "short"],
                [r for r in ev if r["group"] == "long"])
    cal = [r for r in rows if r["split"] == "calibration"]
    shorts = [r for r in cal if r["group"] == "short"]
    return shorts[0::2], shorts[1::2], [r for r in cal if r["group"] == "long"]


def main() -> int:
    """Build, check and write the traces of every (seed, load) block of one stage.

    Reads configs/study.yaml (workload) and data/manifest.jsonl. The main stage uses
    workload.seeds and the main phase durations; the pilot stage uses
    workload.pilot_seeds and workload.pilot_durations. Writes
    traces/<stage>/s<seed>_<load>_<arm>.jsonl with a .meta.json beside each, and
    traces/<stage>/index.json (config and manifest hashes, pool ids, per-block counts,
    per-arm file hashes and 10 s input-token profiles). An invariant violation raises
    AssertionError before that block's files are written. Returns 0.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "pilot"], required=True)
    ap.add_argument("--config", default="configs/study.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    manifest = dt.read_jsonl(ROOT / "data" / "manifest.jsonl")
    probe_pool, bg_short_pool, bg_long_pool = pools(manifest, a.stage)
    w = cfg["workload"]
    seeds = w["seeds"] if a.stage == "main" else w["pilot_seeds"]
    out_dir = ROOT / "traces" / a.stage
    out_dir.mkdir(parents=True, exist_ok=True)
    index: dict = {
        "stage": a.stage, "config": cfg["_path"], "config_hash": config_hash(cfg),
        "manifest_sha256": sha256_file(ROOT / "data" / "manifest.jsonl"),
        "pool_sizes": {"probe": len(probe_pool), "bg_short": len(bg_short_pool),
                       "bg_long": len(bg_long_pool)},
        "pool_ids": {"probe": [r["dataset_id"] for r in probe_pool],
                     "bg_short": [r["dataset_id"] for r in bg_short_pool],
                     "bg_long": [r["dataset_id"] for r in bg_long_pool]},
        "blocks": [],
    }
    for seed in seeds:
        for load, lp in w["loads"].items():
            # pilot: workload.pilot_durations (the shortened stability check) override the phases
            dur = {**{k: w[k] for k in ("baseline_s", "exposure_s", "recovery_s")},
                   **(w.get("pilot_durations", {}) if a.stage == "pilot" else {})}
            params = tr.TraceParams(
                baseline_s=dur["baseline_s"], exposure_s=dur["exposure_s"], recovery_s=dur["recovery_s"],
                probe_period_s=w["probe_period_s"], bg_period_s=lp["bg_period_s"],
                long_fraction=w["long_fraction"], jitter=w["jitter"])
            block = tr.build_block(seed=seed, load=load, params=params, probe_pool=probe_pool,
                                   bg_short_pool=bg_short_pool, bg_long_pool=bg_long_pool)
            tr.check_block_invariants(block)   # explicit: fail loudly before anything is run
            entry = {"seed": seed, "load": load, "arms": {}}
            # block-level facts are read from arm A; the invariants make them equal in all arms
            ref = block[tr.ARMS[0]]
            rows = ref["rows"]
            replays = Counter(r["dataset_id"] for r in rows)
            entry["shared"] = {
                **{k: ref["meta"][k] for k in ("n_requests", "n_probe", "n_bg", "n_bg_long",
                                                "n_bg_short", "input_tokens_total",
                                                "t_exposure_start", "t_exposure_end",
                                                "t_end_of_schedule", "t_last_long_scheduled",
                                                "terminal_dataset_id")},
                "n_unique_dataset_ids": len(replays),
                "n_unique_probe_ids": len({r["dataset_id"] for r in rows if r["role"] == "probe"}),
                "n_unique_long_ids": len({r["dataset_id"] for r in rows if r["group"] == "long"}),
                "max_replays_of_one_id": max(replays.values()),
                "exposure_input_tokens": sum(r["n_prompt_tokens"] for r in rows if r["phase"] == "exposure"),
                "probe_input_tokens_per_s": sum(r["n_prompt_tokens"] for r in rows if r["role"] == "probe")
                / ref["meta"]["t_end_of_schedule"],
                "exposure_input_tokens_per_s": sum(r["n_prompt_tokens"] for r in rows if r["phase"] == "exposure")
                / dur["exposure_s"],
            }
            for arm in tr.ARMS:
                t = block[arm]
                path = out_dir / f"s{seed}_{load}_{arm}.jsonl"
                dt.write_jsonl(path, t["rows"])
                (out_dir / f"s{seed}_{load}_{arm}.meta.json").write_text(
                    json.dumps(t["meta"], indent=2, sort_keys=True))
                # scheduled input tokens per 10 s window: the treatment, expected to differ by arm
                prof = tr.token_rate_profile(t["rows"], 10.0, t["meta"]["t_end_of_schedule"])
                entry["arms"][arm] = {
                    "file": str(path.relative_to(ROOT)), "file_sha256": sha256_file(path),
                    "rows_sha256": t["meta"]["rows_sha256"],
                    "long_slot_positions": t["meta"]["long_slot_positions"],
                    "max_input_tokens_per_10s_window": int(max(prof)),
                    "input_tokens_per_10s": prof,
                }
            index["blocks"].append(entry)
            s = entry["shared"]
            print(f"seed={seed} load={load}: {s['n_requests']} req "
                  f"({s['n_probe']} probes, {s['n_bg_long']} long + {s['n_bg_short']} short bg), "
                  f"{s['input_tokens_total']} input tokens, unique ids={s['n_unique_dataset_ids']}, "
                  f"max 10s-window tokens A/B/C="
                  + "/".join(str(entry['arms'][x]['max_input_tokens_per_10s_window']) for x in tr.ARMS))
    (out_dir / "index.json").write_text(json.dumps(index, indent=2, sort_keys=True))
    print("invariants OK for", len(index["blocks"]), "blocks ->", out_dir.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
