#!/usr/bin/env python3
"""Calibration and the mechanical protocol rules (see lenlat.calibration).

    uv run python scripts/04_calibrate.py calibrate       # per budget: smoke checks, quality, solo latency, capacity
    uv run python scripts/04_calibrate.py summarize       # -> results/pilot/calibration_summary.json
    uv run python scripts/04_calibrate.py derive          # rules 1, 4-6, 9, 11 -> derived_parameters.json
    uv run python scripts/04_calibrate.py apply-derived   # write them into configs/study.yaml (before the freeze)
    uv run python scripts/04_calibrate.py check           # rules 7, 10, 13 on the stability-check runs
    uv run python scripts/04_calibrate.py apply-check     # write tolerances, or step "high" down (exit 3)
    uv run python scripts/04_calibrate.py smoke           # stand-alone smoke test of one server configuration

Generation uses calibration ids only. Nothing here compares the arms.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat import calibration as cb  # noqa: E402
from lenlat.config import load_config  # noqa: E402

COMMANDS = ("calibrate", "summarize", "derive", "apply-derived", "check", "apply-check", "smoke")


def main() -> int:
    """Parse the subcommand and run it through lenlat.calibration.

    Default locations come from CalibrationPaths.default(): runs/pilot, runs/smoke,
    results/pilot, configs/protocol_frozen.json and data/tokenizer_alignment.json.
    --runs-dir / --results-dir redirect runs and results for rehearsals; the tokenizer
    record then goes into the results directory (the runs directory if only --runs-dir
    is given). `calibrate` and `smoke` start a vLLM server (GPU); the other subcommands
    only read and write files. Returns 0, or for `apply-check` its exit code
    (0 stable, 3 'high' stepped down, 4 give up).
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=COMMANDS)
    ap.add_argument("--config", default="configs/study.yaml")
    ap.add_argument("--budget", type=int, default=2048, help="smoke: server token budget")
    ap.add_argument("--budgets", default=None, help="calibrate: comma list (default: all in the config)")
    ap.add_argument("--runs-dir", default=None, help="override runs/pilot (rehearsals outside the repository)")
    ap.add_argument("--results-dir", default=None, help="override results/pilot (rehearsals / dry runs)")
    ap.add_argument("--skip-smoke", action="store_true",
                    help="rehearsal with a different model only: skip the tokenizer/usage agreement checks")
    a = ap.parse_args()
    cfg = load_config(a.config)
    paths = cb.CalibrationPaths.default()
    if a.runs_dir:
        paths.runs = Path(a.runs_dir)
    if a.results_dir:
        paths.results = Path(a.results_dir)
    if a.runs_dir or a.results_dir:
        # never overwrite the repository's tokenizer record from a rehearsal
        paths.tokenizer_alignment = (paths.results if a.results_dir else paths.runs) / "tokenizer_alignment.json"

    if a.cmd == "calibrate":
        budgets = [int(x) for x in a.budgets.split(",")] if a.budgets else cfg["workload"]["budgets"]
        cb.calibrate(cfg, budgets, paths, skip_smoke=a.skip_smoke)
        return 0
    if a.cmd == "smoke":
        out = cb.run_smoke(cfg, a.budget, paths)
        # print a fixed subset of the smoke report, cut to its first 6000 characters
        print(json.dumps({k: out[k] for k in ("ready_after_s", "effective_config", "tokenizer_alignment",
                                             "usage_check", "raw_stream_first_lines")}, indent=2)[:6000])
        return 0
    if a.cmd == "apply-check":
        rc = cb.apply_check(cfg, paths)
        # show the updated results/pilot/applied_state.json; rc is the script's exit code
        print(json.dumps(json.loads(paths.state.read_text()), indent=2))
        return rc
    fn = {"summarize": cb.summarize, "derive": cb.derive, "check": cb.stability_checks,
          "apply-derived": cb.apply_derived}[a.cmd]
    print(json.dumps(fn(cfg, paths), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
