#!/usr/bin/env python3
"""Turn raw run logs into result tables.

    uv run python scripts/08_analyze.py --stage main

See `lenlat.report` for the list of output files (written to results/<stage>/).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat.config import load_config  # noqa: E402
from lenlat.report import build_tables  # noqa: E402


def main() -> int:
    """Build the predeclared result tables of one stage with lenlat.report.build_tables.

    Reads the run directories under runs/<stage>/ (only completed runs enter the
    tables) and the analysis section of the config. Writes results/<stage>/:
    run_summary.csv, paired_effects.csv, aggregate_effects.csv, bootstrap_primary.json
    (--n-boot resamples), tables.md and the other files listed in lenlat.report. Prints
    the returned run and block counts. Returns 0.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "pilot"], required=True)
    ap.add_argument("--config", default="configs/study.yaml")
    ap.add_argument("--n-boot", type=int, default=4000)
    a = ap.parse_args()
    cfg = load_config(a.config)
    out = build_tables(cfg, ROOT / "runs" / a.stage, ROOT / "results" / a.stage, a.n_boot, label=a.stage)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
