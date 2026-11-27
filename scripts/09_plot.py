#!/usr/bin/env python3
"""Render the figures from raw logs / result tables (PNG + SVG + PDF).

    uv run python scripts/09_plot.py --stage main      # -> figures/
    uv run python scripts/09_plot.py --stage pilot     # -> figures/pilot/

See `lenlat.figures` for what each figure shows.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat.config import load_config  # noqa: E402
from lenlat.figures import Dirs, make_all  # noqa: E402


def main() -> int:
    """Render the predeclared figures of one stage with lenlat.figures.make_all.

    Reads runs/<stage>/, traces/<stage>/ (index.json and the first seed's trace files),
    results/<stage>/run_summary.csv and environment.json (captions). Writes PNG, SVG and
    PDF files to figures/ (main) or figures/pilot/ (pilot), plus one timeline per
    complete matched block under timelines/, and prints each path. Returns 0.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "pilot"], required=True)
    ap.add_argument("--config", default="configs/study.yaml")
    a = ap.parse_args()
    cfg = load_config(a.config)
    w = cfg["workload"]
    dirs = Dirs(runs=ROOT / "runs" / a.stage, traces=ROOT / "traces" / a.stage,
                results=ROOT / "results" / a.stage,
                out=ROOT / "figures" if a.stage == "main" else ROOT / "figures" / a.stage,
                env=ROOT / "environment.json")
    for p in make_all(cfg, dirs, w["seeds"] if a.stage == "main" else w["pilot_seeds"]):
        print("wrote", p.relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
