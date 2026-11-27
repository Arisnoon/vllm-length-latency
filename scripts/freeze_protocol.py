#!/usr/bin/env python3
"""Freeze the protocol before the main run.

    uv run python scripts/freeze_protocol.py                       # first freeze
    uv run python scripts/freeze_protocol.py --new-version "why"   # only after a harness/config bug

Records the hash of configs/study.yaml, the data manifest, every main trace file and
the planned execution order. scripts/07_run.py refuses to run the main stage if the
config no longer matches. A new version never deletes the old record: it is appended
to `history`, and affected matched blocks must be re-run as whole blocks.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat.config import config_hash, load_config, sha256_file  # noqa: E402
from lenlat.plan import execution_plan, position_balance  # noqa: E402

FROZEN = ROOT / "configs" / "protocol_frozen.json"


def main() -> int:
    """Write configs/protocol_frozen.json, the record the main run is checked against.

    Refuses if traces/main/index.json was built from a different config. The record
    holds the protocol version, the config hash and file SHA-256, the SHA-256 of
    data/manifest.jsonl, of traces/main/index.json, of every main trace file and of
    environment.json (if present), and the planned execution order with its arm
    position balance. If a record exists: nothing happens when the config hash is
    unchanged; a different hash is refused unless --new-version REASON is given, which
    moves the old record into `history` and stores the reason. Returns 0.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/study.yaml")
    ap.add_argument("--new-version", default=None, metavar="REASON")
    a = ap.parse_args()
    cfg = load_config(a.config)
    idx_path = ROOT / "traces" / "main" / "index.json"
    idx = json.loads(idx_path.read_text())
    chash = config_hash(cfg)
    if idx["config_hash"] != chash:
        raise SystemExit("traces/main was built from a different config; rebuild traces first")
    w = cfg["workload"]
    plan = execution_plan(seeds=w["seeds"], budgets=w["budgets"], loads=list(w["loads"]),
                          order_seed=w["execution_order_seed"])
    record = {
        "protocol_version": cfg["protocol_version"],
        "frozen_unix": time.time(),
        "frozen_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "config": cfg["_path"], "config_hash": chash,
        "config_file_sha256": sha256_file(ROOT / cfg["_path"]),
        "manifest_sha256": sha256_file(ROOT / "data" / "manifest.jsonl"),
        "trace_index_sha256": sha256_file(idx_path),
        "trace_files": {arm_info["file"]: arm_info["file_sha256"]
                        for b in idx["blocks"] for arm_info in b["arms"].values()},
        "n_planned_runs": len(plan),
        "execution_order": [p["run_id"] for p in plan],
        "arm_position_balance": position_balance(plan),
        "environment_sha256": sha256_file(ROOT / "environment.json") if (ROOT / "environment.json").exists() else None,
    }
    history = []
    if FROZEN.exists():
        old = json.loads(FROZEN.read_text())
        if old["config_hash"] == chash:
            print("already frozen with this config hash:", chash)
            return 0
        if not a.new_version:
            raise SystemExit("protocol already frozen with a different config. "
                             "Use --new-version REASON only for a documented harness/config bug.")
        # flat history: the earlier entries, then the old record itself (its history list removed)
        history = old.pop("history", []) + [old]
        record["new_version_reason"] = a.new_version
    record["history"] = history
    FROZEN.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(f"frozen protocol {record['protocol_version']} hash={chash} runs={len(plan)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
