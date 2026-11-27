#!/usr/bin/env python3
"""Run the experiment matrix (resumable).

    uv run python scripts/07_run.py --stage main                 # full matrix, resumable
    uv run python scripts/07_run.py --stage main --dry-run       # print the execution plan
    uv run python scripts/07_run.py --stage main --rerun-block 101,512,high   # rerun one matched block
    uv run python scripts/07_run.py --stage pilot --only-arms A_distributed

One server session per (seed block, token budget); 2 loads x 3 arms inside it, in the
counterbalanced order from `lenlat.plan`. On resume:

- completed runs are skipped;
- an interrupted run is archived under _archive/ (never deleted) and repeated;
- a run marked `protocol_violation` stays in place and is skipped (reported at the end).

A protocol violation is fixed by re-running the WHOLE matched block (--rerun-block),
never a single arm. That archives all of the block's runs as superseded.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat import data as dt  # noqa: E402
from lenlat import server as sv  # noqa: E402
from lenlat.config import config_hash, load_config, sha256_file  # noqa: E402
from lenlat.plan import execution_plan, position_balance  # noqa: E402
from lenlat.runner import PromptStore, execute_run, warmup  # noqa: E402
from lenlat.traces import ARMS  # noqa: E402


def log(msg: str) -> None:
    """Print a progress line prefixed with the wall-clock time (HH:MM:SS), flushed at once."""
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def archive(path: Path, why: str) -> None:
    """Move `path` to _archive/<name>.<why>.<n> beside it (first free n); nothing is deleted."""
    dest_root = path.parent / "_archive"
    dest_root.mkdir(exist_ok=True)
    n = 0
    while (dest_root / f"{path.name}.{why}.{n}").exists():
        n += 1
    shutil.move(str(path), str(dest_root / f"{path.name}.{why}.{n}"))
    log(f"archived {path.name} -> _archive/{path.name}.{why}.{n}")


def run_status(run_dir: Path) -> str | None:
    """The `status` in run_dir/status.json; None without the file, 'corrupt' if not JSON."""
    p = run_dir / "status.json"
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text()).get("status")
    except json.JSONDecodeError:
        return "corrupt"


def load_trace(stage: str, seed: int, load: str, arm: str, index: dict) -> dict:
    """Load one arm's trace (rows and .meta.json) after checking its hash against `index`.

    Reads traces/<stage>/s<seed>_<load>_<arm>.jsonl and the .meta.json beside it; raises
    AssertionError if the trace file's SHA-256 differs from the one in index.json.
    """
    path = ROOT / "traces" / stage / f"s{seed}_{load}_{arm}.jsonl"
    entry = next(b for b in index["blocks"] if b["seed"] == seed and b["load"] == load)
    assert sha256_file(path) == entry["arms"][arm]["file_sha256"], f"trace file changed: {path}"
    meta = json.loads(path.with_suffix("").with_suffix(".meta.json").read_text())
    return {"rows": dt.read_jsonl(path), "meta": meta}


def main() -> int:
    """Run the matrix of one stage, one vLLM server session at a time (resumable).

    Main stage: refuses unless configs/study.yaml matches configs/protocol_frozen.json and
    traces/main/index.json was built from it. Writes <runs>/<stage>/plan.json, where
    <runs> is runs/ or --runs-root; with --dry-run it then only prints the plan. Then,
    per session (seed block x budget) with work left: start vLLM, warm it up, and
    execute every run that is neither completed nor a protocol violation. A run writes
    <runs>/<stage>/<run_id>/ (see lenlat.runner.execute_run); a session writes
    <runs>/<stage>/_sessions/<session_id>.<n>/ (server log, effective config, warm-up,
    and session_error.txt on failure). Prompts are rebuilt from the raw dataset and
    checked against data/manifest.jsonl. Returns 2 if a session fails, else 0;
    remaining runs and protocol violations are only logged.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["main", "pilot"], required=True)
    ap.add_argument("--config", default="configs/study.yaml")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--rerun-block", default=None, help="seed,budget,load")
    ap.add_argument("--only-arms", default=None, help="comma list (pilot only)")
    ap.add_argument("--only-loads", default=None, help="comma list (pilot only)")
    ap.add_argument("--only-budgets", default=None, help="comma list (pilot only)")
    ap.add_argument("--max-sessions", type=int, default=None)
    ap.add_argument("--archive-existing", action="store_true",
                    help="pilot only: move every existing run of this stage to _archive/ first")
    ap.add_argument("--runs-root", default=None,
                    help="write run directories under this folder instead of runs/ (plumbing rehearsals)")
    a = ap.parse_args()

    cfg = load_config(a.config)
    chash = config_hash(cfg)
    w = cfg["workload"]
    stage_dir = (Path(a.runs_root) if a.runs_root else ROOT / "runs") / a.stage
    stage_dir.mkdir(parents=True, exist_ok=True)

    if a.stage == "main":
        frozen = ROOT / "configs" / "protocol_frozen.json"
        if not frozen.exists():
            raise SystemExit("main stage requires configs/protocol_frozen.json (run scripts/freeze_protocol.py)")
        fz = json.loads(frozen.read_text())
        if fz["config_hash"] != chash:
            raise SystemExit("configs/study.yaml differs from the frozen protocol; refusing to run main")
        seeds = w["seeds"]
    else:
        seeds = w["pilot_seeds"]

    index = json.loads((ROOT / "traces" / a.stage / "index.json").read_text())
    if index["config_hash"] != chash and a.stage == "main":
        raise SystemExit("traces were built from a different config; rebuild with 06_build_traces.py")
    plan = execution_plan(seeds=seeds, budgets=w["budgets"], loads=list(w["loads"]),
                          order_seed=w["execution_order_seed"])
    if a.stage == "pilot":
        # keep the entries selected by --only-arms / --only-loads / --only-budgets (main ignores them)
        keep = lambda p: ((not a.only_arms or p["arm"] in a.only_arms.split(","))
                          and (not a.only_loads or p["load"] in a.only_loads.split(","))
                          and (not a.only_budgets or str(p["budget"]) in a.only_budgets.split(",")))
        plan = [p for p in plan if keep(p)]
    # written on every invocation, --dry-run included
    (stage_dir / "plan.json").write_text(json.dumps(
        {"config_hash": chash, "plan": plan, "arm_position_balance": position_balance(plan)}, indent=2))
    if a.dry_run:
        for p in plan:
            print(p["exec_index"], p["session_id"], p["run_id"])
        print("arm position balance:", position_balance(plan))
        return 0

    if a.archive_existing:
        if a.stage != "pilot":
            raise SystemExit("--archive-existing is only allowed for the pilot stage")
        for p in plan:
            rd = stage_dir / p["run_id"]
            if rd.exists():
                archive(rd, "superseded")

    if a.rerun_block:
        # archive all three arms of the block; the session loop below then runs them again
        seed_s, budget_s, load_s = a.rerun_block.split(",")
        for arm in ARMS:
            rd = stage_dir / f"s{seed_s}_b{budget_s}_{load_s}_{arm}"
            if rd.exists():
                archive(rd, "superseded")

    manifest = dt.read_jsonl(ROOT / "data" / "manifest.jsonl")
    store = PromptStore(cfg, manifest)
    # untimed warm-up from calibration ids only: session_warm once per server start,
    # run_warm before every run
    cal = sorted((r for r in manifest if r["split"] == "calibration"), key=lambda r: r["dataset_id"])
    cal_short = [r["dataset_id"] for r in cal if r["group"] == "short"]
    cal_long = [r["dataset_id"] for r in cal if r["group"] == "long"]
    wu = cfg["warmup"]
    session_warm = cal_short[:wu["session_short_n"]] + cal_long[:wu["session_long_n"]]
    run_warm = cal_short[:wu["run_short_n"]]
    limits = dict(cfg["limits"])

    # session ids in plan order; one server start per session (one seed block and budget)
    sessions: list[str] = []
    for p in plan:
        if p["session_id"] not in sessions:
            sessions.append(p["session_id"])
    done_sessions = 0
    for session_id in sessions:
        # completed and protocol-violation runs stay as they are; a violation is redone only
        # through --rerun-block
        todo = [p for p in plan if p["session_id"] == session_id
                and run_status(stage_dir / p["run_id"]) not in ("completed", "protocol_violation")]
        if not todo:
            continue
        # --max-sessions counts only sessions that had runs to do
        if a.max_sessions is not None and done_sessions >= a.max_sessions:
            break
        budget = todo[0]["budget"]
        # a new session directory per server start (.0, .1, ...): earlier attempts' logs are kept
        n = 0
        while (stage_dir / "_sessions" / f"{session_id}.{n}").exists():
            n += 1
        sdir = stage_dir / "_sessions" / f"{session_id}.{n}"
        server = sv.VllmServer(cfg, budget, sdir)
        log(f"=== session {session_id}.{n}: starting vLLM (max_num_batched_tokens={budget})")
        try:
            info = server.start()
            log(f"server ready after {info['ready_after_s']:.0f}s")
            eff = sv.parse_startup_log(server.log_path)
            (sdir / "effective_config.json").write_text(json.dumps(eff, indent=2, sort_keys=True))
            t = time.monotonic()
            swu = warmup(server.base_url, store, session_warm)
            dt.write_jsonl(sdir / "session_warmup.jsonl", swu)
            log(f"session warm-up: {len(swu)} requests in {time.monotonic() - t:.1f}s")
            for p in todo:
                rd = stage_dir / p["run_id"]
                # leftover of an interrupted attempt: archive it and repeat the run from its start
                if rd.exists():
                    archive(rd, "incomplete")
                trace = load_trace(a.stage, p["seed"], p["load"], p["arm"], index)
                # server_session_dir: repository-relative if sdir lies under ROOT, else only its name
                run_meta = {**p, "stage": a.stage, "protocol_hash": chash, "config": cfg["_path"],
                            "server_session_dir": (str(sdir.relative_to(ROOT)) if sdir.is_relative_to(ROOT)
                                                   else sdir.name),
                            "trace_file_sha256": sha256_file(
                                ROOT / "traces" / a.stage / f"s{p['seed']}_{p['load']}_{p['arm']}.jsonl"),
                            "model": cfg["model"], "server": cfg["server"]}
                t = time.monotonic()
                log(f"run {p['exec_index']:>3} {p['run_id']} ...")
                if not server.alive():
                    raise RuntimeError("vLLM server died")
                st = execute_run(cfg=cfg, base_url=server.base_url, trace=trace, store=store,
                                 out_dir=rd, run_meta=run_meta, warmup_ids=run_warm, limits=limits)
                log(f"    -> {st['status']} in {time.monotonic() - t:.0f}s, failed={st['n_failed']}, "
                    f"lag max={st['dispatch']['max_s'] * 1e3:.1f}ms p99={st['dispatch']['p99_s'] * 1e3:.1f}ms, "
                    f"drained@{st['drained_at_s']:.0f}s {st['violations'] or ''}")
                time.sleep(cfg["limits"]["inter_run_pause_s"])
        except KeyboardInterrupt:
            log("interrupted; stopping server")
            raise
        except Exception:
            log("session failed:\n" + traceback.format_exc())
            (sdir / "session_error.txt").write_text(traceback.format_exc())
            return 2
        finally:
            server.stop()
            log(f"=== session {session_id}.{n}: server stopped")
        done_sessions += 1
    remaining = [p["run_id"] for p in plan
                 if run_status(stage_dir / p["run_id"]) not in ("completed", "protocol_violation")]
    viol = [p["run_id"] for p in plan if run_status(stage_dir / p["run_id"]) == "protocol_violation"]
    log(f"done. remaining={len(remaining)} protocol_violations={viol}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
