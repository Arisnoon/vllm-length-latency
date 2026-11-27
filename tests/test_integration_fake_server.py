"""End-to-end harness test against the FAKE server (tests/fake_vllm.py).

Exercises: trace building -> open-loop replay -> telemetry side-car -> scoring ->
per-run summary -> matched-block tables -> figures. Everything is written into
pytest's tmp_path. Nothing here is an experimental result.
"""
import copy
import json
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from lenlat import data as dt
from lenlat import traces as tr

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.jsonl"

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="data manifest not built yet")


def _free_port() -> int:
    """A TCP port on 127.0.0.1 that the OS reports free right now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def fake_server():
    """Start tests/fake_vllm.py on a free port with the manifest's token counts, wait for
    /health, yield its base URL, and terminate it after the module's tests."""
    port = _free_port()
    proc = subprocess.Popen([sys.executable, str(ROOT / "tests" / "fake_vllm.py"), "--port", str(port),
                             "--manifest", str(MANIFEST), "--sec-per-token", "2e-5", "--budget", "2048"])
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(100):
            try:
                urllib.request.urlopen(url + "/health", timeout=1)
                break
            except Exception:
                time.sleep(0.1)
        else:
            raise RuntimeError("fake server did not start")
        yield url
    finally:
        proc.terminate()
        proc.wait(timeout=10)


@pytest.fixture(scope="module")
def pipeline(fake_server, tmp_path_factory):
    """Run one matched block (3 arms) on the fake server and build the result tables."""
    from lenlat.config import load_config
    from lenlat.report import build_tables
    from lenlat.runner import PromptStore, execute_run

    tmp_path = tmp_path_factory.mktemp("fake_pipeline")
    cfg = copy.deepcopy(load_config(ROOT / "configs" / "study.yaml"))
    cfg["workload"].update(budgets=[2048], loads={"high": {"bg_period_s": 0.5}})
    cfg["analysis"] = {"deadline_s": 1.0, "recovery": {"baseline_skip_s": 0.5, "window_s": 1.0, "min_probes": 3,
                                                       "consecutive": 3, "tolerance": 1.5, "tolerance_raw": 1.5,
                                                       "horizon_s": 8.0}}
    manifest = dt.read_jsonl(MANIFEST)
    cal = sorted((r for r in manifest if r["split"] == "calibration"), key=lambda r: r["dataset_id"])
    shorts = [r for r in cal if r["group"] == "short"]
    longs = [r for r in cal if r["group"] == "long"]
    params = tr.TraceParams(baseline_s=3, exposure_s=12, recovery_s=8, probe_period_s=0.25,
                            bg_period_s=0.5, long_fraction=0.25)
    seed = 1
    block = tr.build_block(seed=seed, load="high", params=params, probe_pool=shorts[:6],
                           bg_short_pool=shorts[6:12], bg_long_pool=longs[:4])
    runs, traces = tmp_path / "runs", tmp_path / "traces"
    traces.mkdir()
    for arm in tr.ARMS:
        dt.write_jsonl(traces / f"s{seed}_high_{arm}.jsonl", block[arm]["rows"])
    (traces / "index.json").write_text(json.dumps({"pool_ids": {
        "probe": [r["dataset_id"] for r in shorts[:6]], "bg_short": [r["dataset_id"] for r in shorts[6:12]],
        "bg_long": [r["dataset_id"] for r in longs[:4]]}}))

    store = PromptStore(cfg, manifest)
    limits = {"request_timeout_s": 30, "dispatch_lag_max_s": 0.2, "dispatch_lag_p99_s": 0.1,
              "telemetry_interval_s": 0.1, "idle_poll_s": 0.05}
    statuses = []
    for i, arm in enumerate(tr.ARMS):
        meta = {"run_id": f"s{seed}_b2048_high_{arm}", "arm": arm, "seed": seed, "load": "high",
                "budget": 2048, "exec_index": i, "session_id": "fake", "protocol_hash": "test"}
        statuses.append(execute_run(cfg=cfg, base_url=fake_server, trace=block[arm], store=store,
                                    out_dir=runs / meta["run_id"], run_meta=meta,
                                    warmup_ids=[shorts[0]["dataset_id"]], limits=limits))
    out = build_tables(cfg, runs, tmp_path / "results", n_boot=40, label="fake-server test")
    return {"cfg": cfg, "tmp": tmp_path, "runs": runs, "traces": traces, "seed": seed,
            "statuses": statuses, "tables": out}


def test_runs_complete_and_tables_are_consistent(pipeline):
    """The whole harness on the fake server must complete all three arms without failures
    and give consistent tables: equal input tokens, telemetry and server timings present,
    verified invariants, every expected file, and a worse probe P95 for B than for A."""
    import pandas as pd
    tmp_path = pipeline["tmp"]
    for st in pipeline["statuses"]:
        assert st["status"] == "completed", st
        assert st["n_failed"] == 0
    assert pipeline["tables"] == {"n_runs": 3, "n_matched_blocks": 1, "invariants_ok": True}
    summary = pd.read_csv(tmp_path / "results" / "run_summary.csv").set_index("arm")
    assert set(summary.index) == set(tr.ARMS)
    assert summary["input_tokens_scheduled"].nunique() == 1            # same input tokens in all arms
    assert summary["probe_exposure_n"].nunique() == 1
    assert summary["peak_waiting"].notna().all()                       # telemetry was recorded
    assert (summary["server_timing_coverage"] == 1.0).all()            # per-request server timings captured
    assert (summary["probe_exposure_server_queue_p95"] >= 0).all()
    # client TTFT can never be shorter than what the server reports for queue + prefill
    assert (summary["probe_exposure_frontend_residual_p50"] > -1e-3).all()
    assert summary["recovery_time_s"].between(3.0, 8.0).all()          # >= 3 confirming windows, <= horizon
    inv = json.loads((tmp_path / "results" / "invariants_verified.json").read_text())
    assert inv["all_ok"] and inv["blocks"][0]["input_tokens_equal"]
    # the simulator is strict FCFS, so back-to-back long prompts must hurt the probes it serves
    a, b = summary.loc["A_distributed"], summary.loc["B_clustered"]
    assert b["probe_exposure_ttft_sched_p95"] > a["probe_exposure_ttft_sched_p95"]
    for name in ("paired_effects.csv", "aggregate_effects.csv", "bootstrap_primary.json", "tables.md",
                 "recovery_windows.csv", "run_inventory.csv"):
        assert (tmp_path / "results" / name).exists(), name


def test_figures_render_from_the_run_logs(pipeline):
    """Every predeclared figure (fig1 to fig6) must render from real run logs in PNG, SVG
    and PDF, each file over 2000 bytes."""
    pytest.importorskip("matplotlib")
    from lenlat.figures import Dirs, make_all
    tmp_path = pipeline["tmp"]
    dirs = Dirs(runs=pipeline["runs"], traces=pipeline["traces"], results=tmp_path / "results",
                out=tmp_path / "figures", env=ROOT / "environment.json")
    made = make_all(pipeline["cfg"], dirs, [pipeline["seed"]])
    names = {p.name for p in made}
    for stem in ("fig1_length_histogram", "fig2_timeline_high_b2048", "fig3_p95_ttft", "fig4_recovery",
                 "fig5_quality_deadline", "fig6_probe_ttft_decomposition"):
        for ext in ("png", "svg", "pdf"):
            assert f"{stem}.{ext}" in names
    assert all(p.stat().st_size > 2000 for p in made)
