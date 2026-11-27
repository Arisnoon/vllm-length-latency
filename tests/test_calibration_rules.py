"""The mechanical calibration rules (protocol.md section 6) on synthetic inputs.

Inputs here are made up to exercise the arithmetic; they are not measurements.
"""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from lenlat import calibration as cb
from lenlat.config import load_config

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(not (ROOT / "data" / "manifest.jsonl").exists(), reason="manifest not built")


@pytest.fixture()
def sandbox(tmp_path):
    """Copy configs/study.yaml into tmp_path and return (tmp_path, CalibrationPaths) with
    every calibration path under tmp_path, so the rules never touch the real files."""
    shutil.copy(ROOT / "configs" / "study.yaml", tmp_path / "study.yaml")
    paths = cb.CalibrationPaths(runs=tmp_path / "runs", smoke=tmp_path / "smoke", results=tmp_path / "results",
                                frozen=tmp_path / "protocol_frozen.json",
                                tokenizer_alignment=tmp_path / "tokenizer_alignment.json")
    paths.results.mkdir()
    return tmp_path, paths


def _summary(cap_small, cap_large, trunc=0.0, f1=0.4, long_e2e_p95=2.6):
    """Made-up calibration_summary.json content for budgets 512 and 2048."""
    def budget(cap):
        """One budget's summary entry with mix capacity `cap`."""
        return {"mix_capacity_tok_per_s": cap, "finish_length_frac": trunc,
                "short": {"f1": f1, "solo_e2e_p95": 0.9}, "long": {"f1": f1, "solo_e2e_p95": long_e2e_p95}}
    return {"budgets": {"512": budget(cap_small), "2048": budget(cap_large)}}


def test_derive_uses_the_conservative_common_capacity_and_fixed_rules(sandbox):
    """derive must use the slower budget's capacity and the fixed rules: probe share at
    most 15 % within the period clamp, window = 4 probe periods, loads at their target
    utilisation, deadline max(3, ceil(3 x solo long P95)) and the default output cap."""
    tmp, paths = sandbox
    (paths.results / "calibration_summary.json").write_text(json.dumps(_summary(8000.0, 9500.0)))
    cfg = load_config(tmp / "study.yaml")
    d = cb.derive(cfg, paths)
    assert d["common_capacity_C"] == 8000.0 and d["slower_budget"] == "512"
    # probe period: smallest 0.5 s multiple with probe share <= 15 %, clamped to [1.5, 4]
    share = d["mean_tokens"]["probe"] / d["probe_period_s"] / 8000.0
    assert share <= 0.15 + 1e-9 and cb.PROBE_PERIOD_MIN_S <= d["probe_period_s"] <= cb.PROBE_PERIOD_MAX_S
    assert d["recovery_window_s"] == 4 * d["probe_period_s"]
    for name, u in cb.LOAD_LEVELS:
        assert abs(d["loads"][name]["realised_utilisation"] - u) < 0.03
    assert d["loads"]["low"]["bg_period_s"] > d["loads"]["high"]["bg_period_s"]
    assert d["deadline_s"] == 8.0                       # max(3, ceil(3 x 2.6))
    assert d["output_cap_rule"] == "keep 32"


def test_output_cap_rule_switches_above_one_percent_truncation(sandbox):
    """Above 1 % truncated calibration answers, derive must switch the output cap to 64."""
    tmp, paths = sandbox
    (paths.results / "calibration_summary.json").write_text(json.dumps(_summary(8000.0, 9000.0, trunc=0.0477)))
    d = cb.derive(load_config(tmp / "study.yaml"), paths)
    assert d["output_cap_rule"] == "use 64"


def test_apply_derived_writes_values_and_refuses_low_quality_or_frozen(sandbox):
    """apply-derived must write the derived values into the config without losing its
    comments, and refuse when mean F1 fails the quality gate or after the freeze."""
    tmp, paths = sandbox
    (paths.results / "calibration_summary.json").write_text(json.dumps(_summary(8000.0, 9000.0, trunc=0.05)))
    cfg = load_config(tmp / "study.yaml")
    d = cb.derive(cfg, paths)
    cb.apply_derived(cfg, paths)
    new = yaml.safe_load((tmp / "study.yaml").read_text())
    assert new["workload"]["probe_period_s"] == d["probe_period_s"]
    assert new["workload"]["loads"]["high"]["bg_period_s"] == d["loads"]["high"]["bg_period_s"]
    assert new["generation"]["max_tokens"] == 64 and new["analysis"]["deadline_s"] == d["deadline_s"]
    assert (tmp / "study.yaml").read_text().count("#") > 10          # comments survive the rewrite

    (paths.results / "calibration_summary.json").write_text(json.dumps(_summary(8000.0, 9000.0, f1=0.05)))
    cb.derive(cfg, paths)
    with pytest.raises(SystemExit):
        cb.apply_derived(cfg, paths)
    paths.frozen.write_text("{}")
    with pytest.raises(SystemExit):
        cb.apply_derived(cfg, paths)


def _checks(stable: bool, lag_ms: float = 4.0, tol_adj: float = 1.10, tol_raw: float = 1.15):
    """Made-up pilot_checks.json content: one arm-A stability run plus rule-10 tolerances."""
    run = {"run_id": "r", "arm": "A_distributed", "stable": stable, "n_failed": 0, "waiting_at_exposure_end": 0.0,
           "drift_ratio": 1.0, "p95_first_third": 1.0, "p95_last_third": 1.0,
           "dispatch_lag_max_ms": lag_ms, "dispatch_lag_p99_ms": lag_ms / 2}
    return {"runs": [run], "tolerance_adjusted": {"rule_value": tol_adj}, "tolerance_raw": {"rule_value": tol_raw}}


def test_apply_check_steps_down_then_gives_up_and_writes_tolerances_when_stable(sandbox):
    """apply-check must step 'high' down while the stability run is unstable (exit 3), give
    up when the ladder is exhausted or dispatch lag is over the limit (exit 4), and write
    both tolerances with protocol_version 1 when stable (exit 0)."""
    tmp, paths = sandbox
    cfg = load_config(tmp / "study.yaml")
    paths.state.write_text(json.dumps({"high_level": 0}))
    (paths.results / "pilot_checks.json").write_text(json.dumps(_checks(stable=False)))
    assert cb.apply_check(cfg, paths) == cb.EXIT_STEPPED_DOWN
    assert json.loads(paths.state.read_text())["high_level"] == 1
    assert cb.apply_check(cfg, paths) == cb.EXIT_STEPPED_DOWN
    assert cb.apply_check(cfg, paths) == cb.EXIT_GIVE_UP          # ladder exhausted

    paths.state.write_text(json.dumps({"high_level": 0}))
    (paths.results / "pilot_checks.json").write_text(json.dumps(_checks(stable=True, lag_ms=80.0)))
    assert cb.apply_check(cfg, paths) == cb.EXIT_GIVE_UP          # dispatch fidelity violated

    (paths.results / "pilot_checks.json").write_text(json.dumps(_checks(stable=True, tol_raw=1.25)))
    assert cb.apply_check(cfg, paths) == cb.EXIT_STABLE
    new = yaml.safe_load((tmp / "study.yaml").read_text())
    assert new["analysis"]["recovery"]["tolerance"] == 1.10
    assert new["analysis"]["recovery"]["tolerance_raw"] == 1.25 and new["protocol_version"] == 1


def test_calibration_mix_interleaves_long_requests():
    """The capacity-burst mix for long fraction 0.25 must hold 24 short and 8 long
    requests, with every fourth request long."""
    mix = cb.calibration_mix([f"s{i}" for i in range(5)], [f"l{i}" for i in range(3)], 0.25)
    assert len(mix) == 32 and sum(m.startswith("l") for m in mix) == 8
    assert [i for i, m in enumerate(mix) if m.startswith("l")] == [3 + 4 * k for k in range(8)]
