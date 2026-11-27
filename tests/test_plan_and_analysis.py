"""Execution-order counterbalancing and the paired / block-level statistics."""
import math

import numpy as np
import pandas as pd
import pytest

from lenlat import analysis as an
from lenlat.plan import execution_plan, position_balance
from lenlat.traces import ARMS


def test_plan_is_complete_balanced_and_deterministic():
    """The main plan must list all 36 runs once, be reproducible from its seed, keep each
    session's runs contiguous and each block's arms back to back, balance arm positions,
    and alternate the budget order between seed blocks."""
    kw = dict(seeds=[101, 202, 303], budgets=[512, 2048], loads=["low", "high"], order_seed=777)
    plan = execution_plan(**kw)
    assert len(plan) == 36 and len({p["run_id"] for p in plan}) == 36
    assert plan == execution_plan(**kw)
    # every arm occupies every position equally often (12 blocks / 3 positions)
    assert position_balance(plan) == {arm: [4, 4, 4] for arm in ARMS}
    # one server session per (seed, budget); its runs are contiguous
    sessions = [p["session_id"] for p in plan]
    order = list(dict.fromkeys(sessions))
    assert len(order) == 6 and sessions == [s for s in order for _ in range(6)]
    # the three arms of a matched block run back to back inside one session
    for i in range(0, 36, 3):
        blk = plan[i:i + 3]
        assert {p["arm"] for p in blk} == set(ARMS)
        assert len({(p["seed"], p["budget"], p["load"], p["session_id"]) for p in blk}) == 1
    # budget order alternates between seed blocks
    first_budget = [next(p["budget"] for p in plan if p["seed"] == s) for s in (101, 202, 303)]
    assert first_budget == [512, 2048, 512]
    assert execution_plan(**{**kw, "order_seed": 778}) != plan


def _summary(vals):
    """Run-summary frame from {(budget, load, seed, arm): value}, value in column 'm'."""
    rows = []
    for (budget, load, seed, arm), v in vals.items():
        rows.append({"budget": budget, "load": load, "seed": seed, "arm": arm, "m": v})
    return pd.DataFrame(rows)


def test_paired_effects_and_aggregate():
    """Paired effects must be per-block differences and ratios, and their aggregate must
    give the geometric-mean ratio, the difference range and the count of blocks where
    the treatment is worse."""
    vals = {}
    for seed, a in zip((1, 2, 3), (1.0, 2.0, 4.0)):
        vals[(512, "high", seed, "A_distributed")] = a
        vals[(512, "high", seed, "B_clustered")] = 3 * a
        vals[(512, "high", seed, "C_shuffled")] = a
    eff = an.paired_effects(_summary(vals), "m", treat="B_clustered")
    assert list(eff["ratio"]) == [3.0, 3.0, 3.0] and list(eff["diff"]) == [2.0, 4.0, 8.0]
    agg = an.aggregate_effects(eff).iloc[0]
    assert agg["ratio_geomean"] == pytest.approx(3.0) and agg["n_blocks_treat_worse"] == 3
    assert agg["diff_min"] == 2.0 and agg["diff_max"] == 8.0 and agg["n_blocks"] == 3


def test_aggregate_reports_nonfinite_instead_of_hiding_it():
    """A non-finite paired effect must be counted in n_nonfinite and make the
    geometric-mean ratio NaN instead of being dropped."""
    vals = {(512, "high", 1, "A_distributed"): 1.0, (512, "high", 1, "B_clustered"): float("inf"),
            (512, "high", 2, "A_distributed"): 1.0, (512, "high", 2, "B_clustered"): 2.0}
    agg = an.aggregate_effects(an.paired_effects(_summary(vals), "m", treat="B_clustered")).iloc[0]
    assert agg["n_nonfinite"] == 1 and math.isnan(agg["ratio_geomean"])


def _run_df(scale, rng, n_ids=12, reps=8):
    """Synthetic exposure-probe requests: `n_ids` dataset ids replayed `reps` times, with
    ttft_sched = scale x a per-id base x (1 + up to 10 % noise)."""
    rows = []
    for i in range(n_ids):
        base = 0.1 + 0.05 * i
        for k in range(reps):
            rows.append({"role": "probe", "phase": "exposure", "dataset_id": f"d{i}",
                         "ttft_sched": scale * base * (1 + 0.1 * rng.random())})
    return pd.DataFrame(rows)


def test_two_stage_bootstrap_recovers_a_known_ratio_and_keeps_pairing():
    """When B is exactly 2 x A per request, the bootstrap ratio interval must be exactly
    [2, 2], which holds only if both arms share each resampling draw."""
    rng = np.random.default_rng(0)
    records = {}
    for seed in (1, 2, 3):
        a = _run_df(1.0, rng)
        b = a.copy()
        b["ttft_sched"] = 2.0 * a["ttft_sched"]          # B is exactly 2x A, request by request
        records[seed] = {"A_distributed": a, "B_clustered": b}
    out = an.two_stage_bootstrap(records, treat="B_clustered", base="A_distributed", n_boot=300)
    assert out["ratio_ci95"][0] == pytest.approx(2.0) and out["ratio_ci95"][1] == pytest.approx(2.0)
    assert out["n_blocks"] == 3 and out["n_boot_nonfinite"] == 0


def test_two_stage_bootstrap_handles_deadline_misses():
    """Bootstrap draws whose P95 is a miss must be counted in n_boot_nonfinite, not
    silently dropped."""
    rng = np.random.default_rng(1)
    records = {}
    for seed in (1, 2):
        a = _run_df(1.0, rng)
        b = a.copy()
        b.loc[b.index[:40], "ttft_sched"] = None          # >5% misses => P95 is +inf in most draws
        records[seed] = {"A_distributed": a, "B_clustered": b}
    out = an.two_stage_bootstrap(records, treat="B_clustered", base="A_distributed", n_boot=200)
    assert out["n_boot_nonfinite"] > 0                    # reported, not silently dropped


def test_interaction_effects_quantify_how_the_budget_changes_the_clustering_effect():
    """interaction_effects must give the clustering ratio at each budget, their quotient
    and the difference of differences, per seed block."""
    from lenlat.report import interaction_effects
    rows = []
    for seed in (1, 2):
        for budget, (a, b) in {512: (1.0, 4.0), 2048: (1.0, 2.0)}.items():
            rows += [{"budget": budget, "load": "high", "seed": seed, "arm": "A_distributed", "m": a},
                     {"budget": budget, "load": "high", "seed": seed, "arm": "B_clustered", "m": b},
                     {"budget": budget, "load": "high", "seed": seed, "arm": "C_shuffled", "m": a}]
    out = interaction_effects(pd.DataFrame(rows), "m", [2048, 512])
    assert list(out["ratio_b512"]) == [4.0, 4.0] and list(out["ratio_b2048"]) == [2.0, 2.0]
    assert list(out["ratio_b512_over_ratio_b2048"]) == [2.0, 2.0]
    assert list(out["diff_b512_minus_diff_b2048"]) == [2.0, 2.0]
