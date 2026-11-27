"""Post hoc helpers (lenlat.posthoc) on small synthetic request tables.

Inputs here are made up to exercise the arithmetic; they are not measurements.
"""
import math

import numpy as np
import pandas as pd

from lenlat import posthoc as ph


def _requests(rows):
    """Request table from tuples in the column order used throughout this file."""
    cols = ["occ_id", "role", "group", "phase", "scheduled_at", "n_prompt_tokens", "first_content_at",
            "ttft_sched", "ttft_req", "server_queue_s", "server_prefill_s", "e2e_sched", "ok", "em",
            "response_text"]
    return pd.DataFrame([dict(zip(cols, r)) for r in rows])


def test_backlog_series_is_request_level_and_counts_misses_as_never_done():
    """The backlog must count a prompt as arrived at its planned time and done only at its
    first content token, so a failed request never leaves the backlog."""
    df = _requests([
        ("p0", "probe", "short", "baseline", 0.0, 100, 0.5, 0.5, 0.5, 0.0, 0.5, 0.6, True, True, "x"),
        ("b0", "background", "long", "exposure", 1.0, 1000, 3.0, 2.0, 2.0, 0.5, 1.5, 3.1, True, True, "y"),
        ("b1", "background", "short", "exposure", 2.0, 200, None, None, None, None, None, None, False, False, ""),
    ])
    s = ph.backlog_series(df, np.array([0.0, 0.4, 0.5, 1.0, 2.9, 3.0, 10.0]))
    assert s["arrived"].tolist() == [100, 100, 100, 1100, 1300, 1300, 1300]
    # a prompt counts as done only when its first token is seen; the failed one never is
    assert s["done"].tolist() == [0, 0, 100, 100, 100, 1100, 1100]
    assert s["backlog"].iloc[-1] == 200


def test_deadline_counts_and_paired_losses_use_integers():
    """Deadline counts must be exact integers per category and phase, and the paired loss
    against A must be derived from them (lost, points of n_probe, share of A's count)."""
    def run(late_ids):
        """Ten exposure probes, the first six correct; those in `late_ids` end after 9 s, the
        rest after 1 s."""
        rows = []
        for i in range(10):
            e2e = 9.0 if i in late_ids else 1.0
            rows.append((f"p{i}", "probe", "short", "exposure", float(i), 100, e2e, e2e, e2e, 0.0, 0.1, e2e,
                         True, i < 6, "a"))
        return _requests(rows)
    counts = []
    for arm, late in (("A_distributed", set()), ("B_clustered", {0, 1, 7}), ("C_shuffled", set())):
        c = ph.deadline_counts(run(late), deadline_s=6.0)
        counts.append({"seed": 1, "budget": 512, "load": "high", "arm": arm, **c})
    counts = pd.DataFrame(counts)
    b = counts.set_index("arm").loc["B_clustered"]
    assert (b["probe_em"], b["probe_on_time"], b["probe_correct_on_time"]) == (6, 7, 4)
    assert (b["probe_late"], b["probe_late_and_correct"], b["probe_exposure_late"]) == (3, 2, 3)
    loss = ph.paired_deadline_losses(counts).set_index("contrast").loc["B_clustered vs A_distributed"]
    assert loss["lost"] == 2 and math.isclose(loss["lost_pp"], 20.0) and math.isclose(loss["lost_relative"], 2 / 6)


def test_tail_decomposition_takes_the_nearest_rank_probe_itself():
    """The decomposition must use the nearest-rank P95 probe itself (19th of 20) and split
    that probe's own TTFT, not subtract percentiles."""
    rows = []
    for i in range(20):                       # 20 exposure probes; nearest-rank P95 = 19th smallest
        ttft = 1.0 + i
        rows.append((f"p{i}", "probe", "short", "exposure", float(i), 100, ttft, ttft, ttft,
                     ttft - 0.5, 0.4, ttft, True, True, "a"))
    out = ph.tail_decomposition(_requests(rows))
    assert out["p95_rank"] == 19 and out["p95_ttft_sched_s"] == 19.0
    assert math.isclose(out["p95_probe_queue_s"], 18.5) and math.isclose(out["p95_probe_residual_s"], 0.1)
    assert out["tail_n"] == 2


def test_output_identity_counts_differences_per_pair():
    """Per role and group, output identity must count the responses that differ between
    each pair of arms and those identical in all three."""
    base = [("p0", "probe", "short", "exposure", 0.0, 1, 0.1, 0.1, 0.1, 0, 0.1, 0.1, True, True, "x"),
            ("b0", "background", "long", "exposure", 1.0, 1, 0.1, 0.1, 0.1, 0, 0.1, 0.1, True, True, "y")]
    a, b, c = _requests(base), _requests(base), _requests(base)
    c.loc[c.occ_id == "b0", "response_text"] = "z"
    rows = {(r["role"], r["group"]): r for r in ph.output_identity({"A_distributed": a, "B_clustered": b,
                                                                     "C_shuffled": c})}
    assert rows[("probe", "short")]["identical_all_three"] == 1
    bg = rows[("background", "long")]
    assert (bg["differ_AB"], bg["differ_AC"], bg["differ_BC"], bg["identical_all_three"]) == (0, 1, 1, 0)
