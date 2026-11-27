"""Figure helper behaviour on edge cases the main run did not hit (inputs are made up)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from lenlat import figures as F  # noqa: E402
from lenlat import plotstyle as ps  # noqa: E402


def _frame(per_seed: dict, extra: dict | None = None) -> pd.DataFrame:
    """Long-format frame, one row per (seed, arm) with the value in column 'm'; `extra`
    adds columns given per seed in arm order."""
    rows = []
    for seed, vals in per_seed.items():
        for k, (arm, v) in enumerate(zip(F.ARMS, vals)):
            r = {"seed": seed, "arm": arm, "m": v}
            if extra:
                r.update({c: extra[c][seed][k] for c in extra})
            rows.append(r)
    return pd.DataFrame(rows)


def _texts(ax) -> list[str]:
    """Sorted strings of every text drawn on `ax` (value labels and notes)."""
    return sorted(t.get_text() for t in ax.texts)


def test_misses_are_pinned_and_labelled_not_dropped_on_a_log_axis(tmp_path):
    """On a log axis a miss (+inf) must be drawn pinned to the top and labelled
    '> timeout', its arm must get no mean label, and there must be headroom above the
    largest finite value."""
    ps.apply_style()
    fig, ax = plt.subplots()
    ps.log_axis(ax)
    g = _frame({1: [1.5, float("inf"), 2.0], 2: [1.4, 30.0, 1.9]})
    F.seed_points(ax, g, "m", [1, 2])
    fig.savefig(tmp_path / "miss.png")                      # renders without error
    pinned = [ln for ln in ax.lines if list(ln.get_ydata()) == [F.MISS_Y]]
    assert len(pinned) == 1                                  # the miss is drawn ...
    assert "> timeout" in _texts(ax)                         # ... and labelled
    assert _texts(ax) == sorted(["> timeout", "1.45", "1.95"])   # no mean for the arm with a miss
    assert ax.get_ylim()[1] >= 30.0 * 4.0 * 0.99             # headroom above the largest finite value
    plt.close(fig)


def test_median_counts_censored_runs_as_above_the_horizon():
    """The median label must count censored runs as above the horizon ('> 120s' when the
    median itself is censored), and censored runs must be drawn hollow."""
    ps.apply_style()
    fig, ax = plt.subplots()
    rec = {1: [True, True, True], 2: [True, True, False], 3: [True, False, False]}
    g = _frame({1: [36.0, 72.0, 36.0], 2: [48.0, 84.0, 120.0], 3: [60.0, 120.0, 120.0]},
               extra={"recovered": rec})
    F.seed_points(ax, g, "m", [1, 2, 3], censor_col="recovered", horizon=120.0, summary="median")
    # A: median(36, 48, 60) = 48; B: one censored -> median(72, 84, >120) = 84;
    # C: two censored -> median is beyond the horizon
    assert _texts(ax) == sorted(["48s", "84s", "> 120s"])
    hollow = [c for c in ax.collections if (c.get_facecolor()[0][:3] == matplotlib.colors.to_rgb(ps.SURFACE)).all()]
    assert len(hollow) == 3                                  # the three censored runs are drawn hollow
    plt.close(fig)
