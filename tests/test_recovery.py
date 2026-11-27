"""Recovery metric: confirmation time, censoring, misses-as-infinity."""
import math

import pytest

from lenlat.recovery import (INF, compute_recovery, median_with_misses,
                             percentile_with_misses)

KW = dict(window_s=5.0, min_probes=3, consecutive=3, tolerance=1.10, horizon_s=60.0)


def _probes(latency_fn, t0=100.0, n=120, period=1.0):
    """Probe schedule times t0 + 0.25 + k x period and their latencies
    latency_fn(time since t0)."""
    sched = [t0 + 0.25 + k * period for k in range(n)]
    return sched, [latency_fn(t - t0) for t in sched]


def test_percentile_treats_misses_as_infinite():
    """Percentiles must use the nearest rank with misses as +inf, so 6 % misses make the
    P95 a miss, and an empty sample must give NaN."""
    vals = [0.1] * 94 + [None] * 6                 # 6% misses -> P95 is a miss
    assert math.isinf(percentile_with_misses(vals, 95))
    assert percentile_with_misses([0.1] * 96 + [None] * 4, 95) == 0.1
    assert percentile_with_misses([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 95) == 10   # nearest rank
    assert percentile_with_misses([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 50) == 5
    assert math.isnan(percentile_with_misses([], 95))
    assert percentile_with_misses([float("nan"), 1.0], 100) == INF


def test_median_with_misses():
    """The median must treat misses as +inf and be infinite when the upper middle value is
    a miss."""
    assert median_with_misses([1, 2, 3]) == 2
    assert median_with_misses([1, 2, 3, 4]) == 2.5
    assert median_with_misses([1, None, None]) == INF
    assert median_with_misses([1, 2, None, None]) == INF     # upper middle is a miss
    assert median_with_misses([1, 2, 3, None]) == 2.5


def test_immediate_recovery_is_confirmed_after_three_windows_not_backdated():
    """A run already at baseline must be reported recovered at the end of the third
    confirming window (15 s), not back-dated to 0."""
    sched, ttft = _probes(lambda dt: 0.10)
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    assert r.recovered and r.onset_s == 0.0
    assert r.recovery_time_s == 15.0        # end of 3rd confirming window, not 0


def test_recovery_after_elevated_period():
    """After 22 s of elevated latency the onset must be the first window with a low median
    (20 s) and recovery must be confirmed three windows later (35 s)."""
    # elevated for 22 s after the anchor -> windows 0..3 are high; window 4 = [20,25) is
    # mixed, but its median is already low (most of its probes come after 22 s)
    sched, ttft = _probes(lambda dt: 2.0 if dt < 22 else 0.10)
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    assert r.recovered
    assert [w["below_threshold"] for w in r.windows[:8]] == [False] * 4 + [True] * 4
    assert r.onset_s == 20.0 and r.recovery_time_s == 35.0


def test_relapse_resets_the_streak():
    """A window above the threshold must reset the streak, so recovery needs three new
    consecutive windows after a relapse."""
    def lat(dt):
        """High latency for the first 10 s and again from 20 to 25 s, baseline otherwise."""
        if dt < 10 or 20 <= dt < 25:
            return 3.0
        return 0.10
    sched, ttft = _probes(lat)
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    # windows: 0,1 high | 2,3 ok | 4 high (relapse) | 5,6,7 ok -> confirmed at end of window 7
    assert r.recovered and r.onset_s == 25.0 and r.recovery_time_s == 40.0


def test_not_recovered_is_right_censored_at_horizon():
    """A run that never recovers must be right-censored at the horizon (not recovered,
    60 s, no onset), never reported as 0."""
    sched, ttft = _probes(lambda dt: 5.0)
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    assert r.recovered is False and r.recovery_time_s == 60.0 and r.onset_s is None
    assert r.recovery_time_s != 0


def test_late_recovery_without_enough_confirming_windows_is_censored():
    """A recovery that starts too close to the horizon for three confirming windows must
    be censored at the horizon."""
    # recovers only in the last two windows of the horizon: 2 < 3 consecutive -> censored
    sched, ttft = _probes(lambda dt: 5.0 if dt < 50 else 0.10)
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    assert not r.recovered and r.recovery_time_s == 60.0


def test_timeouts_count_as_slow_not_as_missing():
    """Timed-out probes must count as infinitely slow, so windows full of timeouts are not
    mistaken for recovery."""
    # all probes in the first 30 s time out (None): must NOT look recovered
    sched, ttft = _probes(lambda dt: None if dt < 30 else 0.10)
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    assert r.windows[0]["n_misses"] == 5 and math.isinf(r.windows[0]["median_ttft_s"])
    assert r.recovered and r.onset_s == 30.0 and r.recovery_time_s == 45.0


def test_sparse_windows_are_invalid_and_break_the_streak():
    """Windows with fewer than min_probes probes must be invalid and must not confirm
    recovery."""
    sched, ttft = _probes(lambda dt: 0.10, period=4.0, n=40)    # ~1 probe per 5 s window
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    assert not any(w["valid"] for w in r.windows)
    assert not r.recovered and r.recovery_time_s == 60.0


def test_tolerance_boundary_and_window_assignment_by_scheduled_time():
    """A median exactly at tolerance x baseline must count as recovered and one just above
    it must not, with probes binned into windows by scheduled time."""
    sched, ttft = _probes(lambda dt: 0.11)                      # exactly 1.10 x baseline
    r = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                         baseline_ttft=[0.10] * 20, **KW)
    assert r.threshold_s == pytest.approx(0.11) and r.recovered
    sched, ttft = _probes(lambda dt: 0.1101)
    r2 = compute_recovery(probe_sched=sched, probe_ttft=ttft, t_anchor=100.0,
                          baseline_ttft=[0.10] * 20, **KW)
    assert not r2.recovered
    assert all(w["n_probes"] == 5 for w in r.windows)           # probes binned by schedule


# ---- length-adjusted signal ------------------------------------------------------------

from lenlat.recovery import expected_baseline_ttft, fit_baseline_length_model, length_adjusted


def test_baseline_length_model_recovers_a_linear_relation():
    """The baseline model must recover an exact linear TTFT(n) = a + b n, and adjusting the
    same points by it must give 1 for each."""
    n = [300, 1000, 2500, 4000, 5000, 5900]
    ttft = [0.02 + 4e-5 * x for x in n]
    m = fit_baseline_length_model(n, ttft)
    assert m["kind"] == "linear" and m["a"] == pytest.approx(0.02) and m["b"] == pytest.approx(4e-5)
    assert expected_baseline_ttft(m, 3000) == pytest.approx(0.14)
    adj = length_adjusted(m, n, ttft)
    assert all(a == pytest.approx(1.0) for a in adj)


def test_baseline_model_ignores_misses_and_falls_back_to_constant():
    """The baseline model must ignore misses, fall back to the median with fewer than 4
    points (to 'none' with no point at all), and keep misses as None when adjusting."""
    m = fit_baseline_length_model([1000, 2000, 3000], [0.1, None, 0.3])
    assert m["kind"] == "constant" and m["n_missing"] == 1 and m["a"] == pytest.approx(0.2)
    assert length_adjusted(m, [1000, 5000], [0.2, None]) == [pytest.approx(1.0), None]
    assert fit_baseline_length_model([1000], [None])["kind"] == "none"


def test_expected_baseline_is_floored_so_tiny_prompts_do_not_explode():
    """The expected baseline TTFT must be floored at a quarter of the fastest baseline
    TTFT, so a negative intercept cannot make it negative for short prompts."""
    m = fit_baseline_length_model([3000, 4000, 5000, 6000], [0.10, 0.14, 0.18, 0.22])   # a = -0.02
    assert m["a"] < 0
    assert expected_baseline_ttft(m, 100) == pytest.approx(0.25 * 0.10)       # floor, not negative


def test_length_adjustment_removes_probe_length_noise_from_recovery():
    """On an idle server with mixed probe lengths, the length-adjusted signal must stay at
    1 and recover within three windows, while raw window medians move by more than the
    tolerance."""
    # idle server, but probes alternate between short and long prompts: raw window medians
    # swing with the mix, adjusted ones do not.
    lengths = [1000, 1200, 5900, 5800, 6000, 1100] * 20   # windows of 3: mostly-short, then mostly-long
    sched = [100.0 + 0.25 + k for k in range(len(lengths))]
    ttft = [0.02 + 4e-5 * n for n in lengths]
    base_n, base_t = lengths[:18], ttft[:18]
    m = fit_baseline_length_model(base_n, base_t)
    kw = dict(probe_sched=sched, t_anchor=100.0, window_s=3.0, min_probes=3, consecutive=3,
              tolerance=1.10, horizon_s=60.0)
    adj = compute_recovery(probe_ttft=length_adjusted(m, lengths, ttft),
                           baseline_ttft=length_adjusted(m, base_n, base_t), **kw)
    assert adj.recovered and adj.recovery_time_s == 9.0
    assert all(abs(w["median_ttft_s"] - 1.0) < 1e-6 for w in adj.windows)
    raw = compute_recovery(probe_ttft=ttft, baseline_ttft=base_t, **kw)
    meds = [w["median_ttft_s"] for w in raw.windows]
    assert max(meds) / min(meds) > 1.10               # raw medians move although nothing changed
