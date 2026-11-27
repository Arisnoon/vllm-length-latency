"""Latency summaries with deadline-miss semantics, and the recovery-time metric.

Missing latencies (errors, timeouts, no content) are DEADLINE MISSES: they enter
order statistics as +inf, so a percentile can legitimately be "inf" (reported as
"> timeout") instead of being silently computed over survivors only.

Recovery (predeclared in protocol.md):
  * signal   : MEDIAN of a per-probe value over a window (not a rolling P95). Two
               values are supported and both are reported:
                 "adjusted" (primary)  r_i = TTFT_i / T0(n_i), the probe's schedule-relative
                                       TTFT divided by the baseline TTFT expected for a prompt
                                       of its length, T0(n) = a + b*n fitted on the SAME run's
                                       baseline-phase probes. Probes have different natural
                                       lengths, so raw TTFT differs between probes even on an
                                       idle server; r removes that.
                 "raw" (sensitivity)   TTFT_i itself.
  * windows  : non-overlapping, width `window_s`, anchored at the scheduled arrival
               of the last long request (`t_anchor`); a probe belongs to the window
               that contains its SCHEDULED time
  * valid    : a window with >= `min_probes` probes
  * recovered: the first run of `consecutive` valid windows whose medians are all
               <= `tolerance` x baseline median of the same value. An invalid window
               breaks the run.
  * time     : END of the last confirming window minus `t_anchor` (the moment the
               criterion is actually confirmed; never back-dated). The start of the
               first confirming window is reported separately as `onset_s`.
  * censored : if the criterion is not met within `horizon_s`, the result is
               right-censored at the horizon (`recovered=False`), never 0 or dropped.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

INF = float("inf")


def as_latency(x) -> float:
    """None/NaN -> +inf (deadline miss)."""
    if x is None:
        return INF
    x = float(x)
    return INF if math.isnan(x) else x


def percentile_with_misses(values, q: float) -> float:
    """Nearest-rank ("higher") percentile where misses count as +inf.

    q in [0, 100]. Returns nan for an empty sample, inf if the q-th order
    statistic is a miss.
    """
    v = np.sort(np.array([as_latency(x) for x in values], dtype=float))
    n = len(v)
    if n == 0:
        return float("nan")
    # nearest rank: the ceil(q/100 * n)-th smallest value (1-based), clamped to [1, n];
    # e.g. P95 of 20 values is the 19th smallest, P95 of 80 values the 76th
    k = max(0, min(n - 1, int(math.ceil(q / 100.0 * n)) - 1))
    return float(v[k])


def median_with_misses(values) -> float:
    """Median with misses as +inf (average of the two middle order statistics)."""
    v = np.sort(np.array([as_latency(x) for x in values], dtype=float))
    n = len(v)
    if n == 0:
        return float("nan")
    if n % 2:
        return float(v[n // 2])
    a, b = v[n // 2 - 1], v[n // 2]
    return INF if math.isinf(b) else float((a + b) / 2.0)


@dataclass
class RecoveryResult:
    """Outcome of the recovery rule for one run and one signal, with the parameters used
    and the per-window detail. Times are seconds after `t_anchor`; the baseline median and
    threshold are in the unit of the signal (a ratio for "adjusted", seconds for "raw")."""
    recovered: bool                 # False => right-censored at horizon_s
    recovery_time_s: float          # confirm time, or horizon_s when censored
    onset_s: float | None           # start of first confirming window (supplementary)
    baseline_median_s: float
    threshold_s: float
    n_baseline_probes: int
    horizon_s: float
    window_s: float
    min_probes: int
    consecutive: int
    tolerance: float
    windows: list[dict]

    def to_dict(self) -> dict:
        """All fields as a plain dict (windows included), e.g. for JSON."""
        return asdict(self)


def compute_recovery(*, probe_sched: list[float], probe_ttft: list, t_anchor: float,
                     baseline_ttft: list, window_s: float, min_probes: int,
                     consecutive: int, tolerance: float, horizon_s: float) -> RecoveryResult:
    """See module docstring. `probe_sched`/`probe_ttft` are all probes of the run
    (schedule time from run start, schedule-relative TTFT or None)."""
    assert len(probe_sched) == len(probe_ttft)
    base = median_with_misses(baseline_ttft)
    thr = tolerance * base
    n_win = int(math.floor(horizon_s / window_s + 1e-9))   # whole windows inside the horizon
    windows = []
    for w in range(n_win):
        lo, hi = t_anchor + w * window_s, t_anchor + (w + 1) * window_s
        # membership by SCHEDULED time, half-open [lo, hi); start_s/end_s below are
        # relative to t_anchor
        vals = [probe_ttft[i] for i, t in enumerate(probe_sched) if lo <= t < hi]
        valid = len(vals) >= min_probes
        med = median_with_misses(vals) if vals else float("nan")
        windows.append({
            "index": w, "start_s": w * window_s, "end_s": (w + 1) * window_s,
            "n_probes": len(vals), "valid": valid, "median_ttft_s": med,
            "n_misses": sum(1 for x in vals if math.isinf(as_latency(x))),
            "below_threshold": bool(valid and med <= thr),
        })
    streak, first = 0, None
    recovered, t_rec, onset = False, float(horizon_s), None   # default: censored at the horizon
    for w in windows:
        if w["below_threshold"]:
            if streak == 0:
                first = w
            streak += 1
            if streak >= consecutive:
                # confirmed at the END of this window; the streak's start is only the onset
                recovered, t_rec, onset = True, float(w["end_s"]), float(first["start_s"])
                break
        else:
            # an invalid window or one above the threshold resets the streak
            streak, first = 0, None
    return RecoveryResult(
        recovered=recovered, recovery_time_s=t_rec, onset_s=onset,
        baseline_median_s=base, threshold_s=thr, n_baseline_probes=len(baseline_ttft),
        horizon_s=float(horizon_s), window_s=float(window_s), min_probes=int(min_probes),
        consecutive=int(consecutive), tolerance=float(tolerance), windows=windows)


def fit_baseline_length_model(n_tokens: list[int], ttft: list) -> dict:
    """Least-squares T0(n) = a + b*n on baseline probes (misses are ignored for the fit
    and reported). Falls back to a constant (the median) if fewer than 4 usable points
    or no spread in n."""
    pts = [(float(n), float(t)) for n, t in zip(n_tokens, ttft)
           if t is not None and not math.isnan(float(t)) and not math.isinf(float(t))]
    out = {"n_points": len(pts), "n_missing": len(n_tokens) - len(pts), "a": float("nan"),
           "b": 0.0, "floor": float("nan"), "kind": "none"}
    if not pts:
        return out
    ns = np.array([p[0] for p in pts])
    ts = np.array([p[1] for p in pts])
    out["floor"] = 0.25 * float(ts.min())   # lower bound for T0(n), see expected_baseline_ttft
    if len(pts) >= 4 and float(np.ptp(ns)) > 0:
        b, a = np.polyfit(ns, ts, 1)   # polyfit returns the highest power first: slope, intercept
        resid = ts - (a + b * ns)
        out.update(a=float(a), b=float(b), kind="linear",
                   r2=float(1 - resid.var() / ts.var()) if ts.var() > 0 else float("nan"),
                   resid_rel_sd=float(np.std(resid / np.maximum(a + b * ns, out["floor"]))))
    else:
        out.update(a=float(np.median(ts)), b=0.0, kind="constant")
    return out


def expected_baseline_ttft(model: dict, n_tokens: float) -> float:
    """T0(n), floored at a quarter of the fastest baseline TTFT so it stays positive."""
    if model["kind"] == "none":
        return float("nan")
    # A fitted line can reach zero or below (negative intercept or slope) for prompt
    # lengths at the edge of the fitted range, and dividing by it would explode the ratio.
    return max(model["a"] + model["b"] * float(n_tokens), model["floor"])


def length_adjusted(model: dict, n_tokens: list[int], ttft: list) -> list:
    """r_i = TTFT_i / T0(n_i); misses stay None (=> +inf downstream)."""
    out = []
    for n, t in zip(n_tokens, ttft):
        if t is None or (isinstance(t, float) and math.isnan(t)):
            out.append(None)
        else:
            # +inf stays +inf; with no usable baseline (kind "none") T0 is NaN, so the
            # ratio is NaN, which as_latency also treats as a miss
            out.append(float(t) / expected_baseline_ttft(model, n))
    return out
