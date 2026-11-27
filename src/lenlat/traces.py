"""Trace construction for the three arms and the invariants that make them comparable.

One *matched block* = (trace seed, load level). Within a block the three arms
replay the SAME requests at the SAME planned timestamps; the only thing that
differs is which background request occupies which background arrival slot.

Timeline of one run (seconds from run start, all open-loop):

    [0, baseline_s)                       baseline : short probes only
    [baseline_s, baseline_s+exposure_s)   exposure : short probes + mixed background
    [.., .. + recovery_s)                 recovery : short probes only

Arms (background slots are numbered 0..n_bg-1 in time order; the LAST slot always
holds the same pinned "terminal" long request in every arm):

    A distributed : long requests on evenly spaced slots (gaps differ by <= 1 slot)
    B clustered   : long requests on the final n_long contiguous slots
    C shuffled    : seeded permutation of the background order (terminal pinned)
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import numpy as np

from .util import canonical_json, sha256_text

ARMS = ("A_distributed", "B_clustered", "C_shuffled")

# Independent RNG stream ids (combined with the trace seed via SeedSequence).
_STREAM_PROBE_JITTER = 1
_STREAM_BG_JITTER = 2
_STREAM_PROBE_IDS = 3
_STREAM_BG_LONG_IDS = 4
_STREAM_BG_SHORT_IDS = 5
_STREAM_SHUFFLE = 6


@dataclass(frozen=True)
class TraceParams:
    """Timing of one trace: phase lengths and arrival periods in seconds of schedule
    time, the share of background slots that hold long prompts, and the jitter width."""
    baseline_s: float
    exposure_s: float
    recovery_s: float
    probe_period_s: float
    bg_period_s: float
    long_fraction: float
    jitter: float = 0.5  # stratified jitter width as a fraction of the period

    def validate(self) -> None:
        """Assert positive durations and periods, 0 < long_fraction < 1, 0 <= jitter <= 1."""
        assert self.baseline_s > 0 and self.exposure_s > 0 and self.recovery_s > 0
        assert self.probe_period_s > 0 and self.bg_period_s > 0
        assert 0 < self.long_fraction < 1
        assert 0 <= self.jitter <= 1


def _rng(seed: int, stream: int) -> np.random.Generator:
    """Reproducible generator for one (trace seed, stream id) pair; streams are independent."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream)]))


def _stratified_times(n: int, period: float, jitter: float, rng: np.random.Generator,
                      offset: float = 0.0) -> list[float]:
    """One arrival per period, placed uniformly inside the central `jitter` share of it.

    Fixed, seeded, open-loop. Gaps are bounded in [(1-jitter)*period, (1+jitter)*period].
    """
    u = rng.random(n)
    k = np.arange(n)
    # arrival k lies in [k + (1-jitter)/2, k + (1+jitter)/2) periods after `offset`
    t = offset + (k + (1.0 - jitter) / 2.0 + jitter * u) * period
    return [round(float(x), 6) for x in t]


def _cycle_ids(pool: list[str], n: int, rng: np.random.Generator) -> list[str]:
    """n draws as concatenated seeded permutations of `pool` (balanced replays)."""
    assert len(pool) > 0
    out: list[str] = []
    while len(out) < n:
        perm = [pool[i] for i in rng.permutation(len(pool))]
        out.extend(perm)
    return out[:n]


def distributed_long_positions(n_bg: int, n_long: int) -> list[int]:
    """Evenly spaced slots with the last long pinned to the last slot."""
    assert 0 < n_long <= n_bg
    # k-th long on slot floor((k+1)*n_bg/n_long) - 1: consecutive gaps differ by at most
    # one slot, and k = n_long-1 lands exactly on the last slot n_bg-1
    return [((k + 1) * n_bg) // n_long - 1 for k in range(n_long)]


def clustered_long_positions(n_bg: int, n_long: int) -> list[int]:
    """The last `n_long` slots, contiguous (arm B), ending on the last slot."""
    assert 0 < n_long <= n_bg
    return list(range(n_bg - n_long, n_bg))


def _phase_of(t: float, p: TraceParams) -> str:
    """Phase of schedule time `t`; a boundary instant belongs to the later phase."""
    if t < p.baseline_s:
        return "baseline"
    if t < p.baseline_s + p.exposure_s:
        return "exposure"
    return "recovery"


def build_block(*, seed: int, load: str, params: TraceParams, probe_pool: list[dict],
                bg_short_pool: list[dict], bg_long_pool: list[dict]) -> dict[str, dict]:
    """Build the three arm traces of one matched block.

    Pools are lists of manifest rows (need `dataset_id`, `n_prompt_tokens`,
    `prompt_sha256`, `group`). Pool order must be deterministic (caller sorts).
    """
    params.validate()
    by_id = {r["dataset_id"]: r for r in probe_pool + bg_short_pool + bg_long_pool}
    assert len(by_id) == len(probe_pool) + len(bg_short_pool) + len(bg_long_pool), \
        "pools must be disjoint"
    assert all(r["group"] == "short" for r in probe_pool + bg_short_pool)
    assert all(r["group"] == "long" for r in bg_long_pool)

    total_s = params.baseline_s + params.exposure_s + params.recovery_s
    # whole periods only; + 1e-9 keeps an exact multiple from being lost to float error
    n_probe = int(np.floor(total_s / params.probe_period_s + 1e-9))
    n_bg = int(np.floor(params.exposure_s / params.bg_period_s + 1e-9))
    n_long = int(round(params.long_fraction * n_bg))
    n_short = n_bg - n_long
    assert n_long >= 2 and n_short >= 1, (n_bg, n_long)

    probe_t = _stratified_times(n_probe, params.probe_period_s, params.jitter,
                                _rng(seed, _STREAM_PROBE_JITTER))
    bg_t = _stratified_times(n_bg, params.bg_period_s, params.jitter,
                             _rng(seed, _STREAM_BG_JITTER), offset=params.baseline_s)

    probe_ids = _cycle_ids([r["dataset_id"] for r in probe_pool], n_probe,
                           _rng(seed, _STREAM_PROBE_IDS))
    long_ids = _cycle_ids([r["dataset_id"] for r in bg_long_pool], n_long,
                          _rng(seed, _STREAM_BG_LONG_IDS))
    short_ids = _cycle_ids([r["dataset_id"] for r in bg_short_pool], n_short,
                           _rng(seed, _STREAM_BG_SHORT_IDS))

    # Canonical occurrences. The last long occurrence is the pinned terminal request.
    long_occ = [(f"bL{k:03d}", did) for k, did in enumerate(long_ids)]
    short_occ = [(f"bS{k:03d}", did) for k, did in enumerate(short_ids)]
    terminal = long_occ[-1]

    def order_from_positions(positions: list[int]) -> list[tuple[str, str]]:
        """Background order with the long occurrences on `positions` and the short ones
        on the other slots, each kind in canonical order (so the terminal long, the last
        long occurrence, takes the highest long position)."""
        pos = set(positions)
        assert len(pos) == n_long
        li, si, out = iter(long_occ), iter(short_occ), []
        for slot in range(n_bg):
            out.append(next(li) if slot in pos else next(si))
        return out

    orders = {
        "A_distributed": order_from_positions(distributed_long_positions(n_bg, n_long)),
        "B_clustered": order_from_positions(clustered_long_positions(n_bg, n_long)),
    }
    # C shuffles every occurrence except the terminal long, which stays on the last slot
    rest = long_occ[:-1] + short_occ
    perm = _rng(seed, _STREAM_SHUFFLE).permutation(len(rest))
    orders["C_shuffled"] = [rest[i] for i in perm] + [terminal]

    def row(occ_id, did, role, slot_kind, slot_index, t, is_terminal=False):
        """One trace row: the occurrence, its slot, planned time and phase, plus the
        manifest fields (group, prompt tokens, prompt hash) of its dataset id."""
        m = by_id[did]
        return {
            "occ_id": occ_id, "dataset_id": did, "role": role, "group": m["group"],
            "slot_kind": slot_kind, "slot_index": slot_index, "scheduled_at": t,
            "phase": _phase_of(t, params), "n_prompt_tokens": int(m["n_prompt_tokens"]),
            "prompt_sha256": m["prompt_sha256"], "is_terminal_long": bool(is_terminal),
        }

    probe_rows = [row(f"p{k:04d}", did, "probe", "probe", k, probe_t[k])
                  for k, did in enumerate(probe_ids)]

    out: dict[str, dict] = {}
    for arm in ARMS:
        bg_rows = [row(occ, did, "background", "bg", slot, bg_t[slot],
                       is_terminal=(occ == terminal[0]))
                   for slot, (occ, did) in enumerate(orders[arm])]
        # occ_id breaks timestamp ties, so the row order is fully determined
        rows = sorted(probe_rows + bg_rows, key=lambda r: (r["scheduled_at"], r["occ_id"]))
        meta = {
            "arm": arm, "seed": int(seed), "load": load, "params": asdict(params),
            "n_requests": len(rows), "n_probe": n_probe, "n_bg": n_bg,
            "n_bg_long": n_long, "n_bg_short": n_short,
            "t_exposure_start": params.baseline_s,
            "t_exposure_end": params.baseline_s + params.exposure_s,
            "t_end_of_schedule": total_s,
            "t_last_long_scheduled": bg_t[-1],
            "terminal_occ_id": terminal[0], "terminal_dataset_id": terminal[1],
            "input_tokens_total": int(sum(r["n_prompt_tokens"] for r in rows)),
            "long_slot_positions": [s for s, (occ, _) in enumerate(orders[arm])
                                    if occ.startswith("bL")],
        }
        meta["rows_sha256"] = rows_hash(rows)
        out[arm] = {"meta": meta, "rows": rows}
    check_block_invariants(out)
    return out


def rows_hash(rows: list[dict]) -> str:
    """SHA-256 of the canonical JSON of `rows` (sensitive to row order and every field)."""
    return sha256_text(canonical_json(rows))


def _multiset(rows: list[dict]) -> Counter:
    """Request identities (occurrence, dataset id, role, group, tokens, prompt hash) as a
    multiset, ignoring slot and time."""
    return Counter((r["occ_id"], r["dataset_id"], r["role"], r["group"],
                    r["n_prompt_tokens"], r["prompt_sha256"]) for r in rows)


def check_trace(trace: dict) -> None:
    """Self-consistency of a single arm trace."""
    rows, meta = trace["rows"], trace["meta"]
    p = TraceParams(**meta["params"])
    assert len({r["occ_id"] for r in rows}) == len(rows), "occurrence ids must be unique"
    ts = [r["scheduled_at"] for r in rows]
    assert ts == sorted(ts), "rows must be in schedule order"
    assert ts[0] >= 0 and ts[-1] < meta["t_end_of_schedule"]
    for r in rows:
        assert r["phase"] == _phase_of(r["scheduled_at"], p)
        if r["role"] == "probe":
            assert r["group"] == "short", "probes must be short"
        else:
            assert r["phase"] == "exposure", "background only during exposure"
    # baseline and recovery are short-only
    assert all(r["group"] == "short" and r["role"] == "probe"
               for r in rows if r["phase"] != "exposure")
    bg = sorted((r for r in rows if r["role"] == "background"), key=lambda r: r["slot_index"])
    assert [r["slot_index"] for r in bg] == list(range(meta["n_bg"]))
    assert [r["scheduled_at"] for r in bg] == sorted(r["scheduled_at"] for r in bg)
    last = bg[-1]
    assert last["group"] == "long" and last["is_terminal_long"], "terminal slot must be long"
    assert sum(r["is_terminal_long"] for r in rows) == 1
    assert last["scheduled_at"] == meta["t_last_long_scheduled"]
    long_pos = [r["slot_index"] for r in bg if r["group"] == "long"]
    assert long_pos == meta["long_slot_positions"]
    assert len(long_pos) == meta["n_bg_long"]
    assert max(r["scheduled_at"] for r in rows if r["group"] == "long") == last["scheduled_at"], \
        "no long request may be scheduled after the terminal long slot"
    assert meta["input_tokens_total"] == sum(r["n_prompt_tokens"] for r in rows)
    assert meta["rows_sha256"] == rows_hash(rows)
    n_bg, n_long = meta["n_bg"], meta["n_bg_long"]
    if meta["arm"] == "A_distributed":
        assert long_pos == distributed_long_positions(n_bg, n_long)
        gaps = np.diff([-1] + long_pos)   # from a virtual slot -1, so the first gap counts too
        assert gaps.max() - gaps.min() <= 1, "distributed gaps must be maximally even"
    elif meta["arm"] == "B_clustered":
        assert long_pos == clustered_long_positions(n_bg, n_long), "clustered must be contiguous"


def check_block_invariants(block: dict[str, dict]) -> None:
    """Every invariant the comparison relies on. Raises AssertionError on violation."""
    assert set(block) == set(ARMS), set(block)
    for arm in ARMS:
        assert block[arm]["meta"]["arm"] == arm
        check_trace(block[arm])
    ref = block[ARMS[0]]
    ref_rows, ref_meta = ref["rows"], ref["meta"]
    ref_ts = [r["scheduled_at"] for r in ref_rows]
    ref_probes = [r for r in ref_rows if r["role"] == "probe"]
    ref_bg_ts = sorted(r["scheduled_at"] for r in ref_rows if r["role"] == "background")
    ref_hist = sorted(r["n_prompt_tokens"] for r in ref_rows)
    meta_keys = ("seed", "load", "params", "n_requests", "n_probe", "n_bg", "n_bg_long",
                 "n_bg_short", "t_exposure_start", "t_exposure_end", "t_end_of_schedule",
                 "t_last_long_scheduled", "terminal_occ_id", "terminal_dataset_id",
                 "input_tokens_total")
    for arm in ARMS[1:]:
        rows, meta = block[arm]["rows"], block[arm]["meta"]
        # 1. identical request multiset, including how often each dataset id is replayed
        assert _multiset(rows) == _multiset(ref_rows), f"{arm}: request multiset differs"
        assert Counter(r["dataset_id"] for r in rows) == Counter(r["dataset_id"] for r in ref_rows)
        # 2. identical input-token sum and length histogram (per phase and overall)
        assert sorted(r["n_prompt_tokens"] for r in rows) == ref_hist, f"{arm}: length histogram"
        for ph in ("baseline", "exposure", "recovery"):
            a = sorted(r["n_prompt_tokens"] for r in rows if r["phase"] == ph)
            b = sorted(r["n_prompt_tokens"] for r in ref_rows if r["phase"] == ph)
            assert a == b, f"{arm}: per-phase length histogram differs in {ph}"
        # 3. identical planned arrival timestamps for the whole workload
        assert [r["scheduled_at"] for r in rows] == ref_ts, f"{arm}: arrival timestamps differ"
        assert sorted(r["scheduled_at"] for r in rows if r["role"] == "background") == ref_bg_ts
        # 4. probes are the same requests at the same timestamps
        assert [r for r in rows if r["role"] == "probe"] == ref_probes, f"{arm}: probes differ"
        # 5. same schedule duration, phases, counts, terminal long request and slot
        for k in meta_keys:
            assert meta[k] == ref_meta[k], f"{arm}: meta[{k}] differs"
        term = [r for r in rows if r["is_terminal_long"]][0]
        ref_term = [r for r in ref_rows if r["is_terminal_long"]][0]
        assert term == ref_term, f"{arm}: terminal long request/slot differs"
    # the arms must actually differ in ordering (otherwise there is no treatment)
    pos = {arm: tuple(block[arm]["meta"]["long_slot_positions"]) for arm in ARMS}
    assert pos["A_distributed"] != pos["B_clustered"], "A and B are identical; no treatment"


def token_rate_profile(rows: list[dict], window_s: float, t_end: float) -> list[int]:
    """Scheduled input tokens per `window_s` window. This is the TREATMENT: it is
    expected to differ between arms even though the totals are identical."""
    n = int(np.ceil(t_end / window_s))
    out = [0] * n
    for r in rows:
        # a row at or after t_end is counted in the last window
        out[min(int(r["scheduled_at"] // window_s), n - 1)] += r["n_prompt_tokens"]
    return out
