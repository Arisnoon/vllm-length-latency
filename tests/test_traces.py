"""Trace invariants: the three arms must be the same workload, reordered."""
import copy
from collections import Counter

import pytest

from lenlat import traces as tr


def _pools(n_probe=7, n_bs=9, n_bl=5):
    """Synthetic probe, background-short and background-long pools (disjoint ids, distinct
    token counts)."""
    def mk(prefix, n, group, base):
        """`n` manifest-like rows <prefix><i> in `group` with base + 37 i tokens."""
        return [{"dataset_id": f"{prefix}{i}", "n_prompt_tokens": base + 37 * i,
                 "prompt_sha256": f"h-{prefix}{i}", "group": group} for i in range(n)]
    return mk("p", n_probe, "short", 2000), mk("s", n_bs, "short", 2500), mk("l", n_bl, "long", 12000)


PARAMS = tr.TraceParams(baseline_s=30, exposure_s=120, recovery_s=60,
                        probe_period_s=1.0, bg_period_s=2.0, long_fraction=0.25)


def _block(seed=11, params=PARAMS):
    """A matched block (all three arms) built from the synthetic pools."""
    p, s, l = _pools()
    return tr.build_block(seed=seed, load="t", params=params, probe_pool=p,
                          bg_short_pool=s, bg_long_pool=l)


def test_block_passes_all_invariants():
    """A freshly built block must pass every invariant and contain exactly the three arms."""
    block = _block()
    tr.check_block_invariants(block)
    assert set(block) == set(tr.ARMS)


def test_same_multiset_tokens_and_timestamps_across_arms():
    """Every arm must replay the same requests with the same token counts at the same
    planned times, with identical probes."""
    block = _block()
    a, b, c = (block[x]["rows"] for x in tr.ARMS)
    for other in (b, c):
        assert Counter(r["dataset_id"] for r in other) == Counter(r["dataset_id"] for r in a)
        assert sum(r["n_prompt_tokens"] for r in other) == sum(r["n_prompt_tokens"] for r in a)
        assert sorted(r["n_prompt_tokens"] for r in other) == sorted(r["n_prompt_tokens"] for r in a)
        assert [r["scheduled_at"] for r in other] == [r["scheduled_at"] for r in a]
        assert [r for r in other if r["role"] == "probe"] == [r for r in a if r["role"] == "probe"]


def test_counts_and_phases():
    """Request counts must follow from the durations and periods, baseline and recovery
    must hold only short probes, and background requests must fall in exposure."""
    block = _block()
    m = block["A_distributed"]["meta"]
    assert m["n_probe"] == 210 and m["n_bg"] == 60 and m["n_bg_long"] == 15 and m["n_bg_short"] == 45
    rows = block["A_distributed"]["rows"]
    assert all(r["role"] == "probe" and r["group"] == "short" for r in rows if r["phase"] != "exposure")
    assert all(r["phase"] == "exposure" for r in rows if r["role"] == "background")
    assert all(30 <= r["scheduled_at"] < 150 for r in rows if r["role"] == "background")


def test_arm_shapes():
    """B must put the longs on the final contiguous slots, A must space them evenly, C must
    differ from both, all must pin the terminal slot, and B's longs must span far less
    time than A's."""
    block = _block()
    a = block["A_distributed"]["meta"]["long_slot_positions"]
    b = block["B_clustered"]["meta"]["long_slot_positions"]
    c = block["C_shuffled"]["meta"]["long_slot_positions"]
    assert b == list(range(45, 60))                       # contiguous, ends at exposure end
    assert a[-1] == b[-1] == c[-1] == 59                  # terminal slot pinned
    gaps = [a[0] + 1] + [y - x for x, y in zip(a, a[1:])]
    assert set(gaps) == {4}                               # evenly spaced
    assert c != a and c != b                              # shuffle differs for this seed
    # clustered concentrates long arrivals in time; distributed does not
    def span(arm):
        """Seconds between the first and the last long arrival of `arm`."""
        t = [r["scheduled_at"] for r in block[arm]["rows"] if r["group"] == "long"]
        return max(t) - min(t)
    assert span("B_clustered") < 0.35 * span("A_distributed")


def test_terminal_long_identical_in_all_arms_and_last_long():
    """Every arm must have one terminal long request, identical across arms, and it must be
    the last long request scheduled."""
    block = _block()
    terms = [[r for r in block[x]["rows"] if r["is_terminal_long"]] for x in tr.ARMS]
    assert all(len(t) == 1 for t in terms)
    assert terms[0] == terms[1] == terms[2]
    for x in tr.ARMS:
        rows = block[x]["rows"]
        last_long = max(r["scheduled_at"] for r in rows if r["group"] == "long")
        assert last_long == block[x]["meta"]["t_last_long_scheduled"] == terms[0][0]["scheduled_at"]


def test_deterministic_and_seed_sensitive():
    """Rebuilding with the same seed must give the same rows, and another seed must change them."""
    assert _block(5)["C_shuffled"]["meta"]["rows_sha256"] == _block(5)["C_shuffled"]["meta"]["rows_sha256"]
    assert _block(5)["A_distributed"]["meta"]["rows_sha256"] != _block(6)["A_distributed"]["meta"]["rows_sha256"]


def test_token_rate_profile_differs_but_total_equal():
    """The input-token profile must have the same total in every arm, while B's peak window
    must exceed A's (the treatment)."""
    block = _block()
    prof = {x: tr.token_rate_profile(block[x]["rows"], 10.0, 210.0) for x in tr.ARMS}
    assert sum(prof["A_distributed"]) == sum(prof["B_clustered"]) == sum(prof["C_shuffled"])
    assert max(prof["B_clustered"]) > max(prof["A_distributed"])   # the treatment


def test_stratified_jitter_bounds():
    """Probe gaps must stay within (1 +/- jitter) x period, here 0.5 to 1.5 s."""
    block = _block()
    probes = [r["scheduled_at"] for r in block["A_distributed"]["rows"] if r["role"] == "probe"]
    gaps = [y - x for x, y in zip(probes, probes[1:])]
    assert min(gaps) >= 0.5 - 1e-6 and max(gaps) <= 1.5 + 1e-6


@pytest.mark.parametrize("mutation", ["swap_probe", "shift_time", "drop_request", "change_tokens",
                                      "move_terminal", "long_in_recovery", "duplicate_id"])
def test_invariant_checker_catches_violations(mutation):
    """check_block_invariants must reject each kind of tampering: swapped or shifted
    probes, a dropped request, changed tokens, a moved terminal, a long in recovery or a
    duplicate id."""
    block = copy.deepcopy(_block())
    rows = block["B_clustered"]["rows"]
    if mutation == "swap_probe":
        pr = [r for r in rows if r["role"] == "probe"]
        pr[3]["dataset_id"], pr[4]["dataset_id"] = pr[4]["dataset_id"], pr[3]["dataset_id"]
    elif mutation == "shift_time":
        r = [r for r in rows if r["role"] == "probe"][10]
        r["scheduled_at"] += 0.001
    elif mutation == "drop_request":
        rows.pop(40)
    elif mutation == "change_tokens":
        [r for r in rows if r["role"] == "background"][0]["n_prompt_tokens"] += 1
    elif mutation == "move_terminal":
        bg = [r for r in rows if r["role"] == "background"]
        bg[-1]["is_terminal_long"], bg[-2]["is_terminal_long"] = False, True
    elif mutation == "long_in_recovery":
        r = [r for r in rows if r["phase"] == "recovery"][0]
        r["group"] = "long"
    elif mutation == "duplicate_id":
        rows[5]["occ_id"] = rows[6]["occ_id"]
    with pytest.raises(AssertionError):
        tr.check_block_invariants(block)


def test_pools_must_be_disjoint_and_correctly_grouped():
    """build_block must refuse overlapping pools and pools in the wrong length group."""
    p, s, l = _pools()
    with pytest.raises(AssertionError):
        tr.build_block(seed=1, load="t", params=PARAMS, probe_pool=p, bg_short_pool=p, bg_long_pool=l)
    with pytest.raises(AssertionError):
        tr.build_block(seed=1, load="t", params=PARAMS, probe_pool=p, bg_short_pool=l, bg_long_pool=s)
