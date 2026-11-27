"""Deterministic, counterbalanced execution order for the main matrix.

Unit of server lifetime ("session") = one (seed block, token budget): the server is
started once, serves that block's 2 loads x 3 arms, then is stopped. Token budget
is a server start-up option, so it cannot change inside a session.

Counterbalancing:
  * budget order alternates between seed blocks (block 0: b0 then b1; block 1: b1 then b0; ...)
  * load order inside a session is drawn from a balanced, seeded sequence
  * arm order inside each matched (seed, budget, load) block cycles through all 6
    permutations of the three arms in a seeded order, so every arm occupies every
    position (first/second/third) equally often when the number of blocks is a
    multiple of 6
Nothing here depends on any measured result.
"""
from __future__ import annotations

import itertools

import numpy as np

from .traces import ARMS


def _balanced(items: list, n: int, rng: np.random.Generator) -> list:
    """n draws that use every item equally often (up to remainder), in seeded order."""
    out: list = []
    while len(out) < n:
        block = list(items)
        out.extend(block[i] for i in rng.permutation(len(block)))
    return out[:n]


def execution_plan(*, seeds: list[int], budgets: list[int], loads: list[str],
                   order_seed: int) -> list[dict]:
    """The full run order of the matrix: one dict per run, in execution order.

    Each dict has exec_index, session_id (one per seed x budget), seed, budget, load,
    arm, arm_position_in_block (0, 1, 2) and run_id ("s<seed>_b<budget>_<load>_<arm>").
    The result depends only on the arguments (`order_seed` drives every draw), never on
    any measurement. Asserts that run ids are unique and the count is complete.
    """
    rng = np.random.default_rng(np.random.SeedSequence([int(order_seed)]))
    n_sessions = len(seeds) * len(budgets)
    n_blocks = n_sessions * len(loads)
    # Draw order matters for reproducibility: arm permutations first, then load permutations.
    arm_perms = _balanced([list(p) for p in itertools.permutations(ARMS)], n_blocks, rng)
    load_perms = _balanced([list(p) for p in itertools.permutations(loads)], n_sessions, rng)
    plan: list[dict] = []
    bi = si = 0   # bi: matched-block counter (indexes arm_perms); si: session counter (load_perms)
    for k, seed in enumerate(seeds):
        b_order = budgets if k % 2 == 0 else list(reversed(budgets))
        for budget in b_order:
            session_id = f"sess_s{seed}_b{budget}"
            for load in load_perms[si]:
                for pos, arm in enumerate(arm_perms[bi]):
                    plan.append({
                        "exec_index": len(plan), "session_id": session_id, "seed": int(seed),
                        "budget": int(budget), "load": load, "arm": arm,
                        "arm_position_in_block": pos,
                        "run_id": f"s{seed}_b{budget}_{load}_{arm}",
                    })
                bi += 1
            si += 1
    assert len({p["run_id"] for p in plan}) == len(plan) == n_blocks * len(ARMS)
    return plan


def position_balance(plan: list[dict]) -> dict:
    """How often each arm ran first/second/third (for the protocol record)."""
    out = {arm: [0, 0, 0] for arm in ARMS}
    for p in plan:
        out[p["arm"]][p["arm_position_in_block"]] += 1
    return out
