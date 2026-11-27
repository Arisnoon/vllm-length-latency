#!/usr/bin/env python3
"""Profile natural prompt lengths and build the immutable data manifest.

    uv run python scripts/03_prepare_data.py profile            # token counts, no decisions
    uv run python scripts/03_prepare_data.py manifest           # apply configs/study.yaml selection

Token counts are the length of the prompt rendered with the MODEL'S chat template
(add_generation_prompt=True), i.e. what the server prefills. The dataset's own
`length` field (a word count) is recorded for reference only and never used to
select examples. No text is modified at any point.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lenlat import data as dt  # noqa: E402
from lenlat.config import config_hash, load_config, sha256_file  # noqa: E402

PROFILE_DIR = ROOT / "data" / "profile"
MANIFEST = ROOT / "data" / "manifest.jsonl"
MANIFEST_META = ROOT / "data" / "manifest_meta.json"


def load_tokenizer(cfg: dict):
    """Load the model's tokenizer from the local snapshot (cfg['model']['local_dir']), offline."""
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(str(ROOT / cfg["model"]["local_dir"]), local_files_only=True)


def profile_task(cfg: dict, task: str, tok) -> list[dict]:
    """Token profile of `task`: one row per example of the extracted dataset file.

    Each example is filled into the official prompt template and rendered with the
    model's chat template (add_generation_prompt=True). A row holds the resulting token
    count, the user prompt's length in characters, the dataset's own `length` field,
    hashes of the raw text, the prompt and the rendered chat, and the reference answers.
    """
    template = dt.load_prompt_template(task)
    rows = []
    for ex in dt.load_examples(task):
        prompt = dt.render_user_prompt(template, ex)
        messages = dt.build_messages(prompt)
        rendered = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        rows.append({
            "dataset_id": ex["_id"], "row_index": ex["row_index"], "task": task,
            "dataset_length_field_words": ex.get("length"),
            "n_prompt_tokens": len(ids),
            "n_user_prompt_chars": len(prompt),
            "raw_text_sha256": dt.raw_text_hash(ex),
            "prompt_sha256": dt.sha256_text(prompt),
            "rendered_chat_sha256": dt.sha256_text(rendered),
            "n_answers": len(ex["answers"]),
            "answers": ex["answers"],
        })
    return rows


def describe(rows: list[dict]) -> dict:
    """Summary of profile rows: count, token-count quantiles, unique ids and unique texts."""
    t = np.array([r["n_prompt_tokens"] for r in rows])
    q = [0, 5, 10, 25, 33.3, 50, 66.7, 75, 90, 95, 100]
    return {"n": int(len(t)), "quantiles": {str(k): int(np.percentile(t, k)) for k in q},
            "n_unique_ids": len({r["dataset_id"] for r in rows}),
            "n_unique_raw_text": len({r["raw_text_sha256"] for r in rows})}


def cmd_profile(cfg: dict) -> None:
    """`profile` subcommand: token-count profile of hotpotqa_e and qasper_e (no decisions).

    Reads the extracted raw data, the prompt templates and the local tokenizer. Writes
    data/profile/<task>_tokens.jsonl and data/profile/summary.json and prints each
    task's summary.
    """
    tok = load_tokenizer(cfg)
    PROFILE_DIR.mkdir(parents=True, exist_ok=True)
    summary = {}
    for task in ("hotpotqa_e", "qasper_e"):
        rows = profile_task(cfg, task, tok)
        dt.write_jsonl(PROFILE_DIR / f"{task}_tokens.jsonl", rows)
        summary[task] = describe(rows)
        print(task, json.dumps(summary[task]))
    (PROFILE_DIR / "summary.json").write_text(json.dumps(summary, indent=2))


def cmd_manifest(cfg: dict, force: bool) -> None:
    """`manifest` subcommand: apply cfg['selection'] to the profile and write the manifest.

    Reads data/profile/<task>_tokens.jsonl. Each row gets an exclusion reason (duplicate
    id, duplicate text, over the context budget, between the length thresholds) or a
    group (short / long). Kept rows are split into calibration and evaluation by a seeded
    permutation per group, and evaluation shorts into probe and background roles. Writes
    data/manifest.jsonl and data/manifest_meta.json (hashes, counts, median tokens).
    Refuses to overwrite an existing manifest unless `force` is set.
    """
    if MANIFEST.exists() and not force:
        raise SystemExit(f"{MANIFEST} exists (immutable). Use --force only before the protocol is frozen.")
    sel = cfg["selection"]
    task = cfg["task"]
    rows = dt.read_jsonl(PROFILE_DIR / f"{task}_tokens.jsonl")
    rows.sort(key=lambda r: r["row_index"])
    max_prompt = int(cfg["server"]["max_model_len"]) - int(cfg["generation"]["max_tokens"])
    assert sel["max_prompt_tokens"] <= max_prompt, "selection budget must leave room for the output cap"

    # Rows in file order; the first matching exclusion rule wins. Every row, excluded or
    # not, marks its id and raw text as seen, so only a first occurrence can be kept.
    seen_id, seen_text = set(), set()
    for r in rows:
        reason = None
        if r["dataset_id"] in seen_id:
            reason = "duplicate_source_id"
        elif r["raw_text_sha256"] in seen_text:
            reason = "duplicate_raw_text"
        elif r["n_prompt_tokens"] > sel["max_prompt_tokens"]:
            reason = "exceeds_context_budget"
        elif sel["short_max_tokens"] < r["n_prompt_tokens"] < sel["long_min_tokens"]:
            reason = "between_length_thresholds"
        seen_id.add(r["dataset_id"])
        seen_text.add(r["raw_text_sha256"])
        r["exclusion_reason"] = reason
        if reason is None:
            r["group"] = "short" if r["n_prompt_tokens"] <= sel["short_max_tokens"] else "long"
        else:
            r["group"] = None
        r["split"] = None
        r["role"] = None

    # Per group, one draw of the seeded generator (short first, then long): the first n_cal
    # ranks of the permutation become calibration, the rest evaluation. Probes are the first
    # probe_fraction_of_eval_short of the evaluation shorts, in permutation order.
    rng = np.random.default_rng(np.random.SeedSequence([int(sel["split_seed"])]))
    for group in ("short", "long"):
        members = [r for r in rows if r["group"] == group]
        order = rng.permutation(len(members))
        n_cal = int(round(sel["calibration_fraction"] * len(members)))
        for rank, idx in enumerate(order):
            members[idx]["split"] = "calibration" if rank < n_cal else "evaluation"
        ev_members = [members[idx] for idx in order[n_cal:]]
        if group == "short":
            n_probe = int(round(sel["probe_fraction_of_eval_short"] * len(ev_members)))
            for rank, r in enumerate(ev_members):
                r["role"] = "probe" if rank < n_probe else "background"
        else:
            for r in ev_members:
                r["role"] = "background"
        for idx in order[:n_cal]:
            members[idx]["role"] = "calibration"

    dt.write_jsonl(MANIFEST, rows)
    def med(group, split=None):
        """Median prompt tokens of `group` (only rows of `split` if given); None if empty."""
        v = [r["n_prompt_tokens"] for r in rows if r["group"] == group
             and (split is None or r["split"] == split)]
        return float(np.median(v)) if v else None
    counts: dict = {}
    for r in rows:
        key = f"{r['group']}/{r['split']}/{r['role']}" if r["group"] else f"excluded/{r['exclusion_reason']}"
        counts[key] = counts.get(key, 0) + 1
    meta = {
        "created_unix": time.time(), "task": task, "n_rows": len(rows),
        "manifest_sha256": sha256_file(MANIFEST),
        "source_file_sha256": sha256_file(dt.EXTRACTED / f"{task}.jsonl"),
        "prompt_template_sha256": dt.sha256_text(dt.load_prompt_template(task)),
        "model_local_dir": cfg["model"]["local_dir"],
        "selection": sel, "config_hash_at_creation": config_hash(cfg),
        "counts": dict(sorted(counts.items())),
        "median_tokens": {"short": med("short"), "long": med("long"),
                          "short_eval": med("short", "evaluation"), "long_eval": med("long", "evaluation")},
        "median_ratio_long_over_short": (med("long") / med("short")) if med("short") else None,
        "token_range": {g: [min(r["n_prompt_tokens"] for r in rows if r["group"] == g),
                            max(r["n_prompt_tokens"] for r in rows if r["group"] == g)]
                        for g in ("short", "long")},
    }
    MANIFEST_META.write_text(json.dumps(meta, indent=2, sort_keys=True))
    print(json.dumps(meta, indent=2, sort_keys=True))


def main() -> int:
    """Parse the command line and run the `profile` or `manifest` subcommand; returns 0."""
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["profile", "manifest"])
    ap.add_argument("--config", default="configs/study.yaml")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    if a.cmd == "profile":
        cmd_profile(cfg)
    else:
        cmd_manifest(cfg, a.force)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
