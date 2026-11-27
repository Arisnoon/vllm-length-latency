#!/usr/bin/env python3
"""Fetch LongBench raw files from the official sources at pinned revisions.

We deliberately do NOT use `datasets.load_dataset` (the dataset ships a legacy
loading script). Instead we download the raw `data.zip` from the Hugging Face
dataset repo and the evaluator/prompt config from the GitHub repo, each at a
pinned commit, and record SHA-256 of everything in data/raw/SOURCES.json.

Stdlib + curl only, so it can run before the project environment exists.
"""
from __future__ import annotations

import json
import sys
import time
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download import fetch, sha256_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

HF_REPO = "zai-org/LongBench"  # THUDM/LongBench redirects here (HTTP 307)
HF_REV = "5e628be450b7e67fb7ae6e201bd6d8f7056f7672"
GH_REPO = "THUDM/LongBench"
GH_REV = "2e00731f8d0bff23dc4325161044d0ed8af94c1e"

HF_FILES = ["data.zip", "LongBench.py", "README.md"]
GH_FILES = [
    "LICENSE",
    "LongBench/LICENSE",
    "LongBench/metrics.py",
    "LongBench/eval.py",
    "LongBench/pred.py",
    "LongBench/config/dataset2prompt.json",
    "LongBench/config/dataset2maxlen.json",
]
HF_SIZES = {"data.zip": 113932529}   # large file: parallel range download
# Only the task files we may use (primary + declared fallback) are extracted.
ZIP_MEMBERS = ["data/hotpotqa_e.jsonl", "data/qasper_e.jsonl"]


def main() -> int:
    """Fetch the pinned LongBench files, extract the two task files and record hashes.

    Downloads HF_FILES from the Hugging Face dataset repo into data/raw/longbench_hf/
    and GH_FILES from GitHub into data/raw/longbench_github/ (a file that already has
    its `.done` marker is not fetched again), extracts ZIP_MEMBERS from data.zip into
    data/raw/longbench_extracted/, and writes the URL, size and SHA-256 of every file
    to data/raw/SOURCES.json. Returns 1 if a member is missing from the zip, else 0.
    """
    out: dict = {
        "fetched_at_unix": time.time(),
        "huggingface": {"repo": HF_REPO, "revision": HF_REV, "files": {}},
        "github": {"repo": GH_REPO, "revision": GH_REV, "files": {}},
        "extracted": {},
    }
    hf_dir = RAW / "longbench_hf"
    gh_dir = RAW / "longbench_github"
    for name in HF_FILES:
        url = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REV}/{name}"
        dest = hf_dir / name
        fetch(url, dest, HF_SIZES.get(name))
        out["huggingface"]["files"][name] = {
            "url": url, "sha256": sha256_file(dest), "bytes": dest.stat().st_size}
        print("ok", dest.relative_to(ROOT), dest.stat().st_size)
    for name in GH_FILES:
        url = f"https://raw.githubusercontent.com/{GH_REPO}/{GH_REV}/{name}"
        dest = gh_dir / name
        fetch(url, dest)
        out["github"]["files"][name] = {
            "url": url, "sha256": sha256_file(dest), "bytes": dest.stat().st_size}
        print("ok", dest.relative_to(ROOT), dest.stat().st_size)

    ex_dir = RAW / "longbench_extracted"
    ex_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(hf_dir / "data.zip") as z:
        names = z.namelist()
        out["zip_members"] = sorted(names)
        for m in ZIP_MEMBERS:
            if m not in names:
                print("MISSING in zip:", m, file=sys.stderr)
                return 1
            dest = ex_dir / Path(m).name  # flat, fixed name: no zip-slip
            dest.write_bytes(z.read(m))
            out["extracted"][Path(m).name] = {
                "zip_member": m, "sha256": sha256_file(dest), "bytes": dest.stat().st_size}
            print("extracted", dest.relative_to(ROOT), dest.stat().st_size)

    (RAW / "SOURCES.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    print("wrote", (RAW / "SOURCES.json").relative_to(ROOT))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
