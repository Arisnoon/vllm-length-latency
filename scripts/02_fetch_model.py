#!/usr/bin/env python3
"""Download the pinned model snapshot into models/ (resumable, checksum-verified).

The server is always started from this local directory with HF_HUB_OFFLINE=1, so
the weights/tokenizer cannot drift during the study. Stdlib + curl only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download import fetch, sha256_file  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
MODEL_REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
FILES = [
    "LICENSE", "README.md", "config.json", "generation_config.json",
    "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt",
    "model.safetensors",
]
# LFS sha256 published by the Hub API (GET /api/models/<id>?blobs=true) at MODEL_REV.
EXPECTED_SHA256 = {
    "model.safetensors": "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
}
EXPECTED_BYTES = {"model.safetensors": 3087467144}


def model_dir() -> Path:
    """Snapshot directory: models/<org>--<name>@<first 12 characters of MODEL_REV>."""
    return ROOT / "models" / f"{MODEL_ID.replace('/', '--')}@{MODEL_REV[:12]}"


def main() -> int:
    """Download the pinned model files into model_dir() and write SNAPSHOT.json there.

    Each file in FILES is fetched at MODEL_REV (resumable; skipped when already
    complete). Size and SHA-256 are checked where EXPECTED_BYTES / EXPECTED_SHA256
    pin them (a mismatch raises RuntimeError). SNAPSHOT.json records the URL, size and
    SHA-256 of every file. Returns 0.
    """
    d = model_dir()
    d.mkdir(parents=True, exist_ok=True)
    manifest = {"model_id": MODEL_ID, "revision": MODEL_REV, "files": {}}
    for name in FILES:
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REV}/{name}"
        dest = d / name
        # a known size selects the parallel segmented download (only model.safetensors)
        fetch(url, dest, EXPECTED_BYTES.get(name))
        digest = sha256_file(dest)
        size = dest.stat().st_size
        # only pinned values are checked (the weights); the other files' hashes are recorded
        if name in EXPECTED_BYTES and size != EXPECTED_BYTES[name]:
            raise RuntimeError(f"{name}: size {size} != expected {EXPECTED_BYTES[name]}")
        if name in EXPECTED_SHA256 and digest != EXPECTED_SHA256[name]:
            raise RuntimeError(f"{name}: sha256 mismatch {digest}")
        manifest["files"][name] = {"url": url, "bytes": size, "sha256": digest}
        print("ok", name, size, digest[:16], flush=True)
    (d / "SNAPSHOT.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("wrote", d / "SNAPSHOT.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
