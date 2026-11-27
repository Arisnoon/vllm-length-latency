#!/usr/bin/env python3
"""Losslessly gzip the large raw telemetry logs (each ~9 MB as plain JSON lines).

    uv run python scripts/compress_raw_logs.py            # runs/**/telemetry.jsonl, runs/**/*_telemetry.jsonl
    uv run python scripts/compress_raw_logs.py --dry-run

For every file, the script does four things in order:

1. write `<name>.jsonl.gz`;
2. read it back and compare the decompressed bytes with the original (on a mismatch it
   deletes the .gz, keeps the original and stops);
3. note both SHA-256 values;
4. remove the plain file.

All notes are written to runs/COMPRESSION.json once, at the end. A crash part-way
therefore leaves verified .gz files whose hashes are not recorded. The data is safe,
but the record is incomplete, so re-run the script.

Readers (`lenlat.telemetry.read_telemetry`) accept either form, so analysis results do
not change. Request logs (requests.jsonl) are small and stay plain text.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sha256_bytes(b: bytes) -> str:
    """SHA-256 hex digest of `b`."""
    return hashlib.sha256(b).hexdigest()


def main() -> int:
    """Gzip every telemetry log under --root (default runs/) and record both hashes.

    Matches telemetry.jsonl and *_telemetry.jsonl at any depth. Each file is written as
    <name>.gz (level 9, mtime 0), read back and compared with the original, and only
    then removed. Sizes and SHA-256 of both files are collected and saved to
    <root>/COMPRESSION.json after the last file (earlier entries are kept). --dry-run
    only lists the files. At the first round-trip mismatch the .gz is deleted, that
    original is kept and 1 is returned without saving the record; otherwise returns 0.
    """
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=str(ROOT / "runs"))
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    files = sorted(set(root.rglob("telemetry.jsonl")) | set(root.rglob("*_telemetry.jsonl")))
    record_path = root / "COMPRESSION.json"
    record = json.loads(record_path.read_text()) if record_path.exists() else {"files": {}}
    total_in = total_out = 0
    for f in files:
        raw = f.read_bytes()
        gz = f.with_name(f.name + ".gz")
        if a.dry_run:
            print("would compress", f.relative_to(root), len(raw))
            continue
        gz.write_bytes(gzip.compress(raw, compresslevel=9, mtime=0))   # mtime=0: reproducible bytes
        back = gzip.decompress(gz.read_bytes())
        if back != raw:
            gz.unlink()
            print("ROUND-TRIP MISMATCH, kept original:", f, file=sys.stderr)
            return 1
        record["files"][str(gz.relative_to(root))] = {
            "original_bytes": len(raw), "original_sha256": sha256_bytes(raw),
            "gz_bytes": gz.stat().st_size, "gz_sha256": sha256_bytes(gz.read_bytes()),
            "compressed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        f.unlink()
        total_in += len(raw)
        total_out += gz.stat().st_size
    # The record is saved once, here. An early return (mismatch) or a crash leaves the files
    # already compressed in this invocation gzipped, with their plain copies removed, but
    # without COMPRESSION.json entries.
    if not a.dry_run:
        record_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
        print(f"compressed {len(files)} files: {total_in / 2**20:.1f} MiB -> {total_out / 2**20:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
