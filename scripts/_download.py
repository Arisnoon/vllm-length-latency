"""Download helpers shared by 01_fetch_sources.py and 02_fetch_model.py (stdlib + curl only,
so they run before the project environment exists)."""
from __future__ import annotations

import hashlib
import subprocess
import sys
import time
from pathlib import Path

SEGMENTED = Path(__file__).resolve().parent / "_segmented_fetch.sh"


def sha256_file(p: Path) -> str:
    """SHA-256 hex digest of the file at `p`, read in 4 MiB chunks."""
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, total_bytes: int | None = None, attempts: int = 400) -> None:
    """Resumable download; skipped when `dest` and its `.done` marker exist.

    Files of known size are fetched as 16 parallel HTTP range segments (slow links
    stall single streams); others with `curl -C -` and retries.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    done = dest.with_suffix(dest.suffix + ".done")
    if dest.exists() and done.exists():
        return
    if total_bytes is not None:
        # the shell script writes `dest` and its .done marker itself
        subprocess.run([str(SEGMENTED), url, str(dest), str(total_bytes), "16"], check=True)
        return
    # `-C -` resumes from the bytes already on disk; --speed-limit 1 --speed-time 120 aborts a
    # transfer that stays below 1 byte/s for two minutes, and the next attempt resumes it.
    for attempt in range(1, attempts + 1):
        rc = subprocess.run(
            ["curl", "-sSL", "--fail", "-C", "-", "--retry", "5", "--retry-delay", "3",
             "--connect-timeout", "30", "--speed-limit", "1", "--speed-time", "120",
             "-o", str(dest), url]).returncode
        if rc == 0:
            done.write_text("ok\n")
            return
        if rc == 33:  # server refused the range request: restart from scratch
            dest.unlink(missing_ok=True)
        print(f"curl rc={rc} attempt={attempt} {dest.name}; resuming", file=sys.stderr, flush=True)
        time.sleep(3)
    raise RuntimeError(f"download failed: {url}")
