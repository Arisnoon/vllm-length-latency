"""Small shared helpers: hashing, logging and machine snapshots."""
from __future__ import annotations

import hashlib
import json
import subprocess
import time
from pathlib import Path


def sha256_text(s: str) -> str:
    """SHA-256 hex digest of a string, encoded as UTF-8."""
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def sha256_file(path: str | Path) -> str:
    """SHA-256 hex digest of a file's bytes, read in 1 MiB chunks (memory use stays flat)."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonical_json(obj) -> str:
    """Deterministic JSON text: sorted keys, no whitespace, non-ASCII kept as is.

    Equal objects always give the same string, so it is the input of the content
    hashes (`config.config_hash`, `traces.rows_hash`).
    """
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def log(msg: str) -> None:
    """Timestamped progress line (wall-clock HH:MM:SS; for humans, never for timing)."""
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def gpu_snapshot() -> dict:
    """Coarse GPU state from nvidia-smi (memory, temperature, utilisation)."""
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total,temperature.gpu,utilization.gpu",
                          "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout.strip()
    used, total, temp, util = [x.strip() for x in out.split(",")]
    return {"mem_used_mib": float(used), "mem_total_mib": float(total), "temp_c": float(temp),
            "util_pct": float(util)}


def host_snapshot() -> dict:
    """Available host RAM and free swap (GiB), from /proc/meminfo."""
    txt = Path("/proc/meminfo").read_text()

    def get(key: str) -> float:
        """One /proc/meminfo field in GiB (the file reports kB; StopIteration if absent)."""
        line = next(l for l in txt.splitlines() if l.startswith(key + ":"))
        return int(line.split()[1]) / 2**20

    return {"mem_available_gib": round(get("MemAvailable"), 2), "swap_free_gib": round(get("SwapFree"), 2)}
