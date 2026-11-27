#!/usr/bin/env python3
"""Record the real environment into environment.json (no hostname / user paths)."""
from __future__ import annotations

import json
import platform
import re
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def sh(cmd: list[str]) -> str | None:
    """Run `cmd` and return its stripped standard output.

    Returns None if the command cannot be started or takes longer than 30 s. A non-zero
    exit status is not treated as an error: whatever the command printed is returned.
    """
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return None


def pkg(name: str) -> str | None:
    """Installed version of the distribution `name`, or None if it is not installed."""
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def main() -> int:
    """Record the machine and software environment in environment.json.

    Reads /etc/os-release, /proc/meminfo, the output of `lscpu`, `nvidia-smi` and
    `uv --version`, the installed versions of the packages listed below, torch's version,
    CUDA build and device properties (or the error if torch cannot be used),
    data/raw/SOURCES.json and the first models/*/SNAPSHOT.json. Writes environment.json
    at the repository root and prints a short summary. Returns 0.
    """
    os_release = {}
    try:
        for line in Path("/etc/os-release").read_text().splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                os_release[k] = v.strip('"')
    except OSError:
        pass
    meminfo = Path("/proc/meminfo").read_text()
    mem_kb = int(re.search(r"MemTotal:\s+(\d+)", meminfo).group(1))
    swap_kb = int(re.search(r"SwapTotal:\s+(\d+)", meminfo).group(1))
    cpu = sh(["lscpu"]) or ""
    def lscpu(key):
        """Value of the `key:` line in the captured `lscpu` output, or None."""
        m = re.search(rf"^{re.escape(key)}:\s+(.*)$", cpu, re.M)
        return m.group(1).strip() if m else None

    gpu_q = sh(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,pci.bus_id",
                "--format=csv,noheader"])
    smi = sh(["nvidia-smi"]) or ""
    cuda_umd = re.search(r"CUDA (?:UMD )?Version:\s*([\d.]+)", smi)
    env: dict = {
        "recorded_unix": time.time(),
        "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "os": {"pretty_name": os_release.get("PRETTY_NAME"), "kernel": platform.release(),
               "machine": platform.machine(),
               "wsl2": "microsoft" in platform.release().lower()},
        "cpu": {"model": lscpu("Model name"), "logical_cpus": lscpu("CPU(s)"),
                "cores_per_socket": lscpu("Core(s) per socket"),
                "threads_per_core": lscpu("Thread(s) per core")},
        "ram": {"mem_total_gib": round(mem_kb / 2**20, 2), "swap_total_gib": round(swap_kb / 2**20, 2)},
        "gpu": {"nvidia_smi_query": gpu_q, "cuda_version_reported_by_driver": cuda_umd.group(1) if cuda_umd else None},
        "python": {"version": sys.version.split()[0], "implementation": platform.python_implementation()},
        "uv": sh(["uv", "--version"]),
        "packages": {n: pkg(n) for n in [
            "vllm", "torch", "transformers", "tokenizers", "safetensors", "numpy", "pandas",
            "scipy", "matplotlib", "aiohttp", "openai", "prometheus-client", "nvidia-ml-py",
            "pyyaml", "pytest", "xformers", "flashinfer-python", "triton", "fastapi", "uvicorn",
            "uvloop", "pydantic"]},
    }
    try:
        import torch
        env["torch"] = {
            "version": torch.__version__, "cuda_build": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "cuda_available": torch.cuda.is_available(),
        }
        if torch.cuda.is_available():
            p = torch.cuda.get_device_properties(0)
            env["torch"].update(device_name=p.name, device_total_memory_gib=round(p.total_memory / 2**30, 2),
                                device_capability=list(torch.cuda.get_device_capability(0)))
    except Exception as e:
        env["torch"] = {"error": f"{type(e).__name__}: {e}"}
    # dataset_sources has a fixed path; model_snapshot (no fixed path, None here) is taken
    # from the first models/*/SNAPSHOT.json just below.
    for name, rel in {"model_snapshot": None, "dataset_sources": "data/raw/SOURCES.json"}.items():
        if rel and (ROOT / rel).exists():
            env[name] = json.loads((ROOT / rel).read_text())
    snaps = sorted((ROOT / "models").glob("*/SNAPSHOT.json"))
    if snaps:
        env["model_snapshot"] = json.loads(snaps[0].read_text())
    (ROOT / "environment.json").write_text(json.dumps(env, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: env[k] for k in ("os", "cpu", "ram", "gpu", "python", "uv")}, indent=2))
    print("packages:", {k: v for k, v in env["packages"].items() if v})
    print("torch:", env["torch"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
