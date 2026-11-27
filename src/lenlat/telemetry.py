"""Side-car telemetry sampler: vLLM Prometheus metrics + GPU state.

Runs as its OWN process so sampling never competes with the client's event loop:

    python -m lenlat.telemetry --metrics-url http://127.0.0.1:8000/metrics \
        --out runs/.../telemetry.jsonl --interval 0.5

Every record carries `mono` = time.monotonic() (CLOCK_MONOTONIC, system-wide on
Linux => directly comparable with the client's timestamps on the same host) and
`wall` = time.time() for humans.

Prometheus samples are delta-encoded: the first record holds every `vllm:` sample,
later records only the samples whose value changed (`read_telemetry` forward-fills).
Nothing is renamed or derived here; metric names are whatever the server exposes.
NVML GPU state is read on every `gpu_every`-th sample only (default 2, i.e. every 1 s at
the 0.5 s interval). A GPU field whose first read fails (common under WSL2) is dropped:
it is absent from every sample and named once in the header record under
`gpu_unavailable`. A later failed read of a working field is stored as null.
"""
from __future__ import annotations

import argparse
import gzip
import http.client
import json
import re
import signal
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

_SAMPLE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+(\S+)(?:\s+\d+)?$")


def parse_prometheus(text: str, prefix: str = "vllm:") -> dict[str, float]:
    """Flat {"name{labels}": value} for samples whose name starts with `prefix`.
    `_created` timestamps are dropped (constant, not useful)."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        if not line or line[0] == "#":
            continue
        m = _SAMPLE_RE.match(line)
        if not m:
            continue
        name, labels, val = m.group(1), m.group(2) or "", m.group(3)
        if not name.startswith(prefix) or name.endswith("_created"):
            continue
        try:
            out[name + labels] = float(val)
        except ValueError:
            continue
    return out


class GpuSampler:
    """NVML reader. Each field is probed once; unsupported ones are dropped (see `unavailable`)."""

    def __init__(self, index: int = 0):
        """Open NVML for GPU `index` and keep only the readers that work on this host.

        A field whose first read fails is dropped from `readers` (so it is absent from
        every later sample) and named in `unavailable`; if NVML itself cannot start,
        `ok` stays False and every sample is empty. Static facts (GPU name, driver
        version) go to `static`.
        """
        self.ok = False
        self.unavailable: list[str] = []
        self.static: dict = {}
        try:
            import pynvml  # provided by nvidia-ml-py
            self.nv = pynvml
            pynvml.nvmlInit()
            self.h = pynvml.nvmlDeviceGetHandleByIndex(index)
            self.ok = True
        except Exception as e:  # pragma: no cover - depends on host
            self.unavailable.append(f"nvml_init: {e}")
            return
        nv = self.nv
        self.readers = {
            "util_gpu_pct": lambda: nv.nvmlDeviceGetUtilizationRates(self.h).gpu,
            "util_mem_pct": lambda: nv.nvmlDeviceGetUtilizationRates(self.h).memory,
            "mem_used_mib": lambda: nv.nvmlDeviceGetMemoryInfo(self.h).used / 2**20,
            "mem_total_mib": lambda: nv.nvmlDeviceGetMemoryInfo(self.h).total / 2**20,
            "temp_c": lambda: nv.nvmlDeviceGetTemperature(self.h, nv.NVML_TEMPERATURE_GPU),
            "power_w": lambda: nv.nvmlDeviceGetPowerUsage(self.h) / 1000.0,
            "fan_pct": lambda: nv.nvmlDeviceGetFanSpeed(self.h),
            "clock_graphics_mhz": lambda: nv.nvmlDeviceGetClockInfo(self.h, nv.NVML_CLOCK_GRAPHICS),
            "clock_sm_mhz": lambda: nv.nvmlDeviceGetClockInfo(self.h, nv.NVML_CLOCK_SM),
            "clock_mem_mhz": lambda: nv.nvmlDeviceGetClockInfo(self.h, nv.NVML_CLOCK_MEM),
            "perf_state": lambda: nv.nvmlDeviceGetPerformanceState(self.h),
        }
        for k in list(self.readers):
            try:
                self.readers[k]()
            except Exception as e:
                self.unavailable.append(f"{k}: {type(e).__name__}")
                del self.readers[k]
        for k, fn in {
            "name": lambda: nv.nvmlDeviceGetName(self.h),
            "driver": lambda: nv.nvmlSystemGetDriverVersion(),
        }.items():
            try:
                v = fn()
                self.static[k] = v.decode() if isinstance(v, bytes) else v
            except Exception as e:
                self.unavailable.append(f"{k}: {type(e).__name__}")

    def sample(self) -> dict:
        """Read every supported field now; a read that fails this time gives None.
        Returns {} when NVML is unavailable."""
        if not self.ok:
            return {}
        out = {}
        for k, fn in self.readers.items():
            try:
                out[k] = fn()
            except Exception:
                out[k] = None
        return out


class MetricsScraper:
    """GET of the Prometheus page over one persistent HTTP connection (no new TCP
    connection per sample); the connection is reopened after an error."""

    def __init__(self, url: str, timeout: float = 2.0):
        """Take host, port (default 80) and path (default /metrics) from `url`; the
        connection is opened lazily by the first `scrape`."""
        u = urlparse(url)
        self.host, self.port, self.path = u.hostname, u.port or 80, u.path or "/metrics"
        self.timeout = timeout
        self.conn: http.client.HTTPConnection | None = None

    def scrape(self) -> str:
        """The metrics page as text. Any error (including a non-200 status) closes the
        connection and retries once on a fresh one; a second failure is raised."""
        for attempt in (0, 1):
            try:
                if self.conn is None:
                    self.conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                self.conn.request("GET", self.path)
                r = self.conn.getresponse()
                body = r.read()
                if r.status != 200:
                    raise RuntimeError(f"status {r.status}")
                return body.decode("utf-8", errors="replace")
            except Exception:
                try:
                    if self.conn is not None:
                        self.conn.close()
                finally:
                    self.conn = None
                if attempt == 1:
                    raise
        raise RuntimeError("unreachable")


def run(metrics_url: str, out: Path, interval: float, gpu_every: int, gpu_index: int) -> None:
    """Sample until SIGTERM or SIGINT, writing plain JSON lines to `out` (overwritten).

    Line 1 is a header (interval, URL, static GPU facts, unavailable GPU fields, clock).
    Then one "sample" line per tick on a fixed monotonic schedule every `interval`
    seconds: `mono`, `wall`, `scrape_s` and the delta-encoded Prometheus values `m`, or
    `scrape_error` instead when the scrape failed. NVML values (`gpu`) are added on every
    `gpu_every`-th sample only. Each line is flushed, so a kill loses at most a partial
    last line. Compression to .gz happens later (scripts/compress_raw_logs.py).
    """
    stop = {"flag": False}
    signal.signal(signal.SIGTERM, lambda *_: stop.__setitem__("flag", True))
    signal.signal(signal.SIGINT, lambda *_: stop.__setitem__("flag", True))
    gpu = GpuSampler(gpu_index)
    scraper = MetricsScraper(metrics_url)
    out.parent.mkdir(parents=True, exist_ok=True)
    last: dict[str, float] = {}
    n = 0
    with out.open("w", encoding="utf-8") as f:
        f.write(json.dumps({"type": "header", "mono": time.monotonic(), "wall": time.time(),
                            "interval_s": interval, "metrics_url": metrics_url,
                            "gpu_static": gpu.static, "gpu_unavailable": gpu.unavailable,
                            "clock": "time.monotonic (CLOCK_MONOTONIC)"}) + "\n")
        next_t = time.monotonic()
        while not stop["flag"]:
            t_start = time.monotonic()
            rec: dict = {"type": "sample", "mono": t_start, "wall": time.time()}
            try:
                cur = parse_prometheus(scraper.scrape())
                rec["scrape_s"] = time.monotonic() - t_start
                # Delta encoding: only samples that are new or changed since the last good
                # scrape (all of them the first time). A sample that vanishes from the page
                # is not recorded, so the reader keeps forward-filling its last value.
                rec["m"] = {k: v for k, v in cur.items() if last.get(k) != v}
                last = cur
            except Exception as e:
                # no "m" in this record; `last` is kept, so the next delta is against the
                # last good scrape
                rec["scrape_error"] = f"{type(e).__name__}: {e}"[:200]
            if n % gpu_every == 0:
                rec["gpu"] = gpu.sample()
            f.write(json.dumps(rec) + "\n")
            f.flush()
            n += 1
            next_t += interval
            delay = next_t - time.monotonic()
            if delay < 0:  # fell behind: resynchronise instead of bursting
                next_t = time.monotonic()
            else:
                time.sleep(delay)


def open_log(path: Path):
    """Open a JSON-lines log for reading as text. Accepts the plain file, an explicit
    `.gz` path, or a plain path whose file was replaced by its losslessly gzipped twin
    `<name>.gz` (see scripts/compress_raw_logs.py)."""
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8")
    gz = p.with_name(p.name + ".gz")
    if not p.exists() and gz.exists():
        return gzip.open(gz, "rt", encoding="utf-8")
    return p.open("r", encoding="utf-8")


def read_telemetry(path: Path) -> tuple[dict, list[dict]]:
    """Return (header, samples) with Prometheus values forward-filled into `metrics`.
    `path` may be `telemetry.jsonl` even after it was compressed to `telemetry.jsonl.gz`."""
    header: dict = {}
    samples: list[dict] = []
    state: dict[str, float] = {}
    with open_log(path) as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue  # a partially written last line after SIGKILL
            if rec.get("type") == "header":
                header = rec
                continue
            # forward fill: `state` holds every metric's latest value; each sample gets a
            # full copy (a failed scrape repeats the previous values)
            if "m" in rec:
                state.update(rec["m"])
            samples.append({"mono": rec["mono"], "wall": rec["wall"], "metrics": dict(state),
                            "gpu": rec.get("gpu"), "scrape_s": rec.get("scrape_s"),
                            "scrape_error": rec.get("scrape_error")})
    return header, samples


def metric_value(metrics: dict[str, float], name: str) -> float | None:
    """Sum of all samples with exactly this metric name (any labels)."""
    vals = [v for k, v in metrics.items() if k == name or k.startswith(name + "{")]
    return float(sum(vals)) if vals else None


def main(argv=None) -> int:
    """Command-line entry point (`python -m lenlat.telemetry`); returns 0 once sampling stops."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics-url", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval", type=float, default=0.5)
    ap.add_argument("--gpu-every", type=int, default=2, help="sample GPU every N scrapes")
    ap.add_argument("--gpu-index", type=int, default=0)
    a = ap.parse_args(argv)
    run(a.metrics_url, Path(a.out), a.interval, a.gpu_every, a.gpu_index)
    return 0


if __name__ == "__main__":
    sys.exit(main())
