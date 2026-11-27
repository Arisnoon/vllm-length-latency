"""Launch / stop the vLLM OpenAI server for one session and read its state.

The server runs in its own process group (start_new_session=True). `stop()`
signals only that group, i.e. only processes this project started.
"""
from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from .telemetry import metric_value, parse_prometheus

ROOT = Path(__file__).resolve().parents[2]


def http_json(url: str, payload: dict | None = None, timeout: float = 60.0) -> dict:
    """POST `payload` as JSON (a plain GET when it is None) and return the decoded JSON reply.

    Blocking (urllib). An HTTP error status raises urllib.error.HTTPError.
    """
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def http_text(url: str, timeout: float = 10.0) -> str:
    """GET `url` and return the body as text (undecodable bytes replaced)."""
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def build_command(cfg: dict, max_num_batched_tokens: int) -> list[str]:
    """Server command. Everything except `max_num_batched_tokens` is fixed by cfg."""
    s = cfg["server"]
    # Relative paths (the server is started with cwd = repo root) keep user-specific
    # absolute paths out of the command line and, as far as possible, out of the logs.
    cmd = [
        str(Path(".venv") / "bin" / "vllm"), "serve", cfg["model"]["local_dir"],
        "--served-model-name", cfg["model"]["served_name"],
        "--host", s["host"], "--port", str(s["port"]),
        "--dtype", cfg["model"]["dtype"],
        "--max-model-len", str(s["max_model_len"]),
        "--max-num-seqs", str(s["max_num_seqs"]),
        "--max-num-batched-tokens", str(max_num_batched_tokens),
        "--seed", str(s["seed"]),
        "--generation-config", "vllm",
    ]
    # Every other scheduling-relevant engine flag comes from the config, identical for
    # both budgets (configs/study.yaml: chunked prefill on, prefix caching off, a pinned
    # KV-cache size, FCFS, per-request metrics, ...).
    cmd += list(s.get("extra_args", []))
    return cmd


def server_env(cfg: dict) -> dict:
    """Environment of the vLLM process: the current one plus offline Hugging Face, no
    usage statistics, the configured GPU, tokenizer parallelism on, vLLM's cache and
    config directories inside the repository, and finally any `cfg["server"]["env"]`
    overrides."""
    env = dict(os.environ)
    env.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
        "VLLM_NO_USAGE_STATS": "1", "DO_NOT_TRACK": "1",
        "CUDA_VISIBLE_DEVICES": str(cfg["server"].get("cuda_visible_devices", 0)),
        "TOKENIZERS_PARALLELISM": "true",
        # keep vLLM's compile cache and config inside the project, not in the user's home
        "VLLM_CACHE_ROOT": str(ROOT / ".cache" / "vllm"),
        "VLLM_CONFIG_ROOT": str(ROOT / ".cache" / "vllm_config"),
    })
    env.update({k: str(v) for k, v in cfg["server"].get("env", {}).items()})
    return env


class VllmServer:
    """One vLLM OpenAI-compatible server process, i.e. one session at one token budget."""

    def __init__(self, cfg: dict, max_num_batched_tokens: int, session_dir: Path):
        """Prepare (not start) a server for this budget; creates `session_dir`, which
        receives server.log and server_process.json."""
        self.cfg = cfg
        self.budget = int(max_num_batched_tokens)
        self.dir = Path(session_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.base_url = f"http://{cfg['server']['host']}:{cfg['server']['port']}"
        self.proc: subprocess.Popen | None = None
        self.log_path = self.dir / "server.log"

    def start(self, ready_timeout_s: float = 900.0) -> dict:
        """Start vLLM in a new process group and block until /health answers 200.

        Output is appended to server.log. Returns the process info (command, pid, pgid,
        start wall time, budget, a few environment values, `ready_after_s`), which is also
        written to server_process.json. Raises RuntimeError if something already listens
        on the port or the process exits during start-up, and TimeoutError (after
        stopping the server) if it is not ready within `ready_timeout_s` seconds.
        """
        cmd = build_command(self.cfg, self.budget)
        env = server_env(self.cfg)
        self._assert_port_free()
        t_start = time.time()
        logf = self.log_path.open("ab")
        self.proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, env=env,
                                     cwd=str(ROOT), start_new_session=True)
        info = {"cmd": cmd, "pid": self.proc.pid, "pgid": os.getpgid(self.proc.pid),
                "started_wall": t_start, "max_num_batched_tokens": self.budget,
                "env_overrides": {k: env[k] for k in ("HF_HUB_OFFLINE", "VLLM_NO_USAGE_STATS",
                                                       "CUDA_VISIBLE_DEVICES")}}
        (self.dir / "server_process.json").write_text(json.dumps(info, indent=2))
        deadline = time.monotonic() + ready_timeout_s
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"vLLM exited during startup (rc={self.proc.returncode}); "
                                   f"see {self.log_path}")
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=2) as r:
                    if r.status == 200:
                        info["ready_after_s"] = time.time() - t_start
                        (self.dir / "server_process.json").write_text(json.dumps(info, indent=2))
                        return info
            except (urllib.error.URLError, ConnectionError, TimeoutError, OSError):
                pass
            time.sleep(1.0)
        self.stop()
        raise TimeoutError(f"vLLM not ready after {ready_timeout_s}s; see {self.log_path}")

    def _assert_port_free(self) -> None:
        """Raise RuntimeError if a request to /health on the configured address succeeds.

        Any failure, including an HTTP error status, counts as "free".
        """
        try:
            urllib.request.urlopen(self.base_url + "/health", timeout=1)
        except Exception:
            return
        raise RuntimeError(f"something already listens on {self.base_url}; refusing to start")

    def alive(self) -> bool:
        """True while the process started by `start` is still running."""
        return self.proc is not None and self.proc.poll() is None

    def stop(self, grace_s: float = 45.0) -> None:
        """Stop the server's whole process group: SIGTERM, up to `grace_s` seconds for the
        group to exit, then SIGKILL and up to 15 s more. A no-op if nothing was started."""
        if self.proc is None:
            return
        try:
            pgid = os.getpgid(self.proc.pid)
        except ProcessLookupError:
            self.proc = None
            return
        for sig, wait in ((signal.SIGTERM, grace_s), (signal.SIGKILL, 15.0)):
            try:
                os.killpg(pgid, sig)   # only the group we created
            except ProcessLookupError:
                break
            t_end = time.monotonic() + wait
            # Done only when the leader has exited AND no process of the group is left.
            while time.monotonic() < t_end:
                if self.proc.poll() is not None and not _group_alive(pgid):
                    break
                time.sleep(0.5)
            else:
                continue   # while-else: the wait ran out, escalate to the next signal
            break          # the group is gone
        self.proc = None


def _group_alive(pgid: int) -> bool:
    """True if any process of group `pgid` still exists (signal-0 probe; EPERM counts as alive)."""
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


# ---- server state ----------------------------------------------------------------

def scrape(base_url: str) -> dict[str, float]:
    """The server's current `vllm:` Prometheus samples as {"name{labels}": value}."""
    return parse_prometheus(http_text(base_url + "/metrics"))


def queue_state(base_url: str) -> dict:
    """Running and waiting request counts from /metrics (None for a metric that is absent)."""
    m = scrape(base_url)
    return {"running": metric_value(m, "vllm:num_requests_running"),
            "waiting": metric_value(m, "vllm:num_requests_waiting")}


def wait_idle(base_url: str, *, consecutive: int = 3, poll_s: float = 1.0,
              timeout_s: float = 600.0) -> dict:
    """Block until the engine reports 0 running and 0 waiting requests for
    `consecutive` polls. Raises if that never happens (work left from a previous run)."""
    t0 = time.monotonic()
    streak = 0
    last = {}
    while time.monotonic() - t0 < timeout_s:
        last = queue_state(base_url)
        if last["running"] == 0 and last["waiting"] == 0:
            streak += 1
            if streak >= consecutive:
                return {"idle": True, "waited_s": time.monotonic() - t0, **last}
        else:
            streak = 0
        time.sleep(poll_s)
    raise TimeoutError(f"server not idle after {timeout_s}s: {last}")


def server_tokenize(base_url: str, model: str, messages: list[dict]) -> dict:
    """Ask the server how it tokenizes a chat request (same template path as /v1/chat)."""
    return http_json(base_url + "/tokenize",
                     {"model": model, "messages": messages, "add_generation_prompt": True})


# ---- effective configuration from the startup log -------------------------------------

_PATTERNS = {
    "vllm_version": re.compile(r"Initializing a V1 LLM engine \(v([^)]+)\)"),
    "non_default_args": re.compile(r"non-default args: (\{.*\})"),
    "attention_backend": re.compile(r"Using (\w+) attention backend"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
    "max_concurrency": re.compile(r"Maximum concurrency for ([\d,]+) tokens per request: ([\d.]+)x"),
    "kv_cache_reserved_gib": re.compile(r"reserved ([\d.]+) GiB memory for KV Cache"),
    "initial_free_gpu_gib": re.compile(r"Initial free memory ([\d.]+) GiB"),
    "model_loading_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
    "graph_capture_gib": re.compile(r"Graph capturing finished in \d+ secs, took ([\d.]+) GiB"),
    "compile_ranges_endpoints": re.compile(r"'compile_ranges_endpoints': (\[[^\]]*\])"),
    "speculative_config": re.compile(r"speculative_config=(\w+)"),
    "engine_enable_prefix_caching": re.compile(r"enable_prefix_caching=(\w+)"),
    "engine_enable_chunked_prefill": re.compile(r"enable_chunked_prefill=(\w+)"),
    "engine_seed": re.compile(r"\bseed=(\d+)"),
    "engine_dtype": re.compile(r"dtype=torch\.(\w+)"),
    "engine_max_seq_len": re.compile(r"max_seq_len=(\d+)"),
    "kv_memory_profiling_skipped": re.compile(r"(skipped memory profiling)"),
    "pinned_host_memory_unavailable": re.compile(r"(Pinned host memory is not available)"),
    "flashinfer_disabled": re.compile(r"(FlashInfer kernels are disabled)"),
}


def parse_startup_log(path: Path) -> dict:
    """Best-effort extraction of the EFFECTIVE config. Missing keys mean the line was
    not found in this vLLM version's log (reported as unavailable, never guessed)."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    out: dict = {}
    for k, pat in _PATTERNS.items():
        m = pat.search(text)
        if m:
            out[k] = m.group(1) if pat.groups == 1 else list(m.groups())
    for key in ("enable_prefix_caching", "enable_chunked_prefill", "max_num_batched_tokens",
                "max_num_seqs", "max_model_len", "max_num_partial_prefills",
                "max_long_partial_prefills", "long_prefill_token_threshold", "policy",
                "kv_cache_memory_bytes", "gpu_memory_utilization", "dtype"):
        m = re.search(rf"\b{key}['\"]?\s*[=:]\s*['\"]?([A-Za-z0-9_.\-]+)", text)
        if m:
            out.setdefault("raw_" + key, m.group(1))
    return out
