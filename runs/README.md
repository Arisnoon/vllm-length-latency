# runs/

Raw measurements. Everything in `results/` and `figures/` is computed from these files.
Written by `scripts/07_run.py` (main matrix and stability check) and
`scripts/04_calibrate.py` (calibration).

```
runs/
  COMPRESSION.json                     original and gzip SHA-256 of every compressed telemetry log
  main/                                the 36 runs of protocol v2
    plan.json                          execution plan, config hash, arm position balance
    <run_id>/                          one run, e.g. s101_b512_high_B_clustered
    _sessions/<session_id>/            one vLLM server session per (seed block, budget)
    _archive/                          protocol v1 runs and interrupted runs (kept, never analysed)
  pilot/
    calib_b512/, calib_b2048/          calibration requests and telemetry per budget
    s9001_b*_high_A_distributed/       the shortened stability-check runs
    _sessions/                         their server sessions
```

## One run directory

| File | Content |
|---|---|
| `requests.jsonl` | one record per request (fields below) |
| `telemetry.jsonl.gz` | server side-car samples: Prometheus `vllm:*` metrics every 0.5 s (delta-encoded) and NVML GPU state every 1 s (every 2nd sample). Read with `lenlat.telemetry.read_telemetry`, which also accepts the uncompressed name |
| `meta.json` | run settings and context: arm, seed, load, budget, protocol hash, trace hash, `trace_meta`, server session, `timing` (t0, drain time, busy-poll), dispatch-lag statistics, idle checks, warm-up ids |
| `status.json` | `completed` / `protocol_violation` / `started`, violations, failure count, dispatch-lag summary |
| `warmup.jsonl` | the untimed warm-up requests sent before the run |
| `metrics_before.prom`, `metrics_after.prom` | full `/metrics` snapshots before and after the run |

### `requests.jsonl` fields

Times are seconds on the client's monotonic clock, relative to schedule time 0 of the
run.

| Field | Meaning |
|---|---|
| `occ_id`, `dataset_id`, `role`, `group`, `phase`, `slot_kind`, `slot_index`, `scheduled_at`, `n_prompt_tokens`, `prompt_sha256`, `is_terminal_long` | copied from the trace |
| `dispatch_at`, `dispatch_lag` | actual send time and its delay after `scheduled_at` |
| `first_chunk_at`, `first_content_at`, `last_content_at`, `done_at`, `client_end_at` | stream milestones; the first token is the first chunk with non-empty text |
| `ttft_sched`, `e2e_sched` | latency from the **planned** send time (primary) |
| `ttft_req`, `e2e_req` | latency from the actual send time |
| `server_queue_s` | vLLM: first scheduling − entering the scheduler queue |
| `server_prefill_s` | vLLM: first output token − first scheduling (includes sharing steps with other requests' chunks) |
| `server_decode_s`, `server_mean_itl_s` | vLLM decode interval and mean inter-token latency |
| `usage_prompt_tokens`, `usage_completion_tokens`, `finish_reason` | from the server's usage block |
| `response_text`, `parsed_answer`, `em`, `f1` | the answer, and its scores (computed after the run) |
| `ok`, `error`, `http_status`, `attempts` | outcome; failures are deadline misses, never retried |
| `client_in_flight_at_dispatch`, `n_chunks`, `n_content_chunks`, `malformed_lines` | client-side bookkeeping |

## One server session directory

| File | Content |
|---|---|
| `server.log` | vLLM stdout/stderr. The repository path is redacted to `<REPO>`; ERROR lines appear only at shutdown |
| `effective_config.json` | values parsed from the startup log: attention backend, KV-cache tokens, chunked prefill, prefix caching, compile ranges, … |
| `server_process.json` | command line, pid/pgid, budget, environment overrides, time to ready |
| `session_warmup.jsonl` | the session's warm-up requests |

Telemetry logs were gzip-compressed losslessly after the analysis
(`scripts/compress_raw_logs.py`). The compression is verified by round trip and
recorded in `COMPRESSION.json`; the analysis gives byte-identical tables from either
form.
