# `lenlat` package

The code behind the controlled replay experiment on vLLM 0.34.0 (one GPU). The same
short and long LongBench-E prompts, with the same total input tokens and the same
planned send times, are replayed open loop against a vLLM server in three arms:

- **A distributed**: long prompts on evenly spaced background slots;
- **B clustered**: long prompts back to back on the last background slots of exposure;
- **C shuffled**: a seeded random order.

The arms differ only in which background request occupies which background slot; the
last slot holds the same pinned "terminal" long prompt in every arm. One run is
baseline 60 s (probes only), exposure 240 s (probes + background, 25 % of background
slots long) and recovery 120 s (probes only). Probes are short prompts, one every 3 s;
they measure latency. A matched block is (seed, load, budget), where the budget is the
per-step token budget, vLLM's `max_num_batched_tokens` (512 or 2048). The main matrix
is 3 seeds x 2 budgets x 2 loads x 3 arms = 36 runs.

The numbered scripts in `scripts/` call these modules from the command line (see the
data flow below).

## Module map

In pipeline order. "Predeclared" means it implements protocol.md section 7.

| Module | Responsibility | Main public functions / classes |
|---|---|---|
| `util` | Hashing, canonical JSON, timestamped log lines, GPU and host snapshots | `sha256_text`, `sha256_file`, `canonical_json`, `log`, `gpu_snapshot`, `host_snapshot` |
| `config` | Load `configs/study.yaml`, the protocol hash, in-place edits of config values (calibration only) | `load_config`, `config_hash`, `set_config_values` |
| `data` | LongBench-E examples, official prompt template, prompt rendering (no text is modified), JSON-lines I/O | `load_examples`, `load_prompt_template`, `render_user_prompt`, `build_messages`, `raw_text_hash`, `read_jsonl`, `write_jsonl` |
| `evaluator` | Answer scoring: official LongBench QA-F1 (vendored verbatim) and normalized exact match | `score_response`, `official_f1`, `exact_match`, `parse_answer` |
| `traces` | The three arm traces of a matched block and every invariant that makes them comparable | `ARMS`, `TraceParams`, `build_block`, `check_trace`, `check_block_invariants`, `token_rate_profile` |
| `plan` | Deterministic, counterbalanced execution order (sessions, loads, arm positions) | `execution_plan`, `position_balance` |
| `server` | Start and stop the vLLM process group, queue state from `/metrics`, startup-log parsing | `VllmServer`, `build_command`, `wait_idle`, `queue_state`, `server_tokenize`, `parse_startup_log` |
| `sse` | Server-sent-event parsing and first-token detection (pure functions) | `StreamState`, `parse_sse_line`, `content_of`, `feed` |
| `client` | Open-loop asynchronous replay: one timer per request, streaming, no retries | `replay`, `make_body`, `write_records` |
| `telemetry` | Side-car process sampling vLLM `/metrics` and NVML; reader for its log | `run` / `main` (CLI), `read_telemetry`, `open_log`, `parse_prometheus`, `metric_value` |
| `runner` | One timed run: idle check, warm-up, telemetry on, replay, drain, scoring, protocol checks | `execute_run`, `PromptStore`, `Telemetry`, `warmup`, `score_records`, `dispatch_stats` |
| `calibration` | Calibration measurements and the mechanical decision rules of protocol.md section 6 | `calibrate`, `run_smoke`, `summarize`, `derive`, `stability_checks`, `apply_derived`, `apply_check`, `CalibrationPaths` |
| `recovery` | Deadline-miss order statistics, the recovery-time rule, the baseline length model | `percentile_with_misses`, `median_with_misses`, `compute_recovery`, `RecoveryResult`, `fit_baseline_length_model`, `length_adjusted` |
| `analysis` | Predeclared: per-run summary, idle gaps, paired effects, two-stage block bootstrap | `summarize_run`, `load_run`, `list_runs`, `telemetry_frame`, `idle_gaps`, `paired_effects`, `aggregate_effects`, `two_stage_bootstrap` |
| `report` | Predeclared: every result table, built from the raw run logs | `build_tables`, `inventory`, `verify_invariants`, `budget_effects`, `interaction_effects` |
| `plotstyle` | Shared figure style: arm colours and markers, log axes, captions, PNG + SVG + PDF output | `apply_style`, `save`, `caption`, `log_axis`, `ARM_COLOR`, `ARM_MARKER` |
| `figures` | Predeclared: figures 1-6 and one timeline per matched block | `make_all`, `Dirs`, `timeline`, `seed_points` |
| `posthoc` | POST HOC diagnostics, chosen after the results were seen | `tail_decomposition`, `deadline_counts`, `paired_deadline_losses`, `output_identity`, `recovery_window_table`, `quiet_phase_noise`, `rule10_value`, `backlog_series`, `service_check`, `fig_backlog` |

## Data flow

```
data/raw/  (LongBench-E files + upstream LongBench config)
  |  data                                       scripts/03_prepare_data.py
  v
data/manifest.jsonl  (one row per example: group short/long, split, role,
  |                   n_prompt_tokens, prompt and raw-text hashes, answers)
  |  traces                                     scripts/06_build_traces.py
  v
traces/<stage>/s<seed>_<load>_<arm>.jsonl + index.json
  |  plan -> order; server -> one vLLM per (seed, budget) session;
  |  runner.execute_run -> client.replay + telemetry side-car
  |                                             scripts/07_run.py
  v
runs/<stage>/<run_id>/  requests.jsonl, meta.json, status.json, warmup.jsonl,
  |                     telemetry.jsonl(.gz), metrics_before.prom, metrics_after.prom
  |  analysis (+ recovery) -> report.build_tables   scripts/08_analyze.py
  v
results/<stage>/  run_summary.csv, recovery_windows.csv, paired_effects.csv, ..., tables.md
  |  figures.make_all                           scripts/09_plot.py
  v
figures/  (figures/pilot/ for the pilot stage)
  |  posthoc                                    scripts/10_posthoc.py
  v
results/posthoc/, figures/posthoc/
```

- **Manifest.** `data` renders each prompt from the untouched dataset text with the
  official template; `runner.PromptStore` re-renders it at run time and asserts that
  the prompt and raw-text hashes still match the manifest. Answers are read only in
  `runner.score_records`, after every request has finished.
- **Traces.** `traces.build_block` turns the probe, short-background and
  long-background id pools into the three arm traces of one (seed, load) block and
  asserts `check_block_invariants` (same request multiset, same token histogram per
  phase, same planned timestamps, same probes, same terminal long slot). The budget is
  not part of a trace: the same trace file is replayed at both budgets.
- **Runs.** One server session per (seed, budget); `plan.execution_plan` fixes the
  order of loads and arms inside it. `runner.execute_run` waits for an idle engine,
  sends untimed warm-up requests, starts the telemetry side-car, replays the trace with
  `client.replay`, waits until the engine is idle again, scores the answers and records
  protocol violations (dispatch lag, missing records, prompt-token mismatches) in
  status.json. Session-level files (server.log, server_process.json,
  effective_config.json, session_warmup.jsonl) go to `runs/<stage>/_sessions/`.
  Interrupted or violating runs are moved to `runs/<stage>/_archive/` by
  scripts/07_run.py, never deleted.
- **Analysis.** `analysis.summarize_run` turns one run directory into one summary row
  (plus the recovery windows); `report.build_tables` does that for every completed
  run, verifies the invariants again on what was actually sent and served, and writes
  the paired, aggregated, budget, interaction, bootstrap, decomposition, idle-gap and
  output-length tables. The list of output files is in the `report` module docstring.
- **Figures.** `figures.make_all` reads the run directories, the trace files and
  `results/<stage>/run_summary.csv`.
- **Post hoc.** scripts/10_posthoc.py applies `posthoc` to the same run directories
  (passing the calibrated capacity from `results/pilot/derived_parameters.json` to
  `service_check`) and writes only to `results/posthoc/` and `figures/posthoc/`.
- **Calibration, on the side** (scripts/04_calibrate.py). `calibration` uses
  `server`, `runner`, `client` and `telemetry` on calibration ids only: smoke checks
  (inside `calibrate`, or stand-alone in `runs/smoke/`; summary in
  `data/tokenizer_alignment.json`), one sequential pass and the drain bursts per
  budget (`runs/pilot/calib_b<budget>/`), then
  `results/pilot/calibration_summary.json`, `derived_parameters.json` and, after the
  stability-check runs (`scripts/07_run.py --stage pilot`), `pilot_checks.json`.
  `apply_derived` / `apply_check` write the rule values into `configs/study.yaml`
  through `config.set_config_values` and refuse once `configs/protocol_frozen.json`
  exists.

## Conventions

**Clocks.** The client and the telemetry side-car use `time.monotonic()`
(CLOCK_MONOTONIC, system-wide on Linux, so the two processes are directly
comparable). `t0` is the monotonic instant of schedule time 0, fixed `lead_s` seconds
in the future when the replay starts (3 s in `runner.execute_run`), so every timer is
armed before the first one is due. Times in `requests.jsonl`
(`scheduled_at`, `dispatch_at`, `first_content_at`, `done_at`, `client_end_at`, ...)
are seconds relative to t0; telemetry `mono - meta["timing"]["t0_mono"]` gives the same
schedule time (`analysis.telemetry_frame`, column `t`). Wall-clock values are for
humans and are never subtracted from monotonic ones.

**Latency.** TTFT is the first streamed chunk with a non-empty `delta.content`
(role-only, empty, keep-alive and usage-only chunks do not count; see `sse`). E2E ends
at `data: [DONE]`.

- `ttft_sched` / `e2e_sched` are schedule-relative: measured from the PLANNED send time
  (`t0 + scheduled_at`). `ttft_sched` of probes in exposure is the primary outcome.
- `ttft_req` / `e2e_req` are request-relative: measured from the actual dispatch.
- `dispatch_lag = dispatch_at - scheduled_at`; schedule-relative = request-relative +
  dispatch lag.
- TTFT is missing only when no content chunk arrived; E2E is missing whenever the
  request did not complete normally (error, timeout, no `[DONE]`).

**Server per-request metrics** (vLLM `--enable-per-request-metrics`, carried in the
stream's `metrics` payload; engine-core monotonic clock, so they are only ever used as
durations, never subtracted from client timestamps):

- `server_queue_s` = first scheduling - entering the scheduler queue (`queue_time_ms`).
- `server_prefill_s` = first output token - first scheduling (`time_to_first_token_ms`).
  It is called "first scheduled -> first token" in tables and figures; vLLM names the
  same interval prefill time. It includes time spent sharing engine steps with other
  requests' chunks, so it is not pure GPU compute.
- `server_decode_s` (last - first output token) and `server_mean_itl_s`.
- The frontend residual is `ttft_req - server_queue_s - server_prefill_s`.

**Statistics.**

- Failures and timeouts are deadline misses: a missing latency counts as +inf in order
  statistics (`recovery.as_latency`), so a percentile can be +inf ("> timeout").
- Percentiles are nearest-rank: the ceil(q/100 * n)-th smallest value
  (`recovery.percentile_with_misses`); P95 of a run's 80 exposure probes is the 76th.
  Medians average the two middle values (`median_with_misses`; +inf when the upper
  middle value is a miss).
- Exceptions (interpolated, not nearest-rank): the server queue / prefill percentiles
  in `summarize_run` and the solo-time percentiles in `calibration.summarize` (which
  feed rule 11's deadline) use pandas quantiles over the requests that have a value;
  `runner.dispatch_stats` (rule 13) uses numpy percentiles.
- Comparisons are paired within a matched block: B vs A and C vs A as difference and
  ratio per block (`analysis.paired_effects`), then the spread over seed blocks, sign
  counts and the geometric-mean ratio (`aggregate_effects`). No p-values.
- The bootstrap is two-stage (`analysis.two_stage_bootstrap`): resample seed blocks,
  then, inside each drawn block, probe dataset ids with all their replays, using the
  same draw for both arms. Requests are never resampled as independent.
- On time = completed normally and `e2e_sched <= deadline_s`.

**Recovery** (`recovery.compute_recovery`, called from `analysis.summarize_run`).

- Signal: length-adjusted probe TTFT, `ttft_sched / T0(n)`, where T0(n) = a + b*n is
  the run's own baseline linear model (least squares on the baseline probes after the
  first `baseline_skip_s`; floored at a quarter of the fastest baseline TTFT; a
  constant fallback with fewer than 4 points or no spread in length). Raw `ttft_sched`
  with `tolerance_raw` is the sensitivity analysis.
- Windows are 12 s, non-overlapping, anchored at the scheduled arrival of the last
  long prompt; a probe belongs to the window that holds its scheduled time. A window is
  valid with at least `min_probes` probes.
- Recovered = 3 consecutive valid windows whose median is <= tolerance x the
  baseline median of the same signal; an invalid window breaks the run of windows.
- The reported value is the confirmation time: the end of the 3rd window, not
  back-dated (so 36 s is the earliest possible value). The start of the first
  confirming window is reported separately as the onset.
- A run that does not recover within the horizon is right-censored at the horizon
  (`recovered = False`), never dropped.

**Telemetry.** `runner.Telemetry` starts `python -m lenlat.telemetry` as a separate
process. It samples vLLM's Prometheus `/metrics` every 0.5 s (`telemetry_interval_s`)
and NVML on every `gpu_every`-th sample (default 2, which the runner keeps, so NVML
every 1 s). Each line is JSON; Prometheus values are delta-encoded (the first sample
holds every `vllm:` sample, later ones only the changed values) and `read_telemetry`
forward-fills them. NVML fields the driver cannot provide
are left out of the samples and listed in the header under `gpu_unavailable`. The
logs are stored gzip-compressed as `telemetry.jsonl.gz` (scripts/compress_raw_logs.py,
lossless, hashes in runs/COMPRESSION.json); `open_log` / `read_telemetry` accept either
the plain path or the `.gz` file.

**GPU idle clock-down.** A nuisance factor: the GPU lowers its clocks after about 2 s
without work, and the next prefill is slower. It is measured, not suppressed:
`analysis.idle_gaps` tags each request with the client-observed idle time before its
dispatch (0 when another request was in flight, NaN for the first request of a run),
`analysis.idle_gap_table` gives short-request prefill speed per idle-gap bin (bins fixed
before the main run), and `summarize_run` reports the median idle gap and the share
above 2 s per phase.

**Provenance.**

- `analysis.py`, `report.py` and `figures.py` implement the PREDECLARED analysis
  (protocol.md section 7); `recovery.py` holds the rule they apply.
- `posthoc.py` holds POST HOC diagnostics, chosen after the results were seen. They
  never replace a predeclared outcome, and every title and caption says "post hoc".
- `calibration.py` implements the mechanical calibration rules (protocol.md section
  6); every rule constant is defined once at its top.
- `evaluator.py` vendors three functions verbatim from LongBench `metrics.py`;
  `tests/test_evaluator.py` checks that their source is byte-identical to upstream, so
  they carry no docstrings or comments of their own.

**Protocol hash.** `config.config_hash` is the SHA-256 of the canonical JSON of the
parsed `configs/study.yaml`, without bookkeeping keys starting with `_`. It is
computed from that config only, and every run records it in meta.json as
`protocol_hash`. scripts/freeze_protocol.py stores it (with the hashes of the manifest
and trace files) in `configs/protocol_frozen.json`, and scripts/07_run.py refuses the
main stage when the current config no longer matches. Source code is not part of the
hash, but any change to the content of `configs/study.yaml` is.

## Tests

| Test file | Covers |
|---|---|
| `tests/test_recovery.py` | `recovery`: misses as +inf, nearest-rank percentiles, recovery rule (confirmation time, streak reset, censoring, invalid windows), baseline length model |
| `tests/test_traces.py` | `traces`: block invariants, arm shapes, terminal long slot, determinism, jitter bounds, invariant checker catching violations |
| `tests/test_telemetry.py` | `telemetry`: Prometheus parsing, label sums, forward fill of delta-encoded logs, `.gz` twin; also scripts/compress_raw_logs.py |
| `tests/test_plan_and_analysis.py` | `plan` (complete, balanced, deterministic order); `analysis` (paired and aggregate effects, two-stage bootstrap incl. misses); `report.interaction_effects` |
| `tests/test_posthoc.py` | `posthoc`: request-level backlog, integer deadline counts and paired losses, nearest-rank tail probe, output identity |
| `tests/test_sse_and_client.py` | `sse` (line kinds, first-token rule, errors); `client.replay` against an in-process fake server (open loop, failures and timeouts recorded, busy poll) |
| `tests/test_figures.py` | `figures.seed_points` with `plotstyle` (misses pinned and labelled on a log axis, censored runs in the median) |
| `tests/test_evaluator.py` | `evaluator`: vendored functions byte-identical to upstream, F1 and EM rules |
| `tests/test_calibration_rules.py` | `calibration`: `derive`, `apply_derived`, `apply_check` (step-down ladder, freeze), `calibration_mix`; uses `config` on a scratch copy of the config |
| `tests/test_tokenizer_alignment.py` | `data`: template fields, untouched prompts, manifest token counts vs the local tokenizer, groups and splits, the recorded server tokenization check |
| `tests/test_integration_fake_server.py` | End to end against `tests/fake_vllm.py`: `traces`, `runner`, `client`, `telemetry`, `analysis`, `report.build_tables`, `figures.make_all` (skipped without `data/manifest.jsonl`) |

`tests/fake_vllm.py` is not a test: it is the deterministic FCFS fake server used by the
integration test. `server.VllmServer` (the real vLLM process) has no automated test;
the `server` HTTP helpers (`wait_idle`, `http_json`, `http_text`) run against the fake
server inside the integration test, through `runner`.
