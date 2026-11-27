# configs/

The study's single source of truth and the record of what was frozen.

| File | What it is |
|---|---|
| `study.yaml` | every setting of the study: model, server flags, generation, data selection, workload, client, warm-up, limits and analysis parameters. The comments in the file explain each value |
| `protocol_frozen.json` | the frozen protocol: hash of `study.yaml` plus the hashes of everything the main run depends on |

## `study.yaml` sections

| Section | Contents |
|---|---|
| `protocol_version`, `task` | protocol version (2 for the reported results) and LongBench-E task (`hotpotqa_e`) |
| `model` | Hugging Face id, pinned revision, local snapshot directory, served name, dtype |
| `server` | host/port, `max_model_len`, `max_num_seqs`, seed, and `extra_args` passed verbatim to `vllm serve` (chunked prefill on, prefix caching off, pinned KV-cache bytes, FCFS, `--enable-per-request-metrics`, …) |
| `generation` | `max_tokens`, temperature, top_p, seed |
| `selection` | length thresholds for the short/long groups, split seed and fractions (data/manifest) |
| `workload` | the per-step token budgets (`max_num_batched_tokens` 512 and 2048), seed blocks, phase durations, probe period, long fraction, jitter and the two loads (background period) |
| `client` | `busy_poll: true`: the replay client's event loop never sleeps (protocol.md §7a, D2) |
| `warmup`, `limits` | untimed warm-up requests per session and run; request timeout, dispatch-lag limits, telemetry interval, pause between runs |
| `analysis` | the deadline and the recovery definition (baseline skip, window, minimum probes, consecutive windows, tolerances, horizon) |

Values marked in comments as set by calibration were written by
`scripts/04_calibrate.py apply-derived` and `apply-check`, following the rules in
`protocol.md` §6, before the freeze. Those values are the probe period, the
background periods, the recovery window, the deadline, `max_tokens` and the tolerances.

## Freezing

`scripts/freeze_protocol.py` hashes `study.yaml` into `protocol_frozen.json` and
records these fields:

- `config_hash`, `config_file_sha256`;
- `manifest_sha256`, `environment_sha256`;
- the SHA-256 of every trace file and of `traces/main/index.json`;
- the counterbalanced `execution_order` and `arm_position_balance`;
- `history`, which keeps earlier versions (v1).

`scripts/07_run.py --stage main` refuses to run if `study.yaml` no longer matches the
frozen hash.

**Do not edit `study.yaml` after a freeze.** A change needs a new protocol version
(`scripts/freeze_protocol.py --new-version "reason"`), an entry in `protocol.md` §7a
and a re-run of every affected matched block. This happened once (v1 → v2, D2).
