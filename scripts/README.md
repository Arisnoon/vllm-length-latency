# scripts/

Command-line entry points of the study, numbered in execution order. There is no
`05_*`. From `03` on, the numbered scripts build on the library in `src/lenlat/`. Run
them from the repository root with `uv run python scripts/<script>`.
`01_fetch_sources.py`, `02_fetch_model.py` and `check_no_secrets.py` need only the
standard library (plus `curl` or `git`), so plain `python3` works before `uv sync`.

**GPU:** only `04_calibrate.py` (`calibrate`, `smoke`) and `07_run.py` start vLLM and use
the GPU. Everything else runs on the CPU.

**Stages:** `--stage main` is the frozen 36-run matrix. `--stage pilot` is the shortened
stability check before the freeze: calibration ids only, `workload.pilot_seeds` and
`workload.pilot_durations`. Calibration also writes to `runs/pilot/` and
`results/pilot/`.

## Execution order

| Script | Purpose | Reads | Writes | Typical command | GPU? |
|---|---|---|---|---|---|
| `00_env.py` | Record the machine and software environment (no host name, no user paths) | `/etc/os-release`, `/proc/meminfo`, `lscpu`, `nvidia-smi`, `uv --version`, installed package versions, torch, `data/raw/SOURCES.json`, `models/*/SNAPSHOT.json` | `environment.json` | `uv run python scripts/00_env.py` | no |
| `01_fetch_sources.py` | Download LongBench at pinned revisions: `data.zip`, `LongBench.py`, `README.md` from Hugging Face `zai-org/LongBench`; licences, `metrics.py`, `eval.py`, `pred.py` and the prompt / max-length configs from GitHub `THUDM/LongBench`. Then extract `hotpotqa_e` and `qasper_e` | network (huggingface.co, raw.githubusercontent.com) | `data/raw/longbench_hf/`, `data/raw/longbench_github/`, `data/raw/longbench_extracted/{hotpotqa_e,qasper_e}.jsonl`, `data/raw/SOURCES.json` | `python3 scripts/01_fetch_sources.py` | no |
| `02_fetch_model.py` | Download the `Qwen/Qwen2.5-1.5B-Instruct` snapshot at a pinned revision; the weights' size and SHA-256 are checked | network (huggingface.co) | `models/Qwen--Qwen2.5-1.5B-Instruct@989aa7980e4c/` (the 9 pinned files, their `.done` markers, `SNAPSHOT.json`) | `python3 scripts/02_fetch_model.py` | no |
| `03_prepare_data.py` | `profile`: prompt token counts after the model's chat template, no decisions. `manifest`: apply `selection` from the config (exclusions, short / long groups, seeded calibration / evaluation split, probe / background roles) | `configs/study.yaml`, `data/raw/longbench_extracted/`, `data/raw/longbench_github/LongBench/config/dataset2prompt.json`, the local tokenizer (`profile`), `data/profile/<task>_tokens.jsonl` (`manifest`) | `profile`: `data/profile/<task>_tokens.jsonl`, `data/profile/summary.json`. `manifest`: `data/manifest.jsonl`, `data/manifest_meta.json` | `uv run python scripts/03_prepare_data.py profile` | no |
| `04_calibrate.py` | Calibration (calibration ids only) and the mechanical protocol rules; subcommands below | `configs/study.yaml`, `data/manifest.jsonl`, the raw dataset, the model, `runs/pilot/`, `results/pilot/` | `runs/pilot/`, `runs/smoke/`, `results/pilot/`, `data/tokenizer_alignment.json`, `configs/study.yaml` (`apply-derived`, `apply-check`) | `uv run python scripts/04_calibrate.py calibrate` | `calibrate`, `smoke` |
| `06_build_traces.py` | Build the A / B / C traces of every (seed, load) block and assert their invariants before writing | `configs/study.yaml`, `data/manifest.jsonl` | `traces/<stage>/s<seed>_<load>_<arm>.jsonl` and `.meta.json`, `traces/<stage>/index.json` | `uv run python scripts/06_build_traces.py --stage main` | no |
| `07_run.py` | Run the matrix: one vLLM server per (seed block, budget) session, open-loop replay of each trace; resumable | `configs/study.yaml`, `configs/protocol_frozen.json` (main), `traces/<stage>/`, `data/manifest.jsonl`, the raw dataset, the model | `runs/<stage>/plan.json`, `runs/<stage>/<run_id>/`, `runs/<stage>/_sessions/`, `runs/<stage>/_archive/` | `uv run python scripts/07_run.py --stage main` | yes |
| `08_analyze.py` | Predeclared result tables | `runs/<stage>/`, `configs/study.yaml` | `results/<stage>/` (`run_summary.csv`, `paired_effects.csv`, `aggregate_effects.csv`, `bootstrap_primary.json`, `tables.md`, …; full list in `lenlat.report`) | `uv run python scripts/08_analyze.py --stage main` | no |
| `09_plot.py` | Predeclared figures, PNG + SVG + PDF | `runs/<stage>/`, `traces/<stage>/`, `results/<stage>/run_summary.csv`, `environment.json` | `figures/` (main) or `figures/pilot/` (pilot); one timeline per matched block in `timelines/` | `uv run python scripts/09_plot.py --stage main` | no |
| `10_posthoc.py` | Post hoc diagnostics, chosen after the main results were seen and labelled as such | `runs/<stage>/`, `results/<stage>/run_summary.csv`, `results/pilot/derived_parameters.json`, `configs/study.yaml`, `environment.json` | `results/posthoc/` (8 CSV files, `posthoc.md`), `figures/posthoc/figP1_backlog_high_load.{png,svg,pdf}` | `uv run python scripts/10_posthoc.py --stage main` | no |

## Options

| Script | Options |
|---|---|
| `03_prepare_data.py` | `profile` or `manifest`; `--config` (default `configs/study.yaml`); `--force` lets `manifest` overwrite an existing manifest (refused otherwise; meant only for before the freeze, which the script does not check) |
| `04_calibrate.py` | subcommand (below); `--config`; `--budgets 512,2048` for `calibrate` (default: every budget in the config); `--budget N` for `smoke` (default 2048); `--runs-dir` / `--results-dir` redirect `runs/pilot` / `results/pilot` for rehearsals (the tokenizer record then goes there too, not to `data/`); `--skip-smoke` skips the tokenizer and usage checks (rehearsal with a different model only) |
| `06_build_traces.py` | `--stage main` or `--stage pilot` (required); `--config` |
| `07_run.py` | `--stage main` or `--stage pilot` (required); `--config`; `--dry-run`; `--rerun-block SEED,BUDGET,LOAD`; `--only-arms`, `--only-loads`, `--only-budgets` (comma lists, pilot only, ignored for main); `--archive-existing` (pilot only); `--max-sessions N`; `--runs-root DIR` |
| `08_analyze.py` | `--stage` (required); `--config`; `--n-boot` bootstrap resamples (default 4000) |
| `09_plot.py` | `--stage` (required); `--config` |
| `10_posthoc.py` | `--stage` (default `main`); `--show-seed` seed block drawn thick in figP1 (default: the first seed). Always reads `configs/study.yaml` and always writes to `results/posthoc/` and `figures/posthoc/` |

### `04_calibrate.py` subcommands

| Subcommand | Does | Reads | Writes | GPU? |
|---|---|---|---|---|
| `calibrate` | Per budget: start vLLM, run the smoke checks (first budget, or whenever `data/tokenizer_alignment.json` is missing), session warm-up, one sequential pass over every calibration id, then capacity bursts (two mixed, one long-only, one short-only). A budget that already has `calibration.json` is skipped | config, manifest, raw dataset, model | `runs/pilot/calib_b<budget>/` (`calibration.json`, `sequential_requests.jsonl`, `<burst>_requests.jsonl`, `<burst>_telemetry.jsonl`), `runs/pilot/_sessions/calib_b<budget>.<n>/`, `data/tokenizer_alignment.json` | yes |
| `summarize` | Per budget: quality (EM, F1), solo latency, output lengths, truncated share and drain capacity; the smaller capacity is the common one | `runs/pilot/calib_b*/` | `results/pilot/calibration_summary.json` | no |
| `derive` | Rules 1, 4–6, 9, 11: common capacity, probe period, background period per load level, recovery window, deadline, output cap | `results/pilot/calibration_summary.json`, `data/manifest.jsonl` | `results/pilot/derived_parameters.json` | no |
| `apply-derived` | Write the derived values into the config; refused if a mean F1 is below 0.15 or the protocol is frozen | `results/pilot/derived_parameters.json`, `results/pilot/applied_state.json` | `configs/study.yaml`, `results/pilot/applied_state.json` | no |
| `check` | Rules 7, 10, 13 on the stability-check runs: stability, dispatch lag, tolerance noise | `runs/pilot/<run_id>/`, `results/pilot/run_summary.csv` | `results/pilot/pilot_checks.json` | no |
| `apply-check` | Exit 4 if dispatch lag is over its limit. If unstable: step "high" down one level (target utilisation 0.70 → 0.60 → 0.50) and exit 3, or exit 4 when no lower level is left. If stable: write both recovery tolerances and `protocol_version: 1`, exit 0. Refused once frozen | `results/pilot/pilot_checks.json`, `results/pilot/applied_state.json` | `configs/study.yaml`, `results/pilot/applied_state.json` | no |
| `smoke` | Stand-alone smoke test of one server configuration: server token counts against the manifest, token ids against the local tokenizer, `usage.prompt_tokens`, raw stream shape | config, manifest, raw dataset, model | `runs/smoke/session.<n>/`, `data/tokenizer_alignment.json` | yes |

### `07_run.py` behaviour

- **Main stage:** refuses to run unless `configs/study.yaml` matches
  `configs/protocol_frozen.json` and `traces/main/index.json` was built from the same
  config.
- **Traces:** in both stages, each trace file's SHA-256 is checked against
  `traces/<stage>/index.json` before its run.
- **Plan:** `plan.json` is written on every call, including `--dry-run`, which then only
  prints the execution order and the arm position balance.
- **Resume:** completed and `protocol_violation` runs are skipped. A leftover directory
  of an interrupted run is moved to `_archive/<run_id>.incomplete.<n>`, and the run is
  repeated from its start.
- **Re-running a block:** `--rerun-block` moves all three arms of one matched block to
  `_archive/<run_id>.superseded.<n>`, so they run again. This is how a protocol violation
  is redone; a single arm is never re-run alone.
- **Exit codes:** 0 when the loop ends (remaining runs and violations are logged), 2 if a
  server session failed (`_sessions/<id>.<n>/session_error.txt`), 1 when it refuses to
  start.
- **Contents:** run and session directories are described in `runs/README.md`.

## Helpers

| Script | Purpose | Typical command |
|---|---|---|
| `freeze_protocol.py` | Hash `configs/study.yaml`, `data/manifest.jsonl`, `traces/main/index.json`, every main trace file and `environment.json`, together with the counterbalanced execution order and arm position balance, into `configs/protocol_frozen.json`. Refuses if the main traces were built from another config. With a frozen record and a changed config it needs `--new-version REASON`; the old record moves into `history` | `uv run python scripts/freeze_protocol.py` |
| `check_no_secrets.py` | Scan everything `git add -A` would stage for private keys, API tokens, credential assignments, e-mail addresses and the local user name, home directory and host name; exit 1 if anything is found. `--redact` replaces the repository path with `<REPO>` and the home directory with `<HOME>` in place; `--max-show N` (default 6) limits the locations printed | `python3 scripts/check_no_secrets.py` |
| `compress_raw_logs.py` | Losslessly gzip `telemetry.jsonl` and `*_telemetry.jsonl` under `--root` (default `runs/`). Each round trip is verified before the plain file is deleted; original and gzip sizes and SHA-256 are recorded in `COMPRESSION.json` under the root (`runs/COMPRESSION.json`). `--dry-run` only lists the files. Readers (`lenlat.telemetry.read_telemetry`) accept both forms | `uv run python scripts/compress_raw_logs.py` |
| `_download.py` | Imported by `01` and `02`. `fetch()` is resumable and skips a file whose `.done` marker exists. Files of known size go to `_segmented_fetch.sh` with 16 segments; others go to `curl -C -` with retries. Also provides `sha256_file()`. Standard library and `curl` only | (imported) |
| `_segmented_fetch.sh` | Parallel HTTP-range download, `URL DEST TOTAL_BYTES [N_SEGMENTS]` (default 8). Each segment resumes on failure; the parts are joined only when each has its exact size; then `DEST.done` is written. Exits 1 on failure | called by `_download.py` |
| `run_pipeline.sh` | The unattended pipeline (next section) | `scripts/tmux_run.sh pipeline scripts/run_pipeline.sh` |
| `tmux_run.sh` | Run a command in window `<name>` of tmux session `lenlat` (created if needed). Output is appended to `logs/<name>.log`, and the exit status is written to `logs/<name>.exit` when the job ends. The command words are joined and parsed again by bash, so arguments containing spaces or shell characters need an extra level of quoting. Watch with `tmux attach -t lenlat` | `scripts/tmux_run.sh main uv run python scripts/07_run.py --stage main` |

## `run_pipeline.sh`

`run_pipeline.sh` ran calibration → stability check → freeze → main matrix → analysis
→ plots unattended. It is meant to be started inside tmux with
`scripts/tmux_run.sh pipeline scripts/run_pipeline.sh`, which logs to `logs/pipeline.log`.
It calls `.venv/bin/python` from the repository root:

1. Only while `configs/protocol_frozen.json` does not exist:
   1. `04_calibrate.py calibrate`, `summarize` and `derive`. The output of `summarize`
      and `derive` goes to `logs/calibration_summary.out` and
      `logs/derived_parameters.out`.
   2. Up to three stability-check attempts. Each runs `04_calibrate.py apply-derived`,
      `06_build_traces.py --stage pilot`,
      `07_run.py --stage pilot --only-arms A_distributed --only-loads high` (with
      `--archive-existing` from the second attempt), `08_analyze.py --stage pilot`,
      `04_calibrate.py check` (output in `logs/pilot_checks.out`) and `apply-check`.
      Exit 0 ends the loop. Exit 3 ("high" stepped down) starts another attempt; after
      the third attempt it stops the pipeline with exit 4. Any other exit stops the
      pipeline.
   3. `00_env.py`, `06_build_traces.py --stage main`, `freeze_protocol.py`.
2. `07_run.py --stage main`, `08_analyze.py --stage main`, `09_plot.py --stage main`.

Rerunning the script continues after an interruption. `calibrate` skips budgets that are
already done and `07_run.py` skips completed runs. Once the protocol is frozen, the
script goes straight to step 2.

The script exits 4 when the stability rules cannot be met. Otherwise it exits with the
status of the first step that failed, for example 1 for a refused step or 2 for a failed
server session. In the main matrix, a run over a dispatch-lag limit is marked
`protocol_violation` without stopping the pipeline.

`10_posthoc.py`, `compress_raw_logs.py` and `check_no_secrets.py` are not part of the
pipeline. They are run separately.
