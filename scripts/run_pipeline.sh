#!/usr/bin/env bash
# Unattended pipeline: calibration -> rule-derived config -> stability check -> freeze
# -> main matrix -> tables -> figures. The steps are resumable; rerun the script to
# continue after an interruption. One gap: a stop after apply-check has lowered the
# high load (exit 3), but before the next attempt archives the old stability-check
# runs, restarts at attempt 1 and reuses those runs. Intended to be started inside tmux:
#
#   scripts/tmux_run.sh pipeline scripts/run_pipeline.sh
#
# Stops (non-zero exit) instead of guessing whenever a protocol rule cannot be
# satisfied: quality rule failed, tokenizer mismatch, unstable at every load level,
# or a dispatch-lag violation in the stability check. In the main matrix a violating
# run is recorded (status protocol_violation) and the pipeline carries on.
#
# Steps (all with .venv/bin/python, from the repository root):
#   only while configs/protocol_frozen.json does not exist:
#     04_calibrate.py calibrate (GPU), summarize, derive
#     up to 3 attempts: 04_calibrate.py apply-derived; 06_build_traces.py --stage pilot;
#       07_run.py --stage pilot --only-arms A_distributed --only-loads high (GPU);
#       08_analyze.py --stage pilot; 04_calibrate.py check; 04_calibrate.py apply-check
#     00_env.py; 06_build_traces.py --stage main; freeze_protocol.py
#   always: 07_run.py --stage main (GPU); 08_analyze.py --stage main; 09_plot.py --stage main
# Not part of it: 01/02 (downloads), 03 (data manifest), 10_posthoc.py,
# compress_raw_logs.py and check_no_secrets.py.
#
# Inputs: configs/study.yaml, data/manifest.jsonl, the raw dataset under data/raw/, the
#   model snapshot under models/, the project environment in .venv/ (uv sync), one GPU.
# Outputs: timestamped progress lines on stdout; logs/calibration_summary.out,
#   logs/derived_parameters.out and logs/pilot_checks.out (stdout of those subcommands);
#   and what the steps write: runs/pilot/, results/pilot/, traces/pilot/,
#   configs/study.yaml (rule-derived values), environment.json, traces/main/,
#   configs/protocol_frozen.json, runs/main/, results/main/ and figures/.
# Exit codes:
#   0      pipeline finished
#   4      apply-check gave up (unstable at every level of the "high" ladder, or dispatch
#          lag over its limit in the stability check), or the third attempt still stepped down
#   other  the status of the first failing step (set -e): 1 for a Python error or a refused
#          step (quality rule, tokenizer mismatch, config no longer matching the frozen
#          protocol), 2 from 07_run.py when a server session failed
# In the main matrix, a run over a dispatch-lag limit is marked protocol_violation by
# 07_run.py, which still exits 0, so the pipeline goes on to the tables and figures.
set -euo pipefail
# run from the repository root, wherever the script is called from
cd "$(dirname "${BASH_SOURCE[0]}")/.."
PY=".venv/bin/python"
say() { echo "[$(date '+%F %T')] $*"; }

# Calibration and the stability check run only until the protocol is frozen; after that a
# rerun goes straight to the main matrix, where 07_run.py skips completed runs.
if [[ ! -f configs/protocol_frozen.json ]]; then
  say "calibration (includes smoke checks)"
  $PY scripts/04_calibrate.py calibrate
  $PY scripts/04_calibrate.py summarize > logs/calibration_summary.out
  say "deriving workload parameters from the protocol rules"
  $PY scripts/04_calibrate.py derive > logs/derived_parameters.out
  # Stability check, at most 3 attempts. apply-check exits 3 after stepping "high" down one
  # level; the next attempt re-applies the derived values (apply-derived reads the new level
  # from results/pilot/applied_state.json), rebuilds the pilot traces and checks again.
  for attempt in 1 2 3; do
    $PY scripts/04_calibrate.py apply-derived
    $PY scripts/06_build_traces.py --stage pilot
    say "stability check (arm A, high load, both budgets), attempt $attempt"
    # from the second attempt on, archive the previous attempt's pilot runs so they run again
    extra=""; [[ $attempt -gt 1 ]] && extra="--archive-existing"
    $PY scripts/07_run.py --stage pilot --only-arms A_distributed --only-loads high $extra
    $PY scripts/08_analyze.py --stage pilot
    $PY scripts/04_calibrate.py check > logs/pilot_checks.out
    # keep apply-check's exit code without letting set -e stop the script
    set +e; $PY scripts/04_calibrate.py apply-check; rc=$?; set -e
    if [[ $rc -eq 0 ]]; then break; fi
    if [[ $rc -ne 3 ]]; then say "stability/dispatch rule cannot be satisfied (rc=$rc); stopping"; exit $rc; fi
  done
  # rc is 0 here, or 3 if the third attempt stepped down again
  [[ $rc -eq 0 ]] || { say "still unstable after stepping down; stopping"; exit 4; }
  # refresh environment.json right before the freeze, which records its SHA-256
  $PY scripts/00_env.py > /dev/null
  $PY scripts/06_build_traces.py --stage main
  $PY scripts/freeze_protocol.py
  say "protocol frozen"
fi

say "main matrix"
$PY scripts/07_run.py --stage main
say "tables and figures"
$PY scripts/08_analyze.py --stage main
$PY scripts/09_plot.py --stage main
say "pipeline finished"
