# logs/

Console output of the long jobs. `scripts/tmux_run.sh <name> <command …>` appends a
job's output to `logs/<name>.log` and its exit code to `logs/<name>.exit`.

| File | Content | In git |
|---|---|---|
| `pipeline.log` | the unattended `scripts/run_pipeline.sh` run: calibration, stability check, freeze, all main runs with their dispatch-lag line, analysis and plots. Older attempts (protocol v1) stay at the top; v2 starts at the line `=== 2026-11-27 17:40:36 start` | yes |
| `calibration_summary.out`, `derived_parameters.out`, `pilot_checks.out` | console summaries of `04_calibrate.py summarize`, `derive` and `check`. The JSON versions are in `results/pilot/` | yes |
| `vllm_serve_help_all.txt` | `vllm serve --help=all` of the installed vLLM 0.34.0, kept as a record of the flags that existed | yes |
| `*.exit`, `*.job.sh`, `fetch_*.log`, `uv_add.log` | job bookkeeping, download progress and package-install output | no (git-ignored) |

The repository path is redacted to `<REPO>` in the kept logs
(`scripts/check_no_secrets.py --redact`).
