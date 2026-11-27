# results/

Tables computed from `runs/`. Nothing here is edited by hand. Delete the directory and
regenerate it with the commands below.

| Directory | Produced by | Provenance |
|---|---|---|
| `main/` | `scripts/08_analyze.py --stage main` | **predeclared** analysis (protocol.md §7) of the 36 main runs |
| `pilot/` | `scripts/04_calibrate.py` (`summarize`, `derive`, `check`) and `08_analyze.py --stage pilot` | calibration outcomes and the shortened stability check (protocol.md §6, §8) |
| `posthoc/` | `scripts/10_posthoc.py --stage main` | **post hoc** diagnostics, chosen after the results were seen; they explain, never replace, the predeclared outcomes |

## `main/`

| File | Content |
|---|---|
| `tables.md` | human-readable version of everything below |
| `run_inventory.csv` | every run directory with its status (completed / archived / violation) |
| `run_summary.csv` | one row per run: probe latency percentiles per phase, server queue/prefill, recovery (adjusted and raw), descriptive drain times, idle-gap shares, throughput, quality, deadlines, telemetry |
| `paired_effects.csv`, `aggregate_effects.csv` | per-block B−A and C−A differences and ratios, and their aggregate over seed blocks |
| `bootstrap_primary.json` | two-stage block bootstrap of the primary outcome |
| `budget_effects.csv`, `interaction_effects.csv` | 512 vs 2048 per arm, and how the budget changes the clustering effect |
| `recovery_windows.csv` | every recovery window of every run (both signals) |
| `probe_decomposition.csv` | server queue / first scheduled → first token / residual of probe TTFT |
| `idle_gap_effect.csv`, `idle_gap_effect_per_run.csv` | prefill speed by GPU idle time before dispatch |
| `output_lengths.csv` | output tokens and finish reasons |
| `invariants_verified.json` | the trace invariants re-checked on what was actually sent and served |
| `code_manifest_protocol_v*.json` | hashes of the code at each freeze |

## `pilot/`

The calibration outcomes are in `calibration_summary.json` (per budget: quality,
solo latency, capacity), `derived_parameters.json` (the rule outputs) and
`pilot_checks.json` (stability, dispatch fidelity, tolerance noise).
`applied_state.json` records what was written into `configs/study.yaml`.

For the two stability-check runs (arm A only) there are also per-run tables:
`run_summary.csv`, `run_inventory.csv`, `recovery_windows.csv`, the idle-gap tables,
`invariants_verified.json` and `tables.md`.

## `posthoc/`

`posthoc.md` (all tables with denominators), `probe_tail_decomposition.csv`,
`deadline_counts.csv`, `deadline_losses_paired.csv`, `output_identity.csv`,
`backlog_service_check.csv`, `recovery_windows_annotated.csv`,
`quiet_phase_window_noise.csv`, `quiet_phase_noise_rule10.csv`.

Interpretation of all of these is in `analysis.md`.
