# Post hoc diagnostics (main)

> **POST HOC.** Everything in this file was chosen after the main results had been seen. It checks or explains the predeclared outcomes in `results/main/tables.md`; it never replaces them. Integers are counts with their denominators; percentages are computed from the integers.

## 1. The P95 probe itself: where its time goes (exposure, high load)

One row per run. `p95_*` = the probe that is the nearest-rank P95 of the 80 exposure probes; `tail_*` = the probes at or above it (5 of 80). queue = first scheduling − engine arrival; sched→first token = vLLM's per-request 'prefill time' (includes sharing steps with other requests' chunks; not pure GPU compute); residual = client TTFT − both (HTTP, template, tokenization, IPC, streaming).

| budget | seed | arm | p95_ttft_sched_s | p95_probe_queue_s | p95_probe_sched_to_first_token_s | p95_probe_residual_s | tail_queue_share_min | tail_queue_share_median | exposure_residual_median_ms | exposure_residual_max_ms |
|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 101 | A_distributed | 1.691 | 1.035 | 0.636 | 0.020 | 0.612 | 0.660 | 22.771 | 65.609 |
| 512 | 101 | B_clustered | 27.611 | 27.031 | 0.510 | 0.071 | 0.979 | 0.981 | 17.834 | 70.585 |
| 512 | 101 | C_shuffled | 2.161 | 1.508 | 0.590 | 0.062 | 0.698 | 0.836 | 21.790 | 72.691 |
| 512 | 202 | A_distributed | 1.410 | 0.842 | 0.532 | 0.037 | 0.528 | 0.626 | 19.448 | 66.434 |
| 512 | 202 | B_clustered | 31.545 | 30.879 | 0.619 | 0.047 | 0.979 | 0.985 | 19.153 | 59.797 |
| 512 | 202 | C_shuffled | 1.979 | 1.510 | 0.419 | 0.049 | 0.681 | 0.748 | 25.403 | 83.615 |
| 512 | 303 | A_distributed | 1.458 | 0.881 | 0.528 | 0.049 | 0.605 | 0.661 | 24.001 | 76.382 |
| 512 | 303 | B_clustered | 31.211 | 30.651 | 0.516 | 0.044 | 0.981 | 0.982 | 18.887 | 67.272 |
| 512 | 303 | C_shuffled | 1.895 | 1.309 | 0.538 | 0.049 | 0.690 | 0.814 | 26.104 | 65.965 |
| 2048 | 101 | A_distributed | 1.457 | 0.542 | 0.778 | 0.138 | 0.372 | 0.431 | 28.577 | 177.180 |
| 2048 | 101 | B_clustered | 18.563 | 17.601 | 0.804 | 0.158 | 0.948 | 0.962 | 18.646 | 174.891 |
| 2048 | 101 | C_shuffled | 1.701 | 1.055 | 0.622 | 0.023 | 0.542 | 0.620 | 20.763 | 217.875 |
| 2048 | 202 | A_distributed | 1.131 | 0.376 | 0.646 | 0.110 | 0.265 | 0.386 | 20.382 | 208.395 |
| 2048 | 202 | B_clustered | 21.747 | 20.837 | 0.823 | 0.087 | 0.958 | 0.965 | 19.187 | 211.543 |
| 2048 | 202 | C_shuffled | 1.587 | 0.703 | 0.791 | 0.092 | 0.425 | 0.511 | 21.828 | 186.832 |
| 2048 | 303 | A_distributed | 1.233 | 0.550 | 0.652 | 0.031 | 0.275 | 0.426 | 21.226 | 220.948 |
| 2048 | 303 | B_clustered | 21.294 | 20.532 | 0.636 | 0.126 | 0.959 | 0.966 | 18.281 | 159.664 |
| 2048 | 303 | C_shuffled | 1.505 | 0.645 | 0.767 | 0.093 | 0.428 | 0.464 | 33.580 | 206.918 |


## 2. Correct answers delivered within the deadline (probes, integer counts)

Denominator: all 140 probes of a run (20 baseline + 80 exposure + 40 recovery). Deadline 6 s, schedule-relative end-to-end. `lost` = A's correct-on-time count minus the treatment's; `lost_pp` = lost / n_probe; `lost_relative` = lost / A's count.

| load | budget | contrast | seed | n_probe | A_correct_on_time | treat_correct_on_time | lost | lost_pp | lost_relative | treat_late | treat_late_exposure | treat_late_recovery | treat_late_and_correct |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| high | 512 | B_clustered vs A_distributed | 101 | 140 | 63 | 50 | 13 | 9.286 | 0.206 | 29 | 17 | 12 | 13 |
| high | 512 | B_clustered vs A_distributed | 202 | 140 | 61 | 48 | 13 | 9.286 | 0.213 | 30 | 18 | 12 | 13 |
| high | 512 | B_clustered vs A_distributed | 303 | 140 | 62 | 50 | 12 | 8.571 | 0.194 | 30 | 18 | 12 | 12 |
| high | 512 | C_shuffled vs A_distributed | 101 | 140 | 63 | 63 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| high | 512 | C_shuffled vs A_distributed | 202 | 140 | 61 | 61 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| high | 512 | C_shuffled vs A_distributed | 303 | 140 | 62 | 62 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| high | 2048 | B_clustered vs A_distributed | 101 | 140 | 63 | 52 | 11 | 7.857 | 0.175 | 24 | 17 | 7 | 11 |
| high | 2048 | B_clustered vs A_distributed | 202 | 140 | 61 | 50 | 11 | 7.857 | 0.180 | 24 | 16 | 8 | 11 |
| high | 2048 | B_clustered vs A_distributed | 303 | 140 | 62 | 52 | 10 | 7.143 | 0.161 | 25 | 17 | 8 | 10 |
| high | 2048 | C_shuffled vs A_distributed | 101 | 140 | 63 | 63 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| high | 2048 | C_shuffled vs A_distributed | 202 | 140 | 61 | 61 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| high | 2048 | C_shuffled vs A_distributed | 303 | 140 | 62 | 62 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 512 | B_clustered vs A_distributed | 101 | 140 | 63 | 63 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 512 | B_clustered vs A_distributed | 202 | 140 | 61 | 61 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 512 | B_clustered vs A_distributed | 303 | 140 | 62 | 62 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 512 | C_shuffled vs A_distributed | 101 | 140 | 63 | 63 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 512 | C_shuffled vs A_distributed | 202 | 140 | 61 | 61 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 512 | C_shuffled vs A_distributed | 303 | 140 | 62 | 62 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 2048 | B_clustered vs A_distributed | 101 | 140 | 63 | 63 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 2048 | B_clustered vs A_distributed | 202 | 140 | 61 | 61 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 2048 | B_clustered vs A_distributed | 303 | 140 | 62 | 62 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 2048 | C_shuffled vs A_distributed | 101 | 140 | 63 | 63 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 2048 | C_shuffled vs A_distributed | 202 | 140 | 61 | 61 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |
| low | 2048 | C_shuffled vs A_distributed | 303 | 140 | 62 | 62 | 0 | 0.000 | 0.000 | 0 | 0 | 0 | 0 |


## 3. Do the arms produce the same answers? (same occurrence id = same prompt, same planned time)

| role | group | blocks | n_per_block | max_differ_AB | max_differ_AC | max_differ_BC | total_differ_AB | total_n |
|---|---|---|---|---|---|---|---|---|
| background | long | 12 | 22 | 3 | 2 | 3 | 12 | 492 |
| background | short | 12 | 68 | 4 | 3 | 4 | 14 | 1488 |
| probe | short | 12 | 140 | 0 | 0 | 0 | 0 | 1680 |


## 4. Backlog check (request-level; see caveat in figP1)

Service rate = slope of request-level completed input tokens while the backlog exceeded 35,000 tokens. Predicted drain = backlog at the last long arrival / (service rate − probe arrival rate afterwards). Observed columns are the predeclared descriptive times.

| budget | seed | arm | peak_backlog_tokens | backlog_at_last_long_arrival | busy_duration_s | service_rate_tok_s | calibrated_capacity_tok_s | service_over_capacity | predicted_drain_after_last_long_s | all_long_done_after_arrival_s | queue_empty_after_arrival_s | last_queued_probe_s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | 101 | A_distributed | 28501.000 | 5118.283 | 0.000 |  | 12270.155 |  |  | 1.486 | 0.008 | 0.000 |
| 512 | 202 | A_distributed | 28036.000 | 980.519 | 0.000 |  | 12270.155 |  |  | 1.585 | 0.052 | 0.000 |
| 512 | 303 | A_distributed | 27539.000 | 7395.908 | 0.000 |  | 12270.155 |  |  | 1.633 | 0.044 | 0.000 |
| 512 | 101 | B_clustered | 411194.000 | 399963.283 | 93.750 | 11089.995 | 12270.155 | 0.904 | 41.750 | 37.230 | 40.987 | 38.424 |
| 512 | 202 | B_clustered | 426763.000 | 410834.519 | 97.500 | 10896.123 | 12270.155 | 0.888 | 43.803 | 39.432 | 43.559 | 40.843 |
| 512 | 303 | B_clustered | 421185.000 | 406672.224 | 96.000 | 10862.573 | 12270.155 | 0.885 | 43.614 | 39.378 | 43.572 | 41.618 |
| 512 | 101 | C_shuffled | 57107.000 | 5118.283 | 3.250 |  | 12270.155 |  |  | 1.441 | 0.488 | 0.000 |
| 512 | 202 | C_shuffled | 43901.000 | 980.519 | 0.000 |  | 12270.155 |  |  | 1.637 | 0.081 | 0.000 |
| 512 | 303 | C_shuffled | 46987.000 | 7395.908 | 0.750 |  | 12270.155 |  |  | 1.671 | 0.031 | 1.287 |
| 2048 | 101 | A_distributed | 28501.000 | 5118.283 | 0.000 |  | 13719.187 |  |  | 1.367 | 0.491 | 0.000 |
| 2048 | 202 | A_distributed | 28036.000 | 980.519 | 0.000 |  | 13719.187 |  |  | 1.359 | 0.110 | 0.000 |
| 2048 | 303 | A_distributed | 27539.000 | 7395.908 | 0.000 |  | 13719.187 |  |  | 1.448 | 0.041 | 0.000 |
| 2048 | 101 | B_clustered | 323056.000 | 311825.283 | 79.500 | 12436.000 | 13719.187 | 0.906 | 28.540 | 25.486 | 27.519 | 25.899 |
| 2048 | 202 | B_clustered | 336816.000 | 320887.519 | 81.750 | 12308.012 | 13719.187 | 0.897 | 29.736 | 27.800 | 30.049 | 28.716 |
| 2048 | 303 | B_clustered | 332124.000 | 318455.224 | 81.500 | 12328.160 | 13719.187 | 0.899 | 29.514 | 28.293 | 29.532 | 25.223 |
| 2048 | 101 | C_shuffled | 46868.000 | 5118.283 | 0.000 |  | 13719.187 |  |  | 1.323 | 0.001 | 0.000 |
| 2048 | 202 | C_shuffled | 35803.000 | 980.519 | 0.500 |  | 13719.187 |  |  | 1.425 | 0.063 | 0.000 |
| 2048 | 303 | C_shuffled | 41816.000 | 7395.908 | 0.250 |  | 13719.187 |  |  | 1.581 | 0.046 | 0.000 |


## 5. Recovery windows above the threshold, with and without a queued probe

Counts of 12 s windows (10 per run) whose length-adjusted median exceeds the predeclared threshold, split by whether any probe in the window waited > 50 ms in the server queue.

| load | budget | arm | windows | above_threshold | above_with_queued_probe | above_without_queued_probe |
|---|---|---|---|---|---|---|
| high | 512 | A_distributed | 30 | 5 | 0 | 5 |
| high | 512 | B_clustered | 30 | 14 | 11 | 3 |
| high | 512 | C_shuffled | 30 | 5 | 0 | 5 |
| high | 2048 | A_distributed | 30 | 6 | 0 | 6 |
| high | 2048 | B_clustered | 30 | 8 | 7 | 1 |
| high | 2048 | C_shuffled | 30 | 6 | 0 | 6 |
| low | 512 | A_distributed | 30 | 3 | 0 | 3 |
| low | 512 | B_clustered | 30 | 4 | 0 | 4 |
| low | 512 | C_shuffled | 30 | 3 | 0 | 3 |
| low | 2048 | A_distributed | 30 | 3 | 0 | 3 |
| low | 2048 | B_clustered | 30 | 5 | 0 | 5 |
| low | 2048 | C_shuffled | 30 | 6 | 0 | 6 |


Windows with no queued probe, by the share of their probes sent after > 2 s of idleness (GPU clock-down):

| idle_share_bin | n_windows | n_above | share_above |
|---|---|---|---|
| <=50% | 80 | 1 | 0.013 |
| 51-75% | 217 | 37 | 0.171 |
| >75% | 41 | 12 | 0.293 |


## 6. Was the 1.10 tolerance inside the noise? (rule 10 applied to the main runs' quiet phases)

Rule 10 set the tolerance from 6 windows of the shortened stability check (robust spread 0.024 → 1.10). The same formula on the probe-only parts of the main runs:

| subset | n_windows | robust_rel_spread | rule_value | share_windows_above_1.10 | share_windows_above_1.25 | max_rel |
|---|---|---|---|---|---|---|
| all 36 runs | 324 | 0.056 | 1.200 | 0.093 | 0.000 | 1.207 |
| arm A runs only | 108 | 0.057 | 1.200 | 0.083 | 0.000 | 1.206 |
| low load | 162 | 0.057 | 1.200 | 0.099 | 0.000 | 1.207 |
| high load | 162 | 0.054 | 1.200 | 0.086 | 0.000 | 1.206 |


This does not change the primary recovery outcome (reported at the predeclared tolerance). It is the reason the predeclared robustness table (1.10 / 1.25 / 1.50) matters when reading it.


Figures: figures/posthoc/figP1_backlog_high_load.png, figures/posthoc/figP1_backlog_high_load.svg, figures/posthoc/figP1_backlog_high_load.pdf
