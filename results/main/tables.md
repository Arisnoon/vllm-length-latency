# Result tables (main)

protocol hash `5981af065b7d83d01cf402f7b2cd3bb4ab5839bfd094b10f07006d79c47cefdc`

completed runs: 36; complete matched blocks: 12

## Per-run (probe latencies in seconds; schedule-relative)

| budget | load | seed | arm | probe_exposure_n | probe_exposure_n_miss | probe_exposure_ttft_sched_p95 | probe_exposure_ttft_sched_p50 | probe_exposure_e2e_sched_p95 | probe_baseline_ttft_sched_p50 | recovered | recovery_time_s | all_long_done_after_arrival_s | peak_waiting | n_failed |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | high | 101 | A_distributed | 80 | 0 | 1.691 | 0.519 | 1.835 | 0.530 | True | 48.000 | 1.486 | 2.000 | 0 |
| 512 | high | 101 | B_clustered | 80 | 0 | 27.611 | 0.383 | 27.642 | 0.512 | True | 72.000 | 37.230 | 30.000 | 0 |
| 512 | high | 101 | C_shuffled | 80 | 0 | 2.161 | 0.547 | 2.485 | 0.537 | True | 36.000 | 1.441 | 5.000 | 0 |
| 512 | high | 202 | A_distributed | 80 | 0 | 1.410 | 0.426 | 1.476 | 0.565 | True | 36.000 | 1.585 | 2.000 | 0 |
| 512 | high | 202 | B_clustered | 80 | 0 | 31.545 | 0.379 | 32.290 | 0.540 | True | 84.000 | 39.432 | 31.000 | 0 |
| 512 | high | 202 | C_shuffled | 80 | 0 | 1.979 | 0.548 | 2.053 | 0.500 | True | 120.000 | 1.637 | 3.000 | 0 |
| 512 | high | 303 | A_distributed | 80 | 0 | 1.458 | 0.425 | 1.573 | 0.471 | True | 72.000 | 1.633 | 2.000 | 0 |
| 512 | high | 303 | B_clustered | 80 | 0 | 31.211 | 0.372 | 31.380 | 0.473 | False | 120.000 | 39.378 | 31.000 | 0 |
| 512 | high | 303 | C_shuffled | 80 | 0 | 1.895 | 0.549 | 2.308 | 0.485 | True | 36.000 | 1.671 | 4.000 | 0 |
| 512 | low | 101 | A_distributed | 80 | 0 | 1.152 | 0.379 | 1.461 | 0.540 | True | 48.000 | 1.556 | 1.000 | 0 |
| 512 | low | 101 | B_clustered | 80 | 0 | 1.278 | 0.392 | 1.413 | 0.528 | True | 48.000 | 1.523 | 1.000 | 0 |
| 512 | low | 101 | C_shuffled | 80 | 0 | 1.721 | 0.377 | 1.917 | 0.528 | True | 36.000 | 1.548 | 1.000 | 0 |
| 512 | low | 202 | A_distributed | 80 | 0 | 1.421 | 0.374 | 1.426 | 0.539 | True | 36.000 | 1.552 | 1.000 | 0 |
| 512 | low | 202 | B_clustered | 80 | 0 | 1.584 | 0.391 | 1.602 | 0.535 | True | 36.000 | 1.272 | 1.000 | 0 |
| 512 | low | 202 | C_shuffled | 80 | 0 | 1.537 | 0.372 | 1.609 | 0.540 | True | 36.000 | 1.579 | 1.000 | 0 |
| 512 | low | 303 | A_distributed | 80 | 0 | 1.520 | 0.394 | 1.524 | 0.494 | True | 36.000 | 1.574 | 1.000 | 0 |
| 512 | low | 303 | B_clustered | 80 | 0 | 1.253 | 0.397 | 1.267 | 0.466 | True | 36.000 | 1.314 | 1.000 | 0 |
| 512 | low | 303 | C_shuffled | 80 | 0 | 1.329 | 0.402 | 1.355 | 0.492 | True | 36.000 | 1.307 | 1.000 | 0 |
| 2048 | high | 101 | A_distributed | 80 | 0 | 1.457 | 0.411 | 1.663 | 0.551 | True | 48.000 | 1.367 | 1.000 | 0 |
| 2048 | high | 101 | B_clustered | 80 | 0 | 18.563 | 0.362 | 18.678 | 0.536 | True | 60.000 | 25.486 | 23.000 | 0 |
| 2048 | high | 101 | C_shuffled | 80 | 0 | 1.701 | 0.412 | 2.281 | 0.488 | True | 48.000 | 1.323 | 3.000 | 0 |
| 2048 | high | 202 | A_distributed | 80 | 0 | 1.131 | 0.369 | 1.568 | 0.510 | True | 36.000 | 1.359 | 1.000 | 0 |
| 2048 | high | 202 | B_clustered | 80 | 0 | 21.747 | 0.346 | 22.940 | 0.516 | True | 72.000 | 27.800 | 24.000 | 0 |
| 2048 | high | 202 | C_shuffled | 80 | 0 | 1.587 | 0.380 | 1.999 | 0.508 | True | 96.000 | 1.425 | 2.000 | 0 |
| 2048 | high | 303 | A_distributed | 80 | 0 | 1.233 | 0.386 | 1.488 | 0.461 | False | 120.000 | 1.448 | 1.000 | 0 |
| 2048 | high | 303 | B_clustered | 80 | 0 | 21.294 | 0.348 | 22.055 | 0.490 | True | 96.000 | 28.293 | 24.000 | 0 |
| 2048 | high | 303 | C_shuffled | 80 | 0 | 1.505 | 0.395 | 1.973 | 0.495 | True | 72.000 | 1.581 | 3.000 | 0 |
| 2048 | low | 101 | A_distributed | 80 | 0 | 0.905 | 0.362 | 1.185 | 0.538 | True | 60.000 | 1.385 | 1.000 | 0 |
| 2048 | low | 101 | B_clustered | 80 | 0 | 1.098 | 0.374 | 1.235 | 0.534 | True | 48.000 | 1.382 | 1.000 | 0 |
| 2048 | low | 101 | C_shuffled | 80 | 0 | 1.578 | 0.364 | 1.732 | 0.531 | True | 36.000 | 1.386 | 1.000 | 0 |
| 2048 | low | 202 | A_distributed | 80 | 0 | 1.144 | 0.343 | 1.277 | 0.548 | True | 36.000 | 1.357 | 1.000 | 0 |
| 2048 | low | 202 | B_clustered | 80 | 0 | 1.291 | 0.363 | 1.463 | 0.526 | True | 36.000 | 1.156 | 1.000 | 0 |
| 2048 | low | 202 | C_shuffled | 80 | 0 | 1.324 | 0.347 | 1.378 | 0.538 | True | 36.000 | 1.334 | 1.000 | 0 |
| 2048 | low | 303 | A_distributed | 80 | 0 | 1.259 | 0.347 | 1.264 | 0.475 | True | 36.000 | 1.850 | 1.000 | 0 |
| 2048 | low | 303 | B_clustered | 80 | 0 | 1.023 | 0.372 | 1.027 | 0.482 | True | 36.000 | 1.189 | 1.000 | 0 |
| 2048 | low | 303 | C_shuffled | 80 | 0 | 1.162 | 0.368 | 1.168 | 0.488 | True | 36.000 | 1.181 | 1.000 | 0 |


## Primary outcome, per matched block: P95 schedule-relative probe TTFT in exposure

| contrast | budget | load | seed | base | treat | diff | ratio |
|---|---|---|---|---|---|---|---|
| B_clustered vs A_distributed | 512 | high | 101 | 1.691 | 27.611 | 25.920 | 16.329 |
| B_clustered vs A_distributed | 512 | high | 202 | 1.410 | 31.545 | 30.134 | 22.367 |
| B_clustered vs A_distributed | 512 | high | 303 | 1.458 | 31.211 | 29.753 | 21.411 |
| B_clustered vs A_distributed | 512 | low | 101 | 1.152 | 1.278 | 0.126 | 1.110 |
| B_clustered vs A_distributed | 512 | low | 202 | 1.421 | 1.584 | 0.163 | 1.115 |
| B_clustered vs A_distributed | 512 | low | 303 | 1.520 | 1.253 | -0.267 | 0.824 |
| B_clustered vs A_distributed | 2048 | high | 101 | 1.457 | 18.563 | 17.106 | 12.738 |
| B_clustered vs A_distributed | 2048 | high | 202 | 1.131 | 21.747 | 20.616 | 19.225 |
| B_clustered vs A_distributed | 2048 | high | 303 | 1.233 | 21.294 | 20.061 | 17.264 |
| B_clustered vs A_distributed | 2048 | low | 101 | 0.905 | 1.098 | 0.193 | 1.213 |
| B_clustered vs A_distributed | 2048 | low | 202 | 1.144 | 1.291 | 0.147 | 1.128 |
| B_clustered vs A_distributed | 2048 | low | 303 | 1.259 | 1.023 | -0.237 | 0.812 |
| C_shuffled vs A_distributed | 512 | high | 101 | 1.691 | 2.161 | 0.470 | 1.278 |
| C_shuffled vs A_distributed | 512 | high | 202 | 1.410 | 1.979 | 0.569 | 1.403 |
| C_shuffled vs A_distributed | 512 | high | 303 | 1.458 | 1.895 | 0.438 | 1.300 |
| C_shuffled vs A_distributed | 512 | low | 101 | 1.152 | 1.721 | 0.569 | 1.494 |
| C_shuffled vs A_distributed | 512 | low | 202 | 1.421 | 1.537 | 0.116 | 1.081 |
| C_shuffled vs A_distributed | 512 | low | 303 | 1.520 | 1.329 | -0.191 | 0.874 |
| C_shuffled vs A_distributed | 2048 | high | 101 | 1.457 | 1.701 | 0.243 | 1.167 |
| C_shuffled vs A_distributed | 2048 | high | 202 | 1.131 | 1.587 | 0.455 | 1.403 |
| C_shuffled vs A_distributed | 2048 | high | 303 | 1.233 | 1.505 | 0.271 | 1.220 |
| C_shuffled vs A_distributed | 2048 | low | 101 | 0.905 | 1.578 | 0.674 | 1.744 |
| C_shuffled vs A_distributed | 2048 | low | 202 | 1.144 | 1.324 | 0.180 | 1.157 |
| C_shuffled vs A_distributed | 2048 | low | 303 | 1.259 | 1.162 | -0.097 | 0.923 |


## Primary outcome, aggregated over seed blocks

| contrast | budget | load | n_blocks | base_mean | treat_mean | diff_mean | diff_min | diff_max | ratio_geomean | ratio_min | ratio_max | n_blocks_treat_worse |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B_clustered vs A_distributed | 512 | high | 3 | 1.520 | 30.122 | 28.603 | 25.920 | 30.134 | 19.849 | 16.329 | 22.367 | 3 |
| B_clustered vs A_distributed | 512 | low | 3 | 1.364 | 1.372 | 0.007 | -0.267 | 0.163 | 1.006 | 0.824 | 1.115 | 2 |
| B_clustered vs A_distributed | 2048 | high | 3 | 1.274 | 20.535 | 19.261 | 17.106 | 20.616 | 16.170 | 12.738 | 19.225 | 3 |
| B_clustered vs A_distributed | 2048 | low | 3 | 1.103 | 1.137 | 0.034 | -0.237 | 0.193 | 1.036 | 0.812 | 1.213 | 2 |
| C_shuffled vs A_distributed | 512 | high | 3 | 1.520 | 2.012 | 0.492 | 0.438 | 0.569 | 1.326 | 1.278 | 1.403 | 3 |
| C_shuffled vs A_distributed | 512 | low | 3 | 1.364 | 1.529 | 0.165 | -0.191 | 0.569 | 1.122 | 0.874 | 1.494 | 2 |
| C_shuffled vs A_distributed | 2048 | high | 3 | 1.274 | 1.597 | 0.323 | 0.243 | 0.455 | 1.259 | 1.167 | 1.403 | 3 |
| C_shuffled vs A_distributed | 2048 | low | 3 | 1.103 | 1.355 | 0.252 | -0.097 | 0.674 | 1.230 | 0.923 | 1.744 | 2 |


## Two-stage block bootstrap (seed blocks x probe dataset ids), primary outcome

| cell | n_blocks | n_boot | n_boot_nonfinite | ratio_ci95 | diff_ci95 | ratio_boot_median |
|---|---|---|---|---|---|---|
| b512_high_B_clustered_vs_A | 3 | 4000 | 0 | [15.937, 23.938] | [23.434, 32.524] | 19.888 |
| b512_high_C_shuffled_vs_A | 3 | 4000 | 0 | [1.208, 1.64] | [0.324, 0.948] | 1.396 |
| b512_low_B_clustered_vs_A | 3 | 4000 | 0 | [0.71, 1.528] | [-0.428, 0.486] | 1.027 |
| b512_low_C_shuffled_vs_A | 3 | 4000 | 0 | [0.852, 1.843] | [-0.212, 0.796] | 1.225 |
| b2048_high_B_clustered_vs_A | 3 | 4000 | 0 | [12.348, 19.352] | [15.7, 21.984] | 15.613 |
| b2048_high_C_shuffled_vs_A | 3 | 4000 | 0 | [1.095, 1.444] | [0.132, 0.541] | 1.257 |
| b2048_low_B_clustered_vs_A | 3 | 4000 | 0 | [0.721, 1.51] | [-0.368, 0.412] | 1.028 |
| b2048_low_C_shuffled_vs_A | 3 | 4000 | 0 | [0.848, 1.859] | [-0.182, 0.705] | 1.257 |


## Recovery (seconds after the scheduled arrival of the last long request)

| budget | load | seed | arm | baseline_median_ttft | recovered | recovery_time_s | recovery_onset_s | last_elevated_probe_s | last_queued_probe_s | recovered_raw | recovery_time_raw_s | terminal_long_done_after_arrival_s | all_long_done_after_arrival_s | queue_empty_after_arrival_s | n_long_unfinished_at_last_long_arrival | n_long_unfinished_at_exposure_end |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | high | 101 | A_distributed | 0.53 | True | 48.00 | 12.00 | 104.09 | 0.00 | True | 36.00 | 1.49 | 1.49 | 0.01 | 1 | 1 |
| 512 | high | 101 | B_clustered | 0.51 | True | 72.00 | 36.00 | 104.09 | 38.42 | True | 96.00 | 37.23 | 37.23 | 40.99 | 24 | 23 |
| 512 | high | 101 | C_shuffled | 0.54 | True | 36.00 | 0.00 | 116.11 | 0.00 | True | 36.00 | 1.44 | 1.44 | 0.49 | 1 | 1 |
| 512 | high | 202 | A_distributed | 0.57 | True | 36.00 | 0.00 | 116.14 | 0.00 | True | 36.00 | 1.59 | 1.59 | 0.05 | 1 | 1 |
| 512 | high | 202 | B_clustered | 0.53 | True | 84.00 | 48.00 | 116.14 | 40.84 | True | 84.00 | 39.43 | 39.43 | 43.56 | 24 | 24 |
| 512 | high | 202 | C_shuffled | 0.49 | True | 120.00 | 84.00 | 116.14 | 0.00 | True | 84.00 | 1.64 | 1.64 | 0.08 | 1 | 1 |
| 512 | high | 303 | A_distributed | 0.47 | True | 72.00 | 36.00 | 119.56 | 0.00 | True | 72.00 | 1.63 | 1.63 | 0.04 | 1 | 1 |
| 512 | high | 303 | B_clustered | 0.47 | False | 120.00 | n/a | 119.56 | 41.62 | False | 120.00 | 39.38 | 39.38 | 43.57 | 24 | 24 |
| 512 | high | 303 | C_shuffled | 0.48 | True | 36.00 | 0.00 | 119.56 | 1.29 | True | 36.00 | 1.67 | 1.67 | 0.03 | 1 | 1 |
| 512 | low | 101 | A_distributed | 0.54 | True | 48.00 | 12.00 | 106.19 | 0.00 | True | 36.00 | 1.56 | 1.56 | 0.09 | 1 | 0 |
| 512 | low | 101 | B_clustered | 0.53 | True | 48.00 | 12.00 | 87.39 | 0.00 | True | 36.00 | 1.52 | 1.52 | 0.09 | 1 | 0 |
| 512 | low | 101 | C_shuffled | 0.54 | True | 36.00 | 0.00 | 112.64 | 0.00 | True | 36.00 | 1.55 | 1.55 | 0.10 | 1 | 0 |
| 512 | low | 202 | A_distributed | 0.53 | True | 36.00 | 0.00 | 114.82 | 0.00 | True | 36.00 | 1.55 | 1.55 | 0.18 | 1 | 0 |
| 512 | low | 202 | B_clustered | 0.53 | True | 36.00 | 0.00 | 114.82 | 0.00 | True | 36.00 | 1.27 | 1.27 | 0.14 | 1 | 0 |
| 512 | low | 202 | C_shuffled | 0.54 | True | 36.00 | 0.00 | 118.23 | 0.00 | True | 36.00 | 1.58 | 1.58 | 0.20 | 1 | 0 |
| 512 | low | 303 | A_distributed | 0.47 | True | 36.00 | 0.00 | 117.66 | 0.00 | False | 120.00 | 1.57 | 1.57 | 0.25 | 1 | 0 |
| 512 | low | 303 | B_clustered | 0.47 | True | 36.00 | 0.00 | 103.33 | 0.00 | True | 36.00 | 1.31 | 1.31 | 0.23 | 1 | 0 |
| 512 | low | 303 | C_shuffled | 0.49 | True | 36.00 | 0.00 | 117.66 | 0.00 | True | 36.00 | 1.31 | 1.31 | 0.29 | 1 | 0 |
| 2048 | high | 101 | A_distributed | 0.57 | True | 48.00 | 12.00 | 104.09 | 0.00 | True | 36.00 | 1.37 | 1.37 | 0.49 | 1 | 1 |
| 2048 | high | 101 | B_clustered | 0.55 | True | 60.00 | 24.00 | 116.11 | 25.90 | True | 60.00 | 25.49 | 25.49 | 27.52 | 19 | 18 |
| 2048 | high | 101 | C_shuffled | 0.53 | True | 48.00 | 12.00 | 104.09 | 0.00 | True | 36.00 | 1.32 | 1.32 | 0.00 | 1 | 1 |
| 2048 | high | 202 | A_distributed | 0.51 | True | 36.00 | 0.00 | 118.74 | 0.00 | True | 36.00 | 1.36 | 1.36 | 0.11 | 1 | 1 |
| 2048 | high | 202 | B_clustered | 0.51 | True | 72.00 | 36.00 | 95.32 | 28.72 | True | 72.00 | 27.80 | 27.80 | 30.05 | 19 | 19 |
| 2048 | high | 202 | C_shuffled | 0.50 | True | 96.00 | 60.00 | 116.14 | 0.00 | True | 84.00 | 1.42 | 1.42 | 0.06 | 1 | 1 |
| 2048 | high | 303 | A_distributed | 0.45 | False | 120.00 | n/a | 119.56 | 0.00 | False | 120.00 | 1.45 | 1.45 | 0.04 | 1 | 1 |
| 2048 | high | 303 | B_clustered | 0.49 | True | 96.00 | 60.00 | 119.56 | 25.22 | True | 96.00 | 27.46 | 28.29 | 29.53 | 20 | 20 |
| 2048 | high | 303 | C_shuffled | 0.49 | True | 72.00 | 36.00 | 119.56 | 0.00 | True | 72.00 | 1.58 | 1.58 | 0.05 | 1 | 1 |
| 2048 | low | 101 | A_distributed | 0.54 | True | 60.00 | 24.00 | 106.19 | 0.00 | True | 36.00 | 1.38 | 1.38 | 0.09 | 1 | 0 |
| 2048 | low | 101 | B_clustered | 0.53 | True | 48.00 | 12.00 | 118.21 | 0.00 | True | 36.00 | 1.38 | 1.38 | 0.11 | 1 | 0 |
| 2048 | low | 101 | C_shuffled | 0.53 | True | 36.00 | 0.00 | 118.21 | 0.00 | True | 36.00 | 1.39 | 1.39 | 0.18 | 1 | 0 |
| 2048 | low | 202 | A_distributed | 0.55 | True | 36.00 | 0.00 | 118.23 | 0.00 | True | 36.00 | 1.36 | 1.36 | 0.14 | 1 | 0 |
| 2048 | low | 202 | B_clustered | 0.52 | True | 36.00 | 0.00 | 97.41 | 0.00 | True | 36.00 | 1.16 | 1.16 | 0.15 | 1 | 0 |
| 2048 | low | 202 | C_shuffled | 0.52 | True | 36.00 | 0.00 | 118.23 | 0.00 | True | 36.00 | 1.33 | 1.33 | 0.17 | 1 | 0 |
| 2048 | low | 303 | A_distributed | 0.48 | True | 36.00 | 0.00 | 103.33 | 0.00 | True | 36.00 | 1.85 | 1.85 | 0.27 | 1 | 0 |
| 2048 | low | 303 | B_clustered | 0.46 | True | 36.00 | 0.00 | 117.66 | 0.00 | True | 36.00 | 1.19 | 1.19 | 0.27 | 1 | 0 |
| 2048 | low | 303 | C_shuffled | 0.47 | True | 36.00 | 0.00 | 117.66 | 0.00 | True | 36.00 | 1.18 | 1.18 | 0.27 | 1 | 0 |


## Short-request prefill speed by idle time before dispatch (GPU power state nuisance factor)

| budget | idle_bin | n_requests | n_runs | prefill_tok_per_s_median_of_runs | min_run_median | max_run_median |
|---|---|---|---|---|---|---|
| 512 | busy (0) | 1398 | 18 | 12157 | 10788 | 12759 |
| 512 | (0, 0.5] | 978 | 18 | 15534 | 15194 | 15929 |
| 512 | (0.5, 1] | 723 | 18 | 15628 | 15180 | 16069 |
| 512 | (1, 1.5] | 339 | 18 | 15587 | 15317 | 16574 |
| 512 | (1.5, 2] | 422 | 18 | 14464 | 9995 | 15383 |
| 512 | (2, 3] | 651 | 18 | 8945 | 8536 | 9410 |
| 512 | (3, inf] | 223 | 18 | 8774 | 8247 | 9752 |
| 2048 | busy (0) | 1218 | 18 | 9899 | 8629 | 12413 |
| 2048 | (0, 0.5] | 1011 | 18 | 16650 | 16460 | 16960 |
| 2048 | (0.5, 1] | 812 | 18 | 16764 | 16435 | 16978 |
| 2048 | (1, 1.5] | 362 | 18 | 16700 | 16555 | 17360 |
| 2048 | (1.5, 2] | 435 | 18 | 16240 | 9802 | 16685 |
| 2048 | (2, 3] | 659 | 18 | 9251 | 8836 | 9518 |
| 2048 | (3, inf] | 237 | 18 | 8995 | 8378 | 9621 |


## Recovery robustness to the tolerance (descriptive only; length-adjusted signal)

| budget | load | seed | arm | recovered_tol110 | recovered_tol125 | recovered_tol150 | recovery_time_tol110_s | recovery_time_tol125_s | recovery_time_tol150_s |
|---|---|---|---|---|---|---|---|---|---|
| 512 | high | 101 | A_distributed | True | True | True | 48.0 | 36.0 | 36.0 |
| 512 | high | 101 | B_clustered | True | True | True | 72.0 | 72.0 | 72.0 |
| 512 | high | 101 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | high | 202 | A_distributed | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | high | 202 | B_clustered | True | True | True | 84.0 | 84.0 | 84.0 |
| 512 | high | 202 | C_shuffled | True | True | True | 120.0 | 36.0 | 36.0 |
| 512 | high | 303 | A_distributed | True | True | True | 72.0 | 36.0 | 36.0 |
| 512 | high | 303 | B_clustered | False | True | True | 120.0 | 84.0 | 84.0 |
| 512 | high | 303 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | low | 101 | A_distributed | True | True | True | 48.0 | 36.0 | 36.0 |
| 512 | low | 101 | B_clustered | True | True | True | 48.0 | 36.0 | 36.0 |
| 512 | low | 101 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | low | 202 | A_distributed | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | low | 202 | B_clustered | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | low | 202 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | low | 303 | A_distributed | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | low | 303 | B_clustered | True | True | True | 36.0 | 36.0 | 36.0 |
| 512 | low | 303 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | high | 101 | A_distributed | True | True | True | 48.0 | 36.0 | 36.0 |
| 2048 | high | 101 | B_clustered | True | True | True | 60.0 | 60.0 | 60.0 |
| 2048 | high | 101 | C_shuffled | True | True | True | 48.0 | 48.0 | 36.0 |
| 2048 | high | 202 | A_distributed | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | high | 202 | B_clustered | True | True | True | 72.0 | 72.0 | 72.0 |
| 2048 | high | 202 | C_shuffled | True | True | True | 96.0 | 36.0 | 36.0 |
| 2048 | high | 303 | A_distributed | False | True | True | 120.0 | 72.0 | 36.0 |
| 2048 | high | 303 | B_clustered | True | True | True | 96.0 | 60.0 | 60.0 |
| 2048 | high | 303 | C_shuffled | True | True | True | 72.0 | 36.0 | 36.0 |
| 2048 | low | 101 | A_distributed | True | True | True | 60.0 | 36.0 | 36.0 |
| 2048 | low | 101 | B_clustered | True | True | True | 48.0 | 36.0 | 36.0 |
| 2048 | low | 101 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | low | 202 | A_distributed | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | low | 202 | B_clustered | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | low | 202 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | low | 303 | A_distributed | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | low | 303 | B_clustered | True | True | True | 36.0 | 36.0 | 36.0 |
| 2048 | low | 303 | C_shuffled | True | True | True | 36.0 | 36.0 | 36.0 |


## Quality and deadlines (mean over seeds; deadline = 6.0 s schedule-relative E2E)

| budget | load | arm | em_all | f1_all | probe_em | probe_f1 | bg_short_em | bg_long_em | bg_long_f1 | completion | on_time | correct_on_time | correct_on_time_per_s | finish_length | out_tok_total |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | high | A_distributed | 0.353 | 0.470 | 0.443 | 0.515 | 0.309 | 0.272 | 0.406 | 1.000 | 1.000 | 0.353 | 0.319 | 0.000 | 2236.000 |
| 512 | high | B_clustered | 0.346 | 0.464 | 0.443 | 0.515 | 0.298 | 0.267 | 0.399 | 1.000 | 0.783 | 0.276 | 0.250 | 0.000 | 2243.000 |
| 512 | high | C_shuffled | 0.351 | 0.469 | 0.443 | 0.515 | 0.306 | 0.272 | 0.404 | 1.000 | 1.000 | 0.351 | 0.317 | 0.000 | 2243.667 |
| 512 | low | A_distributed | 0.383 | 0.485 | 0.443 | 0.515 | 0.304 | 0.242 | 0.390 | 1.000 | 1.000 | 0.383 | 0.210 | 0.000 | 1385.333 |
| 512 | low | B_clustered | 0.387 | 0.488 | 0.443 | 0.515 | 0.314 | 0.258 | 0.397 | 1.000 | 1.000 | 0.387 | 0.212 | 0.000 | 1377.333 |
| 512 | low | C_shuffled | 0.386 | 0.487 | 0.443 | 0.515 | 0.309 | 0.258 | 0.402 | 1.000 | 1.000 | 0.386 | 0.211 | 0.000 | 1385.333 |
| 2048 | high | A_distributed | 0.335 | 0.461 | 0.443 | 0.515 | 0.274 | 0.267 | 0.410 | 1.000 | 1.000 | 0.335 | 0.303 | 0.000 | 2241.667 |
| 2048 | high | B_clustered | 0.332 | 0.459 | 0.443 | 0.515 | 0.269 | 0.267 | 0.411 | 1.000 | 0.802 | 0.272 | 0.246 | 0.000 | 2239.000 |
| 2048 | high | C_shuffled | 0.335 | 0.461 | 0.443 | 0.515 | 0.272 | 0.272 | 0.417 | 1.000 | 0.997 | 0.335 | 0.303 | 0.000 | 2238.333 |
| 2048 | low | A_distributed | 0.377 | 0.482 | 0.443 | 0.515 | 0.284 | 0.242 | 0.387 | 1.000 | 1.000 | 0.377 | 0.206 | 0.000 | 1384.333 |
| 2048 | low | B_clustered | 0.380 | 0.484 | 0.443 | 0.515 | 0.279 | 0.288 | 0.425 | 1.000 | 1.000 | 0.380 | 0.208 | 0.000 | 1382.000 |
| 2048 | low | C_shuffled | 0.375 | 0.481 | 0.443 | 0.515 | 0.279 | 0.242 | 0.388 | 1.000 | 1.000 | 0.375 | 0.206 | 0.000 | 1383.000 |


## Server telemetry and throughput (mean over seeds unless noted)

| budget | load | arm | peak_waiting | peak_running | peak_kv_usage | preemptions | server_queue_mean_s | server_prefill_mean_s | input_tok_s | output_tok_s | req_s | gpu_temp_max | lag_max_ms |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | high | A_distributed | 2.000 | 3.000 | 0.170 | 0.000 | 0.163 | 0.552 | 5678.441 | 5.334 | 0.907 | 83.000 | 0.144 |
| 512 | high | B_clustered | 30.667 | 3.000 | 0.233 | 0.000 | 1.854 | 0.458 | 5678.844 | 5.351 | 0.907 | 83.000 | 0.133 |
| 512 | high | C_shuffled | 4.000 | 3.667 | 0.198 | 0.000 | 0.319 | 0.561 | 5679.079 | 5.353 | 0.907 | 83.000 | 0.201 |
| 512 | low | A_distributed | 1.000 | 2.333 | 0.148 | 0.000 | 0.062 | 0.489 | 3087.359 | 3.305 | 0.549 | 79.000 | 0.096 |
| 512 | low | B_clustered | 1.000 | 2.000 | 0.139 | 0.000 | 0.063 | 0.487 | 3087.567 | 3.286 | 0.549 | 81.000 | 0.149 |
| 512 | low | C_shuffled | 1.000 | 2.000 | 0.134 | 0.000 | 0.077 | 0.492 | 3087.684 | 3.305 | 0.549 | 78.000 | 0.104 |
| 2048 | high | A_distributed | 1.000 | 3.667 | 0.183 | 0.000 | 0.045 | 0.536 | 5678.468 | 5.348 | 0.907 | 83.000 | 0.126 |
| 2048 | high | B_clustered | 23.667 | 4.667 | 0.399 | 0.000 | 1.541 | 0.480 | 5679.604 | 5.343 | 0.907 | 83.000 | 0.152 |
| 2048 | high | C_shuffled | 2.667 | 5.000 | 0.299 | 0.000 | 0.096 | 0.557 | 5678.896 | 5.340 | 0.907 | 83.000 | 33.889 |
| 2048 | low | A_distributed | 1.000 | 2.000 | 0.143 | 0.000 | 0.022 | 0.465 | 3087.426 | 3.303 | 0.549 | 78.000 | 0.124 |
| 2048 | low | B_clustered | 1.000 | 2.333 | 0.147 | 0.000 | 0.023 | 0.470 | 3087.562 | 3.297 | 0.549 | 81.000 | 0.096 |
| 2048 | low | C_shuffled | 1.000 | 2.667 | 0.170 | 0.000 | 0.033 | 0.472 | 3088.004 | 3.300 | 0.549 | 79.000 | 0.199 |


## Where probe TTFT goes during exposure (seconds; server-reported queue and prefill, mean over seeds of per-run percentiles)

| budget | load | arm | probe_exposure_ttft_req_p50 | probe_exposure_server_queue_p50 | probe_exposure_server_prefill_p50 | probe_exposure_frontend_residual_p50 | probe_exposure_ttft_req_p95 | probe_exposure_server_queue_p95 | probe_exposure_server_prefill_p95 | probe_exposure_frontend_residual_p95 | probe_exposure_idle_gap_median_s | probe_exposure_frac_idle_gt_2s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | high | A_distributed | 0.457 | 0.027 | 0.367 | 0.022 | 1.520 | 0.978 | 0.557 | 0.056 | 0.000 | 0.000 |
| 512 | high | B_clustered | 0.378 | 0.000 | 0.351 | 0.019 | 30.122 | 29.588 | 0.563 | 0.053 | 0.052 | 0.000 |
| 512 | high | C_shuffled | 0.548 | 0.134 | 0.369 | 0.024 | 2.012 | 1.474 | 0.583 | 0.059 | 0.000 | 0.000 |
| 512 | low | A_distributed | 0.382 | 0.000 | 0.355 | 0.018 | 1.364 | 0.802 | 0.581 | 0.057 | 0.542 | 0.075 |
| 512 | low | B_clustered | 0.393 | 0.000 | 0.364 | 0.018 | 1.372 | 0.864 | 0.578 | 0.052 | 0.492 | 0.075 |
| 512 | low | C_shuffled | 0.384 | 0.000 | 0.356 | 0.018 | 1.529 | 1.049 | 0.581 | 0.061 | 0.458 | 0.071 |
| 2048 | high | A_distributed | 0.389 | 0.000 | 0.354 | 0.023 | 1.274 | 0.581 | 0.711 | 0.151 | 0.003 | 0.000 |
| 2048 | high | B_clustered | 0.352 | 0.000 | 0.332 | 0.019 | 20.535 | 19.705 | 0.757 | 0.149 | 0.070 | 0.000 |
| 2048 | high | C_shuffled | 0.396 | 0.000 | 0.360 | 0.025 | 1.597 | 0.843 | 0.792 | 0.145 | 0.000 | 0.000 |
| 2048 | low | A_distributed | 0.351 | 0.000 | 0.330 | 0.018 | 1.103 | 0.433 | 0.630 | 0.151 | 0.561 | 0.075 |
| 2048 | low | B_clustered | 0.370 | 0.000 | 0.342 | 0.018 | 1.137 | 0.490 | 0.615 | 0.149 | 0.559 | 0.083 |
| 2048 | low | C_shuffled | 0.360 | 0.000 | 0.330 | 0.018 | 1.355 | 0.671 | 0.609 | 0.158 | 0.520 | 0.075 |


## Does the token budget change the clustering effect? (primary outcome, per seed block)

| load | seed | base_b512 | treat_b512 | ratio_b512 | diff_b512 | base_b2048 | treat_b2048 | ratio_b2048 | diff_b2048 | ratio_b512_over_ratio_b2048 | diff_b512_minus_diff_b2048 | contrast |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| high | 101 | 1.691 | 27.611 | 16.329 | 25.920 | 1.457 | 18.563 | 12.738 | 17.106 | 1.282 | 8.815 | B_clustered vs A_distributed |
| high | 202 | 1.410 | 31.545 | 22.367 | 30.134 | 1.131 | 21.747 | 19.225 | 20.616 | 1.163 | 9.518 | B_clustered vs A_distributed |
| high | 303 | 1.458 | 31.211 | 21.411 | 29.753 | 1.233 | 21.294 | 17.264 | 20.061 | 1.240 | 9.692 | B_clustered vs A_distributed |
| low | 101 | 1.152 | 1.278 | 1.110 | 0.126 | 0.905 | 1.098 | 1.213 | 0.193 | 0.915 | -0.067 | B_clustered vs A_distributed |
| low | 202 | 1.421 | 1.584 | 1.115 | 0.163 | 1.144 | 1.291 | 1.128 | 0.147 | 0.988 | 0.016 | B_clustered vs A_distributed |
| low | 303 | 1.520 | 1.253 | 0.824 | -0.267 | 1.259 | 1.023 | 0.812 | -0.237 | 1.015 | -0.031 | B_clustered vs A_distributed |
| high | 101 | 1.691 | 2.161 | 1.278 | 0.470 | 1.457 | 1.701 | 1.167 | 0.243 | 1.095 | 0.227 | C_shuffled vs A_distributed |
| high | 202 | 1.410 | 1.979 | 1.403 | 0.569 | 1.131 | 1.587 | 1.403 | 0.455 | 1.000 | 0.113 | C_shuffled vs A_distributed |
| high | 303 | 1.458 | 1.895 | 1.300 | 0.438 | 1.233 | 1.505 | 1.220 | 0.271 | 1.066 | 0.166 | C_shuffled vs A_distributed |
| low | 101 | 1.152 | 1.721 | 1.494 | 0.569 | 0.905 | 1.578 | 1.744 | 0.674 | 0.857 | -0.104 | C_shuffled vs A_distributed |
| low | 202 | 1.421 | 1.537 | 1.081 | 0.116 | 1.144 | 1.324 | 1.157 | 0.180 | 0.934 | -0.065 | C_shuffled vs A_distributed |
| low | 303 | 1.520 | 1.329 | 0.874 | -0.191 | 1.259 | 1.162 | 0.923 | -0.097 | 0.948 | -0.094 | C_shuffled vs A_distributed |


## Observed output lengths and finish reasons (summed / max over seeds)

| budget | load | arm | role | group | n | out_tok_mean | out_tok_p95 | out_tok_max | finish_stop | finish_length | finish_other |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 512 | high | A_distributed | background | long | 180 | 8.2 | 30.3 | 42.0 | 180 | 0 | 0 |
| 512 | high | A_distributed | background | short | 540 | 4.6 | 12.0 | 18.0 | 540 | 0 | 0 |
| 512 | high | A_distributed | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 512 | high | B_clustered | background | long | 180 | 8.3 | 30.3 | 42.0 | 180 | 0 | 0 |
| 512 | high | B_clustered | background | short | 540 | 4.6 | 12.0 | 18.0 | 540 | 0 | 0 |
| 512 | high | B_clustered | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 512 | high | C_shuffled | background | long | 180 | 8.3 | 30.3 | 42.0 | 180 | 0 | 0 |
| 512 | high | C_shuffled | background | short | 540 | 4.6 | 12.0 | 18.0 | 540 | 0 | 0 |
| 512 | high | C_shuffled | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 512 | low | A_distributed | background | long | 66 | 7.2 | 20.9 | 42.0 | 66 | 0 | 0 |
| 512 | low | A_distributed | background | short | 204 | 4.6 | 10.6 | 18.0 | 204 | 0 | 0 |
| 512 | low | A_distributed | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 512 | low | B_clustered | background | long | 66 | 6.8 | 19.9 | 42.0 | 66 | 0 | 0 |
| 512 | low | B_clustered | background | short | 204 | 4.6 | 10.6 | 18.0 | 204 | 0 | 0 |
| 512 | low | B_clustered | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 512 | low | C_shuffled | background | long | 66 | 7.2 | 19.9 | 42.0 | 66 | 0 | 0 |
| 512 | low | C_shuffled | background | short | 204 | 4.6 | 10.6 | 18.0 | 204 | 0 | 0 |
| 512 | low | C_shuffled | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 2048 | high | A_distributed | background | long | 180 | 8.3 | 30.3 | 42.0 | 180 | 0 | 0 |
| 2048 | high | A_distributed | background | short | 540 | 4.6 | 12.0 | 18.0 | 540 | 0 | 0 |
| 2048 | high | A_distributed | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 2048 | high | B_clustered | background | long | 180 | 8.2 | 30.3 | 42.0 | 180 | 0 | 0 |
| 2048 | high | B_clustered | background | short | 540 | 4.6 | 12.0 | 18.0 | 540 | 0 | 0 |
| 2048 | high | B_clustered | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 2048 | high | C_shuffled | background | long | 180 | 8.2 | 30.3 | 42.0 | 180 | 0 | 0 |
| 2048 | high | C_shuffled | background | short | 540 | 4.6 | 12.0 | 18.0 | 540 | 0 | 0 |
| 2048 | high | C_shuffled | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 2048 | low | A_distributed | background | long | 66 | 7.2 | 19.9 | 42.0 | 66 | 0 | 0 |
| 2048 | low | A_distributed | background | short | 204 | 4.6 | 10.6 | 18.0 | 204 | 0 | 0 |
| 2048 | low | A_distributed | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 2048 | low | B_clustered | background | long | 66 | 7.0 | 19.7 | 42.0 | 66 | 0 | 0 |
| 2048 | low | B_clustered | background | short | 204 | 4.6 | 10.6 | 18.0 | 204 | 0 | 0 |
| 2048 | low | B_clustered | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |
| 2048 | low | C_shuffled | background | long | 66 | 7.1 | 19.9 | 42.0 | 66 | 0 | 0 |
| 2048 | low | C_shuffled | background | short | 204 | 4.6 | 10.6 | 18.0 | 204 | 0 | 0 |
| 2048 | low | C_shuffled | probe | short | 420 | 6.5 | 26.0 | 38.0 | 420 | 0 | 0 |

