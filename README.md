# vllm-length-latency

**Same input tokens, different tail latency: when long prompts arrive together in vLLM.**

A controlled replay experiment. The *same* requests, with the *same* total input
tokens and the *same* planned arrival timestamps, are sent to a vLLM server in three
orders that differ only in where the long prompts sit in time:

| Arm | Long background prompts are … |
|---|---|
| A distributed | spread evenly over the exposure phase |
| B clustered | back to back in one burst at the end of the exposure phase |
| C shuffled | in a seeded random order |

Fixed short "probe" requests, identical in every arm and sent at identical times,
measure what the rest of the traffic does to a short request.

Questions:

1. How much does clustering change the P95 time-to-first-token (TTFT) and end-to-end
   latency of short requests?
2. After long prompts stop arriving, how long until short requests are back to baseline?
3. How does `max_num_batched_tokens` (512 vs 2048, chunked prefill on) change this?

Results, uncertainty and limitations: [`analysis.md`](analysis.md). Blog drafts:
[`blog_en.md`](blog_en.md), [`blog_th.md`](blog_th.md). Pre-specified design:
[`protocol.md`](protocol.md). Prior work: [`related_work.md`](related_work.md).

## What was run

<!-- RESULTS-SUMMARY:BEGIN -->
On 2026-11-27, 36 runs (protocol v2, 4 h 24 min) were run on one RTX 3080 12 GB under
WSL2, with vLLM 0.34.0 and Qwen2.5-1.5B-Instruct (bf16). All runs completed: no failed
request, no truncated answer, dispatch lag ≤ 0.2 ms (one run 34 ms), and the
input-token invariants were verified in all 12 matched blocks.

| Load | Budget | P95 probe TTFT in exposure, A → B | B ÷ A (3 seed blocks) | Correct probe answers within 6 s, A → B (of 140) |
|---|---|---|---|---|
| high (71 % of capacity) | 512 | 1.4–1.7 s → 27.6–31.5 s | 16–22× (3/3 blocks) | 61–63 → 48–50 |
| high | 2048 | 1.1–1.5 s → 18.6–21.7 s | 13–19× (3/3) | 61–63 → 50–52 |
| low (35 %) | 512 | 1.2–1.5 s → 1.3–1.6 s | 0.82–1.12× | no change |
| low | 2048 | 0.9–1.3 s → 1.0–1.3 s | 0.81–1.21× | no change |

* **Mechanism:** the slow probes spent ≥ 95 % of their TTFT in vLLM's waiting queue.
  Their answers were byte-identical to the other arms; they only arrived late.
* **Recovery:** after the last long prompt, B's queue took 41–44 s (budget 512) or
  28–30 s (budget 2048) to drain. In A and C the queue was empty within 0.5 s.
* **Recovery metric caveat:** the predeclared confirmed-recovery metric is
  noise-limited on this hardware; see `analysis.md` §6.
* **Budget:** going from 512 to 2048 cut the clustered P95 by 31–33 %.

Details and uncertainty: [`analysis.md`](analysis.md). A plain-language Thai summary
with figure explanations: [`reports/summary_th.docx`](reports/summary_th.docx).
<!-- RESULTS-SUMMARY:END -->

## Repository layout

```
configs/study.yaml            single source of truth (model, server, workload, analysis)
configs/protocol_frozen.json  hash of the protocol the main run was executed under
protocol.md                   design, outcomes and decision rules, written before measuring
environment.json              the machine the results come from
data/manifest.jsonl           immutable data manifest (ids, hashes, token counts, groups, references)
data/raw/SOURCES.json         pinned sources and SHA-256 of every downloaded file
traces/<stage>/               trace manifests per (seed, load, arm) + index.json with hashes
runs/<stage>/<run_id>/        raw logs of one run (requests.jsonl, telemetry.jsonl.gz, meta.json, status.json)
runs/<stage>/_sessions/       vLLM server logs and effective configuration per server session
results/<stage>/              tables derived from the raw logs (predeclared analysis)
results/posthoc/              post hoc diagnostics (chosen after the results were seen; labelled)
figures/                      PNG + SVG + PDF (figures/posthoc/ = post hoc)
reports/                      plain-language Thai summary (summary_th.docx) and its build script
analysis.md, blog_en.md, blog_th.md   results write-up and blog drafts
src/lenlat/                   library (traces, client, telemetry, recovery, analysis, figures)
scripts/                      numbered entry points, in execution order
tests/                        unit tests + an end-to-end test against a fake server
logs/                         unattended-pipeline log and calibration summaries
```

## Documentation map

Every directory has its own README that describes its files and formats.

| Read this | For |
|---|---|
| [`protocol.md`](protocol.md) | the design, outcomes and decision rules fixed before measuring; calibration outcomes (§8); deviations (§7a) |
| [`analysis.md`](analysis.md) | results, uncertainty, mechanism, alternative explanations, limitations |
| [`related_work.md`](related_work.md), [`references.bib`](references.bib) | prior work and how this study relates to it |
| [`blog_en.md`](blog_en.md), [`blog_th.md`](blog_th.md), [`reports/`](reports/README.md) | write-ups for readers outside the project |
| [`src/lenlat/README.md`](src/lenlat/README.md) | the library: module map, data flow, conventions (clocks, units, misses, provenance) |
| [`scripts/README.md`](scripts/README.md) | every entry point in execution order: inputs, outputs, GPU use |
| [`tests/README.md`](tests/README.md) | what each test file protects and how to run them |
| [`configs/README.md`](configs/README.md) | `study.yaml` sections and the protocol freeze |
| [`data/README.md`](data/README.md) | the manifest fields and the pinned sources |
| [`traces/README.md`](traces/README.md) | the planned workloads and their invariants |
| [`runs/README.md`](runs/README.md) | raw log formats: request records, telemetry, run metadata, server sessions |
| [`results/README.md`](results/README.md) | every derived table and which script writes it |
| [`figures/README.md`](figures/README.md) | what each figure shows |
| [`logs/README.md`](logs/README.md) | which pipeline logs are kept |

All Python modules, scripts and tests have module docstrings, and every function has a
docstring. The one exception is the LongBench scoring code vendored verbatim in
`src/lenlat/evaluator.py`: it must stay byte-identical to upstream (a test checks
this), so it is documented in a comment block above it instead.

## Setup

Requirements: Linux, one NVIDIA GPU (results here: RTX 3080 12 GB under WSL2), `uv`,
`curl`, about 12 GB of disk. No sudo, Docker or global Python changes are needed.

```bash
uv sync                                   # isolated environment from uv.lock (vLLM, torch, …)
python3 scripts/01_fetch_sources.py       # LongBench raw files at pinned revisions -> data/raw/
python3 scripts/02_fetch_model.py         # model snapshot (checksum-verified) -> models/
uv run python scripts/00_env.py           # writes environment.json
uv run pytest                             # ~2 min; includes the fake-server end-to-end test
```

`data/raw/longbench_extracted/` and `models/` are not committed; the two fetch scripts
recreate them and verify hashes.

## Reproduce

Long jobs are meant to run inside tmux so they survive a dropped terminal:
`scripts/tmux_run.sh <name> <command …>` starts a window in session `lenlat`, appends
output to `logs/<name>.log` and writes the exit code to `logs/<name>.exit`.

```bash
# 1. data: token profile and (already committed, immutable) manifest
uv run python scripts/03_prepare_data.py profile
#    uv run python scripts/03_prepare_data.py manifest      # refuses to overwrite data/manifest.jsonl

# 2. calibration on calibration ids only (includes the smoke checks)
uv run python scripts/04_calibrate.py calibrate       # per token budget: quality, solo latency, capacity
uv run python scripts/04_calibrate.py summarize
uv run python scripts/04_calibrate.py derive          # protocol rules -> rates, probe period, deadline, output cap
uv run python scripts/04_calibrate.py apply-derived   # writes them into configs/study.yaml (refused after the freeze)
uv run python scripts/06_build_traces.py --stage pilot
uv run python scripts/07_run.py --stage pilot --only-arms A_distributed --only-loads high
uv run python scripts/08_analyze.py --stage pilot
uv run python scripts/04_calibrate.py check           # stability, dispatch fidelity, recovery tolerance
uv run python scripts/04_calibrate.py apply-check     # writes the tolerances, or steps "high" down (exit 3)

# 3. freeze, then the main matrix (3 arms x 2 budgets x 2 loads x 3 seed blocks = 36 runs)
uv run python scripts/06_build_traces.py --stage main
uv run python scripts/freeze_protocol.py
scripts/tmux_run.sh main uv run python scripts/07_run.py --stage main

# 4. tables and figures from the raw logs
uv run python scripts/08_analyze.py --stage main
uv run python scripts/09_plot.py --stage main
uv run python scripts/10_posthoc.py --stage main      # post hoc diagnostics -> results/posthoc, figures/posthoc
uv run --no-project --with python-docx python reports/build_summary_th.py   # Thai summary -> reports/summary_th.docx
```

`scripts/run_pipeline.sh` runs steps 2–4 unattended (it is what produced the results
here). The client keeps its event loop busy during a replay (`client.busy_poll: true`,
one CPU core at 100 %), so timer wake-ups on WSL2 cannot delay dispatch; see
`protocol.md` §7a, D2. Raw telemetry logs are stored gzip-compressed
(`scripts/compress_raw_logs.py`, hashes in `runs/COMPRESSION.json`); the readers accept
both forms.

Resume: re-run `scripts/07_run.py --stage main`. Completed runs are skipped; an
interrupted run is moved to `runs/main/_archive/` and repeated from its start. To
repeat one matched block after a harness fix (all three arms, never one):
`uv run python scripts/07_run.py --stage main --rerun-block <seed>,<budget>,<load>`.

`uv run python scripts/07_run.py --stage main --dry-run` prints the execution order.

## How the comparison is kept honest

* **Invariants are asserted, not assumed.** `lenlat.traces.check_block_invariants`
  checks, for every (seed, load) block, that the three arms have the same request
  multiset, the same input-token sum and histogram, the same planned timestamps, the
  same probes at the same times and the same pinned last long request. After the run,
  `results/main/invariants_verified.json` repeats the checks on what was actually sent
  and on the prompt-token counts the server reported.
* **Open loop.** Requests are fired by timers at their planned times. There is no
  semaphore. Every request logs `dispatch_lag`; runs above the predeclared lag limits
  are protocol violations.
* **Latency is measured from the planned send time** (schedule-relative), so client-side
  delay cannot hide. Request-relative numbers are reported next to it.
* **First token means first content.** A role-only or empty stream chunk is not a token.
* **Failures are deadline misses.** A request that errors or times out enters
  end-to-end percentiles as +∞. It is +∞ in TTFT percentiles too if no token had
  arrived. No retries.
* **Recovery is confirmed, not back-dated,** and a run that does not recover inside the
  horizon is right-censored, never set to zero or dropped.
* **Ground truth stays out of the prompt.** References are read only by the scorer
  (official LongBench QA-F1 + normalized exact match) after the run.
* **No text is edited.** Short and long prompts are natural-length dataset examples.

## Limitations

<!-- LIMITATIONS:BEGIN -->
* **One setup.** One consumer GPU (RTX 3080 12 GB under WSL2), one small model
  (Qwen2.5-1.5B-Instruct, bf16), one task (`hotpotqa_e`), one vLLM release (0.34.0)
  with its default FCFS scheduler and `long_prefill_token_threshold=0`. FlashInfer
  kernels were not available on this machine, so vLLM used its FLASH_ATTN backend.
  None of the numbers should be read as holding for other GPUs, models or workloads.
* **Natural lengths, not a per-token effect.** Short and long requests are different
  questions. The contrast is the temporal ordering of one fixed workload, not the
  causal effect of adding tokens to the same question.
* **Only input tokens are controlled.** Output lengths come from greedy decoding and
  can differ between arms (batching changes numerics); they are reported, not equalised.
* **Few independent blocks.** Three seed blocks per cell, and the 80 exposure probes
  per run replay 34 distinct questions. Uncertainty is shown as per-block values,
  ranges and a coarse block bootstrap; there are no p-values.
* **Loads are relative to this machine.** Low and high load are 35 % and 71 % of the
  measured backlog-drain rate of the slower configuration. Capacity was measured with
  a 32-token output cap; the cap rule then raised it to 64 for the main run (answers
  are short, so this barely changes the decode share, but it was not re-measured).
* **GPU power state.** The GPU drops its clocks after about 2 s without work, which
  makes the first prefill after an idle gap slower. Sparse phases (baseline,
  recovery) are affected; it is measured and reported, not removed.
* **Shortened pilot.** At the owner's request no full-length pilot was run; settings
  came from a short calibration and one shortened stability check (see protocol.md §6).
  The recovery tolerance therefore rests on a small noise sample.
* **Deviations D1 and D2.** In the first (v1) attempt, other work ran on the machine
  during two runs (D1), and one run breached the dispatch-lag rule because of
  event-loop wake-up latency on WSL2 (D2). The client was fixed, the protocol was
  re-frozen as v2, and the whole matrix was re-run. The v1 runs are archived and not
  used (protocol.md §7a).
* **Recovery metric.** The predeclared 1.10 tolerance turned out to lie inside the
  window-to-window noise of the probe-only phases on this GPU. A and C therefore show
  recovery times of 36–120 s (and one censored run) without any queueing. Read
  recovery from the queue-drain times and the predeclared robustness table; see
  analysis.md §6.
* **Threshold.** The clustering effect appeared only when the clustered burst exceeded
  capacity (high load). The boundary between the two tested loads was not measured.
<!-- LIMITATIONS:END -->

## Licences and sources

* Code in this repository: see `LICENSE` if present; otherwise all rights reserved by the author.
* LongBench code/config (MIT) and data: <https://github.com/THUDM/LongBench>,
  <https://huggingface.co/datasets/zai-org/LongBench>. The dataset card declares no
  licence field. Contexts and questions are downloaded by script and not
  redistributed here. `data/manifest.jsonl` keeps only hashes, token counts and the
  short reference answers that the scorer needs. The model's own answers are in the
  run logs. `src/lenlat/evaluator.py` vendors three functions from LongBench
  `metrics.py` (MIT). The fetched LongBench code files under
  `data/raw/longbench_github/` keep their MIT licence file.
* Model: `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0), downloaded by script.
