# Protocol

Study: **Same input tokens, different tail latency — when long prompts arrive together in vLLM**

This file is the pre-specified protocol. Sections 1–7 (design, outcomes, decision
rules) were written **before any GPU measurement existed** (2026-11-27, while the
model was still downloading). Section 8 records the calibration outcomes that the rules
in section 6 turn into concrete numbers. The machine-readable twin is
`configs/study.yaml`; its content hash is stored in `configs/protocol_frozen.json`
by `scripts/freeze_protocol.py`, and `scripts/07_run.py` refuses to run the main
stage if the config no longer matches that hash.

## 1. Research questions

1. With identical requests, identical total input tokens and identical planned arrival
   timestamps, how much does **temporal clustering of long prompts** change the P95
   TTFT and end-to-end latency of short requests, compared with spreading the same
   long prompts out?
2. After long prompts stop arriving, **how long** until short-request latency is back
   at its baseline?
3. How does `max_num_batched_tokens` (vLLM V1, chunked prefill on) change this trade-off?

"Length" always means the natural **input** length of real dataset examples. The
treatment is the *temporal ordering* of a fixed workload. This is not an estimate of
the causal effect of adding tokens to one fixed question.

## 2. Fixed factors (never vary between arms)

| Factor | Value |
|---|---|
| Hardware | the one local GPU of this machine (see `environment.json`); one benchmark at a time |
| Engine | vLLM, version pinned in `uv.lock`, V1 engine, chunked prefill **on**, automatic prefix caching **off**, no speculative decoding |
| Model | `Qwen/Qwen2.5-1.5B-Instruct` @ `989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, served from a local checksum-verified snapshot, dtype `bfloat16` (checkpoint-native, no quantization) |
| Tokenizer / template | the model's own tokenizer and chat template, applied by the server |
| Prompt | official LongBench template for `hotpotqa`, one user turn, no explicit system message (the template's fixed default system prompt is used for every request) |
| Text | full `context` and `input` exactly as in the dataset: no truncation, padding, paraphrase, repetition, distractors, re-serialization or whitespace edits |
| Sampling | `temperature=0`, `top_p=1`, `seed=0`, `n=1`, server started with `--generation-config vllm` so the checkpoint's `generation_config.json` (repetition penalty 1.1, top-k 20) is **not** applied |
| Output | `max_tokens` cap only. No `ignore_eos`, no minimum length. Real output tokens and `finish_reason` are recorded |
| Scheduler | every scheduling option at its explicit, logged value; `fcfs` policy |

Why this model: the host has 7.4 GiB RAM and a ~0.55 MB/s link. A 3B checkpoint
(6.2 GB) would leave almost no RAM headroom for the two vLLM processes and take
~3 h to download. Rule fixed in advance: keep the 1.5B model if, on calibration ids,
it loads without OOM, mean F1 ≥ 0.15 in both length groups and ≥ 99 % of answers
finish with `stop` at the chosen cap; otherwise fall back to the 3B model and record why.

Determinism caveat: greedy decoding does not guarantee identical outputs across
different batch compositions. We never claim equal outputs or equal *total* tokens
across arms; only **input** tokens are controlled, and we check the outputs we got.

## 3. Varied factors

| Factor | Levels |
|---|---|
| Arm (which background request sits in which background slot) | A distributed, B clustered, C shuffled |
| `max_num_batched_tokens` | 512, 2048 |
| Load | low, high (same absolute request rates for both token budgets) |
| Trace seed block | 3 independent seeds |

3 × 2 × 2 × 3 = **36 runs**. Five seed blocks were considered and rejected on runtime
alone, before any result: 36 runs are about 4.5 h on this machine, 60 runs about 7.5 h.
Consequence: uncertainty statements rest on three paired blocks per cell; we report
per-seed values and ranges, not p-values.

## 4. Data

Source: LongBench-E `hotpotqa_e` (300 examples), raw `data.zip` from the Hugging Face
dataset repo `zai-org/LongBench` @ `5e628be4…` (the old id `THUDM/LongBench` redirects
there); prompt template, output cap and evaluator from GitHub `THUDM/LongBench` @
`2e00731f…` (MIT). The dataset ships a legacy loading script, so `datasets.load_dataset`
is not used; hashes of every downloaded file are in `data/raw/SOURCES.json`.

Token counts are the length of the prompt rendered with the model's chat template
(generation prompt included), checked against the server's `/tokenize` endpoint for
every example and against `usage.prompt_tokens` for every served request. The
dataset's own `length` field is a word count and is never used.

Length groups (thresholds chosen from the token histogram alone, `data/profile/`):

| Group | Rule | n | tokens (min – median – max) |
|---|---|---|---|
| short | ≤ 6,000 | 89 | 272 – 4,956 – 5,980 |
| long | ≥ 14,000 | 82 | 14,396 – 16,344 – 17,425 |
| unused | between thresholds | 129 | — |

Median(long) / median(short) = 3.30. No example exceeds the context budget
(`max_model_len` 20,480; longest prompt 17,425 + output cap), so nothing is excluded
for length. Exclusion rules, in order: duplicate source id, duplicate raw text,
over context budget, between thresholds.

Splits (seed 20261127, before any generation): 25 % of each group is **calibration**
(22 short, 20 long) and is the only data used for smoke tests, calibration and warm-up. The
**evaluation** split is 67 short (34 probe ids, 33 background-short ids, disjoint) and
62 long ids. `data/manifest.jsonl` is immutable (hash in `data/manifest_meta.json`)
and holds source id, raw-text hash, prompt hash, token count, group, split, role,
references and exclusion reason.

Ground truth: references live only in the manifest and are read only by the scorer
after a run has finished. Scoring = official LongBench `qa_f1_score` (max over
references, raw response) plus normalized exact match on the first non-empty line.
No LLM judge. Examples are never selected by correctness.

Limitation stated up front: 34 probe ids are replayed several times per run and across
runs. Replays are repeated observations of the same example, not independent samples.

## 5. Workload

One run = baseline (probes only) → exposure (probes + background) → recovery (probes
only), replayed **open loop**: every request is dispatched by a timer at its planned
time whether or not earlier ones have finished. No client-side concurrency limit.

* Probe stream: one short probe per period, at a seeded uniformly random offset inside
  the central half of the period (stratified jitter), through all three phases.
* Background stream: one request per background period during exposure, same jitter
  rule. A fraction 0.25 of background slots carries long requests.
* Arms: **A** puts the long requests on evenly spaced slots; **B** puts them on the last
  contiguous block of slots, ending at the end of exposure; **C** is a seeded shuffle.
  In all arms the **last background slot holds the same long request** (pinned
  terminal). Recovery is measured from the *scheduled* arrival of that request.
* Invariants, asserted for every block by `lenlat.traces.check_block_invariants` and
  re-verified on the logs after the run: same request multiset (including replay
  counts), same input-token sum and histogram overall and per phase, same planned
  timestamps for the whole workload, identical probes at identical times, identical
  phase boundaries and terminal long slot.
* What intentionally differs: input tokens arriving per short time window. That is the
  treatment. Instantaneous token rate is **not** claimed to be equal.

Execution order: one server session per (seed block, token budget); budget order
alternates between seed blocks; load order and arm order inside a session are drawn
from balanced seeded sequences so each arm runs first/second/third equally often
(`lenlat.plan`). Before each run: server idle check, five short calibration requests
as untimed warm-up, idle check. After each run: wait until every request has finished
or timed out and the engine reports 0 running / 0 waiting.

## 6. Decision rules for calibration (fixed before any measurement)

**Amendment, 2026-11-27 13:50, before any GPU measurement:** at the project owner's
request the full-length pilot (several complete 7-minute pilot runs, about 45 min) is
**not** run. What remains is the minimum needed to configure the main run at all: a
short calibration per token budget and one shortened stability check. Rules 7, 8, 10
and 13 below were rewritten accordingly; rules 1–6, 9, 11, 12 are unchanged. Cost of
this decision: the recovery horizon is not sized against a clustered trial run (more
risk of censored recovery times), and the recovery tolerance and dispatch-lag
thresholds rest on a few minutes of data instead of full pilot runs.

All calibration generation uses calibration ids. Calibration decides feasibility; it
never looks at whether clustering is worse than spreading.

1. **Output cap.** Start from the official LongBench cap of 32 tokens. If more than 1 %
   of calibration answers end with `finish_reason=length`, use 64. Truncation is
   reported either way.
2. **Token budgets.** 512 and 2048. If the engine rejects one, use the nearest accepted
   power of two and record it.
3. **KV capacity.** If the installed vLLM can pin KV-cache memory explicitly, both
   budgets get the same pinned size. If it cannot, the 512-vs-2048 comparison is
   reported as a configuration comparison that includes any KV-capacity difference.
4. **Capacity.** For each budget, C_b = input tokens per second while draining a burst
   of the exposure mix (24 short + 8 long calibration requests released at once), mean
   of two repetitions. C = min(C_512, C_2048), the conservative common capacity.
5. **Probe period.** Smallest multiple of 0.5 s such that probes alone use ≤ 15 % of C,
   clamped to [1.5 s, 4 s].
6. **Loads.** Total exposure input-token rate (probes + background) = 0.35·C (low) and
   0.70·C (high); background periods follow, rounded to 0.05 s. The same periods are
   used for both budgets.
7. **Stability check for "high".** Arm A only, both budgets, on a *shortened* trace
   (baseline 40 s, exposure 80 s, recovery 40 s, calibration ids, separate seed): no
   failed or timed-out request; requests waiting at the end of exposure ≤ 2; P95 probe
   TTFT in the last third of exposure ≤ 2 × the first third. If this fails, step high
   down to 0.60·C, then 0.50·C, and repeat. No clustered (B) trace is run before the
   main experiment.
8. **Durations.** Baseline 60 s, exposure 240 s, recovery 120 s, fixed. The horizon is
   not tuned; runs that do not recover inside it are reported as right-censored.
9. **Recovery windows.** Width = 4 probe periods (guarantees ≥ 3 probes per window),
   minimum 3 probes, 3 consecutive windows.
10. **Recovery tolerance.** 1.10 × baseline unless that is inside the noise: tolerance =
    min(1.50, max(1.10, 1 + 3·s)) rounded up to 0.05, where s is the robust relative
    spread (1.4826·MAD/median) of window medians in the probe-only parts (baseline after
    the first 10 s, and the second half of recovery) of the two stability-check runs.
    Computed separately for the length-adjusted signal (primary) and the raw signal.
    Results are also tabulated at 1.10, 1.25 and 1.50 as a robustness table; that table
    is descriptive and is not used to choose the tolerance.
11. **Deadline.** D = max(3 s, ⌈3 × P95 solo end-to-end time of long calibration
    requests on the slower budget⌉), one value for all requests.
12. **Client timeout.** 120 s per request, no retries. A timeout is a deadline miss.
13. **Dispatch fidelity.** A run is a protocol violation if max dispatch lag > 50 ms or
    P99 > 10 ms. The stability-check runs must show typical lag far below this;
    otherwise the client is fixed first.

## 7. Outcomes and analysis

**Primary.** P95 *schedule-relative* TTFT of short probes during exposure, and its
paired difference and ratio, clustered vs distributed, in each (load, budget) cell.
TTFT = first chunk with non-empty `delta.content` (role-only and empty chunks do not
count), measured from the planned send time, on one monotonic client clock.

**Secondary.** P50/P95 request-relative TTFT and E2E; P50/P95 schedule-relative E2E;
request, input-token and output-token throughput (measurement interval = schedule
start to last completion, drain included); server queue/prefill time, peak waiting,
KV usage and preemption counter from the server's own metrics; EM/F1 by role and
length group; output-length distribution and finish reasons; fraction of all scheduled
requests answered correctly within the deadline, and that count per second of schedule.

**Recovery.** Signal = median over a window of the probe's TTFT divided by the baseline
TTFT expected for a prompt of that length (linear fit on the same run's baseline
probes, first 10 s skipped). Windows are non-overlapping and anchored at the scheduled
last-long arrival. Recovered = 3 consecutive valid windows at or below tolerance ×
baseline; the reported time is the end of the third window (confirmation time, not
back-dated). No recovery within the horizon = right-censored at the horizon. Raw
median TTFT with its own tolerance is reported as a sensitivity analysis. Because the
window rule has a resolution of one window, three finer descriptive times are
reported next to it and kept separate from it: the scheduled time of the last probe
whose length-adjusted TTFT is still above the threshold, the completion time of the
last long request, and the time at which the server's waiting queue is first empty.

**Failures.** Errors and timeouts are deadline misses: they enter percentiles as +∞
(a P95 can be "> timeout") and are also reported as a failure rate next to the
conditional latency of successful requests. No automatic retries. Failed or
interrupted runs are archived, never deleted.

**Statistics.** Per-run and per-seed values are shown before any aggregate.
Comparisons are paired within (seed, load, budget). Uncertainty: range of the paired
effect across seed blocks, the number of blocks agreeing in sign, and a two-stage
bootstrap that resamples seed blocks and, inside each, whole probe dataset ids (all
replays of an id together, same draw for both arms). Requests are never resampled as
IID. With three blocks the intervals are coarse and are described as such. No P99.
No claim that preemption caused anything unless the preemption counter moved.

**Protocol changes.** A harness or configuration bug found during the main run leads
to a new protocol version (`scripts/freeze_protocol.py --new-version "reason"`) and a
re-run of every affected matched block as a whole block, never of a single arm.

**Stop/resume.** `scripts/07_run.py --stage main` skips completed runs. An interrupted
run is archived as incomplete and re-run from the start of that run.

### Amendment, 2026-11-27 15:05 — still before any measurement with the study model

While the study model was downloading, the harness was rehearsed end to end with a
different, smaller model that was already in the local cache (`Qwen/Qwen3-0.6B-Base`;
outputs written outside the repository; none of its numbers are results). Two things
learned from that rehearsal changed the *secondary* reporting. The primary outcome,
the arms, the rates rule and every decision rule in section 6 are unchanged.

1. **GPU idle power state.** The GPU on this machine lowers its clocks after roughly
   2 s without work (NVML: graphics clock ~2040 MHz → 210–930 MHz, performance state
   2 → 3/5), and the first request after such a gap prefilled about 2.4× slower in the
   rehearsal. This is hardware behaviour, not scheduling. It is **not** suppressed (no
   keep-alive load, no driver setting). Instead every request is tagged with the idle
   time before its dispatch, and prefill speed by idle-time bin
   (0 / ≤0.5 / ≤1 / ≤1.5 / ≤2 / ≤3 / >3 s; bins fixed here) is reported per budget, so
   its contribution can be separated from queueing. Baseline and recovery phases are
   both sparse, so the run's own baseline already contains this effect.
2. **Server-side per-request timings.** vLLM 0.34 returns per-request queue time and
   prefill time when started with `--enable-per-request-metrics`. They are logged for
   every request. Added secondary measures: P50/P95 server queue time and prefill time
   of probes during exposure, the client-minus-server residual, and
   `last_queued_probe_s` = scheduled time, after the last long arrival, of the last
   probe the server reports as having waited more than 50 ms in its queue. The
   TTFT-window rule remains the primary recovery definition.

## 7a. Deviations during the main run

**D1 (decided 2026-11-27 17:18, before any arm comparison of the affected block was
looked at).** While the main matrix was running, other work was run on the same
machine: the test suite with the fake-server integration test (two runs, about
17:08:30–17:10:10 and 17:11:00–17:12:50; one to two CPU cores busy), a recomputation of
the calibration tables (about 17:15, ~15 s) and a re-hash of the 3 GB model file
(about 17:18, a few seconds of disk and CPU load). These overlapped runs 1 and 2
(`s101_b512_high_C_shuffled`, `s101_b512_high_B_clustered`) of matched block
(seed 101, budget 512, high load). The GPU was not used by any of it. Because the
disturbance hit two of the three arms of one block unequally, the **whole block** is
re-run after the matrix finishes (`scripts/07_run.py --stage main --rerun-block
101,512,high`); the original three runs are archived, not deleted, and the primary
table is also reported with the original block as a sensitivity check. From 17:18
on, no other workload is run on the machine until the main matrix has finished (documentation edits only).
*Superseded by D2: the whole matrix was restarted under protocol v2, so the planned
re-run of this block happened as part of that restart and no v1 data enters the results.*

**D2 (2026-11-27 17:29–17:40) — dispatch-fidelity violation, client fix, protocol v2.**
Run 3 of the v1 matrix (`s101_b512_low_B_clustered`) breached rule 13: dispatch lag
P99 12.9 ms > 10 ms (max 20.2 ms; no failures). The largest lags all occurred when the
client had nothing else in flight, i.e. the asyncio loop was asleep in the selector and
was woken up late. A replay of a sparse schedule against the fake server on the idle
machine reproduced it (P99 10.4–10.9 ms, max 17–18 ms). This failure mode was not
exercised by the shortened stability check, which ran at high load only.

Fix, as rule 13 prescribes ("the client is fixed first"): during a replay the client now
keeps its event loop spinning (`client.busy_poll: true` in the config; one CPU core at
100 %), so it never sleeps in the selector. Same check afterwards: P99 0.05 ms, max
0.055 ms. This also removes the same wake-up delay from the client's first-token
timestamps. Nothing else changed: thresholds, traces (byte-identical; verified by
hash), rates, analysis and every other setting are as in v1.

Handling of v1 data: the v1 matrix was stopped at 17:31 after 4 completed runs (runs
0–3) and one interrupted run. All of them belong to blocks that had to be re-run anyway
(D1 for block 101/512/high, D2 for block 101/512/low), so the **entire matrix is run
under v2** and no v1 run is used in the results. The v1 runs are kept under
`runs/main/_archive/*.protocol_v1*`. Their outcome metrics were never compared between
arms. Calibration and the stability check were run with the v1 client; their outputs
(capacity, rates, tolerances) do not depend on client wake-up latency at the
millisecond level and were not repeated.



## 8. Calibration outcomes and frozen values

Recorded from `results/pilot/` (`calibration_summary.json`, `derived_parameters.json`,
`pilot_checks.json`, `applied_state.json`):

- Calibration and the stability check used calibration ids only, ran with the v1 client
  and compared no arms.
- Values were written into `configs/study.yaml` by `scripts/04_calibrate.py
  apply-derived` / `apply-check`, then frozen.

**Effective server configuration** (vLLM startup logs, `runs/pilot/_sessions/`,
`runs/main/_sessions/`):

- Settings: chunked prefill on, prefix caching off, no speculative decoding, FCFS,
  `long_prefill_token_threshold=0`.
- Attention backend: FLASH_ATTN, because FlashInfer kernels were unavailable on this
  machine.
- `--gpu-memory-utilization 0.85`, needed for startup. KV memory is pinned separately.
- Compile ranges: [512] and [2048].

| Rule | Outcome |
|---|---|
| 1 Output cap | 2 of 42 calibration answers (4.76 %) ended with `length` at 32 tokens → cap **64**. Main run: 0 truncated of 10,980 requests; longest answer 42 tokens. |
| 2 Token budgets | 512 and 2048 accepted as given. |
| 3 KV capacity | Pinned with `--kv-cache-memory-bytes 4294967296` → **149,760 tokens at both budgets**. |
| 4 Capacity | C_512 = **12,270** and C_2048 = **13,719** input tokens/s (24 short + 8 long, mean of two repetitions) → C = 12,270. |
| 5 Probe period | Mean probe prompt 4,651 tokens → **3.0 s** (probes alone use 12.6 % of C). |
| 6 Loads | low: background every **2.65 s** (90 slots, 22 long; 34.8 % of C). high: every **1.0 s** (240 slots, 60 long; 71.4 % of C). Burst in arm B: 17,597 tokens/s for 60 s at high load (1.43 × C_512, 1.28 × C_2048); 7,606 tokens/s for 58.3 s at low load (0.62 × C). |
| 7 Stability check | Arm A, high load, shortened trace, seed 9001, both budgets: no failures, 0 waiting at the end of exposure, P95 drift (last third ÷ first third) 0.98 (2048) and 0.99 (512) → **stable**; "high" stays at 0.70·C. |
| 8 Durations | 60 / 240 / 120 s (fixed). |
| 9 Recovery windows | 12 s (4 probe periods), ≥ 3 probes, 3 consecutive. |
| 10 Recovery tolerance | Adjusted signal: robust spread 0.024 over 6 windows → **1.10**. Raw signal: 0.037 → **1.15**. (The main runs later showed these windows to be noisier; see `analysis.md` §6. The tolerance was not changed.) |
| 11 Deadline | max(3, ⌈3 × 1.685 s⌉) = **6 s** (P95 solo E2E of long calibration requests at budget 512). |
| 12 Client timeout | 120 s. |
| 13 Dispatch fidelity | Stability check (v1 client): max 4.6–4.8 ms, P99 4.3 ms, within limits. The v1 main matrix later breached P99 at low load (D2). |

**Model quality rule (section 2).** Mean F1 on calibration ids:

- short: 0.53 at budget 512 and 0.51 at 2048;
- long: 0.58 at both budgets.

Both are well above 0.15. Every main-run answer finished with `stop` at the 64-token
cap. The 1.5B model was kept.

**Freezes.**

| Version | Hash | Frozen | Notes |
|---|---|---|---|
| v1 | `ea6d9ac2…` | 2026-11-27 16:59 local (09:59 UTC) | |
| v2 | `5981af06…` | 2026-11-27 17:40 local (10:40 UTC) | Only change: `client.busy_poll: true` (D2). Traces byte-identical. |

Both freezes share the data manifest hash `a1504fe0…`.

Execution order: 36 runs, each arm first, second and third in a session 4 times. All
36 v2 runs completed between 17:40 and 22:04 with no protocol violation.
