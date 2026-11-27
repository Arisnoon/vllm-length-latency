# Analysis

**Same input tokens, different tail latency: when long prompts arrive together in vLLM.**

This file reports the main experiment. It was run under protocol v2 (hash
`5981af06…`, `configs/protocol_frozen.json`) on 2026-11-27, 17:40–22:04. Every number
comes from the raw logs under `runs/main/`.

| Source | What it holds |
|---|---|
| `scripts/08_analyze.py` → `results/main/` | the predeclared analysis |
| `scripts/10_posthoc.py` → `results/posthoc/` | post hoc diagnostics, labelled as such |

Provenance labels used below:

- **[P]** primary outcome (protocol §7)
- **[S]** predeclared secondary outcome
- **[D]** predeclared descriptive measure
- **[PH]** post hoc, chosen after the results were seen; it explains a predeclared outcome and never replaces one

Uncertainty is shown as per-block values, the range across the three seed blocks, the
number of blocks that agree in sign, and a two-stage block bootstrap. With three blocks
these intervals are coarse. No p-values.

## 1. Answers

All three answers hold for one setup only: one RTX 3080 12 GB under WSL2, vLLM 0.34.0
(V1, chunked prefill, FCFS), Qwen2.5-1.5B-Instruct in bf16, and LongBench-E `hotpotqa_e`
prompts.

**RQ1 — clustering and short-request tails.** The effect depends on load. "Load" is the
average input-token arrival rate as a share of measured capacity.

At **high load (71 %)**, putting the same long prompts back to back raised the P95
time-to-first-token (TTFT) of short probes during exposure **[P]** in every block:

| Per-step token budget | A distributed (P95) | B clustered (P95) | Ratio B / A (geometric mean, range) | Bootstrap 95 % interval of the ratio |
|---|---|---|---|---|
| 512 | 1.41–1.69 s | 27.6–31.5 s | 19.8× (16.3–22.4×) | 15.9–23.9× |
| 2048 | 1.13–1.46 s | 18.6–21.7 s | 16.2× (12.7–19.2×) | 12.3–19.4× |

Both rows: 3 of 3 blocks. The paired B − A difference was +25.9 to +30.1 s at budget
512 and +17.1 to +20.6 s at 2048.

Probe answers were byte-identical across arms. What changed was whether a correct
answer arrived within the 6 s deadline:

- Correct and on time **[PH, integer counts]**: 61–63 of 140 probes in A, but 48–50 in B
  at budget 512 and 50–52 at 2048.
- That is a loss of 12–13 answers (−8.6 to −9.3 percentage points) at 512 and 10–11
  answers (−7.1 to −7.9 pp) at 2048.
- Relative loss: 16–21 % of A's correct on-time answers.

At **low load (35 %)** there was no clear effect:

- B / A ratio of 0.82–1.12× at budget 512 and 0.81–1.21× at 2048, with 2 of 3 blocks
  each worse in B.
- Bootstrap intervals: 0.71–1.53 and 0.72–1.51.
- No answer missed the deadline in any arm.

A seeded **shuffle (C)** was mildly but consistently worse than even spacing at high
load: 1.17–1.40×, 3 of 3 blocks at each budget, at most +0.57 s, and no deadline
misses.

**RQ2 — recovery after the last long prompt.** In B at high load, the backlog took this
long to drain after the last long prompt arrived (at the same planned instant in every
arm):

| Budget | Server waiting queue first empty **[D]** | Last probe that waited in the queue **[S]** |
|---|---|---|
| 512 | 41.0–43.6 s | 38.4–41.6 s |
| 2048 | 27.5–30.0 s | 25.2–28.7 s |

A and C had no backlog at that moment: the queue was empty within 0.5 s.

The predeclared confirmed-recovery time **[P]** is a confirmation time: at least 36 s
by construction, with 12 s resolution.

- B: 72 s, 84 s and censored (> 120 s) at budget 512; 60, 72 and 96 s at 2048.
- A and C ranged from 36 s to censored, although no probe of theirs queued.

The reason **[PH]**: the predeclared 1.10 tolerance lies inside the window-to-window
noise of the probe-only phases. At the predeclared robustness tolerances 1.25 and 1.50
**[D]**:

- B confirms at 60–84 s.
- A and C confirm at 36–72 s, all but three runs at the 36 s minimum (all at the
  minimum at 1.50).

Section 5 has the details.

**RQ3 — per-step token budget (`max_num_batched_tokens` 512 vs 2048).** Going from 512 to
2048 cut B's exposure P95 by 31–33 % (27.6 → 18.6, 31.5 → 21.7, 31.2 → 21.3 s). It cut
the queue-drain time by 31–33 %. It made the clustering penalty smaller in all three
blocks: the B/A ratio fell by a factor of 1.16–1.28, and the B − A difference by 8.8–9.7 s.

**[PH]** A fluid-queue check explains the size of the drop:

- While saturated, the server processed input at 10.9–11.1k tokens/s at 512 and
  12.3–12.4k at 2048 (13 % more).
- That shrinks the excess of the burst's arrival rate (17.6k tokens/s) over service by
  21 %.
- It also speeds up the drain by 15 %.
- Together these predict the 31–33 % shorter drain that was observed.

At low load the budget made no difference to the (absent) clustering effect.

## 2. What was run

| | |
|---|---|
| Machine | NVIDIA GeForce RTX 3080 12 GB, Windows host + WSL2 (`environment.json`) |
| Engine | vLLM 0.34.0, V1, chunked prefill on, prefix caching off, FCFS, `long_prefill_token_threshold=0`, no speculative decoding, attention backend FLASH_ATTN (FlashInfer kernels unavailable) |
| KV cache | pinned at 4 GiB = 149,760 tokens for both budgets |
| Model | Qwen2.5-1.5B-Instruct @ `989aa79`, bf16 |
| Data | LongBench-E `hotpotqa_e`, full context, official template; short ≤ 6,000 prompt tokens, long ≥ 14,000 |
| Sampling | temperature 0, `max_tokens` 64, no `ignore_eos` |
| Matrix | 3 arms × 2 budgets × 2 loads × 3 seed blocks = 36 runs of 420 s schedule each, counterbalanced order |
| Per run | 140 short probes (20 baseline, 80 exposure, 40 recovery; 34 distinct questions); high load: 240 background requests (60 long); low load: 90 (22 long) |
| Input tokens per run | 2.378–2.383 M (high), 1.292–1.297 M (low), identical across the arms of a block |
| Wall clock | 4 h 24 min, protocol v2 only |

Calibration fixed the loads. Capacity, measured as the backlog-drain rate of an
exposure-like mix, was 12,270 input tokens/s at budget 512 and 13,719 at 2048. Both
budgets use the same absolute rates:

- Low: background every 2.65 s, 35 % of the lower capacity.
- High: background every 1.0 s, 71 % of the lower capacity.

In B the long prompts fill the last 60 s of exposure. During that burst at high load,
input arrives at 17,597 tokens/s: 1.43× the 512 capacity and 1.28× the 2048 capacity.
At low load the burst is 0.62× capacity. Section 8 of `protocol.md` lists every
calibrated value.

Integrity of the 36 runs:

- All completed, with no failed request and no `finish_reason=length`. The longest
  answer was 42 tokens.
- Dispatch lag: max ≤ 0.2 ms in 35 runs and 33.9 ms in one (C, 2048, high, seed 101).
  P99 ≤ 0.1 ms everywhere; the limit is 50 ms / 10 ms.
- Served prompt tokens equal the manifest for every request.
- The realised invariants (same multiset, same timestamps, same probes, same terminal
  long prompt) hold in all 12 blocks (`results/main/invariants_verified.json`).
- **Output tokens are not equal across arms.** They match in only 2 of 12 blocks; the
  largest spread is 25 tokens in a run. Total tokens therefore differ by up to 25 out
  of 1.3–2.4 M. Only input tokens are controlled, as the protocol states.
- **Server-log errors.** The vLLM server logs contain ERROR lines only during shutdown.
  In 5 of 6 sessions they fall between the last run's completion and the session stop;
  the sixth session shut down cleanly. None occurs during a measured run.

## 3. RQ1: tail latency of short probes

### Primary outcome **[P]**: P95 schedule-relative probe TTFT during exposure (seconds)

| budget | load | seed | A | B | C | B/A | C/A |
|---|---|---|---|---|---|---|---|
| 512 | high | 101 | 1.691 | 27.611 | 2.161 | 16.33 | 1.28 |
| 512 | high | 202 | 1.410 | 31.545 | 1.979 | 22.37 | 1.40 |
| 512 | high | 303 | 1.458 | 31.211 | 1.895 | 21.41 | 1.30 |
| 2048 | high | 101 | 1.457 | 18.563 | 1.701 | 12.74 | 1.17 |
| 2048 | high | 202 | 1.131 | 21.747 | 1.587 | 19.23 | 1.40 |
| 2048 | high | 303 | 1.233 | 21.294 | 1.505 | 17.26 | 1.22 |
| 512 | low | 101 | 1.152 | 1.278 | 1.721 | 1.11 | 1.49 |
| 512 | low | 202 | 1.421 | 1.584 | 1.537 | 1.12 | 1.08 |
| 512 | low | 303 | 1.520 | 1.253 | 1.329 | 0.82 | 0.87 |
| 2048 | low | 101 | 0.905 | 1.098 | 1.578 | 1.21 | 1.74 |
| 2048 | low | 202 | 1.144 | 1.291 | 1.324 | 1.13 | 1.16 |
| 2048 | low | 303 | 1.259 | 1.023 | 1.162 | 0.81 | 0.92 |

Two-stage block bootstrap (seed blocks, then probe question ids; 4,000 draws), 95 %
intervals of the geometric-mean ratio:

| Contrast | Budget 512, high | Budget 2048, high | Budget 512, low | Budget 2048, low |
|---|---|---|---|---|
| B vs A | 15.9–23.9 | 12.3–19.4 | 0.71–1.53 | 0.72–1.51 |
| C vs A | 1.21–1.64 | 1.10–1.44 | 0.85–1.84 | 0.85–1.86 |

Figure: `figures/fig3_p95_ttft.png`. Full tables are in `results/main/tables.md`.

### Secondary **[S]**

* **End-to-end latency follows TTFT.** Answers are short (mean 4.6–8.3 output tokens),
  so the exposure P95 of schedule-relative E2E tracks TTFT: B 27.6–32.3 s vs A 1.5–1.8 s
  at 512, and 18.7–22.9 s vs 1.5–1.7 s at 2048.
* **Medians move the other way.** At high load B's exposure median TTFT was lower than
  A's: 0.37–0.38 vs 0.43–0.52 s at 512, and 0.35–0.36 vs 0.37–0.41 s at 2048. It was
  also below every run's baseline median (0.47–0.57 s). This follows from the design
  and the hardware, not from clustering being good for typical requests:
  - In B the first 180 s of exposure carry only short background requests, so most
    probes never meet a long prefill. In A every part of exposure contains long
    prompts.
  - At high load the GPU is never idle for more than 2 s during exposure; the share of
    probes sent after more than 2 s of idleness is 0.
  - In the sparse baseline that share is 63–84 %, and after such a gap this GPU
    prefills short prompts at about 8.8–9.3k tokens/s instead of 15.5–16.8k (the
    predeclared idle-gap table in `results/main/tables.md`).
* **Throughput** (input tokens/s over the run including drain) is identical across arms
  within 0.05 %, because every run drains before the end of the schedule.

## 4. Deadlines and answer quality

The **[S]** fractions below cover all scheduled requests in a run. They are means over
the three seed blocks (`fig5_quality_deadline.png`).

| Budget | Load | Arm | On time (E2E ≤ 6 s) | Correct and on time | Correct and on time per second |
|---|---|---|---|---|---|
| 512 | high | A | 1.000 | 0.353 | 0.319 |
| 512 | high | B | 0.783 | 0.276 | 0.250 |
| 512 | high | C | 1.000 | 0.351 | 0.317 |
| 2048 | high | A | 1.000 | 0.335 | 0.303 |
| 2048 | high | B | 0.802 | 0.272 | 0.246 |
| 2048 | high | C | 0.997 | 0.335 | 0.303 |
| both | low | all | 1.000 | 0.375–0.387 | 0.206–0.212 |

Probe-level integer counts **[PH]** (`results/posthoc/deadline_losses_paired.csv`). The
denominator is all 140 probes of a run: 20 baseline, 80 exposure, 40 recovery. Values
are given for seeds 101 / 202 / 303.

| Budget, high load | A correct on time | B correct on time | Lost | Lost (pp) | Lost (relative) | B late: exposure / recovery |
|---|---|---|---|---|---|---|
| 512 | 63 / 61 / 62 | 50 / 48 / 50 | 13 / 13 / 12 | 9.3 / 9.3 / 8.6 | 20.6 / 21.3 / 19.4 % | 17+12 / 18+12 / 18+12 |
| 2048 | 63 / 61 / 62 | 52 / 50 / 52 | 11 / 11 / 10 | 7.9 / 7.9 / 7.1 | 17.5 / 18.0 / 16.1 % | 17+7 / 16+8 / 17+8 |

* **The probes' answers are byte-identical across the three arms** in all 12 blocks: 0
  of 1,680 matched probe occurrences differ **[PH]**. Probe EM (0.443) and F1 (0.515)
  are therefore the same in every arm.
* No baseline probe was late.
* Every lost answer is a correct answer that arrived late: the late-and-correct count
  equals the loss in every block.
* C lost no probe answer. Neither arm lost any at low load.
* **Background outputs are not always identical** **[PH]**. Across 12 blocks, 12 of 492
  long background occurrences and 14 of 1,488 short ones differ between A and B. Up to
  3–4 differ per block for any pair of arms. Greedy decoding under different batch
  compositions does not guarantee equal outputs. Background F1 differences between
  arms (for example 0.35–0.45 for 22 long requests at low load) should therefore not
  be read as an arm effect.

## 5. Mechanism: queueing behind the backlog

**Server-side split [S].** vLLM 0.34 reports two durations per request on the engine
core's monotonic clock:

- **queue time** = first scheduling − entering the scheduler queue;
- **first scheduled → first token** = first output token − first scheduling.

vLLM calls the second one "prefill time". It includes time spent sharing engine steps
with other requests' chunks, so it is not pure GPU compute time. Both definitions were
checked in the installed source: `vllm/v1/metrics/stats.py` and
`entrypoints/generate/base/serving.py`.

Exposure probes at high load, P95 (`fig6_probe_ttft_decomposition.png`):

| Budget | Queue: B | Queue: A | First scheduled → first token (all arms) |
|---|---|---|---|
| 512 | 29.6 s | 0.98 s | 0.56–0.58 s |
| 2048 | 19.7 s | 0.58 s | 0.71–0.79 s |

Other secondary measures:

- Peak waiting requests: 31 in B at 512 and 24 at 2048, against 1–2 in A and 3–4 in C.
- The preemption counter never moved, and peak KV-cache use stayed ≤ 40 %. KV
  pressure and preemption are therefore not part of the explanation, and no claim is
  made about them.

**Per request [PH]** (`results/posthoc/probe_tail_decomposition.csv`). For the probe
that *is* the P95 in each B run (not percentiles of parts):

| Budget | Its queue time | Its total TTFT | First scheduled → first token | Residual |
|---|---|---|---|---|
| 512 | 27.0–30.9 s | 27.6–31.5 s | 0.51–0.62 s | 0.04–0.07 s |
| 2048 | 17.6–20.8 s | 18.6–21.7 s | 0.64–0.82 s | 0.09–0.16 s |

In every B run, the five slowest exposure probes spent ≥ 95 % of their TTFT in the
queue. Dispatch lag of these probes was below 0.1 ms. The residual (client TTFT minus
both server parts) has a median of 18–34 ms. Its maximum is 60–84 ms at 512 and
160–221 ms at 2048, presumably because engine steps are longer at 2048 (not verified).

**Backlog and a fluid-queue check [PH]** (`figures/posthoc/figP1_backlog_high_load.png`,
`results/posthoc/backlog_service_check.csv`).

How progress is measured: a prompt counts as served when its first token appears. vLLM
0.34 exports no chunk-level progress; its own prompt-token counters are also credited
at prefill completion. The backlog curve is therefore request-level and moves in steps.
It overstates outstanding work by the processed part of in-flight prefills, at most
about one long prompt.

With that caveat, in the six B runs at high load:

| Measure | Budget 512 | Budget 2048 |
|---|---|---|
| Backlog when the last long prompt arrived | 400–411k tokens | 312–321k tokens |
| Throughput while saturated | 10.86–11.09k tokens/s (0.89–0.90× calibrated capacity) | 12.31–12.44k tokens/s (0.90–0.91×) |
| Calibration: solo prefill speed of long prompts | 11.2k tokens/s | 12.2k tokens/s |

The saturated throughput is close to the solo long-prompt speed, as expected when the
queue is mostly long prompts.

A fluid model, with backlog growing at (arrival − service) during the 60 s burst (17.6k
tokens/s in, probes included):

| Prediction | Budget 512 | Budget 2048 |
|---|---|---|
| Backlog at the last arrival: (17.6k − service) × 60 s | ≈ 396k | ≈ 314k |
| Drain time: backlog / (service − probe arrivals of 1.55k tokens/s) | 41.8–43.8 s | 28.5–29.7 s |
| Observed: time until the waiting queue is first empty | 41.0–43.6 s | 27.5–30.0 s |

The model is a consistency check fitted on these six runs, not a general law. It
supports the reading that the clustered tail is a capacity-excess backlog drained in
FCFS order.

Timelines for every block: `figures/timelines/`. Representative ones:
`figures/fig2_timeline_high_b512.png` and `…_b2048.png`. Each shows:

- the input-token arrival rate (the treatment);
- each probe's TTFT;
- `vllm:num_requests_waiting`;
- KV-cache use.

## 6. RQ2: recovery after the last long arrival

All times are seconds after the planned arrival of the terminal long prompt, which is
identical in every arm: 299.58 s at high load and 297.47 s at low load, just before the
end of exposure at 300 s.

Primary confirmed recovery **[P]**: length-adjusted signal, tolerance 1.10, 12 s
windows, 3 consecutive windows, horizon 120 s. A value of 36 is the earliest possible.
Values are for seeds 101 / 202 / 303.

| Budget, load | A | B | C |
|---|---|---|---|
| 512, high | 48 / 36 / 72 | 72 / 84 / censored | 36 / 120 / 36 |
| 2048, high | 48 / 36 / censored | 60 / 72 / 96 | 48 / 96 / 72 |
| 512, low | 48 / 36 / 36 | 48 / 36 / 36 | 36 / 36 / 36 |
| 2048, low | 60 / 36 / 36 | 48 / 36 / 36 | 36 / 36 / 36 |

Paired B − A at high load:

- Budget 512: +24, +48, and ≥ +48 (B censored).
- Budget 2048: +12, +36, and ≤ −24. In that last block (2048, seed 303) A is
  censored while B recovered at 96 s.

On the primary definition, B therefore recovered later than A in 5 of 6 high-load
blocks. The sixth is inconclusive: A never confirmed, even though none of A's probes
waited in the server queue after the last arrival and its queue was empty after 0.04 s.

The raw-TTFT sensitivity analysis (tolerance 1.15) gives the same pattern (B 60 to
censored; A 36 to censored).

**Robustness table [D].** Confirmation time at the predeclared tolerances 1.25 and 1.50:

| Budget, high load | A at 1.25 | A at 1.50 | B at 1.25 and 1.50 | C at 1.25 | C at 1.50 |
|---|---|---|---|---|---|
| 512 | 36 / 36 / 36 | 36 / 36 / 36 | 72 / 84 / 84 | 36 / 36 / 36 | 36 / 36 / 36 |
| 2048 | 36 / 36 / 72 | 36 / 36 / 36 | 60 / 72 / 60 | 48 / 36 / 36 | 36 / 36 / 36 |

Low load is 36 s everywhere at both tolerances.

**Finer descriptive times [D, S].** In B at high load:

| Measure | Budget 512 | Budget 2048 |
|---|---|---|
| Last long request completed | 37.2 / 39.4 / 39.4 | 25.5 / 27.8 / 28.3 |
| Server waiting queue first empty | 41.0 / 43.6 / 43.6 | 27.5 / 30.0 / 29.5 |
| Last probe that waited > 50 ms | 38.4 / 40.8 / 41.6 | 25.9 / 28.7 / 25.2 |
| Long requests still unfinished when the last one arrived | 24 / 24 / 24 | 19 / 19 / 20 |

In A and C, the last long request completed 1.2–1.9 s after its own arrival, the queue
was empty within 0.5 s, and no probe queued (one C run: 1.3 s).

The third predeclared descriptive time, the last single probe above the threshold, was
87–120 s in nearly every run, low load included. It is uninformative: single probes
cross a 10 % threshold by chance.

**Why the primary recovery metric is noisy [PH]** (`results/posthoc/posthoc.md` §5–6):

* Rule 10 set the tolerance from 6 windows of the shortened stability check (robust
  spread 0.024 → 1.10), because no full pilot was run (amendment 13:50).
* The same formula on the probe-only phases of the 36 main runs (324 windows) gives a
  robust spread of 0.056 and would have given 1.20.
* 9.3 % of those quiet windows exceed 1.10 with no queueing at all; none exceeds 1.25.
* After the last arrival, 30 of the 360 windows in non-B runs and 13 windows in B runs
  are above 1.10 without any queued probe.
* Such windows are more common when more of their probes were sent after more than 2 s
  of idleness (≤ 50 %: 1 of 80; 51–75 %: 37 of 217; > 75 %: 12 of 41). This is
  consistent with the GPU's idle clock-down adding noise to sparse phases, but it is a
  correlation, not a test.
* The primary value is still reported as defined. The tolerance is not changed after
  the fact.

## 7. RQ3: per-step token budget

| Seed (high load) | B P95 at 512 → 2048 | A P95 at 512 → 2048 | B/A ratio, 512 ÷ 2048 | B − A, 512 minus 2048 | Queue empty at 512 → 2048 | Probe answers lost at 512 → 2048 |
|---|---|---|---|---|---|---|
| 101 | 27.61 → 18.56 s (−32.8 %) | 1.69 → 1.46 s | 1.28 | +8.8 s | 41.0 → 27.5 s | 13 → 11 |
| 202 | 31.55 → 21.75 s (−31.1 %) | 1.41 → 1.13 s | 1.16 | +9.5 s | 43.6 → 30.0 s | 13 → 11 |
| 303 | 31.21 → 21.29 s (−31.8 %) | 1.46 → 1.23 s | 1.24 | +9.7 s | 43.6 → 29.5 s | 12 → 10 |

At low load, the ratio of B/A ratios is 0.92–1.02 and there is no budget-dependent
effect.

The direction matches vLLM's documentation for this setting: "Higher values achieve
better time to first token (TTFT) as you can process more prefill tokens in a batch"
(`vllm2026optimization`).

The size of the change is explained by the fluid check in Section 5 **[PH]**:

- Saturated throughput was 13 % higher at 2048.
- Excess arrival over service fell by 21 %.
- Drain speed rose by 15 %.
- Predicted drain time: −31 to −32 %. Observed queue-empty time: −31 to −33 %.

The larger budget is not free for requests that do not queue:

- The P95 of first scheduled → first token for exposure probes is 0.71–0.79 s at 2048
  vs 0.56–0.58 s at 512.
- The residual's maximum is higher at 2048 (Section 5).

On this setup both effects are small next to the backlog effect. Two caveats:

- The budget comparison is a configuration comparison. It includes everything that
  changes with the setting, for example the compile ranges [512] and [2048]. KV
  capacity was pinned equal.
- Only two values were tested.

## 8. Alternative explanations checked

| Candidate | Evidence | Verdict |
|---|---|---|
| Client fell behind | Dispatch lag ≤ 0.2 ms (one run 33.9 ms max, P99 0.1 ms); latency is schedule-relative | Not the cause |
| Different work in B | Same request multiset, timestamps and served input tokens (verified); probe outputs byte-identical; output tokens within 25 per run | Not the cause |
| Preemption / KV pressure | Preemption counter 0 in all runs; peak KV ≤ 40 % | Not involved |
| Thermal throttling | Max GPU temperature 83 °C in all three high-load arms, 78–81 °C at low load; not differential | Not differential |
| Execution order / drift | Counterbalanced order (each arm first/second/third equally often); idle checks and warm-up before every run | Unlikely |
| GPU idle clock-down | Present in sparse phases (prefill ~0.55× after > 2 s idle); exposure at high load has no idle gaps > 2 s | Affects baseline and recovery noise, not the exposure contrast |
| Frontend overhead | Residual median 18–34 ms | Small |

## 9. Deviations and protocol changes

* **Amendment 13:50 (before any GPU measurement).** At the owner's request no
  full-length pilot was run: only calibration and one shortened stability check. Its
  visible cost is the recovery tolerance, estimated from 6 windows (Section 6).
* **Amendment 15:05 (before any measurement with the study model).** The following were
  added as secondary reporting:
  - the GPU idle power-state tagging;
  - the vLLM per-request server timings, including `last_queued_probe_s`.
* **D1 (v1).** Other work ran on the machine during two v1 runs. Superseded by D2.
* **D2 (v1 → v2).** v1 run 3 breached the dispatch-lag rule: P99 12.9 ms against a
  10 ms limit, caused by asyncio wake-up latency on WSL2. Response:
  - The client was fixed with a busy-poll loop.
  - The protocol was re-frozen as v2. Traces stayed byte-identical.
  - The whole matrix was re-run.
  - The 5 v1 runs are archived in `runs/main/_archive/` and their arm outcomes were
    never compared.
* **During the v2 matrix.**
  - No violations and no failures.
  - Two right-censored primary recovery times (B 512 high seed 303; A 2048 high seed
    303).
  - Interim, read-only looks at block 101 were taken while the matrix ran. They
    changed nothing: the protocol hash is unchanged and the analysis code ran as
    frozen.
* **Post hoc analyses** are listed in `results/posthoc/posthoc.md` and are labelled
  **[PH]** wherever they appear.

## 10. Limitations

* **One setup.** One consumer GPU under WSL2, one small model, one task, one vLLM
  release with FCFS and no per-request prefill cap (`long_prefill_token_threshold=0`),
  and the FLASH_ATTN backend. Other schedulers or policies, such as a prefill cap,
  priority or SRPF-like ordering, can behave differently. None was tested.
* **Threshold behaviour.** At high load the clustered burst exceeded capacity
  (1.28–1.43×). At low load it did not (0.62×), and there was no effect. Intermediate
  loads and burst lengths were not measured, so the boundary is unknown.
* **Three seed blocks.** The 80 exposure probes replay 34 distinct questions.
  Intervals are coarse.
* **Recovery metric.** The primary definition was too tight for this hardware's noise
  (Section 6). Recovery is best read from the predeclared descriptive times and the
  robustness table, with that caveat stated.
* **Capacity.** Capacity was measured with a 32-token output cap; the main run used 64.
  Answers are short (≤ 42 tokens), so the effect is small but not re-measured.
* **Natural lengths.** Short and long requests are different questions. This is not a
  per-token causal effect.
* **Output tokens.** Output tokens, and so total tokens, are not identical across arms.

## 11. Files

| Path | Content |
|---|---|
| `results/main/tables.md` | all predeclared tables (per run, paired, aggregate, bootstrap, recovery, robustness, idle gaps, quality, telemetry, budget interaction) |
| `results/main/*.csv`, `bootstrap_primary.json`, `invariants_verified.json` | machine-readable versions |
| `results/posthoc/posthoc.md`, `*.csv` | post hoc diagnostics |
| `figures/fig1`–`fig6`, `figures/timelines/` | predeclared figures (PNG, SVG, PDF) |
| `figures/posthoc/figP1_backlog_high_load.*` | post hoc backlog figure |
| `runs/main/<run>/` | raw request logs, telemetry, metadata per run; `runs/main/_sessions/` server logs |
| `runs/main/_archive/` | v1 runs (not used) |
