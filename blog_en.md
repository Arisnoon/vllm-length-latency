# Same Input Tokens, Different Tail Latency: When Long Prompts Arrive Together in vLLM

*One GPU, one model, 36 controlled runs. Draft of 27 November 2026.*

Capacity planning for LLM serving usually works with averages: requests per second,
input tokens per second, a P95 over a whole day. We wanted to see how much an average
can hide.

So we replayed the *same* requests against one vLLM server in three different orders.
Same prompts, same total input tokens, same send times. Only one thing changed between
the orders: when the long prompts arrived.

At about 71 % of the server's measured capacity, that one change decided whether a
short question got its first token after about 1.5 seconds or after half a minute.

**In short.** Setup: one RTX 3080, vLLM 0.34.0, Qwen2.5-1.5B-Instruct and LongBench-E
prompts, with three independent seed blocks per condition.

* **Spread out vs. back to back.** With the long prompts spread evenly, the P95
  time-to-first-token (TTFT) of short probe requests was 1.1–1.7 s. With the same long
  prompts back to back in the last minute it was **18.6–31.5 s**. That is 13–22× higher,
  in every seed block.
* **Same answers, but late.** The answers did not change; the probe outputs were
  byte-identical. But 24–30 of the 140 probes in a run arrived after a 6-second
  deadline. As a result, **10–13 correct answers per run came too late**. When the long
  prompts were spread out, none did.
* **No clear effect at 35 % load.** The same rearrangement changed nothing clear there.
* **The cause is the queue.** The slow requests spent **≥ 95 % of their TTFT waiting in
  vLLM's queue**. During the clustered minute, input arrived 1.28–1.43× faster than the
  engine could process it. The first-come-first-served queue then needed **41–44 s**
  (or 28–30 s, see below) to drain after the last long prompt arrived.
* **The token budget helped.** Raising the per-step token budget
  (`max_num_batched_tokens`) from 512 to 2048 cut the clustered P95 by **31–33 %**.
  A simple queue calculation explains why a 13 % faster engine shortened the drain by
  about a third.
* **The median looked best.** The clustered order had the *lowest* median latency.
  Medians and token totals would have shown nothing wrong.

## Why look at the arrangement?

The mechanism itself is known. Chunked prefill lets a serving engine mix prefill
chunks of new prompts with decode steps of running requests, within a per-step token
budget (Sarathi-Serve [1]; vLLM's chunked prefill [2]). Under first-come-first-served
(FCFS) scheduling, short requests can then wait behind long prompts. That is
head-of-line blocking, and recent work [3, 4] and vLLM threads [5, 6] describe it.
Production traces also show that request arrivals and input lengths are bursty [7, 8].

What we did not find was a measurement that holds *everything* fixed except the
arrangement:

* the same requests;
* the same input tokens;
* the same timestamps.

Such a measurement asks: how much does it matter *when* the long prompts arrive? That
is the experiment below. It is a controlled replication and extension on one setup,
not a new mechanism and not a new scheduler.

## The experiment

### Real prompts at their natural length

The requests are LongBench-E `hotpotqa_e` questions [9]: multi-document QA with the
full context passages and the official LongBench prompt template, in one user turn,
with nothing edited.

"Length" means the prompt length in tokens after the model's chat template, i.e. what
the server actually prefills. We checked it against vLLM's `/tokenize` for all 300
examples, and against `usage.prompt_tokens` for every served request.

From the token histogram alone we fixed two groups and left the middle out:

| group | rule | examples | prompt tokens (min / median / max) |
|---|---|---|---|
| short | ≤ 6,000 | 89 | 272 / 4,956 / 5,980 |
| long | ≥ 14,000 | 82 | 14,396 / 16,344 / 17,425 |

A quarter of each group was set aside for calibration. The rest was split into three
disjoint sets:

* 34 short "probe" questions;
* 33 short background questions;
* 62 long background questions.

### One workload, three orders

A run has three phases:

1. **Baseline**, 60 s: probes only.
2. **Exposure**, 240 s: probes plus background traffic.
3. **Recovery**, 120 s: probes only.

Probes arrive every 3 s, with a seeded jitter inside each period. During exposure, one
background request arrives per slot, and a quarter of the slots carry a long prompt.

The arms differ in one thing only: which background request sits in which slot.

* **A distributed**: long prompts evenly spaced through the exposure phase.
* **B clustered**: all long prompts back to back in the last slots of the exposure
  phase.
* **C shuffled**: a seeded random order.

In every arm the last background slot holds the same long prompt. So "the last long
prompt arrives" happens at the same planned instant (about t = 300 s), and recovery is
measured from there.

Within a matched block, A, B and C share the following. We assert it when building the
traces and check it again from the logs afterwards:

* the multiset of requests, including how often each question is replayed;
* the total input tokens, and the token-length histogram overall and per phase;
* the planned arrival timestamps of the whole workload;
* the probes: the same questions at the same planned times;
* the phase boundaries and the terminal long prompt.

What intentionally differs is how many input tokens arrive within a short time window.
At high load, during B's clustered minute, input arrives at 17.6k tokens/s. In A it
never exceeds about 10k tokens/s in any 10 s window. That difference is the treatment.

### Measuring without fooling ourselves

* **Open loop.** Every request is fired by a timer at its planned time, whether or not
  earlier requests have finished. There is no client-side concurrency cap. The send
  delay is logged for every request: ≤ 0.2 ms in 35 of 36 runs, and 34 ms at worst in
  one run.
* **Schedule-relative TTFT.** Time to first token is measured from the *planned* send
  time to the first streamed chunk with non-empty text. A role-only or empty chunk does
  not count. If the client ever fell behind, the delay would show up in the latency
  instead of disappearing.
* **Failures count.** A request that errors or times out is a deadline miss. It enters
  end-to-end percentiles as +∞, and TTFT percentiles too if it never produced a token.
  There are no retries. In the event, none failed.
* **What the server says.** We sample vLLM's Prometheus metrics every 0.5 s: requests
  running and waiting, KV-cache usage, preemptions. vLLM 0.34's per-request metrics
  also give, for every request:
  * the time spent in the scheduler's queue;
  * the time from first scheduling to first token.

### Matrix and machine

The matrix is 3 arms × 2 per-step token budgets × 2 loads × 3 seed blocks = 36 runs of
7 minutes, executed in a counterbalanced order. The budgets are
`max_num_batched_tokens` 512 and 2048.

Loads were set from capacity measured before the main run. Capacity is the
backlog-drain rate of an exposure-like mix: 12,270 input tokens/s at budget 512 and
13,719 at 2048. The two loads are 35 % and 71 % of the slower of the two, with the same
absolute rates for both budgets.

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3080 12 GB (WSL2, driver 610.88) |
| engine | vLLM 0.34.0, V1, chunked prefill on, prefix caching off, FCFS, no speculative decoding |
| model | Qwen2.5-1.5B-Instruct, bf16, revision `989aa79` |
| KV cache | pinned at 4 GiB = 149,760 tokens for both budgets |
| sampling | temperature 0, max 64 output tokens, no `ignore_eos` |

Before any measurement, the design, outcomes and decision rules were written down in
`protocol.md`. Its configuration was hash-frozen. Two deviations are recorded there:

* the full pilot was skipped;
* a client timing bug forced a restart of the whole matrix under protocol v2. None of
  the data from before the restart is used.

## What happened

### 1. The tail explodes, but only once the burst exceeds capacity

![P95 TTFT of short probes during exposure](figures/fig3_p95_ttft.png)

P95 TTFT of the 80 short probes in the exposure phase, in seconds. Each range is the
minimum to maximum over three seed blocks.

| load | budget | A distributed | B clustered | C shuffled | B ÷ A |
|---|---|---|---|---|---|
| high (71 %) | 512 | 1.4–1.7 | 27.6–31.5 | 1.9–2.2 | 16–22× |
| high (71 %) | 2048 | 1.1–1.5 | 18.6–21.7 | 1.5–1.7 | 13–19× |
| low (35 %) | 512 | 1.2–1.5 | 1.3–1.6 | 1.3–1.7 | 0.8–1.1× |
| low (35 %) | 2048 | 0.9–1.3 | 1.0–1.3 | 1.2–1.6 | 0.8–1.2× |

At high load the effect appeared in every block. A two-stage bootstrap over seed blocks
and probe questions puts the B/A ratio between 15.9× and 23.9× at budget 512, and
between 12.3× and 19.4× at 2048. With three blocks these intervals are coarse.

At low load nothing stands out: two blocks lean one way and one the other. The
difference between the two loads is not mysterious. At 35 % load, even the clustered
minute only reached about 62 % of capacity, so no queue could build.

A random order (C) was slightly but consistently worse than even spacing at high load:
1.17–1.40×, at most 0.6 s, and no deadline misses.

### 2. Same answers, delivered later

The probes' answers were **byte-identical** in all three arms: 0 of 1,680 matched
probe answers differ. Their accuracy (exact match 0.443, F1 0.515) is therefore the
same everywhere. What changed is *when* they arrived.

The table below counts correct probe answers delivered within the 6 s deadline. The
denominator is all 140 probes of a run, including 20 baseline probes that could not be
affected. High load:

| budget | A distributed | B clustered | correct answers lost |
|---|---|---|---|
| 512 | 61–63 | 48–50 | 12–13 per run (19–21 % of A's) |
| 2048 | 61–63 | 50–52 | 10–11 per run (16–18 % of A's) |

* Every lost answer was a correct answer that arrived late.
* In B, 16–18 of the 80 exposure probes and 7–12 of the 40 recovery probes missed the
  deadline. No baseline probe did.
* Neither A nor C lost a single probe answer. At low load, no arm did.

The background requests behaved differently. A few of their outputs did change between
arms: up to 3–4 per block. Greedy decoding does not promise identical outputs when the
batch composition differs. Output token totals therefore differed by up to 25 tokens
per run. We only claim equal *input* tokens.

### 3. It is the queue

![Server-reported split of probe TTFT](figures/fig6_probe_ttft_decomposition.png)

vLLM 0.34 reports, per request, two durations:

* the time in the scheduler's queue;
* the time from first scheduling to first token.

vLLM calls the second one "prefill time". It also includes time spent sharing engine
steps with other requests' chunks, so it is not pure GPU compute.

At the P95, B's probes waited 29.6 s in the queue at budget 512 and 19.7 s at 2048. The
first-scheduled-to-first-token time stayed at 0.6–0.8 s, much like A and C.

Percentiles of parts do not add up, so we also looked at individual requests. This was
a post hoc check. In each B run, the probe that *is* the P95 spent 95–98 % of its TTFT
in the queue: for example 27.0 s of 27.6 s. Its own processing took 0.5–0.8 s.

The engine never ran short of KV-cache memory (peak use < 40 %), and its preemption
counter never moved. The tail is pure waiting.

![Timeline of one high-load block at budget 512](figures/fig2_timeline_high_b512.png)

The timeline shows the same thing in time. Once B's long prompts start arriving
back to back (top row), the number of waiting requests climbs almost linearly to about
30 (third row). The probes' TTFT (second row) rises from under a second to about
30 seconds. It falls back only when the queue has drained, about 40 seconds after the
last long prompt arrived.

In A and C the queue never holds more than a handful of requests.

### 4. How long until things are normal again?

We measured from the moment the last long prompt arrives, which is the same planned
instant in every arm. In B at high load:

* the server's waiting queue was first empty after **41–44 s** (budget 512) or
  **28–30 s** (budget 2048);
* the last probe that had to wait in the queue arrived 38–42 s and 25–29 s after that
  moment, respectively;
* in A and C the queue was empty within half a second.

Our predeclared recovery metric is stricter. It requires the median probe TTFT to be
within 10 % of the run's own baseline for three consecutive 12-second windows, and it
reports the time of confirmation. For B it gave 72 s, 84 s and "not within 120 s" at
budget 512, and 60, 72 and 96 s at 2048.

But it also gave A and C values up to 120 s, and one censored run, even though they had
no queue at all. We looked into this after the fact.

The probe-only phases on this machine are noisier than our shortened calibration had
suggested. One reason is that the GPU clocks down after about 2 seconds of idleness,
which makes the next prompt prefill at roughly 55–60 % speed. As a result, 9 % of quiet
windows sit above the 10 % tolerance by chance.

At the looser tolerances of 25 % and 50 %, which were also predeclared, A and C confirm
recovery at the earliest possible point (36 s) in nearly every run, while B needs
60–84 s. We report the strict metric as defined and flag it as noise-limited. The
queue-drain times are the clearer answer here.

### 5. A larger per-step token budget helps, by more than you might expect

Going from `max_num_batched_tokens` 512 to 2048 cut B's P95 by 31–33 % (for example
27.6 → 18.6 s) and the queue-drain time by the same amount. The direction matches
vLLM's tuning guide ("Higher values achieve better time to first token") [2].

The size is the interesting part, because the engine was only about 13 % faster. We
did a post hoc calculation with request-level progress to see why:

* While saturated, the engine processed 10.9–11.1k input tokens/s at budget 512 and
  12.3–12.4k at 2048.
* The clustered minute brings in 17.6k tokens/s. The *excess* over service therefore
  shrinks by 21 % at 2048, and so does the backlog it leaves: about 405k vs 315k tokens
  when the last long prompt arrives.
* That smaller backlog also drains 15 % faster.
* Together: about 31 % less time in the queue, which is what we measured.

The same arithmetic predicts the observed queue-drain times to within about a second
in all six clustered runs.

![Request-level backlog, post hoc](figures/posthoc/figP1_backlog_high_load.png)

The larger budget is not free. Requests that did not queue saw a slightly longer
first-scheduled-to-first-token time at 2048: P95 of 0.71–0.79 s vs 0.56–0.58 s. On this
setup, that cost was small next to the backlog it saved.

### 6. The median trap

During exposure at high load, B had the *lowest* median TTFT of the three arms:
0.35–0.38 s, against 0.37–0.52 s for A. That was even below the baseline median of
0.47–0.57 s. Two things cause it.

* **Where the long prompts are.** In B, the first three minutes of exposure contain no
  long prompts at all, so most probes never meet one.
* **GPU clocks.** On this GPU, a busy stretch keeps the clocks high, while the sparse
  baseline lets them drop between probes.

Neither has anything to do with clustering being good. A dashboard showing median
latency and tokens per second would have rated B as the healthiest arm.

## What we would take from this

These are observations from one setup, not general rules.

* **Watch short-window token arrival rates, not just averages.** At 71 % average load,
  one minute above capacity produced a 30-second tail. At 35 % it produced nothing. The
  boundary between the two was not measured.
* **Report tails and deadline attainment next to medians.**
* **Measure open loop, from the planned send time.** A closed-loop benchmark, or one
  that measures from the actual send, can hide queueing. vLLM's own
  `--probe-request-rate` option in `vllm bench serve` exists for exactly this kind of
  interference measurement [10].
* **Mitigations worth testing (we did not):**
  * scheduling policies that do not serve strictly in arrival order, such as priority
    or shortest-remaining-prefill-first proposals [6];
  * capping how much of a step one long prompt may take
    (`--long-prefill-token-threshold`; see [5] for a current caveat);
  * smoothing long-prompt admission upstream.

## Limitations

* **One setup.** One consumer GPU under WSL2, one small model, one task, one vLLM
  release with its default FCFS scheduler and no per-request prefill cap. FlashInfer
  kernels were not available, so vLLM used FLASH_ATTN. Other setups can behave
  differently.
* **Few blocks.** Three seed blocks per condition. The 80 exposure probes replay 34
  distinct questions. Uncertainty intervals are coarse.
* **Untested range.** Only two loads and one burst shape were tested.
* **Shortened pilot.** No full-length pilot was run. That is why the strict recovery
  tolerance turned out to sit inside the noise.
* **Input tokens only.** Only input tokens are controlled. Outputs, and so total
  tokens, differ slightly between arms.
* **Natural lengths.** Short and long requests are different questions. This is about
  temporal arrangement, not the causal effect of adding tokens to one question.

## Reproduce

Everything is in the repository: code, frozen protocol, raw request and server logs,
tables and figures. The main path:

```bash
uv sync
uv run python scripts/04_calibrate.py calibrate    # then summarize / derive / apply, see README
uv run python scripts/06_build_traces.py --stage main
uv run python scripts/07_run.py --stage main      # ~4.5 h on an RTX 3080
uv run python scripts/08_analyze.py --stage main
uv run python scripts/09_plot.py --stage main
uv run python scripts/10_posthoc.py --stage main  # post hoc diagnostics
```

Detailed results, with every number traced to a table: `analysis.md`. Design and
deviations: `protocol.md`. Prior work: `related_work.md`.

## References

1. A. Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI 2024. https://www.usenix.org/conference/osdi24/presentation/agrawal
2. vLLM Team. *Optimization and Tuning* (v0.34.0 docs). https://docs.vllm.ai/en/v0.34.0/configuration/optimization/
3. H. Liu et al. *Fairness-Aware and Latency-Controllable Scheduling for Chunked-Prefill LLM Serving.* arXiv:2606.09061, 2026. https://arxiv.org/abs/2606.09061
4. C. Hsieh et al. *FlowPrefill: Decoupling Preemption from Prefill Scheduling Granularity to Mitigate Head-of-Line Blocking in LLM Serving.* arXiv:2602.16603, 2026. https://arxiv.org/abs/2602.16603
5. vLLM issue #60476: `--long-prefill-token-threshold` no longer protects short requests behind a long prefill. https://github.com/vllm-project/vllm/issues/60476
6. vLLM RFC PR #58420: Shortest Remaining Prefill First (SRPF) policy with starvation aging. https://github.com/vllm-project/vllm/pull/58420
7. Y. Wang et al. *BurstGPT: A Real-World Workload Dataset to Optimize LLM Serving Systems.* KDD 2025. https://doi.org/10.1145/3711896.3737413
8. Y. Xiang et al. *ServeGen: Workload Characterization and Generation of Large Language Model Serving in Production.* NSDI 2026. https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen
9. Y. Bai et al. *LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding.* ACL 2024. https://aclanthology.org/2024.acl-long.172/
10. vLLM Team. *`vllm bench serve` argument reference* (v0.34.0 docs). https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/
