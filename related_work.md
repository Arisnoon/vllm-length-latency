# Related work and documentation notes

All sources were fetched on 2026-11-27. Citation keys refer to `references.bib`.
Markers: **[S]** = stated by the source; **[I]** = our inference, not stated by any source.
Quoted text is verbatim from the fetched page.

## 1. Established prior knowledge

**Iteration-level batching.** Orca schedules "at the granularity of iteration (instead of request)" so finished requests leave and new ones join between iterations [S] (`yu2022orca`). vLLM adds PagedAttention for KV-cache memory management [S] (`kwon2023vllm`).

**Prefill/decode interference, chunked prefill, token budget.** Sarathi-Serve "splits a prefill request into near equal sized chunks and creates stall-free schedules that adds new requests in a batch without pausing ongoing decodes" [S] (`agrawal2024sarathi`; precursor `agrawal2023sarathi`). Its batch order is: running decodes, then a partially completed prefill, then new requests within the leftover budget ("Only after all the running requests have been accommodated, we admit new requests") [S]. On the budget: "a smaller token budget is preferable because iterations with fewer prefill tokens have lower latency", but it "can result in excessive chunking of prefills" [S]. The paper uses budgets of 2048 (relaxed SLO) and 512 (strict SLO), reports median TTFT and P99 TBT, and notes that "chunked-prefills-only increases TTFT as prefill chunks are slightly inefficient" [S]. vLLM's docs link `agrawal2023sarathi` and `holmes2024deepspeed`.

**Alternatives to co-located chunking.** DistServe and Splitwise run the two phases on separate machines [S] (`zhong2024distserve`, `patel2024splitwise`); cluster-level systems address long contexts, KV-cache reuse, request migration and energy [S] (`wu2024loongserve`, `qin2025mooncake`, `sun2024llumnix`, `stojkovic2025dynamollm`).

**FCFS head-of-line (HoL) blocking and SJF-style scheduling.** FastServe says run-to-completion "suffers from head-of-line blocking" and uses input length to choose the initial queue of a skip-join MLFQ [S] (`wu2023fastserve`). Fu et al. say FCFS leads "to Head-Of-Line (HOL) blocking" and approximate SJF by ranking output lengths [S] (`fu2024efficient`). Related prediction, queueing and fairness work: `jin2023s3`, `shahout2024dont`, `patke2024queue`, `liu2024andes`, `kossmann2024gpu`, `sheng2024fairness`. These mainly address output-length uncertainty rather than prompt length [I].

**Workloads.** BurstGPT documents bursty request concurrency in Azure OpenAI traces [S] (`wang2025burstgpt`). ServeGen's findings include "The short-term arrival of LLM requests is often bursty" and "The input and output length distributions shift dynamically and independently over time, leading to diverse load fluctuations for prefill and decoding", shown across periods of a day [S] (`xiang2026servegen`). PecSched reports that in the Azure trace (`azure2023llmtrace`) "approximately 80% of inputs [are] shorter than 2K tokens" [S] (`zhang2024pecsched`). A one-year trace study finds "input length drives TTFT" and positively autocorrelated arrival bursts [S] (`nixon2026year`).

**Dataset.** LongBench-E is "a test set with a more uniform length distribution constructed by uniform sampling, with comparable amounts of data in the 0-4k, 4k-8k, and 8k+ length intervals"; its HotpotQA task (from `yang2018hotpotqa`) is multi-document QA scored by F1, with 100 samples per interval [S] (dataset card `zaiorg2023longbenchdata`; paper `bai2024longbench`). Those lengths are word counts ("Python's split function"), not tokens [S]. Code is MIT-licensed (`thudm2023longbenchrepo`); the dataset card declares no license field.

## 2. Closest related work

**Short requests behind long prompts in chunked-prefill engines. This overlaps directly with our mechanism.**

- `liu2026fairness`: "once a long prompt reaches the head of the queue, it may repeatedly consume the residual prefill budget across multiple rounds. Short prompts arriving behind it can therefore experience long TTFT" [S]. It compares FCFS with an aging policy on a Sarathi-Serve-based system (plus a vLLM-Ascend port), with 100 or 200 ShareGPT requests at a fixed 0.1 s inter-arrival interval, reports mean and P95 TTFT, and varies chunk size (256/512/1024) [S].
- `hsieh2026flowprefill` (built on vLLM 0.11.2): fixed chunking is a dilemma because "smaller chunks enhance responsiveness but incur higher kernel launch overheads and lower throughput; conversely, larger chunks optimize throughput but exacerbate HoL blocking" [S].
- Other proposals that reorder, separate or re-chunk prefill work: `zhang2024pecsched`, `she2026laps`, `ikram2025ascendra`, `wang2026taming`, `liu2026quartz`, `song2026deadline`.
- vLLM project threads: PR `joerunde2025partial` reports that small-prompt requests "quickly pile up in a giant queue when a small number of large-prompt requests are submitted" [S]. Issue `rnxrx2026threshold` measures a 1-token request sent 10 s after a 262,144-token prompt on v0.31.0 and v0.29.0 [S]. RFC PR `devtyagi2026srpf` reports short-request TTFT p99 of 5,983.5 ms under `fcfs` versus 1,799.2 ms under its SRPF policy (A10G, 3,917 short and 185 long requests) [S].
- Tooling: `vllm bench serve --probe-request-rate` already implements fixed-rate probe requests for measuring interference (Section 3).

**Token budget (512 vs 2048).** Besides Sarathi-Serve, `verma2026inference` sweeps `max_num_batched_tokens` on vLLM 0.23 with a homogeneous random 512-in/128-out workload: going from 512 to 2,048 lowered Qwen3-8B mean TTFT (103.2 to 71.7 ms) but raised Qwen3-32B mean TTFT (4,505 to 9,378 ms) [S].

**Temporal clustering of long prompts.** The workload studies above characterize arrival burstiness and length drift across hours; `song2026deadline` evaluates a "bursty" two-state arrival process [S]. In the sources we fetched we did not find an experiment that fixes the request multiset and arrival timestamps and changes only which request occupies which slot. That describes our search (seven queries plus the listed fetches), not the literature as a whole.

**Recovery after a burst.** `ramesh2026fluidpd`: "TTFT exceeds its SLO as the prefill queue builds, and stays high after demand falls because new requests wait behind the backlog" [S]. `anwar2026controlled` attributes a near-saturation latency gap to queue growth that "scales with the length of the benchmark run" [S, abstract only].

**Positioning [I].** The HoL mechanism, the budget trade-off and probe-based measurement are already documented. Our study is a controlled replication and extension on one GPU and one vLLM version, adding an arrangement-only contrast and a recovery-time measurement.

## 3. What the vLLM 0.34 docs say

Version-specific pages under `/en/v0.34.0/` exist and resolve (HTTP 200). For the optimization page, `/en/stable/` currently serves the same text.

**Chunked prefill and `max_num_batched_tokens`** — https://docs.vllm.ai/en/v0.34.0/configuration/optimization/ (`vllm2026optimization`)

- "In V1, chunked prefill is enabled by default whenever possible. With chunked prefill enabled, the scheduling policy prioritizes decode requests. It batches all pending decode requests before scheduling any prefill operations. When there are available tokens in the `max_num_batched_tokens` budget, it schedules pending prefills. If a pending prefill request cannot fit into `max_num_batched_tokens`, it automatically chunks it."
- "Smaller values (e.g., 2048) achieve better ITL because there are fewer prefills slowing down decodes." / "Higher values achieve better time to first token (TTFT) as you can process more prefill tokens in a batch." / "For optimal throughput, we recommend setting `max_num_batched_tokens > 8192` especially for smaller models on large GPUs."
- The Chunked Prefill section is identical in `/en/latest/`.
- The API page shows `DEFAULT_MAX_NUM_BATCHED_TOKENS: ClassVar[int] = 2048`, with the caveat "In real usage, this should be set in `EngineArgs.create_engine_config`" (`vllm2026schedulerconfig`). Set the value explicitly in every arm.

**Scheduler flags** — https://docs.vllm.ai/en/v0.34.0/cli/serve/ (`vllm2026servecli`)

- `max_num_partial_prefills` and `max_long_partial_prefills` **are not documented in v0.34.0**. They are in the v0.26.0 API page and absent from v0.27.0 onward; the v0.27.0 release notes say "Removed the no-longer-supported `max_num_partial_prefills` and `max_long_partial_prefills` arguments (#49244)" (`vllm2026release027`, `nicklucche2026remove`). They were V0-scheduler features (`joerunde2025partial`, `eransh2025partial`, `dmitriishubin2026partial`).
- `--long-prefill-token-threshold` (default `0`): "For chunked prefill, a request is considered long if the prompt is longer than this number of tokens. 0 disables the cap (default). Ignored when chunked prefill is disabled. The cap is not applied when the request is the only one in the batch, since there is no other request for it to starve." The last sentence first appears in the v0.31.0 docs (`robertgshaw2026soften`). Open issue `rnxrx2026threshold` reports that since v0.31.0 the cap engages about two chunks late; the proposed fix `heyufeng2026schedule` was unmerged when accessed. `--long-prefill-token-threshold-adaptive` (default `False`) was added by `robertgshaw2026adaptive`.
- `--scheduling-policy` (default `fcfs`), verbatim: `"fcfs" means first come first served, i.e. requests are handled in order of arrival.` and `"priority" means requests are handled based on given priority (lower value means earlier handling) and time of arrival deciding any ties).`
- Other documented knobs touching prefill admission: `--prefill-schedule-interval`, `--max-num-queued-tokens` ("a TTFT QoS mechanism"), `--max-num-active-seqs`, `--scheduler-reserve-full-isl`, `--async-scheduling`.
- Source reading [I] (`vllm2026schedulersrc`): `Scheduler.schedule()` serves RUNNING requests in list order while `token_budget > 0`, then WAITING requests only if budget remains. With threshold `0`, a partly prefilled long prompt can therefore absorb the remaining budget for several steps. We did not trace how decode-first ordering is enforced.

**Metrics** — https://docs.vllm.ai/en/v0.34.0/usage/metrics/ and https://docs.vllm.ai/en/v0.34.0/design/metrics/ (`vllm2026prodmetrics`, `vllm2026metricsdesign`)

- Names as documented: `vllm:num_requests_running`, `vllm:num_requests_waiting`, `vllm:num_requests_waiting_by_reason`, `vllm:kv_cache_usage_perc`, `vllm:num_preemptions`, `vllm:request_num_preemptions`, `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds`, `vllm:request_decode_time_seconds`, `vllm:request_inference_time_seconds`, `vllm:time_to_first_token_seconds`, `vllm:inter_token_latency_seconds`, `vllm:request_time_per_output_token_seconds`, `vllm:e2e_request_latency_seconds`, `vllm:iteration_tokens_total`, `vllm:prompt_tokens`, `vllm:generation_tokens`, `vllm:admission_rejections`.
- Definitions: "Queue interval - between `QUEUED` and most recent `SCHEDULED`"; "Prefill interval - between most recent `SCHEDULED` and the subsequent first `NEW_TOKENS`". Server-side TTFT is computed "relative to when the request was first received by the frontend (`arrival_time`)".
- The two pages disagree on one counter name (`vllm:admission_rejections` vs `vllm:admission_rejections_total`); read exact names from the live `/metrics` output.

**Benchmark CLI** — https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/ and https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/ (`vllm2026benchcli`, `vllm2026benchserve`)

- "`vllm bench serve` measures latency at the benchmark client". "Time to first token (TTFT) is the time from sending a request to receiving its first streamed output." "Inter-token latency (ITL) records the time between consecutive streamed outputs." TPOT = (end-to-end latency - TTFT) / (number of output tokens - 1), "calculated once per request".
- `--percentile-metrics` accepts "ttft", "tpot", "itl", "e2el", "client_queue_time", "e2el_including_client_queue" (default "ttft,tpot,itl"); `--metric-percentiles` defaults to "99", so P95 must be requested. E2EL has no separate definition there; "With a finite `--request-rate`, `e2el_including_client_queue` reports schedule-relative end-to-end latency". The documented TTFT is send-relative, unlike our schedule-relative TTFT [I].
- Probes: "Setting `--probe-request-rate` to a positive value sends single-token text-only probe requests at that rate (requests per second) alongside the main workload. Probes bypass `--max-concurrency` and their latency is reported separately, so the probe percentiles directly measure the interference that the main workload inflicts on unrelated requests."
- With `--enable-per-request-metrics` on the server: "`server_queue_times` measures server scheduler waiting time, while `server_ttfts` measures time from scheduling to first token generation."

## 4. What is our experimental design (not a claim of novelty)

What is ours is the *experimental design*, not the mechanism. The mechanism (short
requests waiting behind chunked long prefills under FCFS) is documented above.

* **Arrangement-only contrast.** Each matched block replays one fixed multiset of
  natural-length LongBench-E `hotpotqa_e` requests (short ≤ 6,000 prompt tokens,
  long ≥ 14,000; no text edited) at one fixed set of planned arrival times. The three
  arms differ only in which background request occupies which background slot:
  long prompts spread evenly (A), back to back at the end of the exposure phase (B),
  or in a seeded shuffle (C). Total input tokens, the length histogram, the probe
  schedule and the last long arrival are identical by construction and re-checked
  from the logs. The prior work above varies policy, chunk size or load; we hold the
  load fixed and vary only *when* the long prompts arrive.
* **Open-loop replay with schedule-relative latency.** Requests are fired at planned
  times with no client concurrency limit; TTFT is measured from the planned send time,
  so client-side delay cannot hide queueing.
* **Recovery as a measured, censorable quantity.** Time from the scheduled arrival of
  the last long prompt until the median length-adjusted probe TTFT is back within a
  pre-specified tolerance of the run's own baseline for three consecutive windows,
  right-censored at the horizon. `ramesh2026fluidpd` states that TTFT stays high after
  a burst; we measure how long, on one setup.
* **Setup.** vLLM 0.34.0 (V1, chunked prefill on, prefix caching off, KV cache pinned
  at 4 GiB = 149,760 tokens for both budgets), Qwen2.5-1.5B-Instruct in bf16, one
  RTX 3080 12 GB under WSL2. 3 arms × 2 budgets (`max_num_batched_tokens` 512, 2048)
  × 2 loads (35 % and 71 % of measured capacity) × 3 seed blocks = 36 runs.

Relation to prior work: a controlled replication of the HoL effect on one consumer
GPU and one vLLM release, extended with the arrangement-only contrast and a recovery
measurement. It is not a new scheduler and makes no claim beyond this setup.

## 5. Verification log

All rows fetched 2026-11-27. "DOI record" means the publisher-deposited record returned by `https://doi.org/<DOI>` with `Accept: application/x-bibtex`; the publisher landing page itself was not opened.

| Source (key) | URL fetched | Date | Status |
|---|---|---|---|
| `agrawal2024sarathi` | https://www.usenix.org/conference/osdi24/presentation/agrawal ; https://arxiv.org/html/2403.02310 | 2026-11-27 | verified (title, authors, pages 117-134 on USENIX; quotes from arXiv HTML v3) |
| `agrawal2023sarathi` | https://arxiv.org/abs/2308.16369 | 2026-11-27 | verified (arXiv record only) |
| `holmes2024deepspeed` | https://arxiv.org/abs/2401.08671 | 2026-11-27 | verified (arXiv record only) |
| `yu2022orca` | https://www.usenix.org/conference/osdi22/presentation/yu | 2026-11-27 | verified |
| `kwon2023vllm` | https://doi.org/10.1145/3600006.3613165 ; https://arxiv.org/abs/2309.06180 | 2026-11-27 | verified via DOI record + arXiv ("SOSP 2023" comment). DOI record gives "Gonzalez, Joseph"; arXiv gives "Joseph E. Gonzalez" |
| `zhong2024distserve` | https://www.usenix.org/conference/osdi24/presentation/zhong-yinmin | 2026-11-27 | verified |
| `patel2024splitwise` | https://doi.org/10.1109/ISCA59077.2024.00019 ; https://arxiv.org/abs/2311.18677 | 2026-11-27 | verified via DOI record + arXiv |
| `wu2024loongserve` | https://doi.org/10.1145/3694715.3695948 ; https://arxiv.org/abs/2404.09526 | 2026-11-27 | verified via DOI record + arXiv |
| `sun2024llumnix` | https://www.usenix.org/conference/osdi24/presentation/sun-biao | 2026-11-27 | verified |
| `qin2025mooncake` | https://www.usenix.org/conference/fast25/presentation/qin | 2026-11-27 | verified |
| `stojkovic2025dynamollm` | https://arxiv.org/abs/2408.00741 ; https://doi.org/10.1109/HPCA61900.2025.00102 | 2026-11-27 | verified via arXiv (DOI shown) + DOI record |
| `wu2023fastserve` | https://arxiv.org/abs/2305.05920 | 2026-11-27 | partially verified: arXiv record only; a Crossref title search returned no venue record, so none is claimed |
| `fu2024efficient` | https://proceedings.neurips.cc/papers/search?q=Efficient+LLM+Scheduling+by+Learning+to+Rank ; https://proceedings.neurips.cc/paper_files/paper/2024/file/6c8985579293e0209bdaa4f21bb1d237-Bibtex-Conference.bib ; https://arxiv.org/abs/2408.15792 | 2026-11-27 | verified (NeurIPS 2024, vol. 37, pp. 59006-59029). The abstract-page URL in the bib entry is the link shown in the search result; that page itself was not opened |
| `jin2023s3` | https://proceedings.neurips.cc/papers/search?q=Increasing+GPU+Utilization+during+Generative+Inference+for+Higher+Throughput ; https://proceedings.neurips.cc/paper_files/paper/2023/file/3a13be0c5dae69e0f08065f113fb10b8-Bibtex-Conference.bib ; https://arxiv.org/abs/2306.06000 | 2026-11-27 | verified (NeurIPS 2023, vol. 36, pp. 18015-18027). Abstract-page URL as above: linked from the search result, not opened |
| `sheng2024fairness` | https://www.usenix.org/conference/osdi24/presentation/sheng | 2026-11-27 | verified |
| `patke2024queue` | https://doi.org/10.1145/3698038.3698523 ; https://arxiv.org/abs/2407.00047 | 2026-11-27 | verified via DOI record; the arXiv page shows a truncated DOI (`10.1145/3698038.369852`) |
| `liu2024andes` | https://arxiv.org/abs/2404.16283 | 2026-11-27 | partially verified: arXiv record only; no venue found or claimed |
| `zhang2024pecsched` | https://arxiv.org/abs/2409.15104 | 2026-11-27 | verified (arXiv record, abstract) |
| `kossmann2024gpu` | https://arxiv.org/abs/2410.17840 | 2026-11-27 | verified (arXiv record, abstract) |
| `shahout2024dont` | https://arxiv.org/abs/2410.01035 | 2026-11-27 | verified (arXiv record, abstract); venue not checked |
| `ikram2025ascendra` | https://arxiv.org/abs/2504.20828 | 2026-11-27 | verified (arXiv record, abstract) |
| `she2026laps` | https://arxiv.org/abs/2601.11589 | 2026-11-27 | verified (arXiv record, abstract) |
| `hsieh2026flowprefill` | https://arxiv.org/abs/2602.16603 ; https://arxiv.org/html/2602.16603 | 2026-11-27 | verified (arXiv record, full-text quotes) |
| `wang2026taming` | https://arxiv.org/abs/2605.02329 | 2026-11-27 | partially verified: abstract only |
| `liu2026fairness` | https://arxiv.org/abs/2606.09061 ; https://arxiv.org/html/2606.09061 | 2026-11-27 | verified (arXiv record, full-text quotes) |
| `song2026deadline` | https://arxiv.org/abs/2609.07883 ; https://arxiv.org/html/2609.07883 | 2026-11-27 | verified (arXiv record; workload description from full text) |
| `liu2026quartz` | https://aclanthology.org/2026.findings-acl.1888/ and `.bib` | 2026-11-27 | verified |
| `ramesh2026fluidpd` | https://arxiv.org/abs/2610.06917 ; https://arxiv.org/html/2610.06917 | 2026-11-27 | verified (arXiv record, full-text quote) |
| `xiang2026servegen` | https://www.usenix.org/conference/nsdi26/presentation/xiang-servegen ; https://arxiv.org/html/2505.09999 | 2026-11-27 | verified (USENIX: 8 authors, pp. 1845-1859; findings quoted from arXiv HTML v3, whose record lists 6 authors) |
| `wang2025burstgpt` | https://api.crossref.org/works?query.bibliographic=BurstGPT%3A+A+Real-world+Workload+Dataset+to+Optimize+LLM+Serving+Systems&rows=4 ; https://arxiv.org/abs/2401.17644 | 2026-11-27 | verified via Crossref record (KDD 2025 V.2, pp. 5831-5841) + arXiv abstract; ACM landing page not opened |
| `azure2023llmtrace` | https://raw.githubusercontent.com/Azure/AzurePublicDataset/master/AzureLLMInferenceDataset2023.md | 2026-11-27 | verified (description text only; data not downloaded) |
| `nixon2026year` | https://arxiv.org/abs/2608.13573 ; https://arxiv.org/html/2608.13573 | 2026-11-27 | verified (arXiv record, section headings and text) |
| `verma2026inference` | https://arxiv.org/abs/2611.10845 ; https://arxiv.org/html/2611.10845 | 2026-11-27 | verified (arXiv record; numbers read from the HTML full text). Self-published book |
| `anwar2026controlled` | https://arxiv.org/abs/2611.05991 | 2026-11-27 | partially verified: abstract only |
| `bai2024longbench` | https://aclanthology.org/2024.acl-long.172/ and `.bib` | 2026-11-27 | verified |
| `yang2018hotpotqa` | https://aclanthology.org/D18-1259/ and `.bib` | 2026-11-27 | verified |
| `zaiorg2023longbenchdata` | https://huggingface.co/datasets/zai-org/LongBench/raw/main/README.md | 2026-11-27 | verified (card text). No license field in the card front matter |
| `thudm2023longbenchrepo` | https://raw.githubusercontent.com/THUDM/LongBench/main/README.md ; https://raw.githubusercontent.com/THUDM/LongBench/main/LICENSE ; https://api.github.com/repos/THUDM/LongBench | 2026-11-27 | verified (MIT). Top-level README is now LongBench v2; the v1 README under `LongBench/` was not opened |
| `vllm2026optimization` | https://docs.vllm.ai/en/v0.34.0/configuration/optimization/ (also `/en/latest/`, `/en/stable/`) | 2026-11-27 | verified; all three resolve; `/stable/` body identical to v0.34.0 |
| `vllm2026servecli` | https://docs.vllm.ai/en/v0.34.0/cli/serve/ (also `/en/latest/cli/serve/`) | 2026-11-27 | verified; `/latest/` adds `--async-scheduling-depth`, `--max-async-kv-loads-per-step`, `--pp-microbatch-min-tokens`, `--encoder-cache-size` |
| `vllm2026schedulerconfig` | https://docs.vllm.ai/en/v0.34.0/api/vllm/config/scheduler/ (same path also fetched for v0.20.2, v0.22.0, v0.24.0, v0.26.0, v0.27.0, v0.28.0, v0.29.0, v0.30.0, v0.31.0, v0.32.0, v0.33.0) | 2026-11-27 | verified. `max_num_partial_prefills` present through v0.26.0, absent from v0.27.0 |
| `vllm2026benchcli` | https://docs.vllm.ai/en/v0.34.0/benchmarking/cli/ (also `/en/latest/`) | 2026-11-27 | verified; latency-metric, probe and load-pattern sections identical in `/latest/` |
| `vllm2026benchserve` | https://docs.vllm.ai/en/v0.34.0/cli/bench/serve/ (also `/en/latest/`) | 2026-11-27 | verified |
| `vllm2026prodmetrics` | https://docs.vllm.ai/en/v0.34.0/usage/metrics/ (also `/en/latest/`) | 2026-11-27 | verified; `/latest/` adds two unrelated metrics |
| `vllm2026metricsdesign` | https://docs.vllm.ai/en/v0.34.0/design/metrics/ (also `/en/latest/`) | 2026-11-27 | verified; body identical in `/latest/` |
| `vllm2026release034` | https://github.com/vllm-project/vllm/releases/tag/v0.34.0 | 2026-11-27 | verified (published 2026-11-16). No release-note line on chunked prefill, the long-prefill threshold, or probe requests was found |
| `vllm2026release027` | https://github.com/vllm-project/vllm/releases/tag/v0.27.0 | 2026-11-27 | verified (published 2026-08-10) |
| `vllm2026schedulersrc` | https://raw.githubusercontent.com/vllm-project/vllm/v0.34.0/vllm/v1/core/sched/scheduler.py | 2026-11-27 | partially verified: `schedule()` budget logic read; decode-ordering not traced |
| `joerunde2025partial`, `eransh2025partial`, `dmitriishubin2026partial`, `nicklucche2026remove`, `robertgshaw2026soften`, `robertgshaw2026adaptive`, `devtyagi2026srpf`, `rnxrx2026threshold`, `heyufeng2026schedule` | https://api.github.com/repos/vllm-project/vllm/issues/{10235, 21674, 39737, 49244, 57951, 58459, 58420, 60476, 60485} | 2026-11-27 | verified (title, login, state, dates, first post). Benchmark numbers in these threads are contributors' own reports, not reproduced by us |
| DigitalOcean article "When your vLLM p99 ..." (not cited) | https://www.digitalocean.com/community/conceptual-articles/when-your-vllm-p99 ; https://www.digitalocean.com/community/tutorials/when-your-vllm-p99 | 2026-11-27 | could not verify: both URLs (slugs as truncated in search results) failed with connection resets; seen only as a search snippet, so not used |
| ACM/IEEE landing pages for the DOI-record rows (not cited separately) | not fetched | 2026-11-27 | not opened; DOI records used instead |
| Staggered Batch Scheduling (arXiv:2512.16134), "Revisiting SLOs and SLMs" (arXiv:2410.14257), vLLM RFC #69635 (not cited) | arXiv abs pages; GitHub API | 2026-11-27 | fetched and confirmed to exist; judged peripheral and left out of the bibliography |
