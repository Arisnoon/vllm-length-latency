# tests/

Unit tests for `src/lenlat/` and `scripts/compress_raw_logs.py`, plus one end-to-end test
of the whole harness against a fake vLLM server. No test needs a GPU.

## Running

```bash
uv run pytest -q                              # all 74 tests, about 2 minutes
uv run pytest -q tests/test_traces.py         # one file
uv run pytest -q -k recovery                  # tests whose name (or file name) matches
uv run pytest -q -rs                          # also list skipped tests and why
```

`pyproject.toml` sets `testpaths = ["tests"]` and `asyncio_mode = "auto"`, so the
`async def` tests run under pytest-asyncio without markers.

Tests write only to pytest's temporary directories. Nothing in `runs/`, `results/`,
`figures/` or `configs/` is changed: `test_calibration_rules.py` rewrites a copy of
`configs/study.yaml` in `tmp_path`, never the original. Inputs are synthetic or come
from the fake server, so no number produced here is an experimental result.

## What each file covers

| File | Tests | Covers |
|---|---|---|
| `test_calibration_rules.py` | 5 | the mechanical calibration rules (protocol.md §6) on made-up summaries: `derive` (common capacity, probe period, loads, window, deadline, output cap), `apply-derived` and `apply-check` (step-down ladder, give-up, tolerances) on a config copy, and the capacity-burst mix |
| `test_evaluator.py` | 7 | scoring: the vendored LongBench QA-F1 stays byte-identical to upstream `metrics.py`; F1 normalisation, max over references, raw-response F1, first-line EM, failures score zero |
| `test_figures.py` | 2 | figure-helper edge cases: a miss (+inf) pinned and labelled on a log axis; censored runs counted above the horizon in median labels and drawn hollow |
| `test_integration_fake_server.py` | 2 | end to end on `fake_vllm.py`: trace building → open-loop replay → telemetry side-car → scoring → per-run summary → matched-block tables → all predeclared figures |
| `test_plan_and_analysis.py` | 6 | the counterbalanced execution plan (36 runs, contiguous sessions, arm positions, budget order) and the paired / aggregate effects, two-stage bootstrap and budget × arm interaction |
| `test_posthoc.py` | 4 | post hoc helpers: request-level backlog, integer deadline counts and paired losses, decomposition of the P95 probe, output identity across arms |
| `test_recovery.py` | 14 | percentiles and medians with misses as +inf; the recovery-time metric (confirmation time, relapse, right-censoring, sparse windows, tolerance boundary); the baseline length model and length adjustment |
| `test_sse_and_client.py` | 8 | SSE line parsing and first-token detection, then the replay client against an in-process aiohttp server: open-loop dispatch, failures and timeouts recorded and never retried, busy-poll mode |
| `test_telemetry.py` | 5 | Prometheus parsing, delta-encoded telemetry files with forward fill, reading a gzipped twin under the plain name, and `scripts/compress_raw_logs.py` on a scratch tree |
| `test_tokenizer_alignment.py` | 5 | prompt integrity (template fields, untouched full-text prompts, hashes), manifest token counts against the local tokenizer, group / split / role consistency, and the recorded server tokenizer check |
| `test_traces.py` | 16 | trace invariants: same requests, tokens and timestamps in every arm, counts and phases, arm shapes, the terminal long request, determinism, jitter bounds, and that the invariant checker rejects seven kinds of tampering |

`fake_vllm.py` holds no tests; it is the fake server described next.

## The fake server (`fake_vllm.py`)

A small aiohttp app that stands in for a vLLM OpenAI-compatible server. The integration
test starts it as a subprocess on a free local port:

```bash
python tests/fake_vllm.py --port N --manifest data/manifest.jsonl --sec-per-token 2e-5 --budget 2048
```

Other options are `--out-tokens` (default 3) and `--decode-s` (default 0.002).

It emulates:

- **Engine:** one FCFS queue served one request at a time, with no batching or
  interleaving. Each request is prefilled in chunks of at most `--budget` tokens at
  `--sec-per-token` seconds per token, then streams `--out-tokens` tokens `--decode-s`
  apart. A prompt's length is the manifest's `n_prompt_tokens` for its SHA-256, or
  `len(text) // 4` if it is not in the manifest.
- **`GET /health`:** returns `ok`.
- **`GET /metrics`:** the `vllm:` series the harness reads, with vLLM's names and
  labels: requests running and waiting, KV-cache usage, preemptions (always 0),
  prompt and generation token totals, and queue and prefill time sums and counts.
- **`POST /tokenize`:** returns `count`, dummy `tokens` and `max_model_len` 20480.
- **`POST /v1/chat/completions` (non-streaming):** one JSON completion with `usage`.
  The warm-up requests use this.
- **`POST /v1/chat/completions` (streaming):** a role-only chunk first, one chunk per
  token, a finish chunk, then a usage chunk carrying vLLM-style per-request `metrics`
  (`queue_time_ms`, `time_to_first_token_ms`, `generation_time_ms`), then
  `data: [DONE]`.

It does not emulate a GPU, concurrent batching, preemption, `/v1/models` or real text:
the answers are `tok0 tok1 …`, so their quality scores mean nothing. Because the queue
is strict FCFS, back-to-back long prompts delay the probes behind them. The integration
test relies on that to check that arm B's probe P95 exceeds arm A's.

`test_sse_and_client.py` uses a separate in-process fake (`_fake_server`). For each
request tag it chooses the delay before the first token, the number of tokens, and
whether to answer normally, with HTTP 500, or with a stream that stops without
`[DONE]`.

## Skips and prerequisites

With the data manifest, the downloaded raw dataset and the model snapshot in place, all
74 tests pass with none skipped. In a fresh clone, run `scripts/01_fetch_sources.py` and
`scripts/02_fetch_model.py` first: `data/raw/longbench_extracted/` and `models/` are
git-ignored. The `skipif` / `importorskip` guards are:

| Missing | Skipped |
|---|---|
| `data/manifest.jsonl` | whole modules: `test_calibration_rules.py` (5), `test_integration_fake_server.py` (2), `test_tokenizer_alignment.py` (5) |
| the local tokenizer `models/Qwen--Qwen2.5-1.5B-Instruct@989aa7980e4c/tokenizer.json` (from `scripts/02_fetch_model.py`), or `transformers` not importable | `test_tokenizer_alignment.py::test_manifest_token_counts_match_local_tokenizer` |
| `data/tokenizer_alignment.json` (written by the GPU smoke checks in `scripts/04_calibrate.py`) | `test_tokenizer_alignment.py::test_server_tokenization_agreed_with_manifest` |
| `data/raw/longbench_github/LongBench/metrics.py` (from `scripts/01_fetch_sources.py`) | `test_evaluator.py::test_vendored_functions_are_byte_identical_to_upstream` |
| `matplotlib` not importable | `test_integration_fake_server.py::test_figures_render_from_the_run_logs` |

The skip checks only for `tokenizer.json`, but the test then loads the snapshot's
tokenizer files, including the chat template in `tokenizer_config.json`. No test loads
the model weights.

The extracted raw dataset `data/raw/longbench_extracted/hotpotqa_e.jsonl` has no skip
guard. It is git-ignored and recreated by `scripts/01_fetch_sources.py`. Tests that
rebuild prompts from it **error** instead of skipping when it is missing:

- `test_prompts_are_untouched_full_text` and
  `test_manifest_token_counts_match_local_tokenizer`, through the `examples` fixture;
- both tests in `test_integration_fake_server.py`, through `PromptStore`.

## No GPU

No test starts vLLM or uses CUDA:

- The end-to-end test talks to `fake_vllm.py`.
- The client tests talk to an in-process aiohttp server.
- The local-tokenizer test runs the tokenizer on the CPU.
- `test_server_tokenization_agreed_with_manifest` only reads the JSON record that an
  earlier GPU smoke check left in `data/`.

The servers bind to `127.0.0.1`, and nothing is downloaded during the tests.
