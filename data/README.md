# data/

The data manifest, the token profile it was selected from, and pinned sources. Built
by `scripts/03_prepare_data.py`.

| Path | Content | In git |
|---|---|---|
| `manifest.jsonl` | one row per LongBench-E `hotpotqa_e` example (300 rows). **Immutable**: `03_prepare_data.py manifest` refuses to overwrite it | yes |
| `manifest_meta.json` | SHA-256 of the manifest, the config hash at creation, selection rules, counts and median tokens per group, prompt-template hash, source-file hash | yes |
| `tokenizer_alignment.json` | check that the local tokenizer + chat template gives the same prompt token counts as the server's `/tokenize` (`n_checked`, `n_mismatch`, …) and as served `usage.prompt_tokens` | yes |
| `profile/` | token-length profile per task (`*_tokens.jsonl`, `summary.json`) used to fix the length thresholds before any latency was measured | yes |
| `raw/SOURCES.json` | URLs, pinned revisions and SHA-256 of every downloaded source file | yes |
| `raw/longbench_github/` | LongBench code and config files at a pinned commit (MIT licence file included) | yes |
| `raw/longbench_hf/data.zip`, `raw/longbench_extracted/` | the raw dataset; re-created by `scripts/01_fetch_sources.py` | **no** (git-ignored) |

## `manifest.jsonl` fields

| Field | Meaning |
|---|---|
| `dataset_id` | stable id derived from the source example |
| `row_index`, `task` | position in the source file and task name |
| `n_prompt_tokens` | prompt tokens after the model's chat template, generation prompt included. This is what the server prefills |
| `n_user_prompt_chars`, `dataset_length_field_words` | character count of the user prompt; the dataset's own `length` field (a word count, never used for selection) |
| `raw_text_sha256`, `prompt_sha256`, `rendered_chat_sha256` | hashes of the raw text, the filled prompt template and the rendered chat |
| `group` | `short` (≤ 6,000 tokens), `long` (≥ 14,000) or empty (excluded) |
| `split`, `role` | `calibration` (42 rows) or `evaluation` (129). Role is `calibration`, `probe` (34 short ids) or `background` (33 short + 62 long ids). Both are empty for excluded rows |
| `exclusion_reason` | why a row is not used (for example `between_length_thresholds`) |
| `answers`, `n_answers` | the short reference answers. They are read only by the scorer after a run and never put into a prompt |

Contexts and questions themselves are not stored in the repository. Prompts are rebuilt
from the downloaded raw data at run time by `lenlat.runner.PromptStore`. It asserts that
both `raw_text_sha256` and `prompt_sha256` still match, so any drift in the source text
stops the run.
