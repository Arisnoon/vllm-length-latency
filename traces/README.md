# traces/

The planned workloads. One trace says which request is sent when. Built
deterministically by `scripts/06_build_traces.py` from `data/manifest.jsonl` and
`configs/study.yaml`; nothing in a trace depends on a measurement.

```
traces/<stage>/                        stage = main | pilot
  s<seed>_<load>_<arm>.jsonl           one row per request, in schedule order
  s<seed>_<load>_<arm>.meta.json       phase boundaries, counts, last long arrival, rows hash
  index.json                           blocks, pools of dataset ids, config hash, manifest hash
```

Both budgets of a seed block replay the same trace. The three arms of a (seed, load)
block are asserted to be identical in everything except slot assignment
(`lenlat.traces.check_block_invariants`):

- the same request multiset;
- the same input-token sum and histogram, overall and per phase;
- the same planned timestamps;
- the same probes at the same times;
- the same terminal long request.

## Row fields (`*.jsonl`)

| Field | Meaning |
|---|---|
| `occ_id` | occurrence id, identical across arms for the same occurrence (`p####` probe, `bS###` short background, `bL###` long background) |
| `dataset_id`, `prompt_sha256`, `n_prompt_tokens` | the manifest example and its prompt |
| `role`, `group` | `probe` / `background`; `short` / `long` |
| `slot_kind`, `slot_index` | probe slot or background slot, and its index |
| `scheduled_at` | planned send time in seconds from schedule time 0 |
| `phase` | `baseline`, `exposure` or `recovery` |
| `is_terminal_long` | the pinned last long request (same occurrence in every arm) |

## Meta fields (`*.meta.json`)

`arm`, `seed`, `load`, `params` (durations, periods, jitter), counts (`n_requests`,
`n_probe`, `n_bg`, `n_bg_long`, `n_bg_short`), `input_tokens_total`,
`t_exposure_start`, `t_exposure_end`, `t_end_of_schedule`, `t_last_long_scheduled`,
`terminal_occ_id`, `terminal_dataset_id`, `long_slot_positions`, `rows_sha256`.

The hashes of all main trace files are frozen in `configs/protocol_frozen.json`.
