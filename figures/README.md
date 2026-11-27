# figures/

Every figure exists as PNG, SVG and PDF. They are generated from `runs/` and `results/`
by `scripts/09_plot.py --stage main` (predeclared figures) and
`scripts/10_posthoc.py --stage main` (`posthoc/`). Colours follow
`lenlat.plotstyle`: A distributed blue circles, B clustered orange squares, C shuffled
green triangles. Identity is never colour alone.

| File | Shows |
|---|---|
| `fig1_length_histogram` | prompt-length histograms per arm and load; the three arms carry identical requests and input tokens |
| `fig2_timeline_high_b512`, `fig2_timeline_high_b2048` | one high-load block (seed 101), described below |
| `fig3_p95_ttft` | **primary outcome**: P95 schedule-relative probe TTFT in exposure, one point per run, per (load, budget) |
| `fig4_recovery` | predeclared confirmed-recovery time per run; hollow = not recovered within 120 s |
| `fig5_quality_deadline` | completion, on time (E2E ≤ 6 s), correct and on time, exact match, F1, over all scheduled requests |
| `fig6_probe_ttft_decomposition` | P95 server queue time, P95 first scheduled → first token, P95 client TTFT of exposure probes |
| `timelines/timeline_s<seed>_<load>_b<budget>` | the same timeline for every matched block (12 files; seed 101 high equals `fig2`) |
| `posthoc/figP1_backlog_high_load` | **post hoc**: request-level backlog (arrived − first token seen) and per-probe queue time at high load |

The `fig2` timelines and each file in `timelines/` stack four rows on a common time
axis:

1. scheduled input tokens per second;
2. each probe's TTFT;
3. requests waiting in vLLM;
4. KV-cache use.

A plain-language Thai explanation of every figure is in `reports/summary_th.docx`.
