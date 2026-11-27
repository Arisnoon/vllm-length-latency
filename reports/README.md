# reports/

Reader-facing documents built from the results.

| File | What it is |
|---|---|
| `summary_th.docx` | plain-language Thai summary for non-specialists, told as a story: problem → starting point → findings → why → proposals. All 20 figure files are embedded where the story needs them, and each figure has "how to read / what you see / caution" notes. The appendices hold a glossary and a figure-to-chapter map |
| `build_summary_th.py` | the script that writes `summary_th.docx` |

Regenerate:

```bash
uv run --no-project --with python-docx python reports/build_summary_th.py
```

`python-docx` comes from an ephemeral uv environment, so it is not a project
dependency.

The prose and its numbers were written from `analysis.md` and `results/`. Only the
per-block captions in the "does it repeat?" figure grids are read live from
`results/main/run_summary.csv`. If the results change, re-read the text before
regenerating.

Thai text uses the Leelawadee UI font, which ships with Windows. Word substitutes
another Thai font where it is missing.

Technical detail lives elsewhere: `analysis.md` for results and uncertainty,
`blog_en.md` and `blog_th.md` for the blog drafts.
