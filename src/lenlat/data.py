"""Dataset loading and prompt rendering (no text is ever modified).

The user prompt is the official LongBench template for the task, filled with the
dataset's full `context` and `input` exactly as upstream `pred.py` does
(`prompt_format.format(**json_obj)`). There is no truncation, padding,
paraphrasing or re-serialization anywhere in this module.
"""
from __future__ import annotations

import json
from pathlib import Path

from .util import sha256_file, sha256_text  # noqa: F401  (re-exported: scripts and tests use dt.sha256_text)

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
EXTRACTED = RAW / "longbench_extracted"
GITHUB = RAW / "longbench_github" / "LongBench"

# LongBench-E file name -> key used in upstream dataset2prompt.json / dataset2maxlen.json
TASK_KEYS = {"hotpotqa_e": "hotpotqa", "qasper_e": "qasper"}


def load_examples(task: str = "hotpotqa_e") -> list[dict]:
    """Raw examples in file order, with `row_index` added (nothing else changed)."""
    path = EXTRACTED / f"{task}.jsonl"
    out = []
    with path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            ex = json.loads(line)
            ex["row_index"] = i
            out.append(ex)
    return out


def load_prompt_template(task: str = "hotpotqa_e") -> str:
    """The official LongBench prompt template of `task` (upstream config/dataset2prompt.json)."""
    d = json.loads((GITHUB / "config" / "dataset2prompt.json").read_text(encoding="utf-8"))
    return d[TASK_KEYS[task]]


def official_max_gen(task: str = "hotpotqa_e") -> int:
    """The official LongBench output cap of `task` in tokens (upstream config/dataset2maxlen.json)."""
    d = json.loads((GITHUB / "config" / "dataset2maxlen.json").read_text(encoding="utf-8"))
    return int(d[TASK_KEYS[task]])


def render_user_prompt(template: str, ex: dict) -> str:
    """Exactly upstream: prompt_format.format(**json_obj)."""
    return template.format(**ex)


def build_messages(user_prompt: str) -> list[dict]:
    """One user turn. No explicit system message: the model's own chat template
    supplies its fixed default system prompt identically for every request."""
    return [{"role": "user", "content": user_prompt}]


def raw_text_hash(ex: dict) -> str:
    """Hash of the untouched source text (context and question)."""
    return sha256_text(ex["context"] + "\x00" + ex["input"])


def read_jsonl(path: Path) -> list[dict]:
    """All records of a JSON-lines file, in file order (blank lines are skipped)."""
    with Path(path).open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    """Write `rows` as JSON lines with sorted keys, creating parent directories.

    An existing file is overwritten. Non-ASCII text is written as UTF-8, not escaped.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n")
