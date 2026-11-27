"""Config loading and hashing."""
from __future__ import annotations

import re
from pathlib import Path

import yaml

from .util import canonical_json, sha256_file, sha256_text  # noqa: F401  (sha256_file re-exported for scripts)

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = "configs/study.yaml") -> dict:
    """Load a YAML config and record where it came from under the key `_path`.

    A relative `path` is resolved against the repository root, not the working
    directory. `_path` is repo-relative for a file inside the repository and absolute
    otherwise. Keys starting with '_' are bookkeeping and are left out of `config_hash`,
    so `_path` never changes the protocol hash.
    """
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    with p.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    try:
        cfg["_path"] = str(p.resolve().relative_to(ROOT))
    except ValueError:      # a config outside the repo (tests, scratch copies)
        cfg["_path"] = str(p.resolve())
    return cfg


def config_hash(cfg: dict) -> str:
    """Hash of the config content (ignores bookkeeping keys starting with '_')."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return sha256_text(canonical_json(clean))


def set_config_values(path: str | Path, updates: dict[str, object]) -> dict[str, tuple[str, str]]:
    """Rewrite scalar values in the YAML text in place, keeping layout and comments.

    `updates` maps a regex that matches the text BEFORE the value (it must match exactly
    once) to the new value. Returns {pattern: (old, new)}. Callers are responsible for
    refusing to edit a config whose protocol is already frozen.
    """
    p = Path(path)
    if not p.is_absolute():
        p = ROOT / p
    text = p.read_text(encoding="utf-8")
    changed: dict[str, tuple[str, str]] = {}
    for prefix, value in updates.items():
        # The value is the run of characters after the prefix up to whitespace, '#', ',' or
        # '}', so a trailing comment and flow-mapping syntax ({bg_period_s: 1.0}) survive.
        pat = re.compile(r"(?m)^(" + prefix + r")([^\s#,}]+)")
        found = pat.findall(text)
        if len(found) != 1:
            raise ValueError(f"pattern {prefix!r} matched {len(found)} times in {p.name}")
        new = str(value)
        changed[prefix] = (found[0][1], new)
        # A function replacement inserts `new` literally (no backslash or group escapes).
        text = pat.sub(lambda m: m.group(1) + new, text, count=1)
    p.write_text(text, encoding="utf-8")
    yaml.safe_load(text)   # must still parse
    return changed
