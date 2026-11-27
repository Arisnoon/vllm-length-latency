"""Prompt integrity and tokenizer alignment (manifest vs local tokenizer vs server)."""
import json
import string
from pathlib import Path

import pytest

from lenlat import data as dt

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "manifest.jsonl"
ALIGN = ROOT / "data" / "tokenizer_alignment.json"
CFG = ROOT / "configs" / "study.yaml"

pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="data manifest not built yet")


@pytest.fixture(scope="module")
def cfg():
    """The study config, loaded once for this module."""
    from lenlat.config import load_config
    return load_config(CFG)


@pytest.fixture(scope="module")
def manifest():
    """Rows of data/manifest.jsonl."""
    return dt.read_jsonl(MANIFEST)


@pytest.fixture(scope="module")
def examples(cfg):
    """Raw examples of the configured task keyed by `_id`; needs
    data/raw/longbench_extracted/."""
    return {ex["_id"]: ex for ex in dt.load_examples(cfg["task"])}


def test_template_only_uses_context_and_question(cfg):
    """The prompt template must have no fields other than {context} and {input}, so no
    answer field can reach a prompt."""
    template = dt.load_prompt_template(cfg["task"])
    fields = {f for _, f, _, _ in string.Formatter().parse(template) if f}
    assert fields == {"context", "input"}          # no slot through which an answer could enter


def test_prompts_are_untouched_full_text(cfg, manifest, examples):
    """Every manifest prompt must be the complete, unmodified template fill of its example:
    same hashes, verbatim context and question, exact length and the same answers."""
    template = dt.load_prompt_template(cfg["task"])
    for r in manifest:
        ex = examples[r["dataset_id"]]
        prompt = dt.render_user_prompt(template, ex)
        assert dt.sha256_text(prompt) == r["prompt_sha256"]
        assert dt.raw_text_hash(ex) == r["raw_text_sha256"]
        assert ex["context"] in prompt and ex["input"] in prompt     # verbatim, no truncation
        assert len(prompt) == len(template) - len("{context}") - len("{input}") + len(ex["context"]) + len(ex["input"])
        assert r["answers"] == ex["answers"]


def test_manifest_token_counts_match_local_tokenizer(cfg, manifest, examples):
    """On about 60 rows the local tokenizer with the chat template must reproduce the
    manifest's token count and rendered-chat hash, with one system, one user and one
    open assistant turn and no hidden special tokens."""
    transformers = pytest.importorskip("transformers")
    model_dir = ROOT / cfg["model"]["local_dir"]
    if not (model_dir / "tokenizer.json").exists():
        pytest.skip("tokenizer not downloaded")
    tok = transformers.AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    template = dt.load_prompt_template(cfg["task"])
    step = max(1, len(manifest) // 60)             # ~60 examples spread over the file
    for r in manifest[::step]:
        msgs = dt.build_messages(dt.render_user_prompt(template, examples[r["dataset_id"]]))
        rendered = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        ids = tok(rendered, add_special_tokens=False)["input_ids"]
        assert len(ids) == r["n_prompt_tokens"]
        assert dt.sha256_text(rendered) == r["rendered_chat_sha256"]
        # exactly one system turn, one user turn, one open assistant turn; nothing doubled
        assert rendered.count("<|im_start|>") == 3 and rendered.count("<|im_end|>") == 2
        assert rendered.endswith("<|im_start|>assistant\n")
        # tokenizing through the template API gives the same ids (no hidden BOS/EOS)
        via_api = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        via_api = via_api["input_ids"] if isinstance(via_api, dict) or hasattr(via_api, "keys") else via_api
        assert list(via_api) == list(ids)


def test_groups_and_splits_are_consistent(cfg, manifest):
    """Groups, splits and roles must follow the selection rules: none for excluded rows,
    groups by the thresholds, roles matching splits, disjoint id sets, short probes."""
    sel = cfg["selection"]
    ids = [r["dataset_id"] for r in manifest]
    assert len(ids) == len(set(ids)) or any(r["exclusion_reason"] == "duplicate_source_id" for r in manifest)
    for r in manifest:
        if r["exclusion_reason"]:
            assert r["group"] is None and r["split"] is None
            continue
        assert r["group"] == ("short" if r["n_prompt_tokens"] <= sel["short_max_tokens"] else "long")
        assert r["n_prompt_tokens"] <= sel["max_prompt_tokens"]
        assert r["split"] in ("calibration", "evaluation")
        assert (r["role"] == "calibration") == (r["split"] == "calibration")
    ev = [r for r in manifest if r["split"] == "evaluation"]
    probes = {r["dataset_id"] for r in ev if r["role"] == "probe"}
    bg = {r["dataset_id"] for r in ev if r["role"] == "background"}
    cal = {r["dataset_id"] for r in manifest if r["split"] == "calibration"}
    assert not (probes & bg) and not (probes & cal) and not (bg & cal)
    assert all(r["group"] == "short" for r in ev if r["role"] == "probe")


@pytest.mark.skipif(not ALIGN.exists(), reason="server smoke test not run yet")
def test_server_tokenization_agreed_with_manifest():
    """The recorded server smoke check must have compared at least one prompt with no
    mismatch, and served usage.prompt_tokens must have matched the manifest."""
    a = json.loads(ALIGN.read_text())
    assert a["n_checked"] > 0 and a["n_mismatch"] == 0
    assert a["usage_matches_manifest"] is True
