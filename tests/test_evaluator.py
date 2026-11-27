"""Evaluator: vendored official QA-F1 must match upstream source; EM rules."""
import ast
from pathlib import Path

import pytest

from lenlat import evaluator as ev

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / "data" / "raw" / "longbench_github" / "LongBench" / "metrics.py"


def _function_sources(path: Path) -> dict[str, str]:
    """Source text of each top-level function in a Python file, keyed by function name."""
    src = path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    return {n.name: ast.get_source_segment(src, n) for n in tree.body
            if isinstance(n, ast.FunctionDef)}


@pytest.mark.skipif(not UPSTREAM.exists(), reason="upstream metrics.py not downloaded")
def test_vendored_functions_are_byte_identical_to_upstream():
    """The vendored LongBench scoring functions must stay byte-identical to the downloaded
    upstream metrics.py, so scores cannot drift from the official ones."""
    up = _function_sources(UPSTREAM)
    ours = _function_sources(Path(ev.__file__))
    for name in ev.VENDORED_FUNCTIONS:
        assert ours[name] == up[name], f"{name} differs from upstream LongBench metrics.py"


def test_f1_basics():
    """official_f1 must ignore case, articles and punctuation and give token-level partial
    credit."""
    assert ev.official_f1("Paris", ["Paris"]) == 1.0
    assert ev.official_f1("The Paris.", ["paris"]) == 1.0          # articles/punct/case
    assert ev.official_f1("London", ["Paris"]) == 0.0
    # prediction "barack obama" vs ref "obama": P=1/2, R=1 -> F1=2/3
    assert ev.official_f1("Barack Obama", ["Obama"]) == pytest.approx(2 / 3)


def test_f1_takes_max_over_multiple_references():
    """With several references, F1 must be the maximum over them, as in upstream's scorer."""
    refs = ["New York City", "NYC"]
    assert ev.official_f1("NYC", refs) == 1.0
    assert ev.official_f1("new york", refs) == pytest.approx(0.8)  # P=1, R=2/3


def test_f1_is_computed_on_raw_response_like_upstream():
    """F1 must be computed on the whole raw response, as upstream does for hotpotqa, so
    extra lines lower the score."""
    # upstream does NOT strip to the first line for hotpotqa: extra lines lower precision
    assert ev.official_f1("Paris\nBecause it is the capital", ["Paris"]) < 1.0


def test_parse_answer_takes_first_nonempty_line():
    """The EM answer must be the first non-empty line, stripped, and '' for an empty or
    blank response."""
    assert ev.parse_answer("\n\n  Paris  \nmore text") == "Paris"
    assert ev.parse_answer("") == ""
    assert ev.parse_answer("   \n  ") == ""


def test_exact_match_rules():
    """Exact match must compare normalised text against every reference, and an answer
    that normalises to nothing must never match."""
    assert ev.exact_match("The Eiffel Tower.", ["eiffel tower"])
    assert ev.exact_match("yes", ["no", "Yes"])
    assert not ev.exact_match("Eiffel", ["Eiffel Tower"])
    assert not ev.exact_match("", ["anything"])
    assert not ev.exact_match("the", ["the"])  # normalizes to empty -> never a match


def test_score_response_failure_scores_zero():
    """A failed request (no text) must score F1 0 and EM False, and a normal response must
    get EM from its first line and F1 from the whole text."""
    assert ev.score_response(None, ["x"]) == {"parsed_answer": None, "f1": 0.0, "em": False}
    out = ev.score_response("Paris\nextra", ["Paris"])
    assert out["parsed_answer"] == "Paris" and out["em"] is True and 0 < out["f1"] < 1
