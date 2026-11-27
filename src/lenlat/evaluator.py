"""Answer scoring: official LongBench QA-F1 plus a normalized exact-match.

`normalize_answer`, `f1_score` and `qa_f1_score` are vendored VERBATIM from
THUDM/LongBench `LongBench/metrics.py` (MIT License, commit
2e00731f8d0bff23dc4325161044d0ed8af94c1e). `tests/test_evaluator.py` checks that
the source of these three functions is byte-identical to the downloaded upstream
file, so the copy cannot silently drift. We vendor instead of importing because
the upstream module imports jieba/fuzzywuzzy/rouge, which this task never uses.

Aggregation follows upstream `eval.py::scorer`: for `hotpotqa` the score of one
prediction is the max over all reference answers, computed on the raw prediction
(upstream applies first-line stripping only to trec/triviaqa/samsum/lsht).
"""
from __future__ import annotations

import re
import string
from collections import Counter

# The vendored functions below deliberately carry no docstrings or comments of their own:
# their source must stay byte-identical to upstream, which tests/test_evaluator.py checks.
# What they do:
#   normalize_answer(s)   lower-case, drop ASCII punctuation, replace the words a/an/the
#                         with spaces, collapse whitespace (the nested helpers lower,
#                         remove_punc, remove_articles and white_space_fix are one step each,
#                         applied in that order).
#   f1_score(prediction, ground_truth)
#                         F1 of two token lists compared as multisets (Counter
#                         intersection); 0 when they share no token. Extra kwargs are ignored.
#   qa_f1_score(prediction, ground_truth)
#                         normalize_answer both strings, split on whitespace, then f1_score.

# --- BEGIN verbatim upstream (LongBench/metrics.py) -------------------------

def normalize_answer(s):
    """Lower text and remove punctuation, articles and extra whitespace."""

    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def f1_score(prediction, ground_truth, **kwargs):
    common = Counter(prediction) & Counter(ground_truth)
    num_same = sum(common.values())
    if num_same == 0:
        return 0
    precision = 1.0 * num_same / len(prediction)
    recall = 1.0 * num_same / len(ground_truth)
    f1 = (2 * precision * recall) / (precision + recall)
    return f1

def qa_f1_score(prediction, ground_truth, **kwargs):
    normalized_prediction = normalize_answer(prediction)
    normalized_ground_truth = normalize_answer(ground_truth)

    prediction_tokens = normalized_prediction.split()
    ground_truth_tokens = normalized_ground_truth.split()
    return f1_score(prediction_tokens, ground_truth_tokens)

# --- END verbatim upstream --------------------------------------------------

VENDORED_FUNCTIONS = ("normalize_answer", "f1_score", "qa_f1_score")


def official_f1(prediction: str, references: list[str]) -> float:
    """Upstream `scorer` rule for hotpotqa: max QA-F1 over references, raw prediction."""
    score = 0.0
    for ref in references:
        score = max(score, qa_f1_score(prediction, ref))
    return float(score)


def parse_answer(response_text: str) -> str:
    """Parsed answer used for EM: the first non-empty line of the response, stripped.

    This is OUR rule (not upstream). It never looks at the references.
    """
    for line in response_text.splitlines():
        line = line.strip()
        if line:
            return line
    return ""


def exact_match(parsed_answer: str, references: list[str]) -> bool:
    """Normalized EM: `normalize_answer(parsed) == normalize_answer(ref)` for any ref.

    An empty normalized prediction never matches.
    """
    p = normalize_answer(parsed_answer)
    if not p:
        return False
    return any(p == normalize_answer(ref) for ref in references)


def score_response(response_text: str | None, references: list[str]) -> dict:
    """Score one response. A missing response (failure/timeout) scores 0 / False."""
    if response_text is None:
        return {"parsed_answer": None, "f1": 0.0, "em": False}
    parsed = parse_answer(response_text)
    return {
        "parsed_answer": parsed,
        "f1": official_f1(response_text, references),
        "em": exact_match(parsed, references),
    }
