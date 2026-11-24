from __future__ import annotations

import json

import numpy as np
import pytest

from ragplayground.llm import ChatResult, Usage
from ragplayground.metrics_v1 import V1Evaluator, aggregate, extract_numbers

ALL = ["key_terms_precision", "token_recall", "truthfulness", "completeness", "source_relevance",
       "context_faithfulness", "semantic_f1", "completeness_gain", "answer_relevance", "numerical_accuracy"]


def test_pass_rule_matches_paper():
    # 8 counted metrics (numerical n/a), completeness_gain excluded from the count
    s = dict.fromkeys(ALL, 0.9)
    s["numerical_accuracy"] = None
    s["completeness_gain"] = 0.0
    s["semantic_f1"] = 0.5  # below its 0.6 threshold
    s["answer_relevance"] = 0.5
    agg = aggregate(s)
    assert agg["v1_applicable_metrics"] == 8 and agg["v1_passed_metrics"] == 6 and agg["v1_pass"]
    s["truthfulness"] = 0.1
    assert not aggregate(s)["v1_pass"]


def test_not_applicable_source_relevance_shrinks_denominator():
    s = dict.fromkeys(ALL, 0.9)
    s["numerical_accuracy"] = s["source_relevance"] = None
    agg = aggregate(s)
    assert agg["v1_applicable_metrics"] == 7 and agg["v1_pass_ratio"] == 1.0
    # weighted score renormalises over applicable, non-zero-weight metrics
    assert agg["v1_score"] == pytest.approx(0.9)


def test_extract_numbers_matches_original_v1():
    """Outputs of legacy/metrics_eval.py's _extract_numbers, run in the paper environment.
    Its quirks are kept on purpose (comparability): uppercase K reads as Kelvin, and decimals or
    percentages followed by a word are missed."""
    cases = {
        "about 10k units and 3.5 million": [10000.0],
        "about 10K units": [10.0],
        "held at 300 K": [300.0],
        "no numbers here": [],
        "costs 5%, 12,000 and 2.5 billion": [12000.0],
    }
    for text, expected in cases.items():
        assert extract_numbers(text) == expected, text


class _Judge:
    name = "judge"

    def chat(self, messages, tools=None, static_prefix_tokens=0):
        p = messages[0]["content"]
        if "relevance of each source" in p:
            r = {"overall_score": 0.6, "best_source_score": 0.9, "has_crucial_info": True}
        elif "numerical values" in p:
            r = {"numbers_match": True}
        elif "list ALL relevant key points" in p:
            r = {"context_key_points": ["a", "b"], "ground_truth_coverage": {"a": True, "b": False},
                 "response_coverage": {"a": True, "b": True}}
        elif "key factual points" in p:
            r = {"ground_truth_points": ["240 euros"], "response_points": ["240 euros", "Paris"]}
        else:
            r = {"score": 0.8, "reasoning": "ok"}
        return ChatResult("Sure, here it is:\n" + json.dumps(r), Usage())  # prose around JSON on purpose


class _Embed:
    def encode(self, texts):
        return np.array([[1.0, 0.0] if "240" in t or t in ("a", "b") else [0.6, 0.8] for t in texts])


def test_v1_evaluator_end_to_end():
    pytest.importorskip("spacy")
    ev = V1Evaluator.__new__(V1Evaluator)
    ev.judge, ev.embed = _Judge(), _Embed()
    out = ev.score(question="Hotel limit in Paris?", truth="240 euros per night.",
                   context="Hotels: 240 euros per night in Paris.", response="It is 240 euros per night in Paris.",
                   sources=["Hotels are reimbursed up to 240 euros in Paris."])
    s = out["scores"]
    assert s["source_relevance"] == pytest.approx(0.8 * 0.9 + 0.2 * 0.6)
    assert s["numerical_accuracy"] == 1.0
    assert s["completeness_gain"] == pytest.approx(0.75)  # (1.0 - 0.5 + 1) / 2, verified extra point
    assert s["semantic_f1"] == pytest.approx(2 * 0.5 * 1.0 / 1.5)
    assert s["truthfulness"] == 0.8 and s["token_recall"] == 1.0
    assert out["v1_pass"]
    # no retrieval -> source_relevance not applicable
    assert ev.score("q", "240 euros", "ctx", "240 euros", sources=[])["scores"]["source_relevance"] is None
