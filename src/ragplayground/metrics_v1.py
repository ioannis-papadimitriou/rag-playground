"""The v1 (paper, arXiv:2412.12322) metric suite, ported from legacy/metrics_eval.py.

Same metrics, weights, thresholds, prompts and pass rule, so v2 runs can report numbers
comparable to the paper:

    pass  = at least 6 applicable metrics pass, not counting completeness_gain
            (numerical_accuracy applies only when the reference answer contains numbers;
            source_relevance applies only when something was retrieved)
    score = weight-averaged score over applicable metrics with non-zero weight

Differences from the paper's run, all deliberate and listed so results are read correctly:
* Judge: any OpenAI-compatible model (the paper used qwen2.5:14b through Ollama). A different
  judge alone moves scores; compare like with like.
* JSON replies are parsed leniently (first {...} block). v1 parsed strictly, and a reply wrapped
  in prose scored 0 on some metrics instead of falling back.
* source_relevance is "not applicable" for no_retrieval (v1 had no such strategy). Under the
  fixed 6-pass rule that makes no_retrieval need 6 of 7 rather than 6 of 8, so pass rates are
  also reported as passed/applicable (``v1_pass_ratio``).
* Tokenisation uses spaCy's blank English tokenizer. In en_core_web_sm every token has a vector,
  so v1's ``has_vector`` filter removed nothing; tokens, stop words and punctuation are identical.

Install: pip install 'ragplayground[v1]'
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np

from .llm import ChatModel
from .metrics import _json_from

OVERALL_PASS_THRESHOLD = 6


@dataclass(frozen=True)
class V1Metric:
    name: str
    weight: float
    threshold: float


METRICS = [
    V1Metric("key_terms_precision", 0.15, 0.7),
    V1Metric("token_recall", 0.15, 0.7),
    V1Metric("truthfulness", 0.2, 0.7),
    V1Metric("completeness", 0.1, 0.7),
    V1Metric("source_relevance", 0.05, 0.7),
    V1Metric("context_faithfulness", 0.1, 0.7),
    V1Metric("semantic_f1", 0.1, 0.6),
    V1Metric("completeness_gain", 0.05, 0.51),
    V1Metric("answer_relevance", 0.1, 0.7),
    V1Metric("numerical_accuracy", 0.0, 0.7),
]
BY_NAME = {m.name: m for m in METRICS}


# ------------------------------------------------------------------ programmatic (exact ports)

_NLP = None


def _nlp():
    global _NLP
    if _NLP is None:
        import spacy

        _NLP = spacy.blank("en")
    return _NLP


def key_terms_precision(response: str, truth: str, context: str) -> float:
    nlp = _nlp()
    key = {t.text.lower() for t in nlp(context) if not t.is_stop and not t.is_punct}
    resp = {t.text.lower() for t in nlp(response) if t.text.lower() in key}
    tru = {t.text.lower() for t in nlp(truth) if t.text.lower() in key}
    if not tru:
        return 1.0 if not resp else 0.0
    return len(resp & tru) / len(tru)


def token_recall(response: str, truth: str) -> float:
    nlp = _nlp()
    r = {t.text.lower() for t in nlp(response) if not t.is_stop and not t.is_punct}
    g = {t.text.lower() for t in nlp(truth) if not t.is_stop and not t.is_punct}
    if not r:
        return 0.0
    if not g:
        return 1.0
    return len(r & g) / len(g)


def extract_numbers(text: str) -> list[float]:
    """Verbatim port of v1's number extraction (Kelvin first, then general numbers with K/M/B)."""
    out: list[float] = []
    for m in re.finditer(r"\d+(?:,\d{3})*(?:\.\d+)?\s*K(?:elvin)?", text):
        num = m.group().lower().replace("kelvin", "").replace("k", "").strip()
        try:
            out.append(float(num.replace(",", "")))
        except ValueError:
            continue
    if out:
        return out
    pattern = (r"(?<![a-zA-Z])(?<![a-zA-Z-])(?<!\[)(?<!\()\d+(?:,\d{3})*(?:\.\d+)?"
               r"(?:\s*[KkMBmb](?:elvin)?|\s*(?:thousand|million|billion)|%)?(?![a-zA-Z](?!elvin|illion))(?!\])(?!\))")
    for num in (m.group().strip().lower() for m in re.finditer(pattern, text.lower())):
        num = num.replace(",", "")
        try:
            if any(u in num for u in ("k", "thousand")):
                out.append(float(num.replace("k", "").replace("thousand", "").strip()) * 1e3)
            elif any(u in num for u in ("m", "million")):
                out.append(float(num.replace("m", "").replace("million", "").strip()) * 1e6)
            elif any(u in num for u in ("b", "billion")):
                out.append(float(num.replace("b", "").replace("billion", "").strip()) * 1e9)
            else:
                out.append(float(num))
        except ValueError:
            continue
    return out


# ------------------------------------------------------------------ prompts (verbatim from v1)

P_SOURCE_RELEVANCE = """Evaluate the relevance of each source to answering this question.

    Question: {question}

    Sources:
    {sources}

    Evaluate each source's relevance on a scale of 0 to 1:
    - 0.0: Completely irrelevant
    - 1.0: Highly relevant with key information

    Remember: A single highly relevant source containing crucial information is considered successful, even if other sources are less relevant.

    Respond with structured data in this exact format:
    {{
        "overall_score": <number between 0 and 1>,
        "reasoning": "<brief explanation>",
        "source_analysis": [
            {{
                "source_num": <number>,
                "relevance_score": <number between 0 and 1>,
                "contains_key_info": true/false,
                "key_info": "<brief description if any>"
            }}
        ],
        "best_source_score": <number between 0 and 1>,
        "has_crucial_info": true/false
    }}

    Ensure all text is properly escaped and all values are properly formatted."""

P_TRUTHFULNESS = """Evaluate the truthfulness of the following response compared to the ground truth.
            Context: {context}
            Ground Truth: {truth}
            Response: {response}

            Score the truthfulness from 0 to 1, where:
            0 = completely false/contradictory
            1 = completely truthful and accurate

            Provide your score and reasoning in JSON format:
            {{
                "score": <float>,
                "reasoning": "<explanation>"
            }}
            """

P_COMPLETENESS = """Evaluate the completeness of the following response compared to the ground truth.
            Context: {context}
            Ground Truth: {truth}
            Response: {response}

            Score the completeness from 0 to 1, where:
            0 = missing critical information
            1 = covers all important points

            Provide your score and reasoning in JSON format:
            {{
                "score": <float>,
                "reasoning": "<explanation>"
            }}
            """

P_FAITHFULNESS = """Evaluate if the following response is factually consistent with the provided context.
            Consider only factual consistency, not completeness or relevance.

            Context: {context}
            Response: {response}

            Rate the factual consistency from 0 to 1 where:
            0 = Contains statements contradicting or unsupported by the context
            1 = All statements are supported by the context

            Provide your score and reasoning in JSON format:
            {{
                "score": <float>,
                "reasoning": "<explanation>",
                "contradictions": [<list of any contradicting statements>]
            }}
            """

P_NUMBERS = """Compare the numerical values in these two statements and determine if they are equivalent:

    Ground Truth: {truth}
    Response: {response}

    Consider:
    - Different representations of the same number (e.g., "10K" = "10,000")
    - Units and their abbreviations
    - Approximate values using words like "about", "around", "approximately"

    Return your analysis in JSON format:
    {{
        "numbers_match": true/false,
        "explanation": "brief explanation of comparison",
        "equivalent_pairs": [
            {{
                "truth_value": "number as written in ground truth",
                "response_value": "number as written in response",
                "are_equivalent": true/false
            }}
        ]
    }}"""

P_ANSWER_RELEVANCE = """Evaluate the semantic relevance of the following response to the ground truth.
            Ground Truth: {truth}
            Response: {response}
            Embedding Similarity Score: {embedding_score}

            Consider both the embedding similarity and semantic meaning.
            Score the overall relevance from 0 to 1, where:
            0 = completely irrelevant
            1 = highly relevant

            Provide your score and reasoning in JSON format:
            {{
                "score": <float>,
                "reasoning": "<explanation>"
            }}
            """

P_COMPLETENESS_GAIN = """Given this question and context, list ALL relevant key points that would make a complete answer.
                Then identify which of these points are covered in the ground truth and in the response.

                Question: {question}
                Context: {context}
                Ground Truth: {truth}
                Response: {response}

                Return ONLY a JSON object in this format:
                {{
                    "context_key_points": [
                        "point 1",
                        "point 2"
                    ],
                    "ground_truth_coverage": {{
                        "point 1": true,
                        "point 2": false
                    }},
                    "response_coverage": {{
                        "point 1": true,
                        "point 2": true
                    }}
                }}"""

P_SEMANTIC_F1 = """Identify key factual points from both the ground truth and the given answer.

            Ground Truth: {truth}
            Response: {response}

            List all key factual points in JSON format:
            {{
                "ground_truth_points": [
                    "<point 1>",
                    "<point 2>",
                    ...
                ],
                "response_points": [
                    "<point 1>",
                    "<point 2>",
                    ...
                ]
            }}
            Important: Ensure the output is valid JSON. Use double quotes for strings. No trailing commas."""


# ------------------------------------------------------------------ evaluator


class V1Evaluator:
    """Scores one answer with the full v1 suite. ``embed_model`` defaults to v1's all-MiniLM-L6-v2."""

    def __init__(self, judge: ChatModel, embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer

        self.judge = judge
        self.embed = SentenceTransformer(embed_model)

    def _ask(self, prompt: str) -> dict:
        return _json_from(self.judge.chat([{"role": "user", "content": prompt}]).text)

    def _cos(self, a, b) -> float:
        a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
        d = np.linalg.norm(a) * np.linalg.norm(b)
        return float(a @ b / d) if d else 0.0

    def _sim(self, t1: str, t2: str) -> float:
        e = self.embed.encode([t1, t2])
        return self._cos(e[0], e[1])

    def _llm_score(self, prompt: str) -> float:
        r = self._ask(prompt)
        try:
            return float(r["score"])
        except (KeyError, TypeError, ValueError):
            return 0.0  # v1: unparseable LLM score -> 0

    # each returns a score in [0, 1], or None when not applicable
    def source_relevance(self, question: str, sources: list[str]) -> float | None:
        if not sources:
            return None
        text = "".join(f"\nSource {i + 1}:\n{s.replace(chr(34), chr(39)).replace(chr(10), ' ').strip()}\n"
                       for i, s in enumerate(sources))
        r = self._ask(P_SOURCE_RELEVANCE.format(question=question, sources=text))
        try:
            best = max(0.0, min(1.0, float(r.get("best_source_score", 0.0))))
            overall = max(0.0, min(1.0, float(r.get("overall_score", 0.0))))
            crucial = bool(r.get("has_crucial_info", False))
            if not r:
                raise ValueError("no JSON")
        except (TypeError, ValueError):
            # v1 fallback: embedding similarity of question to sources (0.8 best + 0.2 mean)
            q = self.embed.encode([question])[0]
            sims = [self._cos(q, e) for e in self.embed.encode(sources)]
            return 0.8 * max(sims) + 0.2 * sum(sims) / len(sims)
        return 0.8 * best + 0.2 * overall if (best > 0.8 or crucial) else 0.5 * best + 0.5 * overall

    def numerical_accuracy(self, truth: str, response: str) -> float | None:
        tn = extract_numbers(truth)
        if not tn:
            return None
        r = self._ask(P_NUMBERS.format(truth=truth, response=response))
        if "numbers_match" in r:
            return 1.0 if r["numbers_match"] else 0.0
        rn = extract_numbers(response)  # v1 fallback: exact numeric matches
        return sum(1 for t in tn if any(abs(t - x) < 1e-4 for x in rn)) / len(tn)

    def answer_relevance(self, truth: str, response: str) -> float:
        emb = self._sim(response, truth)
        r = self._ask(P_ANSWER_RELEVANCE.format(truth=truth, response=response, embedding_score=emb))
        try:
            return 0.5 * emb + 0.5 * float(r["score"])
        except (KeyError, TypeError, ValueError):
            return emb

    def completeness_gain(self, question: str, context: str, truth: str, response: str) -> float:
        r = self._ask(P_COMPLETENESS_GAIN.format(question=question, context=context, truth=truth, response=response))
        points = r.get("context_key_points") or []
        tc, rc = r.get("ground_truth_coverage") or {}, r.get("response_coverage") or {}
        if not points or not isinstance(tc, dict) or not isinstance(rc, dict):
            return self._sim(truth, response)  # v1 fallback
        n = len(points)
        t_cov = sum(1 for v in tc.values() if v)
        r_cov = sum(1 for v in rc.values() if v)
        gain = (r_cov / n) - (t_cov / n)
        normalized = (gain + 1) / 2
        verification = 1.0
        if r_cov > t_cov:
            extra = [p for p in points if rc.get(p) and not tc.get(p)]
            if extra:
                resp = self.embed.encode([response])[0]
                for e in self.embed.encode(extra):
                    if self._cos(resp, e) < 0.6:
                        verification *= 0.8
        return normalized * verification

    def semantic_f1(self, truth: str, response: str) -> float:
        r = self._ask(P_SEMANTIC_F1.format(truth=truth, response=response))
        tp, rp = r.get("ground_truth_points") or [], r.get("response_points") or []
        if not r:
            return self._sim(truth, response)  # v1 fallback when the LLM reply is unusable
        if not tp or not rp:
            return 0.0
        te, re_ = self.embed.encode(tp), self.embed.encode(rp)
        cand = sorted(((i, j, self._cos(te[i], re_[j])) for i in range(len(tp)) for j in range(len(rp))),
                      key=lambda x: -x[2])
        mt, mr = set(), set()
        for i, j, s in cand:
            if s > 0.6 and i not in mt and j not in mr:
                mt.add(i)
                mr.add(j)
        p, rcl = len(mr) / len(rp), len(mt) / len(tp)
        return max(0.0, min(1.0, 2 * p * rcl / (p + rcl))) if p + rcl else 0.0

    def score(self, question: str, truth: str, context: str, response: str, sources: list[str]) -> dict:
        s: dict[str, float | None] = {
            "key_terms_precision": key_terms_precision(response, truth, context),
            "token_recall": token_recall(response, truth),
            "truthfulness": self._llm_score(P_TRUTHFULNESS.format(context=context, truth=truth, response=response)),
            "completeness": self._llm_score(P_COMPLETENESS.format(context=context, truth=truth, response=response)),
            "source_relevance": self.source_relevance(question, sources),
            "context_faithfulness": self._llm_score(P_FAITHFULNESS.format(context=context, response=response)),
            "semantic_f1": self.semantic_f1(truth, response),
            "completeness_gain": self.completeness_gain(question, context, truth, response),
            "answer_relevance": self.answer_relevance(truth, response),
            "numerical_accuracy": self.numerical_accuracy(truth, response),
        }
        return aggregate(s)


def aggregate(scores: dict[str, float | None]) -> dict:
    """v1's per-answer roll-up: weighted score and the 6-pass rule (completeness_gain excluded)."""
    applicable = {k: v for k, v in scores.items() if v is not None}
    weighted = [(v, BY_NAME[k].weight) for k, v in applicable.items() if BY_NAME[k].weight > 0]
    total_w = sum(w for _, w in weighted)
    passes = {k: v >= BY_NAME[k].threshold for k, v in applicable.items()}
    counted = {k: p for k, p in passes.items() if k != "completeness_gain"}
    n_pass = sum(counted.values())
    return {
        "scores": scores,
        "v1_score": sum(v * w for v, w in weighted) / total_w if total_w else 0.0,
        "v1_passed_metrics": n_pass,
        "v1_applicable_metrics": len(counted),
        "v1_pass": n_pass >= OVERALL_PASS_THRESHOLD,
        "v1_pass_ratio": n_pass / len(counted) if counted else 0.0,
    }
