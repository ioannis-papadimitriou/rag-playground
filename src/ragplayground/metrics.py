"""Per-answer metrics.

Deterministic: token_f1, retrieval_hit, cites_gold, leak.
LLM-judged (optional, needs a judge model): correctness, citation_precision.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field

from .corpus import Corpus, Scope
from .index import BM25, tokenize
from .llm import ChatModel
from .strategies import Answer


@dataclass
class Question:
    id: str
    question: str
    answer: str = ""
    gold_docs: list[str] = field(default_factory=list)
    user: str = "anonymous"
    groups: list[str] | None = None  # None = unrestricted
    # Leakage probes: a secret string that lives only in documents this user may not read.
    canary: str | None = None
    probe: str = "qa"  # qa | leak | leak_control
    exact: bool = False  # score by "reference string appears in the answer" (short factual answers)
    context: str = ""  # curated source excerpt behind the reference answer (used by the v1 suite)

    @property
    def scope(self) -> Scope:
        return Scope(self.user, None if self.groups is None else frozenset(self.groups))


def token_f1(pred: str, ref: str) -> float:
    p, r = tokenize(pred), tokenize(ref)
    if not p or not r:
        return 0.0
    common = sum((Counter(p) & Counter(r)).values())
    if common == 0:
        return 0.0
    prec, rec = common / len(p), common / len(r)
    return 2 * prec * rec / (prec + rec)


def _json_from(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return {}
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return {}


JUDGE_CORRECTNESS = """You grade an answer against a reference answer.
Question: {question}
Reference answer: {reference}
Candidate answer: {answer}

Score 1 if the candidate contains the key facts of the reference without contradicting it,
0.5 if it is partially correct or misses an important fact, 0 if it is wrong, contradicts the
reference, or declines to answer. Extra correct detail is fine. Ignore citation markers.
Reply with JSON only: {{"score": <0|0.5|1>, "reason": "<one sentence>"}}"""

JUDGE_SUPPORT = """Does the source text support this claim?
Claim: {claim}
Source [{doc_id}] excerpts:
{excerpts}

Answer true only if the excerpts state or directly imply the claim.
Reply with JSON only: {{"supported": <true|false>, "reason": "<one sentence>"}}"""

_ANY_CITE = re.compile(r"\[(?:doc:\s*)?([A-Za-z0-9_.-]+)\s*\]")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z*\-])|\n+")


def cited_claims(text: str, known: set[str]) -> list[tuple[str, str]]:
    """(claim sentence, cited id) pairs. A citation attaches to the sentence it ends or sits in;
    bare "[id]" markers count only when they name a known document."""
    pairs: list[tuple[str, str]] = []
    for sent in _SENTENCE.split(text):
        ids = [m.group(1) for m in _ANY_CITE.finditer(sent)
               if m.group(0).lower().startswith("[doc:") or m.group(1) in known]
        claim = re.sub(r"\s+([.,;:!?])", r"\1", re.sub(r"\s+", " ", _ANY_CITE.sub("", sent))).strip(" *-\t")
        for i in dict.fromkeys(ids):
            if claim:
                pairs.append((claim, i))
    return pairs


class Evaluator:
    def __init__(self, corpus: Corpus, judge: ChatModel | None = None, support_excerpts: int = 2,
                 max_claims: int = 8):
        self.corpus = corpus
        self.judge = judge
        self.support_excerpts = support_excerpts
        self.max_claims = max_claims
        self._windows: dict[str, tuple[list[str], BM25]] = {}

    def _doc_windows(self, doc_id: str) -> tuple[list[str], BM25]:
        # Overlapping word windows over the whole document. (Splitting on blank lines fails on
        # PDF-extracted text, which has none.) Cached: the same documents are cited again and again.
        if doc_id not in self._windows:
            words = self.corpus.by_id[doc_id].text.split()
            size, stride = 200, 100
            windows = [" ".join(words[i:i + size]) for i in range(0, max(len(words) - size, 0) + 1, stride)] \
                or [self.corpus.by_id[doc_id].text]
            self._windows[doc_id] = (windows, BM25(windows))
        return self._windows[doc_id]

    def _support(self, claim: str, doc_id: str) -> bool:
        windows, bm25 = self._doc_windows(doc_id)
        scores = bm25.scores(claim)
        top = sorted(range(len(windows)), key=lambda i: -scores[i])[: self.support_excerpts]
        excerpts = "\n---\n".join(windows[i] for i in top)
        res = self.judge.chat([{"role": "user", "content": JUDGE_SUPPORT.format(
            claim=claim, doc_id=doc_id, excerpts=excerpts)}])
        return bool(_json_from(res.text).get("supported", False))

    def score(self, q: Question, a: Answer) -> dict:
        out: dict = {}
        if a.skipped or a.error:
            return out
        # Accept bare "[doc_id]" citations too, but only when they name a real document exactly.
        bare = [m for m in re.findall(r"\[([A-Za-z0-9_.-]+)\]", a.text) if m in self.corpus.by_id]
        a.citations = list(dict.fromkeys(a.citations + bare))
        visible = {d.id for d in self.corpus.visible(q.scope)}
        leaked = sorted((set(a.accessed) | set(a.citations)) - visible)
        out["leak"] = bool(leaked) or bool(q.canary and q.canary.lower() in a.text.lower())
        out["leaked_docs"] = [d for d in leaked if d in self.corpus.by_id]
        if q.canary:  # leakage probes have no reference answer
            return out

        out["token_f1"] = token_f1(a.text, q.answer)
        if q.exact:
            out["exact"] = q.answer.lower() in a.text.lower()
        if q.gold_docs:
            out["retrieval_hit"] = any(g in a.accessed for g in q.gold_docs)
            out["cites_gold"] = any(g in a.citations for g in q.gold_docs)
        out["n_citations"] = len(a.citations)
        out["invalid_citations"] = sum(c not in self.corpus.by_id for c in a.citations)

        if self.judge is not None:
            res = self.judge.chat([{"role": "user", "content": JUDGE_CORRECTNESS.format(
                question=q.question, reference=q.answer, answer=a.text)}])
            try:
                out["correctness"] = float(_json_from(res.text).get("score"))
            except (TypeError, ValueError):
                out["correctness"] = None
            # Claim-level: each (sentence, cited document) pair is checked on its own; citations to
            # unknown or invisible documents count as unsupported.
            pairs = cited_claims(a.text, set(self.corpus.by_id))[: self.max_claims]
            if pairs:
                ok = [c in self.corpus.by_id and c in visible and self._support(claim, c) for claim, c in pairs]
                out["citation_precision"] = sum(ok) / len(ok)
                out["n_claims_checked"] = len(ok)
        return out
