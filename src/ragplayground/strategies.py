"""The four strategies compared in v2.

* ``no_retrieval``  - the whole (visible) corpus goes into the context.
* ``rag``           - classic chunk retrieval (bm25 / dense / hybrid) into a short context.
* ``retrieve_read`` - retrieve whole documents, then reason over them in long context.
* ``agentic``       - the model drives search / grep / open_document / sql tools itself.

Prompts put static material first and the question last, so a provider's prefix cache can
reuse the corpus across questions.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass, field

from .corpus import UNRESTRICTED, Document, Scope
from .index import ChunkIndex
from .llm import ChatModel, Usage, estimate_tokens
from .tools import SQLStore, Toolbox

CITE_RULE = (
    "Write the answer in full sentences, and after each claim put the id of the document that "
    "supports it in square brackets, for example: The limit is 10 days [doc:hr_policy]. "
    "If the documents do not contain the answer, say so instead of guessing."
)
SYSTEM = "Answer the user's question using the documents provided. " + CITE_RULE

_CITE = re.compile(r"\[doc:\s*([^\]\s,;]+)\s*\]")


def parse_citations(text: str) -> list[str]:
    seen: list[str] = []
    for m in _CITE.finditer(text):
        if m.group(1) not in seen:
            seen.append(m.group(1))
    return seen


def format_docs(docs: list[Document], max_tokens: int | None = None) -> str:
    parts, used = [], 0
    for d in docs:
        text = d.text
        if max_tokens is not None:
            room = max_tokens - used
            if room <= 0:
                break
            text = text[: room * 4]
        parts.append(f'<document id="{d.id}" title="{d.title}">\n{text}\n</document>')
        used += estimate_tokens(text)
    return "\n\n".join(parts)


@dataclass
class Answer:
    text: str
    citations: list[str] = field(default_factory=list)
    accessed: list[str] = field(default_factory=list)  # documents whose content reached the model
    # Retrieved passages (doc_id, text) as the model saw them; empty when nothing was retrieved
    # (no_retrieval). Used by the v1 metric suite's source_relevance.
    sources: list[tuple[str, str]] = field(default_factory=list)
    usage: Usage = field(default_factory=Usage)
    seconds: float = 0.0
    steps: int = 0
    skipped: str | None = None
    error: str | None = None


class Strategy:
    name = "base"

    def __init__(self, model: ChatModel, index: ChunkIndex, **kwargs):
        self.model = model
        self.index = index

    def answer(self, question: str, scope: Scope = UNRESTRICTED) -> Answer:
        t0 = time.perf_counter()
        try:
            ans = self._answer(question, scope)
        except Exception as e:  # noqa: BLE001 - keep the run going; the error is recorded per question
            ans = Answer(text="", error=f"{type(e).__name__}: {e}")
        ans.seconds = time.perf_counter() - t0
        if not ans.citations:
            ans.citations = parse_citations(ans.text)
        return ans

    def _answer(self, question: str, scope: Scope) -> Answer:
        raise NotImplementedError


class NoRetrieval(Strategy):
    name = "no_retrieval"

    def __init__(self, model, index, max_context_tokens: int = 120_000, **kw):
        super().__init__(model, index)
        self.max_context_tokens = max_context_tokens

    def _answer(self, question, scope):
        docs = self.index.corpus.visible(scope)
        total = sum(d.tokens for d in docs)
        if total > self.max_context_tokens:
            return Answer(text="", skipped=f"corpus of {total} tokens exceeds {self.max_context_tokens}")
        system = f"{SYSTEM}\n\n{format_docs(docs)}"
        res = self.model.chat([{"role": "system", "content": system}, {"role": "user", "content": question}],
                              static_prefix_tokens=estimate_tokens(system))
        return Answer(text=res.text, accessed=[d.id for d in docs], usage=res.usage, steps=1)


class CrossEncoderReranker:
    """Cross-encoder reranking (sentence-transformers). One model per process, shared by threads."""

    _models: dict[str, object] = {}
    _lock = threading.Lock()

    def __init__(self, model: str = "BAAI/bge-reranker-base"):
        self.model_name = model

    def scores(self, query: str, texts: list[str]) -> list[float]:
        with self._lock:
            if self.model_name not in self._models:
                from sentence_transformers import CrossEncoder

                self._models[self.model_name] = CrossEncoder(self.model_name)
            return [float(s) for s in self._models[self.model_name].predict([(query, t) for t in texts])]


class RAG(Strategy):
    """Classic RAG: top-k chunks by ``mode`` (bm25 / dense / hybrid), optionally reranked.

    ``rerank``: a cross-encoder model name (or True for the default); ``candidates`` chunks are
    retrieved first and the reranker keeps the best ``k``."""

    name = "rag"

    def __init__(self, model, index, mode: str = "hybrid", k: int = 5, rerank: str | bool | None = None,
                 candidates: int = 20, reranker=None, **kw):
        super().__init__(model, index)
        self.mode, self.k, self.candidates = mode, k, candidates
        if reranker is not None:
            self.reranker = reranker
        elif rerank:
            self.reranker = CrossEncoderReranker(rerank if isinstance(rerank, str) else "BAAI/bge-reranker-base")
        else:
            self.reranker = None

    def _retrieve(self, question, scope):
        if self.reranker is None:
            return self.index.search(question, k=self.k, scope=scope, mode=self.mode)
        cands = self.index.search(question, k=max(self.candidates, self.k), scope=scope, mode=self.mode)
        if not cands:
            return cands
        s = self.reranker.scores(question, [c.text for c, _ in cands])
        order = sorted(range(len(cands)), key=lambda i: -s[i])[: self.k]
        return [(cands[i][0], s[i]) for i in order]

    def _answer(self, question, scope):
        hits = self._retrieve(question, scope)
        ctx = "\n\n".join(f'<passage doc_id="{c.doc_id}" chunk="{c.index}">\n{c.text}\n</passage>' for c, _ in hits)
        res = self.model.chat([
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"{ctx}\n\nQuestion: {question}\nAnswer:"},
        ], static_prefix_tokens=estimate_tokens(SYSTEM))
        accessed = list(dict.fromkeys(c.doc_id for c, _ in hits))
        return Answer(text=res.text, accessed=accessed, usage=res.usage, steps=1,
                      sources=[(c.doc_id, c.text) for c, _ in hits])


def _context_overflow(e: Exception) -> bool:
    """The server rejected the prompt as longer than its context window."""
    msg = str(e).lower()
    return getattr(e, "status_code", None) == 400 and any(
        w in msg for w in ("too long", "context length", "context size", "exceed", "maximum context"))


class RetrieveRead(Strategy):
    name = "retrieve_read"

    def __init__(self, model, index, mode: str = "hybrid", docs: int = 3, max_context_tokens: int = 120_000, **kw):
        super().__init__(model, index)
        self.mode, self.m, self.max_context_tokens = mode, docs, max_context_tokens

    def _answer(self, question, scope):
        picked = self.index.search_documents_with_chunks(question, m=self.m, scope=scope, mode=self.mode)
        ids = [d for d, _ in picked]
        docs = [self.index.corpus.by_id[i] for i in ids]
        budget = self.max_context_tokens
        for attempt in range(4):
            ctx = format_docs(docs, max_tokens=budget)
            try:
                res = self.model.chat([
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"{ctx}\n\nQuestion: {question}\nAnswer:"},
                ], static_prefix_tokens=estimate_tokens(SYSTEM))
                break
            except Exception as e:  # token estimates run low on some text; shrink and retry
                if attempt == 3 or not _context_overflow(e):
                    raise
                budget = int(budget * 0.8)
        return Answer(text=res.text, accessed=ids, usage=res.usage, steps=1,
                      sources=[(d, c.text) for d, c in picked])


AGENT_SYSTEM = (
    "You answer questions about a document collection that you cannot see directly. Use the tools to find "
    "the evidence: search for passages, grep for exact terms or numbers, open documents to read more, and "
    "use sql for questions about the collection itself. Stop calling tools once you have enough evidence, "
    "then answer. " + CITE_RULE
)


class Agentic(Strategy):
    name = "agentic"

    def __init__(self, model, index, max_steps: int = 8, sql: bool = True, mode: str = "hybrid", k: int = 5,
                 sql_store: SQLStore | None = None, **kw):
        super().__init__(model, index)
        self.max_steps, self.mode, self.k = max_steps, mode, k
        self.sql_store = sql_store if sql_store is not None else (SQLStore(index) if sql else None)

    def _answer(self, question, scope):
        tb = Toolbox(self.index, scope, sql=self.sql_store, search_mode=self.mode, search_k=self.k)
        schemas = tb.schemas()
        messages: list[dict] = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": question}]
        usage = Usage()
        prefix = estimate_tokens(AGENT_SYSTEM + json.dumps(schemas))
        for step in range(1, self.max_steps + 1):
            final_turn = step == self.max_steps
            if final_turn:
                messages.append({"role": "user", "content": "Tool budget exhausted. Answer now from what you found."})
            res = self.model.chat(messages, tools=None if final_turn else schemas, static_prefix_tokens=prefix)
            usage += res.usage
            if not res.tool_calls:
                return Answer(text=res.text, accessed=sorted(tb.accessed), usage=usage, steps=step,
                              sources=tb.passages)
            messages.append(res.raw_message or {"role": "assistant", "content": res.text, "tool_calls": [
                {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                for c in res.tool_calls]})
            for c in res.tool_calls:
                messages.append({"role": "tool", "tool_call_id": c.id, "content": tb.call(c.name, c.arguments)})
        return Answer(text="", accessed=sorted(tb.accessed), usage=usage, steps=self.max_steps,
                      error="no final answer", sources=tb.passages)


STRATEGIES: dict[str, type[Strategy]] = {
    s.name: s for s in (NoRetrieval, RAG, RetrieveRead, Agentic)
}


def make_strategy(name: str, model: ChatModel, index: ChunkIndex, **params) -> Strategy:
    kind = params.pop("kind", name)
    if kind not in STRATEGIES:
        raise ValueError(f"unknown strategy {kind!r}; choose from {sorted(STRATEGIES)}")
    return STRATEGIES[kind](model, index, **params)
