"""Chunk index: BM25, dense, or hybrid (reciprocal rank fusion).

Permission filtering happens inside ranking: chunks of documents outside the caller's
scope are masked before top-k selection, so they can never be returned or counted.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from .corpus import UNRESTRICTED, Chunk, Corpus, Scope
from .llm import Embedder

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset(
    ["a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the", "this", "to", "was", "were", "with", "which", "what", "how", "why", "who", "when", "where", "does", "do", "did", "can"]
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


class BM25:
    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.n = len(texts)
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = np.zeros(self.n, dtype=np.float32)
        for i, t in enumerate(texts):
            toks = tokenize(t)
            lengths[i] = len(toks)
            for term, tf in Counter(toks).items():
                postings[term].append((i, tf))
        self.avgdl = float(lengths.mean()) if self.n else 0.0
        self.lengths = lengths
        self.postings = {
            t: (np.array([i for i, _ in p], dtype=np.int64), np.array([f for _, f in p], dtype=np.float32))
            for t, p in postings.items()
        }

    def scores(self, query: str) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            idx, tf = self.postings[term]
            idf = math.log(1 + (self.n - len(idx) + 0.5) / (len(idx) + 0.5))
            denom = tf + self.k1 * (1 - self.b + self.b * self.lengths[idx] / (self.avgdl or 1))
            s[idx] += idf * tf * (self.k1 + 1) / denom
        return s


class EmbeddingCache:
    """On-disk cache of chunk embeddings so growing sweep corpora only embed new chunks."""

    def __init__(self, directory: str | Path | None, model_key: str):
        self.dir = Path(directory) / hashlib.sha1(model_key.encode()).hexdigest()[:10] if directory else None
        if self.dir:
            self.dir.mkdir(parents=True, exist_ok=True)

    def embed(self, embedder: Embedder, texts: list[str]) -> np.ndarray:
        keys = [hashlib.sha1(t.encode()).hexdigest() for t in texts]
        vecs: dict[str, np.ndarray] = {}
        if self.dir:
            for k in set(keys):
                f = self.dir / f"{k}.npy"
                if f.exists():
                    vecs[k] = np.load(f)
        missing = [i for i, k in enumerate(keys) if k not in vecs]
        if missing:
            new = embedder.embed([texts[i] for i in missing])
            for i, v in zip(missing, new):
                arr = np.asarray(v, dtype=np.float32)
                vecs[keys[i]] = arr
                if self.dir:
                    np.save(self.dir / f"{keys[i]}.npy", arr)
        mat = np.stack([vecs[k] for k in keys]) if keys else np.zeros((0, 1), dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        return mat / np.where(norms == 0, 1, norms)


class ChunkIndex:
    def __init__(self, corpus: Corpus, chunk_size: int = 256, overlap: int = 32,
                 embedder: Embedder | None = None, cache: EmbeddingCache | None = None):
        self.corpus = corpus
        self.chunks: list[Chunk] = corpus.chunks(chunk_size, overlap)
        self.chunk_doc = self._doc_positions()
        self.bm25 = BM25([c.text for c in self.chunks])
        self.embedder = embedder
        self.vectors = None
        if embedder is not None:
            self.vectors = (cache or EmbeddingCache(None, "none")).embed(embedder, [c.text for c in self.chunks])

    def _doc_positions(self) -> np.ndarray:
        pos = {d.id: i for i, d in enumerate(self.corpus.docs)}
        return np.array([pos[c.doc_id] for c in self.chunks], dtype=np.int64)

    def _mask(self, scope: Scope) -> np.ndarray:
        allowed = np.array([scope.allows(d) for d in self.corpus.docs], dtype=bool)
        return allowed[self.chunk_doc]

    def _rank(self, scores: np.ndarray, mask: np.ndarray, k: int) -> list[int]:
        s = np.where(mask, scores, -np.inf)
        k = min(k, int(mask.sum()))
        if k <= 0:
            return []
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return [int(i) for i in top if np.isfinite(s[i])]

    def search(self, query: str, k: int = 5, scope: Scope = UNRESTRICTED, mode: str = "hybrid",
               candidates: int = 50) -> list[tuple[Chunk, float]]:
        mask = self._mask(scope)
        if mode == "dense" or (mode == "hybrid" and self.vectors is not None):
            if self.vectors is None:
                raise ValueError("dense search needs an embedder")
            q = np.asarray(self.embedder.embed([query])[0], dtype=np.float32)
            q /= np.linalg.norm(q) or 1
            dense = self.vectors @ q
        if mode == "bm25" or (mode == "hybrid" and self.vectors is None):
            sc = self.bm25.scores(query)
            ids = self._rank(sc, mask, k)
            return [(self.chunks[i], float(sc[i])) for i in ids]
        if mode == "dense":
            ids = self._rank(dense, mask, k)
            return [(self.chunks[i], float(dense[i])) for i in ids]
        # hybrid: reciprocal rank fusion of BM25 and dense candidate lists
        rrf: dict[int, float] = defaultdict(float)
        for ranked in (self._rank(self.bm25.scores(query), mask, candidates), self._rank(dense, mask, candidates)):
            for r, i in enumerate(ranked):
                rrf[i] += 1.0 / (60 + r + 1)
        ids = sorted(rrf, key=rrf.get, reverse=True)[:k]
        return [(self.chunks[i], rrf[i]) for i in ids]

    def search_documents(self, query: str, m: int = 3, scope: Scope = UNRESTRICTED, mode: str = "hybrid",
                         chunk_k: int = 50) -> list[str]:
        """Top-m document ids, ranked by their best chunk."""
        return [d for d, _ in self.search_documents_with_chunks(query, m, scope, mode, chunk_k)]

    def search_documents_with_chunks(self, query: str, m: int = 3, scope: Scope = UNRESTRICTED,
                                     mode: str = "hybrid", chunk_k: int = 50) -> list[tuple[str, Chunk]]:
        """Top-m (document id, best chunk) pairs."""
        best: dict[str, Chunk] = {}
        for chunk, _ in self.search(query, k=chunk_k, scope=scope, mode=mode, candidates=max(chunk_k, 50)):
            best.setdefault(chunk.doc_id, chunk)
            if len(best) == m:
                break
        return list(best.items())
