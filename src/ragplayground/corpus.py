"""Documents, access control and chunking."""

from __future__ import annotations

import hashlib
import json
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

from .llm import estimate_tokens

PUBLIC = "public"


@dataclass
class Document:
    id: str
    title: str
    text: str
    # Groups allowed to read this document. A user sees a document if they share a group
    # with it; "public" is readable by everyone.
    acl: frozenset[str] = frozenset({PUBLIC})
    meta: dict = field(default_factory=dict)

    @property
    def tokens(self) -> int:
        return estimate_tokens(self.text)


@dataclass(frozen=True)
class Scope:
    """Who is asking. ``groups=None`` means unrestricted (no permission filtering)."""

    user: str = "anonymous"
    groups: frozenset[str] | None = None

    def allows(self, doc: Document) -> bool:
        if self.groups is None:
            return True
        return PUBLIC in doc.acl or bool(self.groups & doc.acl)


UNRESTRICTED = Scope()


@dataclass
class Chunk:
    doc_id: str
    index: int
    text: str


class Corpus:
    def __init__(self, docs: list[Document]):
        ids = [d.id for d in docs]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate document ids in corpus")
        self.docs = docs
        self.by_id = {d.id: d for d in docs}

    def __len__(self) -> int:
        return len(self.docs)

    @property
    def tokens(self) -> int:
        return sum(d.tokens for d in self.docs)

    def visible(self, scope: Scope) -> list[Document]:
        return [d for d in self.docs if scope.allows(d)]

    def chunks(self, size: int = 256, overlap: int = 32) -> list[Chunk]:
        """Word-window chunks (size/overlap in words)."""
        out = []
        step = max(size - overlap, 1)
        for d in self.docs:
            words = d.text.split()
            for i, start in enumerate(range(0, max(len(words), 1), step)):
                piece = " ".join(words[start:start + size])
                if piece:
                    out.append(Chunk(d.id, i, piece))
                if start + size >= len(words):
                    break
        return out

    def subset(self, ids: list[str]) -> Corpus:
        return Corpus([self.by_id[i] for i in ids])


# ---------------------------------------------------------------- loading


def doc_id_for(name: str) -> str:
    stem = re.sub(r"[^a-zA-Z0-9]+", "_", Path(name).stem).strip("_").lower()
    return stem[:80] or hashlib.sha1(name.encode()).hexdigest()[:12]


def _pdf_text(path: Path) -> str:
    from pypdf import PdfReader

    return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)


def load_documents(path: str | Path, cache: bool = True) -> list[Document]:
    """Load documents from a directory (.pdf/.txt/.md) or a JSONL file of
    ``{"id", "title", "text", "acl"?}`` records. PDF text is cached next to the PDF."""
    path = Path(path)
    if path.suffix == ".jsonl":
        docs = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            docs.append(Document(id=str(r["id"]), title=r.get("title", r["id"]), text=r["text"],
                                 acl=frozenset(r.get("acl") or [PUBLIC]), meta=r.get("meta", {})))
        return docs

    docs = []
    for f in sorted(path.iterdir()):
        if f.suffix.lower() == ".pdf":
            txt_cache = f.with_suffix(".pdf.txt")
            if cache and txt_cache.exists():
                text = txt_cache.read_text()
            else:
                text = _pdf_text(f)
                if cache:
                    txt_cache.write_text(text)
        elif f.suffix.lower() in (".txt", ".md") and not f.name.endswith(".pdf.txt"):
            text = f.read_text()
        else:
            continue
        docs.append(Document(id=doc_id_for(f.name), title=f.stem, text=text, meta={"file_name": f.name}))
    return docs


def build_sweep_corpus(targets: list[Document], distractors: list[Document], size: int,
                       seed: int = 0) -> Corpus:
    """Fixed target documents (the ones questions are about) plus ``size - len(targets)``
    distractors, sampled deterministically. Larger sizes are supersets of smaller ones, so
    the haystack grows while the questions stay the same."""
    if size < len(targets):
        raise ValueError(f"corpus size {size} smaller than the {len(targets)} target documents")
    pool = list(distractors)
    random.Random(seed).shuffle(pool)
    need = size - len(targets)
    if need > len(pool):
        raise ValueError(f"need {need} distractors, only {len(pool)} available")
    return Corpus(list(targets) + pool[:need])
