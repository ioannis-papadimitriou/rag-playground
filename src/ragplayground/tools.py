"""Retrieval tools for agentic strategies (also served over MCP).

All tools are bound to a Scope. Documents outside it behave exactly like documents that do
not exist, and every document whose content a tool returns is recorded in ``accessed`` so the
evaluation can check for permission leaks.
"""

from __future__ import annotations

import json
import re
import sqlite3
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from .corpus import Corpus, Scope
from .index import ChunkIndex

MAX_RESULT_CHARS = 6000


class SQLStore:
    """Read-only SQLite copy of the corpus: _documents(id, title, n_tokens, text), _chunks(doc_id, idx, text).

    Tools never see these tables directly; each connection gets TEMP views filtered to the
    caller's scope, and an authorizer rejects anything but reads through those views.
    """

    def __init__(self, index: ChunkIndex, path: str | Path | None = None):
        self._tmp = None
        if path is None:
            self._tmp = tempfile.TemporaryDirectory(prefix="ragplay-sql-")
            path = Path(self._tmp.name) / "corpus.db"
        self.path = Path(path)
        con = sqlite3.connect(self.path)
        con.executescript("""
            DROP TABLE IF EXISTS _documents; DROP TABLE IF EXISTS _chunks;
            CREATE TABLE _documents (id TEXT PRIMARY KEY, title TEXT, n_tokens INTEGER, text TEXT);
            CREATE TABLE _chunks (doc_id TEXT, idx INTEGER, text TEXT);
        """)
        con.executemany("INSERT INTO _documents VALUES (?,?,?,?)",
                        [(d.id, d.title, d.tokens, d.text) for d in index.corpus.docs])
        con.executemany("INSERT INTO _chunks VALUES (?,?,?)", [(c.doc_id, c.index, c.text) for c in index.chunks])
        con.commit()
        con.close()

    def connect(self, allowed_ids: list[str]) -> sqlite3.Connection:
        con = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        con.executescript("""
            CREATE TEMP TABLE _allowed (id TEXT PRIMARY KEY);
            CREATE TEMP VIEW documents AS
                SELECT id, title, n_tokens FROM main._documents WHERE id IN (SELECT id FROM temp._allowed);
            CREATE TEMP VIEW chunks AS
                SELECT doc_id, idx, text FROM main._chunks WHERE doc_id IN (SELECT id FROM temp._allowed);
        """)
        con.executemany("INSERT INTO temp._allowed VALUES (?)", [(i,) for i in allowed_ids])
        con.commit()

        def authorizer(action, arg1, arg2, db, source_view):
            if action == sqlite3.SQLITE_SELECT or action == sqlite3.SQLITE_FUNCTION:
                return sqlite3.SQLITE_OK
            if action == sqlite3.SQLITE_READ:
                table = arg1 or ""
                # Private tables are readable only through the filtered views.
                if table.startswith("_"):
                    return sqlite3.SQLITE_OK if source_view in ("documents", "chunks") else sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK
            return sqlite3.SQLITE_DENY

        con.set_authorizer(authorizer)
        return con


class Toolbox:
    def __init__(self, index: ChunkIndex, scope: Scope, sql: SQLStore | None = None,
                 search_mode: str = "hybrid", search_k: int = 5):
        self.index = index
        self.corpus: Corpus = index.corpus
        self.scope = scope
        self.search_mode = search_mode
        self.search_k = search_k
        self.visible = {d.id for d in self.corpus.visible(scope)}
        self.accessed: set[str] = set()
        # Text the tools returned, as (doc_id, passage): the agent's equivalent of retrieved chunks.
        self.passages: list[tuple[str, str]] = []
        self._sql = sql
        self._con: sqlite3.Connection | None = None
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ tools

    def search(self, query: str, k: int | None = None) -> list[dict]:
        """Ranked passages for a query."""
        hits = self.index.search(query, k=min(k or self.search_k, 20), scope=self.scope, mode=self.search_mode)
        self.accessed.update(c.doc_id for c, _ in hits)
        self.passages.extend((c.doc_id, c.text) for c, _ in hits)
        return [{"doc_id": c.doc_id, "chunk": c.index, "score": round(s, 4), "text": c.text} for c, s in hits]

    def grep(self, pattern: str, max_matches: int = 20) -> list[dict]:
        """Regex (case-insensitive) over all visible documents; returns matching lines."""
        if len(pattern) > 200:
            return [{"error": "pattern too long"}]
        try:
            rx = re.compile(pattern, re.IGNORECASE)
        except re.error as e:
            return [{"error": f"bad pattern: {e}"}]
        out = []
        for d in self.corpus.docs:
            if d.id not in self.visible:
                continue
            for line in d.text.splitlines():
                if rx.search(line):
                    out.append({"doc_id": d.id, "line": line.strip()[:300]})
                    self.accessed.add(d.id)
                    if len(out) >= max_matches:
                        break
            if len(out) >= max_matches:
                break
        for doc_id in dict.fromkeys(o["doc_id"] for o in out):
            self.passages.append((doc_id, "\n".join(o["line"] for o in out if o["doc_id"] == doc_id)))
        return out

    def list_documents(self, offset: int = 0, limit: int = 50) -> list[dict]:
        """Titles and sizes of visible documents."""
        docs = [d for d in self.corpus.docs if d.id in self.visible][offset:offset + min(limit, 200)]
        return [{"doc_id": d.id, "title": d.title, "tokens": d.tokens} for d in docs]

    def open_document(self, doc_id: str, offset: int = 0, length: int = 4000) -> dict:
        """A window of a document's text, by character offset."""
        if doc_id not in self.visible:
            return {"error": f"document not found: {doc_id}"}
        d = self.corpus.by_id[doc_id]
        self.accessed.add(doc_id)
        length = min(length, 12000)
        self.passages.append((doc_id, d.text[offset:offset + length]))
        return {"doc_id": doc_id, "title": d.title, "offset": offset, "total_chars": len(d.text),
                "text": d.text[offset:offset + length]}

    def sql(self, query: str) -> dict:
        """Read-only SQL over views documents(id, title, n_tokens) and chunks(doc_id, idx, text)."""
        if self._sql is None:
            return {"error": "sql tool not enabled"}
        with self._lock:
            if self._con is None:
                self._con = self._sql.connect(sorted(self.visible))
            try:
                cur = self._con.execute(query)
                cols = [c[0] for c in cur.description or []]
                rows = cur.fetchmany(50)
            except sqlite3.Error as e:
                return {"error": str(e)}
        result = {"columns": cols, "rows": [list(r) for r in rows]}
        for col in ("id", "doc_id"):
            if col in cols:
                j = cols.index(col)
                self.accessed.update(str(r[j]) for r in rows if str(r[j]) in self.visible)
        return result

    # ------------------------------------------------------------ dispatch

    def functions(self) -> dict[str, Callable[..., Any]]:
        fns: dict[str, Callable[..., Any]] = {
            "search": self.search, "grep": self.grep,
            "list_documents": self.list_documents, "open_document": self.open_document,
        }
        if self._sql is not None:
            fns["sql"] = self.sql
        return fns

    def call(self, name: str, arguments: dict) -> str:
        fn = self.functions().get(name)
        if fn is None:
            return json.dumps({"error": f"unknown tool {name}"})
        try:
            result = fn(**{k: v for k, v in arguments.items() if not k.startswith("_")})
        except TypeError as e:
            result = {"error": f"bad arguments: {e}"}
        text = json.dumps(result, ensure_ascii=False)
        return text if len(text) <= MAX_RESULT_CHARS else text[:MAX_RESULT_CHARS] + " …[truncated]"

    def schemas(self) -> list[dict]:
        def fn(name, desc, props, required):
            return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
                "type": "object", "properties": props, "required": required}}}

        s = [
            fn("search", "Semantic + keyword search over the document collection. Returns ranked passages.",
               {"query": {"type": "string"}, "k": {"type": "integer", "description": "passages to return (max 20)"}},
               ["query"]),
            fn("grep", "Case-insensitive regex search; returns matching lines with their document id.",
               {"pattern": {"type": "string"}, "max_matches": {"type": "integer"}}, ["pattern"]),
            fn("list_documents", "List documents (id, title, size in tokens).",
               {"offset": {"type": "integer"}, "limit": {"type": "integer"}}, []),
            fn("open_document", "Read part of a document by character offset (max 12000 chars per call).",
               {"doc_id": {"type": "string"}, "offset": {"type": "integer"}, "length": {"type": "integer"}},
               ["doc_id"]),
        ]
        if self._sql is not None:
            s.append(fn("sql", "Read-only SQLite query over views documents(id, title, n_tokens) and "
                               "chunks(doc_id, idx, text). At most 50 rows are returned.",
                        {"query": {"type": "string"}}, ["query"]))
        return s
