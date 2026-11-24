"""Serve the retrieval tools over MCP (pip install 'ragplayground[mcp]').

    ragplay mcp --corpus qa_docs --groups engineering

The server is bound to one scope for its lifetime: an MCP client connected to it can only
ever see documents that scope allows.
"""

from __future__ import annotations

from .corpus import Corpus, Scope, load_documents
from .index import ChunkIndex
from .llm import Embedder
from .tools import SQLStore, Toolbox


def serve(corpus_path: str, groups: list[str] | None = None, embedder: Embedder | None = None,
          search_mode: str = "hybrid", sql: bool = True) -> None:
    from mcp.server.mcpserver import MCPServer
    from mcp.types import ToolAnnotations

    corpus = Corpus(load_documents(corpus_path))
    index = ChunkIndex(corpus, embedder=embedder)
    scope = Scope("mcp", frozenset(groups) if groups else None)
    tb = Toolbox(index, scope, sql=SQLStore(index) if sql else None,
                 search_mode=search_mode if embedder else "bm25")

    app = MCPServer("ragplayground", instructions=(
        "Search and read a document collection. Every tool is read-only and limited to the documents "
        "this server's permission scope allows."))
    ro = ToolAnnotations(read_only_hint=True, destructive_hint=False, idempotent_hint=True, open_world_hint=False)

    @app.tool(annotations=ro)
    def search(query: str, k: int = 5) -> list[dict]:
        """Semantic + keyword search over the document collection. Returns ranked passages."""
        return tb.search(query, k)

    @app.tool(annotations=ro)
    def grep(pattern: str, max_matches: int = 20) -> list[dict]:
        """Case-insensitive regex search; returns matching lines with their document id."""
        return tb.grep(pattern, max_matches)

    @app.tool(annotations=ro)
    def list_documents(offset: int = 0, limit: int = 50) -> list[dict]:
        """List documents (id, title, size in tokens)."""
        return tb.list_documents(offset, limit)

    @app.tool(annotations=ro)
    def open_document(doc_id: str, offset: int = 0, length: int = 4000) -> dict:
        """Read part of a document by character offset (max 12000 chars per call)."""
        return tb.open_document(doc_id, offset, length)

    if sql:
        @app.tool(name="sql", annotations=ro)
        def sql_query(query: str) -> dict:
            """Read-only SQLite query over views documents(id, title, n_tokens) and chunks(doc_id, idx, text)."""
            return tb.sql(query)

    app.run()
