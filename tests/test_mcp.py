"""End-to-end: start `ragplay mcp` over stdio and talk to it with a real MCP client."""

from __future__ import annotations

import asyncio
import json
import sys

import pytest

from conftest import ROOT

mcp = pytest.importorskip("mcp")


async def _session(groups: str | None):
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    args = ["-m", "ragplayground.cli", "mcp", "--corpus", str(ROOT / "ci" / "corpus")]
    if groups:
        args += ["--groups", groups]
    params = StdioServerParameters(command=sys.executable, args=args)
    async with stdio_client(params) as (read, write), ClientSession(read, write) as session:
        await session.initialize()
        tools = {t.name: t for t in (await session.list_tools()).tools}

        async def call(name, **kw):
            res = await session.call_tool(name, kw)
            structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
            if structured is not None:
                return structured.get("result", structured) if isinstance(structured, dict) else structured
            blocks = [json.loads(c.text) for c in res.content if getattr(c, "text", None)]
            return blocks[0] if len(blocks) == 1 else blocks

        return tools, await call("search", query="hotel limit Paris", k=3), \
            await call("open_document", doc_id="travel_policy", length=200), \
            await call("sql", query="SELECT count(*) AS n FROM documents"), \
            await call("sql", query="SELECT * FROM _documents")


def test_mcp_server_round_trip():
    tools, hits, doc, count, forbidden = asyncio.run(_session("engineering"))
    assert set(tools) == {"search", "grep", "list_documents", "open_document", "sql"}
    assert all(t.annotations and t.annotations.read_only_hint for t in tools.values())
    assert hits[0]["doc_id"] == "travel_policy"
    assert doc["doc_id"] == "travel_policy" and doc["text"]
    assert count["rows"] == [[8]]
    assert "error" in forbidden  # private tables are not reachable
