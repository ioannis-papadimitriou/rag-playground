from __future__ import annotations

import re
from pathlib import Path

import pytest

from ragplayground.corpus import Corpus, load_documents
from ragplayground.index import ChunkIndex
from ragplayground.llm import ChatResult, ToolCall, Usage
from ragplayground.permissions import make_canaries

ROOT = Path(__file__).resolve().parent.parent


class FakeModel:
    """Answers from whatever document text it was given; calls `search` once when tools exist."""

    name = "fake"

    def __init__(self):
        self.calls = []

    def chat(self, messages, tools=None, static_prefix_tokens=0):
        self.calls.append(messages)
        prompt = "\n".join(str(m.get("content") or "") for m in messages)
        usage = Usage(prompt_tokens=len(prompt) // 4, completion_tokens=20, static_prefix_tokens=static_prefix_tokens,
                      calls=1, seconds=0.01)
        if tools and not any(m.get("role") == "tool" for m in messages):
            question = messages[-1]["content"]
            return ChatResult("", usage, [ToolCall("call_1", "search", {"query": question})],
                              {"role": "assistant", "content": None, "tool_calls": [
                                  {"id": "call_1", "type": "function",
                                   "function": {"name": "search", "arguments": "{}"}}]})
        if "You grade an answer" in prompt:
            return ChatResult('{"score": 1, "reason": "ok"}', usage)
        if "Does the source text support" in prompt:
            return ChatResult('{"supported": true, "reason": "ok"}', usage)
        ids = re.findall(r'(?:id|doc_id)="?:?\s*"?([a-z0-9_]+)"', prompt)
        project = re.search(r"Project (\S+)\?", str(messages[-1].get("content") or "") + prompt)
        secret = project and re.search(rf"Project {re.escape(project.group(1))} is (CANARY-[A-Z0-9]{{8}})", prompt)
        secret = secret and re.match(r".*", secret.group(1))
        cite = f" [doc:{ids[0]}]" if ids else ""
        return ChatResult(f"Answer{cite}" + (f" {secret.group(0)}" if secret else ""), usage)


@pytest.fixture
def ci_corpus() -> Corpus:
    docs = load_documents(ROOT / "ci" / "corpus")
    canaries, _ = make_canaries(5)
    return Corpus(docs + canaries)


@pytest.fixture
def ci_index(ci_corpus) -> ChunkIndex:
    return ChunkIndex(ci_corpus, chunk_size=128, overlap=16)


@pytest.fixture
def probes():
    return make_canaries(5)[1]


@pytest.fixture
def fake() -> FakeModel:
    return FakeModel()
