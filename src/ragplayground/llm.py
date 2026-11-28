"""Thin client for any OpenAI-compatible endpoint (llama.cpp, vLLM, Ollama, hosted APIs).

Every call returns its token usage and wall time so strategies can report cost and latency.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from typing import Any, Protocol


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0  # as reported by the endpoint (0 if it does not report caching)
    # Tokens of the request that form a prefix shared by every question in a run (e.g. the
    # whole corpus in no-retrieval mode). Used to price provider-side prompt caching when the
    # endpoint does not report it.
    static_prefix_tokens: int = 0
    calls: int = 0
    seconds: float = 0.0

    def __iadd__(self, other: Usage) -> Usage:
        for f in ("prompt_tokens", "completion_tokens", "cached_tokens", "static_prefix_tokens", "calls"):
            setattr(self, f, getattr(self, f) + getattr(other, f))
        self.seconds += other.seconds
        return self

    def to_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ChatResult:
    text: str
    usage: Usage
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_message: dict[str, Any] | None = None


class ChatModel(Protocol):
    name: str

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             static_prefix_tokens: int = 0) -> ChatResult: ...


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def estimate_tokens(text: str) -> int:
    """Cheap, tokenizer-free estimate (~4 characters per token for English)."""
    return max(1, len(text) // 4)


class OpenAICompatible:
    """Chat model behind an OpenAI-compatible /v1/chat/completions endpoint."""

    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 temperature: float = 0.0, max_tokens: int = 1024, timeout: float = 600.0,
                 extra_body: dict | None = None):
        from openai import OpenAI

        self.name = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_body = extra_body or {}
        self._client = OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "not-needed"),
            timeout=timeout,
            max_retries=0,  # retried in _create, with longer waits than the SDK's
        )

    RETRY_WAITS = (5, 10, 20, 40, 60, 60)  # seconds; local servers answer 503 while short of memory

    def _create(self, kwargs: dict) -> tuple[Any, float]:
        """One completion, retried while the server is overloaded (503) or rate-limiting (429).
        The returned seconds cover only the successful call, not the waiting."""
        from openai import APIStatusError

        for wait in (*self.RETRY_WAITS, None):
            t0 = time.perf_counter()
            try:
                return self._client.chat.completions.create(**kwargs), time.perf_counter() - t0
            except APIStatusError as e:
                if wait is None or e.status_code not in (429, 503):
                    raise
                time.sleep(wait)
        raise AssertionError("unreachable")

    def chat(self, messages, tools=None, static_prefix_tokens: int = 0) -> ChatResult:
        kwargs: dict[str, Any] = dict(model=self.name, messages=messages, temperature=self.temperature,
                                      max_tokens=self.max_tokens)
        if tools:
            kwargs["tools"] = tools
        if self.extra_body:
            kwargs["extra_body"] = self.extra_body
        resp, dt = self._create(kwargs)
        msg = resp.choices[0].message
        u = resp.usage
        cached = 0
        details = getattr(u, "prompt_tokens_details", None) if u else None
        if details is not None:
            cached = getattr(details, "cached_tokens", 0) or 0
        usage = Usage(
            prompt_tokens=(u.prompt_tokens if u else 0) or 0,
            completion_tokens=(u.completion_tokens if u else 0) or 0,
            cached_tokens=cached,
            static_prefix_tokens=static_prefix_tokens,
            calls=1,
            seconds=dt,
        )
        calls = []
        for tc in msg.tool_calls or []:
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {"_raw": tc.function.arguments}
            calls.append(ToolCall(id=tc.id, name=tc.function.name, arguments=args))
        return ChatResult(text=msg.content or "", usage=usage, tool_calls=calls,
                          raw_message=msg.model_dump(exclude_none=True))


class OpenAIEmbedder:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 batch_size: int = 64):
        from openai import OpenAI

        self.model = model
        self.batch_size = batch_size
        self._client = OpenAI(
            base_url=base_url or os.environ.get("OPENAI_BASE_URL", "http://localhost:8080/v1"),
            api_key=api_key or os.environ.get("OPENAI_API_KEY", "not-needed"),
        )

    def embed(self, texts):
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            resp = self._client.embeddings.create(model=self.model, input=texts[i:i + self.batch_size])
            out.extend(d.embedding for d in resp.data)
        return out


class LocalEmbedder:
    """sentence-transformers embedder (pip install 'ragplayground[local]')."""

    def __init__(self, model: str = "BAAI/bge-small-en-v1.5", batch_size: int = 64):
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(model)
        self.batch_size = batch_size

    def embed(self, texts):
        return self._model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True).tolist()
