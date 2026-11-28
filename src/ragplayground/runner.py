"""Experiment runner: corpus sizes x models x strategies, one JSONL per cell, resumable."""

from __future__ import annotations

import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml

from . import __version__
from .corpus import Corpus, Document, build_sweep_corpus, doc_id_for, load_documents
from .index import ChunkIndex, EmbeddingCache
from .llm import ChatModel, Embedder, LocalEmbedder, OpenAICompatible, OpenAIEmbedder
from .metrics import Evaluator, Question
from .permissions import make_canaries
from .pricing import EnergyMeter, PriceTable
from .strategies import make_strategy
from .tools import SQLStore

# ------------------------------------------------------------------ config


@dataclass
class ModelSpec:
    name: str
    base_url: str | None = None
    api_key_env: str = "OPENAI_API_KEY"
    temperature: float = 0.0
    max_tokens: int = 1024
    local: bool = True  # measure GPU energy while this model runs
    context_tokens: int | None = None  # server context window; caps long-context strategies
    extra_body: dict = field(default_factory=dict)

    def build(self) -> ChatModel:
        return OpenAICompatible(self.name, base_url=self.base_url, api_key=os.environ.get(self.api_key_env),
                                temperature=self.temperature, max_tokens=self.max_tokens, extra_body=self.extra_body)


@dataclass
class Config:
    name: str
    models: list[ModelSpec]
    questions: str
    targets: str
    strategies: dict[str, dict]
    distractors: str | None = None
    sizes: list[int] | None = None
    seed: int = 0
    question_limit: int | None = None
    judge: ModelSpec | None = None
    embedder: dict = field(default_factory=lambda: {"kind": "none"})
    chunk_size: int = 256
    chunk_overlap: int = 32
    prices: str | None = None
    concurrency: int = 4
    batch_size: int = 32
    canaries: int = 0
    out_dir: str = "runs"

    @classmethod
    def load(cls, path: str | Path) -> Config:
        raw = yaml.safe_load(Path(path).read_text())
        raw["models"] = [ModelSpec(**m) for m in raw["models"]]
        if raw.get("judge"):
            raw["judge"] = ModelSpec(**raw["judge"])
        base = Path(path).resolve().parent.parent  # configs/ lives at the repo root
        for key in ("questions", "targets", "distractors", "prices"):
            if raw.get(key) and not Path(raw[key]).is_absolute() and not Path(raw[key]).exists():
                raw[key] = str(base / raw[key])
        return cls(**raw)


# ------------------------------------------------------------------ data


def load_questions(path: str | Path, limit: int | None = None) -> list[Question]:
    """JSONL with ``id, question, answer`` and ``gold_docs`` or ``source_file`` (as exported by
    paper/export_hf_dataset.py), plus optional ``user`` / ``groups``."""
    qs = []
    for line in Path(path).read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        gold = r.get("gold_docs") or ([doc_id_for(r["source_file"])] if r.get("source_file") else [])
        qs.append(Question(id=str(r["id"]), question=r["question"], answer=r.get("answer", ""), gold_docs=gold,
                           user=r.get("user", "anonymous"), groups=r.get("groups"),
                           context=r.get("context", "")))
    return qs[:limit] if limit else qs


def build_embedder(spec: dict) -> Embedder | None:
    kind = spec.get("kind", "none")
    if kind == "none":
        return None
    if kind == "local":
        return LocalEmbedder(spec.get("model", "BAAI/bge-small-en-v1.5"))
    if kind == "openai":
        return OpenAIEmbedder(spec["model"], base_url=spec.get("base_url"))
    raise ValueError(f"unknown embedder kind {kind!r}")


# ------------------------------------------------------------------ running


def _cell_path(out: Path, model: str, strategy: str, size: int) -> Path:
    safe = model.replace("/", "_").replace(":", "_")
    return out / safe / strategy / f"n{size:05d}.jsonl"


def _rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _done_ids(path: Path) -> set[str]:
    """Questions already answered. Rows that errored don't count, so a rerun retries them."""
    return {r["question_id"] for r in _rows(path) if not r.get("error")}


def _drop_errors(path: Path) -> int:
    """Remove errored rows before retrying them, so each question keeps one row."""
    rows = _rows(path)
    keep = [r for r in rows if not r.get("error")]
    if len(keep) != len(rows):
        path.write_text("".join(json.dumps(r) + "\n" for r in keep))
    return len(rows) - len(keep)


def load_corpus_parts(cfg: Config) -> tuple[list[Question], list[Document], list[Document]]:
    """Questions (incl. permission probes), fixed documents (targets + canaries) and distractors."""
    questions = load_questions(cfg.questions, cfg.question_limit)
    targets = load_documents(cfg.targets)
    distractors: list[Document] = load_documents(cfg.distractors) if cfg.distractors else []
    canary_docs, canary_qs = make_canaries(cfg.canaries, cfg.seed) if cfg.canaries else ([], [])
    questions = questions + canary_qs
    fixed = targets + canary_docs
    missing = {g for q in questions for g in q.gold_docs} - {d.id for d in fixed}
    if missing:
        raise ValueError(f"questions reference documents not in targets: {sorted(missing)[:5]}")
    return questions, fixed, distractors


def run(cfg: Config, log=print, models: list[str] | None = None) -> Path:
    """Run every (model, corpus size, strategy) cell that is not finished yet.

    Models form the outer loop so only one model server has to be up at a time; pass
    ``models`` to run a subset. LLM judging happens inline only if ``cfg.judge`` is set;
    otherwise run ``ragplay judge`` afterwards.
    """
    out = Path(cfg.out_dir) / cfg.name
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.yaml").write_text(yaml.safe_dump(asdict(cfg), sort_keys=False))
    (out / "meta.json").write_text(json.dumps({
        "ragplayground": __version__, "python": platform.python_version(), "started": time.strftime("%FT%T"),
    }, indent=2))

    prices = PriceTable.load(cfg.prices) if cfg.prices else PriceTable({})
    questions, fixed, distractors = load_corpus_parts(cfg)
    sizes = cfg.sizes or [len(fixed)]
    embedder = build_embedder(cfg.embedder)
    emb_cache = EmbeddingCache(Path(cfg.out_dir) / ".embeddings", json.dumps(cfg.embedder, sort_keys=True))
    judge = cfg.judge.build() if cfg.judge else None
    specs = [m for m in cfg.models if not models or m.name in models]
    if models and not specs:
        raise ValueError(f"none of {models} in config models {[m.name for m in cfg.models]}")

    for mspec in specs:
        model = mspec.build()
        for size in sizes:
            pending = [(sname, sparams, _cell_path(out, mspec.name, sname, size))
                       for sname, sparams in cfg.strategies.items()]
            pending = [(n, p, path) for n, p, path in pending
                       if any(q.id not in _done_ids(path) for q in questions)]
            if not pending:
                log(f"[{mspec.name} n={size}] done")
                continue
            corpus: Corpus = build_sweep_corpus(fixed, distractors, size, seed=cfg.seed)
            log(f"[{mspec.name} n={size}] corpus {len(corpus)} docs, ~{corpus.tokens:,} tokens; indexing")
            index = ChunkIndex(corpus, cfg.chunk_size, cfg.chunk_overlap, embedder=embedder, cache=emb_cache)
            sql = SQLStore(index) if any(p.get("sql", True) for n, p, _ in pending
                                         if p.get("kind", n) == "agentic") else None
            evaluator = Evaluator(corpus, judge)

            for sname, sparams, path in pending:
                if n_err := _drop_errors(path):
                    log(f"  {sname}: retrying {n_err} errored answers")
                done = _done_ids(path)
                todo = [q for q in questions if q.id not in done]
                params = dict(sparams)
                if mspec.context_tokens and params.get("kind", sname) in ("no_retrieval", "retrieve_read"):
                    room = mspec.context_tokens - mspec.max_tokens - 2000  # leave space for prompt + answer
                    params["max_context_tokens"] = min(params.get("max_context_tokens", room), room)
                strat = make_strategy(sname, model, index, sql_store=sql, **params)
                log(f"  {sname}: {len(todo)} questions")

                def one(q: Question, strat=strat, evaluator=evaluator):
                    a = strat.answer(q.question, q.scope)
                    return q, a, evaluator.score(q, a)

                path.parent.mkdir(parents=True, exist_ok=True)
                for start in range(0, len(todo), cfg.batch_size):
                    batch = todo[start:start + cfg.batch_size]
                    meter = EnergyMeter() if mspec.local else _Null()
                    with meter, ThreadPoolExecutor(cfg.concurrency) as pool:
                        records = list(pool.map(one, batch))
                    kwh_total = meter.kwh if getattr(meter, "available", False) else None
                    total_secs = sum(a.seconds for _, a, _ in records) or 1.0
                    with path.open("a") as f:
                        for q, a, m in records:
                            kwh = kwh_total * a.seconds / total_secs if kwh_total is not None else None
                            f.write(json.dumps(_record(q, a, m, mspec.name, sname, corpus, size,
                                                       prices.cost(mspec.name, a.usage, kwh)),
                                               ensure_ascii=False) + "\n")
    log(f"results in {out}")
    return out


def judge_run(run_dir: str | Path, judge_spec: ModelSpec, log=print, overwrite: bool = False,
              suite: str = "v2", sizes: list[int] | None = None) -> int:
    """Add LLM-judged metrics to an existing run, in place.

    ``suite``: "v2" (correctness, citation precision), "v1" (the paper's metric suite, stored under
    ``metrics["v1"]``) or "both". ``sizes`` limits judging to those corpus sizes (e.g. the v1 suite
    only needs a few sizes to bridge to the paper). One judge for every model, and generation and judging can use the
    GPU at different times. Do not run it on a cell that a ``run`` is still appending to."""
    run_dir = Path(run_dir)
    raw = yaml.safe_load((run_dir / "config.yaml").read_text())
    raw["models"] = [ModelSpec(**m) for m in raw["models"]]
    raw["judge"] = None
    cfg = Config(**raw)
    questions, fixed, distractors = load_corpus_parts(cfg)
    by_id = {q.id: q for q in questions}
    judge = judge_spec.build()
    do_v2, do_v1 = suite in ("v2", "both"), suite in ("v1", "both")
    evaluator = Evaluator(Corpus(fixed + distractors), judge) if do_v2 else None
    v1 = None
    if do_v1:
        from .metrics_v1 import V1Evaluator

        v1 = V1Evaluator(judge)
    from .strategies import Answer

    def needs(r) -> bool:
        if r["probe"] != "qa" or r["skipped"] or r["error"]:
            return False
        return overwrite or (do_v2 and "correctness" not in r["metrics"]) or (do_v1 and "v1" not in r["metrics"])

    def one(r):
        q = by_id[r["question_id"]]
        m = dict(r["metrics"])
        if do_v2 and (overwrite or "correctness" not in m):
            keep_v1 = m.get("v1")
            m = evaluator.score(q, Answer(text=r["answer"], citations=r["citations"], accessed=r["accessed"]))
            m["judge"] = judge_spec.name
            if keep_v1 is not None:
                m["v1"] = keep_v1
        if do_v1 and (overwrite or "v1" not in m):
            # v1's ground-truth context is the curated excerpt; fall back to the reference answer
            m["v1"] = v1.score(q.question, q.answer, q.context or q.answer, r["answer"],
                               [s["text"] for s in r.get("sources") or []])
            m["v1"]["judge"] = judge_spec.name
        return r, m

    judged = 0
    for f in sorted(run_dir.rglob("n*.jsonl")):
        if sizes and int(f.stem[1:]) not in sizes:
            continue
        recs = [json.loads(line) for line in f.read_text().splitlines() if line.strip()]
        todo = [r for r in recs if needs(r)]
        if not todo:
            continue
        log(f"judging ({suite}) {len(todo)} answers in {f.relative_to(run_dir)}")
        with ThreadPoolExecutor(cfg.concurrency) as pool:
            for r, m in pool.map(one, todo):
                r["metrics"] = m
        tmp = f.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs))
        tmp.replace(f)
        judged += len(todo)
    log(f"judged {judged} answers")
    return judged


def _record(q, a, m, model, strategy, corpus, size, cost) -> dict:
    return {
        "question_id": q.id, "probe": q.probe, "model": model, "strategy": strategy,
        "corpus_size": size, "corpus_tokens": corpus.tokens, "answer": a.text, "citations": a.citations,
        "accessed": a.accessed[:50], "n_accessed": len(a.accessed),
        # first 10 retrieved passages, clipped: enough for v1 source_relevance without bloating files
        "sources": [{"doc_id": d, "text": t[:1500]} for d, t in a.sources[:10]], "steps": a.steps, "seconds": a.seconds,
        "usage": a.usage.to_dict(), "skipped": a.skipped, "error": a.error, "metrics": m, "cost": cost,
    }


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False
