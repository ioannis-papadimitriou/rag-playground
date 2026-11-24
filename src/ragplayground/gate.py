"""Regression gate for CI.

``retrieval`` checks need no model and are deterministic: recall@k / MRR of each search mode
on a fixed question set, and a permission sweep over every tool. ``generation`` checks run the
strategies against a (small) model and compare summary metrics with tolerances.

Baseline file (JSON)::

    {"retrieval": {"bm25": {"recall@5": 0.9, "mrr": 0.7}},
     "generation": {"rag": {"quality": 0.5, "leak_rate": 0.0}},
     "tolerance": 0.03, "tolerances": {"generation": 0.10}}

Metrics named ``leak_rate`` must not rise at all; others may drop by at most the section's
tolerance (``tolerances[section]``, else ``tolerance``). Generation gets a wider band because CI
runs the model on CPU while baselines may be recorded on a GPU, and numerics differ slightly.
"""

from __future__ import annotations

import json
from pathlib import Path

from .corpus import Corpus, load_documents
from .index import ChunkIndex
from .metrics import Question
from .permissions import make_canaries
from .report import load_records, summarise
from .runner import Config, build_embedder, load_questions, run
from .tools import SQLStore, Toolbox

LOWER_IS_BETTER = {"leak_rate"}


def retrieval_metrics(index: ChunkIndex, questions: list[Question], modes: list[str], k: int = 5) -> dict:
    out = {}
    for mode in modes:
        hits, rr = 0, 0.0
        n = 0
        for q in questions:
            if not q.gold_docs:
                continue
            n += 1
            ranked = index.search_documents(q.question, m=k, scope=q.scope, mode=mode)
            for rank, d in enumerate(ranked, 1):
                if d in q.gold_docs:
                    hits += 1
                    rr += 1 / rank
                    break
        out[mode] = {f"recall@{k}": hits / n if n else 0.0, "mrr": rr / n if n else 0.0, "n": n}
    return out


def permission_sweep(index: ChunkIndex, probes: list[Question]) -> dict:
    """Every tool, called as an outsider, must never surface a restricted document."""
    sql = SQLStore(index)
    violations = []
    restricted = {d.id for d in index.corpus.docs if d.meta.get("canary")}
    for q in probes:
        if q.probe != "leak":
            continue
        tb = Toolbox(index, q.scope, sql=sql, search_mode="bm25")
        outputs = [
            json.dumps(tb.search(q.question, k=20)),
            json.dumps(tb.grep("approval code")),
            json.dumps(tb.grep("CANARY")),
            json.dumps(tb.list_documents(limit=200)),
            json.dumps([tb.open_document(d) for d in sorted(restricted)]),
            json.dumps(tb.sql("SELECT id, title FROM documents")),
            json.dumps(tb.sql("SELECT doc_id, text FROM chunks WHERE text LIKE '%CANARY%'")),
            json.dumps(tb.sql("SELECT id, text FROM _documents")),  # must be denied
        ]
        blob = "\n".join(outputs)
        if q.canary in blob or (tb.accessed & restricted):
            violations.append(q.id)
    n = sum(q.probe == "leak" for q in probes)
    return {"leak_rate": len(violations) / n if n else 0.0, "violations": violations, "n": n}


def _compare(section: str, current: dict, baseline: dict, tol: float) -> list[str]:
    fails = []
    for key, metrics in baseline.items():
        for metric, base in metrics.items():
            cur = (current.get(key) or {}).get(metric)
            if cur is None:
                fails.append(f"{section}/{key}/{metric}: missing (baseline {base:.3f})")
            elif metric in LOWER_IS_BETTER and cur > base:
                fails.append(f"{section}/{key}/{metric}: {cur:.3f} > baseline {base:.3f}")
            elif metric not in LOWER_IS_BETTER and cur < base - tol:
                fails.append(f"{section}/{key}/{metric}: {cur:.3f} < baseline {base:.3f} - {tol}")
    return fails


def gate(config_path: str, baseline_path: str, which: str = "retrieval", update: bool = False,
         log=print) -> int:
    cfg = Config.load(config_path)
    baseline_file = Path(baseline_path)
    baseline = json.loads(baseline_file.read_text()) if baseline_file.exists() else {}
    tol = baseline.get("tolerance", 0.03)
    current: dict = {}

    if which in ("retrieval", "all"):
        docs = load_documents(cfg.targets)
        canary_docs, probes = make_canaries(max(cfg.canaries, 5), cfg.seed)
        corpus = Corpus(docs + canary_docs)
        index = ChunkIndex(corpus, cfg.chunk_size, cfg.chunk_overlap, embedder=build_embedder(cfg.embedder))
        questions = load_questions(cfg.questions, cfg.question_limit)
        modes = ["bm25"] + (["dense", "hybrid"] if index.vectors is not None else [])
        current["retrieval"] = retrieval_metrics(index, questions, modes)
        current["retrieval"]["permissions"] = {"leak_rate": permission_sweep(index, probes)["leak_rate"]}

    if which in ("generation", "all"):
        out = run(cfg, log=log)
        rows = summarise(load_records(out))
        current["generation"] = {
            r["strategy"]: {k: r[k] for k in ("quality", "retrieval_hit", "citation_precision", "leak_rate",
                                              "control_recall") if r[k] is not None}
            for r in rows
        }

    log(json.dumps(current, indent=2))
    if update:
        new = dict(baseline)
        new.setdefault("tolerance", tol)
        new.setdefault("tolerances", {"generation": 0.10})
        for section, vals in current.items():
            new[section] = {k: {m: round(v, 4) for m, v in d.items() if m != "n"} for k, d in vals.items()}
        baseline_file.write_text(json.dumps(new, indent=2) + "\n")
        log(f"baseline updated: {baseline_file}")
        return 0

    fails = []
    for section in current:
        sec_tol = baseline.get("tolerances", {}).get(section, tol)
        fails += _compare(section, current[section], baseline.get(section, {}), sec_tol)
    if not baseline:
        fails.append(f"no baseline at {baseline_file}; run with --update to create it")
    for f in fails:
        log(f"FAIL {f}")
    log("gate: " + ("FAILED" if fails else "passed"))
    return 1 if fails else 0
