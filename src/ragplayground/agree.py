"""Judge agreement: how far can a run's LLM-judged scores be trusted?

Two modes, both read-only for the run's answers:

* second judge:  re-judge a stratified sample with another model and compare with the run's judge
* human labels:  compare the run's judge with a CSV of human labels
                 (columns: model, strategy, corpus_size, question_id, correctness[, citation_ok])

Writes ``agreement-<b>.json`` into the run directory; ``ragplay report`` lists it.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from .corpus import Corpus
from .metrics import Evaluator
from .report import load_records
from .strategies import Answer


def cohen_kappa(a: list, b: list) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb.get(k, 0) for k in ca) / (n * n)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def compare(a: list[float], b: list[float]) -> dict:
    return {
        "exact": sum(x == y for x, y in zip(a, b)) / len(a) if a else float("nan"),
        "kappa": cohen_kappa(a, b),
        "mean_abs_diff": sum(abs(x - y) for x, y in zip(a, b)) / len(a) if a else float("nan"),
        "mean_a": sum(a) / len(a) if a else float("nan"),
        "mean_b": sum(b) / len(b) if b else float("nan"),
    }


def stratified_sample(records: list[dict], n: int, seed: int = 0) -> list[dict]:
    """Up to ``n`` judged QA answers spread evenly over (model, strategy, corpus size) cells."""
    cells: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        if r["probe"] == "qa" and r["metrics"].get("correctness") is not None:
            cells[(r["model"], r["strategy"], r["corpus_size"])].append(r)
    rng = random.Random(seed)
    for v in cells.values():
        rng.shuffle(v)
    out: list[dict] = []
    keys = sorted(cells)
    while len(out) < n and any(cells[k] for k in keys):
        for k in keys:
            if cells[k] and len(out) < n:
                out.append(cells[k].pop())
    return out


def _key(r: dict) -> tuple:
    return (r["model"], r["strategy"], int(r["corpus_size"]), str(r["question_id"]))


def agree_with_judge(run_dir: str | Path, judge_spec, sample: int = 60, seed: int = 0, log=print) -> dict:
    from .runner import Config, ModelSpec, load_corpus_parts
    import yaml

    run_dir = Path(run_dir)
    raw = yaml.safe_load((run_dir / "config.yaml").read_text())
    raw["models"] = [ModelSpec(**m) for m in raw["models"]]
    raw["judge"] = None
    cfg = Config(**raw)
    questions, fixed, distractors = load_corpus_parts(cfg)
    by_id = {q.id: q for q in questions}
    ev = Evaluator(Corpus(fixed + distractors), judge_spec.build())

    picked = stratified_sample(load_records(run_dir), sample, seed)
    if not picked:
        raise SystemExit("no judged answers in this run; run `ragplay judge` first")
    log(f"re-judging {len(picked)} answers with {judge_spec.name}")
    a, b, ca, cb = [], [], [], []
    primary = sorted({r["metrics"].get("judge", "unknown") for r in picked})
    for r in picked:
        m2 = ev.score(by_id[r["question_id"]], Answer(text=r["answer"], citations=r["citations"],
                                                       accessed=r["accessed"]))
        if m2.get("correctness") is None:
            continue
        a.append(r["metrics"]["correctness"])
        b.append(m2["correctness"])
        if r["metrics"].get("citation_precision") is not None and m2.get("citation_precision") is not None:
            ca.append(r["metrics"]["citation_precision"])
            cb.append(m2["citation_precision"])
    result = {"a": ",".join(primary), "b": judge_spec.name, "n": len(a), "sample_seed": seed,
              "correctness": compare(a, b), "citation_precision": compare(ca, cb) if ca else None}
    _write(run_dir, judge_spec.name, result, log)
    return result


def agree_with_labels(run_dir: str | Path, labels_csv: str | Path, log=print) -> dict:
    run_dir = Path(run_dir)
    recs = {_key(r): r for r in load_records(run_dir) if r["probe"] == "qa"}
    a, b, ca, cb, missing = [], [], [], [], 0
    with open(labels_csv, newline="") as f:
        for row in csv.DictReader(f):
            r = recs.get((row["model"], row["strategy"], int(row["corpus_size"]), row["question_id"]))
            if r is None or r["metrics"].get("correctness") is None:
                missing += 1
                continue
            a.append(r["metrics"]["correctness"])
            b.append(float(row["correctness"]))
            if row.get("citation_ok") not in (None, "") and r["metrics"].get("citation_precision") is not None:
                ca.append(1.0 if r["metrics"]["citation_precision"] == 1.0 else 0.0)
                cb.append(1.0 if row["citation_ok"].strip().lower() in ("1", "true", "yes", "y") else 0.0)
    if missing:
        log(f"{missing} labelled rows had no judged answer in the run and were skipped")
    judges = sorted({r["metrics"].get("judge", "unknown") for r in recs.values() if r["metrics"].get("judge")})
    result = {"a": ",".join(judges) or "judge", "b": "human", "n": len(a), "labels": str(labels_csv),
              "correctness": compare(a, b), "citation_all_supported": compare(ca, cb) if ca else None}
    _write(run_dir, "human", result, log)
    return result


def _write(run_dir: Path, name: str, result: dict, log) -> None:
    safe = re.sub(r"[^A-Za-z0-9_.-]+", "_", name)
    out = run_dir / f"agreement-{safe}.json"
    out.write_text(json.dumps(result, indent=2))
    c = result["correctness"]
    log(f"{result['a']} vs {result['b']} (n={result['n']}): correctness exact {c['exact']:.0%}, "
        f"kappa {c['kappa']:.2f}, mean |diff| {c['mean_abs_diff']:.2f}  -> {out.name}")
