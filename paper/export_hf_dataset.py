"""Export the paper's curated QA sets and evaluation results as a Hugging Face dataset folder.

Reads the (git-ignored) local experiment folders and writes JSONL files plus a dataset card.
Nothing is uploaded; to publish, review the output and run e.g.

    huggingface-cli upload <user>/rag-playground-bench paper/hf_dataset . --repo-type dataset

Usage:
    python paper/export_hf_dataset.py [--out paper/hf_dataset] [--no-context]

--no-context drops the source excerpts (context / retrieved chunks), leaving only
questions, answers and scores, in case the source documents' licences do not allow
redistributing excerpts.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SEARCH_QA = ROOT / "curated_search" / "qa_pairs_curated.json"
SUMMARY_QA = ROOT / "curated_summaries" / "original_summaries_pairs" / "summary_qa_pairs_curated.json"
RESULT_DIRS = {"search": ROOT / "evaluation_results_search", "summary": ROOT / "evaluation_results_summary"}

# Directory name -> (model, strategy). Runs not listed here are skipped (e.g. partial runs).
RUNS = {
    "qwen_naive": ("qwen2.5", "naive"),
    "qwen_naive_reranker": ("qwen2.5", "naive_reranker"),
    "qwen_hybrid_search": ("qwen2.5", "hybrid_search"),
    "qwen_react_vanilla": ("qwen2.5", "react"),
    "qwen_react_vanilla_hybrid": ("qwen2.5", "react_hybrid"),
    "qwen_cpvs_hybrid_agent": ("qwen2.5", "custom_agent_hybrid"),
    "qwen_react_agent": ("qwen2.5", "react"),
    "llama3.1_naive_reranker": ("llama3.1", "naive_reranker"),
    "llama3.1_hybrid_search": ("llama3.1", "hybrid_search"),
    "llama3.1_react_vanilla": ("llama3.1", "react"),
    "llama3.1_react_vanilla_hybrid": ("llama3.1", "react_hybrid"),
}


def _clean_meta(meta: dict) -> dict:
    """Keep only portable metadata (no absolute local paths)."""
    keep = ("file_name", "page_label", "chunk_index", "total_chunks")
    return {k: meta[k] for k in keep if k in meta}


def _norm(q: str) -> str:
    return re.sub(r"\s+", " ", q).strip().lower()


def load_qa(path: Path, task: str, with_context: bool) -> list[dict]:
    pairs = json.loads(path.read_text())["qa_pairs"]
    rows = []
    for i, p in enumerate(pairs):
        cur = p.get("curation_status") or {}
        if cur.get("is_approved") is False:
            continue
        row = {
            "id": f"{task}-{p.get('id', i)}",
            "task": task,
            "question": cur.get("modified_question") or p["question"],
            "answer": cur.get("modified_answer") or p["answer"],
            "source_file": (p.get("metadata") or {}).get("file_name"),
            "metadata": _clean_meta(p.get("metadata") or {}),
        }
        if with_context:
            row["context"] = p.get("context", "")
        rows.append(row)
    return rows


def load_results(task: str, qid_by_question: dict[str, str], with_context: bool) -> list[dict]:
    rows = []
    base = RESULT_DIRS[task]
    for run_dir in sorted(p for p in base.iterdir() if p.is_dir()):
        if run_dir.name not in RUNS:
            print(f"  skip {task}/{run_dir.name} (not in RUNS)")
            continue
        report = json.loads((run_dir / "evaluation_report.json").read_text())
        model, strategy = RUNS[run_dir.name]
        for r in report["results"]:
            row = {
                "run": run_dir.name,
                "task": task,
                "model": model,
                "strategy": strategy,
                "question_id": qid_by_question.get(_norm(r["question"])),
                "question": r["question"],
                "agent_answer": r.get("agent_answer"),
                "overall_score": r["overall_results"]["score"],
                "passed": r["overall_results"]["passed"],
                "scores": {m["name"]: m["score"] for m in r.get("metrics", [])},
            }
            if with_context:
                row["retrieved"] = [
                    {"text": n.get("text"), "file_name": (n.get("metadata") or {}).get("file_name"), "score": n.get("score")}
                    for n in r.get("source_nodes") or []
                ]
            rows.append(row)
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"  wrote {path.relative_to(ROOT)} ({len(rows)} rows)")


CARD = """---
license: {license}
task_categories: [question-answering]
language: [en]
pretty_name: RAG Playground benchmark (arXiv:2412.12322)
configs:
  - config_name: search_qa
    data_files: search_qa.jsonl
  - config_name: summary_qa
    data_files: summary_qa.jsonl
  - config_name: results
    data_files: results.jsonl
---

# RAG Playground benchmark

Human-curated QA pairs and per-question evaluation results from
[RAG Playground: A Framework for Systematic Evaluation of Retrieval Strategies and Prompt Engineering in RAG Systems](https://arxiv.org/abs/2412.12322).
Code: https://github.com/ioannis-papadimitriou/rag-playground (tag `v1.0-paper`).

- `search_qa`: {n_search} approved fact-seeking QA pairs over {n_docs} documents.
- `summary_qa`: {n_summary} cross-document summarisation QA pairs.
- `results`: {n_results} scored answers from {n_runs} runs (model x retrieval strategy), with per-metric scores.

Source documents: {docs}.
{context_note}

## Citation

```bibtex
@misc{{papadimitriou2024ragplayground,
  title         = {{RAG Playground: A Framework for Systematic Evaluation of Retrieval Strategies and Prompt Engineering in RAG Systems}},
  author        = {{Papadimitriou, Ioannis and Gialampoukidis, Ilias and Vrochidis, Stefanos and Kompatsiaris, Ioannis}},
  year          = {{2024}},
  eprint        = {{2412.12322}},
  archivePrefix = {{arXiv}},
  primaryClass  = {{cs.LG}}
}}
```
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "hf_dataset")
    ap.add_argument("--no-context", action="store_true")
    ap.add_argument("--license", default="cc-by-4.0")
    args = ap.parse_args()
    with_ctx = not args.no_context

    search = load_qa(SEARCH_QA, "search", with_ctx)
    summary = load_qa(SUMMARY_QA, "summary", with_ctx)
    qids = {_norm(r["question"]): r["id"] for r in search + summary}
    results = load_results("search", qids, with_ctx) + load_results("summary", qids, with_ctx)
    unmatched = sum(r["question_id"] is None for r in results)

    write_jsonl(args.out / "search_qa.jsonl", search)
    write_jsonl(args.out / "summary_qa.jsonl", summary)
    write_jsonl(args.out / "results.jsonl", results)
    if unmatched:
        print(f"  note: {unmatched} result rows could not be matched to a question id")

    docs = sorted({r["source_file"] for r in search if r["source_file"]})
    (args.out / "README.md").write_text(CARD.format(
        license=args.license,
        n_search=len(search), n_summary=len(summary), n_results=len(results),
        n_runs=len({r["run"] + r["task"] for r in results}), n_docs=len(docs),
        docs=", ".join(f"`{d}`" for d in docs),
        context_note="" if with_ctx else "\nSource excerpts are omitted from this release.\n",
    ))
    print(f"  wrote {(args.out / 'README.md').relative_to(ROOT)}")


if __name__ == "__main__":
    main()
