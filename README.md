# RAG Playground

**An evaluation framework for RAG and retrieval strategies** — companion code to
[*RAG Playground: A Framework for Systematic Evaluation of Retrieval Strategies and Prompt Engineering in RAG Systems*](https://arxiv.org/abs/2412.12322) (arXiv:2412.12322).

**Result in one line:** on 319 human-curated QA pairs, moving from naive vector retrieval to hybrid
search and ReAct-style agents raised the pass rate from 63.0% to 72.7% (Qwen 2.5) and from 48.6% to 62.9% (Llama 3.1),
with all models running locally.

| Model | Strategy | Pass rate | Overall score |
|---|---|---|---|
| Qwen 2.5 | Naive vector search | 63.0% | 0.744 ± 0.197 |
| Qwen 2.5 | Naive + reranker | 66.5% | 0.763 ± 0.179 |
| Qwen 2.5 | ReAct agent, hybrid | 65.8% | 0.762 ± 0.149 |
| Qwen 2.5 | Custom agent, hybrid | 70.6% | 0.786 ± 0.154 |
| Qwen 2.5 | Hybrid search (vector + BM25) | **72.7%** | 0.784 ± 0.158 |
| Llama 3.1 | Naive + reranker | 48.6% | 0.658 ± 0.250 |
| Llama 3.1 | Hybrid search (vector + BM25) | 52.4% | 0.685 ± 0.235 |
| Llama 3.1 | ReAct agent, hybrid | **62.9%** | 0.749 ± 0.166 |

Pass = at least 6 of 8 metrics above threshold (see [v1 evaluation metrics](legacy/README.md#evaluation-metrics)).
The custom-agent and ReAct runs answered 310–316 of the 319 questions.

```bibtex
@misc{papadimitriou2024ragplayground,
  title         = {RAG Playground: A Framework for Systematic Evaluation of Retrieval Strategies and Prompt Engineering in RAG Systems},
  author        = {Papadimitriou, Ioannis and Gialampoukidis, Ilias and Vrochidis, Stefanos and Kompatsiaris, Ioannis},
  year          = {2024},
  eprint        = {2412.12322},
  archivePrefix = {arXiv},
  primaryClass  = {cs.LG},
  url           = {https://arxiv.org/abs/2412.12322}
}
```

> **Reproducing the paper:** check out the tag [`v1.0-paper`](../../tree/v1.0-paper) and use the pinned
> environment in [`paper/`](paper/). `main` is being reworked into v2 (below). The v1 code lives in [`legacy/`](legacy/); the full v1 app
> (React frontend, Docker) is at tag [`v1.1`](../../tree/v1.1).

## v2: long context vs retrieval (in progress)

v2 is an evaluation framework for one question: **when do you still need RAG?** It runs the same
questions over a corpus that grows from a handful of documents to thousands, and compares strategies
on quality, cost, latency and permission safety:

| Strategy | What reaches the model |
|---|---|
| `no_retrieval` | the whole (permitted) corpus, in long context |
| `rag` | top-k chunks from BM25, dense or hybrid search, optionally cross-encoder reranked |
| `retrieve_read` | whole documents, picked by retrieval, then read in long context |
| `agentic` | whatever the model fetches with `search`, `grep`, `open_document` and read-only `sql` tools |

- **Cost and latency per answer:** tokens, seconds and euros (API prices from a dated table, or measured
  GPU energy for local models), with and without provider prefix caching. The report finds the
  **crossover**: the largest corpus at which putting everything in context still matches retrieval.
- **Permission probes:** restricted canary documents must never reach an unauthorised user through any
  strategy or tool, and an authorised user must still find them.
- **Citation accuracy:** each cited sentence is checked against the document it cites.
- **Two metric suites:** v2's (correctness, citation precision, retrieval metrics) and the paper's,
  ported exactly (it reproduces every published pass rate), so new runs compare with the paper.
- **Judge provenance:** every score records its judge; self-judging is flagged, and `ragplay agree`
  measures agreement with a second judge or with human labels.
- **Any OpenAI-compatible endpoint:** llama.cpp, vLLM, Ollama, LM Studio, Magnitude, Strata, hosted APIs.
- **Interactive viewer:** `report.html` is a single self-contained file. Filter, hover, and click any
  point to read the answers, citations and retrieved passages behind it.
- **CI gate and MCP:** a regression gate for GitHub Actions; the retrieval tools served over MCP.

**Docs:** [evaluating your own corpus](docs/guide.md) · [metrics reference](docs/metrics.md)

### Quickstart

```bash
uv sync --extra local                      # Python 3.11+
uv run pytest -q                           # offline tests (scripted fake model)
uv run ragplay gate ci/config.yaml         # deterministic retrieval + permission gate

# with a model behind any OpenAI-compatible endpoint (set base_url in the config):
uv run ragplay run configs/paper-sweep.yaml --model <model>        # one model server at a time
uv run ragplay judge runs/paper-sweep --model <judge> --base-url <judge-url> [--suite v1|v2|both]
uv run ragplay report runs/paper-sweep                             # -> runs/paper-sweep/report.html
```

### The paper sweep

[`configs/paper-sweep.yaml`](configs/paper-sweep.yaml) runs the paper's curated questions over 13 to
10,000 documents (the 3 source papers, 10 canary documents and arXiv distractors) on local models on one
RTX 3090: Qwen3.8 Flash Next IQ3_XXS (Strata, 512K context; also the judge), Qwen3.8 27B (Magnitude) and
Ternary Bonsai 2 27B (LM Studio; second judge). To prepare its data:

```bash
python paper/export_hf_dataset.py
uv run --extra sweep python scripts/build_distractors.py --n 10000
```

## License

GPL-2.0. See [LICENSE](LICENSE).
