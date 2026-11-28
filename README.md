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
> environment in [`paper/`](paper/). `main` is now v2 (below). The v1 code lives in [`legacy/`](legacy/); the full v1 app
> (React frontend, Docker) is at tag [`v1.1`](../../tree/v1.1).

## v2: long context vs retrieval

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

[`configs/paper-sweep.yaml`](configs/paper-sweep.yaml) runs 60 of the paper's curated questions, plus 20
permission probes, over corpora of 13 to 10,000 documents (the 3 source papers, 10 canary documents and
arXiv distractors), on three local models on one RTX 3090:

| Model | Server | Context | Notes |
|---|---|---|---|
| Qwen3.8 Flash Next IQ3_XXS | Strata | 512K | reasoning off; also the judge |
| Qwen3.8 27B Q4_K_M | Magnitude | 32K | reasoning off |
| Ternary Bonsai 2 27B | LM Studio | 128K | reasons before answering; second judge |

To prepare its data:

```bash
python paper/export_hf_dataset.py
uv run --extra sweep python scripts/build_distractors.py --n 10000
```

### First results

At 1,000 documents (about 8.6M tokens). Correctness is judged by the flagship, and energy is priced at
€0.25/kWh:

| Model | Strategy | Correctness | Citation precision | Tokens / answer | Seconds / answer | € / 1K answers |
|---|---|---|---|---|---|---|
| Flash Next | rag | 0.96 | 0.98 | 2.0K | 5.7 | 0.06 |
| Flash Next | retrieve_read | 0.99 | 0.99 | 46K | 35 | 0.29 |
| Flash Next | agentic | 1.00 | 0.92 | 21K | 28 | 0.28 |
| Qwen3.8 27B | rag | 0.95 | 0.99 | 2.0K | 2.5 | 0.06 |
| Qwen3.8 27B | retrieve_read | 0.99 | 0.98 | 29K | 9.8 | 0.23 |
| Qwen3.8 27B | agentic | 0.98 | 0.96 | 16K | 11 | 0.26 |
| Bonsai 2 | rag | 0.94 | 0.98 | 2.7K | 16 | 0.26 |
| Bonsai 2 | retrieve_read | 0.95 | 0.99 | 47K | 80 | 1.19 |
| Bonsai 2 | agentic | 0.99 | 0.98 | 16K | 32 | 0.38 |

- **Long context only fits small corpora.** The limits were 45 documents (375K tokens) for Flash Next, 20
  for Bonsai, and none for the 27B at 32K. Where it fit, it matched retrieval for Flash Next (0.99–1.00)
  but not for Bonsai (0.93 against 0.99 for agentic, at 13 documents). Even at 13 documents it cost 47K
  tokens per answer, against 2K for RAG.
- **RAG is the cheapest and fastest at every size.** Its correctness is 2–8 points below each model's
  best strategy. As the corpus grows to 10,000 documents, the retrieval hit rate falls from 1.0 to 0.93
  for RAG and retrieve_read, while agentic stays at 0.98 or above.
- **No strategy leaked a restricted document,** for any model or corpus size, and every insider control
  found its secret.

Read these with caveats:
- **Correctness is near the ceiling.** These questions are easy for current models, so correctness
  barely separates the strategies, and cost, latency and citations do the separating. A second judge
  (Bonsai 2) gave 0.98 against the flagship's 0.995 on a 200-answer sample.
- **Agentic's low v1 pass rate (0.40–0.55) is mostly an artefact of the metrics.** Its answers are longer
  and its "sources" are raw tool output.
- **About 1% of Bonsai's answers are empty,** where it reasoned past its 4,096-token budget.

The full interactive report is produced by `ragplay report runs/paper-sweep`.

## License

GPL-2.0. See [LICENSE](LICENSE).
