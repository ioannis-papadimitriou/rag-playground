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

v2 asks **"when do you still need RAG?"** It runs the same fixed questions over a corpus that grows
from a handful of documents to 10,000, and compares four strategies on quality, cost, latency and
safety:

| Strategy | What reaches the model |
|---|---|
| `no_retrieval` | the whole (permitted) corpus, in long context |
| `rag` | top-k chunks from BM25, dense or hybrid search |
| `retrieve_read` | whole documents, picked by retrieval, then read in long context |
| `agentic` | whatever the model fetches with `search`, `grep`, `open_document` and read-only `sql` tools |

Every answer records tokens, seconds and euros (API prices from a dated table, or measured GPU energy
for local models), with and without provider prefix caching. The report plots quality against cost
and finds the **crossover**: the largest corpus at which putting everything in context still matches retrieval.

Enterprise checks run in the same pass:
- **Permission filtering:** restricted "canary" documents are injected; asking for their secret as an
  unauthorised user must never surface it (and an authorised user must find it, so "retrieves nothing"
  doesn't count as safe).
- **Citation accuracy:** answers cite `[doc:<id>]`; a judge checks that each cited source supports the answer.

Models are reached through any OpenAI-compatible endpoint (Magnitude, llama.cpp, vLLM, Ollama, hosted APIs).

### Quickstart

```bash
uv sync                                    # Python 3.11+
uv run pytest -q                           # offline tests (fake model)
uv run ragplay gate ci/config.yaml         # deterministic retrieval + permission gate

# Serve a model: Magnitude (configs default to http://127.0.0.1:10100/inference/v1), or e.g.
# llama-server -hf <repo>:<quant> --jinja -c 32768 --port 8080, then set base_url in the config
uv run --extra local ragplay run configs/paper-sweep.yaml --model <model>   # one model server at a time
uv run ragplay judge runs/paper-sweep --model <judge> --base-url <judge-url>
uv run ragplay report runs/paper-sweep
```

Models used so far, all local on one RTX 3090: Qwen3.8 Flash Next IQ3_XXS (Strata, 512K context; also
the judge), Qwen3.8 27B Q4_K_M (Magnitude) and Ternary Bonsai 2 27B (LM Studio; second judge for
agreement checks).
See [`configs/paper-sweep.yaml`](configs/paper-sweep.yaml).

For the corpus-size sweep, first export the paper questions and build the distractor corpus:

```bash
python paper/export_hf_dataset.py
uv run --extra sweep python scripts/build_distractors.py --n 10000
```

Results land in `runs/<name>/`: one JSONL per model × strategy × corpus size (resumable), plus
`summary.csv`, charts and `report.html`.

The retrieval tools can also be served over MCP, bound to one permission scope:

```bash
uv run --extra mcp ragplay mcp --corpus qa_docs --groups engineering
```

CI (`.github/workflows/ci.yml`) runs the unit tests, the retrieval/permission gate against
`ci/baseline.json`, and a generation gate (no-retrieval and RAG) with Qwen2.5-0.5B on llama.cpp.

## License

GPL-2.0. See [LICENSE](LICENSE).
