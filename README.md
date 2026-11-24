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
> environment in [`paper/`](paper/). The v1 code lives in [`legacy/`](legacy/); the full v1 app
> (React frontend, Docker) is at tag [`v1.1`](../../tree/v1.1).

## License

GPL-2.0. See [LICENSE](LICENSE).
