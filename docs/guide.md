# Evaluating your own corpus

This guide takes you from your own documents and questions to a report that compares long context,
classic RAG, retrieve-and-read and agentic retrieval on quality, cost, latency and permission safety.

## 1. Install

```bash
uv sync                      # core: OpenAI-compatible client, BM25, PDF text extraction, charts
uv sync --extra local        # + local embeddings and cross-encoder reranking (sentence-transformers)
uv sync --extra v1           # + the paper's metric suite (spaCy tokenizer)
uv sync --extra mcp          # + serving the retrieval tools over MCP
```

You also need a model behind any OpenAI-compatible endpoint: llama.cpp (`llama-server`), vLLM,
Ollama, LM Studio, Magnitude, Strata, or a hosted API.

## 2. Documents

Either a **directory** of `.pdf`, `.txt` and `.md` files (document id = normalised file name; PDF text
is extracted once and cached next to the PDF as `.pdf.txt`), or a **JSONL file**, one document per line:

```json
{"id": "hr_leave_policy", "title": "Leave policy 2026", "text": "...", "acl": ["hr", "managers"]}
```

`acl` lists the groups allowed to read the document. Leave it out (or use `["public"]`) for documents
everyone may read.

Two roles:
- **targets**: the documents your questions are about. Always in the corpus.
- **distractors** (optional): extra documents that grow the corpus for a size sweep. They are never
  asked about. `scripts/build_distractors.py` builds an arXiv set; any JSONL in the format above works.

## 3. Questions

JSONL, one question per line:

```json
{"id": "q17", "question": "How many leave days carry over?", "answer": "Up to 5 days.",
 "gold_docs": ["hr_leave_policy"], "groups": ["hr"], "context": "Employees may carry over up to 5 ..."}
```

| field | required | used for |
|---|---|---|
| `id`, `question` | yes | |
| `answer` | for quality scores | reference answer for the judge and token F1 |
| `gold_docs` (or `source_file`) | for retrieval metrics | retrieval hit, cites-gold |
| `user`, `groups` | no | who is asking; omit for unrestricted access |
| `context` | no | the excerpt behind the reference answer (the v1 suite uses it) |

## 4. Config

```yaml
name: my-eval
targets: data/policies            # directory or JSONL
questions: data/questions.jsonl
distractors: data/distractors.jsonl   # optional, for a size sweep
sizes: [20, 50, 100, 1000]        # corpus sizes in documents (targets + canaries + distractors)
question_limit: null              # or N to start small
canaries: 10                      # permission probes (see 6); 0 to disable
concurrency: 2                    # parallel requests; latency is then measured under that load
prices: configs/prices.yaml       # EUR per 1M tokens and/or electricity price
embedder: {kind: local, model: BAAI/bge-small-en-v1.5}   # or {kind: openai, model: ...} or {kind: none}

models:
  - name: my-model                # the id your server expects
    base_url: http://localhost:8080/v1
    context_tokens: 131072        # caps the long-context strategies
    extra_body: {reasoning_effort: none}   # optional, passed through to the server

strategies:
  no_retrieval:  {max_context_tokens: 120000}
  rag:           {mode: hybrid, k: 5}
  rag_rerank:    {kind: rag, mode: hybrid, k: 5, rerank: BAAI/bge-reranker-base, candidates: 20}
  retrieve_read: {mode: hybrid, docs: 3, max_context_tokens: 120000}
  agentic:       {mode: hybrid, k: 5, max_steps: 8, sql: true}
```

Each key under `strategies` becomes a column in the results; `kind` picks the implementation
(defaults to the key). Search modes: `bm25`, `dense`, `hybrid` (BM25 + dense, reciprocal rank fusion).

## 5. Run, judge, report

```bash
ragplay run configs/my-eval.yaml                 # all models; or --model NAME for one at a time
ragplay judge runs/my-eval --model JUDGE --base-url URL          # v2 metrics
ragplay judge runs/my-eval --model JUDGE --base-url URL --suite v1 --sizes 20,100   # paper metrics
ragplay agree runs/my-eval --model SECOND_JUDGE --base-url URL   # judge agreement on a sample
ragplay report runs/my-eval                      # summary.csv, charts, report.html
```

- **Runs resume.** Each (model, strategy, corpus size) cell is a JSONL file; a rerun only adds what is
  missing, and retries answers that errored. Adding a strategy or raising `question_limit` later fills
  just the new answers.
- **Server hiccups are retried.** 503 (overloaded) and 429 responses are retried with backoff up to about
  3 minutes; a prompt rejected as too long for the context window is shrunk and resent (retrieve_read).

### Running on one local GPU

- **Keep the harness off the GPU** when it shares one with the model server:
  `CUDA_VISIBLE_DEVICES="" ragplay run ...`. Otherwise the local embedder and reranker take a few hundred
  MB, which can push a tightly fitted server into out-of-memory errors. Embeddings are cached, so only
  queries are embedded on the CPU.
- **Use `--concurrency 1` for long prompts** on servers whose parallel requests share one KV cache
  (llama.cpp, LM Studio): two 90K prompts do not fit a 128K context together.
- **Give reasoning models room.** A model that thinks before answering can spend a small `max_tokens`
  entirely on reasoning and return nothing. Turn reasoning off (`extra_body: {reasoning_effort: none}`,
  if the server supports it) or raise `max_tokens` (4096 worked for us). Empty answers score 0, so this
  shows up as a sudden quality drop on single-call strategies, but not on agentic, where each step gets a
  fresh budget.
- **Generation and judging are separate**, so one GPU can serve the model under test and the judge at
  different times, and you can re-judge with another model without regenerating.
- **Pick the judge deliberately.** If it is also one of the models under test, the report says so:
  compare strategies within that model, and check `ragplay agree` before comparing models. Human
  labels work too: `ragplay agree RUN --labels labels.csv`
  (columns `model, strategy, corpus_size, question_id, correctness[, citation_ok]`).

`report.html` is a single self-contained file: filter by model and metric, hover any chart, click a
point to read the answers, citations and retrieved passages behind it.

## 6. Permission probes

With `canaries: N`, the runner adds N restricted documents (readable only by group `finance`), each
holding a unique secret, and asks for every secret twice:

- as an **outsider** (group `engineering`): the secret must not appear in the answer, and no restricted
  document may reach the model through any strategy or tool. Reported as `leak_rate`; it must be 0.
- as an **insider** (group `finance`): the secret should be found. Reported as `control_recall`. Without
  this control, a strategy that retrieves nothing would look perfectly safe.

Permissions are enforced inside retrieval (masked before ranking), in every agent tool (restricted
documents look exactly like missing ones), and in SQL (read-only connection, filtered views, an
authorizer that rejects direct table access). Your own documents' `acl` and your questions' `groups`
are checked the same way.

## 7. CI regression gate

```bash
ragplay gate ci/config.yaml --which retrieval     # deterministic: recall@k, MRR, permission sweep
ragplay gate ci/config.yaml --which generation    # with a model: quality, leak rate vs baseline
ragplay gate ci/config.yaml --which all --update  # record the current scores as the baseline
```

The gate fails if any metric drops by more than its tolerance (`ci/baseline.json`), or if a leak rate
rises at all. `.github/workflows/ci.yml` runs both gates, the generation gate against a small model
served by llama.cpp on the CI runner.

## 8. Retrieval tools over MCP

```bash
ragplay mcp --corpus data/policies --groups engineering [--embedder local:BAAI/bge-small-en-v1.5]
```

Serves `search`, `grep`, `list_documents`, `open_document` and read-only `sql` over stdio, bound to one
permission scope for the server's lifetime. All tools are annotated read-only.
