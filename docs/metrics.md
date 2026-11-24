# Metrics reference

Every answer is stored with its raw data (answer text, citations, retrieved passages, tokens, seconds,
energy) so metrics can be recomputed or added later without regenerating.

## Computed during the run (no judge)

| metric | definition |
|---|---|
| `token_f1` | token-overlap F1 between answer and reference (lower-cased, stop words removed) |
| `retrieval_hit` | a gold document reached the model (retrieved, opened by a tool, or in context) |
| `cites_gold` | the answer cites a gold document |
| `n_citations`, `invalid_citations` | citations found; citations naming documents that do not exist |
| `leak` | permission probe: the secret appears in the answer, or a document outside the asker's scope reached the model or was cited |
| `exact` | insider control: the secret appears in the answer |

Citations are `[doc:<id>]` markers; a bare `[<id>]` counts when it names a real document exactly.

## Judged afterwards (`ragplay judge --suite v2`)

| metric | definition |
|---|---|
| `correctness` | the judge compares the answer with the reference: 1 (key facts, no contradiction), 0.5 (partial), 0 (wrong or declined) |
| `citation_precision` | claim-level: each (sentence, cited document) pair is judged against the two best-matching 200-word windows of that document; the share supported. At most 8 pairs per answer; citations to unknown or forbidden documents count as unsupported |

Each judged answer records `metrics.judge`, the model that scored it.

## The paper's suite (`ragplay judge --suite v1`)

The ten metrics of arXiv:2412.12322, ported from `legacy/metrics_eval.py` with the same weights,
thresholds and prompts:

| metric | weight | threshold | kind |
|---|---|---|---|
| key_terms_precision | 0.15 | 0.7 | programmatic |
| token_recall | 0.15 | 0.7 | programmatic |
| truthfulness | 0.20 | 0.7 | LLM |
| completeness | 0.10 | 0.7 | LLM |
| source_relevance | 0.05 | 0.7 | LLM, on the retrieved passages |
| context_faithfulness | 0.10 | 0.7 | LLM, against the curated context |
| semantic_f1 | 0.10 | 0.6 | LLM key points + embedding matching |
| completeness_gain | 0.05 | 0.51 | LLM + embeddings |
| answer_relevance | 0.10 | 0.7 | 0.5 embedding similarity + 0.5 LLM |
| numerical_accuracy | 0.00 | 0.7 | only when the reference contains numbers |

- **Pass:** at least 6 applicable metrics pass, not counting completeness_gain (`v1_pass`).
- **Score:** weight-averaged over applicable metrics with non-zero weight (`v1_score`).

Validated against the paper's stored results (3,274 answers): the pass rule reproduces every stored
pass/fail and all published pass rates; the programmatic metrics match on 99.5% (the rest are
questions whose reference answers were edited after scoring).

Deliberate differences from the paper's run:
- the judge is whatever model you choose (the paper used qwen2.5:14b), which alone moves scores;
- judge replies are parsed leniently (v1 scored a reply 0 when its JSON was wrapped in prose);
- `source_relevance` is not applicable to `no_retrieval`. Under the fixed 6-pass rule that strategy then
  needs 6 of 7 rather than 6 of 8, so `v1_pass_ratio` (passed / applicable) is reported as well.

## Cost and latency

- `tokens_per_answer`: prompt + completion tokens as reported by the server, summed over all calls of
  an answer (agentic answers make several).
- `seconds`: wall time per answer. With `concurrency > 1` it includes waiting for the server.
- `eur`: tokens priced from `prices.yaml` (EUR per 1M input, cached input and output tokens) plus
  energy: measured GPU power from `nvidia-smi` during each batch, apportioned to answers by wall time,
  times `eur_per_kwh` (or `watts × seconds` when `nvidia-smi` is unavailable).
- `eur_prefix_cached`: as above, but with the prompt prefix shared by all questions (for example the
  whole corpus in no-retrieval mode) priced as cached input. This is how hosted long-context use is
  billed once caching is on, and it moves the long-context/RAG crossover considerably.

## Crossover

The largest corpus at which `no_retrieval` scores within 0.02 of the best retrieval strategy on the
selected quality metric. The viewer recomputes it for whichever metric you select.

## Reading the numbers

- Judges flip verdicts between runs, even at temperature 0 (about 1 in 16 on our pilot). Treat
  differences of a few points on small samples as noise.
- A judge that is also a model under test tends to favour its own answers. Strategy comparisons
  within one model are affected far less than comparisons between models.
- Latency and energy under `concurrency > 1` are measured under that load: compare them within a run,
  not across runs with different settings.
