# Reproducing arXiv:2412.12322

The code used in the paper is the tag `v1.0-paper`. This folder holds what is needed to reproduce it.

| File | Purpose |
|---|---|
| `requirements-paper.lock` | Exact Python 3.10 environment used for the experiments (`pip freeze`). |
| `export_hf_dataset.py` | Builds the Hugging Face dataset (curated QA pairs + per-question results) from the local experiment folders. |

```bash
git checkout v1.0-paper
python3.10 -m venv .venv-paper
.venv-paper/bin/pip install -r paper/requirements-paper.lock
```

Models were served through Ollama (`qwen2.5:14b`, `llama3.1:8b`); embeddings `BAAI/bge-base-en-v1.5`.

**Security note:** this lockfile pins `llama-index` 0.10.x and other 2024-era packages with known
advisories. It is for reproducing the paper only; do not deploy it. It is deliberately not named
`requirements*.txt`, so dependency scanners do not treat it as a live manifest.
