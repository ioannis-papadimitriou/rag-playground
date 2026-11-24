"""Build the distractor corpus for the corpus-size sweep.

Downloads full-text arXiv papers from the `ccdv/arxiv-summarization` dataset (document config,
test + validation splits, ~12.9k papers) and writes them as JSONL documents.

    uv run --extra sweep python scripts/build_distractors.py --n 10000 --out data/distractors.jsonl

Distractors only need to look like the target documents; they are never asked about, so their
presence in model training data does not matter.
"""

from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

BASE = "https://huggingface.co/datasets/ccdv/arxiv-summarization/resolve/main/document/"
SHARDS = ["test-00000-of-00001.parquet", "validation-00000-of-00001.parquet"]


def main() -> None:
    import pyarrow.parquet as pq

    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--out", type=Path, default=Path("data/distractors.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path("data/.arxiv_cache"))
    ap.add_argument("--min-words", type=int, default=1500)
    args = ap.parse_args()

    args.cache.mkdir(parents=True, exist_ok=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with args.out.open("w") as f:
        for shard in SHARDS:
            local = args.cache / shard
            if not local.exists():
                print(f"downloading {shard}")
                urllib.request.urlretrieve(BASE + shard, local)
            table = pq.read_table(local, columns=["article"])
            for i, text in enumerate(table.column("article").to_pylist()):
                if len(text.split()) < args.min_words:
                    continue
                doc_id = f"arxiv_{shard.split('-')[0]}_{i:05d}"
                f.write(json.dumps({"id": doc_id, "title": doc_id, "text": text}) + "\n")
                written += 1
                if written >= args.n:
                    print(f"wrote {written} documents to {args.out}")
                    return
    print(f"only {written} documents available; wrote them to {args.out}")


if __name__ == "__main__":
    main()
