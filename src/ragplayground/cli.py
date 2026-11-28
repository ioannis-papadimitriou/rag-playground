"""ragplay: run | judge | agree | report | gate | mcp"""

from __future__ import annotations

import argparse
import sys


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="ragplay", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run an experiment config")
    p.add_argument("config")
    p.add_argument("--report", action="store_true", help="build the report afterwards")
    p.add_argument("--model", action="append", help="only run this model (repeatable)")
    p.add_argument("--concurrency", type=int, default=None,
                   help="override the config's parallel requests (1 when long prompts share one KV cache)")

    p = sub.add_parser("judge", help="add LLM-judged metrics to a finished run")
    p.add_argument("run_dir")
    p.add_argument("--model", required=True, help="judge model id")
    p.add_argument("--base-url", default=None)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--extra-body", default=None, help='JSON, e.g. \'{"reasoning_effort": "none"}\'')
    p.add_argument("--overwrite", action="store_true", help="re-judge answers that already have scores")
    p.add_argument("--suite", choices=["v2", "v1", "both"], default="v2",
                   help="v2 metrics, the paper's v1 suite (needs the 'v1' extra), or both")
    p.add_argument("--sizes", default=None, help="only judge these corpus sizes, e.g. 13,30,100,1000")

    p = sub.add_parser("agree", help="judge agreement: a second judge on a sample, or human labels")
    p.add_argument("run_dir")
    p.add_argument("--model", help="second judge model id")
    p.add_argument("--base-url", default=None)
    p.add_argument("--extra-body", default=None)
    p.add_argument("--sample", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--labels", help="CSV of human labels instead of a second judge")

    p = sub.add_parser("report", help="summarise a run directory into summary.csv, charts and report.html")
    p.add_argument("run_dir")

    p = sub.add_parser("gate", help="CI regression gate")
    p.add_argument("config")
    p.add_argument("--baseline", default="ci/baseline.json")
    p.add_argument("--which", choices=["retrieval", "generation", "all"], default="retrieval")
    p.add_argument("--update", action="store_true", help="write current scores as the new baseline")

    p = sub.add_parser("mcp", help="serve the retrieval tools over MCP (stdio)")
    p.add_argument("--corpus", required=True, help="directory of .pdf/.txt/.md or a .jsonl file")
    p.add_argument("--groups", default=None, help="comma-separated groups this server may read")
    p.add_argument("--embedder", default=None, help="local:<model> for dense search (default: BM25 only)")
    p.add_argument("--no-sql", action="store_true")

    args = ap.parse_args(argv)

    if args.cmd == "run":
        from .runner import Config, run

        cfg = Config.load(args.config)
        if args.concurrency:
            cfg.concurrency = args.concurrency
        out = run(cfg, models=args.model)
        if args.report:
            from .report import report

            print(report(out))
        return 0
    if args.cmd == "judge":
        import json

        from .runner import ModelSpec, judge_run

        spec = ModelSpec(name=args.model, base_url=args.base_url, max_tokens=args.max_tokens,
                         extra_body=json.loads(args.extra_body) if args.extra_body else {})
        sizes = [int(x) for x in args.sizes.split(",")] if args.sizes else None
        judge_run(args.run_dir, spec, overwrite=args.overwrite, suite=args.suite, sizes=sizes)
        return 0
    if args.cmd == "agree":
        import json

        from .agree import agree_with_judge, agree_with_labels
        from .runner import ModelSpec

        if args.labels:
            agree_with_labels(args.run_dir, args.labels)
        elif args.model:
            spec = ModelSpec(name=args.model, base_url=args.base_url,
                             extra_body=json.loads(args.extra_body) if args.extra_body else {})
            agree_with_judge(args.run_dir, spec, args.sample, args.seed)
        else:
            ap.error("agree needs --model (second judge) or --labels (human labels CSV)")
        return 0
    if args.cmd == "report":
        from .report import report

        print(report(args.run_dir))
        return 0
    if args.cmd == "gate":
        from .gate import gate

        return gate(args.config, args.baseline, args.which, args.update)
    if args.cmd == "mcp":
        from .mcp_server import serve

        emb = None
        if args.embedder:
            from .llm import LocalEmbedder

            emb = LocalEmbedder(args.embedder.split(":", 1)[1])
        serve(args.corpus, args.groups.split(",") if args.groups else None, emb, sql=not args.no_sql)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
