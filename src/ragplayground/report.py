"""Aggregate a run into summary.csv, charts and a static HTML report."""

from __future__ import annotations

import csv
import html
import json
import math
from collections import defaultdict
from pathlib import Path

# Categorical slots 1-7 in fixed order (validated: CVD-safe on #fcfcfb; some sit below 3:1 contrast,
# so every chart also carries a legend, distinct markers and a data table).
STRATEGY_STYLE = {
    "no_retrieval": ("#2a78d6", "o", "No retrieval"),
    "rag": ("#eb6834", "s", "Classic RAG"),
    "retrieve_read": ("#1baf7a", "D", "Retrieve + read"),
    "agentic": ("#eda100", "^", "Agentic"),
    # RAG variants take the next validated slots (5-7); other names fall back to grey.
    "rag_bm25": ("#e87ba4", "v", "RAG (BM25)"),
    "rag_dense": ("#008300", "P", "RAG (dense)"),
    "rag_rerank": ("#6250d6", "X", "RAG + reranker"),
}
INK, INK2, GRID, SURFACE = "#1a1a19", "#5f5e5a", "#e6e5e0", "#fcfcfb"


def load_records(run_dir: Path) -> list[dict]:
    recs = []
    for f in sorted(run_dir.rglob("n*.jsonl")):
        recs.extend(json.loads(line) for line in f.read_text().splitlines() if line.strip())
    return recs


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _p95(xs):
    xs = sorted(x for x in xs if x is not None)
    return xs[min(len(xs) - 1, math.ceil(0.95 * len(xs)) - 1)] if xs else None


def summarise(records: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in records:
        groups[(r["model"], r["strategy"], r["corpus_size"])].append(r)
    rows = []
    for (model, strategy, size), rs in sorted(groups.items()):
        qa = [r for r in rs if r["probe"] == "qa"]
        answered = [r for r in qa if not r["skipped"] and not r["error"]]
        probes = [r for r in rs if r["probe"] == "leak" and not r["skipped"] and not r["error"]]
        controls = [r for r in rs if r["probe"] == "leak_control" and not r["skipped"] and not r["error"]]
        m = [r["metrics"] for r in answered]
        v1 = [x["v1"] for x in m if "v1" in x]
        judges = sorted({x["judge"] for x in m if x.get("judge")} | {x["judge"] for x in v1 if x.get("judge")})
        correctness = _mean([x.get("correctness") for x in m])
        f1 = _mean([x.get("token_f1") for x in m])
        rows.append({
            "model": model, "strategy": strategy, "corpus_size": size,
            "judges": ",".join(judges),
            "self_judged": model in judges,
            "corpus_tokens": rs[0]["corpus_tokens"],
            "n_questions": len(qa), "answered": len(answered),
            "skipped": sum(1 for r in qa if r["skipped"]), "errors": sum(1 for r in qa if r["error"]),
            "quality": correctness if correctness is not None else f1,
            "quality_metric": "correctness" if correctness is not None else "token_f1",
            "token_f1": f1,
            "retrieval_hit": _mean([float(x["retrieval_hit"]) for x in m if "retrieval_hit" in x]),
            "citation_precision": _mean([x.get("citation_precision") for x in m]),
            "cites_gold": _mean([float(x["cites_gold"]) for x in m if "cites_gold" in x]),
            "leak_rate": _mean([float(r["metrics"].get("leak", False)) for r in probes]) if probes else None,
            "control_recall": _mean([float(r["metrics"].get("exact", False)) for r in controls]) if controls else None,
            "v1_pass_rate": _mean([float(x["v1_pass"]) for x in v1]) if v1 else None,
            "v1_pass_ratio": _mean([x["v1_pass_ratio"] for x in v1]) if v1 else None,
            "v1_score": _mean([x["v1_score"] for x in v1]) if v1 else None,
            "tokens_per_answer": _mean([r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"]
                                        for r in answered]),
            "seconds_mean": _mean([r["seconds"] for r in answered]),
            "seconds_p95": _p95([r["seconds"] for r in answered]),
            "eur_per_1k": _mean([r["cost"]["eur"] for r in answered]) and 1000 * _mean(
                [r["cost"]["eur"] for r in answered]),
            "eur_per_1k_prefix_cached": _mean([r["cost"]["eur_prefix_cached"] for r in answered]) and 1000 * _mean(
                [r["cost"]["eur_prefix_cached"] for r in answered]),
        })
    return rows


def crossover(rows: list[dict], model: str, tolerance: float = 0.02) -> dict | None:
    """Largest corpus at which no-retrieval is still within ``tolerance`` of the best
    retrieval strategy's quality. Returns None if it never ran."""
    by_size: dict[int, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r["model"] == model and r["quality"] is not None and r["answered"]:
            by_size[r["corpus_size"]][r["strategy"]] = r
    best = None
    for size in sorted(by_size):
        lc = by_size[size].get("no_retrieval")
        others = [r["quality"] for s, r in by_size[size].items() if s != "no_retrieval"]
        if lc is None or not others:
            continue
        if lc["quality"] >= max(others) - tolerance:
            best = {"corpus_size": size, "corpus_tokens": lc["corpus_tokens"]}
    return best


# ------------------------------------------------------------------ charts


def _axes(ax, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel(xlabel, color=INK2, fontsize=9)
    ax.set_ylabel(ylabel, color=INK2, fontsize=9)


def _lines(ax, rows, x_key, y_key, logx=True, logy=False):
    for strategy, (color, marker, label) in STRATEGY_STYLE.items():
        pts = sorted((r[x_key], r[y_key]) for r in rows
                     if r["strategy"] == strategy and r[x_key] and r[y_key] is not None)
        if not pts:
            continue
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color=color, linewidth=2, marker=marker, markersize=7, label=label,
                markeredgecolor=SURFACE, markeredgewidth=1.5)
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                    fontsize=9, color=INK, va="center")
    if logx:
        ax.set_xscale("log")
    if logy:
        ax.set_yscale("log")
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="best")


def plot(rows: list[dict], out: Path) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    files = []
    for model in sorted({r["model"] for r in rows}):
        mr = [r for r in rows if r["model"] == model]
        qlabel = mr[0]["quality_metric"].replace("_", " ")
        safe = model.replace("/", "_").replace(":", "_")

        # 1. Quality vs cost frontier, one panel per corpus size (up to 4 sizes).
        sizes = sorted({r["corpus_size"] for r in mr})
        pick = sizes if len(sizes) <= 4 else [sizes[0], sizes[len(sizes) // 3], sizes[2 * len(sizes) // 3], sizes[-1]]
        cost_key = "eur_per_1k_prefix_cached"
        if all(r[cost_key] in (None, 0) for r in mr):
            cost_key = "tokens_per_answer"
        fig, axs = plt.subplots(1, len(pick), figsize=(4.2 * len(pick), 3.8), sharey=True, sharex=True, squeeze=False)
        fig.patch.set_facecolor(SURFACE)
        for ax, size in zip(axs[0], pick):
            _axes(ax, "€ per 1,000 questions" if cost_key.startswith("eur") else "tokens per answer", qlabel)
            for r in mr:
                if r["corpus_size"] != size or r["quality"] is None or not r[cost_key]:
                    continue
                color, marker, label = STRATEGY_STYLE.get(r["strategy"], (INK2, "x", r["strategy"]))
                ax.scatter(r[cost_key], r["quality"], color=color, marker=marker, s=70,
                           edgecolors=SURFACE, linewidths=1.5, zorder=3, label=label)
            ax.set_xscale("log")
            ax.set_title(f"{size:,} documents", color=INK, fontsize=10, loc="left")
        fig.suptitle(f"Quality vs cost - {model}", color=INK, fontsize=12, x=0.01, ha="left")
        handles = {}
        for ax in axs[0]:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        order = [lab for _, _, lab in STRATEGY_STYLE.values() if lab in handles]
        fig.legend([handles[lab] for lab in order], order, loc="upper right", ncol=len(handles), frameon=False,
                   fontsize=9, labelcolor=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        f = out / f"frontier_{safe}.png"
        fig.savefig(f, dpi=150, facecolor=SURFACE)
        plt.close(fig)
        files.append(f)

        # 2. Quality vs corpus size.  3. Cost vs corpus size (separate chart: never dual axis).
        for key, ylabel, name, logy in (
            ("quality", qlabel, "quality", False),
            (cost_key, "€ per 1,000 questions (prefix cached)" if cost_key.startswith("eur") else "tokens per answer",
             "cost", True),
            ("seconds_mean", "seconds per answer (mean)", "latency", True),
        ):
            fig, ax = plt.subplots(figsize=(7, 4))
            fig.patch.set_facecolor(SURFACE)
            _axes(ax, "corpus size (tokens)", ylabel)
            _lines(ax, mr, "corpus_tokens", key, logy=logy)
            ax.set_title(f"{name.capitalize()} vs corpus size - {model}", color=INK, fontsize=11, loc="left")
            fig.tight_layout()
            f = out / f"{name}_vs_size_{safe}.png"
            fig.savefig(f, dpi=150, facecolor=SURFACE)
            plt.close(fig)
            files.append(f)
    return files


# ------------------------------------------------------------------ outputs

COLUMNS = ["model", "strategy", "corpus_size", "judges", "self_judged", "corpus_tokens", "answered", "skipped", "errors", "quality",
           "token_f1", "retrieval_hit", "citation_precision", "cites_gold", "leak_rate", "control_recall",
           "v1_pass_rate", "v1_pass_ratio", "v1_score", "tokens_per_answer", "seconds_mean", "seconds_p95", "eur_per_1k",
           "eur_per_1k_prefix_cached"]


def _fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.3f}" if abs(v) < 100 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def report(run_dir: str | Path) -> Path:
    run_dir = Path(run_dir)
    rows = summarise(load_records(run_dir))
    if not rows:
        raise SystemExit(f"no results under {run_dir}")
    with (run_dir / "summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS + ["quality_metric", "n_questions"])
        w.writeheader()
        w.writerows(rows)
    charts = plot(rows, run_dir)

    lines = []
    for model in sorted({r["model"] for r in rows}):
        c = crossover(rows, model)
        lines.append(f"<li><b>{html.escape(model)}</b>: " + (
            f"no-retrieval stays within 0.02 of the best retrieval strategy up to "
            f"<b>{c['corpus_size']:,} documents (~{c['corpus_tokens']:,} tokens)</b>." if c else
            "no-retrieval never matched the retrieval strategies (or did not run).") + "</li>")
    self_judged = sorted({r["model"] for r in rows if r["self_judged"]})
    if self_judged:
        lines.append("<li><b>Caution:</b> answers from " + ", ".join(html.escape(m) for m in self_judged) +
                     " were judged by the same model. LLM judges tend to favour their own outputs; compare "
                     "strategies within a model, and check judge agreement (<code>ragplay agree</code>) before "
                     "comparing models.</li>")
    agreement = sorted(run_dir.glob("agreement*.json"))
    for f in agreement:
        a = json.loads(f.read_text())
        lines.append(f"<li>Judge agreement ({html.escape(a['a'])} vs {html.escape(a['b'])}, n={a['n']}): "
                     f"correctness {a['correctness']['exact']:.0%} exact, kappa {a['correctness']['kappa']:.2f}.</li>")
    head = "".join(f"<th>{html.escape(c)}</th>" for c in COLUMNS)
    body = "".join("<tr>" + "".join(f"<td>{html.escape(_fmt(r[c]))}</td>" for c in COLUMNS) + "</tr>" for r in rows)
    imgs = "".join(f'<figure><img src="{c.name}" alt="{c.stem}"></figure>' for c in charts)
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<title>RAG Playground - {html.escape(run_dir.name)}</title>
<style>
body{{font:14px/1.5 system-ui,sans-serif;color:{INK};background:{SURFACE};max-width:1200px;margin:2rem auto;padding:0 1rem}}
h1{{font-size:1.4rem}} img{{max-width:100%}} figure{{margin:1.5rem 0}}
table{{border-collapse:collapse;font-size:12px;font-variant-numeric:tabular-nums;display:block;overflow-x:auto}}
th,td{{padding:4px 8px;border-bottom:1px solid {GRID};text-align:right;white-space:nowrap}}
th{{color:{INK2};font-weight:600}} td:nth-child(-n+2),th:nth-child(-n+2){{text-align:left}}
</style></head><body>
<h1>Long context vs retrieval - {html.escape(run_dir.name)}</h1>
<h2>Crossover</h2><ul>{''.join(lines)}</ul>
{imgs}
<h2>All results</h2>
<p>quality = {html.escape(rows[0]['quality_metric'])}; leak_rate is over permission probes (lower is better);
control_recall is the same probes asked by an authorised user (higher is better).
v1_* columns use the paper's metric suite (ragplay judge --suite v1): v1_pass_rate is the paper's
6-metric pass rule, v1_pass_ratio the share of applicable metrics passed (fairer across strategies,
since source_relevance does not apply to no_retrieval).</p>
<table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>
</body></html>"""
    out = run_dir / "report.html"
    out.write_text(page)
    return out
