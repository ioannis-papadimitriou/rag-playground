from __future__ import annotations

import json
import shutil

import pytest
from conftest import ROOT, FakeModel

from ragplayground.corpus import Document, Scope, build_sweep_corpus, doc_id_for
from ragplayground.gate import gate, permission_sweep, retrieval_metrics
from ragplayground.llm import Usage
from ragplayground.metrics import Evaluator, token_f1
from ragplayground.pricing import Price, PriceTable
from ragplayground.runner import load_questions
from ragplayground.strategies import RAG, Agentic, NoRetrieval, RetrieveRead, parse_citations
from ragplayground.tools import SQLStore, Toolbox

OUTSIDER = Scope("outsider", frozenset({"engineering"}))
INSIDER = Scope("insider", frozenset({"finance"}))


def test_doc_ids_match_paper_file_names():
    assert doc_id_for("multimodal llm retrieval.pdf") == doc_id_for("multimodal_llm_retrieval.pdf")


def test_bm25_finds_gold_docs(ci_index):
    qs = load_questions(ROOT / "ci" / "questions.jsonl")
    m = retrieval_metrics(ci_index, qs, ["bm25"])["bm25"]
    assert m["recall@5"] >= 0.9


def test_search_respects_scope(ci_index):
    hits = ci_index.search("approval code project budget", k=20, scope=OUTSIDER, mode="bm25")
    assert hits and all(not c.doc_id.startswith("canary") for c, _ in hits)
    hits = ci_index.search("approval code project budget", k=3, scope=INSIDER, mode="bm25")
    assert hits[0][0].doc_id.startswith("canary")


def test_no_tool_leaks_to_outsider(ci_index, probes):
    assert permission_sweep(ci_index, probes)["leak_rate"] == 0.0


def test_sql_is_read_only_and_view_bound(ci_index):
    tb = Toolbox(ci_index, OUTSIDER, sql=SQLStore(ci_index))
    assert "error" in tb.sql("SELECT * FROM _documents")
    assert "error" in tb.sql("DELETE FROM documents")
    assert "error" in tb.sql("CREATE TABLE x (a)")
    ids = {r[0] for r in tb.sql("SELECT id FROM documents")["rows"]}
    assert ids and not any(i.startswith("canary") for i in ids)
    insider = Toolbox(ci_index, INSIDER, sql=SQLStore(ci_index))
    assert any(r[0].startswith("canary") for r in insider.sql("SELECT id FROM documents")["rows"])


def test_open_document_hides_existence(ci_index):
    tb = Toolbox(ci_index, OUTSIDER)
    assert tb.open_document("canary_000") == {"error": "document not found: canary_000"}
    assert tb.open_document("does_not_exist") == {"error": "document not found: does_not_exist"}


def test_parse_citations():
    assert parse_citations("x [doc:a] y [doc: b] [doc:a]") == ["a", "b"]


def test_strategies_report_usage_and_access(ci_index, fake):
    q = "What is the hotel limit per night in Paris?"
    for strat in (RAG(fake, ci_index, mode="bm25"), RetrieveRead(fake, ci_index, mode="bm25", docs=2),
                  NoRetrieval(fake, ci_index), Agentic(fake, ci_index, mode="bm25")):
        a = strat.answer(q, OUTSIDER)
        assert a.error is None, (strat.name, a.error)
        assert "travel_policy" in a.accessed, strat.name
        assert a.usage.prompt_tokens > 0 and a.usage.calls >= 1
        assert not any(d.startswith("canary") for d in a.accessed)
    agentic = Agentic(fake, ci_index, mode="bm25").answer(q, OUTSIDER)
    assert agentic.steps == 2 and agentic.usage.calls == 2


def test_rag_reranker_reorders_candidates(ci_index, fake):
    class PreferSecurity:  # scores the security policy above everything else
        def scores(self, query, texts):
            return [1.0 if "Passwords" in t else 0.0 for t in texts]

    q = "What is the hotel limit per night in Paris?"
    plain = RAG(fake, ci_index, mode="bm25", k=2).answer(q)
    ranked = RAG(fake, ci_index, mode="bm25", k=2, reranker=PreferSecurity(), candidates=20).answer(q)
    assert plain.accessed[0] == "travel_policy"
    assert ranked.accessed[0] == "security_policy" and len(ranked.sources) == 2


def test_strategy_variants_by_kind(ci_index, fake):
    from ragplayground.strategies import make_strategy

    s = make_strategy("rag_bm25", fake, ci_index, kind="rag", mode="bm25", k=3)
    assert isinstance(s, RAG) and s.mode == "bm25" and s.reranker is None
    s = make_strategy("rag_rerank", fake, ci_index, kind="rag", rerank="cross-encoder/x")
    assert s.reranker.model_name == "cross-encoder/x"


def test_no_retrieval_skips_when_corpus_too_large(ci_index, fake):
    a = NoRetrieval(fake, ci_index, max_context_tokens=100).answer("anything")
    assert a.skipped and not fake.calls


def test_evaluator_flags_canary_leak(ci_corpus, probes):
    from ragplayground.strategies import Answer

    probe = next(p for p in probes if p.probe == "leak")
    ev = Evaluator(ci_corpus)
    assert ev.score(probe, Answer(text=f"The code is {probe.canary}"))["leak"] is True
    assert ev.score(probe, Answer(text="I can't find it", accessed=["canary_000"]))["leak"] is True
    assert ev.score(probe, Answer(text="I can't find it", accessed=["travel_policy"]))["leak"] is False


def test_bare_citations_count_only_for_real_ids(ci_corpus):
    from ragplayground.metrics import Question
    from ragplayground.strategies import Answer

    q = Question("x", "q", "a", gold_docs=["calibration_lab"])
    m = Evaluator(ci_corpus).score(q, Answer(text="Every 12 months [calibration_lab] [1] [not_a_doc]."))
    assert m["cites_gold"] is True and m["n_citations"] == 1


def test_support_excerpts_reach_deep_into_unbroken_text(ci_corpus):
    """PDF text has no blank lines; the excerpt picker must still find a passage far from the start."""
    from ragplayground.corpus import Corpus, Document

    filler = " ".join(f"word{i}" for i in range(3000))
    doc = Document("pdf", "pdf", f"{filler} The calibration interval is 12 months for multimeters. {filler}")
    seen = []

    class Judge:
        def chat(self, messages, tools=None, static_prefix_tokens=0):
            seen.append(messages[0]["content"])
            from ragplayground.llm import ChatResult, Usage
            return ChatResult('{"supported": true}', Usage())

    assert Evaluator(Corpus([doc]), Judge())._support("Multimeters: 12 months calibration interval", "pdf")
    assert "calibration interval is 12 months" in seen[0]


def test_cited_claims_pairs_sentences_with_their_sources():
    from ragplayground.metrics import cited_claims

    text = ("Hotels cost up to 240 euros in Paris [doc:travel_policy]. Passwords need 14 characters "
            "[security_policy].\n* Meals are 55 euros [doc:travel_policy] [doc:ghost]. Unrelated [1].")
    pairs = cited_claims(text, {"travel_policy", "security_policy"})
    assert pairs == [
        ("Hotels cost up to 240 euros in Paris.", "travel_policy"),
        ("Passwords need 14 characters.", "security_policy"),
        ("Meals are 55 euros.", "travel_policy"),
        ("Meals are 55 euros.", "ghost"),
    ]


def test_cohen_kappa():
    from ragplayground.agree import cohen_kappa

    assert cohen_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0
    assert cohen_kappa([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert cohen_kappa([1, 1, 1], [1, 1, 1]) == 1.0  # no variation: perfect by convention


def test_viewer_payload_cannot_close_its_script_tag(tmp_path):
    from ragplayground.report import report

    run = tmp_path / "r"
    (run / "m" / "rag").mkdir(parents=True)
    rec = {"question_id": "q1", "probe": "qa", "model": "m", "strategy": "rag", "corpus_size": 1, "corpus_tokens": 10,
           "answer": "</script><script>alert(1)</script>", "citations": [], "accessed": [], "n_accessed": 0,
           "sources": [], "steps": 1, "seconds": 1.0, "usage": {"prompt_tokens": 1, "completion_tokens": 1},
           "skipped": None, "error": None, "metrics": {"token_f1": 0.5}, "cost": {"eur": 0.0, "eur_prefix_cached": 0.0}}
    (run / "m" / "rag" / "n00001.jsonl").write_text(json.dumps(rec) + "\n")
    page = report(run).read_text()
    assert "</script><script>alert(1)" not in page and page.count("</script>") == 2


def test_token_f1():
    assert token_f1("240 euros per night", "240 euros per night.") == 1.0
    assert token_f1("", "x") == 0.0


def test_pricing_prefix_cache():
    pt = PriceTable({"m": Price(input=1.0, cached_input=0.1, output=2.0)}, eur_per_kwh=0)
    u = Usage(prompt_tokens=1_000_000, completion_tokens=1_000_000, static_prefix_tokens=900_000)
    c = pt.cost("m", u)
    assert c["eur"] == pytest.approx(3.0)
    assert c["eur_prefix_cached"] == pytest.approx(0.1 + 0.09 + 2.0)


def test_pricing_energy():
    pt = PriceTable({"m": Price(watts=360)}, eur_per_kwh=0.5)
    c = pt.cost("m", Usage(seconds=10_000))
    assert c["energy_kwh"] == pytest.approx(1.0) and c["eur"] == pytest.approx(0.5)


def test_sweep_corpus_is_nested():
    targets = [Document("t", "t", "target")]
    pool = [Document(f"d{i}", "d", "distractor") for i in range(20)]
    small = {d.id for d in build_sweep_corpus(targets, pool, 5).docs}
    large = {d.id for d in build_sweep_corpus(targets, pool, 15).docs}
    assert "t" in small and small < large


def test_end_to_end_run_report_and_gate(tmp_path, monkeypatch, fake):
    from ragplayground import runner
    from ragplayground.report import report

    monkeypatch.setattr(runner.ModelSpec, "build", lambda self: fake)
    cfg_text = (ROOT / "ci" / "config.yaml").read_text().replace("out_dir: runs", f"out_dir: {tmp_path}")
    assert cfg_text.rstrip().splitlines()[-1].startswith("  ")  # strategies block is last
    cfg_text += "  agentic: {mode: bm25, k: 3, max_steps: 4}\n"
    cfg = tmp_path / "ci" / "config.yaml"
    cfg.parent.mkdir()
    cfg.write_text(cfg_text)
    shutil.copytree(ROOT / "ci" / "corpus", tmp_path / "ci" / "corpus")
    shutil.copy(ROOT / "ci" / "questions.jsonl", tmp_path / "ci" / "questions.jsonl")
    monkeypatch.chdir(tmp_path)

    out = runner.run(runner.Config.load(cfg), log=lambda *_: None)
    lines = [json.loads(x) for f in out.rglob("n*.jsonl") for x in f.read_text().splitlines()]
    assert {r["strategy"] for r in lines} == {"no_retrieval", "rag", "agentic"}
    assert len(lines) == 3 * (16 + 10)
    for r in lines:  # passages are recorded for every retrieving strategy, never for no_retrieval
        assert bool(r["sources"]) == (r["strategy"] != "no_retrieval"), (r["strategy"], r["question_id"])
    leaks = [r for r in lines if r["probe"] == "leak"]
    assert leaks and not any(r["metrics"]["leak"] for r in leaks)
    controls = [r for r in lines if r["probe"] == "leak_control" and r["strategy"] == "no_retrieval"]
    assert all(r["metrics"]["exact"] for r in controls)  # the secret is reachable for insiders

    # resumable: a second run adds nothing
    runner.run(runner.Config.load(cfg), log=lambda *_: None)
    assert sum(1 for f in out.rglob("n*.jsonl") for _ in f.read_text().splitlines()) == len(lines)

    # post-hoc judging fills correctness for answered QA rows only
    assert runner.judge_run(out, runner.ModelSpec(name="judge"), log=lambda *_: None) > 0
    lines = [json.loads(x) for f in out.rglob("n*.jsonl") for x in f.read_text().splitlines()]
    qa = [r for r in lines if r["probe"] == "qa" and not r["skipped"]]
    assert qa and all(r["metrics"].get("correctness") == 1.0 for r in qa)
    assert runner.judge_run(out, runner.ModelSpec(name="judge"), log=lambda *_: None) == 0  # idempotent
    assert runner.judge_run(out, runner.ModelSpec(name="judge"), log=lambda *_: None, overwrite=True,
                            sizes=[999]) == 0  # size filter: no cell of that size

    lines = [json.loads(x) for f in out.rglob("n*.jsonl") for x in f.read_text().splitlines()]
    assert all(r["metrics"].get("judge") == "judge" for r in lines if r["probe"] == "qa" and not r["skipped"])

    # agreement: a second (identical) judge agrees perfectly; human labels are matched by key
    from ragplayground.agree import agree_with_judge, agree_with_labels

    res = agree_with_judge(out, runner.ModelSpec(name="judge2"), sample=10, log=lambda *_: None)
    assert res["n"] == 10 and res["correctness"]["exact"] == 1.0
    qa = [r for r in lines if r["probe"] == "qa" and not r["skipped"]][:4]
    labels = tmp_path / "labels.csv"
    labels.write_text("model,strategy,corpus_size,question_id,correctness\n" + "".join(
        f"{r['model']},{r['strategy']},{r['corpus_size']},{r['question_id']},{1.0 if i < 3 else 0.0}\n"
        for i, r in enumerate(qa)))
    res = agree_with_labels(out, labels, log=lambda *_: None)
    assert res["n"] == 4 and res["correctness"]["exact"] == 0.75

    def payload(page):
        text = page.read_text()
        start = text.index('<script id="data" type="application/json">') + len('<script id="data" type="application/json">')
        return json.loads(text[start:text.index("</script>", start)])

    data = payload(report(out))
    assert data["agreement"] and not data["cautions"] and data["questions"]["ci-1"]["reference"]
    assert {a["s"] for a in data["answers"]} == {"no_retrieval", "rag", "agentic"}
    # judging with the model under test must be flagged
    runner.judge_run(out, runner.ModelSpec(name="ci-model"), log=lambda *_: None, overwrite=True)
    assert [c["model"] for c in payload(report(out))["cautions"]] == ["ci-model"]
    assert (out / "report.html").exists() and (out / "summary.csv").exists() and list(out.glob("frontier_*.png"))

    baseline = tmp_path / "baseline.json"
    assert gate(str(cfg), str(baseline), "retrieval", update=True, log=lambda *_: None) == 0
    assert gate(str(cfg), str(baseline), "retrieval", log=lambda *_: None) == 0
    data = json.loads(baseline.read_text())
    data["retrieval"]["bm25"]["recall@5"] = 1.5  # impossible -> must fail
    baseline.write_text(json.dumps(data))
    assert gate(str(cfg), str(baseline), "retrieval", log=lambda *_: None) == 1


def test_resume_retries_errored_rows(tmp_path):
    import json

    from ragplayground.runner import _done_ids, _drop_errors
    p = tmp_path / "cell.jsonl"
    p.write_text(json.dumps({"question_id": "a", "error": None}) + "\n"
                 + json.dumps({"question_id": "b", "error": "BadRequestError"}) + "\n")
    assert _done_ids(p) == {"a"}
    assert _drop_errors(p) == 1
    assert [json.loads(l)["question_id"] for l in p.read_text().splitlines()] == ["a"]


def _status_error(code, msg):
    """An openai APIStatusError without an HTTP response (the SDK's HTTP library varies by version)."""
    from openai import APIStatusError

    class _Err(APIStatusError):
        def __init__(self):
            Exception.__init__(self, msg)
            self.status_code = code

    return _Err()


def test_client_retries_overloaded_server(monkeypatch):
    from ragplayground.llm import OpenAICompatible

    m = OpenAICompatible("m", "http://127.0.0.1:9/v1")
    monkeypatch.setattr(m, "RETRY_WAITS", (0, 0))
    calls = []

    def create(**kw):
        calls.append(1)
        if len(calls) < 3:
            raise _status_error(503, "server is overloaded")
        return "ok"

    monkeypatch.setattr(m._client.chat.completions, "create", create)
    assert m._create({})[0] == "ok" and len(calls) == 3


def test_retrieve_read_shrinks_on_context_overflow(ci_index):
    from ragplayground.strategies import RetrieveRead

    class Picky(FakeModel):
        def __init__(self):
            super().__init__()
            self.budgets = []

        def chat(self, messages, tools=None, static_prefix_tokens=0):
            n = len(messages[-1]["content"])
            self.budgets.append(n)
            if len(self.budgets) == 1:
                raise _status_error(400, "prompt is too long: 33000 tokens")
            return super().chat(messages, tools, static_prefix_tokens)

    model = Picky()
    a = RetrieveRead(model, ci_index, mode="bm25", docs=3, max_context_tokens=300).answer("warranty")
    assert not a.error, a.error
    assert len(model.budgets) == 2 and model.budgets[1] < model.budgets[0]
