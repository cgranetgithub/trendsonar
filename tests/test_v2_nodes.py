"""
Tests of the v2 analyse and similar nodes on a real (temporary) store: what is stored,
what is reused, what a failure leaves behind. Models and embeddings are simulated.
"""

import json
from array import array
from types import SimpleNamespace

import pytest

from trendsonar import store
from trendsonar.nodes import analyse as an
from trendsonar.nodes import similar as sm
from trendsonar.paths import Paths

TEXT = ("Small mixture-of-experts models are becoming the default for local inference. "
        "Several labs now ship them with few active parameters. ") * 20


def _vec(*xs):
    return array("f", xs).tobytes()


@pytest.fixture
def profile(tmp_path):
    paths = Paths(tmp_path / "config", tmp_path / "data", "test")
    paths.db_dir.mkdir(parents=True)
    return {"name": "p", "paths": paths, "language": "en", "reader": {},
            "settings": {"ollama": {"base_url": "http://x", "model_filter": "f",
                                    "model_synthesize": "s", "model_embed": "e"},
                         "pipeline": {"min_sources_per_trend": 3},
                         "digest": {"language": "en"}}}


def _db(profile):
    db = profile["paths"].db("p")
    store.init_db(db)
    return db


def _article(aid, source, published, theses=None):
    return {"id": aid, "url": f"https://{source}/{aid}", "canonical": f"https://{source}/{aid}",
            "title": f"Title {aid}", "source": source, "published": published,
            "status": "ok", "length": len(TEXT), "full_text": TEXT}


def _answer(thesis="Small MoE models become the default for local inference."):
    return SimpleNamespace(content=json.dumps({
        "summary": "Labs ship small MoE models.", "kind": "analysis", "themes": ["MoE"],
        "theses": [{"text": thesis, "quote": "Several labs now ship them with few active "
                                             "parameters."}]}), response_metadata={})


def test_analyse_rows_stores_analysis_and_vectors(profile, monkeypatch):
    db = _db(profile)
    store.upsert_article(db, _article("a", "site-a", "2026-12-01"))
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(
        invoke=lambda m: _answer()))
    monkeypatch.setattr(an.analysis, "embed_texts", lambda u, m, texts: [
        _vec(1, 0, 0) for _ in texts])
    report = an.analyse_rows(profile, store.pending_analysis(db))
    assert report["new"] == 1 and report["theses"] == 1 and not report["failed"]
    row = store.known_articles(db, ["a"])["a"]
    assert row["summary"] == "Labs ship small MoE models." and row["theses"][0]["quote_ok"]
    assert store.all_vectors(db) == [("a", 0, _vec(1, 0, 0))]
    assert store.pending_analysis(db) == []          # analysed once


def test_a_failed_analysis_is_reported_and_left_for_the_next_run(profile, monkeypatch):
    db = _db(profile)
    store.upsert_article(db, _article("a", "site-a", "2026-12-01"))
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(
        invoke=lambda m: SimpleNamespace(content="not json", response_metadata={})))
    report = an.analyse_rows(profile, store.pending_analysis(db))
    assert report["new"] == 0 and report["failed"][0]["id"] == "a"
    assert [r["id"] for r in store.pending_analysis(db)] == ["a"]


def test_without_embeddings_the_article_is_analysed_but_has_no_vector(profile, monkeypatch):
    db = _db(profile)
    store.upsert_article(db, _article("a", "site-a", "2026-12-01"))
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(
        invoke=lambda m: _answer()))
    monkeypatch.setattr(an.analysis, "embed_texts", lambda u, m, texts: None)
    report = an.analyse_rows(profile, store.pending_analysis(db))
    assert report["new"] == 1 and report["no_vector"] == 1 and store.all_vectors(db) == []


def test_claude_backend_runs_analyses_in_parallel_ollama_does_not(profile):
    assert an.workers(profile["settings"]) == 1
    claude = {**profile["settings"], "llm": {"backend": "claude_code"},
              "analysis": {"workers": 3}}
    assert an.workers(claude) == 3


def _seed_story(db):
    """One week article and three earlier articles of other sites on the same thesis."""
    rows = [("w", "site-a", "2026-12-02"), ("o1", "site-b", "2026-10-01"),
            ("o2", "site-c", "2026-11-01"), ("far", "site-d", "2026-11-15")]
    for aid, source, published in rows:
        store.upsert_article(db, _article(aid, source, published))
        store.save_analysis(db, aid, {"summary": "s", "kind": "analysis", "themes": [],
                                      "theses": [{"text": f"thesis {aid}", "quote": "q",
                                                  "quote_ok": True}]}, "f", "English")
    vectors = {"w": _vec(1, 0, 0), "o1": _vec(0.99, 0.1, 0), "o2": _vec(0.98, 0.15, 0),
               "far": _vec(0, 1, 0)}            # "far" is under the cosine threshold
    for aid, v in vectors.items():
        store.save_vectors(db, aid, [v], "e")


class Judge:
    """Simulated judge: every pair is the same claim; counts its calls."""

    def __init__(self, fail=False):
        self.calls, self.fail = 0, fail

    def invoke(self, messages):
        self.calls += 1
        if self.fail:
            raise RuntimeError("judge down")
        text = messages[0].content
        n = text.count("\n  C")  # one line per candidate under T1
        return SimpleNamespace(content=json.dumps({"verdicts": [
            {"thesis": 1, "candidate": c, "verdict": "same_claim"} for c in range(1, n + 1)]}))


def test_find_similar_finds_the_trend_and_caches_the_verdicts(profile, monkeypatch):
    db = _db(profile)
    _seed_story(db)
    judge = Judge()
    monkeypatch.setattr(sm, "judge_llm", lambda s: judge)
    week = store.week_articles(db, "2026-11-28")
    out = sm.find_similar(profile, week, "2026-11-28")
    assert judge.calls == 1
    assert len(out["trends"]) == 1 and out["trends"][0]["sites"] == 3
    assert set(out["articles"]) == {"w", "o1", "o2"}       # rows for the writer
    assert out["articles"]["o1"]["full_text"] == TEXT
    cands = out["theses"][0]["candidates"]
    assert {c["article_id"] for c in cands} == {"o1", "o2"}
    assert all(c["verdict"] == "same_claim" for c in cands)
    # A second run judges nothing again: the verdicts come from similarity_links
    again = sm.find_similar(profile, week, "2026-11-28")
    assert judge.calls == 1 and again["stats"]["cached"] == 2
    assert len(again["trends"]) == 1


def test_a_judge_failure_leaves_the_pairs_unjudged_and_no_trend(profile, monkeypatch):
    db = _db(profile)
    _seed_story(db)
    monkeypatch.setattr(sm, "judge_llm", lambda s: Judge(fail=True))
    out = sm.find_similar(profile, store.week_articles(db, "2026-11-28"), "2026-11-28")
    assert out["stats"]["failed"] and out["trends"] == []
    assert store.load_links(db) == []                  # judged again next run


def test_the_similar_node_never_raises(profile, monkeypatch):
    monkeypatch.setattr(sm, "find_similar", lambda *a, **k: 1 / 0)
    out = sm.make_similar_node(profile)({"week": [], "window": {"start": "2026-11-28"},
                                         "run_log": [], "errors": []})
    assert out["similar"] == {} and out["errors"] and out["run_log"][-1]["icon"] == "❌"
