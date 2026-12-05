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


def test_the_node_retries_unanalysed_articles_of_the_last_21_days(profile, monkeypatch):
    """
    An article whose analysis failed last week has left the week: it is analysed now,
    oldest first, while an article older than 21 days is left to the backfill.
    """
    db = _db(profile)
    for aid, published in [("week", "2026-12-02"), ("lastweek", "2026-11-20"),
                           ("old", "2026-11-01")]:
        store.upsert_article(db, _article(aid, f"site-{aid}", published))
    seen = []

    def invoke(messages):
        seen.append(messages[0].content)
        return _answer()
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(invoke=invoke))
    monkeypatch.setattr(an.analysis, "embed_texts", lambda u, m, texts: [
        _vec(1, 0, 0) for _ in texts])
    week = store.week_articles(db, "2026-11-28")
    out = an.make_analyse_node(profile)({
        "week": week, "window": {"start": "2026-11-28"}, "run_date": "2026-12-05",
        "errors": [], "run_log": []})
    report = out["analysis_report"]
    assert report["new"] == 2 and report["outside_week"] == 1 and report["cached"] == 0
    assert "Title lastweek" in seen[0] and "Title week" in seen[1]      # oldest first
    assert [r["id"] for r in store.pending_analysis(db)] == ["old"]
    assert out["week"][0]["summary"]                                     # reloaded
    assert "1 pending article(s) published before the week tried again" in \
        out["run_log"][-1]["summary"]


def test_missing_vectors_are_computed_again(profile, monkeypatch):
    """Analysed while the embedding model was down: the next run embeds the theses."""
    db = _db(profile)
    store.upsert_article(db, _article("a", "site-a", "2026-09-01"))   # any date
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(
        invoke=lambda m: _answer()))
    monkeypatch.setattr(an.analysis, "embed_texts", lambda u, m, texts: None)
    an.analyse_rows(profile, store.pending_analysis(db))
    assert [r["id"] for r in store.missing_vectors(db)] == ["a"]
    assert store.thesis_refs(db) == []
    # Still down: reported as left, nothing stored
    out = an.make_analyse_node(profile)({"week": [], "window": {"start": "2026-11-28"},
                                         "run_date": "2026-12-05", "errors": [],
                                         "run_log": []})
    assert out["analysis_report"]["no_vector_left"] == 1
    assert any("without vectors" in e for e in out["errors"])
    # Back up: embedded again, the thesis is in the similarity memory
    monkeypatch.setattr(an.analysis, "embed_texts", lambda u, m, texts: [
        _vec(1, 0, 0) for _ in texts])
    out = an.make_analyse_node(profile)({"week": [], "window": {"start": "2026-11-28"},
                                         "run_date": "2026-12-05", "errors": [],
                                         "run_log": []})
    assert out["analysis_report"]["revectored"] == 1
    assert out["analysis_report"]["no_vector_left"] == 0
    assert store.missing_vectors(db) == [] and len(store.thesis_refs(db)) == 1
    assert out["errors"] == []


def test_a_lost_login_stops_the_analyses_a_refusal_does_not(profile, monkeypatch):
    from trendsonar.llm import ClaudeAnswerError
    db = _db(profile)
    for i in range(4):
        store.upsert_article(db, _article(f"a{i}", f"site-{i}", f"2026-12-0{i + 1}"))
    calls = []

    def invoke(messages):
        calls.append(1)
        if len(calls) == 1:
            raise ClaudeAnswerError("claude -p answer unusable (stop_reason refusal)")
        raise RuntimeError("claude -p failed (error): Invalid API key · Please run /login")
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(invoke=invoke))
    report = an.analyse_rows(profile, store.pending_analysis(db))
    # The refusal is one failed article; the lost login stops the run after one call
    assert [f["id"] for f in report["failed"]] == ["a0"]
    assert report["stopped"].startswith("claude -p failed") and report["skipped"] == 3
    assert len(calls) == 2
    assert len(store.pending_analysis(db)) == 4           # nothing lost, all retried


@pytest.mark.parametrize("message, systemic", [
    ("claude -p failed (error): Claude AI usage limit reached|1765000000", True),
    ("claude -p failed (error): You've hit your limit · resets 3pm", True),
    ("claude -p failed (error): OAuth token has expired. Please run /login", True),
    ("`claude` not found — install Claude Code, or set llm.claude_bin", True),
    ("no JSON object in the answer", False),
    ("claude -p (haiku) did not answer within 600 s", False),
])
def test_systemic_errors(message, systemic):
    assert an.is_systemic(RuntimeError(message)) is systemic


def test_parallel_analysis_stops_quickly_on_a_usage_limit(profile, monkeypatch):
    """Claude backend: bounded submission — a usage limit does not run the whole queue."""
    db = _db(profile)
    for i in range(30):
        store.upsert_article(db, _article(f"a{i:02d}", f"site-{i}", "2026-12-01"))
    calls = []

    def invoke(messages):
        calls.append(1)
        raise RuntimeError("claude -p failed (error): Claude AI usage limit reached")
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(invoke=invoke))
    claude = {**profile, "settings": {**profile["settings"], "llm": {"backend": "claude_code"},
                                      "analysis": {"workers": 2}}}
    report = an.analyse_rows(claude, store.pending_analysis(db))
    assert report["new"] == 0 and report["failed"] == [] and report["skipped"] == 30
    assert len(calls) <= 4                                 # at most workers * 2 in flight


def test_backfill_embeds_missing_vectors_again(profile, monkeypatch, capsys):
    """`trendsonar backfill`: after analysing, theses left without vectors are embedded."""
    import trendsonar.main as main
    db = _db(profile)
    store.upsert_article(db, _article("old", "site-a", "2026-08-01"))
    store.save_analysis(db, "old", {"summary": "s", "theses": [
        {"text": "t", "quote": "q", "quote_ok": True}]}, "f", "English")
    store.upsert_article(db, _article("new", "site-b", "2026-08-02"))
    monkeypatch.setattr(main, "load_profile", lambda name, paths=None: profile)
    monkeypatch.setattr(main, "select_model_data", lambda p: None)
    monkeypatch.setattr(main, "check_models", lambda p: [])
    monkeypatch.setattr(an, "analysis_llm", lambda s: SimpleNamespace(
        invoke=lambda m: _answer()))
    monkeypatch.setattr(an.analysis, "embed_texts", lambda u, m, texts: [
        _vec(1, 0, 0) for _ in texts])
    assert main.backfill("p") == 0
    assert store.missing_vectors(db) == [] and store.pending_analysis(db) == []
    assert "vectors computed again for 1" in capsys.readouterr().out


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


def test_the_real_claude_quota_message_stops_the_run():
    """The wording Claude Code printed on 2026-12-05 when the 5-hour quota ran out."""
    msg = ("claude -p failed (success): You've hit your 5-hour limit · resets 8:40pm "
           "(Europe/Paris) · out of usage credits")
    assert an.is_systemic(RuntimeError(msg))
    assert not an.is_systemic(RuntimeError("no JSON object in the answer"))


def test_vectors_of_another_size_are_not_compared(tmp_path, monkeypatch):
    """Vectors of an older embedding model (another size) are left out of the cosine."""
    from array import array
    from trendsonar.nodes import similar as sm
    week_vec = array("f", [1.0, 0.0, 0.0]).tobytes()
    old_vec = array("f", [1.0, 0.0, 0.0, 0.0]).tobytes()
    refs = [{"article_id": "w", "idx": 0, "text": "t", "vector": week_vec, "source": "s1",
             "published": "2026-12-02", "kind": "news", "title": "W", "url": "u"},
            {"article_id": "o", "idx": 0, "text": "t", "vector": old_vec, "source": "s2",
             "published": "2026-10-02", "kind": "news", "title": "O", "url": "u"}]
    monkeypatch.setattr(sm.store, "thesis_refs", lambda db: refs)
    monkeypatch.setattr(sm.store, "load_links", lambda db, aid: [])
    monkeypatch.setattr(sm.store, "known_articles", lambda db, ids: {})
    profile = {"name": "p", "settings": {"pipeline": {"min_sources_per_trend": 3},
                                         "ollama": {"model_filter": "m"}},
               "paths": __import__("trendsonar.paths", fromlist=["Paths"]).Paths(
                   tmp_path / "c", tmp_path / "d")}
    out = sm.find_similar(profile, [{"id": "w"}], "2026-11-28", judge=False)
    assert out["stats"]["base_theses"] == 1 and out["stats"]["candidates"] == 0
