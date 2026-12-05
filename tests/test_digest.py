"""
Tests of the v2 digest node (src/trendsonar/nodes/digest.py): material building, contrary
marking, the no-trend line without any model call, and the prompt actually sent.
The model is simulated; nothing touches the network.
"""

from types import SimpleNamespace

from trendsonar.chrome import CHROME_EN
from trendsonar.nodes import digest as dg


def _art(aid, source, date, title=None, theses=None, summary="A summary."):
    return {"id": aid, "source": source, "published": date, "title": title or f"Title {aid}",
            "url": f"https://{source}/{aid}", "summary": summary, "full_text": "x " * 900,
            "theses": theses or [{"text": f"Thesis of {aid}", "quote": f"Quote {aid}",
                                  "quote_ok": True}], "kind": "news"}


ARTICLES = {
    "w": _art("w", "site-a", "2026-12-03"),
    "o1": _art("o1", "site-b", "2026-10-10"),
    "o2": _art("o2", "site-c", "2026-11-12"),
    "c": _art("c", "site-d", "2026-11-20"),
}
SUBJECT = {"theses": [("w", 0)], "articles": ["w", "o1", "o2", "c"], "sites": 4,
           "first": "2026-10-10", "last": "2026-12-03", "has_older": True, "trend": True}
THESES = [{"article_id": "w", "idx": 0, "text": "Thesis of w", "candidates": [
    {"article_id": "o1", "verdict": "same_claim"}, {"article_id": "o2", "verdict": "same_object"},
    {"article_id": "c", "verdict": "contrary"}]}]


def test_material_is_in_publication_order_and_numbered():
    text, corpus = dg.build_material([SUBJECT], ARTICLES, THESES)
    assert [a["id"] for a in corpus] == ["o1", "o2", "c", "w"]
    assert text.index("[1] site-b") < text.index("[4] site-a")
    assert "CONTRARY" in text.split("[3]")[1].split("\n")[0]
    assert 'Quote: "Quote w"' in text and corpus[0]["brief"].startswith("[1] site-b")


def test_unverified_quotes_are_not_given_to_the_writer():
    arts = {**ARTICLES, "w": _art("w", "site-a", "2026-12-03", theses=[
        {"text": "T", "quote": "invented", "quote_ok": False}])}
    text, _ = dg.build_material([SUBJECT], arts, THESES)
    assert "invented" not in text


def test_an_article_shared_by_two_trends_keeps_its_number():
    other = {**SUBJECT, "theses": [("o2", 0)], "articles": ["o2", "w"]}
    text, corpus = dg.build_material([SUBJECT, other], ARTICLES, THESES)
    assert len(corpus) == 4 and "(see above)" in text


def test_long_trends_keep_their_beginning_and_end():
    arts = {f"a{i}": _art(f"a{i}", f"s{i}", f"2026-{(i % 9) + 1:02d}-10") for i in range(12)}
    rows = dg.trend_articles({"articles": list(arts)}, arts, limit=4)
    dates = [r["published"] for r in rows]
    assert len(rows) == 4 and dates == sorted(dates)
    assert dates[0] == "2026-01-10" and dates[-1] == "2026-09-10"


def test_the_material_is_cut_to_its_budget():
    text, corpus = dg.build_material([SUBJECT], ARTICLES, THESES, max_chars=300)
    assert len(corpus) < 4


class FakeLLM:
    def __init__(self, answer="## Heading\n\nText [1]."):
        self.answer, self.prompts = answer, []

    def invoke(self, messages):
        assert isinstance(messages, list)
        self.prompts.append(messages[0].content)
        return SimpleNamespace(content=self.answer, response_metadata={})


def _profile():
    return {"name": "p", "settings": {"ollama": {"model_synthesize": "m"},
                                      "digest": {"language": "en"}},
            "reader": {"reader": "A {curly} reader", "domain": "D", "focus": "F",
                       "implication": "I?"}, "features": []}


def test_no_trend_means_one_line_and_no_model_call(monkeypatch):
    called = []
    monkeypatch.setattr(dg, "chat_model", lambda *a, **k: called.append(1))
    out = dg.make_digest_node(_profile())({"similar": {"trends": [], "stats": {}},
                                           "run_log": []})
    assert out["digest_md"] == CHROME_EN["rp_no_trend"] and not called


def test_the_writer_gets_the_brief_and_the_material(monkeypatch):
    llm = FakeLLM()
    monkeypatch.setattr(dg, "chat_model", lambda *a, **k: llm)
    state = {"similar": {"trends": [SUBJECT], "articles": ARTICLES, "theses": THESES},
             "run_log": [], "errors": []}
    out = dg.make_digest_node(_profile())(state)
    prompt = llm.prompts[0]
    assert "A {curly} reader" in prompt and "[4] site-a" in prompt
    assert out["digest_md"] == "## Heading\n\nText [1]." and len(out["corpus"]) == 4
    assert "(the material)" in out["synthesis_instructions"]


def test_a_failed_call_degrades_with_an_error(monkeypatch):
    class Boom:
        def invoke(self, messages):
            raise RuntimeError("down")
    monkeypatch.setattr(dg, "chat_model", lambda *a, **k: Boom())
    state = {"similar": {"trends": [SUBJECT], "articles": ARTICLES, "theses": THESES},
             "run_log": [], "errors": []}
    out = dg.make_digest_node(_profile())(state)
    assert out["digest_md"] == CHROME_EN["rp_digest_failed"]
    assert any("digest: writing failed" in e for e in out["errors"])


def test_every_counted_site_reaches_the_writer():
    """C (old), A×4, B, A×4: with room for 4, sites A, B and C are all in the material."""
    arts = {"c": _art("c", "C", "2026-09-01")}
    for i in range(4):
        arts[f"a{i}"] = _art(f"a{i}", "A", f"2026-10-0{i + 1}")
    arts["b"] = _art("b", "B", "2026-11-01")
    for i in range(4):
        arts[f"z{i}"] = _art(f"z{i}", "A", f"2026-12-0{i + 1}")
    rows = dg.trend_articles({"articles": list(arts)}, arts, limit=4)
    assert {r["source"] for r in rows} == {"A", "B", "C"}
    # and the budget cut spares the last article of each site
    subject = {"articles": list(arts), "sites": 3, "theses": []}
    _, corpus = dg.build_material([subject], arts, [], max_chars=900)
    assert {a["source"] for a in corpus} == {"A", "B", "C"}


def test_a_failed_or_incomplete_trend_step_is_not_a_quiet_week(monkeypatch):
    monkeypatch.setattr(dg, "chat_model", lambda *a, **k: 1 / 0)
    node = dg.make_digest_node(_profile())
    assert node({"similar": {}, "run_log": []})["digest_md"] == CHROME_EN["rp_trend_failed"]
    out = node({"similar": {"trends": [], "stats": {"failed": [{"id": "x"}]}}, "run_log": []})
    assert out["digest_md"] == CHROME_EN["rp_no_trend_incomplete"]
    out = node({"similar": {"trends": [], "stats": {"failed": [], "thin_history": True}},
                "run_log": []})
    assert out["digest_md"] == CHROME_EN["rp_no_trend_incomplete"]


def test_a_failed_or_stopped_analysis_is_not_a_quiet_week(monkeypatch):
    """Every analysis skipped after a lost login: similar sees nothing, yet it is no quiet week."""
    node = dg.make_digest_node(_profile())
    quiet = {"trends": [], "stats": {"failed": [], "thin_history": False}}
    for ar in ({"stopped": "login expired", "skipped": 70}, {"failed": [{"id": "a"}]},
               {"error": "boom"}, {"no_vector_left": 3}):
        out = node({"similar": quiet, "analysis_report": ar, "run_log": []})
        assert out["digest_md"] == CHROME_EN["rp_no_trend_incomplete"]
    out = node({"similar": quiet, "analysis_report": {"failed": []}, "run_log": []})
    assert out["digest_md"] == CHROME_EN["rp_no_trend"]
