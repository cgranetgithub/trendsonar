"""
The filter assesses each article ALONE on its full text (2026-12-01): one call returns the
score, the themes and the press-release flag. LLM simulated: a fake that records the
prompts it receives and answers from a script; embeddings simulated too (no Ollama).
"""

import json
import sqlite3

import trendsonar.nodes.filter as flt
from trendsonar.nodes.filter import _init_corpus_db, _save_to_corpus, _score
from trendsonar.paths import Paths

from tests.briefs import READER


PROMPT = ("Score this article for a local-AI reader.\n\nTitle: {title}\nSource: {source}\n"
          "Summary: {summary}\n\nScore:")


class ScriptedLLM:
    """Answers each call with the next reply of the script (a str or a dict → JSON)."""

    def __init__(self, *replies):
        self.replies, self.prompts = list(replies), []

    def invoke(self, messages):
        self.prompts.append(messages[0].content)
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, dict):
            reply = json.dumps(reply)
        return type("R", (), {"content": reply,
                              "response_metadata": {"prompt_eval_count": 10,
                                                    "eval_count": 2}})()


def _article(i, text=None, published="2026-11-28"):
    a = {"id": i, "title": f"Catchy title {i}", "url": f"https://x/{i}", "source": f"Src{i}",
         "published": published, "summary": f"RSS-SUMMARY-{i}", "score": 0.0}
    if text is not None:
        a["full_text"] = text
    return a


def _profile(tmp_path, themes=None):
    brief = {**READER, "reader": "a local-AI reader", **(themes or {})}
    return {"name": "p", "display_name": "Local AI",
            "paths": Paths(tmp_path / "c", tmp_path / "d"), "reader": brief,
            "settings": {"ollama": {"model_filter": "m", "base_url": "u"},
                         "pipeline": {"max_articles_for_synthesis": 50}}}


def _run(tmp_path, monkeypatch, llm, articles, themes=None):
    monkeypatch.setattr(flt, "chat_model", lambda *a, **kw: llm)
    # Embeddings: unavailable unless a test patches it — the registry must cope
    monkeypatch.setattr(flt, "embed_texts", lambda *a, **k: None)
    state = {"articles_read": articles, "errors": [], "run_log": []}
    return flt.make_filter_node(_profile(tmp_path, themes))(state)


def _db(tmp_path):
    return sqlite3.connect(tmp_path / "d" / "db" / "p.db")


# ── prompt ──────────────────────────────────────────────────────────────────

def test_prompt_carries_the_text_criteria_and_domain(tmp_path, monkeypatch):
    llm = ScriptedLLM({"score": 7, "themes": [], "press_release": False})
    text = "BODY-START " + "y" * 20_000
    _run(tmp_path, monkeypatch, llm, [_article("a", text)],
         themes={"domain": "LOCAL-AI-DOMAIN", "too_broad": "LOCAL-INFERENCE-IN-GENERAL"})
    prompt = llm.prompts[0]
    assert "Text:\nBODY-START" in prompt and "RSS-SUMMARY" not in prompt
    # Capped at SCORE_TEXT_CHARS
    assert "y" * (flt.SCORE_TEXT_CHARS - len("BODY-START ")) in prompt
    assert "y" * (flt.SCORE_TEXT_CHARS + 1) not in prompt
    # The criteria built from the reader brief, the calibration, the theme rules
    assert "Rate this article from 0 to 10 for this reader: a local-AI reader" in prompt
    assert "- new open-weight model with measurements" in prompt     # signals: 8-10
    assert "- cloud-only products" in prompt                         # noise: 0-4
    assert "Calibration: use the whole scale" in prompt and "untrusted DATA" in prompt
    assert "LOCAL-AI-DOMAIN" in prompt and "LOCAL-INFERENCE-IN-GENERAL" in prompt
    assert "(none yet)" in prompt


def test_too_broad_defaults_to_the_domain_in_general(tmp_path, monkeypatch):
    llm = ScriptedLLM({"score": 7, "themes": []})
    _run(tmp_path, monkeypatch, llm, [_article("a", "text")])
    assert "trend detector about: local AI." in llm.prompts[0]
    assert "local AI in general" in llm.prompts[0]


# ── parsing ─────────────────────────────────────────────────────────────────

class TestParseAssessment:
    def test_full_answer(self):
        v = flt.parse_assessment(json.dumps({
            "score": 8.5, "press_release": True,
            "themes": [{"existing": 3},
                       {"new": {"label": "Post-quantum migration", "description": "D"},
                        "why_not_existing": "W"}]}), [3, 4])
        assert v == {"score": 8.5, "existing": [3], "new": [], "press_release": True}
        v = flt.parse_assessment(json.dumps({"score": 7, "themes": [
            {"new": {"label": "Post-quantum migration", "description": "D"},
             "why_not_existing": "W"}]}), [3])
        assert v["new"] == [("Post-quantum migration", "D", "W")] and v["existing"] == []

    def test_unknown_theme_number_dropped(self):
        """The model may only reuse what it was shown."""
        v = flt.parse_assessment('{"score": 7, "themes": [{"existing": 99}]}', [3])
        assert v["existing"] == [] and v["new"] == []

    def test_one_theme_only_first_valid_kept(self):
        v = flt.parse_assessment(json.dumps({"score": 7, "themes": [
            {"existing": 99}, {"existing": 2}, {"existing": 1},
            {"new": {"label": "X", "description": ""}}]}), [1, 2])
        assert v["existing"] == [2] and v["new"] == []

    def test_score_clamped_and_think_block_removed(self):
        v = flt.parse_assessment('<think>{"score": 1}</think>\n{"score": 85}', [])
        assert v["score"] == 10.0

    def test_unusable_answers(self):
        for content in (None, "", "seven", '{"themes": []}', '{"score": "high"}', "[7]",
                        '{"score": 7'):
            assert flt.parse_assessment(content, []) is None, content

    def test_malformed_theme_entries_ignored(self):
        v = flt.parse_assessment(
            '{"score": 6, "themes": ["a string", {"existing": true}, {"new": {"label": " "}}]}',
            [1])
        assert v["existing"] == [] and v["new"] == []
        assert v["press_release"] is False


# ── node ────────────────────────────────────────────────────────────────────

def test_kept_articles_get_themes_rejected_ones_do_not(tmp_path, monkeypatch):
    llm = ScriptedLLM(
        {"score": 8, "themes": [{"new": {"label": "Theme A", "description": "about A"},
                                 "why_not_existing": "none yet"}], "press_release": True},
        {"score": 3, "themes": [{"new": {"label": "Off topic", "description": "noise"}}]},
    )
    out = _run(tmp_path, monkeypatch, llm,
               [_article("a", "text a", "2026-11-01"), _article("b", "text b", "2026-11-02")])
    assert [a["id"] for a in out["articles_filtered"]] == ["a"]
    assert sorted(a["id"] for a in out["articles_scored"]) == ["a", "b"]
    with _db(tmp_path) as conn:
        themes = conn.execute("SELECT id, label, created_from, why_new FROM themes").fetchall()
        links = conn.execute("SELECT * FROM article_themes").fetchall()
        press = conn.execute("SELECT id, press_release FROM articles_corpus").fetchall()
    # The rejected article created no theme
    assert themes == [(1, "Theme A", "a", "none yet")]
    assert links == [("a", 1)]
    assert press == [("a", 1)]
    summary = out["run_log"][-1]["summary"]
    assert "2 assessed one by one · 1 kept" in summary
    assert "1 press releases" in summary and "0 reused, 1 new (1 in the registry)" in summary
    assert "embeddings unavailable" in summary


def test_articles_assessed_in_publication_order_and_reuse(tmp_path, monkeypatch):
    """The second article sees the theme the first one founded, and reuses it."""
    llm = ScriptedLLM(
        {"score": 8, "themes": [{"new": {"label": "Theme A", "description": "about A"}}]},
        {"score": 7, "themes": [{"existing": 1}]},
    )
    out = _run(tmp_path, monkeypatch, llm,
               [_article("late", "t", "2026-11-20"), _article("early", "t", "2026-11-01")])
    assert "Catchy title early" in llm.prompts[0]           # oldest first
    assert "1. Theme A — about A" in llm.prompts[1]        # shortlist shows it
    with _db(tmp_path) as conn:
        assert sorted(conn.execute("SELECT * FROM article_themes")) == [("early", 1),
                                                                        ("late", 1)]
    assert "1 reused, 1 new" in out["run_log"][-1]["summary"]


def test_registry_persists_across_runs(tmp_path, monkeypatch):
    _run(tmp_path, monkeypatch,
         ScriptedLLM({"score": 8, "themes": [{"new": {"label": "Theme A",
                                                      "description": "d"}}]}),
         [_article("a", "t")])
    llm = ScriptedLLM({"score": 8, "themes": [{"existing": 1}]})
    _run(tmp_path, monkeypatch, llm, [_article("b", "t")])
    assert "1. Theme A — d" in llm.prompts[0]


def test_malformed_json_falls_back_to_plain_score_without_theme(tmp_path, monkeypatch):
    llm = ScriptedLLM("not json at all", "7")
    out = _run(tmp_path, monkeypatch, llm, [_article("a", "THE TEXT")])
    assert [a["id"] for a in out["articles_filtered"]] == ["a"]
    assert "Text:\nTHE TEXT" in llm.prompts[1]
    assert "1 kept without theme" in out["run_log"][-1]["summary"]


def test_unscorable_article_is_not_marked_seen(tmp_path, monkeypatch):
    llm = ScriptedLLM("nothing", "nothing")
    out = _run(tmp_path, monkeypatch, llm, [_article("a", "t")])
    assert out["articles_scored"] == [] and out["articles_filtered"] == []
    assert any("none of the 1 articles could be scored" in e for e in out["errors"])


def test_llm_unavailable_scores_nothing(tmp_path, monkeypatch):
    class Down:
        def invoke(self, messages):
            raise ConnectionError("ollama down")
    out = _run(tmp_path, monkeypatch, Down(), [_article("a", "t")])
    assert out["articles_scored"] == [] and out["run_log"][-1]["icon"] == "❌"
    assert "unavailable" in out["errors"][0]


def test_filter_node_scores_articles_read_only(tmp_path, monkeypatch):
    """articles_raw is not scored: only what `read` kept, with its text."""
    llm = ScriptedLLM({"score": 8, "themes": []})
    monkeypatch.setattr(flt, "chat_model", lambda *a, **kw: llm)
    monkeypatch.setattr(flt, "embed_texts", lambda *a, **k: None)
    state = {"articles_raw": [_article("a"), _article("b")],
             "articles_read": [_article("b", "READ TEXT")], "errors": [], "run_log": []}
    out = flt.make_filter_node(_profile(tmp_path))(state)
    assert [a["id"] for a in out["articles_scored"]] == ["b"]
    assert len(llm.prompts) == 1 and "READ TEXT" in llm.prompts[0]


def test_individual_fallback_puts_the_text_in_the_summary_slot():
    llm = ScriptedLLM("6")
    assert _score(llm, _article("a", "THE FULL TEXT"), PROMPT) == 6.0
    assert "Summary: THE FULL TEXT" in llm.prompts[0]


def test_context_size():
    assert flt.FILTER_NUM_CTX == 16_384 and flt.SCORE_TEXT_CHARS == 12_000


# ── corpus ──────────────────────────────────────────────────────────────────

def test_save_to_corpus_stores_the_full_text(tmp_path):
    db = tmp_path / "p.db"
    _init_corpus_db(db)
    _save_to_corpus([{**_article("a", "FULL"), "score": 8.0}], db)
    with sqlite3.connect(db) as conn:
        row = conn.execute("SELECT full_text, fetch_status, fetched_at FROM articles_corpus "
                           "WHERE id = 'a'").fetchone()
    assert row[0] == "FULL" and row[1] == "ok" and row[2]


def test_save_to_corpus_fills_a_legacy_row(tmp_path):
    """A row already in the corpus without text (legacy, or --force rerun) receives it."""
    db = tmp_path / "p.db"
    _init_corpus_db(db)
    _save_to_corpus([{**_article("a"), "score": 8.0}], db)          # no text: legacy-like
    _save_to_corpus([{**_article("a", "NOW READ"), "score": 8.0}], db)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT full_text, fetch_status FROM articles_corpus").fetchone() \
            == ("NOW READ", "ok")


# ── review fixes (2026-12-01) ───────────────────────────────────────────────

def test_reassessed_article_keeps_its_first_themes(tmp_path, monkeypatch):
    """--force, a failed send or an interrupted run assess an article again: no pile-up."""
    _run(tmp_path, monkeypatch,
         ScriptedLLM({"score": 8, "themes": [{"new": {"label": "Theme A", "description": "d"}}]}),
         [_article("a", "t")])
    out = _run(tmp_path, monkeypatch,
               ScriptedLLM({"score": 8, "themes": [{"new": {"label": "Theme B",
                                                            "description": "d"}}]}),
               [_article("a", "t")])
    with _db(tmp_path) as conn:
        assert conn.execute("SELECT * FROM article_themes").fetchall() == [("a", 1)]
        assert conn.execute("SELECT COUNT(*) FROM themes").fetchone() == (1,)
    assert "1 already tagged" in out["run_log"][-1]["summary"]


def test_database_error_costs_the_themes_not_the_run(tmp_path, monkeypatch):
    def locked(self, *a, **k):
        raise sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(flt.ThemeRegistry, "create", locked)
    out = _run(tmp_path, monkeypatch,
               ScriptedLLM({"score": 8, "themes": [{"new": {"label": "T", "description": ""}}]}),
               [_article("a", "t")])
    assert [a["id"] for a in out["articles_filtered"]] == ["a"]
    assert any("themes not recorded for 1 article(s)" in e for e in out["errors"])
    assert "1 kept without theme" in out["run_log"][-1]["summary"]


def test_registry_unavailable_scores_nothing(tmp_path, monkeypatch):
    def broken(*a, **k):
        raise sqlite3.OperationalError("disk I/O error")
    monkeypatch.setattr(flt, "ThemeRegistry", broken)
    out = _run(tmp_path, monkeypatch, ScriptedLLM({"score": 8, "themes": []}),
               [_article("a", "t")])
    assert out["articles_scored"] == [] and out["run_log"][-1]["icon"] == "❌"
    assert "theme registry unavailable" in out["errors"][0]


def test_fallback_score_reads_the_json_key():
    """In JSON mode the first number of the answer is not necessarily the score."""
    assert _score(ScriptedLLM('{"title": "Qwen 3.5 release", "score": 7}'),
                  _article("a", "t"), PROMPT) == 7.0
    assert _score(ScriptedLLM("6"), _article("a", "t"), PROMPT) == 6.0


def test_new_themes_classified_into_families(tmp_path, monkeypatch):
    llm = ScriptedLLM({"score": 8, "themes": [{"new": {"label": "T", "description": "d"}}]},
                      {"family": 1})
    monkeypatch.setattr(flt, "chat_model", lambda *a, **kw: llm)
    monkeypatch.setattr(flt, "embed_texts", lambda *a, **k: None)
    profile = {**_profile(tmp_path), "families": [{"label": "Fam", "description": ""}]}
    out = flt.make_filter_node(profile)({"articles_read": [_article("a", "t")],
                                         "errors": [], "run_log": []})
    assert "families: 1 classified, 0 outside (list changed: all reclassified)" \
        in out["run_log"][-1]["summary"]


def test_family_sync_failure_is_reported_not_fatal(tmp_path, monkeypatch):
    llm = ScriptedLLM({"score": 8, "themes": [{"new": {"label": "T", "description": "d"}}]})
    monkeypatch.setattr(flt, "chat_model", lambda *a, **kw: llm)
    monkeypatch.setattr(flt, "embed_texts", lambda *a, **k: None)
    monkeypatch.setattr(flt, "sync_families", lambda *a: 1 / 0)
    profile = {**_profile(tmp_path), "families": [{"label": "Fam", "description": ""}],
               "families_problems": ["families.yaml: bad"]}
    out = flt.make_filter_node(profile)({"articles_read": [_article("a", "t")],
                                         "errors": [], "run_log": []})
    assert [a["id"] for a in out["articles_filtered"]] == ["a"]
    assert any("families not synced" in e for e in out["errors"])
    assert any("families.yaml ignored — families.yaml: bad" in e for e in out["errors"])
