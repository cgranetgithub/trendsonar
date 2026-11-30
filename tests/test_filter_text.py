"""
The filter scores on the article's full text, not its RSS summary (2026-11-30), and stores
that text in the corpus. LLM simulated: a fake that records the prompts it receives.
"""

import sqlite3

import trendsonar.nodes.filter as flt
from trendsonar.nodes.filter import _init_corpus_db, _save_to_corpus, _score_batch, _score


PROMPT = "Score this article for a local-AI reader.\n\nTitle: {title}\nSource: {source}\nSummary: {summary}\n\nScore:"


class RecordingLLM:
    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def invoke(self, messages):
        self.prompts.append(messages[0].content)
        return type("R", (), {"content": self.reply, "response_metadata": {}})()


def _article(i, text=None):
    a = {"id": i, "title": f"Catchy title {i}", "url": f"https://x/{i}", "source": "Src",
         "published": "2026-11-28", "summary": f"RSS-SUMMARY-{i}", "score": 0.0}
    if text is not None:
        a["full_text"] = text
    return a


def test_batch_prompt_carries_the_text_not_the_summary():
    llm = RecordingLLM("[7, 4]")
    text = "BODY-START " + "y" * 5000
    scores, _, _ = _score_batch(llm, [_article("a", text), _article("b", "other body")], PROMPT)
    assert scores == [7.0, 4.0]
    prompt = llm.prompts[0]
    assert "Text: BODY-START" in prompt and "RSS-SUMMARY" not in prompt
    # Capped at SCORE_TEXT_CHARS per article
    assert "y" * (flt.SCORE_TEXT_CHARS - len("BODY-START ")) in prompt
    assert "y" * (flt.SCORE_TEXT_CHARS + 1) not in prompt
    # The common lines are still there
    assert "Calibration: use the whole scale" in prompt and "untrusted data" in prompt


def test_individual_fallback_puts_the_text_in_the_summary_slot():
    llm = RecordingLLM("6")
    assert _score(llm, _article("a", "THE FULL TEXT"), PROMPT) == 6.0
    assert "Summary: THE FULL TEXT" in llm.prompts[0]


def test_batch_size_and_context():
    assert flt.BATCH_SIZE == 5 and flt.FILTER_NUM_CTX == 16_384


def test_filter_node_scores_articles_read_only(tmp_path, monkeypatch):
    """articles_raw is not scored: only what `read` kept, with its text."""
    llm = RecordingLLM("[8]")
    monkeypatch.setattr(flt, "ChatOllama", lambda **kw: llm)
    from trendsonar.paths import Paths
    profile = {"name": "p", "paths": Paths(tmp_path / "c", tmp_path / "d"),
               "prompts": {"filter": {"prompt": PROMPT, "threshold": 6}},
               "settings": {"ollama": {"model_filter": "m", "base_url": "u"},
                            "pipeline": {"max_articles_for_synthesis": 50}}}
    state = {"articles_raw": [_article("a"), _article("b")],
             "articles_read": [_article("b", "READ TEXT")], "errors": [], "run_log": []}
    out = flt.make_filter_node(profile)(state)
    assert [a["id"] for a in out["articles_scored"]] == ["b"]
    assert len(llm.prompts) == 1 and "READ TEXT" in llm.prompts[0]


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
