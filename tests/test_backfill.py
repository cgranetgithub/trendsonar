"""
backfill-themes and draft-families (trendsonar/backfill.py). LLM, embeddings and downloads
are simulated: no Ollama, no network.
"""

import json
import sqlite3

import yaml

import trendsonar.backfill as bf
import trendsonar.nodes.filter as flt
from trendsonar.paths import Paths

BODY = "word " * 400          # 2,000 characters: above the 1,500 minimum


class ScriptedLLM:
    def __init__(self, reply_for):
        self.reply_for, self.prompts = reply_for, []

    def invoke(self, messages):
        prompt = messages[0].content
        self.prompts.append(prompt)
        return type("R", (), {"content": json.dumps(self.reply_for(prompt)),
                              "response_metadata": {}})()


def _profile(tmp_path, families=None):
    paths = Paths(tmp_path / "c", tmp_path / "d")
    paths.profile_dir("p").mkdir(parents=True, exist_ok=True)
    return {"name": "p", "display_name": "P", "paths": paths, "families": families,
            "prompts": {"filter": {"prompt": "Rate.\nTitle: {title}\nSource: {source}\n"
                                             "Summary: {summary}", "threshold": 6}},
            "settings": {"ollama": {"model_filter": "m", "model_synthesize": "s",
                                    "base_url": "u"},
                         "pipeline": {"max_articles_for_synthesis": 50}}}


def _corpus(tmp_path, rows):
    db = tmp_path / "d" / "db" / "p.db"
    flt._init_corpus_db(db)
    from trendsonar.nodes.fulltext import init_fulltext_columns
    init_fulltext_columns(db)
    with sqlite3.connect(db) as conn:
        for r in rows:
            conn.execute("INSERT INTO articles_corpus (id, url, title, source, summary, "
                         "published, score, full_text, fetch_status) VALUES (?,?,?,?,?,?,?,?,?)",
                         (r["id"], f"https://x/{r['id']}", f"Title {r['id']}", "Src", "",
                          r["published"], 9.0, r.get("text"), r.get("status")))
    return db


def _assessor(prompt):
    """Score 3 for the 'low' article, else 8 with one new theme named after the title."""
    if "Title low" in prompt:
        return {"score": 3, "themes": []}
    if "THEME:" in prompt:                       # family classification
        return {"family": 1}
    title = prompt.split("Title: ")[1].split("\n")[0]
    return {"score": 8, "themes": [{"new": {"label": f"Theme of {title}",
                                            "description": "d"}}]}


def _fake_embed(base_url, model, texts):
    from trendsonar.themes import _normalise
    return [_normalise([1.0, float(len(t) % 7), 1.0]) for t in texts]


def _patch(monkeypatch, llm, pages=None, embed=_fake_embed):
    monkeypatch.setattr(flt, "make_filter_llm", lambda settings: llm)
    monkeypatch.setattr(flt, "embed_texts", embed)
    monkeypatch.setattr(bf, "_download_all",
                        lambda urls, min_chars: [(pages or {}).get(u, ("failed", "")) for u in urls])


def test_backfill_tags_history_in_order_and_rescores(tmp_path, monkeypatch):
    db = _corpus(tmp_path, [
        {"id": "new", "published": "2099-01-02", "text": BODY, "status": "ok"},
        {"id": "old", "published": "2099-01-01", "text": BODY, "status": "ok"},
        {"id": "low", "published": "2099-01-03", "text": BODY, "status": "ok"},
        {"id": "short", "published": "2099-01-04", "text": "tiny", "status": "short"},
        {"id": "unread", "published": "2099-01-05"},
        {"id": "ancient", "published": "2000-01-01", "text": BODY, "status": "ok"},
    ])
    llm = ScriptedLLM(_assessor)
    _patch(monkeypatch, llm, {"https://x/unread": ("ok", BODY + "fresh")})
    out = bf.backfill_themes(_profile(tmp_path, [{"label": "Fam", "description": ""}]),
                             months=3, log=lambda *a: None)
    assert out["rows"] == 5                      # "ancient" is outside the window
    assert out["texts_read"] == 1 and out["assessed"] == 4 and out["kept"] == 3
    assert "Title old" in llm.prompts[0]         # publication order
    with sqlite3.connect(db) as conn:
        scores = dict(conn.execute("SELECT id, score FROM articles_corpus"))
        tagged = {r[0] for r in conn.execute("SELECT article_id FROM article_themes")}
        unread = conn.execute("SELECT fetch_status FROM articles_corpus WHERE id='unread'").fetchone()
        fams = conn.execute("SELECT COUNT(*) FROM theme_family WHERE family='Fam'").fetchone()
    assert scores["low"] == 3.0 and scores["old"] == 8.0      # one scale: the filter's
    assert tagged == {"old", "new", "unread"} and unread == ("ok",)
    assert fams == (3,) and out["families"]["classified"] == 3


def test_backfill_is_idempotent(tmp_path, monkeypatch):
    _corpus(tmp_path, [{"id": "a", "published": "2099-01-01", "text": BODY, "status": "ok"}])
    _patch(monkeypatch, ScriptedLLM(_assessor))
    bf.backfill_themes(_profile(tmp_path), log=lambda *a: None)
    llm = ScriptedLLM(_assessor)
    _patch(monkeypatch, llm)
    assert bf.backfill_themes(_profile(tmp_path), log=lambda *a: None)["rows"] == 0
    assert llm.prompts == []


def test_draft_families_is_never_written_live(tmp_path, monkeypatch):
    """The list is the maintainer's: the draft always goes to families.draft.yaml."""
    _corpus(tmp_path, [{"id": "a", "published": "2099-01-01", "text": BODY, "status": "ok"}])
    _patch(monkeypatch, ScriptedLLM(_assessor))
    profile = _profile(tmp_path)
    bf.backfill_themes(profile, log=lambda *a: None)
    draft = ScriptedLLM(lambda p: {"families": [{"label": "Drafted", "description": "x"}]})
    monkeypatch.setattr(bf, "chat_model", lambda *a, **kw: draft)
    folder = profile["paths"].profile_dir("p")
    assert bf.draft_families(profile, log=lambda *a: None) == folder / "families.draft.yaml"
    assert "Theme of Title a (1)" in draft.prompts[0]
    assert not (folder / "families.yaml").exists()
    data = yaml.safe_load((folder / "families.draft.yaml").read_text())
    assert data["families"][0]["label"] == "Drafted"


def test_invalid_draft_writes_nothing(tmp_path, monkeypatch):
    _corpus(tmp_path, [{"id": "a", "published": "2099-01-01", "text": BODY, "status": "ok"}])
    _patch(monkeypatch, ScriptedLLM(_assessor))
    profile = _profile(tmp_path)
    bf.backfill_themes(profile, log=lambda *a: None)
    folder = profile["paths"].profile_dir("p")
    for reply in ({"families": []}, {"families": [{"label": "A"}, {"label": "a"}]},
                  {"nothing": 1}):
        monkeypatch.setattr(bf, "chat_model", lambda *a, **kw: ScriptedLLM(lambda p: reply))
        assert bf.draft_families(profile, log=lambda *a: None) is None
    assert not (folder / "families.draft.yaml").exists()


def test_backfill_refuses_without_embeddings(tmp_path, monkeypatch):
    """A history tagged with the usage fallback cannot be redone: do not start."""
    _corpus(tmp_path, [{"id": "a", "published": "2099-01-01", "text": BODY, "status": "ok"}])
    llm = ScriptedLLM(_assessor)
    _patch(monkeypatch, llm, embed=lambda *a, **k: None)
    assert bf.backfill_themes(_profile(tmp_path), log=lambda *a: None) == {"aborted": True}
    assert llm.prompts == []


def test_rerun_skips_rows_assessed_below_threshold(tmp_path, monkeypatch):
    _corpus(tmp_path, [{"id": "low", "published": "2099-01-01", "text": BODY, "status": "ok"},
                       {"id": "gone", "published": "2099-01-02", "text": "x", "status": "short"}])
    downloads = []
    _patch(monkeypatch, ScriptedLLM(_assessor))
    monkeypatch.setattr(bf, "_download_all",
                        lambda urls, m: downloads.append(urls) or [("failed", "")] * len(urls))
    bf.backfill_themes(_profile(tmp_path), log=lambda *a: None)
    llm = ScriptedLLM(_assessor)
    _patch(monkeypatch, llm)
    assert bf.backfill_themes(_profile(tmp_path), log=lambda *a: None)["rows"] == 1  # "gone"
    assert llm.prompts == [] and downloads == []    # `short` is final: never downloaded


def test_interrupted_backfill_keeps_what_it_scored(tmp_path, monkeypatch):
    db = _corpus(tmp_path, [{"id": "a", "published": "2099-01-01", "text": BODY, "status": "ok"},
                            {"id": "b", "published": "2099-01-02", "text": BODY, "status": "ok"}])

    def reply(prompt):
        if "Title b" in prompt:
            raise KeyboardInterrupt
        return _assessor(prompt)
    _patch(monkeypatch, ScriptedLLM(reply))
    try:
        bf.backfill_themes(_profile(tmp_path), log=lambda *a: None)
    except KeyboardInterrupt:
        pass
    with sqlite3.connect(db) as conn:
        row = conn.execute("SELECT score, themes_assessed_at IS NOT NULL FROM articles_corpus "
                           "WHERE id = 'a'").fetchone()
    assert row == (8.0, 1)


def test_draft_without_themes(tmp_path, monkeypatch):
    _corpus(tmp_path, [])
    _patch(monkeypatch, ScriptedLLM(_assessor))
    assert bf.draft_families(_profile(tmp_path), log=lambda *a: None) is None
