"""
The v2 storage (src/trendsonar/store.py): schema, migration from a v1 database, idempotence,
the window rule, exact-duplicate lookups, the week, and the analysis/vector/link helpers.
Every test works on a temporary SQLite file.
"""

import sqlite3

import pytest

from trendsonar import store

LONG = "word " * 400      # 2,000 characters: above the 1,500 minimum
SHORT = "word " * 100     # 500 characters: a brief


def _tables(db) -> set:
    with sqlite3.connect(db) as conn:
        return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


def _v1_db(path):
    """A database shaped like v1's: articles_corpus (with the later columns), the theme
    registry, seen_articles, the other v1 tables, and digest_audits."""
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE articles_corpus (id TEXT PRIMARY KEY, url TEXT UNIQUE, "
                  "title TEXT, source TEXT, summary TEXT, published TEXT, score REAL, "
                  "collected_at TEXT, full_text TEXT, brief TEXT, fetch_status TEXT, "
                  "fetched_at TEXT)")
        rows = [
            ("ok1", "https://www.a.com/x/?utm_source=rss", "Read", "A", "2026-11-20", LONG, "ok"),
            ("ok2", "https://b.com/y", "Undated", "B", None, LONG, "ok"),
            ("brief", "https://c.com/z", "Brief", "C", "2026-11-21", SHORT, "ok"),
            ("unread", "https://d.com/w", "Never read", "D", "2026-11-22", None, None),
            ("short", "https://e.com/v", "Short", "E", "2026-11-22", None, "short"),
        ]
        for aid, url, title, source, published, text, status in rows:
            c.execute("INSERT INTO articles_corpus (id, url, title, source, summary, "
                      "published, score, collected_at, full_text, fetch_status, fetched_at) "
                      "VALUES (?, ?, ?, ?, '', ?, 7, '2026-11-23 07:00:00', ?, ?, "
                      "'2026-11-23 07:01:00')", (aid, url, title, source, published, text,
                                                  status))
        for table in ("seen_articles", "themes", "article_themes", "theme_family",
                      "registry_meta", "background_docs", "model_rankings"):
            c.execute(f"CREATE TABLE {table} (id TEXT)")
        c.execute("CREATE TABLE digest_audits (id INTEGER PRIMARY KEY, overall REAL)")
        c.execute("INSERT INTO digest_audits (overall) VALUES (4)")


# ── schema ───────────────────────────────────────────────────────────────────

def test_new_database_has_the_v2_schema(tmp_path):
    db = tmp_path / "db" / "p.db"
    store.init_db(db)
    assert {"articles", "thesis_vectors", "similarity_links", "meta"} <= _tables(db)
    with sqlite3.connect(db) as c:
        cols = [r[1] for r in c.execute("PRAGMA table_info(articles)")]
    assert tuple(cols) == store.ARTICLE_COLUMNS
    assert store.get_meta(db, "schema_version") == "2"
    assert not store.backup_path(db).exists()    # nothing to back up


def test_init_db_is_idempotent(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.upsert_article(db, {"id": "a", "url": "https://x/a", "status": "ok"})
    store.set_meta(db, "last_sent", "2026-11-28")
    store.init_db(db)
    store.init_db(db)
    assert list(store.known_articles(db, ["a"])) == ["a"]
    assert store.get_meta(db, "last_sent") == "2026-11-28"


# ── migration from v1 ────────────────────────────────────────────────────────

def test_v1_migration(tmp_path):
    db = tmp_path / "p.db"
    _v1_db(db)
    store.init_db(db, min_chars=1500)

    # The backup is the v1 file as it was
    backup = store.backup_path(db)
    assert backup.name == "p.db.v1-backup"
    assert "articles_corpus" in _tables(backup) and "seen_articles" in _tables(backup)

    # v1 tables dropped, digest_audits kept with its rows
    tables = _tables(db)
    assert not set(store.V1_TABLES) & tables
    with sqlite3.connect(db) as c:
        assert c.execute("SELECT overall FROM digest_audits").fetchall() == [(4,)]
    assert store.get_meta(db, "schema_version") == "2"

    # Only the rows read in full and long enough are migrated, as status ok
    rows = store.known_articles(db, ["ok1", "ok2", "brief", "unread", "short"])
    assert sorted(rows) == ["ok1", "ok2"]
    ok1 = rows["ok1"]
    assert ok1["status"] == "ok" and ok1["origin"] == "rss" and ok1["date_known"] == 1
    assert ok1["full_text"] == LONG and ok1["length"] == len(LONG)
    assert ok1["text_hash"] == store.text_hash(LONG)
    assert ok1["canonical"] == "https://a.com/x"
    assert ok1["collected_at"] == "2026-11-23 07:00:00"
    assert ok1["read_at"] == "2026-11-23 07:01:00"
    assert ok1["theses"] == [] and ok1["analysed_at"] is None
    assert rows["ok2"]["date_known"] == 0      # no published date in v1


def test_v1_migration_runs_once_and_never_overwrites_the_backup(tmp_path):
    db = tmp_path / "p.db"
    _v1_db(db)
    store.init_db(db)
    backup = store.backup_path(db)
    backup.write_bytes(b"first backup")   # stands for the untouched v1 copy
    store.init_db(db)                     # already v2: no migration, backup kept
    assert backup.read_bytes() == b"first backup"


def test_a_failed_migration_is_redone_and_keeps_the_first_backup(tmp_path, monkeypatch):
    db = tmp_path / "p.db"
    _v1_db(db)

    def boom(conn, min_chars):
        raise sqlite3.OperationalError("disk full")
    monkeypatch.setattr(store, "_migrate_v1", boom)
    with pytest.raises(sqlite3.OperationalError):
        store.init_db(db)
    # Rolled back: the v1 tables are still there, no version written
    assert "articles_corpus" in _tables(db)
    assert store.get_meta(db, "schema_version") is None
    first_backup = store.backup_path(db).read_bytes()

    monkeypatch.undo()
    store.init_db(db)
    assert "articles_corpus" not in _tables(db)
    assert store.backup_path(db).read_bytes() == first_backup


def test_old_v1_database_without_fulltext_columns(tmp_path):
    """A v1 file from before full-text reading: nothing to migrate, tables dropped."""
    db = tmp_path / "p.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE articles_corpus (id TEXT, url TEXT, title TEXT)")
        c.execute("INSERT INTO articles_corpus VALUES ('a', 'https://x', 't')")
    store.init_db(db)
    assert "articles_corpus" not in _tables(db)
    assert store.known_articles(db, ["a"]) == {}


# ── window ───────────────────────────────────────────────────────────────────

def test_window_default_is_seven_days(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    assert store.window_start(db, "2026-12-05") == "2026-11-28"


def test_window_reaches_back_to_the_last_delivery(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.set_meta(db, "last_sent", "2026-11-20")
    assert store.window_start(db, "2026-12-05") == "2026-11-20"
    # A delivery more recent than 7 days does not shrink the window
    store.set_meta(db, "last_sent", "2026-12-03")
    assert store.window_start(db, "2026-12-05") == "2026-11-28"


def test_window_never_more_than_21_days(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.set_meta(db, "last_sent", "2026-09-01")
    assert store.window_start(db, "2026-12-05") == "2026-11-14"


def test_unreadable_last_sent_is_ignored(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.set_meta(db, "last_sent", "yesterday")
    assert store.window_start(db, "2026-12-05") == "2026-11-28"


# ── articles: upsert, duplicates, week ───────────────────────────────────────

def test_upsert_keeps_the_analysis_and_the_first_collection_date(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.upsert_article(db, {"id": "a", "url": "https://x/a", "status": "failed",
                              "collected_at": "2026-11-01T07:00:00", "date_known": True})
    store.upsert_article(db, {"id": "a", "url": "https://x/a", "status": "ok",
                              "full_text": LONG, "collected_at": "2026-11-08T07:00:00"})
    store.save_analysis(db, "a", {"summary": "S", "theses": [], "themes": ["t"],
                                  "kind": "news"}, "m", "en")
    store.upsert_article(db, {"id": "a", "url": "https://x/a", "title": "New title",
                              "unknown_key": 1})
    row = store.known_articles(db, ["a"])["a"]
    assert row["status"] == "ok" and row["title"] == "New title"
    assert row["collected_at"] == "2026-11-01T07:00:00"
    assert row["summary"] == "S" and row["themes"] == ["t"] and row["date_known"] == 1


def test_upsert_requires_id_and_url(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    with pytest.raises(ValueError):
        store.upsert_article(db, {"id": "a"})


def test_find_duplicate_by_canonical_url_and_by_text(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    h = store.text_hash(LONG)
    store.upsert_article(db, {"id": "orig", "url": "https://a.com/x", "canonical": "https://a.com/x",
                              "status": "ok", "text_hash": h, "collected_at": "1"})
    store.upsert_article(db, {"id": "dup", "url": "https://a.com/x?utm_source=1",
                              "canonical": "https://a.com/x", "status": "duplicate",
                              "duplicate_of": "orig", "collected_at": "2"})
    store.upsert_article(db, {"id": "down", "url": "https://b.com/y",
                              "canonical": "https://b.com/y", "status": "failed"})
    store.upsert_article(db, {"id": "brief", "url": "https://c.com/z",
                              "canonical": "https://c.com/z", "status": "short",
                              "text_hash": store.text_hash(SHORT)})
    assert store.find_duplicate(db, "https://a.com/x", None, "new") == "orig"
    assert store.find_duplicate(db, "https://a.com/x", None, "orig") is None   # itself
    assert store.find_duplicate(db, None, h, "new") == "orig"
    # A failed download is not a verdict; a short text is never a text duplicate
    assert store.find_duplicate(db, "https://b.com/y", None, "new") is None
    assert store.find_duplicate(db, None, store.text_hash(SHORT), "new") is None
    assert store.find_duplicate(db, "https://c.com/z", None, "new") == "brief"
    assert store.find_duplicate(db, None, None, "new") is None


def test_text_hash_ignores_spacing_case_and_quote_style():
    assert store.text_hash("L’IA “locale”\n\n gagne") == store.text_hash("l'ia \"locale\" gagne")
    assert store.text_hash("a b") != store.text_hash("a c")


def test_week_articles(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    for aid, published, status in (("old", "2026-11-27T23:00:00+00:00", "ok"),
                                   ("first", "2026-11-28", "ok"),
                                   ("last", "2026-12-04T08:00:00+00:00", "ok"),
                                   ("brief", "2026-12-01", "short"),
                                   ("dup", "2026-12-01", "duplicate")):
        store.upsert_article(db, {"id": aid, "url": f"https://x/{aid}", "status": status,
                                  "published": published, "full_text": LONG})
    store.save_analysis(db, "last", {"summary": "S", "theses": [{"text": "t", "quote": "q",
                                                                 "quote_ok": True}],
                                     "themes": ["a", "b"], "kind": "analysis"}, "m", "fr")
    week = store.week_articles(db, "2026-11-28")
    assert [a["id"] for a in week] == ["first", "last"]      # oldest first, status ok only
    assert week[0]["theses"] == [] and week[0]["full_text"] == LONG
    assert week[1]["theses"][0]["quote_ok"] is True and week[1]["themes"] == ["a", "b"]
    assert week[1]["analysis_lang"] == "fr"


# ── analysis, vectors, links ─────────────────────────────────────────────────

def test_pending_analysis(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    for aid, published, status in (("b", "2026-11-02", "ok"), ("a", "2026-11-01", "ok"),
                                   ("c", "2026-11-03", "short"), ("d", "2026-11-04", "ok")):
        store.upsert_article(db, {"id": aid, "url": f"https://x/{aid}", "status": status,
                                  "published": published})
    store.save_analysis(db, "d", {"summary": "s"}, "m", "en")
    assert [a["id"] for a in store.pending_analysis(db)] == ["a", "b"]
    assert [a["id"] for a in store.pending_analysis(db, ["b", "c", "d"])] == ["b"]
    assert store.pending_analysis(db, []) == []
    assert [a["id"] for a in store.pending_analysis(db, since="2026-11-02")] == ["b"]


def test_retry_candidates(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    for aid, published, status in (("f", "2026-11-20", "failed"), ("r", "2026-11-18", "refused"),
                                   ("o", "2026-11-20", "ok"), ("old", "2026-11-01", "failed")):
        store.upsert_article(db, {"id": aid, "url": f"https://x/{aid}", "status": status,
                                  "published": published, "source": "S"})
    rows = store.retry_candidates(db, "2026-11-14")
    assert [r["id"] for r in rows] == ["r", "f"]              # oldest first, only retries
    assert rows[0] == {"id": "r", "url": "https://x/r", "title": "", "source": "S",
                       "origin": "rss", "published": "2026-11-18", "date_known": True}


def test_missing_vectors(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    thesis = {"theses": [{"text": "t", "quote": "q", "quote_ok": True}]}
    for aid in ("with", "without", "nothesis", "unanalysed"):
        store.upsert_article(db, {"id": aid, "url": f"https://x/{aid}", "status": "ok",
                                  "published": "2026-11-01"})
    store.save_analysis(db, "with", thesis, "m", "en")
    store.save_analysis(db, "without", thesis, "m", "en")
    store.save_analysis(db, "nothesis", {"summary": "s"}, "m", "en")
    store.save_vectors(db, "with", [b"v"], "bge-m3")
    rows = store.missing_vectors(db)
    assert [r["id"] for r in rows] == ["without"] and rows[0]["theses"][0]["text"] == "t"


def test_vectors_and_links(tmp_path):
    db = tmp_path / "p.db"
    store.init_db(db)
    store.save_vectors(db, "a", [b"v0", b"v1"], "bge-m3")
    store.save_vectors(db, "b", [b"w0"], "bge-m3")
    store.save_vectors(db, "a", [b"n0"], "bge-m3")            # replaced, not appended
    assert store.all_vectors(db) == [("a", 0, b"n0"), ("b", 0, b"w0")]

    store.save_link(db, "a", 0, "b", 0, 0.81, "same_claim", "m")
    store.save_link(db, "a", 0, "b", 0, 0.81, "contrary", "m")  # judged again: replaced
    store.save_link(db, "c", 1, "b", 0, 0.72, "unrelated", "m")
    links = store.load_links(db, "a")
    assert len(links) == 1 and links[0]["verdict"] == "contrary"
    assert links[0]["cosine"] == pytest.approx(0.81) and links[0]["judged_at"]
    assert len(store.load_links(db)) == 2
