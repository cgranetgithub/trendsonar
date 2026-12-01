"""
Theme registry (trendsonar/themes.py): storage, shortlist by similarity, fallback without
embeddings. Embeddings are simulated with tiny hand-written vectors: no Ollama.
"""

import sqlite3
from array import array

from trendsonar import themes as th


def fake_embed(mapping):
    """Embeds a text as the vector of the first keyword it contains."""
    def embed(texts):
        out = []
        for t in texts:
            vec = next((v for k, v in mapping.items() if k in t), [0.0, 0.0, 1.0])
            out.append(th._normalise(vec))
        return out
    return embed


KEYWORDS = {"quantum": [1.0, 0.0, 0.0], "funding": [0.0, 1.0, 0.0]}


def test_tables_and_press_release_column(tmp_path):
    db = tmp_path / "p.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE articles_corpus (id TEXT PRIMARY KEY)")
    th.init_theme_tables(db)
    th.init_theme_tables(db)   # idempotent
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(articles_corpus)")}
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
    assert "press_release" in cols and {"themes", "article_themes"} <= tables


def test_shortlist_by_similarity(tmp_path):
    reg = th.ThemeRegistry(tmp_path / "p.db", fake_embed(KEYWORDS))
    q = reg.create("Post-quantum migration", "quantum crypto", "a1")
    f = reg.create("European funding", "funding rounds", "a2")
    assert reg.shortlist("Banks and quantum", "text", k=1) == [q]
    assert reg.shortlist("A funding round", "text", k=2)[0] == f
    assert reg.describe([q]) == f"{q}. Post-quantum migration — quantum crypto"


def test_registry_reloads_with_vectors_and_uses(tmp_path):
    db = tmp_path / "p.db"
    reg = th.ThemeRegistry(db, fake_embed(KEYWORDS))
    q = reg.create("Post-quantum migration", "quantum crypto", "a1")
    reg.assign("a1", [q, q])
    reg.assign("a1", [q])          # idempotent
    again = th.ThemeRegistry(db, fake_embed(KEYWORDS))
    assert len(again) == 1 and again.uses[q] == 1
    assert isinstance(again.vectors[q], array) and len(again.vectors[q]) == 3


def test_without_embeddings_shortlist_by_usage(tmp_path):
    reg = th.ThemeRegistry(tmp_path / "p.db", lambda texts: None)
    a = reg.create("Theme A", "", "x")
    b = reg.create("Theme B", "", "y")
    reg.assign("y", [b])
    reg.assign("z", [b])
    assert reg.shortlist("t", "text", k=2) == [b, a]
    assert reg.embedding_ok is False


def test_vectors_backfilled_when_embeddings_come_back(tmp_path):
    db = tmp_path / "p.db"
    reg = th.ThemeRegistry(db, lambda texts: None)
    q = reg.create("Post-quantum migration", "quantum crypto", "a1")
    assert q not in reg.vectors
    back = th.ThemeRegistry(db, fake_embed(KEYWORDS))
    assert q in back.vectors
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT embedding IS NOT NULL FROM themes").fetchone() == (1,)


def test_embed_texts_returns_none_when_ollama_is_down():
    assert th.embed_texts("http://127.0.0.1:9", "bge-m3", ["x"]) is None
    assert th.embed_texts("http://127.0.0.1:9", "bge-m3", []) == []


def test_same_label_returns_the_existing_theme(tmp_path):
    reg = th.ThemeRegistry(tmp_path / "p.db", lambda texts: None)
    a = reg.create("Post-quantum migration", "d", "x")
    assert reg.create("  post-QUANTUM migration ", "other", "y") == a
    assert len(reg) == 1


def test_embeddings_not_retried_after_a_failure(tmp_path):
    calls = []

    def flaky(texts):
        calls.append(texts)
        return None
    reg = th.ThemeRegistry(tmp_path / "p.db", flaky)
    reg.create("A", "", "x")
    reg.create("B", "", "y")
    reg.shortlist("t", "text")
    assert len(calls) == 1 and reg.embedding_ok is False


def test_vectors_of_another_dimension_are_recomputed(tmp_path):
    db = tmp_path / "p.db"
    reg = th.ThemeRegistry(db, fake_embed(KEYWORDS))          # 3 dimensions
    q = reg.create("Post-quantum migration", "quantum crypto", "a1")
    f = reg.create("European funding", "funding rounds", "a2")
    with sqlite3.connect(db) as conn:          # both made by an older 2-dim model
        conn.execute("UPDATE themes SET embedding = ?", (array("f", [1.0, 0.0]).tobytes(),))
    again = th.ThemeRegistry(db, fake_embed(KEYWORDS))
    assert len(again.vectors[f]) == 3 and len(again.vectors[q]) == 3


def test_theme_without_vector_stays_in_the_shortlist(tmp_path):
    state = {"up": True}

    def embed(texts):
        return fake_embed(KEYWORDS)(texts) if state["up"] else None
    reg = th.ThemeRegistry(tmp_path / "p.db", embed)
    q = reg.create("Post-quantum migration", "quantum crypto", "a1")
    reg.vectors.pop(q)                                          # as if its embed had failed
    reg.create("European funding", "funding rounds", "a2")
    assert q in reg.shortlist("A funding round", "text", k=2)
