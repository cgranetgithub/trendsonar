"""
The v2 storage: one SQLite file per profile (`<data>/db/<profile>.db`), see docs/v2-plan.md
"Storage".

Four tables:

  articles          every article the pipeline has met: where it comes from, when it was
                    published, what reading it gave (status, length, text hash), its full text
                    when it was read in full (status `ok`), and — once the analyse step ran —
                    its summary, theses, themes and kind. It is both the cache of the clean
                    step (an article read once is never downloaded again) and the memory the
                    similarity step matches the week against.
  thesis_vectors    one bge-m3 vector per thesis of an analysed article.
  similarity_links  the judged pairs (week thesis, older thesis): a pair is judged once.
  meta              key/value: `schema_version`, `last_sent` (date of the last successful
                    non-dry-run delivery, which sets the start of the next window) and
                    `feed_failures` (feeds that answered an error, see feed_failures).

`digest_audits` (audit.init_audit_db) lives in the same file and is left alone.

Every helper opens its own short-lived connection, like the rest of the code base: the
nodes run one after the other, nothing holds a connection across a node.

Migration from v1 (`init_db`): a database that still has `articles_corpus` and no
`schema_version` is first copied to `<name>.db.v1-backup` (never overwritten), its articles
read in full are moved into `articles`, and the v1 tables are dropped. One transaction: a
migration that fails halfway leaves the v1 tables in place and is simply redone next run.
"""

import hashlib
import json
import re
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

SCHEMA_VERSION = 2

# The window looks back at least this many days, and never more than WINDOW_MAX_DAYS even
# when the last delivery is older (a profile left off for two months must not read two
# months of feeds on its first run back). See window_start.
WINDOW_DAYS = 7
WINDOW_MAX_DAYS = 21

# Statuses of the clean step (docs/v2-plan.md "Statuses"). A FINAL status is never
# downloaded again; `failed` and `refused` are retried on the next runs, as long as the
# article was published less than WINDOW_MAX_DAYS ago (retry_candidates).
FINAL_STATUSES = ("ok", "short", "paywall", "empty", "blocked", "duplicate")
RETRY_STATUSES = ("failed", "refused")

# Columns written by the analyse step (and wiped by the Claude seed, llm.py).
ANALYSIS_COLUMNS = ("summary", "theses", "themes", "kind",
                    "analysis_lang", "analysis_model", "analysed_at")

# Columns stored as JSON text and decoded when read.
JSON_COLUMNS = ("theses", "themes")

# Tables of v1, dropped by the migration once their useful rows are copied.
V1_TABLES = ("articles_corpus", "seen_articles", "themes", "article_themes", "theme_family",
             "registry_meta", "background_docs", "model_rankings")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS articles (
  id            TEXT PRIMARY KEY,   -- sha256(url)[:16], as collect's Article.id
  url           TEXT NOT NULL,
  canonical     TEXT,               -- search.canonical_url(url)
  title         TEXT,
  source        TEXT,
  origin        TEXT,               -- 'rss' | 'search'
  published     TEXT,               -- ISO date or datetime
  date_known    INTEGER,            -- 1 = date from the feed/search result, 0 = collection date
  collected_at  TEXT,
  status        TEXT,               -- see FINAL_STATUSES / RETRY_STATUSES
  length        INTEGER,            -- cleaned text length (also for short/paywall)
  text_hash     TEXT,
  duplicate_of  TEXT,
  full_text     TEXT,               -- only for status 'ok'
  read_at       TEXT,
  summary       TEXT,
  theses        TEXT,               -- JSON [{"text", "quote", "quote_ok"}]
  themes        TEXT,               -- JSON ["..."]
  kind          TEXT,
  analysis_lang TEXT,
  analysis_model TEXT,
  analysed_at   TEXT
);
CREATE INDEX IF NOT EXISTS articles_canonical ON articles (canonical);
CREATE INDEX IF NOT EXISTS articles_text_hash ON articles (text_hash);
CREATE INDEX IF NOT EXISTS articles_published ON articles (published);
CREATE TABLE IF NOT EXISTS thesis_vectors (
  article_id TEXT, idx INTEGER, model TEXT, vector BLOB,
  PRIMARY KEY (article_id, idx)
);
CREATE TABLE IF NOT EXISTS similarity_links (
  article_id TEXT, idx INTEGER, other_id TEXT, other_idx INTEGER,
  cosine REAL, verdict TEXT, model TEXT, judged_at TEXT,
  PRIMARY KEY (article_id, idx, other_id, other_idx)
);
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
"""

# Every column of `articles`, in schema order (used to filter what upsert_article accepts).
ARTICLE_COLUMNS = ("id", "url", "canonical", "title", "source", "origin", "published",
                   "date_known", "collected_at", "status", "length", "text_hash",
                   "duplicate_of", "full_text", "read_at") + ANALYSIS_COLUMNS


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _tables(conn) -> set[str]:
    return {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}


# ── Text identity ────────────────────────────────────────────────────────────

def normalise_text(text: str) -> str:
    """
    Comparable form of an article's text for the exact-duplicate check: typographic quotes
    and apostrophes unified, whitespace collapsed, lowercase. Two copies of one article
    served with different line breaks or quote styles get the same hash.
    """
    text = (text or "").replace("’", "'").replace("‘", "'")
    text = re.sub(r"[“”«»]", '"', text)
    return re.sub(r"\s+", " ", text).strip().lower()


def text_hash(text: str) -> str:
    """sha256 (hex) of the normalised text. Pure function."""
    return hashlib.sha256(normalise_text(text).encode("utf-8")).hexdigest()


# ── Schema and migration ─────────────────────────────────────────────────────

def init_db(db_path, min_chars: int = 1500) -> None:
    """
    Create the v2 tables if missing and migrate a v1 database in place. Idempotent: a v2
    database is left as it is (CREATE IF NOT EXISTS, and the migration only runs while
    `schema_version` is absent).

    `min_chars` is `pipeline.min_article_chars`: only v1 texts at least that long are
    migrated (the shorter ones were briefs, never given to the writer).
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Look before touching anything: the backup must be the v1 file as it was.
    needs_migration = False
    if db_path.exists():
        with sqlite3.connect(db_path) as conn:
            tables = _tables(conn)
            version = None
            if "meta" in tables:
                row = conn.execute("SELECT value FROM meta WHERE key = 'schema_version'").fetchone()
                version = row[0] if row else None
        conn.close()
        needs_migration = "articles_corpus" in tables and version is None
        if needs_migration:
            _backup_v1(db_path)

    # isolation_level=None + explicit BEGIN/COMMIT: the migration (copy, drops, version) is
    # one transaction. Python's implicit transactions do not cover DDL reliably.
    conn = sqlite3.connect(db_path, isolation_level=None)
    try:
        conn.executescript(_SCHEMA)
        has_version = conn.execute(
            "SELECT 1 FROM meta WHERE key = 'schema_version'").fetchone()
        if not has_version:
            conn.execute("BEGIN")
            try:
                if needs_migration:
                    _migrate_v1(conn, min_chars)
                conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES "
                             "('schema_version', ?)", (str(SCHEMA_VERSION),))
                conn.execute("COMMIT")
            except Exception:
                conn.execute("ROLLBACK")
                raise
    finally:
        conn.close()


def backup_path(db_path) -> Path:
    """`<name>.db.v1-backup` next to the database."""
    db_path = Path(db_path)
    return db_path.with_name(db_path.name + ".v1-backup")


def _backup_v1(db_path: Path) -> None:
    """
    Copy the v1 database before the migration drops its tables. Never overwrites an
    existing backup: if a first migration attempt failed after the backup was made, the
    backup already holds the untouched v1 file. SQLite's backup API gives a consistent copy
    even while another process reads the file.
    """
    target = backup_path(db_path)
    if target.exists():
        return
    src = sqlite3.connect(db_path)
    dst = sqlite3.connect(target)
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()


def _migrate_v1(conn, min_chars: int) -> None:
    """
    Copy the v1 articles read in full into `articles` (status ok), then drop the v1 tables.
    Runs inside the caller's transaction.

    Rows never read in full are not migrated: an article that comes back in a feed is simply
    read again. Old databases may lack some columns (they were added over the months): the
    SELECT is built from the columns that exist.
    """
    cols = {r[1] for r in conn.execute("PRAGMA table_info(articles_corpus)")}
    if {"full_text", "fetch_status"} <= cols:
        def col(name):
            return name if name in cols else "NULL"
        rows = conn.execute(
            f"SELECT id, url, {col('title')}, {col('source')}, {col('published')}, "
            f"{col('collected_at')}, full_text, {col('fetched_at')} FROM articles_corpus "
            f"WHERE fetch_status = 'ok' AND full_text IS NOT NULL AND length(full_text) >= ?",
            (min_chars,)).fetchall()
        from trendsonar.nodes.search import canonical_url
        for (aid, url, title, source, published, collected_at, full_text, read_at) in rows:
            if not url:
                continue
            conn.execute(
                "INSERT OR IGNORE INTO articles (id, url, canonical, title, source, origin, "
                "published, date_known, collected_at, status, length, text_hash, full_text, "
                "read_at) VALUES (?, ?, ?, ?, ?, 'rss', ?, ?, ?, 'ok', ?, ?, ?, ?)",
                (aid, url, canonical_url(url), title, source, published,
                 1 if published else 0, collected_at, len(full_text), text_hash(full_text),
                 full_text, read_at))
    tables = _tables(conn)
    for table in V1_TABLES:
        if table in tables:
            conn.execute(f"DROP TABLE {table}")


# ── meta ─────────────────────────────────────────────────────────────────────

def get_meta(db_path, key: str, default=None):
    """Value of a meta key, or `default`."""
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    conn.close()
    return row[0] if row else default


def set_meta(db_path, key: str, value) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, str(value)))
    conn.close()


def window_start(db_path, run_date: str) -> str:
    """
    First publication day of the run's window (YYYY-MM-DD).

    start = min(run_date − 7 days, last_sent), never earlier than run_date − 21 days.
    `last_sent` is the date of the last successful non-dry-run delivery: a weekly run that
    failed (or a skipped week) widens the next window so no week is lost, up to three weeks.
    Without `last_sent` (first run, dry-runs only) the window is the last 7 days.
    """
    run_day = date.fromisoformat(run_date[:10])
    start = run_day - timedelta(days=WINDOW_DAYS)
    last_sent = get_meta(db_path, "last_sent")
    if last_sent:
        try:
            start = min(start, date.fromisoformat(str(last_sent)[:10]))
        except ValueError:
            pass   # an unreadable value is ignored, never fatal
    return max(start, run_day - timedelta(days=WINDOW_MAX_DAYS)).isoformat()


def feed_failures(db_path) -> dict:
    """
    {feed key: first missed day (YYYY-MM-DD)} for the feeds whose last fetch failed.

    The key is the feed URL (the name when a source has none); the day is the START of the
    window of the first run where the feed failed, i.e. the oldest entries that run could
    not read. collect reads such a feed from that day on its next runs (never more than
    WINDOW_MAX_DAYS back) and drops the key at its first successful fetch. Without this, a
    feed down on the day of the weekly run lost its whole week: the next window starts
    after it. An unreadable value is treated as empty, never fatal.
    """
    raw = get_meta(db_path, "feed_failures")
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(data, dict):
        return {}
    # Keep only well-formed entries: a hand-edited value must not break collect
    out = {}
    for key, day in data.items():
        try:
            out[str(key)] = date.fromisoformat(str(day)[:10]).isoformat()
        except ValueError:
            continue
    return out


def save_feed_failures(db_path, failures: dict) -> None:
    """Replace the `feed_failures` meta value (see feed_failures)."""
    set_meta(db_path, "feed_failures", json.dumps(failures, sort_keys=True))


# ── articles ─────────────────────────────────────────────────────────────────

def _decode(row: sqlite3.Row) -> dict:
    """A row of `articles` as a dict, JSON columns decoded ([] when absent or unreadable)."""
    out = dict(row)
    for column in JSON_COLUMNS:
        if column in out:
            try:
                out[column] = json.loads(out[column]) if out[column] else []
            except ValueError:
                out[column] = []
    return out


def known_articles(db_path, ids) -> dict:
    """{id: row} for the given ids already in the base (the clean step's cache)."""
    ids = list(dict.fromkeys(ids))
    if not ids:
        return {}
    out = {}
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        # chunks: SQLite caps the number of bound parameters
        for i in range(0, len(ids), 500):
            chunk = ids[i:i + 500]
            marks = ",".join("?" * len(chunk))
            for row in conn.execute(f"SELECT * FROM articles WHERE id IN ({marks})", chunk):
                out[row["id"]] = _decode(row)
    conn.close()
    return out


def find_duplicate(db_path, canonical: str | None, text_hash: str | None,
                   exclude_id: str) -> str | None:
    """
    Id of another article of the base that is an exact duplicate, or None.

    - same canonical URL as an article with a final verdict (a failed or refused download
      is not a verdict: its own retry decides);
    - or same text hash as an article read in full (status ok).
    Rows already marked `duplicate` are never returned: a duplicate points at the original.
    """
    with sqlite3.connect(db_path) as conn:
        row = None
        if canonical:
            row = conn.execute(
                "SELECT id FROM articles WHERE canonical = ? AND id != ? "
                "AND status NOT IN ('failed', 'refused', 'duplicate') "
                "ORDER BY collected_at LIMIT 1", (canonical, exclude_id)).fetchone()
        if row is None and text_hash:
            row = conn.execute(
                "SELECT id FROM articles WHERE text_hash = ? AND id != ? AND status = 'ok' "
                "ORDER BY collected_at LIMIT 1", (text_hash, exclude_id)).fetchone()
    conn.close()
    return row[0] if row else None


def retry_candidates(db_path, since: str) -> list[dict]:
    """
    Articles of the base whose download is still to retry (status failed or refused)
    published on or after `since` (YYYY-MM-DD), oldest first — the collection columns only
    (id, url, title, source, origin, published, date_known), the shape collect gives.

    The clean step reads them again even when this run did not collect them: an article
    published before the new window (the feed moved on, or the window started after it)
    would otherwise never be retried. `since` is run date − WINDOW_MAX_DAYS: past that, an
    article is too old to matter and its status stays as it is.
    """
    marks = ",".join("?" * len(RETRY_STATUSES))
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            f"SELECT id, url, title, source, origin, published, date_known FROM articles "
            f"WHERE status IN ({marks}) AND substr(published, 1, 10) >= ? "
            f"ORDER BY published, id", (*RETRY_STATUSES, since[:10])).fetchall()
    conn.close()
    out = []
    for r in rows:
        row = dict(r)
        row["title"] = row["title"] or ""
        row["source"] = row["source"] or ""
        row["origin"] = row["origin"] or "rss"
        row["published"] = row["published"] or ""
        # NULL (never written) counts as known, like collect's default
        row["date_known"] = True if row["date_known"] is None else bool(row["date_known"])
        out.append(row)
    return out


def upsert_article(db_path, row: dict) -> None:
    """
    Insert an article or update the columns given in `row` (unknown keys are ignored).

    Columns absent from `row` keep their stored value — the analysis of an article is never
    wiped by a later collection. `collected_at` keeps its first value. JSON columns may be
    given as Python lists.
    """
    data = {k: v for k, v in row.items() if k in ARTICLE_COLUMNS}
    if "id" not in data or "url" not in data:
        raise ValueError("upsert_article needs at least id and url")
    for column in JSON_COLUMNS:
        if column in data and not isinstance(data[column], (str, type(None))):
            data[column] = json.dumps(data[column], ensure_ascii=False)
    if "date_known" in data and data["date_known"] is not None:
        data["date_known"] = 1 if data["date_known"] else 0
    columns = list(data)
    updates = ", ".join(
        f"{c} = COALESCE(articles.{c}, excluded.{c})" if c == "collected_at"
        else f"{c} = excluded.{c}"
        for c in columns if c != "id")
    sql = (f"INSERT INTO articles ({', '.join(columns)}) "
           f"VALUES ({', '.join('?' * len(columns))}) "
           f"ON CONFLICT(id) DO UPDATE SET {updates}")
    with sqlite3.connect(db_path) as conn:
        conn.execute(sql, [data[c] for c in columns])
    conn.close()


def week_articles(db_path, start: str) -> list[dict]:
    """
    The articles read in full (status ok) published on or after `start` (YYYY-MM-DD), oldest
    first — those of this run AND those read by earlier runs inside the window. Every
    column, `theses` and `themes` decoded.
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM articles WHERE status = 'ok' AND substr(published, 1, 10) >= ? "
            "ORDER BY published, id", (start[:10],)).fetchall()
    conn.close()
    return [_decode(r) for r in rows]


# ── analysis ─────────────────────────────────────────────────────────────────

def pending_analysis(db_path, ids=None, since: str | None = None) -> list[dict]:
    """
    Articles read in full and not analysed yet, oldest publication first; restricted to
    `ids` when given, and to articles published on or after `since` (YYYY-MM-DD) when given.
    The analyse node passes run date − WINDOW_MAX_DAYS: an article whose analysis failed is
    retried on the next runs even once it has left the week. The backfill passes neither
    (the whole base).
    """
    sql = "SELECT * FROM articles WHERE status = 'ok' AND analysed_at IS NULL"
    params: list = []
    if ids is not None:
        ids = list(ids)
        if not ids:
            return []
        sql += f" AND id IN ({','.join('?' * len(ids))})"
        params = ids
    if since:
        sql += " AND substr(published, 1, 10) >= ?"
        params = [*params, since[:10]]
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql + " ORDER BY published, id", params).fetchall()
    conn.close()
    return [_decode(r) for r in rows]


def save_analysis(db_path, article_id: str, analysis: dict, model: str, lang: str) -> None:
    """
    Store the analysis of one article. `analysis` = {"summary", "theses": [{"text", "quote",
    "quote_ok"}], "themes", "kind"}. Committed at once: an interrupted backfill resumes.
    """
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "UPDATE articles SET summary = ?, theses = ?, themes = ?, kind = ?, "
            "analysis_lang = ?, analysis_model = ?, analysed_at = ? WHERE id = ?",
            (analysis.get("summary", ""),
             json.dumps(analysis.get("theses") or [], ensure_ascii=False),
             json.dumps(analysis.get("themes") or [], ensure_ascii=False),
             analysis.get("kind", ""), lang, model, _now(), article_id))
    conn.close()


def save_vectors(db_path, article_id: str, vectors: list[bytes], model: str) -> None:
    """Replace the thesis vectors of one article (index = position of the thesis)."""
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM thesis_vectors WHERE article_id = ?", (article_id,))
        conn.executemany(
            "INSERT INTO thesis_vectors (article_id, idx, model, vector) VALUES (?, ?, ?, ?)",
            [(article_id, i, model, v) for i, v in enumerate(vectors)])
    conn.close()


def missing_vectors(db_path) -> list[dict]:
    """
    Articles analysed with at least one thesis but with no stored vector (the embedding
    model was unreachable when they were analysed), any date, oldest first:
    [{"id", "title", "theses", ...}] (every column, theses decoded).

    thesis_refs needs a vector: without a second embedding pass these theses would be gone
    from the similarity memory for good (analysed_at is set, so the analysis itself is
    never redone). Re-embedding costs one /api/embed call per article.
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT id, title, source, published, theses FROM articles a "
            "WHERE analysed_at IS NOT NULL AND theses IS NOT NULL AND theses NOT IN ('', '[]') "
            "AND NOT EXISTS (SELECT 1 FROM thesis_vectors v WHERE v.article_id = a.id) "
            "ORDER BY published, id").fetchall()
    conn.close()
    # Unreadable JSON decodes to []: nothing to embed, skipped
    return [r for r in (_decode(row) for row in rows) if r["theses"]]


def all_vectors(db_path) -> list[tuple[str, int, bytes]]:
    """Every stored thesis vector: (article_id, idx, vector bytes)."""
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT article_id, idx, vector FROM thesis_vectors ORDER BY article_id, idx"
        ).fetchall()
    conn.close()
    return [(a, i, bytes(v)) for a, i, v in rows]


# ── similarity links ─────────────────────────────────────────────────────────

def save_link(db_path, article_id: str, idx: int, other_id: str, other_idx: int,
              cosine: float, verdict: str, model: str) -> None:
    """Store (or replace) the judged verdict of one pair of theses."""
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT OR REPLACE INTO similarity_links (article_id, idx, other_id, other_idx, "
            "cosine, verdict, model, judged_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (article_id, idx, other_id, other_idx, cosine, verdict, model, _now()))
    conn.close()


def load_links(db_path, article_id: str | None = None) -> list[dict]:
    """The judged pairs, all of them or those of one (week) article."""
    sql = "SELECT * FROM similarity_links"
    params: tuple = ()
    if article_id is not None:
        sql += " WHERE article_id = ?"
        params = (article_id,)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(sql + " ORDER BY article_id, idx, other_id, other_idx",
                            params).fetchall()
    conn.close()
    return [dict(r) for r in rows]


def thesis_refs(db_path) -> list[dict]:
    """
    Every stored thesis that has a vector, with what the similarity step needs about its
    article — no full text, so the whole history fits in memory: [{"article_id", "idx",
    "text", "vector", "source", "published", "kind", "title", "url"}].
    """
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT a.id, a.title, a.source, a.url, a.published, a.kind, a.theses, "
            "v.idx, v.vector FROM thesis_vectors v JOIN articles a ON a.id = v.article_id "
            "WHERE a.analysed_at IS NOT NULL ORDER BY a.id, v.idx").fetchall()
    conn.close()
    out = []
    for r in rows:
        try:
            theses = json.loads(r["theses"]) if r["theses"] else []
        except ValueError:
            theses = []
        if r["idx"] >= len(theses):
            continue  # a vector without its thesis (should not happen): skipped
        out.append({"article_id": r["id"], "idx": r["idx"],
                    "text": theses[r["idx"]].get("text") or "", "vector": bytes(r["vector"]),
                    "source": r["source"] or "", "published": r["published"] or "",
                    "kind": r["kind"] or "", "title": r["title"] or "", "url": r["url"] or ""})
    return out
