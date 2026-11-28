import sqlite3
import time
from difflib import SequenceMatcher
from pathlib import Path

from trendsonar.state import Article
from trendsonar.paths import profile_paths

# Text similarity threshold between two titles to consider them duplicates.
# 0.78 = 78% similarity — strict enough not to merge different articles, loose enough to
# catch slightly reworded titles of the same event.
SIMILARITY_THRESHOLD = 0.78


def make_dedup_node(profile: dict):
    """
    Creates the deduplication node for a given profile.
    Two levels of dedup:
      1. By ID (URL hash) in the SQLite database — articles already seen on previous days
      2. By text similarity of titles — duplicates within the current batch
    The `force` flag (set via --force on the CLI) bypasses the SQLite dedup to force a re-run.
    """
    db_path = profile_paths(profile).db(profile['name'])
    force = profile.get("force", False)  # True when launched with --force

    def dedup(state: dict) -> dict:
        """
        Filters out the articles already seen (via SQLite) then deduplicates similar titles
        within the current batch.

        This node NEVER marks articles as seen: `send` does it, and only after a successful
        email sending. Marking here would permanently lose today's articles if `filter`,
        `synthesize` or `send` failed afterwards — they would be filtered out on the next
        run without ever having been sent.
        """
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        articles: list[Article] = state["articles_raw"]
        try:
            _init_db(db_path)
            n_in = len(articles)

            # In --force mode, the SQLite dedup is bypassed (useful to test the pipeline)
            fresh = articles if force else _filter_seen(articles, db_path)
            n_already_seen = n_in - len(fresh)

            unique = _merge_duplicates(fresh)
            n_duplicates = len(fresh) - len(unique)
        except Exception as e:
            # Corrupted SQLite / full disk: let the raw articles through rather than kill the
            # run. The worst case is a duplicate in the digest, not a loss.
            errors.append(f"dedup: {e}")
            log_entry = {
                "node":       "dedup",
                "icon":       "❌",
                "summary":    f"dedup impossible ({e}) · {len(articles)} articles passed through as is",
                "duration_s": time.monotonic() - t0,
            }
            return {
                "articles_raw": articles,
                "errors":       errors,
                "run_log":      list(state.get("run_log", [])) + [log_entry],
            }

        force_note = " · --force mode (SQLite dedup bypassed)" if force else ""
        parts = [f"{n_in} → {len(unique)} articles"]
        if n_already_seen: parts.append(f"{n_already_seen} already seen")
        if n_duplicates:   parts.append(f"{n_duplicates} duplicates")
        if force_note:     parts.append(force_note.strip(" ·"))

        log_entry = {
            "node":       "dedup",
            "icon":       "🔄",
            "summary":    " · ".join(parts),
            "duration_s": time.monotonic() - t0,
        }
        run_log = list(state.get("run_log", [])) + [log_entry]
        return {"articles_raw": unique, "run_log": run_log}

    return dedup


def _init_db(db_path: Path):
    """
    Creates the seen_articles table if it does not exist.
    The `id` column is the sha256[:16] of the URL (stable and unique).
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS seen_articles (
                id      TEXT PRIMARY KEY,
                url     TEXT UNIQUE,
                title   TEXT,
                seen_at TEXT DEFAULT (datetime('now'))
            )
        """)


def _filter_seen(articles: list[Article], db_path: Path) -> list[Article]:
    """
    Filters out the articles whose ID is already in the database (already sent in a
    previous digest). IN query on all the IDs of the batch to avoid N individual queries.
    """
    if not articles:
        return []
    ids = [a["id"] for a in articles]
    with sqlite3.connect(db_path) as conn:
        placeholders = ",".join("?" * len(ids))
        seen = {row[0] for row in conn.execute(
            f"SELECT id FROM seen_articles WHERE id IN ({placeholders})", ids
        )}
    return [a for a in articles if a["id"] not in seen]


def _merge_duplicates(articles: list[Article]) -> list[Article]:
    """
    Removes duplicates in the current batch by comparing titles by text similarity.
    Greedy algorithm: the articles are walked in order and only those not too similar to an
    already kept article are kept.
    """
    kept: list[Article] = []
    for article in articles:
        title = article["title"].lower()
        if not any(
            SequenceMatcher(None, title, k["title"].lower()).ratio() > SIMILARITY_THRESHOLD
            for k in kept
        ):
            kept.append(article)
    return kept


def _mark_seen(articles: list[Article], db_path: Path):
    """
    Inserts the articles into the database so they are not reprocessed on the following days.
    INSERT OR IGNORE to handle possible race conditions without error.

    Called by the `send` node, never by `dedup`: an article is "seen" only once the digest
    has actually gone out (see the docstring of `dedup`).
    """
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            "INSERT OR IGNORE INTO seen_articles (id, url, title) VALUES (?, ?, ?)",
            [(a["id"], a["url"], a["title"]) for a in articles],
        )
