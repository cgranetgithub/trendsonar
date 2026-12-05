"""
The clean node (v2, docs/v2-plan.md "Statuses"): replaces the dedup and read nodes.

For every article collected this run:

  1. Already in the base with a FINAL status (anything but failed/refused) → reused as it is,
     no download (`cached: true`). An article read once is never downloaded again.
  2. Same canonical URL as an article of the base, or as an earlier article of this run →
     `duplicate` (with `duplicate_of`), no download.
  3. Otherwise downloaded and extracted with the existing full-text helpers
     (fulltext._download_all → fetch_article, then gate_text: clean_extracted + length gate):
     ok / short / paywall / empty / blocked / failed / refused.
  4. An `ok` text whose sha256 (normalised) is the one of another article read in full —
     in the base or earlier in this run — → `duplicate`.

Only EXACT duplicates exist: two different articles on the same story are both kept (the
title-similarity dedup of v1 is gone). Every article is upserted into `articles`, its full
text only when it is `ok`. Then `state["week"]` = every status-ok article of the window
FROM THE DATABASE, so the articles read by earlier runs inside the window count too.

Resilience: the node never raises. A failure of the reading degrades the run (error + ❌
line) and the week is still loaded from the database; a failed or refused download is
retried on the next run, since its status is not final.
"""

import time
from datetime import datetime, timezone

from trendsonar import store
from trendsonar.nodes import fulltext
from trendsonar.nodes.fulltext import gate_text, min_article_chars
from trendsonar.nodes.search import canonical_url
from trendsonar.paths import profile_paths

# Order of the statuses in the run-log line and the report.
STATUS_ORDER = ("ok", "short", "paywall", "empty", "blocked", "duplicate", "failed", "refused")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _base_row(article: dict, collected_at: str) -> dict:
    """The collection columns of one article (what collect knows about it)."""
    return {
        "id": article["id"],
        "url": article["url"],
        "canonical": canonical_url(article["url"]),
        "title": article.get("title", ""),
        "source": article.get("source", ""),
        "origin": article.get("origin") or "rss",
        "published": article.get("published", ""),
        "date_known": bool(article.get("date_known", True)),
        "collected_at": collected_at,
    }


def _report_row(article: dict, status: str, length: int, duplicate_of, cached: bool) -> dict:
    return {"id": article["id"], "url": article["url"], "title": article.get("title", ""),
            "source": article.get("source", ""), "published": article.get("published", ""),
            "status": status, "length": int(length or 0), "duplicate_of": duplicate_of,
            "cached": cached}


def clean_articles(collected: list, db_path, min_chars: int) -> tuple[list, dict]:
    """
    Read, classify and store the collected articles. Returns (clean_report, counts).

    `clean_report` has one row per collected article, in collection order: id, url, title,
    source, published, status, length, duplicate_of, cached. `counts` = {status: n}, plus
    "cached" (number of articles reused without download).

    Downloads go through `fulltext._download_all`, looked up at call time (the tests replace
    it; the network is cut in the suite).
    """
    now = _now()
    known = store.known_articles(db_path, [a["id"] for a in collected])

    rows: dict = {}          # id -> report row
    to_store: list = []      # rows to upsert, in order
    to_fetch: list = []      # (article, base row) to download
    run_canonical: dict = {}  # canonical URL -> id of the first article of this run
    canonical_dups: list = []  # (article, base row, original id): same URL as one of this run

    for article in collected:
        if article["id"] in rows:
            continue   # the same entry twice: one article (collect should not give it)
        row = known.get(article["id"])
        if row and row.get("status") in store.FINAL_STATUSES:
            # Read once, never downloaded again — whatever the verdict was
            rows[article["id"]] = _report_row(article, row["status"], row.get("length"),
                                              row.get("duplicate_of"), True)
            continue
        base = _base_row(article, now)
        canonical = base["canonical"]
        original = run_canonical.get(canonical)
        if original:
            canonical_dups.append((article, base, original))
            rows[article["id"]] = None   # decided once the original is read
            continue
        dup_in_base = store.find_duplicate(db_path, canonical, None, article["id"])
        if dup_in_base:
            rows[article["id"]] = _report_row(article, "duplicate", 0, dup_in_base, False)
            to_store.append({**base, "status": "duplicate", "duplicate_of": dup_in_base,
                             "length": 0, "read_at": now})
            continue
        run_canonical[canonical] = article["id"]
        to_fetch.append((article, base))
        rows[article["id"]] = None

    # One batch of downloads, FETCH_WORKERS at a time (fulltext._download_all)
    results = fulltext._download_all([a["url"] for a, _ in to_fetch], min_chars) if to_fetch else []
    run_hashes: dict = {}    # text hash -> id of the first ok article of this run
    for (article, base), (status, text) in zip(to_fetch, results):
        status, cleaned = gate_text(status, text, min_chars)
        stored = {**base, "status": status, "length": len(cleaned), "read_at": now,
                  "full_text": None, "text_hash": None, "duplicate_of": None}
        duplicate_of = None
        if status == "ok":
            digest = store.text_hash(cleaned)
            duplicate_of = (run_hashes.get(digest)
                            or store.find_duplicate(db_path, None, digest, article["id"]))
            stored["text_hash"] = digest
            if duplicate_of:
                status = "duplicate"
                stored.update(status="duplicate", duplicate_of=duplicate_of)
            else:
                run_hashes[digest] = article["id"]
                stored["full_text"] = cleaned
        to_store.append(stored)
        rows[article["id"]] = _report_row(article, status, len(cleaned), duplicate_of, False)

    # Same canonical URL as an article of this run: a duplicate of it once it got a final
    # verdict; if its download failed, this one is retried with it next run (status failed)
    for article, base, original in canonical_dups:
        original_status = (rows.get(original) or {}).get("status")
        if original_status in store.FINAL_STATUSES:
            status, dup = "duplicate", original
        else:
            status, dup = "failed", None
        to_store.append({**base, "status": status, "duplicate_of": dup, "length": 0,
                         "read_at": now})
        rows[article["id"]] = _report_row(article, status, 0, dup, False)

    for stored in to_store:
        store.upsert_article(db_path, stored)

    report = [r for r in rows.values() if r is not None]
    counts: dict = {"cached": sum(1 for r in report if r["cached"])}
    for r in report:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return report, counts


def _summary(counts: dict, n: int, n_week: int, start: str, min_chars: int) -> str:
    """Run-log line: the counts per status, then the week."""
    parts = [f"{counts[s]} {s}" for s in STATUS_ORDER if counts.get(s)]
    line = f"{n} collected"
    if counts.get("cached"):
        line += f" ({counts['cached']} already read, not downloaded again)"
    if parts:
        line += " · " + ", ".join(parts)
    line += f" · ok = ≥{min_chars:,} chars"
    if counts.get("failed") or counts.get("refused"):
        line += " · failed/refused retried next run"
    return line + f" · week: {n_week} articles read in full since {start}"


def make_clean_node(profile: dict):
    """Creates the clean node (see the module docstring)."""
    db_path = profile_paths(profile).db(profile["name"])
    min_chars = min_article_chars(profile["settings"]["pipeline"])

    def clean(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        collected = state.get("collected") or []
        start = (state.get("window") or {}).get("start") or state.get("run_date", "")
        report, counts, failed = [], {}, None
        try:
            store.init_db(db_path, min_chars)
            report, counts = clean_articles(collected, db_path, min_chars)
        except Exception as e:
            # Whole step impossible (database locked, thread pool…): nothing is lost — the
            # articles not stored come back with the next collection.
            failed = f"clean: reading impossible — {e}"
            errors.append(failed)
            print(f"[clean] ❌ {failed}")

        # One line per article not kept, in the service log: lets the maintainer judge
        # where the threshold cuts and which sources are paywalled
        for r in report:
            if r["status"] != "ok" and not r["cached"]:
                print(f"[clean] {r['status']:<9} {r['length']:>6,} chars · {r['source']} · "
                      f"{r['title']}")

        week, week_error = [], None
        try:
            week = store.week_articles(db_path, start)
        except Exception as e:
            week_error = f"clean: the week could not be read from the database — {e}"
            errors.append(week_error)

        icon = "🧹"
        if failed or week_error:
            icon = "❌"
            summary = (failed or week_error) + f" · week: {len(week)} articles"
        else:
            summary = _summary(counts, len(collected), len(week), start, min_chars)
            # Every download failed or was refused: no network, a DNS outage, or a proxy
            # answering with private addresses — loud, like v1's read node
            fresh = [r for r in report if not r["cached"]]
            if fresh and all(r["status"] in store.RETRY_STATUSES for r in fresh):
                icon = "❌"
                errors.append(f"clean: none of the {len(fresh)} articles could be downloaded "
                              f"(failed or refused) — all retried on the next run")
        return {"clean_report": report, "week": week, "errors": errors,
                "run_log": run_log + [{"node": "clean", "icon": icon, "summary": summary,
                                       "duration_s": time.monotonic() - t0}]}

    return clean
