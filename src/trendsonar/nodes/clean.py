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

Retries: besides what this run collected, the node downloads again every article of the
base still `failed` or `refused` and published within the last store.WINDOW_MAX_DAYS (21)
days (store.retry_candidates), through the same code path. Without that, a download that
failed on the weekly run was never retried: the next window starts after it, so the feed
entry is not collected again. Their report rows carry `retry: True`. Not on a
`--no-collect` run, which must work on exactly the stored articles.

Resilience: the node never raises. A failure of the reading degrades the run (error + ❌
line) and the week is still loaded from the database; a failed or refused download is
retried on the next runs (up to 21 days after its publication), since its status is not
final.
"""

import time
from datetime import date, datetime, timedelta, timezone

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
            "cached": cached, "retry": bool(article.get("retry"))}


def clean_articles(collected: list, db_path, min_chars: int) -> tuple[list, dict]:
    """
    Read, classify and store the collected articles. Returns (clean_report, counts).

    `clean_report` has one row per collected article, in collection order: id, url, title,
    source, published, status, length, duplicate_of, cached, retry (True for an earlier
    failed download that this run did not collect, see retry_articles). `counts` =
    {status: n}, plus "cached" (number of articles reused without download) and "retry"
    (number of earlier failures tried again).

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
    # verdict; if its download failed, this one is retried with it on the next runs (status
    # failed, picked up by retry_articles even when the feed no longer lists it)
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
    counts: dict = {"cached": sum(1 for r in report if r["cached"]),
                    "retry": sum(1 for r in report if r["retry"])}
    for r in report:
        counts[r["status"]] = counts.get(r["status"], 0) + 1
    return report, counts


def retry_articles(db_path, run_date: str, collected: list) -> list:
    """
    The base's articles still to download (failed or refused) published within the last
    WINDOW_MAX_DAYS days that this run did not collect, flagged `retry: True` — in the
    shape of collected entries, so clean_articles treats them exactly like the others.
    """
    since = (date.fromisoformat(run_date[:10])
             - timedelta(days=store.WINDOW_MAX_DAYS)).isoformat()
    collected_ids = {a["id"] for a in collected}
    return [{**row, "summary": "", "retry": True}
            for row in store.retry_candidates(db_path, since)
            if row["id"] not in collected_ids]


def _summary(counts: dict, n: int, n_week: int, start: str, min_chars: int) -> str:
    """Run-log line: the counts per status, then the week."""
    parts = [f"{counts[s]} {s}" for s in STATUS_ORDER if counts.get(s)]
    line = f"{n} collected"
    if counts.get("retry"):
        line += f" + {counts['retry']} earlier failed download(s) tried again"
    if counts.get("cached"):
        line += f" ({counts['cached']} already read, not downloaded again)"
    if parts:
        line += " · " + ", ".join(parts)
    line += f" · ok = ≥{min_chars:,} chars"
    if counts.get("failed") or counts.get("refused"):
        line += (f" · failed/refused retried on the next runs (up to "
                 f"{store.WINDOW_MAX_DAYS} days after publication)")
    return line + f" · week: {n_week} articles read in full since {start}"


def make_clean_node(profile: dict):
    """Creates the clean node (see the module docstring)."""
    db_path = profile_paths(profile).db(profile["name"])
    min_chars = min_article_chars(profile["settings"]["pipeline"])
    no_collect = bool(profile.get("no_collect"))

    def clean(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        collected = state.get("collected") or []
        start = (state.get("window") or {}).get("start") or state.get("run_date", "")
        run_date = state.get("run_date") or date.today().isoformat()
        report, counts, failed = [], {}, None
        try:
            store.init_db(db_path, min_chars)
            # Earlier failed downloads, tried again with this run's articles. Not on a
            # --no-collect run: it must work on exactly what is stored.
            retries = [] if no_collect else retry_articles(db_path, run_date, collected)
            report, counts = clean_articles(collected + retries, db_path, min_chars)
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
                      f"{r['title']}{' (retry)' if r['retry'] else ''}")

        week, week_error = [], None
        try:
            week = store.week_articles(db_path, start)
            # Articles read in full for the first time on this run but published before
            # the window — an earlier failed download tried again, or a failed feed read
            # further back — join the week: otherwise they reached the similarity memory
            # but never a newsletter (independent review, 2026-12-05)
            in_week = {a["id"] for a in week}
            recovered = [r["id"] for r in report
                         if r["status"] == "ok" and not r["cached"] and r["id"] not in in_week
                         and str(r.get("published") or "")[:10] < start[:10]]
            if recovered:
                rows = store.known_articles(db_path, recovered)
                week = sorted([rows[i] for i in recovered if i in rows],
                              key=lambda a: str(a.get("published") or "")) + week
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
            # answering with private addresses — loud, like v1's read node. Judged on this
            # run's own articles: a site that stays down would otherwise make every run
            # with nothing new collected look like a network outage, for 21 days.
            fresh = [r for r in report if not r["cached"] and not r["retry"]]
            if fresh and all(r["status"] in store.RETRY_STATUSES for r in fresh):
                icon = "❌"
                errors.append(f"clean: none of the {len(fresh)} articles could be downloaded "
                              f"(failed or refused) — all retried on the next runs")
        return {"clean_report": report, "week": week, "errors": errors,
                "run_log": run_log + [{"node": "clean", "icon": icon, "summary": summary,
                                       "duration_s": time.monotonic() - t0}]}

    return clean
