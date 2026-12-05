import hashlib
import html
import re
import time
from datetime import date, datetime, timedelta, timezone

import feedparser
import httpx

from trendsonar import store
from trendsonar.nodes.search import rss_source_identities, search_articles
from trendsonar.paths import profile_paths
from trendsonar.state import Article


def min_article_chars(pipeline: dict) -> int:
    """`pipeline.min_article_chars`, 1,500 when absent (same reader as fulltext's, which
    imports this module and cannot be imported back)."""
    return int(pipeline.get("min_article_chars", 1_500))


# Explicit User-Agent. httpx's default ("python-httpx/x.y") is refused with a 403 by
# several publishers (SecurityWeek, Silicon.fr, MIT Sloan Management Review...): before
# collect checked the HTTP status code, those error pages passed for empty "parsed"
# feeds. Measured on 2026-10-07: four sources come back with this header.
FEED_HEADERS = {
    "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) trendsonar/0.1 (+https://github.com/cgranetgithub/trendsonar)",
    "Accept": "application/rss+xml, application/atom+xml, application/xml;q=0.9, */*;q=0.8",
}


def make_collect_node(profile: dict):
    """
    Builds the collect node for a given profile.

    v2 (docs/v2-plan.md): the node first fixes the run's WINDOW (store.window_start: the
    last 7 days, widened back to the last delivery when a week was missed, never more than
    21 days), then keeps every feed entry published inside it. The per-source cap
    (`pipeline.max_articles_per_source`) applies AFTER the window filter, most recent
    first: a feed whose first entries are old must not lose its fresh ones to the cap.

    A feed that answers an error (HTTP error, unreadable content, timeout) is remembered in
    the database (store.feed_failures, with the first day its failed run could not read):
    on the next runs its entries are taken from that day rather than from the window start
    (never more than 21 days back), until its first successful fetch clears it. Otherwise a
    feed down on the day of the weekly run lost its whole week, since the next window
    starts after it.

    It fills:
      window          {"start", "end"} — read by clean (the week) and the report;
      collected       every kept entry: id, url, title, source, origin, published,
                      date_known, summary (the RSS excerpt, read by the accounts node);
      articles_raw    = collected (the accounts node reads this key);
      collect_report  per source {name, url, entries, in_window, kept, error, since} —
                      `since` is the day the source was read from when a previous failure
                      widened it, None otherwise (`in_window` then counts from `since`) —
                      and per search result {title, url, site, date, kept, reason}.

    No deduplication here except the exact one (the same entry id met twice, e.g. one
    article in two feeds of one outlet): the clean step drops exact duplicates against the
    base.
    """
    sources = profile["sources"]
    settings = profile["settings"]
    max_per_source = settings["pipeline"]["max_articles_per_source"]
    min_chars = min_article_chars(settings["pipeline"])
    db_path = profile_paths(profile).db(profile["name"]) if "name" in profile else None
    # Complementary search: active only if settings.yaml asks for it AND the profile
    # declares queries. Off by default: the pipeline stays the plain RSS-feed one.
    search_cfg = settings.get("search") or {}
    search_queries = profile.get("search_queries") or []
    search_on = bool(search_cfg.get("enabled")) and bool(search_queries)

    def collect(state: dict) -> dict:
        """
        Walks through every RSS source of the profile, fetching and parsing each feed.
        Per-source errors are caught individually so they do not block the rest.
        """
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        run_date = state.get("run_date") or date.today().isoformat()

        # The window. The database is created (or migrated from v1) here, the first node
        # that needs it. A broken database costs the widening, never the run: the window
        # falls back to the last 7 days.
        failures: dict = {}      # feed key -> first missed day (store.feed_failures)
        db_ok = False
        try:
            if db_path is None:
                raise ValueError("profile without a name: no database")
            store.init_db(db_path, min_chars)
            start = store.window_start(db_path, run_date)
            db_ok = True
            failures = store.feed_failures(db_path)
        except Exception as e:
            errors.append(f"collect: window from the database impossible ({e}) — last "
                          f"{store.WINDOW_DAYS} days used")
            start = (date.fromisoformat(run_date[:10])
                     - timedelta(days=store.WINDOW_DAYS)).isoformat()
        window = {"start": start, "end": run_date[:10]}
        search_report = {"enabled": search_on, "queries": list(search_queries) if search_on else [],
                         "results": [], "error": ""}

        # `run --no-collect`: no feed, no search — the run works on the week already stored
        # in the database. Used to compare models on exactly the same articles (two runs an
        # hour apart would otherwise see different feed entries).
        if profile.get("no_collect"):
            search_report["enabled"] = False
            return {"window": window, "collected": [], "articles_raw": [],
                    "collect_report": {"no_collect": True, "sources": [],
                                       "search": search_report},
                    "errors": errors,
                    "run_log": run_log + [{"node": "collect", "icon": "⏭️",
                                           "summary": (f"skipped (--no-collect): the week from "
                                                       f"the database only · window from {start}"),
                                           "duration_s": time.monotonic() - t0}]}

        articles: list = []      # kept entries, all sources
        every_entry: list = []   # every parsed entry, for the search's "covered by RSS" check
        source_rows: list = []
        seen_ids: set = set()
        repeated = 0
        failed_sources = []
        # Sources that answer but deliver no entry: emptied feed, moved feed, or an error
        # page served with a 200. Counted as "parsed", they used to stay silent forever.
        empty_sources = []
        widened = []             # "name since day" of the sources read from an older day
        before = dict(failures)  # to save the failures only when they changed
        # A failed feed is never read from earlier than this (same bound as the window)
        floor = (date.fromisoformat(run_date[:10])
                 - timedelta(days=store.WINDOW_MAX_DAYS)).isoformat()

        # A single HTTP client reused for all sources (performance)
        with httpx.Client(timeout=20, follow_redirects=True, headers=FEED_HEADERS) as client:
            for source in sources:
                key = source_key(source)
                # A feed that failed on an earlier run is read from the first day that run
                # missed, so its entries of the missed week are not lost
                src_start = start
                if key in failures:
                    src_start = max(min(start, failures[key]), floor)
                row = {"name": source["name"], "url": source.get("url", ""), "entries": 0,
                       "in_window": 0, "kept": 0, "error": "",
                       "since": src_start if src_start < start else None}
                source_rows.append(row)
                try:
                    entries = _fetch_feed(client, source)
                except Exception as e:
                    # Log the error but carry on with the other sources. Remember the first
                    # day this run could not read (kept when it already failed before).
                    errors.append(f"collect:{source['name']}:{e}")
                    failed_sources.append(source["name"])
                    row["error"] = str(e) or type(e).__name__
                    failures.setdefault(key, start)
                    continue
                # Answered: its missed days are read now, the failure is cleared
                failures.pop(key, None)
                if row["since"]:
                    widened.append(f"{source['name']} since {row['since']}")
                every_entry.extend(entries)
                # A widened feed gets one cap per week it covers: with the plain cap, a
                # busy week would push every entry of the missed days out
                cap = max_per_source
                if row["since"] and cap:
                    missed = (date.fromisoformat(start[:10])
                              - date.fromisoformat(src_start[:10])).days
                    cap = max_per_source * (1 + -(-missed // 7))
                in_window, kept = select_in_window(entries, src_start, cap)
                row.update(entries=len(entries), in_window=len(in_window))
                if not entries:
                    empty_sources.append(source["name"])
                for article in kept:
                    # The same entry in two feeds (two sections of one outlet): one article
                    if article["id"] in seen_ids:
                        repeated += 1
                        continue
                    seen_ids.add(article["id"])
                    articles.append(article)
                    row["kept"] += 1

        # Persist the failures (new ones, cleared ones). A database error costs the widening
        # of the next run, never this one.
        if db_ok and failures != before:
            try:
                store.save_feed_failures(db_path, failures)
            except Exception as e:
                errors.append(f"collect: failed feeds not recorded ({e}) — the next run "
                              f"reads them from its window start only")

        n_ok = len(sources) - len(failed_sources)
        n_in_window = sum(r["in_window"] for r in source_rows)
        n_entries = sum(r["entries"] for r in source_rows)
        # The names, not just the count: a dead source must be visible in the email
        err_note = ""
        if failed_sources:
            err_note = (f" · failed: {', '.join(failed_sources)} (read from the missed days "
                        f"on the next runs, up to {store.WINDOW_MAX_DAYS} days back)")
        if widened:
            err_note += f" · failed last time, read further back: {', '.join(widened)}"
        if empty_sources:
            err_note += f" · no entries: {', '.join(empty_sources)}"
        if repeated:
            err_note += f" · {repeated} entries met in two feeds counted once"
        run_log.append({
            "node":       "collect",
            "icon":       "⚠️" if failed_sources else "📡",
            "summary":    (f"{n_ok}/{len(sources)} sources parsed · {n_entries} entries, "
                           f"{n_in_window} published since {start} · {len(articles)} kept "
                           f"(≤ {max_per_source} per source){err_note}"),
            "duration_s": time.monotonic() - t0,
        })

        if search_on:
            found, search_entry, search_report = _run_search(
                search_cfg, search_queries, sources, every_entry, errors, start)
            for article in found:
                if article["id"] not in seen_ids:
                    seen_ids.add(article["id"])
                    articles.append(article)
            run_log.append(search_entry)

        return {"window": window, "collected": articles, "articles_raw": articles,
                "collect_report": {"no_collect": False, "sources": source_rows,
                                   "search": search_report},
                "errors": errors, "run_log": run_log}

    return collect


def source_key(source: dict) -> str:
    """Key of a feed in store.feed_failures: its URL, or its name when it has none."""
    return source.get("url") or source["name"]


def select_in_window(entries: list, start: str, cap: int) -> tuple[list, list]:
    """
    (entries published on or after `start`, those kept after the per-source cap).

    The cap keeps the MOST RECENT entries of the window: feeds are not always sorted, and
    a feed listing old posts first must not lose its fresh ones. Pure function. An entry
    without a date carries the run's collection time (see _fetch_feed), so it is in the
    window.

    Python's sort is stable, also with reverse=True: entries with the same date keep the
    feed's order. That is what keeps an undated feed right — all its entries carry the one
    collection time, the feed lists its newest first, so the cap keeps its FIRST entries.
    """
    in_window = [a for a in entries if (a.get("published") or "")[:10] >= start[:10]]
    newest_first = sorted(in_window, key=lambda a: a.get("published") or "", reverse=True)
    return in_window, newest_first[:cap]


def _run_search(cfg: dict, queries: list[str], feeds: list[dict],
                rss_articles: list[Article], errors: list[str],
                window_start: str | None = None) -> tuple[list[Article], dict, dict]:
    """
    Complementary SearXNG search, with clean degradation: whatever happens, the run
    carries on with the RSS feeds. Returns (articles found, log entry, search report) and
    appends errors to `errors` (the node's list, modified in place).

    The log line says where the articles come from and why some results were rejected:
    without it, a useless search could not be told apart from a broken one. The report
    lists every result with its verdict.
    """
    t0 = time.monotonic()
    report = {"enabled": True, "queries": list(queries), "results": [], "error": ""}
    try:
        found, stats, search_errors = search_articles(
            cfg, queries, rss_source_identities(feeds, rss_articles),
            window_start=window_start)
    except Exception as e:
        # Unexpected failure (bug, aberrant response): degrade as for a missing instance
        errors.append(f"search:{e}")
        report["error"] = str(e)
        found, stats, search_errors = [], None, []
    errors.extend(search_errors)

    if stats is None or stats["failed_queries"] == stats["queries"]:
        # Nothing answered: instance stopped, wrong URL, JSON API disabled...
        summary = (f"search unavailable ({cfg.get('base_url')}) · "
                   f"run continued with the RSS feeds only")
        icon = "⚠️"
        report["error"] = report["error"] or "; ".join(search_errors) or "search unavailable"
    else:
        report["results"] = stats.get("results", [])
        if search_errors:
            report["error"] = "; ".join(search_errors)
        rejected = [(stats["duplicate_url"], "duplicate URLs"),
                    (stats["covered_by_rss"], "already covered by our feeds"),
                    (stats["outside_window"], "published before the window"),
                    (stats["source_quota"], "per-domain quota"),
                    (stats["over_cap"], "over the total cap"),
                    (stats["excluded_domain"], "excluded domains"),
                    (stats["press_release"], "press releases")]
        rejected_note = ", ".join(f"{n} {label}" for n, label in rejected if n)
        ok_queries = stats["queries"] - stats["failed_queries"]
        # With one article per domain (max_per_source: 1), articles = distinct domains
        summary = (f"SearXNG search: {stats['kept']} articles outside the RSS feeds, out of "
                   f"{stats['candidates']} results from {ok_queries}/{stats['queries']} queries")
        if rejected_note:
            summary += f" · rejected: {rejected_note}"
        if stats["undated"]:
            summary += f" · {stats['undated']} undated (dated today)"
        if stats["suspended_engines"]:
            summary += f" · suspended engines: {', '.join(stats['suspended_engines'])}"
        # Some queries (but not all) failed: partial result, to flag without alarming
        icon = "⚠️" if stats["failed_queries"] else "🔎"

    return found, {"node": "collect", "icon": icon, "summary": summary,
                   "duration_s": time.monotonic() - t0}, report


def _fetch_feed(client: httpx.Client, source: dict,
                max_per_source: int | None = None) -> list[Article]:
    """
    Fetches an RSS/Atom feed and returns a list of normalized Articles.

    Every entry by default: the collect node filters on the window and caps afterwards
    (select_in_window). `max_per_source` keeps the first N entries of the feed, as the
    configurator's check on real articles (validate.py) still asks.
    """
    response = client.get(source["url"])
    # A 404 or a 403 is not an empty feed: without this line, the error page was parsed
    # as a feed with no entry and the source was counted "parsed" forever.
    response.raise_for_status()
    # The raw BYTES, not response.text: feedparser itself reads the encoding declared in the
    # XML prologue. With response.text, httpx first decoded according to the HTTP header, and
    # an ISO-8859-15 feed (Le Monde Informatique) ended up as "Cybersï¿œcuritï¿œ" in the
    # corpus — found by the digest evaluation of 2026-10-07.
    feed = feedparser.parse(response.content)
    # Unreadable content AND no entry: HTML page (Cloudflare, redirect to the home page)
    # served with a 200. A slightly malformed feed that delivers its entries is still accepted.
    if feed.bozo and not feed.entries:
        raise ValueError(f"unreadable feed ({type(feed.bozo_exception).__name__})")
    # GitHub release pages also publish pre-releases: "v0.33.3-rc2" and "v0.33.3" counted
    # as two articles, and clogged the local-ai corpus.
    is_release_feed = source["url"].rstrip("/").endswith("/releases.atom")

    articles = []
    # ONE collection time for every undated entry of the feed. It used to be taken inside
    # the loop: entries lower in the feed got later timestamps, so the newest-first cap of
    # select_in_window kept the feed's LAST entries forever (posts 19..12 of a 20-entry
    # undated feed, every run). With one shared time, the stable sort keeps the feed order.
    collected_at = datetime.now(timezone.utc).isoformat()
    entries = feed.entries if max_per_source is None else feed.entries[:max_per_source]
    for entry in entries:
        url = entry.get("link", "").strip()
        if not url:
            continue  # entry without a URL, unusable
        # The title AND the URL tag: Ollama titles its pre-releases like the final version
        # ("v0.40.0" for .../releases/tag/v0.40.0-rc5) — three "v0.40.0" in the local-ai
        # corpus on 2026-10-07, two of them release candidates.
        if is_release_feed and (_is_prerelease(entry.get("title", ""))
                                or _is_prerelease(url.rstrip("/").rsplit("/", 1)[-1])):
            continue
        published = _entry_date(entry)
        articles.append(Article(
            id=hashlib.sha256(url.encode()).hexdigest()[:16],  # stable ID based on the URL
            title=entry.get("title", "").strip(),
            url=url,
            source=source["name"],
            # No date in the feed: the collection time, flagged by date_known = False so the
            # report can say the date is a guess
            published=published or collected_at,
            # `ignore_summary: true` in sources.yaml: feed whose summary is parasitic text
            # (a professional-body feed repeated the box of a 2025 article under every post —
            # a business-watch digest cited it as a source dated September).
            summary="" if source.get("ignore_summary") else _extract_summary(entry),
            origin="rss",
            date_known=published is not None,
        ))
    return articles


# Pre-release suffixes as written by the tracked projects (v0.33.3-rc2, 2.0.0-beta.1,
# 2.0.0.dev3), plus the PEP 440 short form (1.2.0a1, 1.2.0b2). The short forms require a
# digit AFTER the letter: without that, "adds 70b models" would pass for a beta. llama.cpp
# tags ("b6789") are not preceded by any digit and pass.
_PRERELEASE = re.compile(
    r"\d[.-]?(?:rc|alpha|beta|dev|pre|preview)\.?\d*\b|\d(?:a|b)\d+\b", re.IGNORECASE)


def _is_prerelease(title: str) -> bool:
    """True if a GitHub release title designates a pre-release (rc, beta, alpha, dev...)."""
    return bool(_PRERELEASE.search(title))


def _parse_date(entry) -> str:
    """Publication date of an RSS entry (see _entry_date), or the current time if none."""
    return _entry_date(entry) or datetime.now(timezone.utc).isoformat()


def _entry_date(entry) -> str | None:
    """
    Extracts the publication date of an RSS entry, None when the feed gives none.

    Order: <published> (RSS pubDate, Atom published), then <updated>.
    GitHub Releases Atom feeds and Martin Fowler's blog only carry <updated>, which
    feedparser does not copy into published_parsed: 40% of the local-ai corpus was dated
    with the collection day (measured on 2026-10-07), and both the per-publication-day
    selection and the "over several weeks" reading were reasoning on wrong dates.
    """
    for field in ("published_parsed", "updated_parsed"):
        parsed = getattr(entry, field, None) or (entry.get(field) if hasattr(entry, "get") else None)
        if parsed:
            try:
                return datetime(*parsed[:6], tzinfo=timezone.utc).isoformat()
            except Exception:
                continue
    return None


def _extract_summary(entry) -> str:
    """
    Extracts the text summary of an RSS entry, stripping HTML tags.
    Truncated to 500 characters to stay within the LLM prompt limits.
    """
    raw = entry.get("summary", "") or entry.get("description", "")
    clean = re.sub(r"<[^>]+>", " ", raw)  # strips the HTML tags
    # Entities left after the tags are removed ("&amp;", "&#8217;"): decoded so that the
    # LLM and the digest read text, not escaped HTML
    clean = html.unescape(clean)
    # Notice added by WordPress at the end of every excerpt: "L'article X est apparu en
    # premier sur Y." (French WordPress wording, matched as is) — noise that repeats the
    # title and the site name.
    clean = _WP_FOOTER.sub("", clean)
    return re.sub(r"\s+", " ", clean).strip()[:500]


_WP_FOOTER = re.compile(r"L[’']article .{0,300}? est apparu en premier sur .{0,120}?\.?\s*$",
                        re.IGNORECASE | re.DOTALL)
