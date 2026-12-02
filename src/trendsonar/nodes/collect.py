import hashlib
import html
import re
import time
from datetime import datetime, timezone

import feedparser
import httpx

from trendsonar.nodes.search import rss_source_identities, search_articles
from trendsonar.state import Article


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
    Reads the list of RSS sources from the profile and the max number of articles per source.
    Returns a LangGraph-compatible function (takes state, returns dict).
    """
    sources = profile["sources"]
    max_per_source = profile["settings"]["pipeline"]["max_articles_per_source"]
    # Complementary search: active only if settings.yaml asks for it AND the profile
    # declares queries. Off by default: the pipeline stays the plain RSS-feed one.
    search_cfg = profile["settings"].get("search") or {}
    search_queries = profile.get("search_queries") or []
    search_on = bool(search_cfg.get("enabled")) and bool(search_queries)

    def collect(state: dict) -> dict:
        """
        Walks through every RSS source of the profile, fetching and parsing each feed.
        Per-source errors are caught individually so they do not block the rest.
        """
        t0 = time.monotonic()
        articles = []
        errors = list(state.get("errors", []))
        # `run --no-collect`: no feed, no search — the run works on the corpus already
        # stored. Used to compare models on exactly the same articles (two runs an hour
        # apart would otherwise see different feed entries).
        if profile.get("no_collect"):
            return {"articles_raw": [], "errors": errors, "run_log": list(
                state.get("run_log", [])) + [{"node": "collect", "icon": "⏭️",
                                              "summary": "skipped (--no-collect): stored corpus only",
                                              "duration_s": 0.0}]}
        failed_sources = []
        # Sources that answer but deliver no entry: emptied feed, moved feed, or an error
        # page served with a 200. Counted as "parsed", they used to stay silent forever.
        empty_sources = []

        # A single HTTP client reused for all sources (performance)
        with httpx.Client(timeout=20, follow_redirects=True, headers=FEED_HEADERS) as client:
            for source in sources:
                try:
                    fetched = _fetch_feed(client, source, max_per_source)
                    articles.extend(fetched)
                    if not fetched:
                        empty_sources.append(source["name"])
                except Exception as e:
                    # Log the error but carry on with the other sources
                    errors.append(f"collect:{source['name']}:{e}")
                    failed_sources.append(source["name"])

        n_ok = len(sources) - len(failed_sources)
        # The names, not just the count: a dead source must be visible in the email
        err_note = f" · failed: {', '.join(failed_sources)}" if failed_sources else ""
        if empty_sources:
            err_note += f" · no entries: {', '.join(empty_sources)}"
        log_entry = {
            "node":       "collect",
            "icon":       "⚠️" if failed_sources else "📡",
            "summary":    f"{n_ok}/{len(sources)} sources parsed · {len(articles)} articles collected{err_note}",
            "duration_s": time.monotonic() - t0,
        }
        run_log = list(state.get("run_log", [])) + [log_entry]

        if search_on:
            found, search_entry = _run_search(search_cfg, search_queries, sources, articles, errors)
            articles.extend(found)
            run_log.append(search_entry)

        return {"articles_raw": articles, "errors": errors, "run_log": run_log}

    return collect


def _run_search(cfg: dict, queries: list[str], feeds: list[dict],
                rss_articles: list[Article], errors: list[str]) -> tuple[list[Article], dict]:
    """
    Complementary SearXNG search, with clean degradation: whatever happens, the run
    carries on with the RSS feeds. Returns (articles found, log entry) and appends
    errors to `errors` (the node's list, modified in place).

    The log line says where the articles come from and why some results were rejected:
    without it, a useless search could not be told apart from a broken one.
    """
    t0 = time.monotonic()
    try:
        found, stats, search_errors = search_articles(
            cfg, queries, rss_source_identities(feeds, rss_articles))
    except Exception as e:
        # Unexpected failure (bug, aberrant response): degrade as for a missing instance
        errors.append(f"search:{e}")
        found, stats, search_errors = [], None, []
    errors.extend(search_errors)

    if stats is None or stats["failed_queries"] == stats["queries"]:
        # Nothing answered: instance stopped, wrong URL, JSON API disabled...
        summary = (f"search unavailable ({cfg.get('base_url')}) · "
                   f"run continued with the RSS feeds only")
        icon = "⚠️"
    else:
        rejected = [(stats["duplicate_url"], "duplicate URLs"),
                    (stats["covered_by_rss"], "already covered by our feeds"),
                    (stats["same_story"], "same story"),
                    (stats["source_quota"], "per-domain quota"),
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
                   "duration_s": time.monotonic() - t0}


def _fetch_feed(client: httpx.Client, source: dict, max_per_source: int) -> list[Article]:
    """
    Fetches an RSS/Atom feed and returns a list of normalized Articles.
    Limited to max_per_source entries to avoid overloading the LLM pipeline.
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
    for entry in feed.entries[:max_per_source]:
        url = entry.get("link", "").strip()
        if not url:
            continue  # entry without a URL, unusable
        # The title AND the URL tag: Ollama titles its pre-releases like the final version
        # ("v0.40.0" for .../releases/tag/v0.40.0-rc5) — three "v0.40.0" in the local-ai
        # corpus on 2026-10-07, two of them release candidates.
        if is_release_feed and (_is_prerelease(entry.get("title", ""))
                                or _is_prerelease(url.rstrip("/").rsplit("/", 1)[-1])):
            continue
        articles.append(Article(
            id=hashlib.sha256(url.encode()).hexdigest()[:16],  # stable ID based on the URL
            title=entry.get("title", "").strip(),
            url=url,
            source=source["name"],
            published=_parse_date(entry),
            # `ignore_summary: true` in sources.yaml: feed whose summary is parasitic text
            # (a professional-body feed repeated the box of a 2025 article under every post —
            # a business-watch digest cited it as a source dated September).
            summary="" if source.get("ignore_summary") else _extract_summary(entry),
            score=0.0,  # will be filled in by the filter node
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
    """
    Extracts the publication date of an RSS entry.

    Order: <published> (RSS pubDate, Atom published), then <updated>, then the current time.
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
    return datetime.now(timezone.utc).isoformat()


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
