"""
Complementary search via SearXNG — widening collection beyond the fixed RSS feeds.

Why. Each profile parses a fixed list of RSS feeds. A corpus chosen in advance cannot say
whether a subject is seen ELSEWHERE: that is precisely what must be known to judge that a
trend is a deep one rather than an echo between a few usual outlets (see the doctrine at
the top of CLAUDE.md). The search is not there for freshness, it is there for the
DIVERSITY of independent sources.

SearXNG is a self-hosted metasearch engine: it aggregates several public engines with no
key or subscription, which stays in the local spirit of the project. It runs on the
server, see deploy/searxng/. Results become ordinary articles and go through the whole
chain: deduplication, filter score, corpus, synthesis, grounding check.

What the 2026-10-07 measurement imposed, and which explains the choices below:
  - The "general" category returns SEO pages ("79 % of companies run AI agents: 65
    adoption stats"), LinkedIn posts and vendor blogs, and NO date on 29 results. We
    therefore query only the "news" category, which returns real articles with a
    recoverable relative date.
  - Engines get suspended quickly ("too many requests"): a pause between queries and
    tolerance for partial answers are indispensable.
  - The same announcement comes back relayed by several sites under different titles, and
    press releases slip into newspaper domains: hence the "same story", "press release"
    and "one article per domain" rejections (see select_articles), without which the
    search would fabricate false convergences.
"""

import hashlib
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

import httpx

from trendsonar.state import Article

# Value of the `origin` field of articles coming from the search. Used by the run log and
# the filter to say how many articles the search actually brought.
SEARCH_ORIGIN = "search"

# Multi-tenant hosts: on these domains, a source's identity is the SUBdomain (a Substack
# author is not "substack.com"). Without this exception, root-domain identity would merge
# thousands of independent authors into a single source, and wrongly exclude every
# Substack as soon as one of the profile's RSS feeds is one.
MULTI_TENANT_HOSTS = (
    "substack.com", "medium.com", "github.io", "blogspot.com", "wordpress.com",
    "tumblr.com", "ghost.io", "hashnode.dev",
)

# Two-level suffixes: "bbc.co.uk" is a root domain, not "co.uk". A closed list is not
# enough (the 2026-10-07 run produced a source named "co.kr"): we recognize the generic
# pattern "usual second level + two-letter country code". The bare `.co` domain
# (Colombian, widely used by start-ups) is not concerned: the test looks at the
# second-to-last label, not the last one.
SECOND_LEVEL_LABELS = {"co", "com", "org", "net", "ac", "gov", "edu", "or", "ne", "go", "gob"}

# Titles of the same story under different words: overlap threshold (Jaccard on words of
# more than three letters) above which two search results are taken to be the same event.
# See select_articles, rejection no. 5.
SAME_STORY_JACCARD = 0.3

# URL parameters that do not designate different content: advertising tracking.
TRACKING_PARAMS = re.compile(r"^(utm_|fbclid$|gclid$|mc_cid$|mc_eid$|ref$|ocid$|cmpid$)")


# ═══════════════════════════════════════════════════════════════════════════════
# Identity of sources and URLs
# ═══════════════════════════════════════════════════════════════════════════════

def host_of(url: str) -> str:
    """Host of a URL, lowercase, without "www." or port. Empty string if unreadable."""
    try:
        host = (urlsplit(url).hostname or "").lower()
    except ValueError:
        return ""
    return host[4:] if host.startswith("www.") else host


def source_identity(url: str) -> str:
    """
    Source name of a result: its root domain, except on a multi-tenant host.

    This is the name the grounding node counts to decide whether a trend rests on several
    INDEPENDENT sources. At the full-host level, "finance.yahoo.com" and "news.yahoo.com"
    would count as two sources when they are a single outlet.
    """
    host = host_of(url)
    if not host:
        return ""
    for tenant in MULTI_TENANT_HOSTS:
        if host == tenant or host.endswith("." + tenant):
            return host
    labels = host.split(".")
    if len(labels) >= 3 and len(labels[-1]) == 2 and labels[-2] in SECOND_LEVEL_LABELS:
        return ".".join(labels[-3:])
    return ".".join(labels[-2:]) if len(labels) >= 2 else host


def canonical_url(url: str) -> str:
    """
    URL brought to its canonical form, to deduplicate the same article seen under several
    addresses: no "www.", no fragment, no tracking parameters, no trailing slash.
    Other parameters are kept: on some sites they designate the article.
    """
    try:
        parts = urlsplit(url.strip())
    except ValueError:
        return url
    query = urlencode([(k, v) for k, v in parse_qsl(parts.query) if not TRACKING_PARAMS.match(k)])
    path = parts.path.rstrip("/") or "/"
    return urlunsplit((parts.scheme.lower(), host_of(url), path, query, ""))


# ═══════════════════════════════════════════════════════════════════════════════
# Dates
# ═══════════════════════════════════════════════════════════════════════════════

_RELATIVE = re.compile(
    r"(\d+)\s*(minute|min|hour|hr|day|week|month|year)s?\s+ago", re.IGNORECASE)
_UNITS = {"minute": 1 / 1440, "min": 1 / 1440, "hour": 1 / 24, "hr": 1 / 24,
          "day": 1, "week": 7, "month": 30, "year": 365}
_ABSOLUTE_FORMATS = ("%Y-%m-%d", "%b %d, %Y", "%B %d, %Y", "%d %b %Y", "%d %B %Y")


def parse_result_date(result: dict, now: datetime) -> str | None:
    """
    Publication date of a result, in ISO 8601, or None if none is readable.

    SearXNG fills `publishedDate` for some engines, but not for Bing News, the most
    productive one measured on 2026-10-07: it puts a RELATIVE date in `metadata`
    ("3 hours ago | Yahoo Finance"). We interpret it against the query time. The precision
    obtained is to the day, which is what the corpus selection needs.
    """
    published = result.get("publishedDate")
    if published:
        try:
            dt = datetime.fromisoformat(str(published).replace("Z", "+00:00"))
            return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).isoformat()
        except ValueError:
            pass

    meta = str(result.get("metadata") or "")
    m = _RELATIVE.search(meta)
    if m:
        days = int(m.group(1)) * _UNITS[m.group(2).lower()]
        return (now - timedelta(days=days)).isoformat()
    if re.search(r"\byesterday\b", meta, re.IGNORECASE):
        return (now - timedelta(days=1)).isoformat()

    head = meta.split("|")[0].strip()
    for fmt in _ABSOLUTE_FORMATS:
        try:
            return datetime.strptime(head, fmt).replace(tzinfo=timezone.utc).isoformat()
        except ValueError:
            continue
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Reading and selecting results
# ═══════════════════════════════════════════════════════════════════════════════

def parse_results(payload: dict, query: str, now: datetime) -> list[dict]:
    """
    Candidates drawn from a SearXNG JSON response. Pure function.

    Each candidate keeps its date (or None) and the originating query, for the log.
    Results without an http(s) URL or without a title are ignored: unusable.
    """
    candidates = []
    for r in (payload or {}).get("results", []) or []:
        url = (r.get("url") or "").strip()
        title = re.sub(r"\s+", " ", r.get("title") or "").strip()
        if not url.startswith(("http://", "https://")) or not title:
            continue
        candidates.append({
            "url":       url,
            "title":     title,
            "summary":   re.sub(r"\s+", " ", r.get("content") or "").strip()[:500],
            "published": parse_result_date(r, now),
            "query":     query,
        })
    return candidates


def title_words(title: str) -> set[str]:
    """Significant words of a title: lowercase, more than three letters (drops "the", "AI"...)."""
    return {w for w in re.findall(r"\w+", title.lower()) if len(w) > 3}


def jaccard(a: set[str], b: set[str]) -> float:
    """Overlap of two word sets, from 0 (disjoint) to 1 (identical)."""
    return len(a & b) / len(a | b) if a and b else 0.0


def select_articles(candidates: list[dict], rss_sources: set[str], excluded: set[str],
                    max_articles: int, max_per_source: int, now: datetime,
                    excluded_url_patterns: tuple[str, ...] = ()) -> tuple[list, dict]:
    """
    Keeps the candidates that really bring something, and turns them into Articles.

    Returns (articles, stats). Pure function: no network, no database.

    Six rejections, in this order, each counted in the stats:
      1. Canonical URL duplicate — the same article returned by two queries or two engines.
      2. Excluded domain — social networks, video platforms, re-publishing sites (msn.com):
         they are not media outlets, or not independent ones.
      3. Press release — URL pattern ("/press-release/", wire feeds). On 2026-10-07, two of
         the eight "news" results were press releases hosted by regional newspapers
         (freep.com, azcentral.com): a press title as a front, a vendor announcement in
         reality. The doctrine precisely forbids confusing the two, and the domain alone
         does not allow telling them apart.
      4. Source already covered by one of the profile's RSS feeds — what the search brings
         is what our feeds do not see. A The Decoder article found by search does not widen
         diversity, it doubles an existing feed.
      5. Same story as a result already kept — against false multiples. In the real run of
         2026-10-07, four sites (letsdatascience, nationalhealthexecutive,
         innovationnewsnetwork, thepharmacist) relayed the same UK government announcement
         under four different titles: four "independent sources" for a single press
         release. The 0.78 similarity of the dedup node, made for near word-for-word
         reprints, merged none of them. So we compare title words (Jaccard >=
         SAME_STORY_JACCARD) between search results. The threshold is low on purpose:
         wrongly losing a result costs one article out of fifteen, letting a false
         multiple through costs a false convergence. It remains imperfect — on that run it
         merges three of the four titles; the fourth ("Government backs NHS AI
         regulations...") shares too few words. RSS titles are not compared: that an
         outlet outside our feeds covers a subject of our feeds is the very information
         the search came to find.
      6. Source quota reached — an aggregator that publishes three articles does not weigh
         three times: with one article per domain, each domain counts as one voice, which
         is what the grounding node assumes when it counts distinct sources.

    An undated candidate keeps the query time, as `collect` already does for an undated
    RSS feed: it is then treated as discovered that day, and the round-robin of the corpus
    selection caps the weight of that day like any other.
    """
    stats = {"candidates": len(candidates), "duplicate_url": 0, "excluded_domain": 0,
             "press_release": 0, "covered_by_rss": 0, "same_story": 0, "source_quota": 0,
             "undated": 0, "kept": 0}
    seen_urls, per_source, articles = set(), {}, []
    kept_title_words = []   # words of the titles already kept, for rejection no. 5

    for c in candidates:
        if len(articles) >= max_articles:
            break
        canon = canonical_url(c["url"])
        if canon in seen_urls:
            stats["duplicate_url"] += 1
            continue
        seen_urls.add(canon)

        source = source_identity(c["url"])
        if not source or source in excluded:
            stats["excluded_domain"] += 1
            continue
        if any(pattern in c["url"].lower() for pattern in excluded_url_patterns):
            stats["press_release"] += 1
            continue
        if source in rss_sources:
            stats["covered_by_rss"] += 1
            continue
        words = title_words(c["title"])
        if any(jaccard(words, kept) >= SAME_STORY_JACCARD for kept in kept_title_words):
            stats["same_story"] += 1
            continue
        if per_source.get(source, 0) >= max_per_source:
            stats["source_quota"] += 1
            continue
        per_source[source] = per_source.get(source, 0) + 1
        kept_title_words.append(words)

        published = c["published"]
        if not published:
            stats["undated"] += 1
            published = now.isoformat()

        article = Article(
            # The identifier derives from the canonical URL: the same article seen under
            # two addresses (tracking parameters, www) must be recognized as already seen.
            id=hashlib.sha256(canon.encode()).hexdigest()[:16],
            title=c["title"],
            url=c["url"],
            source=source,
            published=published,
            summary=c["summary"],
            score=0.0,
        )
        article["origin"] = SEARCH_ORIGIN
        articles.append(article)

    stats["kept"] = len(articles)
    return articles, stats


def rss_source_identities(feeds: list[dict], rss_articles: list) -> set[str]:
    """
    Sources already covered by the profile's RSS feeds: hosts of the feed URLs AND of the
    articles actually collected. Both are needed — a feed hosted elsewhere (FeedBurner,
    "feeds." subdomain) does not say on which site its articles are published.
    """
    ids = {source_identity(f.get("url", "")) for f in feeds}
    ids |= {source_identity(a.get("url", "")) for a in rss_articles}
    ids.discard("")
    return ids


# ═══════════════════════════════════════════════════════════════════════════════
# Network call
# ═══════════════════════════════════════════════════════════════════════════════

def fetch_query(client: httpx.Client, cfg: dict, query: str) -> dict:
    """
    A single query to SearXNG's JSON API. Raises on an HTTP error or unreadable JSON:
    the caller decides whether to carry on with the other queries.
    """
    resp = client.get(
        f"{cfg.get('base_url', '').rstrip('/')}/search",
        params={"q": query, "format": "json",
                "categories": cfg.get("categories", "news"),
                "time_range": cfg.get("time_range", "month")},
    )
    resp.raise_for_status()
    return resp.json()


def search_articles(cfg: dict, queries: list[str], rss_sources: set[str],
                    client: httpx.Client | None = None, sleep=time.sleep) -> tuple[list, dict, list]:
    """
    Runs the profile's queries and returns (articles, stats, errors).

    Tolerates partial failures: a failing query does not prevent the following ones, and
    the error is reported. Engines that SearXNG declares suspended are counted, so that
    the degradation is visible in the log rather than silent.

    `client` and `sleep` are injectable for tests, which run with the network cut.
    """
    now = datetime.now(timezone.utc)
    per_query = int(cfg.get("results_per_query", 10))
    pause = float(cfg.get("pause_s", 2))
    excluded = {d.lower() for d in cfg.get("exclude_domains", []) or []}
    excluded_patterns = tuple(p.lower() for p in cfg.get("exclude_url_patterns", []) or [])

    candidates, errors, suspended = [], [], set()
    own_client = client is None
    if own_client:
        client = httpx.Client(timeout=float(cfg.get("timeout_s", 20)), follow_redirects=True)
    try:
        for i, query in enumerate(queries):
            if i:
                sleep(pause)   # politeness towards the engines: they suspend quickly
            try:
                payload = fetch_query(client, cfg, query)
            except Exception as e:
                errors.append(f"search:{query}:{e}")
                continue
            for engine, *_ in payload.get("unresponsive_engines", []) or []:
                suspended.add(engine)
            candidates.extend(parse_results(payload, query, now)[:per_query])
    finally:
        if own_client:
            client.close()

    articles, stats = select_articles(
        candidates, rss_sources, excluded,
        max_articles=int(cfg.get("max_articles", 15)),
        max_per_source=int(cfg.get("max_per_source", 1)),
        now=now,
        excluded_url_patterns=excluded_patterns,
    )
    stats["queries"] = len(queries)
    stats["failed_queries"] = len(errors)
    stats["suspended_engines"] = sorted(suspended)
    return articles, stats, errors
