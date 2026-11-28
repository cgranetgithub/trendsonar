"""
Tests for the SearXNG complementary search (src/trendsonar/nodes/search.py).

The `searxng_news.json` fixture is a REAL SearXNG response, captured on 2026-10-07 for
the query "AI agents enterprise adoption", news category. Parsing is tested against what
the API really returns, not an assumed format: that is where errors go unnoticed (missing
field, date stored somewhere unexpected).

No test touches the network: the suite cuts it (conftest.py). HTTP calls go through an
`httpx.MockTransport`, and the degradation test relies precisely on the cut.
"""

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import httpx

from trendsonar.paths import EXAMPLES_HOME
from trendsonar.nodes.collect import make_collect_node
from trendsonar.nodes.search import (
    canonical_url, parse_result_date, parse_results, rss_source_identities,
    search_articles, select_articles, source_identity,
)

FIXTURE = Path(__file__).parent / "fixtures" / "searxng_news.json"
# The committed example configuration — what a new user copies and runs.
EXAMPLE_CONFIG = EXAMPLES_HOME / "config"
NOW = datetime(2026, 10, 7, 12, 0, tzinfo=timezone.utc)

# Minimal test settings: no pause between queries, the suite must stay fast
CFG = {"base_url": "http://searxng.invalid", "results_per_query": 10, "max_articles": 15,
       "max_per_source": 1, "pause_s": 0, "exclude_domains": ["linkedin.com"],
       "exclude_url_patterns": ["/press-release"]}


def _payload() -> dict:
    return json.loads(FIXTURE.read_text())


def _candidate(url: str, title: str = "", published: str | None = None) -> dict:
    """
    Minimal candidate, in the format produced by parse_results. With no title given, the
    title is a single word derived from the URL: titles sharing words would be rejected as
    "same story", which is not what most tests are about.
    """
    title = title or hashlib.sha256(url.encode()).hexdigest()[:12]
    return {"url": url, "title": title, "summary": "", "published": published, "query": "q"}


# ── Parsing of the real response ─────────────────────────────────────────────

def test_parse_real_payload_keeps_every_usable_result():
    results = parse_results(_payload(), "AI agents enterprise adoption", NOW)
    assert len(results) == 8
    assert all(r["url"].startswith("https://") and r["title"] for r in results)


def test_real_payload_dates_come_from_metadata():
    """No publishedDate in the Bing News response: all dates come from `metadata`."""
    payload = _payload()
    assert not any(r.get("publishedDate") for r in payload["results"])
    results = parse_results(payload, "q", NOW)
    assert all(r["published"] for r in results)
    # "2 days ago | SiliconANGLE" -> Oct 5th, and the article URL confirms it
    siliconangle = next(r for r in results if "siliconangle.com" in r["url"])
    assert siliconangle["published"].startswith("2026-10-05")
    assert "/2026/10/05/" in siliconangle["url"]


def test_parse_skips_results_without_url_or_title():
    payload = {"results": [{"url": "", "title": "x"}, {"url": "https://a.com/1", "title": ""},
                           {"url": "javascript:void(0)", "title": "x"},
                           {"url": "https://a.com/2", "title": "  ok  "}]}
    results = parse_results(payload, "q", NOW)
    assert [r["title"] for r in results] == ["ok"]


def test_parse_tolerates_empty_or_missing_results():
    assert parse_results({}, "q", NOW) == []
    assert parse_results({"results": None}, "q", NOW) == []


# ── Dates ────────────────────────────────────────────────────────────────────

def test_published_date_wins_over_metadata():
    r = {"publishedDate": "2026-09-30T08:00:00", "metadata": "3 hours ago | X"}
    assert parse_result_date(r, NOW).startswith("2026-09-30T08:00:00")


def test_relative_dates():
    assert parse_result_date({"metadata": "3 hours ago | X"}, NOW).startswith("2026-10-07T09")
    assert parse_result_date({"metadata": "1 week ago"}, NOW).startswith("2026-09-30")
    assert parse_result_date({"metadata": "Yesterday | X"}, NOW).startswith("2026-10-06")


def test_absolute_date_in_metadata():
    assert parse_result_date({"metadata": "Sep 28, 2026 | X"}, NOW).startswith("2026-09-28")


def test_no_date_returns_none():
    """No date invented here: select_articles decides, and counts it."""
    assert parse_result_date({"metadata": "Yahoo Finance"}, NOW) is None
    assert parse_result_date({}, NOW) is None


# ── Source identity ─────────────────────────────────────────────────────

def test_source_identity_is_registrable_domain():
    assert source_identity("https://www.theregister.com/2026/10/01/x/") == "theregister.com"
    assert source_identity("https://finance.yahoo.com/a") == "yahoo.com"
    assert source_identity("https://news.yahoo.com/b") == "yahoo.com"
    assert source_identity("https://www.bbc.co.uk/news/x") == "bbc.co.uk"
    # Seen in the real run of 2026-10-07: a source named "co.kr" with the old closed list
    assert source_identity("https://www.koreaherald.co.kr/x") == "koreaherald.co.kr"
    assert source_identity("https://www.nikkei.co.jp/x") == "nikkei.co.jp"
    # a bare ".co" is a top-level domain: no extra label
    assert source_identity("https://news.startup.co/x") == "startup.co"


def test_source_identity_keeps_tenant_on_shared_hosts():
    """Two Substack authors are two sources, not one."""
    assert source_identity("https://simonw.substack.com/p/x") == "simonw.substack.com"
    assert source_identity("https://karpathy.github.io/2026/x") == "karpathy.github.io"


def test_source_identity_unreadable_url():
    assert source_identity("not a url") == ""


def test_canonical_url_strips_tracking_and_cosmetics():
    a = canonical_url("https://www.example.com/story/42/?utm_source=x&utm_medium=y#comments")
    b = canonical_url("https://example.com/story/42")
    assert a == b
    # A non-tracking parameter may designate the article: it stays
    assert canonical_url("https://example.com/read?id=42") != canonical_url("https://example.com/read?id=43")


# ── Selection ────────────────────────────────────────────────────────────────

def _select(candidates, rss=frozenset(), max_articles=15, max_per_source=1):
    return select_articles(candidates, set(rss), {"linkedin.com"}, max_articles,
                           max_per_source, NOW, excluded_url_patterns=("/press-release",))


def test_search_result_source_is_site_domain_and_marked():
    articles, _ = _select([_candidate("https://www.theregister.com/2026/10/01/x/", published="2026-10-01T00:00:00+00:00")])
    assert articles[0]["source"] == "theregister.com"
    assert articles[0]["origin"] == "search"
    assert articles[0]["published"] == "2026-10-01T00:00:00+00:00"


def test_duplicate_canonical_url_is_dropped():
    articles, stats = _select([_candidate("https://a.com/x?utm_source=1"),
                               _candidate("https://www.a.com/x/")], max_per_source=5)
    assert len(articles) == 1 and stats["duplicate_url"] == 1


def test_sources_covered_by_rss_are_excluded():
    articles, stats = _select([_candidate("https://the-decoder.com/x"),
                               _candidate("https://other.com/y")], rss={"the-decoder.com"})
    assert [a["source"] for a in articles] == ["other.com"]
    assert stats["covered_by_rss"] == 1


def test_excluded_domains_and_press_releases():
    articles, stats = _select([_candidate("https://www.linkedin.com/pulse/x"),
                               _candidate("https://www.freep.com/press-release/story/1/x"),
                               _candidate("https://www.freep.com/story/news/2/y")])
    assert [a["url"] for a in articles] == ["https://www.freep.com/story/news/2/y"]
    assert stats["excluded_domain"] == 1 and stats["press_release"] == 1


def test_per_source_quota_against_false_multiples():
    """Three articles from the same group (Yahoo subdomains) weigh as one voice."""
    articles, stats = _select([_candidate("https://finance.yahoo.com/1"),
                               _candidate("https://news.yahoo.com/2"),
                               _candidate("https://www.yahoo.com/3"),
                               _candidate("https://b.com/4")])
    assert [a["source"] for a in articles] == ["yahoo.com", "b.com"]
    assert stats["source_quota"] == 2


def test_same_story_under_different_titles_is_one_voice():
    """Real titles from the 2026-10-07 run: the same announcement relayed by four sites."""
    articles, stats = _select([
        _candidate("https://letsdatascience.com/a",
                   "UK Accepts 44 Healthcare AI Recommendations, Sets Out Lifecycle-Regulation Plan"),
        _candidate("https://innovationnewsnetwork.com/b",
                   "UK Government accepts 44 recommendations to reshape AI in healthcare regulation"),
        _candidate("https://thepharmacist.co.uk/c",
                   "Government backs healthcare AI regulation recommendations"),
        _candidate("https://datacenterdynamics.com/d",
                   "AirTrunk plans additional $1bn investment in data center campus in Inzai, Japan"),
    ])
    assert [a["source"] for a in articles] == ["letsdatascience.com", "datacenterdynamics.com"]
    assert stats["same_story"] == 2


def test_total_cap():
    candidates = [_candidate(f"https://site{i}.com/x") for i in range(30)]
    articles, stats = _select(candidates, max_articles=15)
    assert len(articles) == 15 and stats["kept"] == 15


def test_undated_result_gets_query_time_and_is_counted():
    articles, stats = _select([_candidate("https://a.com/x", published=None)])
    assert articles[0]["published"] == NOW.isoformat()
    assert stats["undated"] == 1


def test_rss_identities_from_feeds_and_collected_articles():
    feeds = [{"name": "Decoder", "url": "https://the-decoder.com/feed/"},
             {"name": "FB", "url": "https://feeds.feedburner.com/x"}]
    rss_articles = [{"url": "https://www.techrepublic.com/article/x/"}]
    ids = rss_source_identities(feeds, rss_articles)
    assert {"the-decoder.com", "techrepublic.com"} <= ids


def test_real_payload_end_to_end_selection():
    """On the real response: the two press releases hosted by newspapers are dropped."""
    articles, stats = _select(parse_results(_payload(), "q", NOW))
    sources = {a["source"] for a in articles}
    assert "freep.com" not in sources and "azcentral.com" not in sources
    assert stats["press_release"] == 2
    assert stats["undated"] == 0
    assert len(sources) == len(articles)   # one article per domain


# ── HTTP call and degradation ────────────────────────────────────────────────

def test_search_articles_with_mock_transport():
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(dict(request.url.params))
        return httpx.Response(200, json=_payload())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    articles, stats, errors = search_articles(CFG, ["q1", "q2"], set(), client=client)
    assert errors == []
    assert calls[0]["format"] == "json" and calls[0]["categories"] == "news"
    # Two queries, same response: the second one only brings URL duplicates
    assert stats["duplicate_url"] == stats["candidates"] // 2
    assert stats["suspended_engines"] == ["brave.news", "reuters"]
    assert all(a["origin"] == "search" for a in articles)


def test_partial_failure_keeps_other_queries():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.params["q"] == "boom":
            return httpx.Response(500)
        return httpx.Response(200, json=_payload())

    client = httpx.Client(transport=httpx.MockTransport(handler))
    articles, stats, errors = search_articles(CFG, ["boom", "ok"], set(), client=client)
    assert len(errors) == 1 and errors[0].startswith("search:boom:")
    assert stats["failed_queries"] == 1 and articles


def test_unreadable_json_is_a_query_failure():
    client = httpx.Client(transport=httpx.MockTransport(
        lambda r: httpx.Response(200, text="<html>JSON disabled</html>")))
    articles, stats, errors = search_articles(CFG, ["q"], set(), client=client)
    assert articles == [] and stats["failed_queries"] == 1


def _profile(enabled: bool) -> dict:
    """Minimal profile without RSS feeds: only the search behavior is at stake."""
    return {"name": "test", "sources": [], "search_queries": ["q1", "q2"],
            "settings": {"pipeline": {"max_articles_per_source": 8},
                         "search": dict(CFG, enabled=enabled)}}


def test_collect_degrades_when_searxng_unreachable():
    """Network cut = unreachable instance: ⚠️ in the log, errors, run continued."""
    out = make_collect_node(_profile(enabled=True))({"errors": [], "run_log": []})
    assert out["articles_raw"] == []
    search_line = out["run_log"][-1]
    assert search_line["icon"] == "⚠️" and "unavailable" in search_line["summary"]
    assert len([e for e in out["errors"] if e.startswith("search:")]) == 2


def test_collect_without_search_when_disabled():
    out = make_collect_node(_profile(enabled=False))({"errors": [], "run_log": []})
    assert len(out["run_log"]) == 1 and out["errors"] == []


def test_committed_search_settings_stay_local():
    """Safeguard: the committed example settings must only target a local instance.

    What must remain true: an explicit boolean, and never a public SearXNG instance — the
    profile's queries would reveal the watch topics to a third party.
    """
    import yaml
    search = yaml.safe_load((EXAMPLE_CONFIG / "settings.yaml").read_text())["search"]
    assert isinstance(search["enabled"], bool)
    assert search["base_url"].startswith(("http://localhost", "http://127.0.0.1"))


def test_committed_patterns_catch_newswires_on_any_tld():
    """prnewswire.co.uk slipped through a "prnewswire.com" pattern on 2026-10-07."""
    import yaml
    cfg = yaml.safe_load((EXAMPLE_CONFIG / "settings.yaml").read_text())["search"]
    patterns = tuple(cfg["exclude_url_patterns"])
    articles, stats = select_articles(
        [_candidate("https://www.prnewswire.co.uk/news-releases/x.html"),
         _candidate("https://www.businesswire.com/news/home/1/en/")],
        set(), set(cfg["exclude_domains"]), 15, 1, NOW, excluded_url_patterns=patterns)
    assert articles == [] and stats["press_release"] == 2


def test_every_profile_declares_queries():
    import yaml
    found = sorted((EXAMPLE_CONFIG / "profiles").glob("*/sources.yaml"))
    assert len(found) == 3  # an empty glob would pass this test vacuously
    for sources in found:
        queries = yaml.safe_load(sources.read_text()).get("search_queries")
        assert queries and 3 <= len(queries) <= 5, sources
