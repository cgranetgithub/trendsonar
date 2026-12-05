"""
Tests for the collect node: pure feed-reading functions.

Every case comes from a defect observed on real feeds on 2026-10-07 (external evaluation
of the digests and project review): Atom dates ignored, GitHub pre-releases counted as
articles, broken ISO-8859-15 encoding, HTML entities in summaries, silent dead feeds.
"""

import feedparser
import httpx
import pytest

from trendsonar.nodes.collect import _extract_summary, _fetch_feed, _is_prerelease, _parse_date


ATOM_UPDATED_ONLY = b"""<?xml version="1.0" encoding="UTF-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Releases</title>
  <entry>
    <title>v0.33.3</title>
    <link href="https://github.com/ollama/ollama/releases/tag/v0.33.3"/>
    <updated>2026-09-12T10:00:00Z</updated>
  </entry>
  <entry>
    <title>v0.33.3-rc2</title>
    <link href="https://github.com/ollama/ollama/releases/tag/v0.33.3-rc2"/>
    <updated>2026-09-10T10:00:00Z</updated>
  </entry>
</feed>"""

RSS_LATIN9 = """<?xml version="1.0" encoding="ISO-8859-15"?>
<rss version="2.0"><channel><title>LMI</title>
<item><title>Cybersécurité : la résilience</title>
<link>https://www.lemondeinformatique.fr/a.html</link>
<description>Les DSI préfèrent la résilience</description>
<pubDate>Tue, 06 Oct 2026 08:00:00 +0200</pubDate></item>
</channel></rss>""".encode("iso-8859-15")


def _client(body: bytes, status: int = 200, content_type: str = "application/xml"):
    """Offline httpx client: always returns the same response."""
    def handler(request):
        return httpx.Response(status, content=body, headers={"content-type": content_type})
    return httpx.Client(transport=httpx.MockTransport(handler))


class TestParseDate:
    def test_atom_updated_only_is_read(self):
        entry = feedparser.parse(ATOM_UPDATED_ONLY).entries[0]
        assert _parse_date(entry).startswith("2026-09-12")

    def test_published_takes_precedence_over_updated(self):
        feed = feedparser.parse(b"""<feed xmlns="http://www.w3.org/2005/Atom"><entry>
            <title>x</title><link href="https://e.x/1"/>
            <published>2026-08-01T00:00:00Z</published>
            <updated>2026-09-30T00:00:00Z</updated></entry></feed>""")
        assert _parse_date(feed.entries[0]).startswith("2026-08-01")

    def test_no_date_falls_back_to_now(self):
        entry = feedparser.parse(b"<rss><channel><item><title>x</title></item></channel></rss>").entries[0]
        assert _parse_date(entry)[:4] >= "2026"


class TestPrerelease:
    @pytest.mark.parametrize("title", ["v0.33.3-rc2", "v1.2.0rc1", "v2.0.0-beta.1",
                                       "v1.0.0.dev3", "v1.2.0b2", "v0.4.0-alpha"])
    def test_prereleases(self, title):
        assert _is_prerelease(title)

    @pytest.mark.parametrize("title", ["v0.33.3", "b6789", "llama.cpp b6789", "v0.12.0",
                                       "v0.5.0 adds 70b models", "Qwen3 32b support"])
    def test_stable_versions_and_model_sizes(self, title):
        assert not _is_prerelease(title)


class TestFetchFeed:
    def test_prereleases_dropped_from_release_feeds(self):
        src = {"name": "Ollama Releases", "url": "https://github.com/ollama/ollama/releases.atom"}
        arts = _fetch_feed(_client(ATOM_UPDATED_ONLY), src, 10)
        assert [a["title"] for a in arts] == ["v0.33.3"]

    def test_prereleases_kept_outside_release_feeds(self):
        src = {"name": "Blog", "url": "https://example.com/feed.atom"}
        assert len(_fetch_feed(_client(ATOM_UPDATED_ONLY), src, 10)) == 2

    def test_iso_8859_15_encoding(self):
        # httpx would decode as UTF-8 for lack of a charset in the header: the bytes must
        # go to feedparser, which reads the encoding from the XML prologue
        src = {"name": "LMI", "url": "https://www.lemondeinformatique.fr/rss.xml"}
        arts = _fetch_feed(_client(RSS_LATIN9, content_type="application/rss+xml"), src, 10)
        assert arts[0]["title"] == "Cybersécurité : la résilience"

    def test_http_404_is_an_error(self):
        src = {"name": "Dead", "url": "https://example.com/feed"}
        with pytest.raises(httpx.HTTPStatusError):
            _fetch_feed(_client(b"not found", status=404), src, 10)

    def test_html_page_served_with_200_is_an_error(self):
        src = {"name": "Cloudflare", "url": "https://example.com/feed"}
        page = b"<html><head><title>Just a moment...</title></head><body><div></body></html>"
        with pytest.raises(ValueError):
            _fetch_feed(_client(page, content_type="text/html"), src, 10)


def test_html_entities_decoded_in_summary():
    entry = {"summary": "<p>AT&amp;T l&#8217;annonce</p>"}
    assert _extract_summary(entry) == "AT&T l’annonce"


def test_wordpress_notice_removed():
    entry = {"summary": "Vrai résumé. L’article Titre est apparu en premier sur Fédération Exemple ."}
    assert _extract_summary(entry) == "Vrai résumé."


def test_ignore_summary():
    body = b"""<rss><channel><item><title>Consultor | 01/10/2026 - Missions RSE</title>
    <link>https://federation.example.org/a</link><description>Encart parasite</description>
    </item></channel></rss>"""
    src = {"name": "Fédération Exemple", "url": "https://federation.example.org/feed/",
           "ignore_summary": True}
    assert _fetch_feed(_client(body), src, 10)[0]["summary"] == ""


def test_prerelease_detected_from_tag_url():
    """Ollama: title "v0.40.0", URL .../tag/v0.40.0-rc5 (observed on 2026-10-07)."""
    body = b"""<feed xmlns="http://www.w3.org/2005/Atom">
      <entry><title>v0.40.0</title><link href="https://github.com/ollama/ollama/releases/tag/v0.40.0-rc5"/>
        <updated>2026-10-01T00:00:00Z</updated></entry>
      <entry><title>v0.40.0</title><link href="https://github.com/ollama/ollama/releases/tag/v0.40.0"/>
        <updated>2026-10-07T00:00:00Z</updated></entry></feed>"""
    src = {"name": "Ollama Releases", "url": "https://github.com/ollama/ollama/releases.atom"}
    arts = _fetch_feed(_client(body), src, 10)
    assert [a["url"].rsplit("/", 1)[-1] for a in arts] == ["v0.40.0"]


# ── the collect node: window, cap after the window, report (v2) ─────────────

def _rss(*items) -> bytes:
    """An RSS feed; each item is (link, pubDate or None)."""
    body = "".join(
        f"<item><title>T {link}</title><link>{link}</link>"
        + (f"<pubDate>{date}</pubDate>" if date else "") + "</item>"
        for link, date in items)
    return f"<rss version='2.0'><channel><title>F</title>{body}</channel></rss>".encode()


FEEDS = {
    # Not sorted: an old post listed first, then three fresh ones
    "https://a.example/rss": _rss(
        ("https://a.example/old", "Mon, 02 Nov 2026 08:00:00 +0000"),
        ("https://a.example/1", "Tue, 01 Dec 2026 08:00:00 +0000"),
        ("https://a.example/2", "Wed, 02 Dec 2026 08:00:00 +0000"),
        ("https://a.example/3", "Thu, 03 Dec 2026 08:00:00 +0000")),
    # Undated entry: collection date, in the window, date_known False; and an entry that
    # the first feed also carries (two sections of one outlet)
    "https://b.example/rss": _rss(("https://b.example/undated", None),
                                  ("https://a.example/3", "Thu, 03 Dec 2026 08:00:00 +0000")),
    "https://dead.example/rss": None,
}


@pytest.fixture
def feeds(monkeypatch):
    from trendsonar.nodes import collect as col

    def handler(request):
        body = FEEDS[str(request.url)]
        if body is None:
            return httpx.Response(404, content=b"gone")
        return httpx.Response(200, content=body, headers={"content-type": "application/xml"})

    real_client = httpx.Client
    monkeypatch.setattr(col.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))


def _node_profile(tmp_path, cap=2) -> dict:
    from trendsonar.paths import Paths
    return {"name": "p", "paths": Paths(tmp_path / "c", tmp_path / "d"),
            "sources": [{"name": "A", "url": "https://a.example/rss"},
                        {"name": "B", "url": "https://b.example/rss"},
                        {"name": "Dead", "url": "https://dead.example/rss"}],
            "settings": {"pipeline": {"max_articles_per_source": cap}}}


def test_collect_keeps_the_window_then_caps_most_recent_first(tmp_path, feeds):
    from trendsonar.nodes.collect import make_collect_node
    out = make_collect_node(_node_profile(tmp_path))(
        {"errors": [], "run_log": [], "run_date": "2026-12-05"})
    assert out["window"] == {"start": "2026-11-28", "end": "2026-12-05"}
    urls = [a["url"] for a in out["collected"]]
    # A: the old post is outside the window; of the 3 fresh ones the 2 most recent are kept.
    # B: its copy of a.example/3 is the same entry (same id), counted once.
    assert urls == ["https://a.example/3", "https://a.example/2", "https://b.example/undated"]
    assert out["articles_raw"] == out["collected"]
    undated = out["collected"][-1]
    assert undated["date_known"] is False and undated["origin"] == "rss"
    assert out["collected"][0]["date_known"] is True

    rows = {r["name"]: r for r in out["collect_report"]["sources"]}
    assert rows["A"] == {"name": "A", "url": "https://a.example/rss", "entries": 4,
                         "in_window": 3, "kept": 2, "error": "", "since": None}
    assert rows["B"]["entries"] == 2 and rows["B"]["in_window"] == 2 and rows["B"]["kept"] == 1
    assert rows["Dead"]["entries"] == 0 and "404" in rows["Dead"]["error"]
    assert out["collect_report"]["no_collect"] is False
    summary = out["run_log"][-1]["summary"]
    assert "2/3 sources parsed" in summary and "failed: Dead" in summary
    assert "6 entries, 5 published since 2026-11-28 · 3 kept" in summary


def test_collect_window_reaches_back_to_the_last_delivery(tmp_path, feeds):
    """A missed week: the window starts at last_sent, the November post is back in."""
    from trendsonar import store
    from trendsonar.nodes.collect import make_collect_node
    profile = _node_profile(tmp_path, cap=10)
    db = profile["paths"].db("p")
    store.init_db(db)
    store.set_meta(db, "last_sent", "2026-11-14")
    out = make_collect_node(profile)({"errors": [], "run_log": [], "run_date": "2026-12-05"})
    assert out["window"]["start"] == "2026-11-14"
    assert "https://a.example/old" not in [a["url"] for a in out["collected"]]   # Nov 2
    store.set_meta(db, "last_sent", "2026-10-01")    # never more than 21 days back
    out = make_collect_node(profile)({"errors": [], "run_log": [], "run_date": "2026-12-05"})
    assert out["window"]["start"] == "2026-11-14"


def test_select_in_window():
    from trendsonar.nodes.collect import select_in_window
    entries = [{"published": "2026-11-01"}, {"published": "2026-12-02T10:00:00+00:00"},
               {"published": "2026-12-04"}, {"published": "2026-11-28"}]
    in_window, kept = select_in_window(entries, "2026-11-28", 2)
    assert len(in_window) == 3
    assert [a["published"][:10] for a in kept] == ["2026-12-04", "2026-12-02"]


def test_entry_date_none_when_the_feed_gives_none():
    from trendsonar.nodes.collect import _entry_date
    entry = feedparser.parse(b"<rss><channel><item><title>x</title></item></channel></rss>").entries[0]
    assert _entry_date(entry) is None


# ── failed feeds read from the missed days; undated feeds keep their first entries ──

def test_a_failed_feed_is_read_from_its_missed_days_then_cleared(tmp_path, feeds, monkeypatch):
    """
    Week 1 (run 2026-11-28, window from 11-21): feed A answers 404 — its entries of the
    week are missed. Week 2 (run 12-05, last_sent 11-28): A answers again and is read from
    11-21, not from the window start, then the failure is cleared.
    """
    from trendsonar import store
    from trendsonar.nodes.collect import make_collect_node
    profile = _node_profile(tmp_path, cap=10)
    db = profile["paths"].db("p")
    monkeypatch.setitem(FEEDS, "https://a.example/rss", None)          # A is down
    out = make_collect_node(profile)({"errors": [], "run_log": [], "run_date": "2026-11-28"})
    assert out["window"]["start"] == "2026-11-21"
    assert store.feed_failures(db) == {"https://a.example/rss": "2026-11-21",
                                       "https://dead.example/rss": "2026-11-21"}
    assert "read from the missed days on the next runs" in out["run_log"][-1]["summary"]

    store.set_meta(db, "last_sent", "2026-11-28")
    monkeypatch.setitem(FEEDS, "https://a.example/rss", _rss(
        ("https://a.example/missed", "Mon, 23 Nov 2026 08:00:00 +0000"),
        ("https://a.example/older", "Mon, 16 Nov 2026 08:00:00 +0000"),
        ("https://a.example/3", "Thu, 03 Dec 2026 08:00:00 +0000")))
    out = make_collect_node(profile)({"errors": [], "run_log": [], "run_date": "2026-12-05"})
    assert out["window"]["start"] == "2026-11-28"
    urls = [a["url"] for a in out["collected"]]
    assert "https://a.example/missed" in urls            # published in the missed week
    assert "https://a.example/older" not in urls         # before the failed run's window
    rows = {r["name"]: r for r in out["collect_report"]["sources"]}
    assert rows["A"]["since"] == "2026-11-21" and rows["A"]["in_window"] == 2
    assert rows["B"]["since"] is None
    assert "A since 2026-11-21" in out["run_log"][-1]["summary"]
    # A answered: cleared. Dead still fails: its first missed day is kept, not moved
    assert store.feed_failures(db) == {"https://dead.example/rss": "2026-11-21"}


def test_a_failed_feed_never_reads_more_than_21_days_back(tmp_path, feeds):
    from trendsonar import store
    from trendsonar.nodes.collect import make_collect_node
    profile = _node_profile(tmp_path, cap=10)
    db = profile["paths"].db("p")
    store.init_db(db)
    store.save_feed_failures(db, {"https://a.example/rss": "2026-09-01"})
    out = make_collect_node(profile)({"errors": [], "run_log": [], "run_date": "2026-12-05"})
    rows = {r["name"]: r for r in out["collect_report"]["sources"]}
    assert rows["A"]["since"] == "2026-11-14"
    assert "https://a.example/old" not in [a["url"] for a in out["collected"]]   # Nov 2


def test_unreadable_feed_failures_are_ignored(tmp_path):
    from trendsonar import store
    db = tmp_path / "p.db"
    store.init_db(db)
    store.set_meta(db, "feed_failures", "not json")
    assert store.feed_failures(db) == {}
    store.set_meta(db, "feed_failures", '{"a": "2026-11-21", "b": "yesterday"}')
    assert store.feed_failures(db) == {"a": "2026-11-21"}


def test_an_undated_feed_keeps_its_first_entries_under_the_cap(tmp_path, feeds, monkeypatch):
    """
    Undated entries used to get datetime.now() one by one: lower entries were "newer", and
    the newest-first cap kept the feed's LAST entries forever. The feed lists newest first,
    so the cap must keep its first ones.
    """
    from trendsonar.nodes.collect import make_collect_node
    undated = _rss(*[(f"https://u.example/{i}", None) for i in range(1, 21)])
    monkeypatch.setitem(FEEDS, "https://u.example/rss", undated)
    profile = _node_profile(tmp_path, cap=8)
    profile["sources"] = [{"name": "U", "url": "https://u.example/rss"}]
    out = make_collect_node(profile)({"errors": [], "run_log": [], "run_date": "2026-12-05"})
    assert [a["url"] for a in out["collected"]] == [f"https://u.example/{i}" for i in range(1, 9)]
    # One shared collection time, flagged as a guess
    assert len({a["published"] for a in out["collected"]}) == 1
    assert all(a["date_known"] is False for a in out["collected"])


def test_a_widened_feed_keeps_its_missed_days_despite_the_cap(tmp_path, feeds, monkeypatch):
    """Cap 1: the busy current week must not push the missed week's entry out."""
    from trendsonar import store
    from trendsonar.nodes.collect import make_collect_node
    profile = _node_profile(tmp_path, cap=1)
    db = profile["paths"].db("p")
    store.init_db(db)
    store.save_feed_failures(db, {"https://a.example/rss": "2026-11-21"})
    store.set_meta(db, "last_sent", "2026-11-28")
    monkeypatch.setitem(FEEDS, "https://a.example/rss", _rss(
        ("https://a.example/missed", "Mon, 23 Nov 2026 08:00:00 +0000"),
        ("https://a.example/new", "Thu, 03 Dec 2026 08:00:00 +0000")))
    out = make_collect_node(profile)({"errors": [], "run_log": [], "run_date": "2026-12-05"})
    urls = [a["url"] for a in out["collected"]]
    assert "https://a.example/missed" in urls and "https://a.example/new" in urls
