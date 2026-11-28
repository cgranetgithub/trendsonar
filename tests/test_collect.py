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
