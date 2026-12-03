"""
The sources step of `trendsonar configure` (trendsonar/sources.py): feed discovery and
verification on mocked HTTP, the model's proposals, sources.yaml merging, and the
accept/refuse flow.
"""

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import httpx
import pytest
import yaml

from trendsonar import configure as cf
from trendsonar import sources as src
from trendsonar.nodes.fulltext import check_public_url

TODAY = datetime(2026, 12, 3, tzinfo=timezone.utc)


def rss(*items):
    """An RSS feed with (title, RFC 822 date) items."""
    body = "".join(f"<item><title>{t}</title><link>https://x.example/{i}</link>"
                   f"<pubDate>{d}</pubDate></item>" for i, (t, d) in enumerate(items))
    return (f'<?xml version="1.0"?><rss version="2.0"><channel><title>X</title>{body}'
            f"</channel></rss>").encode()


FRESH = rss(("Newest", "Tue, 01 Dec 2026 10:00:00 GMT"), ("Older", "Mon, 23 Nov 2026 10:00:00 GMT"))
STALE = rss(("Old news", "Mon, 01 Jun 2026 10:00:00 GMT"))


def client_for(routes: dict) -> httpx.Client:
    """A client answering from {url: (status, body, content type)}; anything else 404."""
    def handler(request):
        status, body, ctype = routes.get(str(request.url), (404, b"not found", "text/html"))
        return httpx.Response(status, content=body, headers={"content-type": ctype})
    return httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)


# ── discovery ────────────────────────────────────────────────────────────────

def test_feed_links_reads_alternate_links_in_any_attribute_order():
    html = ('<head><link href="/feed.xml" type="application/rss+xml" rel="alternate">'
            "<link rel='stylesheet' href='/s.css'>"
            '<link rel="alternate" type="application/atom+xml" href="https://b.example/atom">'
            '<link rel="alternate" type="text/html" href="/fr/"></head>')
    assert src.feed_links(html, "https://a.example/news/") == [
        "https://a.example/feed.xml", "https://b.example/atom"]


def test_a_feed_url_is_verified_directly():
    client = client_for({"https://a.example/feed": (200, FRESH, "application/rss+xml")})
    check = src.check_source(client, "A", "https://a.example/feed", "why", today=TODAY)
    assert check.ok and check.feed_url == "https://a.example/feed"
    assert check.titles == [("2026-12-01", "Newest"), ("2026-11-23", "Older")]
    assert check.newest == "2026-12-01" and check.why == "why"


def test_a_home_page_announcing_its_feed():
    page = b'<html><head><link rel="alternate" type="application/rss+xml" href="/rss/all"></head></html>'
    client = client_for({"https://a.example/": (200, page, "text/html"),
                         "https://a.example/rss/all": (200, FRESH, "application/xml")})
    assert src.check_source(client, "A", "https://a.example/", today=TODAY).feed_url \
        == "https://a.example/rss/all"


def test_a_page_without_link_falls_back_to_common_paths():
    client = client_for({"https://a.example/blog/": (200, b"<html>no link</html>", "text/html"),
                         "https://a.example/index.xml": (200, FRESH, "application/xml")})
    assert src.check_source(client, "A", "https://a.example/blog/", today=TODAY).feed_url \
        == "https://a.example/index.xml"


def test_dropped_sources_say_why():
    client = client_for({"https://a.example/": (200, b"<html></html>", "text/html"),
                         "https://old.example/feed": (200, STALE, "application/xml")})
    assert src.check_source(client, "A", "https://a.example/", today=TODAY).error \
        == "no feed found"
    stale = src.check_source(client, "Old", "https://old.example/feed", today=TODAY)
    assert not stale.ok and stale.error == "silent since 2026-06-01"
    gone = src.check_source(client, "Gone", "https://gone.example/", today=TODAY)
    assert not gone.ok and gone.error == "no feed found (home page: HTTP 404)"


def test_a_home_page_refused_to_scripts_still_finds_the_feed():
    """ademe.fr and iea.org answered 403 on their home page on the first real run."""
    client = client_for({"https://a.example/": (403, b"denied", "text/html"),
                         "https://a.example/rss": (200, FRESH, "application/rss+xml")})
    assert src.check_source(client, "A", "https://a.example/", today=TODAY).feed_url \
        == "https://a.example/rss"


def test_an_invented_domain_is_dropped_not_raised():
    """The guard resolves DNS itself: socket.gaierror escaped httpx on the first real run."""
    import socket

    def guard(request):
        raise socket.gaierror(-2, "Name or service not known")
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)),
                          event_hooks={"request": [guard]})
    check = src.check_source(client, "Ghost", "https://ghost.example/", today=TODAY)
    assert not check.ok and check.error == "unreachable: gaierror"


def test_a_private_address_is_refused_by_the_guard():
    def guard(request):
        check_public_url(str(request.url), resolve=lambda host: ["127.0.0.1"])
    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)),
                          event_hooks={"request": [guard]})
    check = src.check_source(client, "Local", "http://router.example/", today=TODAY)
    assert not check.ok and check.error.startswith("refused")


# ── proposals and sources.yaml ───────────────────────────────────────────────

class FakeLLM:
    """
    Scripted proposals; the relevance call (recognised by its prompt) gets `relevance`,
    by default "every source relevant".
    """

    def __init__(self, *answers, relevance='{"sources": []}'):
        self.answers, self.prompts, self.relevance = list(answers), [], relevance

    def invoke(self, messages):
        assert isinstance(messages, list), "the model must be given a list of messages"
        prompt = messages[0].content
        self.prompts.append(prompt)
        if "feeds verified" in prompt:
            return SimpleNamespace(content=self.relevance)
        return SimpleNamespace(content=self.answers.pop(0))


def test_propose_keeps_usable_outlets_only_and_shows_exclusions():
    llm = FakeLLM(json.dumps({"outlets": [
        {"name": "Good", "url": "https://good.example", "why": "w"},
        {"name": "", "url": "https://noname.example"},
        {"name": "Bad url", "url": "good.example"},
        "not a dict"],
        "search_queries": ["q1", "", "q2", "q3", "q4", "q5", "q6"]}))
    got = src.propose(llm, {"reader": "r"}, "French", ["Already"])
    assert got["outlets"] == [{"name": "Good", "url": "https://good.example", "why": "w"}]
    assert got["search_queries"] == ["q1", "q2", "q3", "q4", "q5"]
    assert "Already" in llm.prompts[0] and "in French" in llm.prompts[0]
    with pytest.raises(ValueError):
        src.propose(FakeLLM("[1]"), {}, "English", [])


def test_merge_sources_keeps_the_existing_file_and_never_duplicates(tmp_path):
    path = tmp_path / "sources.yaml"
    path.write_text(yaml.safe_dump({"feeds": [{"name": "A", "url": "https://a/feed",
                                               "ignore_summary": True}],
                                    "search_queries": ["old"]}))
    merged = src.merge_sources(src.load_sources(path),
                               [{"name": "A2", "url": "https://a/feed"},
                                {"name": "B", "url": "https://b/feed"}], ["old", "new"])
    assert merged["feeds"] == [{"name": "A", "url": "https://a/feed", "ignore_summary": True},
                               {"name": "B", "url": "https://b/feed"}]
    # the user's queries are never diluted by a new wording of the model
    assert merged["search_queries"] == ["old"]
    assert src.merge_sources({}, [], ["q1", "q1", "q2"])["search_queries"] == ["q1", "q2"]
    assert "search_queries" not in src.merge_sources(src.load_sources(tmp_path / "no"), [], [])


@pytest.mark.parametrize("text", ["feeds: [unclosed", "- a\n- list\n", "feeds: 3\n"])
def test_an_unreadable_sources_file_is_left_alone(tmp_path, text):
    path = tmp_path / "sources.yaml"
    path.write_text(text)
    io = ScriptedIO()
    assert src.choose_sources(FakeLLM(), io, cf.MESSAGES_EN, {}, "English", tmp_path,
                              checker=checker_from({})) == 0
    assert path.read_text() == text
    assert any("cannot be read" in line for line in io.said)


def test_rewriting_keeps_a_backup_and_an_unchanged_file_is_not_rewritten(tmp_path):
    path = tmp_path / "sources.yaml"
    original = "# my notes\nfeeds:\n  - {name: A, url: 'https://a.example/feed'}\n" \
               "search_queries: [mine]\n"
    path.write_text(original)
    llm = FakeLLM(json.dumps({"outlets": [], "search_queries": ["model"]}))
    src.choose_sources(llm, ScriptedIO("", ""), cf.MESSAGES_EN, {}, "English", tmp_path,
                       checker=checker_from({}))
    assert path.read_text() == original                    # nothing kept: untouched
    llm = FakeLLM(json.dumps({"outlets": [{"name": "B", "url": "https://b.example"}],
                              "search_queries": ["model"]}))
    src.choose_sources(llm, ScriptedIO("", "", ""), cf.MESSAGES_EN, {}, "English", tmp_path,
                       checker=checker_from({"B": ok("B", "https://b.example/feed")}))
    assert (tmp_path / "sources.yaml.bak").read_text() == original
    assert yaml.safe_load(path.read_text())["search_queries"] == ["mine"]


def test_ctrl_d_during_the_step_writes_the_sources_already_kept(tmp_path):
    llm = FakeLLM(json.dumps({"outlets": [{"name": "A", "url": "https://a.example"}],
                              "search_queries": ["q"]}))
    io = ScriptedIO("")                      # keep A, then Ctrl-D at "more proposals?"
    assert src.choose_sources(llm, io, cf.MESSAGES_EN, {}, "English", tmp_path,
                              checker=checker_from({"A": ok("A", "https://a.example/feed")})) == 1
    feeds = yaml.safe_load((tmp_path / "sources.yaml").read_text())["feeds"]
    assert feeds == [{"name": "A", "url": "https://a.example/feed"}]


def test_relevance_numbers_out_of_range_mark_nothing():
    checks = [ok("A", "https://a/feed"), ok("B", "https://b/feed")]
    llm = FakeLLM(relevance=json.dumps({"sources": [
        {"n": 0, "relevant": False, "why": "zero"}, {"n": 3, "relevant": False, "why": "x"},
        {"n": "two", "relevant": False}, {"n": 2, "relevant": False, "why": "museum"}]}))
    src.judge_relevance(llm, {}, checks, "English")
    assert [c.off_topic for c in checks] == ["", "museum"]


def test_an_undated_feed_is_not_taken_for_a_fresh_one():
    undated = (b'<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>'
               b'<item><title>Ancient</title><link>https://u.example/1</link></item>'
               b'</channel></rss>')
    client = client_for({"https://u.example/feed": (200, undated, "application/rss+xml")})
    check = src.check_source(client, "U", "https://u.example/feed")   # real clock
    assert not check.ok and check.error == "no publication dates in the feed"
    mixed = (b'<?xml version="1.0"?><rss version="2.0"><channel><title>T</title>'
             b'<item><title>Undated</title><link>https://m.example/1</link></item>'
             b'<item><title>Old</title><link>https://m.example/2</link>'
             b'<pubDate>Mon, 01 Jun 2026 10:00:00 GMT</pubDate></item></channel></rss>')
    client = client_for({"https://m.example/feed": (200, mixed, "application/rss+xml")})
    check = src.check_source(client, "M", "https://m.example/feed", today=TODAY)
    assert check.error == "silent since 2026-06-01" and check.titles == [("2026-06-01", "Old")]


def test_the_real_client_refuses_a_redirect_to_a_private_address():
    """http_client() itself must carry the guard: no test-built hook here."""
    def handler(request):
        if request.url.host == "93.184.216.34":
            return httpx.Response(302, headers={"location": "http://127.0.0.1:11434/feed"})
        return httpx.Response(200, content=FRESH, headers={"content-type": "application/rss+xml"})
    client = src.http_client(transport=httpx.MockTransport(handler))
    check = src.check_source(client, "R", "https://93.184.216.34/", today=TODAY)
    assert not check.ok and check.error.startswith("refused")


def test_a_bad_candidate_link_does_not_stop_the_other_candidates():
    page = b'<html><head><link rel="alternate" type="application/rss+xml" ' \
           b'href="http://localhost/feed"></head></html>'

    def handler(request):
        if request.url.host == "localhost":
            raise AssertionError("the guard must stop this before any connection")
        if request.url.path == "/feed":
            return httpx.Response(200, content=FRESH,
                                  headers={"content-type": "application/rss+xml"})
        return httpx.Response(200, content=page, headers={"content-type": "text/html"})
    client = src.http_client(transport=httpx.MockTransport(handler))
    check = src.check_source(client, "W", "https://93.184.216.34/", today=TODAY)
    assert check.ok and check.feed_url == "https://93.184.216.34/feed"


def test_pasted_addresses_get_a_scheme():
    assert src._as_url("example.com:8080/feed") == "https://example.com:8080/feed"
    assert src._as_url("HTTP://a.example") == "HTTP://a.example"
    assert src._site_name("https://[bad") == "https://[bad"


# ── the interactive step ─────────────────────────────────────────────────────

class ScriptedIO:
    def __init__(self, *answers):
        self.answers, self.asked, self.said = list(answers), [], []

    def say(self, text=""):
        self.said.append(text)

    def ask(self, prompt):
        self.asked.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


def checker_from(results: dict):
    """A checker answering from {name or url: SourceCheck}."""
    def check(outlets):
        return [results.get(o["name"]) or results.get(o["url"])
                or src.SourceCheck(o["name"], o["url"], error="no feed found") for o in outlets]
    return check


def ok(name, feed):
    return src.SourceCheck(name, feed, why="reason", feed_url=feed,
                           titles=[("2026-12-01", f"{name} title")], newest="2026-12-01")


def test_choose_sources_writes_what_the_user_kept(tmp_path):
    llm = FakeLLM(json.dumps({"outlets": [{"name": "A", "url": "https://a.example"},
                                          {"name": "B", "url": "https://b.example"},
                                          {"name": "C", "url": "https://c.example"}],
                              "search_queries": ["query one"]}))
    checker = checker_from({"A": ok("A", "https://a.example/feed"),
                            "B": ok("B", "https://b.example/rss"),
                            "https://mine.example": ok("mine.example",
                                                       "https://mine.example/feed")})
    # keep A (Enter), drop B, no more proposals, add my own site, keep it, finish
    io = ScriptedIO("", "n", "", "mine.example", "", "")
    kept = src.choose_sources(llm, io, cf.MESSAGES_EN, {"reader": "r"}, "English", tmp_path,
                              min_sources=3, checker=checker)
    assert kept == 2
    content = yaml.safe_load((tmp_path / "sources.yaml").read_text())
    assert content == {"feeds": [{"name": "A", "url": "https://a.example/feed"},
                                 {"name": "mine.example", "url": "https://mine.example/feed"}],
                       "search_queries": ["query one"]}
    # C failed verification: never shown; the preview titles are shown
    assert not any("── C" in line for line in io.said)
    assert any("A title" in line for line in io.said)
    assert any("2 sources with a working feed out of 3" in line for line in io.said)
    # two feeds under the trend minimum: the user is warned
    assert any("Only 2 sources" in line for line in io.said)


def test_more_proposals_exclude_what_was_already_proposed(tmp_path):
    first = json.dumps({"outlets": [{"name": "A", "url": "https://a.example"}],
                        "search_queries": []})
    second = json.dumps({"outlets": [{"name": "A", "url": "https://a.example"},
                                     {"name": "B", "url": "https://b.example"}],
                         "search_queries": []})
    llm = FakeLLM(first, second)
    checker = checker_from({"A": ok("A", "https://a/f"), "B": ok("B", "https://b/f")})
    io = ScriptedIO("", "y", "", "", "")     # keep A, more, keep B, no more, no own site
    assert src.choose_sources(llm, io, cf.MESSAGES_EN, {}, "English", tmp_path,
                              checker=checker) == 2
    proposals = [p for p in llm.prompts if "already considered:" in p]
    assert "A" in proposals[1].split("already considered:")[1]
    assert sum(line.startswith("── A") for line in io.said) == 1   # A not offered twice


def test_nothing_kept_writes_nothing(tmp_path):
    llm = FakeLLM(json.dumps({"outlets": [], "search_queries": ["q"]}))
    io = ScriptedIO("", "")
    assert src.choose_sources(llm, io, cf.MESSAGES_EN, {}, "English", tmp_path,
                              checker=checker_from({})) == 0
    assert not (tmp_path / "sources.yaml").exists()


def test_a_model_failure_still_lets_the_user_add_their_own_sites(tmp_path):
    llm = FakeLLM("garbage")
    checker = checker_from({"https://mine.example": ok("mine", "https://mine.example/feed")})
    io = ScriptedIO("", "https://mine.example", "", "")
    assert src.choose_sources(llm, io, cf.MESSAGES_EN, {}, "English", tmp_path,
                              checker=checker) == 1
    assert any("did not answer usably" in line for line in io.said)


def test_the_source_messages_exist_in_both_catalogs():
    assert cf._valid_translation(cf.MESSAGES_EN, cf.MESSAGES_FR)
    for key in ("sources_intro", "sources_accept", "sources_more", "sources_own",
                "sources_few", "next_check"):
        assert cf.MESSAGES_EN[key] and cf.MESSAGES_FR[key]


def test_doubtful_sources_come_last_and_default_to_no(tmp_path):
    llm = FakeLLM(json.dumps({"outlets": [{"name": "Museum", "url": "https://m.example"},
                                          {"name": "Energy", "url": "https://e.example"}],
                              "search_queries": []}),
                  relevance=json.dumps({"sources": [
                      {"n": 1, "relevant": "false", "why": "an art museum"},
                      {"n": 2, "relevant": True, "why": "industrial heat"}]}))
    checker = checker_from({"Museum": ok("Museum", "https://m.example/feed"),
                            "Energy": ok("Energy", "https://e.example/feed")})
    io = ScriptedIO("", "", "", "")          # keep Energy, Enter on Museum, no more, no site
    assert src.choose_sources(llm, io, cf.MESSAGES_EN, {}, "English", tmp_path,
                              checker=checker) == 1
    offered = [line for line in io.said if line.startswith("── ")]
    assert offered[0].startswith("── Energy") and offered[1].startswith("── Museum")
    assert any("⚠ an art museum" in line for line in io.said)
    feeds = yaml.safe_load((tmp_path / "sources.yaml").read_text())["feeds"]
    assert [f["name"] for f in feeds] == ["Energy"]


def test_search_adds_real_outlets_once_and_deduplicates_by_domain(tmp_path):
    llm = FakeLLM(json.dumps({"outlets": [{"name": "ADEME", "url": "https://www.ademe.fr/"}],
                              "search_queries": ["heat pump plant"]}))
    calls = []

    def searcher(cfg, queries, excluded):
        calls.append((queries, set(excluded)))
        return [{"name": "ademe.fr", "url": "https://ademe.fr/", "why": "found"},
                {"name": "news.example", "url": "https://news.example/", "why": "found"}]
    checker = checker_from({"ADEME": ok("ADEME", "https://ademe.fr/feed"),
                            "news.example": ok("news.example", "https://news.example/feed")})
    io = ScriptedIO("", "", "y", "", "")     # keep both, more, (nothing new), no own site
    llm.answers.append(json.dumps({"outlets": [], "search_queries": []}))
    assert src.choose_sources(llm, io, cf.MESSAGES_EN, {}, "English", tmp_path,
                              checker=checker, search_cfg={"enabled": True},
                              searcher=searcher) == 2
    assert len(calls) == 1 and "ademe.fr" in calls[0][1]      # search on the first round only
    assert sum(line.startswith("── ") for line in io.said) == 2   # ademe.fr not offered twice


def test_search_outlets_counts_domains_and_skips_excluded(monkeypatch):
    payload = {"results": [
        {"url": "https://www.trade.example/a", "title": "Heat pumps in dairies"},
        {"url": "https://trade.example/b", "title": "Another"},
        {"url": "https://other.example/c", "title": "Solar heat"},
        {"url": "https://linkedin.com/post", "title": "Post"},
        {"url": "https://x.example/press-release/1", "title": "PR"}]}
    monkeypatch.setattr(src, "fetch_query", lambda client, cfg, q: payload)
    cfg = {"exclude_domains": ["linkedin.com"], "exclude_url_patterns": ["/press-release"]}
    got = src.search_outlets(cfg, ["q"], {"other.example"}, client=object(),
                             sleep=lambda s: None)
    assert got == [{"name": "trade.example", "url": "https://www.trade.example/",
                    "why": "🔎 « Heat pumps in dairies »"}]
