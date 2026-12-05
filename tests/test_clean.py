"""
The clean node (src/trendsonar/nodes/clean.py): statuses (paywall included), exact
duplicates by canonical URL and by text, cache reuse without download, the report rows, the
week loaded from the database, and the resilience contract (never raises). Downloads are
simulated by replacing fulltext._download_all; the network is cut anyway (conftest.py).
"""

import pytest

from trendsonar import store
from trendsonar.nodes import fulltext
from trendsonar.nodes.clean import make_clean_node
from trendsonar.paths import Paths

BODY = ("Ollama 0.13 changes how the KV cache is allocated on a single GPU. " * 30).strip()
OTHER = ("A different article about quantization of large models on consumer cards. " * 30).strip()

# url -> what fetch_article would return (status, raw extracted text)
PAGES = {
    "https://a.example/ok": ("ok", BODY),
    "https://a.example/other": ("ok", OTHER),
    "https://a.example/short": ("ok", "x" * 1499),
    "https://a.example/paywall": ("ok", "First lines of the article.\nRéservé aux abonnés"),
    "https://a.example/gone": ("empty", ""),
    "https://a.example/403": ("blocked", ""),
    "https://a.example/down": ("failed", ""),
    "https://a.example/internal": ("refused", ""),
    # same text as /ok, published under another address (a syndicated copy)
    "https://mirror.example/copy": ("ok", BODY.replace(" ", "  ")),
    "https://a.example/ok?utm_source=rss": ("ok", BODY),
}


def _article(url: str, aid: str | None = None, published: str = "2026-12-03") -> dict:
    return {"id": aid or url.rsplit("/", 1)[-1], "url": url, "title": f"Title {url}",
            "source": "Src", "origin": "rss", "published": published, "date_known": True,
            "summary": ""}


def _profile(tmp_path, **pipeline) -> dict:
    return {"name": "p", "paths": Paths(tmp_path / "c", tmp_path / "d"),
            "settings": {"pipeline": pipeline}}


def _state(articles, start="2026-11-28") -> dict:
    return {"collected": articles, "window": {"start": start, "end": "2026-12-05"},
            "run_date": "2026-12-05", "errors": [], "run_log": []}


@pytest.fixture
def downloads(monkeypatch):
    """Replace the batch download; record which URLs were asked for."""
    asked = []

    def fake(urls, min_chars=0):
        asked.extend(urls)
        return [PAGES[u] for u in urls]
    monkeypatch.setattr(fulltext, "_download_all", fake)
    return asked


def _db(profile):
    return profile["paths"].db("p")


def test_statuses_and_report_rows(tmp_path, downloads, capsys):
    profile = _profile(tmp_path)
    names = ["ok", "short", "paywall", "gone", "403", "down", "internal"]
    out = make_clean_node(profile)(_state([_article(f"https://a.example/{n}") for n in names]))

    status = {r["id"]: r["status"] for r in out["clean_report"]}
    assert status == {"ok": "ok", "short": "short", "paywall": "paywall", "gone": "empty",
                      "403": "blocked", "down": "failed", "internal": "refused"}
    row = out["clean_report"][0]
    assert row == {"id": "ok", "url": "https://a.example/ok", "title": "Title https://a.example/ok",
                   "source": "Src", "published": "2026-12-03", "status": "ok",
                   "length": len(BODY), "duplicate_of": None, "cached": False, "retry": False}
    lengths = {r["id"]: r["length"] for r in out["clean_report"]}
    assert lengths["short"] == 1499 and lengths["paywall"] > 0 and lengths["403"] == 0

    # Stored: every article, the full text only for ok
    rows = store.known_articles(_db(profile), names)
    assert set(rows) == set(names)
    assert rows["ok"]["full_text"] == BODY and rows["ok"]["text_hash"] == store.text_hash(BODY)
    assert rows["ok"]["canonical"] == "https://a.example/ok" and rows["ok"]["read_at"]
    assert all(rows[n]["full_text"] is None for n in names if n != "ok")
    assert rows["paywall"]["status"] == "paywall"

    # The week: the ok article, from the database
    assert [a["id"] for a in out["week"]] == ["ok"] and out["week"][0]["full_text"] == BODY

    line = out["run_log"][-1]
    assert line["node"] == "clean" and line["icon"] == "🧹"
    assert ("7 collected · 1 ok, 1 short, 1 paywall, 1 empty, 1 blocked, 1 failed, "
            "1 refused") in line["summary"]
    assert "week: 1 articles read in full since 2026-11-28" in line["summary"]
    assert out["errors"] == []
    # One line per article not kept, for the maintainer
    assert "paywall" in capsys.readouterr().out


def test_final_statuses_are_reused_without_download(tmp_path, downloads):
    profile = _profile(tmp_path)
    names = ["ok", "short", "paywall", "gone", "down", "internal"]
    articles = [_article(f"https://a.example/{n}") for n in names]
    make_clean_node(profile)(_state(articles))
    downloads.clear()

    out = make_clean_node(profile)(_state(articles))
    # Only the retry statuses are downloaded again
    assert downloads == ["https://a.example/down", "https://a.example/internal"]
    cached = {r["id"]: r["cached"] for r in out["clean_report"]}
    assert cached == {"ok": True, "short": True, "paywall": True, "gone": True,
                      "down": False, "internal": False}
    assert {r["id"]: r["status"] for r in out["clean_report"]}["paywall"] == "paywall"
    assert "(4 already read, not downloaded again)" in out["run_log"][-1]["summary"]


def test_a_failed_article_is_read_once_it_answers(tmp_path, downloads, monkeypatch):
    profile = _profile(tmp_path)
    art = _article("https://a.example/down")
    make_clean_node(profile)(_state([art]))
    PAGES_LATER = {"https://a.example/down": ("ok", BODY)}
    monkeypatch.setattr(fulltext, "_download_all",
                        lambda urls, min_chars=0: [PAGES_LATER[u] for u in urls])
    out = make_clean_node(profile)(_state([art]))
    assert out["clean_report"][0]["status"] == "ok"
    assert store.known_articles(_db(profile), ["down"])["down"]["full_text"] == BODY


def test_duplicate_by_canonical_url_in_the_base_is_not_downloaded(tmp_path, downloads):
    profile = _profile(tmp_path)
    make_clean_node(profile)(_state([_article("https://a.example/ok", "orig")]))
    downloads.clear()
    out = make_clean_node(profile)(_state([_article("https://a.example/ok?utm_source=rss",
                                                    "tracked")]))
    assert downloads == []
    row = out["clean_report"][0]
    assert row["status"] == "duplicate" and row["duplicate_of"] == "orig"
    stored = store.known_articles(_db(profile), ["tracked"])["tracked"]
    assert stored["status"] == "duplicate" and stored["full_text"] is None
    assert [a["id"] for a in out["week"]] == ["orig"]


def test_duplicate_by_canonical_url_within_the_run(tmp_path, downloads):
    profile = _profile(tmp_path)
    out = make_clean_node(profile)(_state([
        _article("https://a.example/ok", "orig"),
        _article("https://a.example/ok?utm_source=rss", "tracked")]))
    assert downloads == ["https://a.example/ok"]       # the copy is not downloaded
    rows = {r["id"]: r for r in out["clean_report"]}
    assert rows["tracked"]["status"] == "duplicate" and rows["tracked"]["duplicate_of"] == "orig"


def test_canonical_copy_of_a_failed_download_is_retried_with_it(tmp_path, monkeypatch):
    """The original's download failed: its copy is not a final duplicate, both come back."""
    monkeypatch.setattr(fulltext, "_download_all",
                        lambda urls, min_chars=0: [("failed", "") for _ in urls])
    profile = _profile(tmp_path)
    out = make_clean_node(profile)(_state([
        _article("https://a.example/ok", "orig"),
        _article("https://a.example/ok?utm_source=rss", "tracked")]))
    assert [r["status"] for r in out["clean_report"]] == ["failed", "failed"]


def test_duplicate_by_text_in_the_run_and_in_the_base(tmp_path, downloads):
    profile = _profile(tmp_path)
    out = make_clean_node(profile)(_state([_article("https://a.example/ok", "orig"),
                                           _article("https://mirror.example/copy", "copy")]))
    rows = {r["id"]: r for r in out["clean_report"]}
    assert rows["copy"]["status"] == "duplicate" and rows["copy"]["duplicate_of"] == "orig"
    assert store.known_articles(_db(profile), ["copy"])["copy"]["full_text"] is None
    # Next week, the same text under a third address: duplicate of the base's article
    PAGES["https://third.example/again"] = ("ok", BODY)
    try:
        out = make_clean_node(profile)(_state([_article("https://third.example/again", "again")]))
    finally:
        del PAGES["https://third.example/again"]
    assert out["clean_report"][0]["status"] == "duplicate"
    assert out["clean_report"][0]["duplicate_of"] == "orig"


def test_two_articles_on_the_same_story_are_both_kept(tmp_path, downloads):
    """Only exact duplicates exist: different texts are both ok."""
    profile = _profile(tmp_path)
    out = make_clean_node(profile)(_state([_article("https://a.example/ok"),
                                           _article("https://a.example/other")]))
    assert [r["status"] for r in out["clean_report"]] == ["ok", "ok"]


def test_the_week_includes_articles_read_by_earlier_runs(tmp_path, downloads):
    profile = _profile(tmp_path)
    make_clean_node(profile)(_state([_article("https://a.example/ok", published="2026-11-29")]))
    out = make_clean_node(profile)(_state([_article("https://a.example/other")]))
    assert [a["id"] for a in out["week"]] == ["ok", "other"]
    # Outside the window: not in the week
    out = make_clean_node(profile)(_state([], start="2026-12-01"))
    assert [a["id"] for a in out["week"]] == ["other"]


def test_threshold_from_settings(tmp_path, downloads):
    profile = _profile(tmp_path, min_article_chars=1000)
    out = make_clean_node(profile)(_state([_article("https://a.example/short")]))
    assert out["clean_report"][0]["status"] == "ok"


def test_every_download_failed_is_loud(tmp_path, downloads):
    profile = _profile(tmp_path)
    out = make_clean_node(profile)(_state([_article("https://a.example/down"),
                                           _article("https://a.example/internal")]))
    assert out["run_log"][-1]["icon"] == "❌"
    assert any("none of the 2 articles could be downloaded" in e for e in out["errors"])


def test_never_raises_when_reading_breaks(tmp_path, monkeypatch, downloads):
    """A broken download step degrades the run; the week still comes from the database."""
    profile = _profile(tmp_path)
    make_clean_node(profile)(_state([_article("https://a.example/ok")]))

    def boom(urls, min_chars=0):
        raise RuntimeError("thread pool broken")
    monkeypatch.setattr(fulltext, "_download_all", boom)
    out = make_clean_node(profile)(_state([_article("https://a.example/other")]))
    assert out["run_log"][-1]["icon"] == "❌"
    assert any(e.startswith("clean: reading impossible") for e in out["errors"])
    assert out["clean_report"] == [] and [a["id"] for a in out["week"]] == ["ok"]


def test_never_raises_when_the_database_is_unusable(tmp_path, downloads):
    profile = _profile(tmp_path)
    (tmp_path / "d").write_text("a file where the data folder should be")
    out = make_clean_node(profile)(_state([_article("https://a.example/ok")]))
    assert out["run_log"][-1]["icon"] == "❌" and out["week"] == []
    assert len(out["errors"]) == 2      # the reading and the week


def test_earlier_failed_downloads_are_retried_without_being_collected(tmp_path, monkeypatch):
    """
    Last week's failed and refused downloads are not in this run's feeds any more (the
    window moved on): the clean step downloads them again from the base, within 21 days
    of their publication, and records their new status.
    """
    profile = _profile(tmp_path)
    db = _db(profile)
    monkeypatch.setattr(fulltext, "_download_all",
                        lambda urls, min_chars=0: [("failed", "") for _ in urls])
    make_clean_node(profile)(_state([
        _article("https://a.example/ok", "late", published="2026-11-20"),
        _article("https://a.example/other", "refused", published="2026-11-25"),
        _article("https://a.example/gone", "stale", published="2026-11-10")]))
    assert {r["status"] for r in store.known_articles(db, ["late", "refused", "stale"]).values()} \
        == {"failed"}

    asked = []

    def now_up(urls, min_chars=0):
        asked.extend(urls)
        return [PAGES[u] for u in urls]
    monkeypatch.setattr(fulltext, "_download_all", now_up)
    out = make_clean_node(profile)(_state([_article("https://a.example/short")]))
    # Collected first, then the retries oldest first; 11-10 is over 21 days before 12-05
    assert asked == ["https://a.example/short", "https://a.example/ok",
                     "https://a.example/other"]
    rows = {r["id"]: r for r in out["clean_report"]}
    assert rows["late"]["retry"] is True and rows["late"]["status"] == "ok"
    assert rows["refused"]["retry"] is True and rows["short"]["retry"] is False
    assert "stale" not in rows
    stored = store.known_articles(db, ["late", "stale"])
    assert stored["late"]["status"] == "ok" and stored["late"]["full_text"] == BODY
    assert stored["late"]["published"] == "2026-11-20"       # its own date, kept
    assert stored["stale"]["status"] == "failed"
    assert "1 collected + 2 earlier failed download(s) tried again" in out["run_log"][-1]["summary"]
    # A retry read late joins this week although published before the window start: it
    # was never in a newsletter (independent review, 2026-12-05)
    assert {a["id"] for a in out["week"]} == {"late", "refused"}


def test_retries_failing_again_are_not_called_an_outage(tmp_path, monkeypatch, downloads):
    """A site still down must not make every run look like a network outage."""
    profile = _profile(tmp_path)
    make_clean_node(profile)(_state([_article("https://a.example/down")]))
    out = make_clean_node(profile)(_state([_article("https://a.example/ok")]))
    assert out["clean_report"][1]["retry"] and out["clean_report"][1]["status"] == "failed"
    assert out["run_log"][-1]["icon"] == "🧹" and out["errors"] == []
    assert "retried on the next runs (up to 21 days after publication)" in \
        out["run_log"][-1]["summary"]


def test_no_collect_run_does_not_retry_downloads(tmp_path, downloads):
    profile = _profile(tmp_path)
    make_clean_node(profile)(_state([_article("https://a.example/down")]))
    downloads.clear()
    out = make_clean_node({**profile, "no_collect": True})(_state([]))
    assert downloads == [] and out["clean_report"] == []


def test_nothing_collected(tmp_path, downloads):
    out = make_clean_node(_profile(tmp_path))(_state([]))
    assert out["clean_report"] == [] and out["week"] == [] and downloads == []
    assert out["run_log"][-1]["icon"] == "🧹"


def test_the_v2_graph_runs_end_to_end(tmp_path, downloads, monkeypatch):
    """
    The whole v2 graph through LangGraph — collect → clean → analyse → similar → digest →
    check → render → send — with feeds, pages, the analysis model and the embeddings
    simulated: every key a node returns must be declared in WatchState, the week must reach
    the end of the run analysed, and the email must be written (file delivery).
    """
    from array import array
    from types import SimpleNamespace
    from trendsonar.nodes import analyse as an
    import httpx
    import yaml
    from trendsonar.config import load_profile
    from trendsonar.graph import build_graph
    from trendsonar.main import initial_state
    from trendsonar.nodes import collect as col
    from tests.briefs import READER

    paths = Paths(tmp_path / "config", tmp_path / "data", "test")
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    paths.settings_file.write_text(yaml.safe_dump({
        "ollama": {"base_url": "http://x", "model_filter": "f", "model_synthesize": "s"},
        "pipeline": {"max_articles_per_source": 8, "max_articles_for_synthesis": 50},
        "delivery": {"method": "file"}}))
    (folder / "profile.yaml").write_text(yaml.safe_dump({"features": []}))
    (folder / "reader.yaml").write_text(yaml.safe_dump(READER))
    (folder / "sources.yaml").write_text(yaml.safe_dump(
        {"feeds": [{"name": "A", "url": "https://a.example/rss"}]}))
    feed = ("<rss version='2.0'><channel><title>A</title><item><title>T</title>"
            "<link>https://a.example/ok</link><pubDate>Thu, 03 Dec 2026 08:00:00 +0000</pubDate>"
            "</item></channel></rss>").encode()
    real_client = httpx.Client
    monkeypatch.setattr(col.httpx, "Client", lambda **kw: real_client(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, content=feed)), **kw))

    answer = ('{"summary": "The article explains a technique.", "theses": [{"text": '
              '"A technique becomes common.", "quote": "not in the text at all, invented"}], '
              '"themes": ["technique"], "kind": "analysis"}')
    monkeypatch.setattr(an, "analysis_llm", lambda settings: SimpleNamespace(
        invoke=lambda messages: SimpleNamespace(content=answer, response_metadata={})))
    monkeypatch.setattr(an.analysis, "embed_texts", lambda url, model, texts: [
        array("f", [1.0, 0.0, 0.0]).tobytes() for _ in texts])

    result = build_graph(load_profile("p", paths)).invoke(initial_state("p", "2026-12-05"))
    assert result["collected"] and result["window"]["start"] == "2026-11-28"
    assert [r["status"] for r in result["clean_report"]] == ["ok"]
    assert [a["url"] for a in result["week"]] == ["https://a.example/ok"]
    assert result["week"][0]["summary"] == "The article explains a technique."
    assert result["week"][0]["theses"][0]["quote_ok"] is False
    assert [e["node"] for e in result["run_log"]] == [
        "collect", "clean", "analyse", "similar", "digest", "check", "render", "send"]
    assert result["similar"]["trends"] == []          # one article: nothing comes back
    assert "The article explains a technique." in result["email_html"]
    assert result["report_html"] and result["run_log"][-1]["icon"] != "📭"
