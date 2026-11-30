"""
Tests of the `read` node (src/trendsonar/nodes/fulltext.py): page-chrome cleaning, the
minimum-length gate, and which rejected articles `send` marks as seen. Network simulated
(fetch replaced, or httpx.MockTransport). French strings are data matched against French
pages, not project language.
"""

import sqlite3

import pytest

import trendsonar.nodes.fulltext as ft
from trendsonar.nodes.send import make_send_node
from trendsonar.paths import Paths


BODY = ("Ollama 0.13 changes how the KV cache is allocated on a single GPU. " * 30).strip()


# ── clean_extracted ──────────────────────────────────────────────────────────

class TestCleanExtracted:
    def test_normal_article_unchanged(self):
        text = "First paragraph of a real article.\n\nSecond paragraph, with figures: 1.5 GB."
        assert ft.clean_extracted(text) == text

    @pytest.mark.parametrize("chrome", [
        "You signed in with another tab or window. Reload to refresh your session.",
        "You signed out in another tab or window. Reload to refresh your session.",
        "You switched accounts on another tab or window. Reload to refresh your session.",
        "Dismiss alert",
        "A required part of this site couldn’t load. This may be due to a browser extension, "
        "network issues, or browser settings. Please check your connection, disable any ad "
        "blockers, or try using a different browser.",
        "Afin d'améliorer votre expérience sur notre site, nous utilisons des cookies.",
    ])
    def test_each_boilerplate_pattern_removed(self, chrome):
        assert ft.clean_extracted(f"{chrome}\n\n{BODY}") == BODY
        assert ft.clean_extracted(f"{BODY}\n\n{chrome}") == BODY

    def test_github_page_of_only_chrome_is_empty(self):
        """The 237-character GitHub "articles" of 2026-11-30: nothing is left."""
        chrome = ("You signed in with another tab or window. Reload to refresh your session. "
                  "You signed out in another tab or window. Reload to refresh your session. "
                  "You switched accounts on another tab or window. Reload to refresh your "
                  "session. Dismiss alert")
        assert ft.clean_extracted(chrome) == ""

    def test_the_decoder_subscription_box_cut_to_the_end(self):
        text = f"{BODY}\nTHE DECODER+\nSubscribe now\nAll our articles, no ads."
        assert ft.clean_extracted(text) == BODY
        text = f"{BODY}\nAI News Without the Hype – Curated by Humans\nJoin."
        assert ft.clean_extracted(text) == BODY

    @pytest.mark.parametrize("marker", [
        "Continue reading with a subscription",
        "Le contenu de cet article sera bientôt disponible",
        "Réservé aux abonnés",
    ])
    def test_teaser_returns_nothing(self, marker):
        assert ft.clean_extracted(f"{BODY}\n\n{marker}") == ""

    def test_empty_input(self):
        assert ft.clean_extracted("") == ""

    def test_teaser_marker_inside_a_long_free_article_is_kept(self):
        """
        French outlets badge inline "read also" links « Réservé aux abonnés » inside FREE
        articles: a 6,000-character article must not be emptied for good.
        """
        long_body = ("Un paragraphe complet de l'article gratuit, avec du contenu réel. " * 50)
        text = long_body + "\nLire aussi : un autre sujet — Réservé aux abonnés\n" + long_body
        assert len(text) > 6000
        cleaned = ft.clean_extracted(text, 1500)
        assert "Réservé aux abonnés" in cleaned and len(cleaned) > 6000

    def test_teaser_marker_at_the_end_of_a_long_text_empties_it(self):
        long_body = "A real paragraph that goes on for a while. " * 120
        assert ft.clean_extracted(long_body + "\nContinue reading with a subscription", 1500) == ""

    def test_the_decoder_name_mid_article_is_not_cut(self):
        """The box is trailing: a line starting with its name far from the end stays."""
        head = "Intro paragraph about a model release. " * 20
        tail = "Analysis paragraph that follows the quote. " * 40
        text = f"{head}\nAI News Without the Hype is the outlet's tagline, quoted here.\n{tail}"
        assert "AI News Without the Hype" in ft.clean_extracted(text, 1500)
        assert tail.strip()[-40:] in ft.clean_extracted(text, 1500)

    def test_nature_pattern_is_bounded(self):
        """Two distant phrases must not swallow the article between them."""
        middle = "Real article text between two unrelated phrases. " * 40
        text = ("A required part of this site couldn't load. " + middle
                + "You may also try a different browser.")
        assert middle.strip()[:60] in ft.clean_extracted(text, 1500)


# ── gate ─────────────────────────────────────────────────────────────────────

class TestGate:
    def test_threshold_boundary(self):
        assert ft.gate_text("ok", "x" * 1499, 1500)[0] == "short"
        assert ft.gate_text("ok", "x" * 1500, 1500) == ("ok", "x" * 1500)

    def test_length_measured_after_cleaning(self):
        """1,520 characters of which 74 are a GitHub banner: under the threshold once cleaned."""
        chrome = "You signed in with another tab or window. Reload to refresh your session.\n"
        status, cleaned = ft.gate_text("ok", chrome + "x" * 1446, 1500)
        assert status == "short" and len(cleaned) == 1446

    def test_teaser_and_nothing_left_are_empty(self):
        # A short text (< 2 × min_chars) carrying a marker anywhere is a teaser
        assert len(BODY) < 3000
        assert ft.gate_text("ok", "Réservé aux abonnés\n" + BODY, 1500) == ("empty", "")
        # A long text with the marker in its last characters is a teaser too
        long_text = BODY * 3 + " Réservé aux abonnés"
        assert ft.gate_text("ok", long_text, 1500) == ("empty", "")
        assert ft.gate_text("ok", "", 1500) == ("empty", "")

    def test_marker_in_the_middle_of_a_long_body_is_kept(self):
        text = BODY * 2 + "\nLire aussi — Réservé aux abonnés\n" + BODY * 2
        status, cleaned = ft.gate_text("ok", text, 1500)
        assert status == "ok" and "Réservé aux abonnés" in cleaned

    @pytest.mark.parametrize("status", ["blocked", "empty", "failed", "refused"])
    def test_download_status_kept(self, status):
        assert ft.gate_text(status, "", 1500) == (status, "")

    def test_setting_default(self):
        assert ft.min_article_chars({}) == 1500
        assert ft.min_article_chars({"min_article_chars": 800}) == 800


# ── read node ────────────────────────────────────────────────────────────────

def _article(i: str) -> dict:
    return {"id": i, "title": f"Title {i}", "url": f"https://news.example/{i}",
            "source": "Src", "published": "2026-11-28", "summary": "one sentence", "score": 0.0}


PAGES = {
    "https://news.example/long": ("ok", BODY),
    "https://news.example/short": ("ok", "x" * 1499),
    "https://news.example/paywall": ("blocked", ""),
    "https://news.example/gone": ("empty", ""),
    "https://news.example/down": ("failed", ""),
    "https://news.example/internal": ("refused", ""),
}


def _profile(tmp_path, **pipeline) -> dict:
    return {"name": "p", "display_name": "P", "email": {},
            "paths": Paths(tmp_path / "config", tmp_path / "data"),
            "settings": {"pipeline": pipeline, "delivery": {"method": "file"}}}


@pytest.fixture
def fake_fetch(monkeypatch):
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: PAGES[url])


def test_read_node_keeps_long_articles_with_their_text(tmp_path, fake_fetch, capsys):
    articles = [_article(k) for k in ("long", "short", "paywall", "gone", "down", "internal")]
    out = ft.make_read_node(_profile(tmp_path))({"articles_raw": articles, "run_log": []})

    assert [a["id"] for a in out["articles_read"]] == ["long"]
    assert out["articles_read"][0]["full_text"] == BODY
    # Final rejections are passed on for marking; failures and refusals are not
    assert [a["id"] for a in out["articles_rejected"]] == ["short", "paywall", "gone"]
    # The input list is untouched: accounts reads articles_raw, a short notice included
    assert "full_text" not in articles[0]

    line = out["run_log"][-1]
    assert line["node"] == "read"
    assert line["summary"] == ("6 downloaded · 1 kept (≥1,500 chars) · rejected: 1 short, "
                               "1 blocked, 1 empty · 1 failed, 1 refused (non-public address) "
                               "(retried)")
    # One line per article turned down, with its length, for the maintainer
    assert "short     1,499 chars · Src · Title short" in capsys.readouterr().out


def test_read_node_lists_sources_with_nothing_kept(tmp_path, fake_fetch):
    """A source whose articles were all turned down is named, with its count."""
    articles = [_article("long"),
                {**_article("paywall"), "source": "Paywalled"},
                {**_article("short"), "source": "Briefs"},
                {**_article("gone"), "source": "Briefs"},
                {**_article("down"), "source": "Src"}]
    out = ft.make_read_node(_profile(tmp_path))({"articles_raw": articles, "run_log": []})
    summary = out["run_log"][-1]["summary"]
    # Src had one article kept: not listed. Briefs (2) comes before Paywalled (1).
    assert summary.endswith(" · nothing kept from: Briefs (2), Paywalled (1)")


def test_read_node_threshold_from_settings(tmp_path, fake_fetch):
    node = ft.make_read_node(_profile(tmp_path, min_article_chars=1000))
    out = node({"articles_raw": [_article("short")], "run_log": []})
    assert [a["id"] for a in out["articles_read"]] == ["short"]


def test_read_node_all_downloads_failed_is_loud(tmp_path, fake_fetch):
    """Every article failed or refused: ❌ and an error, not a quiet 📖 line."""
    out = ft.make_read_node(_profile(tmp_path))(
        {"articles_raw": [_article("down"), _article("internal")], "run_log": [], "errors": []})
    assert out["articles_read"] == [] and out["articles_rejected"] == []
    assert out["run_log"][-1]["icon"] == "❌"
    assert out["errors"] and "none of the 2 articles could be downloaded" in out["errors"][0]


def test_read_node_normal_run_adds_no_error(tmp_path, fake_fetch):
    out = ft.make_read_node(_profile(tmp_path))(
        {"articles_raw": [_article("down"), _article("short")], "run_log": [], "errors": []})
    assert out["run_log"][-1]["icon"] == "📖" and out["errors"] == []


def test_second_chance_extraction_before_short(monkeypatch):
    """Precise extraction too short, recall extraction long: the long text is kept."""
    import httpx
    monkeypatch.setattr(ft, "extract_text",
                        lambda html, recall=False: BODY if recall else "Lead only.")
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="<html></html>")))
    assert ft.fetch_article("https://x/a", client, 1500) == ("ok", BODY)
    # Without min_chars (or when recall is no better), the precise text is returned
    assert ft.fetch_article("https://x/a", client) == ("ok", "Lead only.")
    monkeypatch.setattr(ft, "extract_text", lambda html, recall=False: "Lead only.")
    assert ft.fetch_article("https://x/a", client, 1500) == ("ok", "Lead only.")


def test_second_chance_not_tried_when_precise_text_is_long(monkeypatch):
    import httpx
    calls = []
    monkeypatch.setattr(ft, "extract_text",
                        lambda html, recall=False: calls.append(recall) or BODY)
    client = httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, text="<html></html>")))
    ft.fetch_article("https://x/a", client, 1500)
    assert calls == [False]


def test_read_node_total_failure_passes_nothing_and_marks_nothing(tmp_path, monkeypatch):
    def boom(urls):
        raise RuntimeError("thread pool broken")
    monkeypatch.setattr(ft, "_download_all", boom)
    out = ft.make_read_node(_profile(tmp_path))(
        {"articles_raw": [_article("long")], "run_log": [], "errors": []})
    assert out["articles_read"] == [] and out["articles_rejected"] == []
    assert out["errors"] and out["run_log"][-1]["icon"] == "❌"


def test_read_node_uses_the_guarded_client(tmp_path, monkeypatch):
    """Through the real client: an internal URL is never requested and is retried, not rejected."""
    import httpx
    monkeypatch.setattr(ft, "_resolve", lambda host: ["93.184.215.14"])
    requested = []

    def handler(request):
        requested.append(str(request.url))
        return httpx.Response(200, text=f"<html><body><article><p>{BODY}</p></article></body></html>")

    real_client = httpx.Client
    monkeypatch.setattr(ft.httpx, "Client",
                        lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    internal = {**_article("i"), "url": "http://127.0.0.1:11434/api/tags"}
    out = ft.make_read_node(_profile(tmp_path))(
        {"articles_raw": [internal, _article("long")], "run_log": []})
    assert requested == ["https://news.example/long"]
    assert [a["id"] for a in out["articles_read"]] == ["long"]
    assert out["articles_rejected"] == []


# ── seen-marking after delivery ──────────────────────────────────────────────

def _seen(profile) -> set:
    db = profile["paths"].db("p")
    if not db.exists():
        return set()
    with sqlite3.connect(db) as conn:
        return {r[0] for r in conn.execute("SELECT id FROM seen_articles")}


def test_send_marks_final_rejections_not_failures(tmp_path, fake_fetch):
    profile = _profile(tmp_path)
    articles = [_article(k) for k in ("long", "short", "paywall", "down", "internal")]
    out = ft.make_read_node(profile)({"articles_raw": articles, "run_log": []})
    scored = [{**a, "score": 7.0} for a in out["articles_read"]]
    state = {"digest_html": "<p>d</p>", "run_date": "2026-11-30", "errors": [], "run_log": [],
             "articles_scored": scored, "articles_rejected": out["articles_rejected"]}
    sent = make_send_node(profile)(state)
    assert not sent["errors"]
    assert _seen(profile) == {"long", "short", "paywall"}
    assert "1 scored + 2 rejected marked seen" in sent["run_log"][-1]["summary"]


def test_rejections_not_marked_when_delivery_fails(tmp_path, fake_fetch):
    profile = _profile(tmp_path)
    (tmp_path / "data").write_text("a file where the data folder should be")
    state = {"digest_html": "<p>d</p>", "run_date": "2026-11-30", "errors": [], "run_log": [],
             "articles_scored": [], "articles_rejected": [_article("short")]}
    sent = make_send_node(profile)(state)
    assert sent["errors"] and "no article marked seen" in sent["run_log"][-1]["summary"]
