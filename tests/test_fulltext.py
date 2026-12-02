"""
Tests of the full-text reading (src/trendsonar/nodes/fulltext.py) and of the figure check
(src/trendsonar/nodes/grounding.py, check_figures). Network and LLM simulated. The article fixtures
are French text samples on purpose: they are data, not project language.
"""

import sqlite3

import pytest
import httpx

import trendsonar.nodes.fulltext as ft
from trendsonar.nodes.filter import _init_corpus_db
from trendsonar.nodes.grounding import check_figures, render_figures
from trendsonar.nodes.synthesize import _format_articles


ARTICLE_HTML = """<html><head><title>X</title></head><body>
<nav>Accueil · Rubriques · Abonnez-vous</nav>
<article><h1>Mistral lève 1,7 milliard d'euros</h1>
<p>La start-up française Mistral AI a annoncé mardi une levée de 1,7 milliard d'euros,
menée par ASML, qui valorise l'entreprise 11,7 milliards d'euros.</p>
<p>Le néerlandais ASML apporte 1,3 milliard et devient premier actionnaire avec 11 % du
capital. L'opération est la plus importante jamais réalisée par une start-up européenne
de l'intelligence artificielle, selon le communiqué.</p>
<p>La société emploie 350 personnes, contre 150 un an plus tôt.</p>
</article><footer>Mentions légales · Cookies</footer></body></html>"""


# ── Extraction and download ──────────────────────────────────────────────

def test_extract_text_keeps_the_article_not_the_menu():
    text = ft.extract_text(ARTICLE_HTML)
    assert "1,7 milliard" in text and "350 personnes" in text
    assert "Abonnez-vous" not in text and "Mentions légales" not in text


def _client(status, body=""):
    return httpx.Client(transport=httpx.MockTransport(
        lambda request: httpx.Response(status, text=body)))


def test_fetch_article_statuses():
    assert ft.fetch_article("https://x/a", _client(200, ARTICLE_HTML))[0] == "ok"
    assert ft.fetch_article("https://x/a", _client(403)) == ("blocked", "")
    assert ft.fetch_article("https://x/a", _client(402)) == ("blocked", "")
    assert ft.fetch_article("https://x/a", _client(404)) == ("empty", "")
    assert ft.fetch_article("https://x/a", _client(503)) == ("failed", "")


def test_fetch_article_network_failure():
    def boom(request):
        raise httpx.ConnectError("DNS")
    client = httpx.Client(transport=httpx.MockTransport(boom))
    assert ft.fetch_article("https://x/a", client) == ("failed", "")


def test_verified_sentences_discards_what_is_not_in_the_article():
    """Real case of 2026-10-15: "recently departed" translated as "décédé récemment"."""
    source = ("Ezra Klein's new interview with recently departed AI employee David Robinson "
              "only furthers my sense that these companies are in wildly over their heads.")
    reply = ("<think>…</think>\n"
             "- Ezra Klein’s new interview with recently departed AI employee David Robinson\n"
             "Selon David Robinson, employé d'Anthropic décédé récemment, l'industrie déraille.\n"
             "1. only furthers my sense that these companies are in wildly over their heads.\n"
             "NOT_AN_ARTICLE\n")
    kept = ft.verified_sentences(reply, source)
    assert kept == ["Ezra Klein’s new interview with recently departed AI employee David Robinson",
                    "only furthers my sense that these companies are in wildly over their heads."]


def test_verified_sentences_two_glued_sentences():
    source = "Dougs lève 50 millions d'euros auprès d'Expedition.\n\nRachat\n\nLa société vise l'Europe entière."
    reply = "Dougs lève 50 millions d'euros auprès d'Expedition. La société vise l'Europe entière.\n"
    assert ft.verified_sentences(reply, source) == [
        "Dougs lève 50 millions d'euros auprès d'Expedition.", "La société vise l'Europe entière."]


def test_lead_and_build_brief():
    assert ft.lead("Court.") == "Court."
    long = "Une phrase assez longue pour remplir le début. " * 40
    assert len(ft.lead(long)) <= 700 and ft.lead(long).endswith(".")
    phrases = ["A" * 500, "B" * 300, "C" * 300]
    assert ft.build_brief(phrases) == "A" * 500 + " " + "B" * 300
    assert ft.build_brief(["X" * 2000]).endswith("…")


# ── Enriched selection, database cache ─────────────────────────────────────────

class FakeLLM:
    def __init__(self, reply="Phrase longue numéro un qui figure bien dans le texte."):
        self.calls, self.reply = 0, reply

    def invoke(self, messages):
        self.calls += 1
        return type("R", (), {"content": self.reply})()


def _db(tmp_path, rows):
    db = tmp_path / "p.db"
    _init_corpus_db(db)
    with sqlite3.connect(db) as conn:
        conn.executemany(
            "INSERT INTO articles_corpus (id, url, title, source, summary, published, score) "
            "VALUES (?, ?, ?, ?, ?, '2026-10-14', 8)", rows)
    return db


def _load(db_path, *a):
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute("SELECT * FROM articles_corpus")]


PIPELINE = {"max_articles_for_synthesis": 50}


LONG_TEXT = ("Phrase longue numéro un qui figure bien dans le texte. "
             + "Le reste de l'article développe le sujet sur plusieurs paragraphes. " * 30)


def _load_real(db_path, *args):
    """The real selection, as synthesize computes it (gate on status and length included)."""
    from trendsonar.nodes.synthesize import _load_corpus
    return _load_corpus(db_path, *args)


def test_enrich_reads_legacy_rows_once_and_caches(tmp_path, monkeypatch):
    """
    Rows collected before 2026-11-30 (never read) are read once by the transition pass;
    those failing the gate get a final status and are never selected.
    """
    db = _db(tmp_path, [("a", "https://x/a", "Mistral", "Le Monde", "court"),
                        ("b", "https://x/b", "Paywall", "FT", "résumé FT"),
                        ("c", "https://x/c", "Note", "GitHub", "v1")])
    pages = {"https://x/a": ("ok", LONG_TEXT),
             "https://x/b": ("blocked", ""),
             "https://x/c": ("ok", "Correctif du chargement des modèles quantifiés en Q4.")}
    fetched = []
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: fetched.append(url) or pages[url])
    llm = FakeLLM()

    stats = ft._enrich_selection(db, PIPELINE, llm, _load_real)
    assert stats["legacy_fetched"] == 3
    assert stats["legacy_counts"] == {"ok": 1, "blocked": 1, "short": 1}
    assert stats["selected"] == 1 and stats["read"] == 1 and llm.calls == 1
    rows = {r["id"]: r for r in _load(db)}
    assert rows["a"]["brief"] == "Phrase longue numéro un qui figure bien dans le texte."
    assert rows["b"]["fetch_status"] == "blocked" and rows["c"]["fetch_status"] == "short"
    assert rows["c"]["full_text"] is None

    # Second run: everything is settled, nothing is downloaded or summarized again
    fetched.clear()
    stats = ft._enrich_selection(db, PIPELINE, llm, _load_real)
    assert fetched == [] and stats["briefed"] == 0 and stats["read"] == 1
    assert stats["legacy_fetched"] == 0


def test_enrich_does_not_download_articles_read_before_the_filter(tmp_path, monkeypatch):
    """A row stored by the filter with its text (status ok) is never fetched again."""
    from trendsonar.nodes.filter import _save_to_corpus
    db = tmp_path / "p.db"
    _init_corpus_db(db)
    _save_to_corpus([{"id": "a", "url": "https://x/a", "title": "T", "source": "S",
                      "summary": "s", "published": "2026-11-28", "score": 8.0,
                      "full_text": LONG_TEXT}], db)
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: pytest.fail("downloaded"))
    stats = ft._enrich_selection(db, PIPELINE, FakeLLM(), _load_real)
    assert stats["legacy_fetched"] == 0 and stats["selected"] == 1 and stats["read"] == 1


def test_cached_texts_cleaned_again(tmp_path):
    """
    Texts cached before clean_extracted: chrome removed and the brief dropped so it is made
    again; a text that falls under the minimum becomes `short` and leaves the selection.
    """
    nature_box = ("A required part of this site couldn’t load. This may be due to a browser "
                  "extension, network issues, or browser settings. Please check your "
                  "connection, disable any ad blockers, or try using a different browser.")
    db = _db(tmp_path, [("long", "https://x/l", "T", "S", "s"),
                        ("chrome", "https://x/c", "T", "S", "s"),
                        ("clean", "https://x/k", "T", "S", "s")])
    with sqlite3.connect(db) as conn:
        ft.init_fulltext_columns(db)
        conn.execute("UPDATE articles_corpus SET fetch_status = 'ok', brief = 'old brief'")
        conn.execute("UPDATE articles_corpus SET full_text = ? WHERE id = 'long'",
                     (nature_box + "\n\n" + LONG_TEXT,))
        conn.execute("UPDATE articles_corpus SET full_text = ? WHERE id = 'chrome'",
                     (nature_box,))
        conn.execute("UPDATE articles_corpus SET full_text = ? WHERE id = 'clean'",
                     (LONG_TEXT.strip(),))
    stats = ft._settle_window(db, PIPELINE, 1500)
    assert stats["recleaned"] == 2 and stats["demoted"] == 1

    rows = {r["id"]: r for r in _load(db)}
    assert rows["long"]["full_text"] == LONG_TEXT.strip() and rows["long"]["brief"] is None
    assert rows["chrome"]["fetch_status"] == "empty"
    assert rows["clean"]["brief"] == "old brief"   # untouched

    # min_article_chars raised later: an unchanged text now under it is demoted for good,
    # and counted as demoted only, not as "cleaned again"
    stats = ft._settle_window(db, PIPELINE, 5000)
    assert stats["recleaned"] == 0 and stats["demoted"] == 2


def test_load_corpus_selects_only_long_articles_read_in_full(tmp_path):
    db = _db(tmp_path, [(i, f"https://x/{i}", "T", f"S{i}", "s")
                        for i in ("ok", "edge", "under", "short", "never", "failed")])
    ft.init_fulltext_columns(db)
    with sqlite3.connect(db) as conn:
        for i, status, text in [("ok", "ok", "x" * 3000), ("edge", "ok", "x" * 1500),
                                ("under", "ok", "x" * 1499), ("short", "short", "x" * 800),
                                ("never", None, None), ("failed", "failed", None)]:
            conn.execute("UPDATE articles_corpus SET fetch_status = ?, full_text = ? "
                         "WHERE id = ?", (status, text, i))
    assert {a["id"] for a in _load_real(db, 14, 50, 5, 42, 1500)} == {"ok", "edge"}
    assert {a["id"] for a in _load_real(db, 14, 50, 5, 42)} == {"ok", "edge"}  # default 1,500
    assert {a["id"] for a in _load_real(db, 14, 50, 5, 42, 1000)} == {"ok", "edge", "under"}


def test_enrich_long_text_goes_through_the_model(tmp_path, monkeypatch):
    db = _db(tmp_path, [("a", "https://x/a", "Long", "Src", "x")])
    text = "Phrase longue numéro un qui figure bien dans le texte. " + "Remplissage. " * 200
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: ("ok", text))
    llm = FakeLLM()
    stats = ft._enrich_selection(db, PIPELINE, llm, _load)
    assert llm.calls == 1 and stats["read"] == 1 and stats["sentences_kept"] == 1
    assert _load(db)[0]["brief"] == "Phrase longue numéro un qui figure bien dans le texte."


def test_enrich_invented_sentences_fall_back_to_the_start(tmp_path, monkeypatch):
    """The model rephrases everything: the brief becomes the start of the article, never its prose."""
    db = _db(tmp_path, [("a", "https://x/a", "Long", "Src", "x")])
    text = "Le vrai début de l'article. " * 100
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: ("ok", text))
    stats = ft._enrich_selection(db, PIPELINE, FakeLLM("Une phrase inventée de toutes pièces."), _load)
    assert stats["lead_fallback"] == 1
    assert _load(db)[0]["brief"].startswith("Le vrai début de l'article.")


def test_enrich_model_says_not_an_article(tmp_path, monkeypatch):
    """Consent page extracted: the model answers NOT_AN_ARTICLE, the article becomes unread again."""
    db = _db(tmp_path, [("a", "https://x/a", "T", "Src", "x")])
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: ("ok", "Cookies. " * 300))
    stats = ft._enrich_selection(db, PIPELINE, FakeLLM("NOT_AN_ARTICLE"), _load)
    row = _load(db)[0]
    assert stats["read"] == 0 and row["fetch_status"] == "empty" and not row["full_text"]


def test_enrich_network_failure_retried(tmp_path, monkeypatch):
    db = _db(tmp_path, [("a", "https://x/a", "T", "Src", "x")])
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: ("failed", ""))
    ft._enrich_selection(db, PIPELINE, FakeLLM(), _load)
    calls = []
    monkeypatch.setattr(ft, "fetch_article", lambda url, client, *_: calls.append(url) or ("failed", ""))
    ft._enrich_selection(db, PIPELINE, FakeLLM(), _load)
    assert calls == ["https://x/a"]


def test_enrich_short_legacy_text_never_selected(tmp_path, monkeypatch):
    """A legacy row whose text is under min_article_chars becomes `short`, final."""
    db = _db(tmp_path, [("a", "https://x/a", "T", "Src", "Le même chapô que la page.")])
    monkeypatch.setattr(ft, "fetch_article",
                        lambda url, client, *_: ("ok", "Le même chapô que la page. Lire aussi."))
    stats = ft._enrich_selection(db, PIPELINE, FakeLLM(), _load_real)
    assert stats["selected"] == 0 and _load(db)[0]["fetch_status"] == "short"
    assert "short" in ft.FINAL_STATUSES


def test_migration_existing_database(tmp_path):
    """A database from before 2026-10-15 gains the columns without losing its articles."""
    db = tmp_path / "old.db"
    with sqlite3.connect(db) as conn:
        conn.execute("CREATE TABLE articles_corpus (id TEXT PRIMARY KEY, url TEXT, "
                     "title TEXT, source TEXT, summary TEXT, published TEXT, score REAL, "
                     "collected_at TEXT)")
        conn.execute("INSERT INTO articles_corpus (id) VALUES ('a')")
    ft.init_fulltext_columns(db)
    ft.init_fulltext_columns(db)  # idempotent
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(articles_corpus)")}
        assert {"full_text", "brief", "fetch_status"} <= cols
        assert conn.execute("SELECT count(*) FROM articles_corpus").fetchone()[0] == 1


def test_format_articles_flags_unread_articles():
    base = {"title": "T", "source": "S", "score": 8.0, "url": "u", "published": "2026-10-14"}
    out = _format_articles([dict(base, brief="Brief.", summary="r"),
                            dict(base, brief=None, summary="résumé RSS")])
    assert "Brief (article read in full): Brief." in out
    assert "Feed summary (article NOT read): résumé RSS" in out


# ── Figure check (grounding) ─────────────────────────────────────

def _corpus():
    return [
        {"title": "Mistral lève", "source": "Le Monde", "summary": "",
         "full_text": "Levée de 1,7 milliard d'euros, valorisation 11.7 billion, 11 % du capital, "
                      "350 salariés, $2.3bn de chiffre d'affaires, 1,500 clients."},
        {"title": "Paywall", "source": "FT", "summary": "Résumé", "full_text": None},
    ]


def test_figures_found_under_all_notations():
    digest = ("## Mistral\n\nMistral lève 1,7 milliard [1], valorisée 11,7 milliards [1], "
              "11 % du capital, 350 salariés, 2,3 milliards de dollars de revenus et "
              "1 500 clients [1].\n")
    findings, n = check_figures(digest, _corpus())
    assert findings == [] and n == 1  # a single citing line, all figures found


def test_invented_figure_flagged():
    digest = "## Mistral\n\nLa levée atteint 2,1 milliards d'euros [1].\n"
    findings, n = check_figures(digest, _corpus())
    assert n == 1 and findings[0]["figures"] == ["2,1"] and findings[0]["cited"] == [1]
    assert "2,1" in render_figures(findings)


def test_line_citing_an_unread_article_not_checked():
    digest = "## FT\n\nLe FT avance 42 % [2].\n\nEt 99 % selon [1][2].\n"
    findings, n = check_figures(digest, _corpus())
    assert findings == [] and n == 0


def test_dates_versions_identifiers_years_ignored():
    digest = ("## Suivi\n\nDéjà signalée le 22/09/2026 [1]. La CVE-2026-41234 touche "
              "Ollama v0.40.1 et qwen3.8:27b depuis 2025, à 07:00, sur 3 sources [1].\n")
    findings, n = check_figures(digest, _corpus())
    assert findings == [] and n == 0


def test_headings_and_lines_without_citation_ignored():
    digest = "## 48 % de hausse [1]\n\nAucune citation ici : 77 %.\n"
    assert check_figures(digest, _corpus()) == ([], 0)


def test_dates_in_words_and_numbers_ignored():
    """False positives of the first real trial (business profile, 2026-10-15)."""
    digest = ("## Suivi\n\nTrois articles publiés entre le 13 et le 14 octobre [1], sur la "
              "fenêtre du 24 août au 9 octobre, Oct. 14 [1] ; les newsletters #107, #110 et "
              "le n°3 [1].\n")
    assert check_figures(digest, _corpus()) == ([], 0)


def test_figure_next_to_a_date_stays_checked():
    digest = "## X\n\nLe 14 octobre, la levée atteint 2,1 milliards [1].\n"
    findings, n = check_figures(digest, _corpus())
    assert n == 1 and findings[0]["figures"] == ["2,1"]


def test_setup_figures_supplied_by_the_prompt_accepted():
    """Real false positives (local-ai, 2026-11-20): the card, its memory and the installed
    model come from the prompt, not from the cited article."""
    digest = ("## X\n\nMistral Large 4 : inadapté à 24 Go VRAM sur la RTX 3090, "
              "et 2,1 milliards [1].\n")
    prompt_context = "Serveur : RTX 3090 Ti (24GB VRAM, Ollama). Modèles installés : qwen3.8:27b"
    findings, n = check_figures(digest, _corpus(), prompt_context)
    # 24 and 3090 come from the prompt; 2,1 remains an invented figure
    assert n == 1 and findings[0]["figures"] == ["2,1"]
    # Without context, the old behavior: all three are flagged
    assert check_figures(digest, _corpus())[0][0]["figures"] == ["24", "3090", "2,1"]


def test_line_counter_never_above_100_percent():
    """The log displayed "248/83 sentences found" (business profile, 2026-11-16): a line that glues two
    sentences of the article counted double in the numerator."""
    source = ("Dougs lève 50 millions d'euros auprès d'Expedition.\n\nRachat\n\n"
              "La société vise l'Europe entière.")
    reply = ("<think>x\ny</think>\n"
             "Dougs lève 50 millions d'euros auprès d'Expedition. La société vise l'Europe entière.\n"
             "Phrase inventée qui ne figure nulle part dans l'article.\n\n")
    assert ft.count_verified_lines(reply, source) == (1, 2)


def test_numeric_date_list_ignored():
    """Real false positive (local-ai, 2026-11-26): "(19 et 23/11)" flagged "19"."""
    digest = ("## X\n\nRecyclage de vieilles cartes (19 et 23/11), puis 3, 5 et 9/10 [1].\n\n"
              "Mais la levée atteint 2,1 milliards (19 et 23/11) [1].\n")
    findings, n = check_figures(digest, _corpus())
    assert n == 1 and findings[0]["figures"] == ["2,1"]


# ── Refusing non-public addresses (SSRF) ─────────────────────────────────────

def _fake_dns(table):
    return lambda host: table[host]


class TestPublicUrlCheck:
    @pytest.mark.parametrize("url", [
        "http://127.0.0.1:11434/api/tags", "http://localhost/", "http://[::1]/",
        "http://10.0.0.5/", "http://192.168.1.1/admin", "http://169.254.169.254/latest/meta-data",
        "http://100.64.0.1/", "http://[::ffff:127.0.0.1]/", "http://0.0.0.0/",
        "http://224.0.0.1/", "file:///etc/passwd", "ftp://example.org/x", "http:///nohost",
        "http://[::127.0.0.1]/", "http://[64:ff9b::7f00:1]/", "http://[64:ff9b::a9fe:a9fe]/",
    ])
    def test_refused(self, url):
        dns = _fake_dns({"localhost": ["127.0.0.1"]})
        with pytest.raises(ft.UnsafeURL):
            ft.check_public_url(url, resolve=dns)

    def test_public_host_accepted(self):
        ft.check_public_url("https://example.org/a", resolve=_fake_dns({"example.org": ["93.184.215.14"]}))

    def test_host_with_one_private_address_refused(self):
        """A name resolving to a public AND a private address is refused."""
        dns = _fake_dns({"mixed.example": ["93.184.215.14", "10.1.2.3"]})
        with pytest.raises(ft.UnsafeURL):
            ft.check_public_url("https://mixed.example/", resolve=dns)

    def test_redirect_to_private_address_is_refused(self, monkeypatch):
        """The hook runs on every hop: a public page redirecting inward is refused."""
        monkeypatch.setattr(ft, "_resolve", _fake_dns({"news.example": ["93.184.215.14"]}))

        def handler(request):
            if request.url.host == "news.example":
                return httpx.Response(302, headers={"Location": "http://127.0.0.1:11434/api/tags"})
            return httpx.Response(200, text="<html><body>internal</body></html>")

        client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True,
                              event_hooks={"request": [ft._check_request]})
        assert ft.fetch_article("https://news.example/a", client) == ("refused", "")

    def test_nat64_of_a_public_address_accepted(self):
        ft.check_public_url("http://[64:ff9b::5db8:d70e]/")   # 93.184.215.14

    def test_dns_failure_is_transient_not_blocked(self, monkeypatch):
        def no_dns(host):
            raise OSError("Temporary failure in name resolution")
        monkeypatch.setattr(ft, "_resolve", no_dns)
        client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200)),
                              event_hooks={"request": [ft._check_request]})
        assert ft.fetch_article("https://news.example/a", client) == ("failed", "")

    def test_production_client_carries_the_guard(self, tmp_path, monkeypatch):
        """
        Through _enrich_selection (transition pass), with the client it builds itself: an
        internal URL in the corpus is never requested, ends `refused`, and is retried on
        the next run.
        """
        db = _db(tmp_path, [("i", "http://127.0.0.1:11434/api/tags", "T", "Src", "x"),
                            ("p", "https://news.example/a", "T", "Src", "x")])
        monkeypatch.setattr(ft, "_resolve", _fake_dns({"news.example": ["93.184.215.14"]}))
        requested = []

        def handler(request):
            requested.append(str(request.url))
            return httpx.Response(200, text=ARTICLE_HTML)

        real_client = httpx.Client
        monkeypatch.setattr(ft.httpx, "Client",
                            lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
        stats = ft._enrich_selection(db, PIPELINE, FakeLLM(), _load)
        rows = {r["id"]: r for r in _load(db)}
        assert rows["i"]["fetch_status"] == "refused" and stats["legacy_counts"]["refused"] == 1
        assert requested == ["https://news.example/a"]
        assert "refused" not in ft.FINAL_STATUSES


def test_claude_refusal_on_one_brief_does_not_stop_the_others(tmp_path):
    """
    ClaudeAnswerError (refusal of THIS article) skips one brief; a plain exception (server
    down) still stops briefing, as before.
    """
    from trendsonar.llm import ClaudeAnswerError
    from trendsonar.nodes.filter import _save_to_corpus
    db = tmp_path / "p.db"
    _init_corpus_db(db)
    _save_to_corpus([{"id": i, "url": f"https://x/{i}", "title": f"T{i}", "source": f"S{i}",
                      "summary": "s", "published": "2026-11-28", "score": 8.0,
                      "full_text": LONG_TEXT} for i in ("a", "b")], db)
    calls = []

    class RefusesFirst:
        def invoke(self, messages):
            calls.append(1)
            if len(calls) == 1:
                raise ClaudeAnswerError("refusal")
            return FakeLLM().invoke(messages)
    stats = ft._enrich_selection(db, PIPELINE, RefusesFirst(), _load_real)
    assert len(calls) == 2 and stats["brief_errors"] == 1 and stats["briefed"] == 1
