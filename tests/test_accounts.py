"""
Tests for the article <-> account matching ("Signals on your accounts" block).

The matching is deterministic: these tests fix what it must find and, above all, what it
must NOT find. A false signal is not harmless: it pushes the reader to write to a prospect
on the strength of an article that does not concern them.

The accounts come from `tests/fixtures/accounts.yaml`: fictitious companies, one per
matching rule. The article texts below are French AND English on purpose: the matching
runs against real articles in both languages.

No network, no LLM, no real clock: `now` is fixed.
"""

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from trendsonar.nodes.accounts import (
    compile_accounts,
    detect_events,
    load_accounts_file,
    make_accounts_node,
    match_signals,
    normalize,
    render_signals,
)
from trendsonar.nodes.synthesize import AUDIT_SLOT
from trendsonar.paths import Paths

NOW = datetime(2026, 10, 7, 12, 0, tzinfo=timezone.utc)

FIXTURES = Path(__file__).parent / "fixtures"
RAW = load_accounts_file("business", FIXTURES)
ACCOUNTS = compile_accounts(RAW["accounts"])


def art(title, summary="", days_ago=2, url=None, source="Maddyness"):
    """Builds a minimal article published `days_ago` days ago."""
    return {
        "title": title,
        "summary": summary,
        "url": url or f"https://example.org/{abs(hash(title))}",
        "source": source,
        "published": (NOW - timedelta(days=days_ago)).isoformat(),
    }


def accounts_of(signals):
    return sorted({s["account"] for s in signals})


def profile_with_fixture(tmp_path, name="business", fixture="accounts.yaml"):
    """A profile whose own folder holds a copy of the fixture, as load_profile builds it."""
    paths = Paths(tmp_path / "config", tmp_path / "data")
    folder = paths.profile_dir(name)
    folder.mkdir(parents=True)
    if fixture:
        shutil.copy(FIXTURES / fixture, folder / "accounts.yaml")
    return {"name": name, "paths": paths}


class TestNormalization:
    def test_accents_and_case(self):
        assert normalize("VARÉNIA lève 10 M€") == "varenia leve 10 m€"

    def test_typographic_apostrophes(self):
        assert normalize("l’acquisition") == "l'acquisition"


class TestAccountNames:
    def test_unaccented_name_finds_the_accented_account(self):
        """English headlines often write "Varenia": the account must be found."""
        s = match_signals([art("Varenia raises €12m for remote monitoring")], ACCOUNTS, 21, NOW)
        assert accounts_of(s) == ["Varénia"]

    def test_word_boundary(self):
        """"Quillora" must not be found in "Quilloran" nor in "Quilloraenergy"."""
        s = match_signals([art("Quilloran lève 5 M€"), art("Quilloraenergy acquires a startup")],
                          ACCOUNTS, 21, NOW)
        assert s == []

    def test_alias(self):
        s = match_signals([art("Morvelle mène un tour de table de 40 M€")], ACCOUNTS, 21, NOW)
        assert accounts_of(s) == ["Morvelle Capital Partners"]

    def test_name_with_ampersand(self):
        """A name containing "&" is found despite the absence of a \\b boundary on the symbol."""
        s = match_signals([art("Barlow & Barlow Ventures leads Series B in a medtech")],
                          ACCOUNTS, 21, NOW)
        assert accounts_of(s) == ["Barlow & Barlow Ventures – BBV"]

    def test_the_parent_group_alone_is_not_enough(self):
        """Plain "Barlow & Barlow" is the parent group, not its investment arm."""
        s = match_signals([art("Barlow & Barlow acquires a surgical robotics company")],
                          ACCOUNTS, 21, NOW)
        assert s == []

    def test_an_article_can_concern_two_accounts(self):
        s = match_signals([art("Quillora lève 50 M€ auprès de Morvelle")], ACCOUNTS, 21, NOW)
        assert accounts_of(s) == ["Morvelle Capital Partners", "Quillora"]


class TestAmbiguousNames:
    def test_resonance_common_word_ignored(self):
        """"resonance" is a common word: without health context, no signal."""
        s = match_signals([art("Brand resonance: a retailer acquires a logistics startup")],
                          ACCOUNTS, 21, NOW)
        assert s == []

    def test_resonance_in_health_context(self):
        s = match_signals([art("Resonance lève 20 M€ pour la télésurveillance en oncologie")],
                          ACCOUNTS, 21, NOW)
        assert accounts_of(s) == ["Resonance"]

    def test_clementine_fruit_ignored(self):
        s = match_signals([art("Clementine harvest: a fruit cooperative acquires a rival packer")],
                          ACCOUNTS, 21, NOW)
        assert s == []

    def test_clementine_in_context(self):
        s = match_signals([art("Clementine lève 8 M€ pour sa thérapie numérique de la dyslexie")],
                          ACCOUNTS, 21, NOW)
        assert accounts_of(s) == ["Clementine"]

    def test_ubiquitous_investor_outside_context_ignored(self):
        """Publinvest co-invests everywhere: only health/software deals are of interest."""
        s = match_signals([art("Une marque de cosmétiques lève 6 M€ auprès de Publinvest")],
                          ACCOUNTS, 21, NOW)
        assert s == []

    def test_ubiquitous_investor_in_context(self):
        """The context list comes through a YAML anchor in the file."""
        s = match_signals([art("Une healthtech lève 6 M€ auprès de Publinvest")],
                          ACCOUNTS, 21, NOW)
        assert accounts_of(s) == ["Publinvest"]


class TestTriggers:
    def test_mere_mention_without_event(self):
        """Being cited in an article is not a signal."""
        s = match_signals([art("Quillora présente sa feuille de route au salon SantExpo")],
                          ACCOUNTS, 21, NOW)
        assert s == []

    def test_veil_lifted_is_not_a_funding_round(self):
        assert "Funding round" not in detect_events(normalize("Le voile est levé sur Quillora"))

    @pytest.mark.parametrize("text, expected", [
        ("Quillora lève 30 millions d'euros", "Funding round"),
        ("Quillora boucle une levée de fonds", "Funding round"),
        ("Quillora raises $30m Series B", "Funding round"),
        ("Quillora rachète un éditeur allemand", "Acquisition / sale"),
        ("Quillora acquires a German competitor", "Acquisition / sale"),
        ("Quillora nomme un nouveau CTO", "Leadership / hiring"),
        ("Quillora appoints a Chief Technology Officer", "Leadership / hiring"),
        ("Talvane annonce le premier closing de son nouveau fonds", "New fund"),
        ("Quillora placé en redressement judiciaire", "Difficulties"),
        ("Quillora annonce un plan de licenciements", "Difficulties"),
    ])
    def test_categories(self, text, expected):
        assert expected in detect_events(normalize(text))

    def test_lbo_in_the_name_is_not_an_event(self):
        """"LBO Atlantique" contains "LBO": the fund's name must not trigger on its own."""
        s = match_signals([art("LBO Atlantique publie son rapport annuel d'impact")],
                          ACCOUNTS, 21, NOW)
        assert s == []


class TestDates:
    def test_too_old_article_ignored(self):
        s = match_signals([art("Quillora lève 30 M€", days_ago=40)], ACCOUNTS, 21, NOW)
        assert s == []

    def test_unreadable_date_ignored(self):
        """When in doubt about the date, stay silent."""
        a = art("Quillora lève 30 M€")
        a["published"] = "not a date"
        assert match_signals([a], ACCOUNTS, 21, NOW) == []

    def test_same_url_from_two_feeds_gives_one_row(self):
        a1 = art("Quillora lève 30 M€", url="https://x.org/a", source="Maddyness")
        a2 = art("Quillora lève 30 M€", url="https://x.org/a", source="FrenchWeb")
        assert len(match_signals([a1, a2], ACCOUNTS, 21, NOW)) == 1


class TestSorting:
    def test_priority_then_name_then_date(self):
        s = match_signals([
            art("Talvane lève un nouveau fonds santé", days_ago=1),
            art("Quillora lève 30 M€", days_ago=5),
            art("Quillora rachète un concurrent", days_ago=1),
        ], ACCOUNTS, 21, NOW)
        assert [x["account"] for x in s] == ["Quillora", "Quillora", "Talvane Partners"]
        assert "rachète" in s[0]["title"]  # most recent first


class TestRendering:
    def test_nothing_to_report_no_box(self):
        assert render_signals([], 15) == ""

    def test_html_escaping(self):
        s = match_signals([art("Quillora lève 30 M€ <script>")], ACCOUNTS, 21, NOW)
        html = render_signals(s, 15)
        assert "<script>" not in html and "&lt;script&gt;" in html

    def test_only_http_links(self):
        """A feed entry linking to javascript: must not become a clickable href."""
        s = match_signals([art("Quillora lève 30 M€", url="javascript:alert(1)")], ACCOUNTS, 21, NOW)
        html = render_signals(s, 15)
        assert "javascript:" not in html and "Quillora lève 30 M€" in html
        s = match_signals([art("Quillora lève 31 M€", url="https://x.org/a")], ACCOUNTS, 21, NOW)
        assert "href='https://x.org/a'" in render_signals(s, 15)

    def test_cap(self):
        arts = [art(f"Quillora lève {i} M€", url=f"https://x.org/{i}") for i in range(5)]
        html = render_signals(match_signals(arts, ACCOUNTS, 21, NOW), 2)
        assert "3 more" in html


class TestFileAndNode:
    def test_fixture_file_loads(self):
        """The file compiles, the nameless entry is skipped, and no account is duplicated."""
        names = [a["name"] for a in ACCOUNTS]
        assert len(RAW["accounts"]) > 10
        assert len(ACCOUNTS) == len(RAW["accounts"]) - 1  # the entry with an empty name
        assert "" not in names
        assert len(names) == len(set(names)), "duplicate account"

    def test_node_inserts_the_box_in_the_slot(self, tmp_path):
        node = make_accounts_node(profile_with_fixture(tmp_path))
        recent = datetime.now(timezone.utc).isoformat()
        state = {
            "digest_html": f"<p>digest</p>{AUDIT_SLOT}<div class='footer'></div>",
            "articles_raw": [{"title": "Quillora lève 30 M€", "summary": "", "url": "u",
                              "source": "Maddyness", "published": recent}],
            "run_log": [], "errors": [],
        }
        out = node(state)
        assert "SIGNALS ON YOUR ACCOUNTS" in out["digest_html"]
        assert "Quillora" in out["digest_html"]
        assert AUDIT_SLOT in out["digest_html"]  # the marker stays for audit and send
        assert out["run_log"][-1]["node"] == "accounts"

    def test_node_without_file_degrades_without_crashing(self, tmp_path):
        """Profile without accounts.yaml: visible error, digest intact."""
        node = make_accounts_node(profile_with_fixture(tmp_path, fixture=None))
        out = node({"digest_html": "x", "articles_raw": [], "run_log": [], "errors": []})
        assert out["errors"] and "accounts" in out["errors"][0]
        assert "digest_html" not in out  # the digest is left untouched
