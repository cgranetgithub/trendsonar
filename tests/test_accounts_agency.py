"""
Tests for the signals block in its agency variant: profile-specific triggers, neutral-tone
title, both read from accounts.yaml.

Same principles as tests/test_accounts.py: we fix what the matching finds and, above all,
what it does NOT find. No network, no LLM, `now` fixed.

The accounts come from `tests/fixtures/accounts_agency.yaml`: fictitious companies, one
per matching rule. The category labels and the title are read from that file (they are
configuration, not code): the tests refer to the extra triggers by position so they do not
depend on its wording. Article texts stay in French, as real articles are.
"""

import shutil
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from trendsonar.nodes.accounts import (
    DEFAULT_TITLE,
    TRIGGERS,
    compile_accounts,
    compile_extra_triggers,
    detect_events,
    make_accounts_node,
    match_signals,
    normalize,
    render_signals,
)
from trendsonar.nodes.synthesize import AUDIT_SLOT
from trendsonar.paths import Paths

NOW = datetime(2026, 10, 7, 12, 0, tzinfo=timezone.utc)

FIXTURE = Path(__file__).parent / "fixtures" / "accounts_agency.yaml"
RAW = yaml.safe_load(FIXTURE.read_text(encoding="utf-8"))
ACCOUNTS = compile_accounts(RAW["accounts"])
TRIGGERS_AGENCY = TRIGGERS + compile_extra_triggers(RAW["settings"]["extra_triggers"])
# Labels of the profile's extra triggers, in file order: launch, environmental, control
LAUNCH, ENVIRONMENTAL, CONTROL = [e["label"] for e in RAW["settings"]["extra_triggers"]][:3]


def art(title, summary="", days_ago=2, url=None):
    """Minimal article published `days_ago` days ago."""
    return {
        "title": title, "summary": summary,
        "url": url or f"https://example.org/{abs(hash(title))}",
        "source": "Points de Vente",
        "published": (NOW - timedelta(days=days_ago)).isoformat(),
    }


def signals(*articles):
    return match_signals(list(articles), ACCOUNTS, 21, NOW, triggers=TRIGGERS_AGENCY)


class TestProfileTriggers:
    @pytest.mark.parametrize("text, expected", [
        ("Océanide lance une nouvelle gamme de combinaisons", LAUNCH),
        ("Brisane dévoile sa planche en matériau biosourcé", LAUNCH),
        ("Océanide généralise la seconde main dans ses magasins", ENVIRONMENTAL),
        ("Pérlane publie son bilan carbone", ENVIRONMENTAL),
        ("Valdor condamné pour greenwashing", CONTROL),
    ])
    def test_categories(self, text, expected):
        assert expected in detect_events(normalize(text), TRIGGERS_AGENCY)

    def test_common_triggers_kept(self):
        """The profile's triggers are added to the common ones, they do not replace them."""
        s = signals(art("Brëzal lève 3 M€ pour industrialiser ses combinaisons"))
        assert s and "Funding round" in s[0]["events"]

    def test_on_the_occasion_of_is_not_an_event(self):
        """"occasion" is deliberately not a trigger ("à l'occasion de")."""
        assert signals(art("Océanide présent à l'occasion du salon nautique")) == []

    def test_mere_mention_without_event(self):
        assert signals(art("Océanide ouvre ses portes le dimanche")) == []

    def test_without_pattern_or_label_ignored(self):
        assert compile_extra_triggers([{"label": "", "patterns": ["x"]},
                                       {"label": "Empty", "patterns": []}]) == []

    def test_invalid_regex_raises_an_error(self):
        with pytest.raises(Exception):
            compile_extra_triggers([{"label": "Broken", "patterns": ["(unclosed"]}])


class TestAmbiguousNames:
    def test_acronym_without_context_ignored(self):
        """KMT is a short acronym: without a context word, no signal."""
        assert signals(art("La KMT lance un nouveau plan de recyclage")) == []

    def test_acronym_in_context(self):
        s = signals(art("KMT lance un scooter électrique en matériaux recyclés"))
        assert [x["account"] for x in s] == ["KMT"]

    def test_group_brand_attached_to_the_group(self):
        s = signals(art("Galmar lance une combinaison en néoprène recyclé"))
        assert [x["account"] for x in s] == ["Océanide"]

    def test_name_without_diaeresis(self):
        s = signals(art("Brezal lance une combinaison 100 % recyclable"))
        assert [x["account"] for x in s] == ["Brëzal"]

    def test_place_name_ignored(self):
        assert signals(art("La résidence Ostal Nau lance sa rénovation")) == []

    def test_hyphenated_name_two_spellings(self):
        s = signals(art("Hull Shield lance sa nouvelle gamme"),
                    art("Hull-Shield dévoile un pare-chocs recyclé", url="https://x.org/2"))
        assert len(s) == 2 and {x["account"] for x in s} == {"Hull-Shield"}

    def test_first_word_alone_ignored(self):
        """"Beltane" alone is the festival: only the full name "Beltane Roasters" counts."""
        text = "Beltane : la fête celtique lance la saison des festivals"
        assert detect_events(normalize(text), TRIGGERS_AGENCY)  # a trigger does fire
        assert signals(art(text)) == []


class TestTitleAndFile:
    def test_neutral_title(self):
        html = render_signals(signals(art("Océanide lance une gamme réparable")), 15,
                              RAW["settings"]["title"])
        assert RAW["settings"]["title"] in html and DEFAULT_TITLE not in html

    def test_default_title_unchanged_without_setting(self):
        html = render_signals(signals(art("Océanide lance une gamme réparable")), 15)
        assert DEFAULT_TITLE in html

    def test_file_has_no_duplicate(self):
        names = [a["name"] for a in ACCOUNTS]
        assert len(names) == len(set(names)), "duplicate account"

    def test_agency_node_uses_title_and_triggers(self, tmp_path):
        paths = Paths(tmp_path / "config", tmp_path / "data")
        paths.profile_dir("agency").mkdir(parents=True)
        shutil.copy(FIXTURE, paths.profile_dir("agency") / "accounts.yaml")
        node = make_accounts_node({"name": "agency", "paths": paths})
        recent = datetime.now(timezone.utc).isoformat()
        state = {
            "digest_html": f"<p>digest</p>{AUDIT_SLOT}<div class='footer'></div>",
            "articles_raw": [{"title": "Océanide lance une gamme réparable", "summary": "",
                              "url": "u", "source": "Points de Vente", "published": recent}],
            "run_log": [], "errors": [],
        }
        out = node(state)
        assert RAW["settings"]["title"] in out["digest_html"]
        assert LAUNCH in out["digest_html"]
        assert AUDIT_SLOT in out["digest_html"]
