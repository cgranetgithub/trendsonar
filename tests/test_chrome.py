"""
The digest's chrome in the digest language (trendsonar/chrome.py, 2026-12-03): every label a
reader sees around the digest — header, count box, boxes, run log, footer, alert emails —
follows `digest.language` / profile `language:`. English and French are built in; another
language is translated once by the model and cached, and any failure falls back to English
without ever costing the digest. Network and models are simulated.
"""

import json
import re
from datetime import date

import pytest

import trendsonar.chrome as chrome_mod
import trendsonar.llm as llm_mod
import trendsonar.nodes.trend_digest as td
from trendsonar import i18n
from trendsonar.chrome import (CHROME_EN, CHROME_FR, chrome, chrome_and_warning,
                               display_date, language_code)
from trendsonar.nodes import send as send_mod
from trendsonar.nodes.accounts import EVENT_KEYS, TRIGGERS, render_signals
from trendsonar.nodes.audit import (CRITERIA, _render_audit, _render_audit_report,
                                    _render_audit_unavailable)
from trendsonar.nodes.grounding import make_grounding_node, render_figures, render_grounding
from trendsonar.nodes.regulatory import calendar_prompt_text, countdown, render_calendar_html
from trendsonar.nodes.synthesize import AUDIT_SLOT
from trendsonar.paths import Paths

from tests.test_trend_digest import SPIKE, SYNTH, FakeLLM, _corpus, _profile

# English chrome that must not appear in a French digest
ENGLISH_CHROME = ["Watch", "articles analyzed", "EXECUTION REPORT", ">Node<", ">Summary<",
                  ">Duration<", "Profile p", "What the counting detected",
                  "sources this week", "⚠️ Errors:"]


@pytest.fixture(autouse=True)
def fresh_memo(monkeypatch):
    """The translation outcome is memoised per process: each test starts without it."""
    monkeypatch.setattr(chrome_mod, "_MEMO", {})


class Translator:
    """A model that answers the translation prompt; counts its calls."""

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def invoke(self, messages):
        assert isinstance(messages, list)       # never a bare string (ClaudeCodeChat)
        self.calls += 1
        return type("R", (), {"content": self.answer})()


# ── catalogs ─────────────────────────────────────────────────────────────────

def test_builtin_catalogs_have_the_same_keys_and_placeholders():
    assert i18n.valid_translation(CHROME_EN, CHROME_EN)       # the reference formats itself
    assert i18n.valid_translation(CHROME_EN, CHROME_FR)
    for catalog in (CHROME_EN, CHROME_FR):
        for key, message in catalog.items():
            names = set(i18n.PLACEHOLDER.findall(message))
            assert message.format(**{n: "x" for n in names}), key


def test_placeholders_carry_no_format_spec():
    """A spec ({x:.1f}) would not survive the placeholder check of a translation."""
    for message in CHROME_EN.values():
        assert not re.search(r"\{[^{}]*[:!][^{}]*\}", message), message


def test_every_builtin_event_category_has_a_label():
    assert {label for label, _ in TRIGGERS} == set(EVENT_KEYS)
    assert all(key in CHROME_EN for key in EVENT_KEYS.values())


def test_every_audit_criterion_has_a_label():
    assert all(f"crit_{key}" in CHROME_EN for key, _, _ in CRITERIA)


# ── language and dates ───────────────────────────────────────────────────────

def test_language_code():
    assert language_code({"language": "fr"}) == "fr"
    assert language_code({"language": "French"}) == "fr"
    assert language_code({"language": "Français"}) == "fr"
    assert language_code({"settings": {"digest": {"language": "fr"}}}) == "fr"
    assert language_code({"language": "de"}) == "de"
    assert language_code({"language": "Catalan"}) == "und"
    assert language_code({}) == "en"


def test_display_date():
    assert display_date("2026-12-03", "en") == "3 December 2026"
    assert display_date("2026-12-03", "fr") == "3 décembre 2026"
    assert display_date("2026-12-01", "fr") == "1er décembre 2026"
    assert display_date("2026-12-03", "de") == "2026-12-03"        # no month names: ISO
    assert display_date("not a date", "fr") == "not a date"


# ── the digest as the reader gets it ─────────────────────────────────────────

def _digest(tmp_path, monkeypatch, language="fr", llm=None):
    """Runs the trend digest node on a small corpus with the given profile language."""
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("b", "S2", "2026-11-30"),
                       ("c", "S3", "2026-11-30")])
    llm = llm or FakeLLM()
    monkeypatch.setattr(td, "chat_model", lambda *a, **kw: llm)
    # the theme-label translation imports chat_model from trendsonar.llm
    monkeypatch.setattr(llm_mod, "chat_model", lambda *a, **kw: LabelsLLM(
        json.dumps({"Agent identity": "Identité des agents"})))
    monkeypatch.setattr(td.reader, "synthesis_template", lambda brief: SYNTH)
    profile = {**_profile(tmp_path), "language": language}
    state = {"run_date": "2026-12-01", "trends": [SPIKE], "errors": ["boom"], "run_log": [],
             "trends_info": {"facts": 120, "weeks": 13}}
    return td.make_trend_digest_node(profile)(state), profile


def test_a_french_digest_has_no_english_chrome(tmp_path, monkeypatch):
    out, _ = _digest(tmp_path, monkeypatch, "fr")
    html = out["digest_html"]
    for english in ENGLISH_CHROME:
        assert english not in html, english
    for french in ['<html lang="fr">', "Veille P", "1er décembre 2026", "3 articles analysés",
                   "RAPPORT D'EXÉCUTION", ">Étape<", ">Résumé<", ">Durée<",
                   "⚠️ Erreurs :", "Profil p",
                   "Ce que le comptage a détecté", "3 sources cette semaine, ≈0.4 attendues",
                   "Identité des agents"]:
        assert french in html, french
    assert "Agent identity" not in html
    assert not any("theme labels" in e for e in out["errors"])
    # the run-log lines themselves stay English diagnostics
    assert "signal(s)" in html


def test_an_english_digest_is_unchanged(tmp_path, monkeypatch):
    out, _ = _digest(tmp_path, monkeypatch, "en")
    html = out["digest_html"]
    for english in ['<html lang="en">', "P Watch", "1 December 2026", "3 articles analyzed",
                    "EXECUTION REPORT", ">Node<", "Profile p",
                    "What the counting detected", "3 sources this week, ≈0.4 expected"]:
        assert english in html, english


def test_grounding_node_writes_its_box_in_the_digest_language(tmp_path):
    profile = {"name": "p", "language": "fr", "paths": Paths(tmp_path / "c", tmp_path / "d"),
               "settings": {"pipeline": {"min_sources_per_trend": 3}}}
    corpus = [{"title": "A", "source": "Blog", "url": "https://x/a", "full_text": "x"}]
    md = "## Une thèse\n\nCette tendance se généralise dans le secteur [1]."
    out = make_grounding_node(profile)({"digest_md": md, "corpus": corpus,
                                        "digest_html": f"<p>x</p>{AUDIT_SLOT}",
                                        "errors": [], "run_log": []})
    assert "AFFIRMATIONS INSUFFISAMMENT ÉTAYÉES" in out["digest_html"]
    assert "INSUFFICIENTLY" not in out["digest_html"]


# ── each box with the French catalog ─────────────────────────────────────────

def test_grounding_and_figures_boxes_in_french():
    f = [{"excerpt": "x", "n_sources": 0, "sources": []}]
    h = render_grounding(f, 3, 1, CHROME_FR)
    assert "AFFIRMATIONS INSUFFISAMMENT ÉTAYÉES" in h and "aucune source citée" in h
    assert "sur les 3 requises" in h and "Aucune affirmation de tendance" in h
    assert "1 passage(s) sur 1 affirmation(s)" in h
    assert "required" not in h and "No trend claim" not in h
    figs = render_figures([{"excerpt": "y", "figures": ["42 %"], "cited": [2]}], CHROME_FR)
    assert "CHIFFRES ABSENTS DES ARTICLES CITÉS" in figs and "42 % — introuvable(s) dans [2]" in figs
    assert "not found" not in figs


def _signal(**kw):
    from datetime import datetime, timezone
    return {"account": "Quillora", "kind": "client", "priority": "Haute",
            "events": ["Funding round", "Product launch"], "title": "", "url": "",
            "source": "S", "published": datetime(2026, 12, 1, tzinfo=timezone.utc), **kw}


def test_accounts_box_in_french():
    h = render_signals([_signal(), _signal()], 1, t=CHROME_FR)
    assert "SIGNAUX SUR TES COMPTES" in h and ">Compte<" in h and ">Événement<" in h
    assert "Levée de fonds" in h and "Product launch" in h    # a profile label stays as is
    assert "(sans titre)" in h and "… et 1 autre(s)" in h
    assert "SIGNALS ON YOUR ACCOUNTS" not in h and "Funding round" not in h
    # the profile's own title (accounts.yaml > settings.title) still wins
    assert "Mes comptes" in render_signals([_signal()], 5, "Mes comptes", CHROME_FR)


def test_regulatory_box_and_countdown_in_french():
    today = date(2026, 12, 3)
    assert countdown(date(2026, 12, 15), today, CHROME_FR) == "dans 12 jours"
    assert countdown(date(2026, 10, 1), today, CHROME_FR) == "il y a 2 mois"
    assert countdown(today, today, CHROME_FR) == "aujourd'hui"
    assert countdown(date(2026, 12, 4), today, CHROME_FR) == "dans 1 jour"
    deadline = {"date": date(2026, 12, 15), "text": "PPWR", "what": "x",
                "source": "https://eur-lex.europa.eu/x"}
    past = {**deadline, "date": date(2026, 11, 1)}
    h = render_calendar_html([deadline], [past], today, CHROME_FR)
    assert "ÉCHÉANCES RÉGLEMENTAIRES" in h and "dans 12 jours" in h
    assert "Entrées en application récemment" in h and "texte officiel" in h
    assert "REGULATORY" not in h and "official text" not in h
    # the synthesis prompt keeps English, whatever the digest language
    assert "in 12 days" in calendar_prompt_text([deadline], [], today)


def test_audit_sections_in_french():
    result = {"overall": None, "verdict": "v", "top_findings": ["a"], "grounding": 6,
              "criteria": {"grounding": {"why": "w", "good": "g"}},
              "defects": [{"severity": "high", "passage": "p"}],
              "diagnosis": [{"symptom": "s", "stage": "filter", "confidence": "observed",
                             "expected_effect": "e"}]}
    h = _render_audit(result, {"searches": 2, "cost": 0.5, "subscription": True,
                               "average": 6.0, "n_history": 3}, CHROME_FR)
    assert "CONTRE-EXPERTISE DU DIGEST" in h and "non noté" in h and "À lire en premier" in h
    assert "Ancrage factuel" in h and ">Critère<" in h and "2 recherches web" in h
    assert "couverts par l'abonnement Claude" in h
    assert "moyenne des 3 audits précédents : 6.0/10" in h
    assert "Factual grounding" not in h and "To read first" not in h
    r = _render_audit_report(result, CHROME_FR)
    assert "RAPPORT D'AUDIT COMPLET" in r and "Chaque note expliquée" in r
    assert "[élevée]" in r and "Filtre" in r and "observé" in r and "Effet" in r
    assert "Defects" not in r and "Symptom" not in r
    assert "Contre-expertise indisponible" in _render_audit_unavailable("down", CHROME_FR)


def test_default_subject_in_the_digest_language(tmp_path, monkeypatch):
    sent = []
    monkeypatch.setattr(send_mod, "_deliver",
                        lambda cfg, sender, pw, msg, name: sent.append(msg["Subject"]) or 1)
    monkeypatch.setenv("EMAIL_SENDER", "a@b.c")
    monkeypatch.setenv("EMAIL_PASSWORD", "x")
    profile = {"name": "p", "display_name": "P", "language": "fr", "email": {"recipient": "r"},
               "paths": Paths(tmp_path / "c", tmp_path / "d"),
               "settings": {"delivery": {"method": "smtp", "smtp": {"host": "h", "port": 1}}}}
    send_mod.make_send_node(profile)({"digest_html": "<p>x</p>", "run_date": "2026-12-03",
                                      "errors": [], "run_log": [], "articles_scored": []})
    assert sent == ["Veille P — 2026-12-03"]


# ── another language: translated once, cached, or English ────────────────────

def _de_profile(tmp_path, language="de"):
    return {"name": "p", "language": language, "paths": Paths(tmp_path / "c", tmp_path / "d"),
            "settings": {"ollama": {"model_synthesize": "s", "base_url": "u"}}}


def test_another_language_is_translated_once_and_cached(tmp_path, monkeypatch):
    translated = {k: f"[de] {v}" for k, v in CHROME_EN.items()}
    model = Translator(json.dumps(translated))
    monkeypatch.setattr(llm_mod, "chat_model", lambda *a, **kw: model)
    assert chrome(_de_profile(tmp_path)) == translated
    assert model.calls == 1
    assert list((tmp_path / "d" / "i18n").glob("chrome-german-*.json"))
    # another process (empty memo): read from the cache, no model call
    monkeypatch.setattr(chrome_mod, "_MEMO", {})
    monkeypatch.setattr(llm_mod, "chat_model",
                        lambda *a, **kw: pytest.fail("model called despite the cache"))
    assert chrome(_de_profile(tmp_path)) == translated
    assert chrome(_de_profile(tmp_path), translate=False) == translated


@pytest.mark.parametrize("answer", ["not json", json.dumps({"watch_title": "Wache"}),
                                    json.dumps({k: "ohne Platzhalter" for k in CHROME_EN})])
def test_a_failed_translation_falls_back_to_english(tmp_path, monkeypatch, answer):
    model = Translator(answer)
    monkeypatch.setattr(llm_mod, "chat_model", lambda *a, **kw: model)
    t, warning = chrome_and_warning(_de_profile(tmp_path))
    assert t is CHROME_EN and "English used" in warning
    assert not (tmp_path / "d" / "i18n").exists()             # nothing cached
    # the failure is memoised: the next node does not call the model again
    assert chrome_and_warning(_de_profile(tmp_path)) == (CHROME_EN, warning)
    assert model.calls == 1


def test_no_model_call_without_translate(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_mod, "chat_model", lambda *a, **kw: pytest.fail("model called"))
    assert chrome_and_warning(_de_profile(tmp_path), translate=False) == (CHROME_EN, "")


def test_a_failed_translation_never_costs_the_digest(tmp_path, monkeypatch):
    def no_model(*a, **kw):
        raise ConnectionError("ollama down")
    monkeypatch.setattr(llm_mod, "chat_model", no_model)
    out, _ = _digest(tmp_path, monkeypatch, "de")
    assert "## La thèse" in out["digest_md"]                   # the digest is written
    assert '<html lang="de">' in out["digest_html"] and "P Watch" in out["digest_html"]
    assert any(e.startswith("chrome: no German translation") for e in out["errors"])


# ── theme labels and footer (2026-12-03) ─────────────────────────────────────

class LabelsLLM:
    """Answers the labels prompt; counts calls."""

    def __init__(self, answer):
        self.answer, self.calls = answer, 0

    def invoke(self, messages):
        assert isinstance(messages, list)
        self.calls += 1
        return type("M", (), {"content": self.answer})()


def test_theme_labels_are_translated_once_and_cached(tmp_path, monkeypatch):
    profile = {**_profile(tmp_path), "language": "fr"}
    llm = LabelsLLM(json.dumps({"RL training for agentic coding models":
                                "Entraînement RL des modèles de code agentiques"}))
    monkeypatch.setattr(llm_mod, "chat_model", lambda *a, **k: llm)
    got, warning = chrome_mod.localized_labels(profile, ["RL training for agentic coding models"])
    assert got == {"RL training for agentic coding models":
                   "Entraînement RL des modèles de code agentiques"} and warning == ""
    chrome_mod.localized_labels(profile, ["RL training for agentic coding models"])
    assert llm.calls == 1                                   # second time from the cache


def test_theme_labels_stay_english_on_a_bad_answer_or_an_english_digest(tmp_path, monkeypatch):
    profile = {**_profile(tmp_path), "language": "fr"}
    monkeypatch.setattr(llm_mod, "chat_model",
                        lambda *a, **k: LabelsLLM(json.dumps({"Another label": "Autre"})))
    got, warning = chrome_mod.localized_labels(profile, ["A label"])
    assert got == {"A label": "A label"} and "left in English" in warning
    english = {**_profile(tmp_path), "language": "en"}
    assert chrome_mod.localized_labels(english, ["A label"]) == ({"A label": "A label"}, "")


def test_the_footer_names_the_model_that_wrote_the_digest():
    from trendsonar.nodes.synthesize import _render_html
    out = _render_html("x", "2026-12-03", 3, "p", "fr", t=CHROME_FR, model="claude-opus-5-5")
    assert "Profil p · rédigé par claude-opus-5-5" in out and "Ollama" not in out
    assert "Profile p<" in _render_html("x", "2026-12-03", 0, "p")   # alert emails: no model


def test_labels_only_keep_exact_keys_and_survive_a_corrupt_cache(tmp_path, monkeypatch):
    profile = {**_profile(tmp_path), "language": "fr"}
    cache_dir = profile["paths"].data_dir / "i18n"
    cache_dir.mkdir(parents=True)
    (cache_dir / i18n.cache_name("French", "labels")).write_text('{"trunc')   # disk full
    llm = LabelsLLM(json.dumps({"A": "Alpha", "b": "wrong case", "C": None}))
    monkeypatch.setattr(llm_mod, "chat_model", lambda *a, **k: llm)
    got, warning = chrome_mod.localized_labels(profile, ["A", "B", "C"])
    assert got == {"A": "Alpha", "B": "B", "C": "C"} and warning == ""
    cached = json.loads((cache_dir / i18n.cache_name("French", "labels")).read_text())
    assert cached == {"A": "Alpha"}


def test_a_claude_run_never_shares_the_translation_caches(tmp_path, monkeypatch):
    local = {**_profile(tmp_path), "language": "fr"}
    claude = {**local, "paths": Paths(tmp_path / "c", tmp_path / "d",
                                      data_suffix="--claude-opus")}
    monkeypatch.setattr(llm_mod, "chat_model",
                        lambda *a, **k: LabelsLLM(json.dumps({"A": "Traduit par Claude"})))
    chrome_mod.localized_labels(claude, ["A"])
    monkeypatch.setattr(llm_mod, "chat_model",
                        lambda *a, **k: LabelsLLM(json.dumps({"A": "Traduit en local"})))
    assert chrome_mod.localized_labels(local, ["A"])[0] == {"A": "Traduit en local"}


def test_regional_tags_use_the_built_in_catalogs(tmp_path):
    assert chrome({**_profile(tmp_path), "language": "fr-FR"}) is CHROME_FR
    assert display_date("2026-12-01", "fr-fr") == "1er décembre 2026"
    assert chrome_mod.localized_labels({**_profile(tmp_path), "language": "en-GB"},
                                       ["A"]) == ({"A": "A"}, "")


def test_a_spec_placeholder_in_a_translation_is_refused():
    assert not i18n.formats("{n} et {n:s}", {"n"})
    assert not i18n.formats("{n.x}", {"n"})


def test_grounding_does_not_check_the_count_box(tmp_path, monkeypatch):
    # the box lives in the dossier now: the letter grounding checks never contains it
    out, profile = _digest(tmp_path, monkeypatch, "fr")
    assert "comptage" not in out["digest_md"] and "comptage" in out["digest_html"]
    state = {**out, "run_log": [], "errors": []}
    flagged = make_grounding_node(profile)(state)["grounding"]
    assert not any("comptage" in f["excerpt"] for f in flagged)



def test_french_labels_take_a_space_before_the_colon():
    result = {"criteria": {"grounding": {"why": "w"}},
              "diagnosis": [{"symptom": "s", "stage": "filter", "expected_effect": "e"}]}
    fr = _render_audit_report(result, CHROME_FR)
    assert "Pourquoi\u00a0:" in fr and "Effet\u00a0:" in fr and "Pourquoi:" not in fr
    assert "Why:" in _render_audit_report(result, CHROME_EN)


def test_grounding_boxes_go_in_the_dossier(tmp_path, monkeypatch):
    from trendsonar.nodes.synthesize import DOSSIER_SLOT
    llm = FakeLLM(reply="## Une tendance\n\nUne tendance de fond se dessine [1].")
    out, profile = _digest(tmp_path, monkeypatch, "fr", llm=llm)
    html = make_grounding_node(profile)({**out, "run_log": [], "errors": []})["digest_html"]
    box = html.rindex(CHROME_FR["gr_title"])        # the box (the mark's tooltip comes first)
    assert html.index("LES COULISSES") < box < html.index(DOSSIER_SLOT)
    # the letter heading of the flagged section carries a discreet mark
    assert "<h2>Une tendance <span" in html and "⚠️</span></h2>" in html
