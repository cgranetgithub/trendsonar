"""
Tests of the grounding check.

Project doctrine (see CLAUDE.md): we look for major underlying trends, not for news
tracking. A trend claim must rest on several INDEPENDENT sources, and two posts from the
same blog are not two sources.

The central regression case is real. On 2026-06-24, the local-ai digest presented as a
trend something that rested on a single article. The reader only discovered it by opening the
source. These tests guarantee that this exact passage would be flagged today.

The sample digests below are in French (that is the digest language of the owner); the
English tests further down show the check works the same way on an English digest.

No network, no LLM: the check is a count.
"""

import pytest

from trendsonar.nodes.grounding import (
    check_grounding,
    count_trend_claims,
    make_grounding_node,
    render_grounding,
)
from trendsonar.nodes.synthesize import AUDIT_SLOT, DOSSIER_SLOT

# Minimal corpus: only the source matters for the count
CORPUS = [
    {"source": "The Decoder"},            # [1]
    {"source": "Hugging Face Blog"},      # [2]
    {"source": "Hugging Face Blog"},      # [3] — same outlet as [2]
    {"source": "Tim Dettmers Blog"},      # [4]
    {"source": "Simon Willison's Weblog"},# [5]
]

# The passage actually published on 2026-06-24, reproduced as is
INCIDENT_FUGU = """## 🔭 À surveiller

L'orchestration multi-modèles, illustrée par le système Fugu de Sakana AI [1], pointe vers un
avenir où la performance locale ne dépendra plus d'un seul modèle massif, mais de la
coordination fine de plusieurs spécialisés.

Bien que non directement déployable sur une RTX 3090 Ti aujourd'hui, cette tendance suggère
que les frameworks d'agents locaux intégreront bientôt des routeurs intelligents."""


class TestFoundingIncident:
    def test_the_june_24_case_is_flagged(self):
        """
        The test that justifies this whole module. One citation, one source, presented as
        "pointe vers un avenir" then "cette tendance".
        """
        findings = check_grounding(INCIDENT_FUGU, CORPUS, min_sources=3)
        assert findings, "the founding incident must be flagged"
        assert any("Fugu" in f["excerpt"] for f in findings)

    def test_the_whole_section_is_evaluated_as_one_piece(self):
        """
        The "To watch" section of 06-24 cites [2], [8] and [10], i.e. two distinct
        sources. Under the threshold of three: one alert for the section, not one per
        paragraph. Measured on the real digest.
        """
        findings = check_grounding(INCIDENT_FUGU, CORPUS, min_sources=3)
        assert len(findings) == 1

    def test_even_at_the_lowest_threshold(self):
        # A single source: the case is faulty whatever the reasonable threshold
        assert check_grounding(INCIDENT_FUGU, CORPUS, min_sources=2)


class TestSourceCounting:
    def test_enough_independent_sources(self):
        md = "La convergence des analyses [1], [2] et [4] montre clairement un basculement."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_two_articles_from_the_same_outlet_count_as_one_source(self):
        """
        The trap seen on 2026-06-11: "[13] et [12] confirment que l'avenir de l'inférence
        locale réside dans l'automatisation", two articles from the same blog.
        """
        md = "Ces travaux [2] et [3] confirment que l'avenir appartient aux petits modèles."
        findings = check_grounding(md, CORPUS, min_sources=2)
        assert len(findings) == 1
        assert findings[0]["n_sources"] == 1
        assert findings[0]["sources"] == ["Hugging Face Blog"]

    def test_citation_outside_corpus_ignored(self):
        md = "Cette tendance [99] se confirme partout."
        assert check_grounding(md, CORPUS, min_sources=2)[0]["n_sources"] == 0

    def test_found_sources_are_named(self):
        md = "Cette tendance [1] se confirme."
        assert check_grounding(md, CORPUS, min_sources=3)[0]["sources"] == ["The Decoder"]


class TestTrendVocabulary:
    @pytest.mark.parametrize("phrase", [
        "Cette tendance [1] s'installe.",
        "La convergence [1] est nette.",
        "Cela pointe vers un changement [1].",
        "Le secteur [1] bascule.",
        "L'industrie [1] adopte massivement.",
        "Les modèles deviennent de plus en plus efficaces [1].",
    ])
    def test_markers_detected(self, phrase):
        assert check_grounding(phrase, CORPUS, min_sources=3)

    @pytest.mark.parametrize("phrase", [
        "Sakana AI a publié le système Fugu [1].",
        "La version 0.24 d'Ollama corrige un bug de mémoire [1].",
        "Mistral annonce un nouveau modèle OCR [1].",
    ])
    def test_factual_statement_not_flagged(self, phrase):
        """
        Reporting a fact commits to nothing and only needs one source. Only the slide
        toward the general claim must be supported.
        """
        assert check_grounding(phrase, CORPUS, min_sources=3) == []


class TestSplitting:
    def test_sections_are_evaluated_separately(self):
        md = ("## Inférence\n\nLa convergence [1] [2] [4] est établie.\n\n"
              "## À surveiller\n\nCette tendance [1] reste à confirmer.")
        findings = check_grounding(md, CORPUS, min_sources=3)
        assert len(findings) == 1          # only the second section is faulty
        assert findings[0]["n_sources"] == 1

    def test_a_section_thesis_is_covered_by_its_evidence(self):
        """
        THE case that motivated moving to the section unit. On 2026-09-07, the security
        digest opened its section with "C'est la convergence la plus nette du corpus, et
        elle ne repose pas sur un seul article mais sur au moins cinq sources
        indépendantes", without any [N] in that paragraph — the citations came in the
        detail paragraphs that followed. The box answered "0 sources cited". It
        contradicted a digest that was right.
        """
        md = ("## 🔥 Les agents IA passent du laboratoire à l'incident\n\n"
              "C'est la convergence la plus nette du corpus, et elle ne repose pas sur un "
              "seul article mais sur plusieurs sources indépendantes.\n\n"
              "L'incident concret. Une flotte d'agents a déposé 18 000 posts [1].\n\n"
              "L'angle technique est documenté ailleurs [2] et confirmé [4].")
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_section_headings_separate(self):
        md = ("## Inférence\n\nLa convergence [1] [2] [4] est nette.\n\n"
              "## À surveiller\n\nCette tendance [1] mérite attention.")
        assert len(check_grounding(md, CORPUS, min_sources=3)) == 1


class TestEdgeCases:
    def test_empty_digest(self):
        assert check_grounding("", CORPUS, min_sources=3) == []

    def test_empty_corpus(self):
        assert check_grounding("Cette tendance [1] s'installe.", [], min_sources=3) == []

    def test_digest_without_trend_claim(self):
        md = "Ollama 0.24 est sorti [1]. Mistral publie un modèle OCR [2]."
        assert check_grounding(md, CORPUS, min_sources=3) == []
        assert count_trend_claims(md) == 0

    def test_claim_counting(self):
        md = ("## A\n\nCette tendance [1].\n\n"
              "## B\n\nUn simple fait [2].\n\n"
              "## C\n\nLa convergence [4].")
        assert count_trend_claims(md) == 2


class TestDisclaimers:
    """
    When the digest itself refuses to call something a trend, flagging it is absurd:
    it is exactly the behavior the doctrine asks for. Two cases reported by the reader on
    2026-09-07, the box "looked less smart than the rest".
    """

    def test_personal_hack_explicitly_set_aside(self):
        """Flagged on 09-06 although the digest itself said it was not one."""
        md = ("## 🔭 À surveiller\n\nSimon Willison [1] montre qu'on peut piloter Blender "
              "via un coding agent sur macOS — c'est un hack personnel, pas une tendance.")
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_no_trend_emerges(self):
        md = "## Analyse\n\nAucune tendance ne se dégage du corpus de cette semaine [1]."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_section_what_i_am_not_keeping(self):
        """Real section of the 09-07 security digest: the model sorts, and it is right."""
        md = ("## Ce que je ne retiens pas\n\nCes CVE [1] ne constituent pas une tendance : "
              "une seule source, et aucune exploitation observée.")
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_nothing_stands_out_is_a_valid_answer(self):
        md = "## Cette semaine\n\nRien de saillant : le secteur est calme [1]."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_a_disclaimer_does_not_count_as_a_claim(self):
        md = "## A\n\nCe n'est pas une tendance, juste une anecdote [1]."
        assert count_trend_claims(md) == 0

    def test_a_disclaimer_does_not_whitewash_the_whole_digest(self):
        """A cautious section does not excuse another, peremptory section."""
        md = ("## Prudence\n\nCe n'est pas une tendance [1].\n\n"
              "## Affirmation\n\nLe secteur bascule clairement [1].")
        assert len(check_grounding(md, CORPUS, min_sources=3)) == 1


class TestRendering:
    def test_nothing_to_flag_renders_nothing(self):
        assert render_grounding([], 3, 5) == ""

    def test_excerpt_and_count_appear(self):
        f = [{"excerpt": "Cette tendance s'installe", "n_sources": 1, "sources": ["The Decoder"]}]
        h = render_grounding(f, 3, 4)
        assert "Cette tendance s'installe" in h and "The Decoder" in h and "3 required" in h

    def test_excerpt_and_sources_are_escaped(self):
        """Digest text and source names are untrusted: no active markup in the red box."""
        f = [{"excerpt": 'Tendance <img src=x onerror="alert(1)">', "n_sources": 1,
              "sources": ["<script>x</script>"]}]
        h = render_grounding(f, 3, 1)
        assert "<img" not in h and "<script>" not in h
        assert "&lt;img src=x" in h and "&lt;script&gt;x&lt;/script&gt;" in h

    def test_inline_styles_only(self):
        f = [{"excerpt": "x", "n_sources": 0, "sources": []}]
        h = render_grounding(f, 3, 1)
        assert "<style>" not in h and "style='" in h

    def test_reinforced_alert_when_everything_is_poorly_supported(self):
        f = [{"excerpt": "x", "n_sources": 0, "sources": []}]
        assert "No trend claim" in render_grounding(f, 3, 1)
        assert "No trend claim" not in render_grounding(f, 3, 5)

    def test_missing_source_is_stated(self):
        f = [{"excerpt": "x", "n_sources": 0, "sources": []}]
        assert "no source cited" in render_grounding(f, 3, 2)


class TestNode:
    def _profile(self, min_sources=3):
        return {"name": "test",
                "settings": {"pipeline": {"min_sources_per_trend": min_sources}}}

    def _state(self, md=INCIDENT_FUGU, corpus=None):
        return {"digest_md": md, "corpus": CORPUS if corpus is None else corpus,
                "digest_html": f"<body>DIGEST {AUDIT_SLOT}<div class='footer'>f</div></body>",
                "errors": [], "run_log": []}

    def test_the_box_is_inserted(self):
        res = make_grounding_node(self._profile())(self._state())
        assert "INSUFFICIENTLY SUPPORTED" in res["digest_html"]
        assert res["run_log"][-1]["icon"] == "⚠️"
        assert res["grounding"]

    def test_coverage_is_passed_on_for_the_audit(self):
        """The audit must know what the checks could look at, not only what they flagged."""
        res = make_grounding_node(self._profile())(self._state())
        cov = res["checks_coverage"]
        assert set(cov) == {"trend_claims", "figures_checked", "no_headings"}
        assert cov["trend_claims"] >= 1 and isinstance(cov["no_headings"], bool)

    def test_the_marker_stays_for_the_following_nodes(self):
        """The audit node may want to insert at the same place; `send` cleans up at the end."""
        res = make_grounding_node(self._profile())(self._state())
        assert AUDIT_SLOT in res["digest_html"]

    def test_healthy_digest_renders_nothing(self):
        # The section heading is required: without it, the "no headings" safeguard would
        # trigger and this test would no longer be about the healthy case.
        md = "## Inférence\n\nLa convergence [1], [2] et [4] est solidement établie."
        res = make_grounding_node(self._profile())(self._state(md=md))
        assert "INSUFFICIENT" not in res["digest_html"]
        assert res["run_log"][-1]["icon"] == "🔎"
        assert res["grounding"] == []

    def test_without_digest(self):
        res = make_grounding_node(self._profile())(self._state(md="  "))
        assert "no digest" in res["run_log"][-1]["summary"]
        assert not res.get("errors")

    def test_the_threshold_comes_from_the_configuration(self):
        md = "Cette tendance [1] et [2] se confirme."
        assert make_grounding_node(self._profile(2))(self._state(md=md))["grounding"] == []
        assert make_grounding_node(self._profile(3))(self._state(md=md))["grounding"]

    def test_the_log_states_the_threshold(self):
        res = make_grounding_node(self._profile(4))(self._state())
        assert "threshold 4 independent sources" in res["run_log"][-1]["summary"]


class TestArchiving:
    """
    The archive must match the email received.

    `synthesize` writes the report before `grounding` and `audit` add their sections.
    Without a re-archiving by `send`, the file reread weeks later would not contain the
    alerts the email carried. Observed on the 2026-09-06 run.
    """

    def test_send_archives_what_it_sends(self, tmp_path, monkeypatch):
        from unittest.mock import patch
        from trendsonar.nodes.send import make_send_node

        monkeypatch.chdir(tmp_path)

        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        monkeypatch.setenv("EMAIL_SENDER", "a@b.c")
        monkeypatch.setenv("EMAIL_PASSWORD", "x")
        profile = {"name": "t", "force": True,
                  "settings": {"delivery": {"method": "smtp", "smtp": {"host": "h", "port": 587}}},
                  "email": {"subject": "S {date}", "recipient": "r@x.y"}}

        # `synthesize` already wrote the file and passed its path in the state;
        # `send` must rewrite THIS file, without creating a second one.
        target = tmp_path / "data/reports/t/2026-09-06.html"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("version before grounding")

        with patch("smtplib.SMTP"):
            make_send_node(profile)({
                "digest_html": f"<p>D</p>ALERT_BOX{AUDIT_SLOT}<div>{DOSSIER_SLOT}</div>",
                "run_date": "2026-09-06", "report_path": str(target),
                "articles_scored": [], "errors": [], "run_log": [],
            })

        archive = target.read_text()
        assert "ALERT_BOX" in archive
        assert AUDIT_SLOT not in archive and DOSSIER_SLOT not in archive
        assert len(list(target.parent.glob("*.html"))) == 1   # no duplicate file

    def test_a_forced_run_does_not_overwrite_the_digest_of_the_day(self, tmp_path, monkeypatch):
        """
        On 2026-09-07, a validation --force run on `security` overwrote the 07:00 digest
        that the reader had already read. Unrecoverable. A forced run now writes next to it.
        """
        from trendsonar.nodes.synthesize import _save_report

        monkeypatch.chdir(tmp_path)

        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        normal = _save_report("<p>morning digest</p>", "2026-09-07", "security", force=False)
        forced = _save_report("<p>test run</p>", "2026-09-07", "security", force=True)

        assert normal != forced
        assert normal.read_text() == "<p>morning digest</p>"   # intact
        assert "force" in forced.name

    def test_without_force_overwriting_remains_the_behavior(self, tmp_path, monkeypatch):
        """A real run replayed the same day must replace: it is the nominal case."""
        from trendsonar.nodes.synthesize import _save_report

        monkeypatch.chdir(tmp_path)

        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        a = _save_report("<p>v1</p>", "2026-09-07", "security", force=False)
        b = _save_report("<p>v2</p>", "2026-09-07", "security", force=False)
        assert a == b and b.read_text() == "<p>v2</p>"


class TestExtendedVocabulary:
    """
    A digest can describe a trend without using the word "tendance".

    On 2026-09-10, a section traced a pattern over five weeks with eight named sources,
    writing "le même phénomène" and "sources indépendantes". The check counted zero
    claims and therefore verified nothing.

    Measured on the archive before widening: 8 more claims detected for 1 more alert. The
    added patterns therefore mostly catch well-supported claims, without raising the
    noise — the constraint that governs this module.
    """

    @pytest.mark.parametrize("phrase", [
        "Huit sources indépendantes documentent le même phénomène [1].",
        "Le motif s'installe depuis début août [1].",
        "La pratique se banalise [1].",
        "Trois publications décrivent un même motif [1].",
    ])
    def test_wordings_without_the_word_trend_are_seen(self, phrase):
        assert check_grounding(phrase, CORPUS, min_sources=3)

    def test_well_supported_with_these_wordings_triggers_nothing(self):
        md = "Huit sources indépendantes documentent le même phénomène [1], [2] et [4]."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_a_disclaimer_stays_set_aside(self):
        """"pas trois sources indépendantes" is a refusal, not a claim."""
        md = "## Écarté\n\nCe sujet ne réunit pas trois sources indépendantes [1]."
        assert check_grounding(md, CORPUS, min_sources=3) == []


class TestDigestWithoutHeadings:
    """
    Without section headings, the whole digest forms a single block and a disclaimer
    placed anywhere switches the check off for the entire text.

    Lived on 2026-09-10: a prompt tweak made the model produce bold lines instead of
    Markdown headings. The check counted zero claims on a digest that nevertheless traced a
    pattern over five weeks with eight named sources. Silent failure, the family of defects
    this project spends its time hunting.
    """

    def _profile(self):
        return {"name": "test", "settings": {"pipeline": {"min_sources_per_trend": 3}}}

    def _state(self, md):
        return {"digest_md": md, "corpus": CORPUS, "errors": [], "run_log": [],
                "digest_html": f"<body>D {AUDIT_SLOT}<div class='footer'>f</div></body>"}

    def test_missing_headings_are_flagged(self):
        md = ("**Un motif sur cinq semaines** [1]\n\n"
              "Huit sources indépendantes documentent le même phénomène.\n\n"
              "**Écarté** : ce sujet ne réunit pas trois sources.")
        res = make_grounding_node(self._profile())(self._state(md))
        assert any("without section headings" in e for e in res["errors"])
        assert res["run_log"][-1]["icon"] == "⚠️"

    def test_a_digest_with_headings_triggers_nothing(self):
        md = "## Une tendance\n\nLa convergence [1], [2] et [4] est établie."
        res = make_grounding_node(self._profile())(self._state(md))
        assert not res.get("errors")
        assert res["run_log"][-1]["icon"] == "🔎"


class TestFalseAlertsFromTheArchive:
    """
    Four red alerts out of six in the archive were false (external evaluation of
    2026-10-07). Each test reproduces the real form that triggered them.
    """

    def test_grouped_citations_in_brackets(self):
        # security, 2026-09-18: "[1, 2, 4]" was not read → "1 source" displayed
        md = "La convergence est nette [1, 2, 4] sur trois semaines."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_grouped_citations_with_semicolon(self):
        md = "La convergence est nette [1; 2; 5] sur trois semaines."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_grouped_citations_same_outlet_count_once(self):
        md = "Une tendance de fond [2, 3] se dessine."
        assert check_grounding(md, CORPUS, min_sources=2)

    def test_trend_between_quotation_marks(self):
        # general-ai, 2026-09-10: « ce n'est pas une « tendance » au sens strict »
        md = "Ce n'est pas une « tendance » au sens strict, juste deux annonces [1]."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    def test_cannot_qualify(self):
        # local-ai, 2026-10-07
        md = "Avec une seule plume, je ne peux pas qualifier ça de tendance [1]."
        assert check_grounding(md, CORPUS, min_sources=3) == []


class TestEnglishDigest:
    """
    The digest language is the user's choice (`digest.language`): an English digest must be
    checked exactly like a French one. Same cases as above, English wording.
    """

    def test_english_founding_incident_is_flagged(self):
        md = ("## 🔭 To watch\n\nMulti-model orchestration, illustrated by Sakana AI's Fugu "
              "system [1], points to a future where local performance no longer depends on "
              "a single massive model.\n\nThis trend suggests local agent frameworks will "
              "soon ship smart routers.")
        findings = check_grounding(md, CORPUS, min_sources=3)
        assert len(findings) == 1
        assert findings[0]["n_sources"] == 1
        assert "Fugu" in findings[0]["excerpt"]

    @pytest.mark.parametrize("phrase", [
        "This trend [1] is taking hold.",
        "The convergence [1] is clear.",
        "This points to a shift [1].",
        "The industry [1] is adopting it massively.",
        "Models are becoming increasingly efficient [1].",
        "Eight independent sources document the same phenomenon [1].",
    ])
    def test_english_markers_detected(self, phrase):
        assert check_grounding(phrase, CORPUS, min_sources=3)

    def test_english_factual_statement_not_flagged(self):
        assert check_grounding("Mistral announces a new OCR model [1].", CORPUS, 3) == []

    def test_english_well_supported_claim_passes(self):
        md = "## Inference\n\nThe convergence [1], [2] and [4] is firmly established."
        assert check_grounding(md, CORPUS, min_sources=3) == []

    @pytest.mark.parametrize("md", [
        "## Analysis\n\nNo trend emerges from this week's corpus [1].",
        "## Analysis\n\nThis is a personal hack, not a trend [1].",
        "## Analysis\n\nThis isn't a trend, just an anecdote [1].",
        "## What I am not keeping\n\nThese CVEs [1] do not constitute a trend: single source.",
        "## This week\n\nNothing stands out: the sector is quiet [1].",
        "## A\n\nWith a single post, I cannot qualify this as a trend [1].",
        "## A\n\nThis is not a “trend” in the strict sense, just two announcements [1].",
    ])
    def test_english_hedges_not_flagged(self, md):
        assert check_grounding(md, CORPUS, min_sources=3) == []
        assert count_trend_claims(md) == 0

    def test_english_hedge_does_not_whitewash_another_section(self):
        md = ("## Caution\n\nThis is not a trend [1].\n\n"
              "## Claim\n\nThe industry is clearly moving away from it [1].")
        assert len(check_grounding(md, CORPUS, min_sources=3)) == 1

    def test_english_dates_in_words_are_not_figures(self):
        from trendsonar.nodes.grounding import check_figures
        corpus = [{"source": "A", "title": "t", "summary": "", "full_text": "nothing here"}]
        md = "Announced between 13 and 14 October, then on 3, 5 and 9/10 [1]."
        assert check_figures(md, corpus)[0] == []



def test_figures_not_in_flags_merged_ranges_and_ignores_years():
    from trendsonar.nodes.grounding import figures_not_in
    article = "Model A reached 78 tok/s. Model B reached 122 tok/s in 2026, using 21,2 GB."
    assert figures_not_in("A ran at 78 tok/s and B at 122 tok/s, 21.2 GB.", article) == []
    assert figures_not_in("The models ran at 78-122 tok/s, about 100 on average.", article) \
        == ["100"]
    assert figures_not_in("The models ran at 78-125 tok/s.", article) == ["125"]
    assert figures_not_in("Qwen3.8-27B, measured on 2026-11-30.", article) == []
    assert figures_not_in("Released in 2027 with 3 variants.", article) == []



def test_figures_not_in_accepts_truncated_versions_and_short_year_ranges():
    from trendsonar.nodes.grounding import figures_not_in
    article = "Ollama v0.12.3 shipped. Revenue for FY2025-26 rose. It ran at 41.3 tok/s."
    assert figures_not_in("Ollama 0.12 runs it at 41.3 tok/s in FY2025-26.", article) == []
    assert figures_not_in("Ollama 0.13 runs it.", article) == ["0.13"]


def test_plain_words_trend_claims_are_checked():
    """The letter says why a subject is a trend without counting sources (2026-12-03)."""
    corpus = [{"source": "A", "title": "t", "url": "u"}]
    for text in ("## Les labos misent sur X\n\nDepuis l'automne, plusieurs laboratoires "
                 "reviennent à X [1].",
                 "## Labs bet on X\n\nSince the autumn, several labs keep coming back to X [1]."):
        assert check_grounding(text, corpus, 3), text

