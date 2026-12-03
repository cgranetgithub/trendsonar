"""
The reader brief (trendsonar/reader.py): validation and the prompts the code builds from it
since 2026-12-03, when profiles stopped carrying their own prompts.
"""

from pathlib import Path

from trendsonar import reader

from tests.briefs import LOCAL_AI, READER

FILLED = {"language": "French", "min_sources": 3, "inventory": "INV", "rankings": "RANK",
          "calendar": "CAL", "articles": "ARTICLES"}


def test_both_test_briefs_are_valid():
    assert reader.validate_reader(READER, Path("r.yaml")) == []
    assert reader.validate_reader(LOCAL_AI, Path("r.yaml")) == []


def test_filter_criteria_has_the_three_bands_of_the_brief():
    c = reader.filter_criteria(LOCAL_AI)
    assert c.startswith("Rate this article from 0 to 10 for this reader: someone running")
    high, rest = c.split("Score 5-7")
    mid, low = rest.split("Score 0-4")
    assert "- a hardware benchmark on consumer GPUs" in high
    assert "- community tooling" in mid
    assert "- enterprise pricing news" in low


def test_secondary_band_defaults_to_the_domain():
    c = reader.filter_criteria(READER)
    assert "a real development in this domain (local AI)" in c.split("Score 5-7")[1]


def test_fallback_prompt_survives_braces_in_the_brief():
    """A brace written by the user must not break str.format at run time."""
    brief = {**READER, "signals": ["JSON {schema} changes"]}
    prompt = reader.fallback_score_prompt(brief).format(title="T", source="S", summary="X")
    assert "- JSON {schema} changes" in prompt and prompt.endswith("Nothing else.")
    assert "Title: T\nSource: S\nText:\nX" in prompt


def test_theme_scope_defaults_too_broad():
    assert reader.theme_scope(READER) == ("local AI", "local AI in general")
    assert reader.theme_scope(LOCAL_AI)[1].startswith("running AI locally in general")


def test_synthesis_template_fills_every_placeholder():
    prompt = reader.synthesis_template(LOCAL_AI).format(**FILLED)
    assert "{" not in prompt and "}" not in prompt
    assert "for this reader:\nsomeone running a local AI server" in prompt
    for part in ("INV", "RANK", "CAL", "ARTICLES", "in French", "fewer than 3 INDEPENDENT"):
        assert part in prompt
    # the reader's noise becomes a rule of the synthesis, its implication the conclusion
    assert "  - enterprise pricing news" in prompt
    assert "concrete implication for this reader: does it run in Q4_K_M" in prompt
    # two parts: the letter, then the dossier after the marker line
    assert f"exactly {reader.DOSSIER_MARKER} then THE DOSSIER" in prompt
    # angles: suggestions, each a level-2 heading
    assert "ANGLE SUGGESTIONS" in prompt and "## 🔭 To watch" in prompt


def test_synthesis_template_without_angles_or_tone():
    prompt = reader.synthesis_template(READER).format(**FILLED)
    assert "ANGLE SUGGESTIONS" not in prompt
    # the default tone names the digest language once formatted
    assert "informal second person of French" in prompt


def test_braces_in_the_brief_reach_the_prompt_literally():
    brief = {**READER, "reader": "a {weird} reader", "tone": "plain {tone}",
             "angles": [{"title": "Odd {x}", "description": "y {z}"}]}
    prompt = reader.synthesis_template(brief).format(**FILLED)
    assert "a {weird} reader" in prompt and "plain {tone}" in prompt
    assert "## Odd {x}\ny {z}" in prompt


def test_summary_focus_and_audit_context():
    assert reader.summary_focus(LOCAL_AI).startswith("which runtime runs it")
    ctx = reader.audit_context(LOCAL_AI)
    assert "What does not: cloud-only or API-only products" in ctx
    assert "Good coverage: model sizes" in ctx
    assert "Good coverage" not in reader.audit_context(READER)


def test_threshold_default_and_override():
    assert reader.threshold(READER) == reader.DEFAULT_THRESHOLD
    assert reader.threshold({**READER, "threshold": 7.5}) == 7.5


def test_validation_of_kinds(tmp_path):
    where = tmp_path / "reader.yaml"
    assert any("`threshold` must be a number between 0 and 10" in p
               for p in reader.validate_reader({**READER, "threshold": True}, where))
    assert any("`also_relevant` must be a non-empty list of strings" in p
               for p in reader.validate_reader({**READER, "also_relevant": ["ok", ""]}, where))
    problems = []
    assert reader.load_reader(where, problems) == {} and "missing" in problems[0]
    where.write_text("reader: [unclosed\n")
    problems = []
    assert reader.load_reader(where, problems) == {} and "cannot be read" in problems[0]


def test_validation_reports_odd_keys_instead_of_crashing(tmp_path):
    """A YAML key like `2026:` is an int: it must be reported, not raise a TypeError."""
    problems = reader.validate_reader({**READER, 2026: "x"}, tmp_path / "r.yaml")
    assert any("unknown key(s) 2026" in p for p in problems)


def test_a_typo_in_an_angle_is_reported():
    """`descripton` would otherwise pass and the description would be silently lost."""
    brief = {**READER, "angles": [{"title": "A", "descripton": "lost"}]}
    assert any("`angles` must be a list of {title, description}" in p
               for p in reader.validate_reader(brief, Path("r.yaml")))
