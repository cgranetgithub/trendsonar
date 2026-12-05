"""
Tests of the figures check (src/trendsonar/nodes/grounding.py).

v1 also tested here the trend-claim check (independent sources behind each trend sentence,
founding incident of 2026-06-24, hedges, sections). It went with the v1 pipeline: in v2 the
similarity step counts the sites behind a trend in Python before the writer is called
(docs/v2-plan.md). The check of `check_figures` itself is covered in test_fulltext.py and
test_check.py; this file keeps the date/figure edge cases and the box rendering.

No network, no LLM.
"""

from trendsonar.nodes.grounding import check_figures, figures_not_in, render_figures


def test_english_dates_in_words_are_not_figures():
    corpus = [{"source": "A", "title": "t", "summary": "", "full_text": "nothing here"}]
    md = "Announced between 13 and 14 October, then on 3, 5 and 9/10 [1]."
    assert check_figures(md, corpus)[0] == []


def test_figures_not_in_flags_merged_ranges_and_ignores_years():
    article = "Model A reached 78 tok/s. Model B reached 122 tok/s in 2026, using 21,2 GB."
    assert figures_not_in("A ran at 78 tok/s and B at 122 tok/s, 21.2 GB.", article) == []
    assert figures_not_in("The models ran at 78-122 tok/s, about 100 on average.", article) \
        == ["100"]
    assert figures_not_in("The models ran at 78-125 tok/s.", article) == ["125"]
    assert figures_not_in("Qwen3.8-27B, measured on 2026-11-30.", article) == []
    assert figures_not_in("Released in 2027 with 3 variants.", article) == []


def test_figures_not_in_accepts_truncated_versions_and_short_year_ranges():
    article = "Ollama v0.12.3 shipped. Revenue for FY2025-26 rose. It ran at 41.3 tok/s."
    assert figures_not_in("Ollama 0.12 runs it at 41.3 tok/s in FY2025-26.", article) == []
    assert figures_not_in("Ollama 0.13 runs it.", article) == ["0.13"]


def test_a_missing_figure_is_found_and_the_box_escapes_the_excerpt():
    corpus = [{"source": "A", "title": "t", "summary": "", "full_text": "It ran at 40 tok/s."}]
    findings, checked = check_figures("The <b>card</b> reached 90 tok/s [1].", corpus)
    assert checked == 1 and findings[0]["figures"] == ["90"] and findings[0]["cited"] == [1]
    box = render_figures(findings)
    assert "&lt;b&gt;" in box and "<b>card" not in box and "90" in box


def test_no_finding_renders_no_box():
    assert render_figures([]) == ""
