"""
Tests of the email HTML rendering (src/trendsonar/nodes/synthesize.py).

Two families of defects found by the review of 2026-10-07:
- injection: RSS titles, sources and LLM output were inserted raw into the email;
- readability: Markdown lists became a single paragraph bristling with dashes.
"""

from trendsonar.nodes.synthesize import (
    _display_name,
    _md_to_html,
    _render_html,
    _render_run_log,
    _render_sources,
)


class TestEscaping:
    def test_llm_html_is_escaped(self):
        out = _md_to_html('Booby-trapped title </a><a href="https://phish.example">clic</a>')
        assert "<a href=\"https://phish.example\">" not in out
        assert "&lt;/a&gt;" in out

    def test_booby_trapped_rss_title_in_sources(self):
        out = _render_sources([{"url": "https://ok.example/a", "source": "Blog",
                                "title": '</a><a href="https://phish.example">x', "score": 8}])
        assert 'href="https://phish.example"' not in out
        assert "&lt;/a&gt;" in out

    def test_non_http_url_is_not_a_link(self):
        out = _render_sources([{"url": "javascript:alert(1)", "source": "x",
                                "title": "t", "score": 5}])
        assert "javascript:" not in out

    def test_log_and_errors_are_escaped(self):
        out = _render_run_log([{"node": "collect", "icon": "📡", "summary": "<b>x</b>",
                                "duration_s": 1}], ["collect:Src:<script>"])
        assert "<script>" not in out and "<b>x</b>" not in out

    def test_markdown_links_keep_their_url(self):
        out = _md_to_html("See (https://ex.com/a?b=1&c=2)")
        assert '<a href="https://ex.com/a?b=1&amp;c=2">' in out


class TestStructure:
    def test_bullet_list(self):
        out = _md_to_html("## For the record\n\n- one\n- two\n  more")
        assert "<ul><li>one</li><li>two more</li></ul>" in out
        assert "<p>-" not in out

    def test_numbered_list(self):
        assert "<ol><li>a</li><li>b</li></ol>" in _md_to_html("1. a\n2. b")

    def test_level_3_heading(self):
        assert "<h3>Subsection</h3>" in _md_to_html("### Subsection")

    def test_headings_outside_paragraph(self):
        assert "<p><h2>" not in _md_to_html("## A\nText glued to the heading")

    def test_star_bullet_not_mistaken_for_italics(self):
        out = _md_to_html("* one\n* two")
        assert "<em>" not in out and "<li>one</li>" in out

    def test_italics_and_bold(self):
        out = _md_to_html("A *word* and an **other**.")
        assert "<em>word</em>" in out and "<strong>other</strong>" in out


class TestHeader:
    def test_fallback_name_without_display_name(self):
        # The real names come from profile.yaml (display_name); this is the fallback.
        assert _display_name("general-ai") == "General Ai"
        assert _display_name("local_ai") == "Local Ai"
        assert _display_name("new") == "New"

    def test_email_header_uses_display_name(self):
        out = _render_html("x", "2026-10-07", 3, "general-ai", display_name="General AI")
        assert "General AI Watch" in out
        assert "General Ai" not in out

    def test_display_name_is_escaped(self):
        out = _render_html("x", "2026-10-07", 3, "p", display_name="<b>R&D</b>")
        assert "&lt;b&gt;R&amp;D&lt;/b&gt; Watch" in out and "<b>R&D" not in out


class TestTokenStats:
    def test_none_metadata_values_do_not_raise(self):
        """An Ollama-compatible server sent the keys with None: the run used to crash."""
        from types import SimpleNamespace

        from trendsonar.nodes.synthesize import _extract_token_stats
        resp = SimpleNamespace(content="digest", response_metadata={
            "prompt_eval_count": None, "eval_count": None,
            "prompt_eval_duration": None, "eval_duration": None})
        stats = _extract_token_stats(resp, 32768)
        assert stats["gen_tps"] == 0 and stats["tokens_total"] == 0
