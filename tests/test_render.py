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
)


class TestEscaping:
    def test_llm_html_is_escaped(self):
        out = _md_to_html('Booby-trapped title </a><a href="https://phish.example">clic</a>')
        assert "<a href=\"https://phish.example\">" not in out
        assert "&lt;/a&gt;" in out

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


# ── the render node's fallback (src/trendsonar/nodes/render.py) ─────────────
# An alert path that never runs must have a test (CLAUDE.md, resilience contract): when the
# email cannot be rendered, the run must still deliver the digest, the errors and the log.

def test_render_node_falls_back_to_a_minimal_email(monkeypatch):
    from trendsonar import report
    from trendsonar.nodes import render as render_mod

    def broken(*args, **kwargs):
        raise RuntimeError("template <broken>")
    monkeypatch.setattr(report, "render_email", broken)
    # No model call for the chrome catalog: this test is about the fallback only
    monkeypatch.setattr(render_mod, "chrome", lambda profile: {})
    node = render_mod.make_render_node({"name": "p", "display_name": "My <Watch>"})
    out = node({"digest_md": "## A subject\nThe letter & its text.",
                "errors": ["collect:Dead:404"],
                "run_log": [{"node": "collect", "icon": "📡", "summary": "3/3 sources parsed"}],
                "run_date": "2026-12-05"})

    html = out["email_html"]
    assert html.startswith("<!DOCTYPE html>")
    assert "My &lt;Watch&gt;" in html                       # escaped display name
    assert "The letter &amp; its text." in html              # the digest, escaped
    assert "collect:Dead:404" in html                        # the earlier errors
    assert "collect: 3/3 sources parsed" in html             # the run log
    assert "template &lt;broken&gt;" in html                 # why, escaped
    assert out["report_html"] == ""
    assert any(e.startswith("render: template <broken>") for e in out["errors"])
    assert out["run_log"][-1]["node"] == "render"
