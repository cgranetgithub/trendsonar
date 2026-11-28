"""
Tests of the Markdown → HTML conversion of the digest.

The synthesis LLM produces Markdown, the email carries HTML. Since Gmail ignores <style>
blocks, all styles are set inline on each cell. The known trap: if paragraphs are processed
before tables, every line containing a "|" ends up wrapped in a <p> and the table is broken
on display — hence the order imposed in `_md_to_html`, which these tests lock in.
"""

from trendsonar.nodes.synthesize import _md_to_html, _parse_tables

TABLE_MD = """| Model | Size | Score |
|---|---|---|
| qwen3.6 | 27B | 42 |
| gemma4 | 26B | 39 |"""


class TestParseTables:
    def test_valid_table_produces_an_html_table(self):
        html = _parse_tables(TABLE_MD)
        assert "<table" in html and "</table>" in html

    def test_header_in_th_and_data_in_td(self):
        html = _parse_tables(TABLE_MD)
        # `<th ` with the space, otherwise the <thead> tag would be counted too
        assert html.count("<th ") == 3     # Model, Size, Score
        assert html.count("<td ") == 6     # 2 rows × 3 columns
        assert "<th " in html.split("qwen3.6")[0]  # the header precedes the data

    def test_separator_does_not_become_a_row(self):
        # The |---|---|---| line delimits the header, it must not produce cells
        assert "---" not in _parse_tables(TABLE_MD)

    def test_inline_styles_present_for_gmail(self):
        html = _parse_tables(TABLE_MD)
        assert 'style="' in html
        assert "<style>" not in html  # never a <style> block: Gmail strips it

    def test_text_without_table_unchanged(self):
        text = "A normal paragraph.\n\nAnother paragraph."
        assert _parse_tables(text) == text

    def test_pipe_line_without_separator_is_not_a_table(self):
        # A lone "|" in a sentence must not trigger the detection
        text = "The format is title | source | date in the feed."
        assert _parse_tables(text) == text


class TestMdToHtml:
    def test_bold_and_italics(self):
        assert "<strong>bold</strong>" in _md_to_html("Some **bold** here.")
        assert "<em>slanted</em>" in _md_to_html("Some *slanted* here.")

    def test_headings(self):
        assert "<h2>Section</h2>" in _md_to_html("## Section")
        assert "<h1>Titre</h1>" in _md_to_html("# Titre")

    def test_url_in_parentheses_becomes_a_link(self):
        html = _md_to_html("See the source (https://example.invalid/article).")
        assert '<a href="https://example.invalid/article">' in html

    def test_table_is_not_broken_by_paragraphs(self):
        """
        The heart of the problem: no table row must end up in a <p>.
        If the processing order were reversed, we would see <p>| qwen3.6 | 27B | 42 |</p>.
        """
        html = _md_to_html(TABLE_MD)
        assert "<table" in html
        assert "<p>|" not in html
        assert "|</p>" not in html

    def test_table_surrounded_by_text(self):
        html = _md_to_html(f"Here is the ranking:\n\n{TABLE_MD}\n\nEnd of the digest.")
        assert "<table" in html
        assert "<p>Here is the ranking:</p>" in html
        assert "<p>End of the digest.</p>" in html
