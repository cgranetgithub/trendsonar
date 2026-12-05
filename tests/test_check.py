"""Tests of the v2 figures check node (src/trendsonar/nodes/check.py)."""

from trendsonar.nodes.check import make_check_node

CORPUS = [{"title": "T", "summary": "", "full_text": "The model runs at 52 tokens per second. " * 40}]


def test_a_figure_absent_from_the_cited_article_is_flagged():
    out = make_check_node({})({"digest_md": "## H\n\nIt runs at 52 tok/s [1] and 300 tok/s [1].",
                               "corpus": CORPUS, "run_log": []})
    assert out["figures"] and out["figures"][0]["figures"] == ["300"]
    assert out["checks_coverage"]["figures_checked"] == 1


def test_nothing_cited_means_nothing_to_check():
    out = make_check_node({})({"digest_md": "No subject comes back.", "corpus": [],
                               "run_log": []})
    assert out["figures"] == [] and out["run_log"][-1]["icon"] == "⏭️"
