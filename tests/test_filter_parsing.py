"""
Tests of the parsing of the scores returned by the filtering LLM.

`_parse_json_scores` is the mandatory passage point of the whole pipeline: if it returns
None, the batch goes to individual scoring; if all the articles fail, the corpus does not
fill up and the digest ends up empty. That is exactly what happened for five weeks in
July-August 2026.

It must be strict — a number of scores different from what is expected means the
article/score alignment is lost, and a misalignment is worse than a missing score. No
network here: we pass it ready-written LLM answers (one in French, on purpose: a model
can answer in any language).
"""

import pytest

from trendsonar.nodes.filter import _parse_json_scores


class TestValidAnswers:
    def test_simple_array(self):
        assert _parse_json_scores("[7, 3, 8]", 3) == [7.0, 3.0, 8.0]

    def test_decimal_scores(self):
        assert _parse_json_scores("[7.5, 3, 8.25]", 3) == [7.5, 3.0, 8.25]

    def test_text_before_and_after_the_array(self):
        # Models readily add an introductory sentence despite the instruction
        content = "Voici les scores demandés :\n[6, 9]\nJ'espère que cela convient."
        assert _parse_json_scores(content, 2) == [6.0, 9.0]

    def test_thinking_block_ignored(self):
        """
        qwen3.x models sometimes emit a <think> block despite reasoning=False.
        An array present in that block must not be taken for the final answer.
        """
        content = "<think>Je pourrais mettre [1, 1, 1] mais réfléchissons</think>\n[4, 5, 6]"
        assert _parse_json_scores(content, 3) == [4.0, 5.0, 6.0]

    def test_single_article(self):
        assert _parse_json_scores("[9]", 1) == [9.0]


class TestRejectedAnswers:
    def test_number_of_scores_different_from_expected(self):
        # Article/score alignment lost: better no score than a shifted score
        assert _parse_json_scores("[7, 3]", 3) is None
        assert _parse_json_scores("[7, 3, 8, 9]", 3) is None

    @pytest.mark.parametrize("content", [
        "",
        "Je ne peux pas scorer ces articles.",
        "[7, 3,]",           # trailing comma: invalid JSON
        "[sept, trois]",     # words instead of numbers
        "[]",                # empty array
    ])
    def test_unusable_content(self, content):
        assert _parse_json_scores(content, 2) is None

    def test_empty_answer_does_not_crash(self):
        # Ollama can return a None content when the context is exhausted
        assert _parse_json_scores(None, 2) is None


def test_batch_scores_clamped_to_ten():
    """Review of 2026-10-07: _score clamped its scores, the batch parsing did not."""
    from trendsonar.nodes.filter import _parse_json_scores
    assert _parse_json_scores("[85, -2, 7]", 3) == [10.0, 0.0, 7.0]
