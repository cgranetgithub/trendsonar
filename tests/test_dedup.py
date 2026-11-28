"""
Tests of deduplication by title similarity.

`_merge_duplicates` is a pure function: it touches neither the database nor the network.
It decides whether two articles talk about the same event, on the title alone. A threshold
that is too low would merge distinct news, one that is too high would let through the RSS
feed duplicates that repeat the same dispatch.

The titles below are French on purpose: the similarity ratios quoted in the comments
(0.76, 0.90) were measured on these exact strings, so they are data, not project language.
"""

from trendsonar.nodes.dedup import SIMILARITY_THRESHOLD, _merge_duplicates


def _article(title: str, n: int = 0) -> dict:
    """Minimal article — only `title` matters for deduplication."""
    return {
        "id":        f"id{n}",
        "title":     title,
        "url":       f"https://example.invalid/{n}",
        "source":    "test",
        "published": "2026-09-04T07:00:00+00:00",
        "summary":   "",
        "score":     0.0,
    }


def test_identical_titles_only_one_kept():
    articles = [_article("OpenAI publie GPT-X", 1), _article("OpenAI publie GPT-X", 2)]
    kept = _merge_duplicates(articles)
    assert len(kept) == 1
    assert kept[0]["id"] == "id1"  # the first seen is kept, not the last


def test_near_identical_titles_only_one_kept():
    # Same dispatch picked up by two feeds with an extra detail (ratio 0.90)
    articles = [
        _article("Faille critique dans OpenSSH corrigée en urgence", 1),
        _article("Faille critique dans OpenSSH corrigée en urgence par Debian", 2),
    ]
    assert len(_merge_duplicates(articles)) == 1


def test_short_title_with_suffix_stays_distinct():
    """
    Documented limit of the current threshold: on a short title, a few added words drop
    the similarity under 0.78 and both articles are kept.
    Ratio measured here: 0.76. This test freezes the compromise — lowering the threshold
    would merge really distinct news, which is worse than a duplicate in the digest.
    """
    articles = [
        _article("OpenAI publie GPT-X", 1),
        _article("OpenAI publie GPT-X aujourd'hui", 2),
    ]
    assert len(_merge_duplicates(articles)) == 2


def test_different_titles_both_kept():
    articles = [
        _article("OpenAI publie GPT-X", 1),
        _article("Une faille critique touche OpenSSH", 2),
    ]
    assert len(_merge_duplicates(articles)) == 2


def test_empty_list():
    assert _merge_duplicates([]) == []


def test_case_ignored():
    # The comparison lowercases the titles: case must not create a duplicate
    articles = [_article("Faille Critique Dans SSH", 1), _article("faille critique dans ssh", 2)]
    assert len(_merge_duplicates(articles)) == 1


def test_threshold_consistent_with_the_module():
    # Safeguard: if someone moves the threshold out of its useful range, the tests above
    # no longer mean anything. 0.78 today.
    assert 0.5 < SIMILARITY_THRESHOLD < 1.0
