"""
Tests of the selection of the corpus sent to the synthesis LLM.

Finding of 2026-09-10, comparing corpus and digest: the "14-day sliding window" was an
illusion. The sort `ORDER BY score DESC, collected_at DESC LIMIT 50` amounted to taking the
50 most recent articles rated 9, and the filter rates a third of them that way.
The general-ai synthesis corpus covered only 2 days out of 14, security 4.

Two runs ten hours apart then shared only 23% of their cited articles: the digest was not
reading the corpus, it was cutting a different snapshot out of it on every pass.

Aggravating factor: the spreading was done on the COLLECTION date. Since the pipeline runs
once a week, there are only 3 to 6 collection dates over 14 days, against 33 to 42
publication dates. The spreading axis is therefore publication.
"""

from datetime import date, timedelta

import pytest

from trendsonar.nodes.synthesize import _publication_day, _balanced_selection


def _art(n, source, days_ago, score=9.0):
    when = (date.today() - timedelta(days=days_ago)).isoformat()
    return {"id": f"id{n}", "title": f"title {n}", "source": source, "score": score,
            "summary": "", "url": f"https://x.invalid/{n}",
            "published": f"{when}T08:00:00+00:00", "collected_at": f"{when} 07:00:00"}


class TestPublicationBucket:
    def test_publication_takes_precedence_over_collection(self):
        a = {"published": "2026-08-15T10:00:00+00:00", "collected_at": "2026-09-09 07:00:00"}
        assert _publication_day(a) == "2026-08-15"

    @pytest.mark.parametrize("pub", ["", None, "pas une date", "2026"])
    def test_fallback_on_collection_if_publication_unreadable(self, pub):
        """Some RSS feeds provide no date; `collect` puts the current time."""
        a = {"published": pub, "collected_at": "2026-09-09 07:00:00"}
        assert _publication_day(a) == "2026-09-09"

    def test_floor_bounds_old_articles(self):
        """
        Several feeds carry posts that are a year old. Without a bound, each old date
        got its own bucket, therefore its own place: the security selection went back
        to September 2025.
        """
        old = {"published": "2025-09-11T08:00:00+00:00", "collected_at": "2026-09-09 07:00:00"}
        assert _publication_day(old, floor="2026-07-30") == "2026-07-30"

    def test_floor_does_not_touch_recent_articles(self):
        recent = {"published": "2026-09-05T08:00:00+00:00", "collected_at": "2026-09-09 07:00:00"}
        assert _publication_day(recent, floor="2026-07-30") == "2026-09-05"


class TestPerSourceQuota:
    def test_a_source_does_not_exceed_its_quota(self):
        """
        On 2026-09-10, Nature Machine Learning occupied 13 of the 50 general-ai places,
        while the digest counted them — rightly — as ONE source.
        """
        rows = [_art(i, "Nature", i % 20) for i in range(40)]
        selected = _balanced_selection(rows, max_articles=50, max_per_source=5)
        assert len(selected) == 5

    def test_quota_frees_room_for_the_others(self):
        rows = ([_art(i, "Dominant", i % 20) for i in range(40)]
                + [_art(100 + i, f"Small{i}", i % 20) for i in range(10)])
        selected = _balanced_selection(rows, max_articles=50, max_per_source=5)
        sources = {a["source"] for a in selected}
        assert len(sources) == 11 and len(selected) == 15

    def test_corpus_smaller_than_the_target(self):
        rows = [_art(i, f"S{i}", i) for i in range(10)]
        assert len(_balanced_selection(rows, max_articles=50, max_per_source=5)) == 10


class TestTemporalCoverage:
    def test_selection_covers_the_whole_window(self):
        """
        The case that motivated the change: 100 recent articles all rated 9, and a few
        older articles. The old sort took the 50 most recent and ignored the rest.
        """
        rows = ([_art(i, f"S{i % 8}", 1) for i in range(100)]          # 100 articles from yesterday
                + [_art(200 + j, f"T{j % 8}", 5 + j) for j in range(20)])  # spread over 3 weeks
        selected = _balanced_selection(rows, max_articles=50, max_per_source=5)
        days = {_publication_day(a) for a in selected}
        assert len(days) > 10, "the selection must spread out, not pile up on one day"

    def test_rich_days_take_over_the_places_of_poor_days(self):
        # A single article 10 days ago, many yesterday: we must still fill up
        rows = [_art(i, f"S{i % 12}", 1) for i in range(60)] + [_art(999, "Unique", 10)]
        selected = _balanced_selection(rows, max_articles=50, max_per_source=5)
        assert len(selected) == 50
        assert any(a["id"] == "id999" for a in selected), "the poor day keeps its place"

    def test_presentation_by_descending_score(self):
        """The lowest [N] must designate the most notable articles."""
        rows = [_art(1, "A", 1, score=6.0), _art(2, "B", 2, score=9.0), _art(3, "C", 3, score=7.5)]
        selected = _balanced_selection(rows, max_articles=50, max_per_source=5)
        assert [a["score"] for a in selected] == [9.0, 7.5, 6.0]

    def test_empty_corpus(self):
        assert _balanced_selection([], max_articles=50, max_per_source=5) == []
