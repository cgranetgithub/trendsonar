"""
Tests for the regulatory calendar (regulatory node).

The calendar is deterministic: these tests fix the display window, the order, the
countdown and the refusal of a malformed file. A wrong date in a deliverable is worse than
a missing date.

The file tests use `tests/fixtures/regulatory_calendar.yaml`: real deadlines, each with
the official text where it was read.

No network, no LLM, no real clock: `today` is fixed.
"""

import shutil
from datetime import date
from pathlib import Path

import pytest

from trendsonar.nodes.regulatory import (
    calendar_prompt_text,
    countdown,
    load_calendar_file,
    make_regulatory_node,
    parse_calendar,
    render_calendar_html,
    select_deadlines,
)
from trendsonar.paths import Paths

TODAY = date(2026, 10, 7)
FIXTURES = Path(__file__).parent / "fixtures"


def entry(d, text="Text", what="What applies", source="https://eur-lex.europa.eu/x"):
    return {"date": d, "text": text, "what": what, "source": source}


def profile_with_calendar(tmp_path, name="demo", with_file=True):
    """A profile whose own folder holds a copy of the fixture calendar."""
    paths = Paths(tmp_path / "config", tmp_path / "data")
    folder = paths.profile_dir(name)
    folder.mkdir(parents=True)
    if with_file:
        shutil.copy(FIXTURES / "regulatory_calendar.yaml", folder)
    return {"name": name, "paths": paths}


class TestParse:
    def test_yaml_date_and_string(self):
        out = parse_calendar({"deadlines": [entry(date(2027, 2, 12)), entry("2027-02-18")]})
        assert [d["date"] for d in out] == [date(2027, 2, 12), date(2027, 2, 18)]

    def test_missing_key(self):
        with pytest.raises(ValueError, match="deadlines"):
            parse_calendar({"other": []})

    def test_empty_yaml(self):
        with pytest.raises(ValueError):
            parse_calendar(None)

    def test_source_required(self):
        """A deadline without a reference official text has no place in the file."""
        bad = entry(date(2027, 1, 1))
        del bad["source"]
        with pytest.raises(ValueError, match="source"):
            parse_calendar({"deadlines": [bad]})

    def test_unreadable_date(self):
        with pytest.raises(ValueError, match="unreadable"):
            parse_calendar({"deadlines": [entry("12/02/2027")]})

    def test_entry_that_is_not_a_dictionary(self):
        with pytest.raises(ValueError, match="no. 2"):
            parse_calendar({"deadlines": [entry("2027-01-01"), "free text"]})


class TestWindow:
    def test_sorting_and_split(self):
        deadlines = parse_calendar({"deadlines": [
            entry("2027-02-18", "B"), entry("2026-12-30", "A"),
            entry("2026-08-12", "P1"), entry("2026-09-27", "P2"),
        ]})
        upcoming, recent = select_deadlines(deadlines, TODAY)
        assert [d["text"] for d in upcoming] == ["A", "B"]          # nearest first
        assert [d["text"] for d in recent] == ["P2", "P1"]          # most recent first

    def test_outside_window_ignored(self):
        deadlines = parse_calendar({"deadlines": [
            entry("2030-01-01", "far"), entry("2025-10-01", "old"),
        ]})
        assert select_deadlines(deadlines, TODAY) == ([], [])

    def test_deadline_today_is_upcoming(self):
        upcoming, recent = select_deadlines(parse_calendar({"deadlines": [entry(TODAY)]}), TODAY)
        assert len(upcoming) == 1 and recent == []

    def test_adjustable_bounds(self):
        deadlines = parse_calendar({"deadlines": [entry("2027-02-12")]})
        assert select_deadlines(deadlines, TODAY, ahead_days=30) == ([], [])


class TestCountdown:
    @pytest.mark.parametrize("target, expected", [
        (date(2026, 10, 7), "today"),
        (date(2026, 10, 8), "in 1 day"),
        (date(2026, 10, 19), "in 12 days"),
        (date(2027, 2, 12), "in 4 months"),
        (date(2027, 2, 6), "in 3 months"),     # the 4th month is not whole
        (date(2026, 8, 12), "1 month ago"),
        (date(2026, 9, 27), "10 days ago"),
        (date(2028, 2, 12), "in 16 months"),
    ])
    def test_formats(self, target, expected):
        assert countdown(target, TODAY) == expected


class TestRendering:
    def test_nothing_to_display(self):
        assert render_calendar_html([], [], TODAY) == ""
        assert "no verified deadline" in calendar_prompt_text([], [], TODAY)

    def test_escaping_and_link(self):
        d = parse_calendar({"deadlines": [entry("2027-02-12", text="PPWR <b>",
                                                source="https://eur-lex.europa.eu/?a=1&b=2")]})
        html = render_calendar_html(d, [], TODAY)
        assert "&lt;b&gt;" in html and "<b>" not in html
        assert "a=1&amp;b=2" in html
        assert "2027-02-12" in html and "in 4 months" in html

    def test_recent_section(self):
        d = parse_calendar({"deadlines": [entry("2026-09-27")]})
        html = render_calendar_html([], d, TODAY)
        assert "Recently entered into application" in html

    def test_prompt_text(self):
        d = parse_calendar({"deadlines": [entry("2027-02-12", text="PPWR", what="recharge")]})
        txt = calendar_prompt_text(d, [], TODAY)
        assert txt == "- 2027-02-12 (in 4 months) — PPWR : recharge"


class TestFileAndNode:
    def test_fixture_file_is_valid(self):
        """The calendar must be readable, and each source must point to an official site."""
        deadlines = parse_calendar(load_calendar_file("demo", FIXTURES))
        assert len(deadlines) >= 5
        official_sites = ("eur-lex.europa.eu", "legifrance.gouv.fr", "ecologie.gouv.fr",
                          "service-public.gouv.fr", "ademe.fr")
        for d in deadlines:
            assert any(o in d["source"] for o in official_sites), d["source"]

    def test_node_produces_box_and_text(self, tmp_path):
        node = make_regulatory_node(profile_with_calendar(tmp_path), today=TODAY)
        out = node({"run_date": "2026-10-07", "run_log": [], "errors": []})
        assert "REGULATORY DEADLINES" in out["regulatory_context"]
        assert "PPWR" in out["regulatory_prompt"]
        assert out["run_log"][-1]["node"] == "regulatory"
        assert "errors" not in out

    def test_node_without_file_degrades_without_crashing(self, tmp_path):
        node = make_regulatory_node(profile_with_calendar(tmp_path, with_file=False),
                                    today=TODAY)
        out = node({"run_date": "2026-10-07", "run_log": [], "errors": []})
        assert out["regulatory_context"] == ""
        assert out["errors"] and out["errors"][0].startswith("regulatory:")
        assert out["run_log"][-1]["icon"] == "⚠️"
