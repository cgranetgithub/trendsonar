"""
The reader brief (trendsonar/reader.py): validation, loading and the audit's context. (The
v1 prompt builders — filter criteria, synthesis template — went with the v1 pipeline.)
"""

from pathlib import Path

from trendsonar import reader

from tests.briefs import LOCAL_AI, READER

def test_both_test_briefs_are_valid():
    assert reader.validate_reader(READER, Path("r.yaml")) == []
    assert reader.validate_reader(LOCAL_AI, Path("r.yaml")) == []


def test_summary_focus_and_audit_context():
    assert reader.summary_focus(LOCAL_AI).startswith("which runtime runs it")
    ctx = reader.audit_context(LOCAL_AI)
    assert "What does not: cloud-only or API-only products" in ctx
    assert "Good coverage: model sizes" in ctx
    assert "Good coverage" not in reader.audit_context(READER)


def test_old_briefs_with_threshold_and_angles_still_validate(tmp_path):
    """`threshold` and `angles` are unused since v2 but accepted: old briefs must validate."""
    old = {**READER, "threshold": 7.5, "angles": [{"title": "To watch", "description": "d"}]}
    assert reader.validate_reader(old, tmp_path / "reader.yaml") == []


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
