"""
Tests of the previous-digests memory (src/trendsonar/nodes/synthesize.py).

Defect no. 1 of the external evaluation of 2026-10-07: no digest knew what the previous
ones had said. Security put "the AI agent" at the top five times in a row without ever
writing "already reported".

The digest samples below are in French on purpose: digests are written in French for this
user, and `_previous_trends` reads French headings.
"""

from trendsonar.nodes.synthesize import _continuity_block, _previous_trends


def _write(folder, name, text):
    (folder / name).write_text(text, encoding="utf-8")


def test_titles_of_sent_digests(tmp_path):
    _write(tmp_path, "2026-09-21.md", "## L'agent IA devient une arme (12 août – 19 sept.)\n\ntexte\n\n## Écarté et pourquoi\n- x")
    _write(tmp_path, "2026-10-06.md", "## ShinyHunters (26 sept. – 6 oct.)\n\n## Pour mémoire\n- y")
    trends = _previous_trends("security", "2026-10-13", reports_dir=tmp_path)
    assert trends == [("2026-10-06", "ShinyHunters (26 sept. – 6 oct.)"),
                      ("2026-09-21", "L'agent IA devient une arme (12 août – 19 sept.)")]


def test_force_runs_and_same_day_ignored(tmp_path):
    _write(tmp_path, "2026-10-06-force-2152.md", "## Test de validation")
    _write(tmp_path, "2026-10-13.md", "## Digest du jour même")
    _write(tmp_path, "2026-10-06.md", "## Vrai digest")
    assert _previous_trends("x", "2026-10-13", reports_dir=tmp_path) == [("2026-10-06", "Vrai digest")]


def test_limited_to_last_n_digests(tmp_path):
    for d in ("2026-09-01", "2026-09-08", "2026-09-15", "2026-09-22", "2026-09-29"):
        _write(tmp_path, f"{d}.md", f"## Tendance du {d}")
    dates = [d for d, _ in _previous_trends("x", "2026-10-06", n_digests=4, reports_dir=tmp_path)]
    assert dates == ["2026-09-29", "2026-09-22", "2026-09-15", "2026-09-08"]


def test_missing_folder(tmp_path):
    assert _previous_trends("x", "2026-10-06", reports_dir=tmp_path / "absent") == []


def test_block_contains_memory_and_rules():
    block = _continuity_block([("2026-10-06", "ShinyHunters")])
    assert "- 2026-10-06: ShinyHunters" in block
    assert "NEVER write \"already reported\"" in block and "told again in full" in block
    assert '"Coordinated"' in block and "[12][15]" in block


def test_block_without_history_keeps_the_rules():
    block = _continuity_block([])
    assert "No previous digest" in block and "RIGOR RULES" in block
