"""
Tests of the audit report (src/trendsonar/audit_report.py): reading digest_audits, trend, rendering.
Databases are temporary; nothing touches data/.
"""

import json
import sqlite3

from trendsonar import audit_report as ar
from trendsonar.nodes.audit import save_audit


def _result(overall, grounding=7.0, verdict="ok", contested=None, missed=None):
    return {"grounding": grounding, "overreach": 5.0, "representativeness": 6.0,
            "diversity": 7.0, "neutrality": 8.0, "overall": overall, "verdict": verdict,
            "justifications": {}, "contested": contested or [], "missed": missed or []}


def _db(tmp_path, overalls, profile="business"):
    db = tmp_path / f"{profile}.db"
    for i, o in enumerate(overalls):
        save_audit(db, f"2026-11-{i + 1:02d}", profile, "claude-opus-5-5",
                   _result(o, verdict=f"verdict {i}"), 60_000, 9_000, 0.5)
    return db


class TestLoad:
    def test_oldest_first_and_limited_to_the_most_recent(self, tmp_path):
        db = _db(tmp_path, [3, 4, 5, 6, 7])
        audits = ar.load_audits(db, "business", limit=3)
        assert [a["overall"] for a in audits] == [5, 6, 7]
        assert audits[-1]["report"]["verdict"] == "verdict 4"
        assert "report_json" not in audits[0]

    def test_missing_database_or_table_is_empty(self, tmp_path):
        assert ar.load_audits(tmp_path / "none.db", "business") == []
        empty = tmp_path / "empty.db"
        sqlite3.connect(empty).close()
        assert ar.load_audits(empty, "business") == []

    def test_other_profile_rows_are_ignored(self, tmp_path):
        db = _db(tmp_path, [5])
        save_audit(db, "2026-11-09", "security", "m", _result(9), 1, 1, 0.1)
        assert [a["overall"] for a in ar.load_audits(db, "business")] == [5]

    def test_corrupted_report_keeps_the_scores(self, tmp_path):
        db = _db(tmp_path, [5])
        with sqlite3.connect(db) as conn:
            conn.execute("UPDATE digest_audits SET report_json = '{not json'")
        audit = ar.load_audits(db, "business")[0]
        assert audit["overall"] == 5 and audit["report"] == {}


class TestTrend:
    def test_needs_four_audits(self):
        assert ar.trend([{"overall": 5}] * 3) == "not enough audits (3/4)"

    def test_improving_worsening_stable(self):
        series = lambda *v: [{"overall": x} for x in v]
        assert ar.trend(series(4, 4, 6, 7)).startswith("improving (4.0 → 6.5)")
        assert ar.trend(series(8, 8, 5, 6)).startswith("worsening")
        # Half a point is one reviewer's noise, not a direction
        assert ar.trend(series(6, 6, 6, 7)).startswith("stable")

    def test_unrated_audits_are_skipped(self):
        assert ar.trend([{"overall": None}] * 5) == "not enough audits (0/4)"


class TestRender:
    def test_one_line_per_audit_and_the_weakest_criterion(self, tmp_path):
        audits = ar.load_audits(_db(tmp_path, [5, 6]), "business")
        out = ar.format_profile("business", audits)
        assert "── business ── 2 audit(s)" in out
        assert out.count("claude-opus-5-5") == 2
        assert "billed: $1.00" in out and "covered by" not in out
        # overreach is rated 5 in every audit: the weakest criterion
        assert "weakest criteria on average: overreach 5.0" in out

    def test_details_list_contested_and_missed(self, tmp_path):
        db = tmp_path / "business.db"
        save_audit(db, "2026-11-01", "business", "m",
                   _result(5, contested=["« la tendance » sur un seul article"],
                           missed=["la levée de Mistral"]), 1, 1, 0.1)
        out = ar.format_profile("business", ar.load_audits(db, "business"), details=True)
        assert "[contested] « la tendance » sur un seul article" in out
        assert "[missed] la levée de Mistral" in out

    def test_missing_scores_show_a_dash(self, tmp_path):
        db = tmp_path / "business.db"
        r = _result(None)
        r["grounding"] = None
        save_audit(db, "2026-11-01", "business", "m", r, 1, 1, None)
        out = ar.format_profile("business", ar.load_audits(db, "business"))
        assert "—" in out.splitlines()[2]


class TestMain:
    def test_no_audit_says_how_to_get_some(self, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(ar, "DB_DIR", tmp_path)
        assert ar.main([]) == 0
        assert "audit.enabled" in capsys.readouterr().out

    def test_json_output_is_keyed_by_profile(self, tmp_path, monkeypatch, capsys):
        _db(tmp_path, [5, 6], profile="business")
        sqlite3.connect(tmp_path / "security.db").close()   # a profile without audits
        monkeypatch.setattr(ar, "DB_DIR", tmp_path)
        ar.main(["--json"])
        data = json.loads(capsys.readouterr().out)
        assert list(data) == ["business"]
        assert [a["overall"] for a in data["business"]] == [5, 6]

    def test_single_profile(self, tmp_path, monkeypatch, capsys):
        _db(tmp_path, [5], profile="business")
        _db(tmp_path, [7], profile="security")
        monkeypatch.setattr(ar, "DB_DIR", tmp_path)
        ar.main(["--profile", "security"])
        out = capsys.readouterr().out
        assert "── security ──" in out and "── business ──" not in out


class TestBackendCosts:
    def test_subscription_audits_are_not_counted_as_spent(self, tmp_path):
        db = tmp_path / "business.db"
        save_audit(db, "2026-11-01", "business", "m", _result(5), 1, 1, 0.5, backend="api")
        save_audit(db, "2026-11-08", "business", "m", _result(6), 1, 1, 1.29, backend="claude_cli")
        out = ar.format_profile("business", ar.load_audits(db, "business"))
        assert "billed: $0.50" in out
        assert "covered by the Claude subscription (API list price): $1.29" in out
        assert out.count("(subscription)") == 1

    def test_old_table_is_migrated_and_old_rows_count_as_api(self, tmp_path):
        """A digest_audits table created before the backend column existed."""
        db = tmp_path / "business.db"
        with sqlite3.connect(db) as conn:
            conn.execute("""CREATE TABLE digest_audits (id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date TEXT, profile TEXT, model TEXT, grounding REAL, overreach REAL,
                representativeness REAL, diversity REAL, neutrality REAL, overall REAL,
                verdict TEXT, report_json TEXT, tokens_in INTEGER, tokens_out INTEGER,
                cost_usd REAL, created_at TEXT)""")
            conn.execute("INSERT INTO digest_audits (run_date, profile, overall, cost_usd) "
                         "VALUES ('2026-10-01', 'business', 5, 0.4)")
        save_audit(db, "2026-11-08", "business", "m", _result(6), 1, 1, 1.0, backend="claude_cli")
        audits = ar.load_audits(db, "business")
        assert [a["backend"] for a in audits] == [None, "claude_cli"]
        assert "billed: $0.40" in ar.format_profile("business", audits)


def test_details_show_diagnosis_and_strengths(tmp_path):
    db = tmp_path / "business.db"
    r = _result(4)
    r["strengths"] = ["section écartés honnête"]
    r["diagnosis"] = [{"symptom": "convergence forcée", "likely_cause": "fiche trop courte",
                       "stage": "brief", "confidence": "observed", "change": "fiches plus longues"}]
    save_audit(db, "2026-11-27", "business", "m", r, 1, 1, 0.1, backend="claude_cli")
    out = ar.format_profile("business", ar.load_audits(db, "business"), details=True)
    assert "[strength] section écartés honnête" in out
    assert "[diagnosis/brief/observed] convergence forcée — cause: fiche trop courte" in out


def test_clarity_is_reported_apart_from_the_weakest_trust_criteria(tmp_path):
    db = tmp_path / "p.db"
    save_audit(db, "2026-11-01", "p", "m", _result(5), 1, 1, 0.0)            # older: no clarity
    save_audit(db, "2026-12-03", "p", "m", {**_result(5), "clarity": 2.0}, 1, 1, 0.0)
    text = ar.format_profile("p", ar.load_audits(db, "p"))
    weakest = [line for line in text.splitlines() if line.startswith("weakest")][0]
    assert "clarity" not in weakest
    assert "clarity for a new reader (not in overall): 2.0" in text
