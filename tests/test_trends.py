"""
Trend detection by counting (trendsonar/trends.py): synthetic weekly data, no database for
the pure part; one database test for load_facts. Today is fixed: 2026-12-01.
"""

import datetime as dt
import sqlite3

from trendsonar import trends as tr

TODAY = dt.date(2026, 12, 1)
CFG = tr.trend_settings({})


def fact(i, source, days_ago, theme, family=None):
    return {"id": f"a{i}", "source": source, "day": TODAY - dt.timedelta(days=days_ago),
            "theme": theme, "theme_id": hash(theme) % 1000, "family": family}


def background(weeks=12, sources=10):
    """Every week, `sources` outlets each write on their own steady theme."""
    out, i = [], 0
    for w in range(weeks + 1):
        for s in range(sources):
            i += 1
            out.append(fact(i, f"S{s}", 7 * w + 1, f"steady {s}", f"Fam {s % 3}"))
    return out


def test_steady_background_is_silent():
    """« Rien de saillant » is a good digest: no signal when nothing changes."""
    assert tr.detect(background(), TODAY, CFG) == []


def test_spike_of_an_established_theme():
    facts = background()
    facts += [fact(900, "X1", 40, "agent identity", "Fam X")]        # seen before
    facts += [fact(901 + k, f"N{k}", 2, "agent identity", "Fam X") for k in range(3)]
    signals = tr.detect(facts, TODAY, CFG)
    spike = next(s for s in signals if s["label"] == "Fam X")
    assert spike["kind"] == "spike" and spike["observed"] == 3 and spike["new"] is False
    # the theme spike is attached to its family signal, not repeated
    assert not any(s["label"] == "agent identity" for s in signals)


def test_new_theme_needs_three_sources():
    facts = background() + [fact(900 + k, f"N{k}", 1, "brand new") for k in range(2)]
    assert tr.detect(facts, TODAY, CFG) == []
    facts.append(fact(950, "N9", 3, "brand new"))
    (signal,) = tr.detect(facts, TODAY, CFG)
    assert signal["label"] == "brand new" and signal["new"] is True and signal["observed"] == 3


def test_same_source_counts_once():
    facts = background() + [fact(900 + k, "SAME", 1, "brand new") for k in range(5)]
    assert tr.detect(facts, TODAY, CFG) == []


def test_slow_rise_of_a_family():
    facts = background()
    # one source a week on "edge" for 8 weeks, then 2 new outlets a week for the last 4
    i = 1000
    for w in range(4, 13):
        i += 1
        facts.append(fact(i, f"E{w}", 7 * w + 2, "edge thing", "Edge"))
    for w in range(0, 4):
        for k in range(2):
            i += 1
            facts.append(fact(i, f"R{w}{k}", 7 * w + 2, f"edge facet {w}", "Edge"))
    signals = tr.detect(facts, TODAY, CFG)
    rise = next(s for s in signals if s["label"] == "Edge")
    assert rise["kind"] == "rise" and rise["share_recent"] > 1.5 * rise["share_before"]
    assert rise["observed"] == 8                      # distinct outlets, not source-weeks
    assert rise["curve"][-1] == 2 and len(rise["curve"]) == CFG["baseline_weeks"] + 1


def test_two_outlets_every_week_are_not_a_rise():
    """Review of 2026-12-01: 2 outlets in 3 of the last 4 weeks made « 6 sources »."""
    facts = background()
    i = 2000
    for w in range(0, 3):
        for src in ("A", "B"):
            i += 1
            facts.append(fact(i, src, 7 * w + 2, "pet subject", "Pet"))
    assert not any(s["label"] in ("Pet", "pet subject") for s in tr.detect(facts, TODAY, CFG))


def test_family_ranked_by_its_strongest_theme():
    facts = background()
    facts += [fact(900, "X1", 60, "hot theme", "Fam H")]
    facts += [fact(901 + k, f"N{k}", 2, "hot theme", "Fam H") for k in range(6)]
    signals = tr.detect(facts, TODAY, CFG)
    family = next(s for s in signals if s["label"] == "Fam H")
    attached = family.get("themes", [])
    assert all(t["strength"] <= family["strength"] for t in attached)


def test_active_sources_absorb_a_new_feed():
    """A subject does not rise because the number of active sources doubled."""
    facts = background(sources=10)
    i = 5000
    for w in range(0, 4):                    # 10 extra sources appear in the last 4 weeks
        for s in range(10):
            i += 1
            facts.append(fact(i, f"NEW{s}", 7 * w + 3, f"steady new {s}", f"Fam {s % 3}"))
    assert [s for s in tr.detect(facts, TODAY, CFG) if s["kind"] == "rise"] == []


def test_describe_lines():
    spike = {"kind": "spike", "level": "theme", "label": "T", "observed": 3, "expected": 0.4,
             "new": True}
    assert tr.describe(spike) == "T (theme, new subject): 3 independent sources this week, 0.4 expected"
    rise = {"kind": "rise", "level": "family", "label": "F", "observed": 9,
            "share_recent": 0.21, "share_before": 0.09}
    assert tr.describe(rise) == ("F (family): 21% of active sources over the last weeks, "
                                 "9% before (9 independent sources)")


def test_load_facts_excludes_press_releases_and_old_rows(tmp_path):
    db = tmp_path / "p.db"
    with sqlite3.connect(db) as conn:
        conn.executescript("""
            CREATE TABLE articles_corpus (id TEXT, source TEXT, published TEXT,
                collected_at TEXT, press_release INTEGER);
            CREATE TABLE themes (id INTEGER, label TEXT);
            CREATE TABLE article_themes (article_id TEXT, theme_id INTEGER);
            CREATE TABLE theme_family (theme_id INTEGER, family TEXT);
            INSERT INTO themes VALUES (1, 'T');
            INSERT INTO theme_family VALUES (1, 'F');
            INSERT INTO articles_corpus VALUES
                ('a', 'S1', '2026-11-30T10:00:00', NULL, 0),
                ('b', 'S2', '2026-11-29', NULL, 1),
                ('c', 'S3', '2025-01-01', NULL, 0),
                ('d', 'S4', '', '2026-11-28 09:00:00', NULL);
            INSERT INTO article_themes VALUES ('a', 1), ('b', 1), ('c', 1), ('d', 1);
        """)
    facts = tr.load_facts(db, TODAY, 12)
    assert sorted(f["id"] for f in facts) == ["a", "d"]
    assert facts[0]["family"] == "F"


def test_load_facts_without_tables(tmp_path):
    db = tmp_path / "p.db"
    sqlite3.connect(db).close()
    assert tr.load_facts(db, TODAY, 12) == []
    assert tr.load_facts(tmp_path / "missing.db", TODAY, 12) == []
