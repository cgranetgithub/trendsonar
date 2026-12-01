"""
Trend detection by counting (lot 3, 2026-12-01). Pure Python, no LLM.

The doctrine: a trend is a subject that several INDEPENDENT sources come back to, more and
more often. Every article kept by the filter carries one theme (themes.py), and each theme
may belong to one of the maintainer's families. This module turns those dated facts into
signals:

  spike  — a theme (or family) that this week gets clearly more independent sources than
           its own past predicts: observed >= spike_min_sources and
           (observed + 0.5) / (expected + 0.5) >= spike_ratio, where expected = the
           subject's share of active sources over the baseline weeks x this week's active
           sources. The +0.5 keeps a 2-vs-0 from being "infinitely" surprising.
  rise   — a family (or theme) whose share of active sources over the last `rise_weeks`
           weeks is >= rise_ratio x its share in the weeks before, with >= rise_min_sources
           sources: the slow build-up of a subject over a month, which no single week shows.

Counting rules, all from measurements of the lot 0 prototype (2026-12-01):
  - INDEPENDENT sources: distinct `source` per week; an outlet that writes three times on a
    subject counts once, and press releases are never counted (a release syndicated by five
    sites is one voice).
  - Weeks are rolling 7-day buckets ending today, by PUBLICATION date (the collection date
    would pile weeks of backlog onto the first run).
  - Active sources (the denominator) absorb a source added or lost: a subject does not
    "rise" because a feed was added.
  - A subject whose first article is less than 2 weeks old has an expected count of ~0 by
    construction: it needs new_min_sources (3) to raise a spike. The age comes from the
    first article's publication date, NOT from the theme's creation date (the backfill
    creates months of themes on a single day).

Everything is recomputed from the database at each run: no counter is stored, so a change of
families gives its history at once.
"""

import datetime as dt
import math
import sqlite3
from collections import defaultdict
from pathlib import Path

DEFAULTS = {
    "baseline_weeks": 12,        # history compared against (the maintainer: 2-3 months)
    "spike_min_sources": 2,
    "spike_ratio": 3.0,
    "new_min_sources": 3,        # a subject born in the last 2 weeks
    "new_subject_days": 14,
    "rise_weeks": 4,
    "rise_ratio": 1.5,
    "rise_min_sources": 6,
    "max_signals": 5,            # signals passed on to the digest
}


def trend_settings(settings: dict) -> dict:
    """settings.yaml > trends, over the defaults."""
    return {**DEFAULTS, **(settings.get("trends") or {})}


def _day(published: str | None, collected: str | None) -> dt.date | None:
    for value in (published, collected):
        try:
            return dt.date.fromisoformat((value or "")[:10])
        except ValueError:
            continue
    return None


def load_facts(db_path: Path, today: dt.date, horizon_weeks: int) -> list[dict]:
    """
    One row per tagged, non-press article within the horizon: article id, source, day,
    theme id and label, family ('' outside the families, None without families.yaml).
    """
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master")}
        if "article_themes" not in tables:
            return []
        family_join = ("LEFT JOIN theme_family f ON f.theme_id = t.id"
                       if "theme_family" in tables else "")
        family_col = "f.family" if family_join else "NULL"
        rows = conn.execute(f"""
            SELECT c.id, c.source, c.published, c.collected_at, t.id, t.label, {family_col}
            FROM article_themes a
            JOIN articles_corpus c ON c.id = a.article_id
            JOIN themes t ON t.id = a.theme_id
            {family_join}
            WHERE COALESCE(c.press_release, 0) = 0
        """).fetchall()
    start = today - dt.timedelta(days=7 * (horizon_weeks + 1))
    facts = []
    for aid, source, published, collected, tid, label, family in rows:
        day = _day(published, collected)
        if day is None or day < start:
            continue
        facts.append({"id": aid, "source": source or "?", "day": min(day, today),
                      "theme_id": tid, "theme": label, "family": family})
    return facts


def _bucket(day: dt.date, today: dt.date) -> int:
    """0 = the last 7 days, 1 = the 7 before, …"""
    return (today - day).days // 7


def detect(facts: list[dict], today: dt.date, cfg: dict) -> list[dict]:
    """
    The signals of the week, strongest first. Each signal:
      kind ('spike' | 'rise'), level ('theme' | 'family'), label, family (of a theme),
      observed, expected (spike) or share_before/share_recent (rise), strength,
      curve (independent sources per week, oldest → newest, baseline_weeks + 1 values),
      article_ids (the articles behind it, newest first).
    Theme spikes inside a family that rises are attached to it (`themes`), not repeated.
    """
    n = cfg["baseline_weeks"]
    active = defaultdict(set)                           # bucket -> sources
    by_subject = {"theme": defaultdict(lambda: defaultdict(set)),
                  "family": defaultdict(lambda: defaultdict(set))}
    articles = {"theme": defaultdict(list), "family": defaultdict(list)}
    first_day = {"theme": {}, "family": {}}
    family_of = {}
    for f in facts:
        b = _bucket(f["day"], today)
        if b > n:
            continue
        active[b].add(f["source"])
        keys = [("theme", f["theme"])]
        family_of[f["theme"]] = f["family"]
        if f["family"]:                                 # '' or None: no family level
            keys.append(("family", f["family"]))
        for level, key in keys:
            by_subject[level][key][b].add(f["source"])
            articles[level][key].append((f["day"], f["id"]))
            first_day[level][key] = min(first_day[level].get(key, f["day"]), f["day"])

    def total_active(buckets):
        return sum(len(active[b]) for b in buckets)

    signals = []
    for level in ("family", "theme"):
        for key, weeks in by_subject[level].items():
            curve = [len(weeks.get(b, ())) for b in range(n, -1, -1)]
            ids = [i for _, i in sorted(articles[level][key], reverse=True)]
            base = {"level": level, "label": key, "curve": curve, "article_ids": ids,
                    "family": family_of.get(key) if level == "theme" else None}

            # spike: this week vs the baseline weeks
            observed = len(weeks.get(0, ()))
            baseline = range(1, n + 1)
            denominator = total_active(baseline)
            expected = (sum(len(weeks.get(b, ())) for b in baseline) / denominator
                        * len(active[0])) if denominator else 0.0
            young = (today - first_day[level][key]).days < cfg["new_subject_days"]
            needed = cfg["new_min_sources"] if young else cfg["spike_min_sources"]
            ratio = (observed + 0.5) / (expected + 0.5)
            if observed >= needed and ratio >= cfg["spike_ratio"]:
                signals.append({**base, "kind": "spike", "observed": observed,
                                "expected": round(expected, 2), "new": young,
                                "strength": ratio * math.sqrt(observed)})
                continue

            # rise: the last rise_weeks vs the weeks before. The shares compare source-weeks
            # with source-weeks (same unit on both sides); the threshold and the number shown
            # are DISTINCT sources over the whole recent window — two outlets writing every
            # week are two sources, not eight (review of 2026-12-01).
            recent_b = range(0, cfg["rise_weeks"])
            before_b = range(cfg["rise_weeks"], n + 1)
            recent = sum(len(weeks.get(b, ())) for b in recent_b)
            before = sum(len(weeks.get(b, ())) for b in before_b)
            distinct = len(set().union(*(weeks.get(b, set()) for b in recent_b)))
            share_recent = recent / max(1, total_active(recent_b))
            share_before = before / max(1, total_active(before_b))
            needed = max(cfg["rise_min_sources"], cfg["new_min_sources"] if young else 0)
            if (distinct >= needed and total_active(before_b)
                    and share_recent >= cfg["rise_ratio"] * max(share_before, 1e-9)):
                signals.append({**base, "kind": "rise", "observed": distinct,
                                "share_recent": round(share_recent, 3),
                                "share_before": round(share_before, 3),
                                "strength": (share_recent / max(share_before, 0.01))
                                * math.sqrt(distinct)})

    # A theme signal inside a family signal is an illustration of it, not a second signal
    # A family is then ranked by its strongest signal, its themes included: a strong theme
    # spike must not be cut with a weak family it was attached to (review of 2026-12-01).
    family_signals = {s["label"]: s for s in signals if s["level"] == "family"}
    kept = []
    for s in sorted(signals, key=lambda s: -s["strength"]):
        if s["level"] == "theme" and s["family"] in family_signals:
            family = family_signals[s["family"]]
            family.setdefault("themes", []).append(s)
            family["strength"] = max(family["strength"], s["strength"])
            continue
        kept.append(s)
    return sorted(kept, key=lambda s: -s["strength"])


def describe(signal: dict) -> str:
    """One line for the run log and the digest header — numbers written by Python."""
    what = "family" if signal["level"] == "family" else "theme"
    if signal["kind"] == "spike":
        new = ", new subject" if signal.get("new") else ""
        return (f"{signal['label']} ({what}{new}): {signal['observed']} independent sources "
                f"this week, {signal['expected']:.1f} expected")
    return (f"{signal['label']} ({what}): {signal['share_recent']:.0%} of active sources over "
            f"the last weeks, {signal['share_before']:.0%} before ({signal['observed']} "
            f"independent sources)")
