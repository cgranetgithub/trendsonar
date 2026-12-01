"""
The `trends` node (lot 3, 2026-12-01): counts independent sources per theme and family, week
by week, and passes the week's signals on in `state["trends"]`. Pure Python, no LLM,
instant. See trendsonar/trends.py for the rules and their measured origin.

It runs after the filter, so this week's articles are tagged and counted. Never fatal: a
counting failure leaves `trends` empty, reports the error, and the digest still goes out.
"""

import datetime as dt
import time

from trendsonar.paths import profile_paths
from trendsonar.trends import describe, detect, load_facts, trend_settings


def make_trends_node(profile: dict):
    cfg = trend_settings(profile["settings"])
    db_path = profile_paths(profile).db(profile["name"])

    def trends(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        try:
            today = dt.date.fromisoformat(state.get("run_date") or dt.date.today().isoformat())
            facts = load_facts(db_path, today, cfg["baseline_weeks"])
            signals = detect(facts, today, cfg)
        except Exception as e:
            msg = f"trends: counting impossible — {e}"
            print(f"[trends] ❌ {msg}")
            return {"trends": [], "errors": errors + [msg],
                    "run_log": list(state.get("run_log", [])) + [{
                        "node": "trends", "icon": "❌", "summary": msg,
                        "duration_s": time.monotonic() - t0}]}
        for s in signals:
            print(f"[trends] {s['kind']:<5} {describe(s)}")
        top = signals[:cfg["max_signals"]]
        weeks = len({b for f in facts
                     if (b := (today - f["day"]).days // 7) <= cfg["baseline_weeks"]})
        summary = (f"{len(facts)} tagged articles over {weeks} weeks · "
                   f"{len(signals)} signal(s)"
                   + (": " + "; ".join(s["label"] for s in top) if top else
                      " · nothing salient this week"))
        return {"trends": top, "trends_info": {"facts": len(facts), "weeks": weeks},
                "errors": errors,
                "run_log": list(state.get("run_log", [])) + [{
                    "node": "trends", "icon": "📈", "summary": summary,
                    "duration_s": time.monotonic() - t0}]}

    return trends
