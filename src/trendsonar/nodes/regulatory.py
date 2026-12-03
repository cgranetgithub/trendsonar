"""
Regulatory node — "Regulatory deadlines", for profiles that enable the `regulatory` feature.

For a reader whose clients must comply with product regulation, an application date is what makes people buy: a manufacturer who
discovers that an obligation applies in four months has a reason to call. The digest
therefore displays, under the synthesis, the upcoming deadlines with a countdown, and
recalls those that have just passed.

Why this is Python and not an LLM. Same philosophy as the grounding node: an application
date is READ in the official text, it is not inferred. A 27-billion-parameter model asked
"when does the PPWR apply?" answers with aplomb, and sometimes wrongly. Here, every date
appears in the profile's `regulatory_calendar.yaml`, with the URL of the
official text where it was verified. Same files = same box.

The same calendar is also passed to the synthesis prompt (placeholder `{calendar}`): when
the model mentions a deadline, it has the real date instead of guessing it.

The node never blocks the digest: a missing or malformed file produces a digest without
the box, with a ⚠️ line in the log and an entry in the errors.
"""

import time
from datetime import date
from html import escape
from pathlib import Path

import yaml

from trendsonar.chrome import CHROME_EN, chrome, html_text
from trendsonar.paths import profile_paths, resolve

# Default display window. Eighteen months ahead: far enough for a client to have time to
# prepare, close enough for the box to stay short. Three months back: an obligation that
# has just come into application remains a conversation topic, an obligation in force for a
# year is no longer news.
DEFAULT_AHEAD_DAYS = 548
DEFAULT_PAST_DAYS = 92

# Required fields of each deadline. `source` is required just like the date: a deadline
# without a reference official text has no place in the file.
REQUIRED_FIELDS = ("date", "text", "what", "source")


def parse_calendar(raw: dict) -> list[dict]:
    """
    Validates the content of regulatory_calendar.yaml and returns the list of deadlines,
    each date converted to `datetime.date`.

    Raises ValueError at the first invalid entry, with its rank and the reason: a
    half-readable file would produce a half-wrong box, which is worse than no box.
    """
    if not isinstance(raw, dict) or not isinstance(raw.get("deadlines"), list):
        raise ValueError("key 'deadlines' missing or not a list")

    deadlines = []
    for i, entry in enumerate(raw["deadlines"], 1):
        if not isinstance(entry, dict):
            raise ValueError(f"deadline no. {i}: not a dictionary")
        missing = [f for f in REQUIRED_FIELDS if not entry.get(f)]
        if missing:
            raise ValueError(f"deadline no. {i}: missing field(s) {', '.join(missing)}")

        # YAML already converts "2026-08-12" into a date; a string remains possible if the
        # date is written between quotes. Any other format is refused.
        value = entry["date"]
        if isinstance(value, str):
            try:
                value = date.fromisoformat(value)
            except ValueError:
                raise ValueError(f"deadline no. {i}: unreadable date '{entry['date']}' "
                                 f"(expected format YYYY-MM-DD)") from None
        if not isinstance(value, date):
            raise ValueError(f"deadline no. {i}: unreadable date '{entry['date']}'")

        deadlines.append({**entry, "date": value})
    return deadlines


def select_deadlines(deadlines: list[dict], today: date,
                     ahead_days: int = DEFAULT_AHEAD_DAYS,
                     past_days: int = DEFAULT_PAST_DAYS) -> tuple[list[dict], list[dict]]:
    """
    Splits the deadlines to display into two lists:
    - upcoming (today included, up to `ahead_days`), from the nearest to the farthest;
    - recently passed (up to `past_days` back), from the most recent to the oldest.

    Deadlines outside these two windows are not displayed. A deadline falling today is
    "upcoming": it applies today, not yesterday.
    """
    upcoming, recent = [], []
    for d in deadlines:
        delta = (d["date"] - today).days
        if 0 <= delta <= ahead_days:
            upcoming.append(d)
        elif -past_days <= delta < 0:
            recent.append(d)
    upcoming.sort(key=lambda d: d["date"])
    recent.sort(key=lambda d: d["date"], reverse=True)
    return upcoming, recent


def countdown(target: date, today: date, t: dict | None = None) -> str:
    """
    Readable countdown: "today", "in 12 days", "in 4 months", "2 months ago".

    Months are whole calendar months counted from date to date: from October 7th to
    February 12th, there are 4 whole months, not 4.2. Below 45 days we count in days,
    because "in 1 month" for 44 days hides an urgency.

    `t`: the chrome catalog of the digest language for the box (trendsonar/chrome.py).
    English by default — which is what the synthesis prompt gets (calendar_prompt_text):
    prompts are written in English, whatever the digest language.
    """
    t = t or CHROME_EN
    delta = (target - today).days
    if delta == 0:
        return t["cd_today"]
    days = abs(delta)
    if days < 45:
        amount = t["cd_one_day"] if days == 1 else t["cd_days"].format(n=days)
    else:
        early, late = (today, target) if delta > 0 else (target, today)
        months = (late.year - early.year) * 12 + (late.month - early.month)
        if late.day < early.day:
            months -= 1  # the last month is not whole
        amount = t["cd_one_month"] if months == 1 else t["cd_months"].format(n=months)
    return (t["cd_in"] if delta > 0 else t["cd_ago"]).format(amount=amount)


def _format_date(d: date) -> str:
    """Date in ISO format: 2027-02-12."""
    return d.isoformat()


def render_calendar_html(upcoming: list[dict], recent: list[dict], today: date,
                         t: dict | None = None) -> str:
    """
    HTML box of the deadlines. Empty string if there is nothing to display.

    Each row carries a link to the official text: the reader must be able to check a date
    without trusting the box. `t`: the chrome catalog of the digest language
    (trendsonar/chrome.py), English by default. Dates stay ISO: unambiguous in any language.
    """
    if not upcoming and not recent:
        return ""
    t = t or CHROME_EN

    green = "#1b5e20"

    def rows(items: list[dict]) -> str:
        out = []
        for d in items:
            src = escape(d["source"], quote=True)
            label = escape(d.get("source_label") or t["reg_official"])
            out.append(
                f"<tr style='border-bottom:1px solid #e3ece3'>"
                f"<td style='padding:6px 8px;vertical-align:top;white-space:nowrap'>"
                f"<strong>{_format_date(d['date'])}</strong><br>"
                f"<span style='color:#666;font-size:0.85em'>{escape(countdown(d['date'], today, t))}"
                f"</span></td>"
                f"<td style='padding:6px 8px;vertical-align:top'>"
                f"<strong>{escape(d['text'])}</strong><br>"
                f"{escape(d['what'])}<br>"
                f"<a href='{src}' style='font-size:0.8em'>{label}</a></td>"
                f"</tr>"
            )
        return "".join(out)

    table_s = "width:100%;border-collapse:collapse;font-size:0.88em"
    parts = [
        f"<div style='margin:24px 0;border:1px solid {green}40;border-left:4px solid {green};"
        f"background:#f4f8f4;padding:14px 18px'>",
        f"<h3 style='color:{green};font-size:0.9em;font-weight:600;margin:0 0 10px;"
        f"letter-spacing:0.03em'>{html_text(t, 'reg_title')}</h3>",
    ]
    if upcoming:
        parts.append(f"<table style='{table_s}'>{rows(upcoming)}</table>")
    if recent:
        parts.append(
            "<p style='margin:12px 0 4px;color:#555;font-size:0.85em;font-weight:600'>"
            f"{html_text(t, 'reg_recent')}</p>"
            f"<table style='{table_s}'>{rows(recent)}</table>"
        )
    parts.append(
        "<p style='margin:10px 0 0;color:#888;font-size:0.78em'>"
        f"{html_text(t, 'reg_note')}</p>"
    )
    parts.append("</div>")
    return "".join(parts)


def calendar_prompt_text(upcoming: list[dict], recent: list[dict], today: date) -> str:
    """
    Text version of the calendar, inserted into the synthesis prompt. The model uses it to
    date an implication without inventing a date. Explicit string if nothing is displayed,
    so that the prompt never contains an unexplained hole.
    """
    if not upcoming and not recent:
        return "(no verified deadline in the displayed window)"
    lines = []
    for d in upcoming:
        lines.append(f"- {_format_date(d['date'])} ({countdown(d['date'], today)}) — "
                     f"{d['text']} : {d['what']}")
    for d in recent:
        lines.append(f"- {_format_date(d['date'])} (applied {countdown(d['date'], today)}) — "
                     f"{d['text']} : {d['what']}")
    return "\n".join(lines)


def load_calendar_file(profile_name: str, profile_dir: Path | None = None) -> dict:
    """Reads the profile's regulatory_calendar.yaml. Raises an error if missing."""
    path = (profile_dir or resolve().profile_dir(profile_name)) / "regulatory_calendar.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# ═══════════════════════════════════════════════════════════════════════════════
# The node
# ═══════════════════════════════════════════════════════════════════════════════

def make_regulatory_node(profile: dict, today: date | None = None):
    """
    Builds the regulatory-deadlines node. Placed between filter and synthesize: synthesize
    needs the calendar text for its prompt, and inserts the HTML box under the digest.

    `today` is injectable for tests; in production it is the run date.
    """
    profile_name = profile["name"]

    def regulatory(state: dict) -> dict:
        t0 = time.monotonic()
        run_day = today or date.fromisoformat(state["run_date"])

        def degrade(message: str) -> dict:
            """Output without the box, but visible in the log and the errors."""
            print(f"[regulatory] ⚠️ {message}")
            return {
                "regulatory_context": "",
                "regulatory_prompt": "(regulatory calendar unavailable for this run)",
                "errors": list(state.get("errors", [])) + [f"regulatory: {message}"],
                "run_log": list(state.get("run_log", [])) + [{
                    "node": "regulatory", "icon": "⚠️",
                    "summary": f"calendar unavailable ({message})",
                    "duration_s": time.monotonic() - t0,
                }],
            }

        try:
            raw = load_calendar_file(profile_name, profile_paths(profile).profile_dir(profile_name))
            deadlines = parse_calendar(raw)
            options = raw.get("settings") or {}
            upcoming, recent = select_deadlines(
                deadlines, run_day,
                int(options.get("ahead_days", DEFAULT_AHEAD_DAYS)),
                int(options.get("past_days", DEFAULT_PAST_DAYS)),
            )
            # The box in the digest language; the prompt text stays English (prompt)
            html = render_calendar_html(upcoming, recent, run_day, chrome(profile))
            prompt_text = calendar_prompt_text(upcoming, recent, run_day)
        except Exception as e:
            return degrade(f"{type(e).__name__}: {e}")

        return {
            "regulatory_context": html,
            "regulatory_prompt": prompt_text,
            "run_log": list(state.get("run_log", [])) + [{
                "node": "regulatory", "icon": "📅",
                "summary": (f"{len(upcoming)} upcoming deadline(s) · {len(recent)} recent "
                            f"· {len(deadlines)} in the calendar"),
                "duration_s": time.monotonic() - t0,
            }],
        }

    return regulatory
