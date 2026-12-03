"""
Audit report — how the local digests are rated by the reviewer, over time.

The audit node records every review in the `digest_audits` table of each profile's
database. The email shows one audit at a time, with the average of the previous ones; that
answers "can this digest be trusted?". This report answers the question the audit exists
for: "is the local setup improving?", criterion by criterion, profile by profile.

It is also the input of the `/audit-review` skill (.claude/skills/audit-review/), which
reads the contested passages and missed topics of several audits to find the defects that
come back, and proposes prompt or code fixes for them.

Usage:
    uv run trendsonar audit-report                     # every profile, last 8 audits
    uv run trendsonar audit-report --profile security --last 20
    uv run trendsonar audit-report --details           # + verdict, contested, missed
    uv run trendsonar audit-report --json              # machine-readable, for the skill

Read-only: it never writes to a database, and a profile without audits is simply skipped.
"""

import argparse
import json
import sqlite3
import sys
from pathlib import Path

from trendsonar.nodes.audit import CRITERIA
from trendsonar.paths import resolve

# Databases folder; None = resolved like the pipeline does (--home, TRENDSONAR_HOME, current
# directory, XDG — see src/trendsonar/paths.py). Tests point it at a temporary folder.
DB_DIR: Path | None = None

# Short column headers, in the order of CRITERIA. The full labels live in audit.py.
SHORT_LABELS = {
    "grounding": "ground", "overreach": "overr", "representativeness": "repres",
    "diversity": "divers", "neutrality": "neutr", "clarity": "clear",
}

# A change of less than this many points between the recent and the earlier average is
# reported as "stable". One reviewer, one point out of ten: below that, it is noise.
TREND_THRESHOLD = 1.0


def load_audits(db_path: Path, profile: str, limit: int = 8) -> list[dict]:
    """
    Audits of a profile, from the oldest to the most recent (reading order of a series).

    Each entry carries the scores, the cost, and the full parsed result (`report`: verdict,
    justifications, contested, missed). A missing database or table yields an empty list:
    a profile that was never audited is not an error.
    """
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(db_path) as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                """SELECT * FROM digest_audits WHERE profile = ?
                   ORDER BY id DESC LIMIT ?""",
                (profile, limit),
            ).fetchall()
    except sqlite3.Error:
        return []
    audits = []
    for row in reversed(rows):
        entry = dict(row)
        try:
            entry["report"] = json.loads(entry.get("report_json") or "{}")
        except json.JSONDecodeError:
            entry["report"] = {}  # a corrupted row keeps its scores, loses its details
        entry.pop("report_json", None)
        audits.append(entry)
    return audits


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def trend(audits: list[dict], key: str = "overall") -> str:
    """
    Direction of a score: the average of the most recent half against the earlier half.

    Halves rather than "last vs previous": a single audit is one reviewer's opinion on one
    week, and two consecutive points mostly measure the week. Needs at least four audits
    with that score; fewer says so instead of inventing a direction.
    """
    values = [a.get(key) for a in audits if a.get(key) is not None]
    if len(values) < 4:
        return f"not enough audits ({len(values)}/4)"
    half = len(values) // 2
    earlier, recent = _mean(values[:half]), _mean(values[half:])
    delta = recent - earlier
    if abs(delta) < TREND_THRESHOLD:
        word = "stable"
    else:
        word = "improving" if delta > 0 else "worsening"
    return f"{word} ({earlier:.1f} → {recent:.1f})"


def format_profile(profile: str, audits: list[dict], details: bool = False) -> str:
    """Text block for one profile: one line per audit, then trends. Pure function."""
    keys = [key for key, _, _ in CRITERIA]
    header = (f"{'date':<10}  " + "  ".join(f"{SHORT_LABELS[k]:>6}" for k in keys)
              + f"  {'overall':>7}  {'cost':>7}  model")
    lines = [f"── {profile} ── {len(audits)} audit(s)", header]

    def cell(v, width):
        return f"{'—':>{width}}" if v is None else f"{v:>{width}.0f}"

    for a in audits:
        cost = a.get("cost_usd")
        lines.append(
            f"{(a.get('run_date') or '')[:10]:<10}  "
            + "  ".join(cell(a.get(k), 6) for k in keys)
            + f"  {cell(a.get('overall'), 7)}  "
            + (f"{'—':>7}" if cost is None else f"${cost:>6.3f}")
            + f"  {a.get('model') or ''}"
            + ("  (subscription)" if a.get("backend") == "claude_cli" else "")
        )
    # Money actually billed (API backend; rows from before the backend column were all API)
    # is never added to the list-price equivalent of subscription audits: "a wrong figure in
    # a report is worse than no figure".
    billed = sum(a.get("cost_usd") or 0 for a in audits
                 if (a.get("backend") or "api") == "api")
    covered = sum(a.get("cost_usd") or 0 for a in audits if a.get("backend") == "claude_cli")
    cost_text = f"billed: ${billed:.2f}"
    if covered:
        cost_text += f" · covered by the Claude subscription (API list price): ${covered:.2f}"
    lines.append(f"overall trend: {trend(audits)} · {cost_text}")
    # Trust criteria only: clarity (a style score) must not rank ahead of trust defects in
    # the report /audit-review starts from; it gets its own line
    weakest = sorted(
        ((k, _mean([a.get(k) for a in audits])) for k in keys if k != "clarity"),
        key=lambda kv: (kv[1] is None, kv[1] if kv[1] is not None else 0),
    )
    if weakest and weakest[0][1] is not None:
        lines.append("weakest criteria on average: " + ", ".join(
            f"{k} {m:.1f}" for k, m in weakest[:2] if m is not None))
    clarity = _mean([a.get("clarity") for a in audits])
    if clarity is not None:
        lines.append(f"clarity for a new reader (not in overall): {clarity:.1f} on average")

    if details:
        for a in audits:
            report = a.get("report") or {}
            lines.append("")
            lines.append(f"  {(a.get('run_date') or '')[:10]} — {report.get('verdict', '')}")
            for title, field in (("contested", "contested"), ("missed", "missed"),
                                 ("strength", "strengths")):
                for item in report.get(field) or []:
                    lines.append(f"    [{title}] {item}")
            # Diagnosis (reports from 2026-11-27 on): the cause and the proposed change are
            # what /audit-review groups across audits to find recurring defects.
            for d in report.get("diagnosis") or []:
                lines.append(f"    [diagnosis/{d.get('stage') or '?'}/"
                             f"{d.get('confidence') or '?'}] {d.get('symptom', '')} — cause: "
                             f"{d.get('likely_cause', '')} — change: {d.get('change', '')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trendsonar audit-report",
                                     description="Digest audit ratings over time.")
    parser.add_argument("--profile", help="one profile (default: every profile with audits)")
    parser.add_argument("--last", type=int, default=8, help="audits per profile (default 8)")
    parser.add_argument("--details", action="store_true",
                        help="also print verdict, contested passages and missed topics")
    parser.add_argument("--json", action="store_true", help="machine-readable output")
    parser.add_argument("--home", help="trendsonar home (config/ and data/); default: $TRENDSONAR_HOME, the current directory, then XDG folders")
    args = parser.parse_args(argv)

    db_dir = DB_DIR or resolve(args.home).db_dir
    if args.profile:
        profiles = [args.profile]
    else:
        profiles = sorted(p.stem for p in db_dir.glob("*.db")) if db_dir.exists() else []
    data = {p: load_audits(db_dir / f"{p}.db", p, args.last) for p in profiles}
    data = {p: a for p, a in data.items() if a}

    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
        return 0
    if not data:
        print("No audit recorded yet. The audit node writes to digest_audits when "
              "settings.yaml > audit.enabled is true.")
        return 0
    print("\n\n".join(format_profile(p, a, args.details) for p, a in data.items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
