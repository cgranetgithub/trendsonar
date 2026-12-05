"""
The reader brief (`reader.yaml`): loading, validation and the audit's context.

A profile carries no prompt, only ONE description of its reader — who they are, what they
decide with the digest, what counts as a signal, what is noise, what they look for inside
an article. v2 (docs/v2-plan.md) has no relevance filter and builds its own prompts in
analysis.py and nodes/digest.py; the brief still feeds the analysis focus, the writer and the
audit reviewer's context. The v1 prompt builders (filter criteria, theme scope, synthesis
template) were removed with the v1 pipeline.

Pure functions, no I/O except `load_reader`.
"""

from pathlib import Path

import yaml

READER_FILE = "reader.yaml"

# key -> (kind, required, what it is for — shown in validation messages)
FIELDS = {
    "reader": ("text", True, "who reads the digest and what they decide with it"),
    "domain": ("text", True, "what the watch is about, in one line"),
    "signals": ("list", True, "what counts as a signal for this reader (scores 8-10)"),
    "noise": ("list", True, "what this reader does not want (scores 0-4)"),
    "focus": ("text", True, "what the reader looks for inside an article (summaries)"),
    "implication": ("text", True, "the concrete question every developed trend must answer "
                                  "for this reader"),
    "too_broad": ("text", False, "themes that would be the whole domain, never created"),
    "also_relevant": ("list", False, "relevant but secondary material (scores 5-7)"),
    "angles": ("angles", False, "unused since v2 (kept so old briefs validate): possible digest sections"),
    "coverage": ("text", False, "what good coverage means, for the audit"),
    "tone": ("text", False, "how the digest talks to the reader"),
    "threshold": ("number", False, "unused since v2 (kept so old briefs validate): the relevance filter is gone"),
}

# --- Loading and validation -------------------------------------------------------------------

def validate_reader(brief, where: Path) -> list[str]:
    """Problems of a reader brief, each naming the file and the key. Pure function."""
    if not isinstance(brief, dict):
        return [f"{where}: must be a mapping of the reader brief keys "
                f"({', '.join(k for k, v in FIELDS.items() if v[1])} are required)"]
    problems = []
    for key, (kind, required, what) in FIELDS.items():
        value = brief.get(key)
        if value is None:
            if required:
                problems.append(f"{where}: `{key}` is required — {what}")
            continue
        if kind == "text" and (not isinstance(value, str) or not value.strip()):
            problems.append(f"{where}: `{key}` must be a non-empty string — {what}")
        elif kind == "list" and (not isinstance(value, list) or not value
                                 or not all(isinstance(v, str) and v.strip() for v in value)):
            problems.append(f"{where}: `{key}` must be a non-empty list of strings — {what}")
        elif kind == "angles" and (not isinstance(value, list) or not all(
                isinstance(a, dict) and isinstance(a.get("title"), str) and a["title"].strip()
                and isinstance(a.get("description", ""), str)
                # a typo such as `descripton` would silently drop the description
                and set(a) <= {"title", "description"} for a in value)):
            problems.append(f"{where}: `{key}` must be a list of {{title, description}} — "
                            f"{what}")
        elif kind == "number" and (isinstance(value, bool) or not isinstance(value, (int, float))
                                   or not 0 <= value <= 10):
            problems.append(f"{where}: `{key}` must be a number between 0 and 10, "
                            f"got {value!r}")
    # str() so a YAML key such as `2026:` (an int) is reported, not a TypeError
    unknown = sorted(str(k) for k in set(brief) - set(FIELDS))
    if unknown:
        problems.append(f"{where}: unknown key(s) {', '.join(unknown)} "
                        f"(known: {', '.join(FIELDS)})")
    return problems


def load_reader(path: Path, problems: list[str]) -> dict:
    """Reads and validates reader.yaml; problems are appended, {} returned on failure."""
    if not path.is_file():
        problems.append(f"{path}: missing — the reader brief of the profile "
                        f"(see docs/configuration.md, \"reader.yaml\")")
        return {}
    try:
        brief = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (yaml.YAMLError, OSError) as e:
        problems.append(f"{path}: cannot be read — {e}")
        return {}
    found = validate_reader(brief, path)
    problems += found
    return brief if not found else {}


# --- Audit context -------------------------------------------------------------------------------

def summary_focus(brief: dict) -> str:
    """What the reader looks for inside an article (audit pipeline description)."""
    return (brief.get("focus") or "").strip()


def audit_context(brief: dict) -> str:
    """What good coverage means for this watch, for the audit reviewer."""
    parts = [f"The reader: {brief['reader'].strip()}",
             f"What counts for them: {'; '.join(s.strip() for s in brief['signals'])}.",
             f"What does not: {'; '.join(s.strip() for s in brief['noise'])}."]
    if brief.get("coverage"):
        parts.append(f"Good coverage: {brief['coverage'].strip()}")
    return "\n".join(parts)
