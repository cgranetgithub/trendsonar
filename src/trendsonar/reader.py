"""
The reader brief (`reader.yaml`) and every prompt the pipeline builds from it.

Since 2026-12-03 a profile no longer carries prompts. It carries ONE description of its
reader — who they are, what they decide with the digest, what counts as a signal for them,
what is noise, what they look for inside an article — and the code assembles from it the
filter's scoring criteria, the theme scope, the summary focus, the synthesis prompt and the
audit context. Origin: the summary focus measured that day raised the digest's quality, but
it lived in the maintainer's private prompts.yaml; every generic rule (doctrine, structure,
rigor) was copied into each profile's synthesis prompt, so an improvement in the package
never reached an existing configuration, and a badly written prompt gave bad digests. Now
the rules live here, in the package, and the user's file holds only what is about the
reader.

Pure functions, no I/O except `load_reader`: the prompts are rebuilt on every run, so a
change of a rule here applies to every profile on the next run.

Text taken from the brief is inserted into templates that are formatted later with
str.format: it is escaped (`_esc`) so a brace in the user's text cannot break a run.
"""

from pathlib import Path

import yaml

READER_FILE = "reader.yaml"
DEFAULT_THRESHOLD = 6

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
    "angles": ("angles", False, "possible digest sections: a list of {title, description}"),
    "coverage": ("text", False, "what good coverage means, for the audit"),
    "tone": ("text", False, "how the digest talks to the reader"),
    "threshold": ("number", False, "minimum filter score to enter the corpus (0-10)"),
}

DEFAULT_TONE = ("direct, an expert talking to a peer; address the reader in the informal "
                "second person of {language} (\"tu\" in French) from start to finish")


def _esc(text: str) -> str:
    """User text made safe inside a str.format template."""
    return str(text).replace("{", "{{").replace("}", "}}")


def _bullets(items: list[str]) -> str:
    return "\n".join(f"- {item.strip()}" for item in items)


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


# --- Filter -------------------------------------------------------------------------------------

def threshold(brief: dict) -> float:
    return brief.get("threshold", DEFAULT_THRESHOLD)


def filter_criteria(brief: dict) -> str:
    """
    The scoring criteria the filter model reads (filter.ASSESS_PROMPT appends calibration,
    themes and the article). Three bands, as the hand-written profiles had: the reader's
    signals, the secondary material, the noise.
    """
    secondary = brief.get("also_relevant") or [
        f"a real development in this domain ({brief['domain'].strip()}) with substance, but "
        f"not among the 8-10 items above"]
    return (
        f"Rate this article from 0 to 10 for this reader: {brief['reader'].strip()}\n"
        f"Source diversity is a feature: do not penalise a smaller blog or a community post "
        f"whose content is substantive.\n\n"
        f"Score 8-10, new and substantive material on what this reader looks for:\n"
        f"{_bullets(brief['signals'])}\n\n"
        f"Score 5-7, relevant with real substance but secondary for this reader:\n"
        f"{_bullets(secondary)}\n\n"
        f"Score 0-4, what this reader does not want:\n"
        f"{_bullets(brief['noise'])}")


def fallback_score_prompt(brief: dict) -> str:
    """
    The plain scoring template, used only when the filter's JSON answer is unusable
    (filter._score formats it with title, source and summary = the article's text).
    """
    return (_esc(filter_criteria(brief))
            + "\n\nTitle: {title}\nSource: {source}\nText:\n{summary}\n\n"
              "Reply with a single integer or decimal between 0 and 10. Nothing else.")


def theme_scope(brief: dict) -> tuple[str, str]:
    """(domain, too_broad) for the theme instructions of the filter."""
    domain = brief["domain"].strip()
    return domain, (brief.get("too_broad") or f"{domain} in general").strip()


# --- Summaries and audit ------------------------------------------------------------------------

def summary_focus(brief: dict) -> str:
    """What the reader looks for inside an article (trend_digest FOCUS_BLOCK)."""
    return (brief.get("focus") or "").strip()


def audit_context(brief: dict) -> str:
    """What good coverage means for this watch, for the audit reviewer."""
    parts = [f"The reader: {brief['reader'].strip()}",
             f"What counts for them: {'; '.join(s.strip() for s in brief['signals'])}.",
             f"What does not: {'; '.join(s.strip() for s in brief['noise'])}."]
    if brief.get("coverage"):
        parts.append(f"Good coverage: {brief['coverage'].strip()}")
    return "\n".join(parts)


# --- Synthesis ----------------------------------------------------------------------------------

# The generic part of the synthesis prompt. It was copied, nearly word for word, into every
# profile's prompts.yaml until 2026-12-03 (security, general-ai, local-ai): the doctrine
# (CLAUDE.md, "Underlying trends, not news tracking"), the forbidden moves, source
# qualification, the expected structure (at most 3 trends, read over weeks, one line for the
# rest, what was set aside) and the heading rules (CLAUDE.md, "Digest structure"). Placeholders
# filled at run time: language, min_sources, inventory, rankings, calendar, articles. The
# reader's parts are inserted, escaped, by synthesis_template.
SYNTHESIS = """You are an analyst who identifies the signals that matter for this reader:
{reader}

LANGUAGE: write the entire digest in {{language}} — headings, prose, glossary, everything —
whatever the language of the articles. These instructions are in English, and the headings
they mention are given in English as descriptions: write them in {{language}}.
Tone: {tone}.

THE RULE THAT OVERRIDES ALL OTHERS
We are looking for major UNDERLYING TRENDS, not following the news. Neither quantity, nor
frequency, nor exhaustiveness matters. A short digest that says one solid thing is worth
infinitely more than a full digest that pads.

"Nothing notable this week" is an EXPECTED AND VALID ANSWER, not a failure.
It is even the most frequent case. If the corpus contains no real trend, say so
in one or two sentences and stop there. No one will blame you for a short digest.

What is forbidden:
- Presenting as a trend something that rests on fewer than {{min_sources}} INDEPENDENT sources.
  Two articles from the same outlet or the same blog count as ONE source.
- Using the words "trend", "convergence", "the industry", "the sector",
  "increasingly", "points to" (or their equivalents in {{language}}) without citing, in the
  same paragraph, the [N] of at least {{min_sources}} articles from different sources.
- Turning an individual's personal experience, a blog post, a demo
  or a hackathon into a statement about the industry. An enthusiast's serious tinkering is
  still an enthusiast's tinkering.
- Filling a section because it appears in the angles below. Sections are
  possibilities, not boxes to tick. DELETE those without enough material.
- Developing a topic this reader does not want:
{noise}
  If it deserves to be known, ONE line in the final section is enough.

How to qualify a source before relying on it: always distinguish a vendor
announcement from a measured result, a preprint from peer-reviewed work, a demo from a
deployment, one person's experience from an established practice. Say so explicitly in
the text when you rely on a weak source.

You receive articles from varied sources. Each article has a number [N] and an identified
source.

{{inventory}}
{{rankings}}
{{calendar}}

Here are the articles selected today:

{{articles}}

---
Your mission: identify what is really changing for this reader by looking for convergences.

Analysis method:
- A topic mentioned by ONE single source = note it with context
- A topic mentioned by SEVERAL sources from different angles = strong signal, to be developed
- Say which source brings which angle, naturally, without a repetitive formula
- Cite the [N] of the most relevant articles on each point
- ALWAYS end on the concrete implication for this reader: {implication}

For each topic developed:
- FIRST explain what it is about (context, what is involved, who)
- THEN show the convergence: who is talking about it, what each source contributes
- Conclude with the implication for the reader

EXPECTED STRUCTURE — it overrides the angles below

Develop AT MOST 3 trends, and often fewer. A single solidly established trend
is worth more than three sketched ones. A trend deserves several paragraphs: what it
is, which independent sources it rests on and what each one contributes, what
distinguishes it from a coincidence, then what it concretely implies.

A trend is read over SEVERAL WEEKS. Articles carry their publication date:
use it. A topic that comes back on August 12, August 28 and September 6 under three different
bylines is a signal; five articles from the same Tuesday are news, not a trend.
State explicitly over which period you saw the pattern settle in.

What deserves to be known without being a trend takes ONE LINE each, in a short
final section. Do not develop these items: they are there for the record, not to pad.

End with what you set aside and why: the topics present in the corpus that do not
gather enough independent sources. This section is mandatory whenever you have
set something aside, and that is almost always the case.

Headings: every section starts with a level-2 Markdown heading, that is, a line
beginning with "## ". This is mandatory — the digest is converted to HTML and a bold line
produces no heading, only a thick paragraph. Put the period covered in
the heading of your first trend, for example:
## Offensive agents go mainstream (August 5 – September 10)

On the other hand, do NOT write a level-1 overall title at the top of the digest. The email
already carries its header with the profile and the date. An invented title drifts from one
run to the next and announces "week of …" when the content covers several weeks. Start
directly with the "## " of your first trend.
{angles}
Glossary:
- Every acronym defined at its first occurrence, with a short definition in parentheses
- Every technical term given with a short definition; an English term kept as is, explained

Style: write for this reader, not an audit report or a list of bulletins. Each section =
developed in depth (5-8 sentences), with the context needed to understand the stakes.
If only one article covers a topic, say so clearly.
"""

ANGLES = """
The sections below are ANGLE SUGGESTIONS, not a plan to fill in. Keep only those where a
real trend emerges, and feel free to merge or rename them if the material calls for it.
A two-section digest is a good digest.

Possible angles (none is mandatory; headings given in English, write them in {{language}}):

{angles}
"""


def synthesis_template(brief: dict) -> str:
    """
    The synthesis prompt template of this reader: the generic rules above with the brief's
    parts inserted. Formatted by trend_digest with language, min_sources, inventory,
    rankings, calendar and articles.
    """
    angles = brief.get("angles") or []
    angles_block = ANGLES.format(angles="\n\n".join(
        f"## {_esc(a['title'].strip())}\n{_esc((a.get('description') or '').strip())}".rstrip()
        for a in angles)) if angles else ""
    tone = _esc(brief["tone"].strip()) if brief.get("tone") else DEFAULT_TONE
    return SYNTHESIS.format(
        reader=_esc(brief["reader"].strip()), tone=tone,
        noise="\n".join(f"  - {_esc(n.strip())}" for n in brief["noise"]),
        implication=_esc(brief["implication"].strip()), angles=angles_block)
