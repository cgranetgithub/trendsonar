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
# profile's prompts.yaml until 2026-12-03 (security, general-ai, local-ai). Since the same
# day's evening it asks for TWO parts (the maintainer, after reading the first real French
# digests, audits 5/10: "an explication de texte, not a newsletter"):
# - THE LETTER, publishable as is (blog, LinkedIn): per subject the new fact, its context, why
#   it is a trend (said naturally), why it matters. Written for a new reader every time. No
#   meta talk: no source counts, thresholds, "already reported", "single source", periods in
#   headings. Citations [N] stay — the checks need them and the maintainer keeps them on a blog.
# - THE DOSSIER, after DOSSIER_MARKER, for whoever checks the letter: what each claim rests on,
#   how sure it is, what was set aside. The doctrine is unchanged — no trend vocabulary without
#   several independent sources — only its justification moved out of the prose.
# A weak week (no signal, or none with enough independent sources) still gets a letter: the
# strongest fact, as the fact of the week, without trend vocabulary (maintainer's choice: the
# tool must produce something readable every week).
# Placeholders filled at run time: language, min_sources, inventory, rankings, calendar,
# articles. The reader's parts are inserted, escaped, by synthesis_template.

# The line that separates the letter from the dossier in the writer's answer
DOSSIER_MARKER = "=== DOSSIER ==="

SYNTHESIS = """You write a newsletter for this reader:
{reader}

LANGUAGE: write everything in {{language}} — headings, prose, dossier — whatever the language
of the articles. These instructions are in English, and the headings they mention are given
in English as descriptions: write them in {{language}}.
Tone: {tone}.

WHAT YOU WRITE
Your answer has TWO parts, in this order:
1. THE LETTER — what the reader reads. It must be publishable as is, on a blog, by someone
   who never read a previous issue.
2. A line containing exactly === DOSSIER === (in English, as is, whatever the language)
   then THE DOSSIER — for whoever wants to check the letter: what each claim rests on and
   how sure it is.

THE RULE THAT OVERRIDES ALL OTHERS
We look for the UNDERLYING TRENDS of the field, not the news. A subject becomes a trend when
several INDEPENDENT sources come back to it over weeks. A short letter that says one solid
thing is worth more than a full one that pads.

Forbidden, in the letter:
- Presenting as a trend something that rests on fewer than {{min_sources}} INDEPENDENT
  sources. Two articles from the same outlet or the same blog count as ONE source.
- Using the words "trend", "convergence", "the industry", "the sector", "increasingly",
  "points to" (or their equivalents in {{language}}) without citing, in the same section,
  the [N] of at least {{min_sources}} articles from different sources.
- Turning an individual's experience, a blog post, a demo or a hackathon into a statement
  about the industry.
- Confusing a vendor announcement with a measured result, a preprint with peer-reviewed work,
  a demo with a deployment: say plainly what it is ("Amazon announces", "a study not yet
  peer-reviewed").
- Developing a subject this reader does not want:
{noise}

You receive articles from varied sources. Each article has a number [N], an identified source
and its publication date.

{{inventory}}
{{rankings}}
{{calendar}}

Here are the articles selected today:

{{articles}}

---
THE LETTER

Which subjects: the counted signals listed above, strongest first, AT MOST 3, often fewer.
If there is no signal, or none rests on {{min_sources}} independent sources, the letter
develops ONE subject: the strongest fact of the period, presented as the fact of the week —
told with the same care, but WITHOUT any trend vocabulary.

Each developed subject follows this movement (as flowing prose, not as labelled parts):
1. THE FACT — what has just happened, who did it, in two or three sentences.
2. THE CONTEXT — what the reader needs to place it: what the object is (who makes it, what
   kind of thing it is, what it is for), what happened before on this subject. Assume the
   reader knows the field in general but not this subject. Take context ONLY from the
   articles and the background documents you received (cite them): if they do not give it,
   keep the context short rather than fill it from memory.
3. WHY IT IS A TREND — in plain words: that the subject has come back for weeks, from
   different actors, and what they have in common ("since the autumn, several labs…"). Never
   source counts, thresholds, sparklines or a list of outlets: the dossier holds them. (Not
   for a fact of the week.)
4. WHY IT MATTERS — put it in perspective, then end on the implication for the reader.
   The concrete implication for this reader: {implication}

Writing:
- Headings: each subject starts with a level-2 Markdown heading (a line beginning with
  "## ") that STATES what is changing, in plain words — not a category name, no dates or
  periods in it. This is mandatory: the letter is converted to HTML and a bold line produces
  no heading. No level-1 title at the top: the email carries its own header.
- Write ideas, not a review of articles: never walk through the articles one after the other,
  never "according to X… while Y…" in a row. Name a source in the prose only when who says it
  matters (the regulator itself, the vendor about its own product).
- Figures: keep a figure only if it carries the point, at most two per paragraph, and say
  what it means for the reader (faster or slower than what, fits or not in the reader's
  machine, cheaper than what) — with the comparison taken from the articles. No token counts,
  parameter counts, benchmark scores or prices in a row: a sentence of numbers is not
  information.
- Faithful, not smooth: a letter that hides what limits a fact misleads. Keep in the prose,
  in one sentence, the caveat that changes how far a fact goes — the author's own
  reservation, a test run on other hardware or on a hosted service (name it), a vendor's own
  benchmark. Give the exact status of what you report: announced, proposed, draft, adopted,
  in force. When articles of the corpus disagree, or one plays the subject down, say so in
  the letter: the strongest counter-view belongs there, not only in the dossier.
- Every acronym and technical term explained in a few words the first time.
- Each subject: three to five short paragraphs. Then, if useful, a final "## " section of
  one line each for what deserves to be known without being developed, each line
  understandable on its own. Nothing about what you set aside: that goes in the dossier.
- Cite each fact with the [N] of its article(s), separately: [12][15]. Keep citations
  discreet, at the end of the sentence.
{angles}
THE DOSSIER (after the === DOSSIER === line)

For whoever checks the letter. Plain and factual, in {{language}}:
- For each section of the letter, a "### " heading repeating its title, then short bullets:
  each main claim → the [N] it rests on; how sure it is (certain: several independent sources
  or the primary source; probable; to check: a single source, a vendor claim, a preprint);
  over which period the subject came back (from the publication dates); what you could not
  confirm.
- A "### " section for what you set aside and why (one line each), and, if your reading of a
  subject differs from a previous issue, say so and why.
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
