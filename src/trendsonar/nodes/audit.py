"""
Audit node — has the digest re-read by a frontier model.

Why this node exists: the digest is written by a local 27-billion-parameter model from an
RSS corpus (or, with the Claude backend, by the Claude model named in the pipeline
description — trendsonar/llm.py). Nothing guarantees it is right. It has already built a convincing story from a
single article, without that reflecting the sector.

Two distinct failure modes, which call for two different looks:
  1. The digest drifts away from its corpus — unsupported claims, generalization from too
     thin a base. Checked by comparing digest and corpus.
  2. The corpus itself does not reflect the sector — too few or too homogeneous sources.
     Calls for an outside look, hence a web search.

This node can neither modify the digest nor prevent it from being sent. It adds an opinion,
nothing more. Any failure on its side lets the digest through intact, with a ⚠️ line in the
run report — never a silent failure.

Design constraint: network calls are isolated in `run_audit()`, to which the client is
injected. Everything else (prompt construction, response reading, rendering, cost
computation, persistence) is made of pure functions, testable offline. The API key is never
read at module level: pytest must be able to import this file.

Language. The prompt is in English; the verdict and justifications, which are shown in the
email next to the digest, are requested in the digest's language (`language` argument,
coming from `digest_language(profile)`). The labels of the HTML sections (titles, criteria,
table headers, severities, stages) are chrome in the same language, from the catalog of
trendsonar/chrome.py: `CRITERIA` keeps the English labels for the prompt, the renderers take
`t` (English by default). Since 2026-12-03; until then the labels were English.
"""

import json
import os
from html import escape as _html_escape
import sqlite3
import subprocess
import tempfile
import time
from pathlib import Path

from trendsonar import reader
from trendsonar.chrome import CHROME_EN, chrome
from trendsonar.paths import profile_paths


def _esc(value) -> str:
    """HTML-escapes text coming from the reviewer. Quotes are left alone: they are harmless in
    a text node, and French apostrophes would otherwise render as &#x27; in some clients."""
    return _html_escape(str(value), quote=False)


# The five rated criteria, in display order.
# The key is the one expected in the model's JSON and the column name in the database.
CRITERIA = [
    ("grounding",          "Factual grounding",
     "Is every claim in the digest supported by an article in the corpus?"),
    ("overreach",          "Resistance to over-interpretation",
     "Does the digest avoid generalizing from too thin a base?"),
    ("representativeness", "Representativeness",
     "Does the corpus reflect what the sector actually talked about?"),
    ("diversity",          "Source diversity",
     "Enough varied sources, without excessive dependence on any one of them?"),
    ("neutrality",         "Neutrality",
     "Bias, sensationalism, or an angle not justified by the sources?"),
    # Since 2026-12-03 the digest is a letter for a new reader (design decision 26): no
    # criterion measured what the maintainer had found missing — "not very readable", "an
    # explication de texte". Not part of `overall`, which stays the judgment of trust, so the
    # history of overall ratings remains comparable.
    ("clarity",            "Clarity for a new reader",
     "Can a reader who never read a previous issue understand each subject — the fact, its "
     "context, why it matters — without meta talk about sources or lists of figures?"),
]

# Maximum length of an article summary passed to the judge, for articles that could not be
# read in full (paywall, refusal): the RSS summary is all there is.
MAX_SUMMARY_CHARS = 400

# Maximum length of an article's FULL TEXT passed to the judge. Until 2026-11-27 the judge only
# saw the 400-character RSS summary, so it would have flagged as "not grounded" a figure that
# sits in the body of the article — the grounding criterion was unanswerable. The full text
# is what the grounding node already checks figures against. Capped per article so that one
# long essay (Martin Fowler, Pragmatic Engineer: 30,000 characters) does not crowd out the
# rest. Measured on 2026-11-27 on the four weekly profiles: 220,000 to 270,000 characters for
# 50 articles with this cap, i.e. ~55,000 to 68,000 input tokens.
MAX_FULL_TEXT_CHARS = 8_000


# ═══════════════════════════════════════════════════════════════════════════════
# Prompt construction
# ═══════════════════════════════════════════════════════════════════════════════

SYSTEM_PROMPT = """You are a critical reviewer. You are given a weekly press review \
written automatically by a small local language model, the corpus of articles it was drawn \
from, and a description of how it was produced.

You have two missions.

1. Judge whether the review can be trusted. Not whether it is pleasant to read. Be precise \
and demanding; quote verbatim the passages you challenge. A high score must be earned: if \
everything is correct but bland, say so. (Clarity for a new reader is rated separately, \
as its own criterion, and never counts in how far the review can be trusted.) If a claim cannot be verified in the corpus \
provided, it is a grounding defect, even if it happens to be true. Articles marked "read in \
full" come with their text (long ones are truncated, which is stated); articles marked "NOT \
read in full" were only available to the review through their RSS summary, so the review may \
only attribute to them what that summary says.

2. Help the owner improve the pipeline. For every important defect, explain WHY the pipeline \
most likely produced it, using what you are told about how the review was made: the brief \
(a few verbatim sentences) the local model received for each article instead of the full \
text, the exact instructions it was given, the selection rules, and the deterministic checks \
that ran afterwards. Name the stage at fault and propose a concrete change. Distinguish what \
you can see (a brief that lacks the nuance the full text has) from what you infer (the model \
ignored an instruction): say "hypothesis" when you infer. Also say what works well, with \
examples — the owner needs to know what to keep, not only what to fix.

Use web search to check what the sector actually talked about over the period, and to spot \
what the review missed. It is the only way to judge whether the corpus is representative."""


def pipeline_description(settings: dict, summary_focus: str = "") -> str:
    """
    How a digest is made, for the reviewer's diagnosis. Built from settings.yaml, the source
    of truth, so that a model change or a new cap is described as it is — an "observed"
    diagnosis resting on a stale description would be worse than none (independent review,
    2026-11-27). Pure function.

    It also states which checks are DELIBERATELY lenient, and why (CLAUDE.md, grounding).
    Without that, the reviewer proposed undoing them — e.g. counting sources per paragraph,
    which used to contradict digests that were right — and /audit-review would have
    collected that false lead every week.
    """
    ollama = settings.get("ollama", {}) or {}
    pipe = settings.get("pipeline", {}) or {}
    filter_model = ollama.get("model_filter", "the light model")
    writer_model = ollama.get("model_synthesize", "the writing model")
    # With the claude_code backend (trendsonar/llm.py) every call goes to one Claude model:
    # describing the local models would send the reviewer's diagnosis to the wrong place.
    llm_cfg = settings.get("llm") or {}
    if llm_cfg.get("backend") == "claude_code":
        filter_model = writer_model = llm_cfg.get("claude_model", "a Claude model")
    min_chars = pipe.get("min_article_chars", 1500)
    return f"""\
- Collection: a fixed list of RSS feeds per profile, plus a few web search queries (SearXNG).
- Reading: every new article is downloaded and its main text extracted and cleaned of page
  chrome. A text under {min_chars:,} characters (a news brief, a micro-post, a release note)
  or an unreadable page (paywall, refusal) is dropped and never enters the corpus.
{_trend_steps(filter_model, writer_model, summary_focus)}- Checks afterwards (deterministic, no model). They flag, they never edit the review:
  - trend claims: for each SECTION (heading to heading) using trend vocabulary, count the
    distinct sources cited; flag it under {pipe.get("min_sources_per_trend", 3)}. Counted per
    section ON PURPOSE: digests state a thesis at the top of a section and cite in the detail
    paragraphs; per-paragraph counting flagged digests that were right. A paragraph using
    "convergence" without its own citations is therefore not, by itself, a check failure —
    judge whether the SECTION supports it. Hedges ("not a trend", "what I set aside") are
    never flagged, on purpose.
  - figures: every number on a citing line must appear in the full text of a cited article.
    Lines citing an article that was not read in full are not checked, and figures supplied
    by the instructions themselves (the machine's GPU, memory, installed models) are
    accepted — both on purpose: when in doubt, the check stays silent.
  Their results are shown below. When you propose changing a check, respect these choices
  or say explicitly why the trade-off should change.
"""


def _trend_steps(filter_model: str, writer_model: str, summary_focus: str = "") -> str:
    """Counting decides what a trend is, the model explains it (the only writing path)."""
    # The judge must know a focus steered what the summaries keep, or it blames the
    # summariser's rules (or calls it bias) for a detail the focus ranked lower (review,
    # 2026-12-03)
    focus = (f"\n  The summariser was told what this watch's reader looks for, to choose among"
             f"\n  details AFTER the article's own main point: \"{summary_focus}\". A detail"
             f"\n  outside it may be dropped by design; a main point dropped is a defect."
             if summary_focus else "")
    return f"""\
- Filter: {filter_model} (local) assesses each article alone, 0-10, on up to 12,000
  characters of its full text; it tags it with ONE theme from the watch's theme registry
  and flags press releases. Themes belong to families listed by the maintainer.
- Counting (Python, no model): independent sources (distinct outlets, press releases
  excluded) per theme and family, per 7-day window by publication date, over up to 12
  weeks. A SPIKE is a subject that gets clearly more sources this week than its past
  predicts; a RISE is a family whose share of active sources grew over the last 4 weeks.
  The numbers and weekly curves are written by this program, not by a model, in a box the
  reader sees under the letter.
- Writing: ONE call to {writer_model} (local, thinking on, 32K context) with synthesis
  instructions built by the package from the watch's reader brief (shown below). It receives the counted signals as the trends to
  build on (it may decline one that is a single event covered by several outlets; with no
  signal counted at the threshold, the program names ONE "fact of the week" — the most
  covered theme of the period — to be told without trend vocabulary), and each
  article as a SUMMARY that {filter_model} wrote from the full text: 700-1,000 characters of
  prose, then 3-6 passages kept only if found word for word in the article.{focus}
  It answers with a LETTER for a new reader (fact, context, why it is a trend, why it
  matters; deliberately no source counts or "single source" notes in the prose) and a
  DOSSIER the reader sees under it (claims → articles, confidence, set aside), given to you
  after the review when the writer produced one.
  The corpus below shows, per article, that summary and the full text: judge whether a
  defect comes from the summary or from the writing.
- Context: before writing, background pages are searched for the likely subjects (SearXNG,
  read in full, notes by {filter_model} with verbatim passages). They are marked BACKGROUND in
  the corpus, numbered after the articles, citable for context; the grounding check never
  counts them as sources of a trend.
"""


def _format_corpus(corpus: list) -> str:
    """
    Formats the corpus for the judge: one article per block, with the score the local
    filter gave it. This score is passed on deliberately — it lets the judge say whether
    the local filtering ranked badly, not only whether the writing went astray.

    Each article carries its full text (capped at MAX_FULL_TEXT_CHARS) when the read node
    could read it, otherwise its RSS summary — and the block SAYS which one it is. The
    writer was given the same distinction (summary vs "article NOT read"): the judge must
    know that an unread article could only be cited for what its summary says, or it will
    blame the digest for not knowing what was behind a paywall.

    "Read" follows the writer's rule exactly (`_format_articles` in synthesize.py): an
    article counts as read when it has a `brief` — the key under which trend_digest stores the
    summary it wrote from the full text (the classic `brief` node, removed on 2026-12-03,
    stored its extractive excerpt there). Having a full text is not enough: an article whose
    summary was not given would only be known to the writer by its RSS summary. Labelling those "read in full" would make the judge blame the
    digest for facts it was never given (found by the independent review, 2026-11-27).
    """
    blocks = []
    for i, a in enumerate(corpus, 1):
        full_text = (a.get("full_text") or "").strip()
        if a.get("brief") and full_text:
            cut = full_text[:MAX_FULL_TEXT_CHARS]
            if len(full_text) > MAX_FULL_TEXT_CHARS:
                # "stored": the read node already caps what it keeps, so this is not
                # necessarily the article's real length
                cut += f" […truncated, stored text is {len(full_text):,} characters]"
            # The brief first: it is what the writing model actually saw. A gap between the
            # brief and the full text is the reviewer's best clue to a defect's cause.
            body = (f"    Brief given to the writing model: {a['brief']}\n"
                    f"    Full text (article read in full):\n    {cut}")
        else:
            body = (f"    RSS summary only (article NOT read in full):\n"
                    f"    {(a.get('summary') or '')[:MAX_SUMMARY_CHARS]}")
        blocks.append(
            f"[{i}] {a.get('title', '')}\n"
            f"    Source: {a.get('source', '')} · published {(a.get('published') or '')[:10]} "
            + ("· BACKGROUND page found by web search for context — never evidence of a "
               "trend\n" if a.get("background")
               else f"· local score {a.get('score') or 0:.1f}/10\n")
            + f"{body}"
        )
    return "\n\n".join(blocks)


def _source_distribution(corpus: list) -> str:
    """
    Distribution of articles by source, the most represented first.
    Gives the judge what it needs to measure diversity without counting itself.
    """
    counts: dict[str, int] = {}
    # background pages (context step) are not sources of the digest's claims
    corpus = [a for a in corpus if not a.get("background")]
    for a in corpus:
        s = a.get("source") or "unknown"
        counts[s] = counts.get(s, 0) + 1
    lines = [f"  {n:2} · {src}" for src, n in
             sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]
    return f"{len(counts)} distinct sources for {len(corpus)} articles:\n" + "\n".join(lines)


def _format_checks(grounding: list | None, figures: list | None,
                   coverage: dict | None = None) -> str:
    """
    Results of the deterministic checks, as the reviewer should read them. Pure function.

    `coverage` says what the checks could actually look at. Without it, "nothing flagged"
    would read as a validation even when no figure line was checkable or the digest had no
    headings (in which case the trend check loses its precision).
    """
    if grounding is None and figures is None:
        return "Not available for this run."
    coverage = coverage or {}
    scope = []
    if coverage.get("no_headings"):
        scope.append("- WARNING: the review has no section headings, so the trend check could "
                     "not work per section and its result is unreliable.")
    if "figures_checked" in coverage:
        scope.append(f"- Figure check covered {coverage['figures_checked']} citing line(s)"
                     + (" — nothing was checkable, so its silence proves nothing."
                        if not coverage["figures_checked"] else "."))
    if "trend_claims" in coverage:
        scope.append(f"- Trend vocabulary found in {coverage['trend_claims']} section(s).")
    lines = []
    for f in grounding or []:
        lines.append(f"- Trend claim with {f.get('n_sources', 0)} independent source(s) "
                     f"({', '.join(f.get('sources') or []) or 'none cited'}): "
                     f"« {f.get('excerpt', '')} »")
    for f in figures or []:
        lines.append(f"- Figure(s) {', '.join(f.get('figures') or [])} not found in the cited "
                     f"article(s) {f.get('cited')}: « {f.get('excerpt', '')} »")
    result = "\n".join(lines) or "Nothing flagged by either check."
    return "\n".join(scope + [result]) if scope else result


def _build_audit_prompt(digest_md: str, corpus: list, context: str = "",
                        language: str = "", instructions: str = "",
                        grounding: list | None = None, figures: list | None = None,
                        settings: dict | None = None, coverage: dict | None = None,
                        summary_focus: str = "", dossier: str = "") -> str:
    """
    Assembles the message submitted to the judge. Pure function: no network call, no state.

    `context` comes from reader.yaml (reader.audit_context) and describes what good coverage
    means for this profile (a security watch and an economic watch do not have the same
    expectations).

    `language` is the language the digest is written in ("French"): the judge writes its
    whole report in that language, since it is displayed in the email right under a digest
    in that language. Empty = no instruction.

    `instructions` (the synthesis prompt as sent, articles removed), `grounding` and
    `figures` (results of the deterministic checks) let the judge trace a defect to its
    cause in the pipeline — the maintainer's request, 2026-11-27: "it must really help me
    understand and improve". Without them the judge could only say what is wrong, not why.
    """
    criteria = "\n".join(f"- {key} : {label}. {question}" for key, label, question in CRITERIA)
    context_block = (f"\n## Expectations specific to this watch\n\n{context.strip()}\n"
                     if context.strip() else "")
    instructions_block = (
        f"\n## The exact instructions the writing model received\n\n"
        f"<instructions>\n{instructions.strip()}\n</instructions>\n"
        if instructions.strip() else "")
    # The dossier the reader sees under the letter (design decision 26). Without it the judge
    # blamed the letter for reservations "removed" that were in the dossier.
    dossier_block = (
        f"\n## The writer's dossier, shown to the reader under the review\n\n"
        f"The review above is a LETTER meant to be read (and possibly published) on its own; "
        f"under it the reader sees this dossier: what each claim rests on, how sure it is, "
        f"what was set aside. Judge the letter. Use the dossier to see what the letter rests "
        f"on and whether its confidence is honest; a caveat that changes how far a fact goes "
        f"is still missing from the letter if it is only here, but say so as such, not as "
        f"\"removed\".\n\n<dossier>\n{dossier.strip()}\n</dossier>\n"
        if dossier.strip() else
        "\n(The writer produced no dossier for this review: judge the letter alone.)\n")
    language_rule = (
        f"\nWrite every text value of the JSON in {language}, the language of the review "
        f"you are reading. Keep the JSON keys and the enumerated values (severity, stage, "
        f"confidence) exactly as shown, and quote passages verbatim in their original "
        f"language.\n" if language else "")

    return f"""## The review to evaluate

{digest_md}
{dossier_block}{context_block}
## How this review was produced

{pipeline_description(settings or {}, summary_focus)}{instructions_block}
## Results of the deterministic checks on this review

{_format_checks(grounding, figures, coverage)}

## The corpus it is drawn from

{_source_distribution(corpus)}

{_format_corpus(corpus)}

## What you must return

Rate each of these six criteria from 0 to 10:

{criteria}

You may reason in prose first. Then end your answer with a JSON block, and nothing after it:

```json
{{
  "grounding": 0,
  "overreach": 0,
  "representativeness": 0,
  "diversity": 0,
  "neutrality": 0,
  "clarity": 0,
  "overall": 0,
  "verdict": "two or three sentences: can this review be trusted, and why",
  "top_findings": ["the three findings the owner must read first", "...", "..."],
  "criteria": {{
    "grounding": {{
      "why": "why this score: what you checked and what you found",
      "good": "what is right on this criterion, with an example",
      "missing": "what is wrong or missing, with the passage",
      "to_improve": "what would raise this score"
    }},
    "overreach": {{"why": "...", "good": "...", "missing": "...", "to_improve": "..."}},
    "representativeness": {{"why": "...", "good": "...", "missing": "...", "to_improve": "..."}},
    "diversity": {{"why": "...", "good": "...", "missing": "...", "to_improve": "..."}},
    "neutrality": {{"why": "...", "good": "...", "missing": "...", "to_improve": "..."}},
    "clarity": {{"why": "...", "good": "...", "missing": "...", "to_improve": "..."}}
  }},
  "strengths": ["what the review does well, with an example — what to keep"],
  "defects": [
    {{"passage": "passage quoted verbatim", "problem": "what is wrong with it",
      "severity": "high|medium|low"}}
  ],
  "biases": [
    {{"bias": "the slant or systematic tendency", "evidence": "where it shows"}}
  ],
  "diagnosis": [
    {{"symptom": "the defect or bias, briefly",
      "likely_cause": "why the pipeline most likely produced it",
      "stage": "sources|filter|selection|brief|instructions|local_model|checks",
      "confidence": "observed|hypothesis",
      "change": "the concrete change to make in the pipeline",
      "expected_effect": "what it would fix, and any risk"}}
  ],
  "missed": ["topic the sector talked about that the review missed, and why it matters"]
}}
```

`overall` is not an average: it is your overall judgment of how far this review can be \
trusted. `clarity` is not part of it: a clear letter can be wrong and a dull one right. Explain the scores most when they are low. Lists may be empty if you have nothing \
to report, but do not pad them. `confidence` is "observed" when the cause is visible in what \
you were given (a brief lacking the nuance, an instruction that invites the defect, a check \
that did not flag it), "hypothesis" otherwise.
{language_rule}"""


# ═══════════════════════════════════════════════════════════════════════════════
# Reading the response
# ═══════════════════════════════════════════════════════════════════════════════

_SCORE_KEYS = [key for key, _, _ in CRITERIA] + ["overall"]
# What makes an answer usable: a rating of TRUST. A reply rating only clarity (or a stray
# {"clarity": n} after the main block) says nothing on whether the digest can be trusted.
_TRUST_KEYS = [k for k in _SCORE_KEYS if k != "clarity"]


def _last_json_object(text: str) -> dict | None:
    """
    Returns the last valid JSON object containing at least one rating.

    Why not a regular expression: a greedy pattern in DOTALL mode swallows everything
    between the first and the last brace of the text, which produces an invalid string as
    soon as the model quotes an example before its verdict. We therefore decode from each
    `{` with `raw_decode`, which stops cleanly at the end of the object and tolerates the
    text that follows. The last rated object wins, in line with the instruction "end with
    this block, and nothing after it".
    """
    decoder = json.JSONDecoder()
    found = None
    for i, char in enumerate(text):
        if char != "{":
            continue
        try:
            obj, _ = decoder.raw_decode(text[i:])
        except json.JSONDecodeError:
            continue
        # A NUMERIC rating is required, not just the presence of the key: the
        # `justifications` block carries exactly the same keys, with sentences as values.
        # Without this guard, it would pass for the verdict, since it comes after it.
        if isinstance(obj, dict) and any(_is_rating(obj.get(c)) for c in _TRUST_KEYS):
            found = obj
    return found


def _is_rating(v) -> bool:
    """True if the value is a usable number. True equals 1 in Python: we exclude it."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _parse_audit(content: str | None) -> dict | None:
    """
    Extracts the verdict from the text returned by the judge. Returns None if nothing usable.

    Intended robustness: the model may wrap its JSON in prose, enclose it in a code block,
    or truncate its answer. We therefore look for the LAST JSON object of the text, since
    the instruction asks to end with it. Out-of-range ratings are clamped into [0, 10]
    rather than failing the whole audit for an 11.

    A response without any usable rating is a failure: better a ⚠️ line than an audit
    section empty of meaning.
    """
    if not content:
        return None

    raw = _last_json_object(content)
    if raw is None:
        return None

    def rating(key):
        v = raw.get(key)
        return max(0.0, min(10.0, float(v))) if _is_rating(v) else None

    scores = {key: rating(key) for key in _SCORE_KEYS}
    if all(scores[k] is None for k in _TRUST_KEYS):
        return None  # no readable rating of trust: the response is worthless

    def text(v) -> str:
        # A model that answers an item as an object instead of a string: join its values
        # rather than printing a Python dict into the email.
        if isinstance(v, dict):
            return " — ".join(str(x).strip() for x in v.values() if str(x).strip())
        return str(v).strip() if v not in (None, "") else ""

    def list_field(key):
        v = raw.get(key)
        return [text(x) for x in v if text(x)] if isinstance(v, list) else []

    def records(key, fields):
        """List of dicts restricted to the expected fields; free-text items are kept as the
        first field rather than dropped (a model that answers with strings still says
        something worth showing)."""
        out = []
        for item in raw.get(key) or [] if isinstance(raw.get(key), list) else []:
            if isinstance(item, dict):
                rec = {f: text(item.get(f)) for f in fields}
            elif text(item):
                rec = {f: "" for f in fields} | {fields[0]: text(item)}
            else:
                continue
            if any(rec.values()):
                out.append(rec)
        return out

    criteria_raw = raw.get("criteria") if isinstance(raw.get("criteria"), dict) else {}
    criteria = {}
    for key, _, _ in CRITERIA:
        c = criteria_raw.get(key)
        if isinstance(c, dict):
            criteria[key] = {f: text(c.get(f)) for f in ("why", "good", "missing", "to_improve")}
        elif text(c):
            criteria[key] = {"why": text(c), "good": "", "missing": "", "to_improve": ""}

    # Older verdict format (before 2026-11-27): one sentence per criterion and a flat list of
    # contested passages. Still read, so stored audits and a terse answer render the same.
    justifications = raw.get("justifications")
    justifications = justifications if isinstance(justifications, dict) else {}
    for key, value in justifications.items():
        if key in dict.fromkeys(k for k, _, _ in CRITERIA) and key not in criteria and text(value):
            criteria[key] = {"why": text(value), "good": "", "missing": "", "to_improve": ""}

    defects = records("defects", ["passage", "problem", "severity"])
    for item in list_field("contested"):
        defects.append({"passage": item, "problem": "", "severity": ""})
    for d in defects:
        if d["severity"] not in ("high", "medium", "low"):
            d["severity"] = ""

    return {
        **scores,
        "verdict":        text(raw.get("verdict")),
        "top_findings":   list_field("top_findings")[:3],
        "criteria":       criteria,
        # Kept for compatibility (audit_report --details, stored rows): the "why" per criterion
        "justifications": {k: v["why"] for k, v in criteria.items() if v.get("why")},
        "strengths":      list_field("strengths"),
        "defects":        defects,
        "contested":      [d["passage"] for d in defects],
        "biases":         records("biases", ["bias", "evidence"]),
        "diagnosis":      records("diagnosis", ["symptom", "likely_cause", "stage",
                                                "confidence", "change", "expected_effect"]),
        "missed":         list_field("missed"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Cost
# ═══════════════════════════════════════════════════════════════════════════════

def _cost_usd(tokens_in: int, tokens_out: int, pricing: dict, searches: int = 0) -> float:
    """
    Cost of the call in dollars: input tokens, output tokens, and web searches.

    Searches are billed separately from tokens, per thousand. Omitting them would
    systematically underestimate the cost, yet this figure is used to decide whether the
    audit is worth its bill — it must be right.

    The prices live in settings.yaml and not in the code: they change without warning, and
    a wrong figure in a report is worse than no figure.
    """
    price_in  = float(pricing.get("input_per_mtok", 0) or 0)
    price_out = float(pricing.get("output_per_mtok", 0) or 0)
    price_web = float(pricing.get("web_search_per_1k", 0) or 0)
    return ((tokens_in or 0) / 1_000_000 * price_in
            + (tokens_out or 0) / 1_000_000 * price_out
            + (searches or 0) / 1_000 * price_web)


# ═══════════════════════════════════════════════════════════════════════════════
# Persistence — lets us follow the quality of the local digest over time
# ═══════════════════════════════════════════════════════════════════════════════

def init_audit_db(db_path: Path):
    """Creates the digest_audits table if it does not exist (same DB as the rest of the profile)."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS digest_audits (
                id                 INTEGER PRIMARY KEY AUTOINCREMENT,
                run_date           TEXT NOT NULL,
                profile            TEXT NOT NULL,
                model              TEXT,
                grounding          REAL,
                overreach          REAL,
                representativeness REAL,
                diversity          REAL,
                neutrality         REAL,
                clarity            REAL,
                overall            REAL,
                verdict            TEXT,
                report_json        TEXT,
                tokens_in          INTEGER,
                tokens_out         INTEGER,
                cost_usd           REAL,
                created_at         TEXT DEFAULT (datetime('now')),
                backend            TEXT
            )
        """)
        # Migration in place for tables created before 2026-11-27. `backend` tells real API
        # spend ("api") from a list-price equivalent covered by the subscription
        # ("claude_cli"): without it, a cost total would mix money spent and money not spent.
        columns = {row[1] for row in conn.execute("PRAGMA table_info(digest_audits)")}
        if "backend" not in columns:
            conn.execute("ALTER TABLE digest_audits ADD COLUMN backend TEXT")
        # 2026-12-03: the clarity criterion (letter for a new reader)
        if "clarity" not in columns:
            conn.execute("ALTER TABLE digest_audits ADD COLUMN clarity REAL")


def save_audit(db_path: Path, run_date: str, profile: str, model: str,
               result: dict, tokens_in: int, tokens_out: int, cost: float,
               backend: str = "api"):
    """Records an audit. A --force run on the same day adds one more row, deliberately:
    we want to be able to compare two audits of the same digest."""
    init_audit_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """INSERT INTO digest_audits
               (run_date, profile, model, grounding, overreach, representativeness,
                diversity, neutrality, clarity, overall, verdict, report_json,
                tokens_in, tokens_out, cost_usd, backend)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (run_date, profile, model,
             result.get("grounding"), result.get("overreach"),
             result.get("representativeness"), result.get("diversity"),
             result.get("neutrality"), result.get("clarity"), result.get("overall"),
             result.get("verdict", ""), json.dumps(result, ensure_ascii=False),
             tokens_in, tokens_out, cost, backend),
        )


def load_history(db_path: Path, profile: str, limit: int = 8) -> list[float]:
    """
    Overall ratings of previous audits, from the most recent to the oldest.
    Used to display a trend: the fundamental question is not "is this digest good"
    but "is the local setup improving".
    """
    if not db_path.exists():
        return []
    try:
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                """SELECT overall FROM digest_audits
                   WHERE profile = ? AND overall IS NOT NULL
                   ORDER BY id DESC LIMIT ?""",
                (profile, limit),
            ).fetchall()
        return [r[0] for r in rows]
    except sqlite3.Error:
        return []  # missing table or unreadable database: no trend, no failure


# ═══════════════════════════════════════════════════════════════════════════════
# HTML rendering — amber palette, to tell the external judgment from the local metrics
# ═══════════════════════════════════════════════════════════════════════════════

_AMBER_BG     = "#4a3410"
_AMBER_TEXT   = "#e0b877"
_AMBER_BORDER = "#6a4f1e"
_AMBER_TITLE  = "#a97a1e"
_AMBER_LIGHT  = "#f8f4ea"


def _bar(rating: float | None, width: int = 14) -> str:
    """Monospace progress bar for a rating out of 10."""
    if rating is None:
        return "—"
    filled = round((rating / 10) * width)
    return ("█" * filled) + ("░" * (width - filled))


def _label(t: dict, key: str, **values) -> str:
    """A chrome label for HTML: escaped like reviewer text, then formatted."""
    return _esc(t[key]).format(**values)


def _footer(meta: dict, t: dict | None = None) -> str:
    """Where the judgment comes from and what it cost. Pure function."""
    t = t or CHROME_EN
    parts = []
    if meta.get("model"):    parts.append(_esc(meta["model"]))
    if meta.get("searches"): parts.append(_label(t, "au_searches", n=meta["searches"]))
    if meta.get("tokens_in"):
        parts.append(_label(t, "au_tokens",
                            tokens_in=f"{meta['tokens_in']:,}".replace(",", " "),
                            tokens_out=f"{meta.get('tokens_out', 0):,}".replace(",", " ")))
    if meta.get("cost") is not None:
        # With the claude_cli backend nothing is billed per call: the figure is what the same
        # tokens would cost at API list price, kept so that both backends stay comparable.
        parts.append(_label(t, "au_cost_subscription", cost=f"{meta['cost']:.3f}")
                     if meta.get("subscription") else f"${meta['cost']:.3f}")
    if meta.get("duration_s"):       parts.append(f"{meta['duration_s']:.0f}s")
    if meta.get("average") is not None:
        parts.append(_label(t, "au_average", n=meta.get("n_history", 0),
                            average=f"{meta['average']:.1f}"))
    return (f"<p style='margin:14px 0 0;color:#999;font-size:0.8em'>"
            f"{' · '.join(parts)}</p>") if parts else ""


def _notes_html(notes: list) -> str:
    """Non-blocking warnings (expiring login): shown IN the audit section, because the run
    log of the email is rendered by synthesize, before the audit runs."""
    return "".join(
        f"<p style='margin:8px 0 0;color:#b9770e;font-size:0.85em'>⚠️ {_esc(n)}</p>"
        for n in notes or [])


def _render_audit(result: dict, meta: dict, t: dict | None = None) -> str:
    """
    Short audit section, right under the digest: overall rating, verdict, the three findings
    to read first, and one line per criterion. Pure function: no network, no database.

    `meta` carries what describes the call rather than the judgment: model, tokens, cost,
    duration, historical average, notes. Every text coming from the model is HTML-escaped:
    a passage quoting "<script>" or "a < b" must render as text, never as markup.
    All styles are inline: Gmail strips <style> blocks.
    `t`: the chrome catalog of the digest language (trendsonar/chrome.py), English by default.
    """
    if not result:
        return ""
    t = t or CHROME_EN

    overall = result.get("overall")
    rating_text = f"{overall:.0f}/10" if overall is not None else _label(t, "au_not_rated")
    banner = (
        f"<div style='background:{_AMBER_LIGHT};border-left:3px solid {_AMBER_TITLE};"
        f"padding:12px 16px;margin:0 0 14px'>"
        f"<div style='font-family:ui-monospace,SFMono-Regular,Menlo,monospace;"
        f"font-size:1.1em;color:#111'>{rating_text} <span style='color:{_AMBER_TITLE}'>"
        f"{_bar(overall)}</span></div>"
        f"<div style='color:#444;margin-top:6px'>{_esc(result.get('verdict') or '')}</div>"
        f"</div>"
    )
    findings = result.get("top_findings") or []
    top = ("<p style='margin:10px 0 4px;color:#333;font-weight:600;font-size:0.9em'>"
           + _label(t, "au_read_first") + "</p><ol style='margin:0 0 12px;padding-left:20px;color:#444;"
           "font-size:0.9em'>" + "".join(f"<li style='margin:4px 0'>{_esc(f)}</li>"
                                         for f in findings) + "</ol>") if findings else ""

    th = (f"background:{_AMBER_BG};color:{_AMBER_TEXT};padding:8px 12px;"
          f"text-align:left;border:1px solid {_AMBER_BORDER};font-size:0.85em")
    td = "padding:8px 12px;border:1px solid #e8e0d0;vertical-align:top;color:#444"
    td_rating = ("padding:8px 12px;border:1px solid #e8e0d0;vertical-align:top;"
                 "font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#111;white-space:nowrap")
    criteria = result.get("criteria") or {}
    rows = []
    for i, (key, _, _) in enumerate(CRITERIA):
        rating = result.get(key)
        background = "background:#faf7f0;" if i % 2 else ""
        why = (criteria.get(key) or {}).get("why") or (result.get("justifications") or {}).get(key, "")
        label = _label(t, 'crit_' + key)
        if key == "clarity":
            # not part of the overall rating above: said, or 8/10 next to 4/10 reads as a
            # contradiction
            label += f" <span style='color:#888'>({_label(t, 'au_not_in_overall')})</span>"
        rows.append(
            f"<tr><td style='{td};{background}'>{label}</td>"
            f"<td style='{td_rating};{background}'>{'—' if rating is None else f'{rating:.0f}'} "
            f"<span style='color:{_AMBER_TITLE}'>{_bar(rating, 10)}</span></td>"
            f"<td style='{td};{background}color:#666'>{_esc(why)}</td></tr>"
        )
    table = (
        f"<table style='border-collapse:collapse;width:100%;margin:0 0 10px;font-size:0.9em'>"
        f"<thead><tr><th style='{th}'>{_label(t, 'au_criterion')}</th>"
        f"<th style='{th}'>{_label(t, 'au_rating')}</th>"
        f"<th style='{th}'>{_label(t, 'au_why_rating')}</th></tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table>"
    )
    pointer = ("<p style='margin:6px 0 0;color:#888;font-size:0.82em'>"
               + _label(t, "au_pointer") + "</p>")
    disclaimer = (
        "<p style='margin:6px 0 0;color:#999;font-size:0.8em;font-style:italic'>"
        + _label(t, "au_disclaimer") + "</p>"
    )
    return (
        f"<div style='margin-top:40px;border-top:1px solid #ddd;padding-top:16px'>"
        f"<h3 style='color:{_AMBER_TITLE};font-size:0.85em;font-weight:600;margin:0 0 10px;"
        f"letter-spacing:0.05em'>{_label(t, 'au_title')}</h3>"
        f"{banner}{top}{table}{pointer}{_notes_html(meta.get('notes'))}"
        f"{_footer(meta, t)}{disclaimer}</div>"
    )


_SEVERITY_COLORS = {"high": "#c0392b", "medium": "#b9770e", "low": "#7f8c8d"}
# The pipeline stages the reviewer may name (`stage` of a diagnosis) — their label is the
# chrome catalog's "stage_<name>", in the digest language
_STAGES = ("sources", "filter", "selection", "brief", "instructions", "local_model", "checks")


def _render_audit_report(result: dict, t: dict | None = None) -> str:
    """
    Full audit report, at the bottom of the email: per-criterion explanation (why, what is
    good, what is missing, what would raise it), strengths, defects by severity, biases,
    diagnosis of the pipeline (symptom → likely cause → stage → change → expected effect),
    missed topics. Pure function; empty sections are left out.

    The point (the maintainer, 2026-11-27): "it must really help me understand and improve" — hence
    the diagnosis table, which ties each defect to a stage of the pipeline and a change.
    `t`: the chrome catalog of the digest language (trendsonar/chrome.py), English by default.
    """
    if not result:
        return ""
    t = t or CHROME_EN
    h4 = (f"<h4 style='color:{_AMBER_TITLE};font-size:0.9em;margin:20px 0 6px;"
          f"font-weight:600'>")
    small = "font-size:0.9em;color:#444"

    def ul(items):
        return (f"<ul style='margin:0;padding-left:20px;{small}'>"
                + "".join(f"<li style='margin:5px 0'>{x}</li>" for x in items) + "</ul>")

    parts = []

    # Per criterion
    criteria = result.get("criteria") or {}
    blocks = []
    for key, _, _ in CRITERIA:
        c = criteria.get(key) or {}
        if not any(c.values()):
            continue
        rating = result.get(key)
        lines = [f"<b>{_label(t, 'crit_' + key)}</b> — "
                 f"{'—' if rating is None else f'{rating:.0f}/10'}"]
        for field, name in (("why", "au_why"), ("good", "au_good"),
                            ("missing", "au_missing"), ("to_improve", "au_to_improve")):
            if c.get(field):
                lines.append(f"<span style='color:#888'>{_label(t, name)}{t['colon']}</span> "
                             f"{_esc(c[field])}")
        blocks.append("<div style='margin:8px 0 12px;" + small + "'>" + "<br>".join(lines) + "</div>")
    if blocks:
        parts.append(h4 + _label(t, "au_explained") + "</h4>" + "".join(blocks))

    if result.get("strengths"):
        parts.append(h4 + _label(t, "au_strengths") + "</h4>"
                     + ul(_esc(s) for s in result["strengths"]))

    defects = sorted(result.get("defects") or [],
                     key=lambda d: {"high": 0, "medium": 1, "low": 2}.get(d.get("severity"), 3))
    if defects:
        items = []
        for d in defects:
            sev = d.get("severity")
            tag = (f"<span style='color:{_SEVERITY_COLORS[sev]};font-weight:600'>"
                   f"[{_label(t, 'sev_' + sev)}]</span> " if sev in _SEVERITY_COLORS else "")
            problem = f" — {_esc(d['problem'])}" if d.get("problem") else ""
            items.append(f"{tag}« {_esc(d.get('passage', ''))} »{problem}")
        parts.append(h4 + _label(t, "au_defects") + "</h4>" + ul(items))

    if result.get("biases"):
        parts.append(h4 + _label(t, "au_biases") + "</h4>" + ul(
            f"<b>{_esc(b.get('bias', ''))}</b>"
            + (f" — {_esc(b['evidence'])}" if b.get("evidence") else "")
            for b in result["biases"]))

    diagnosis = result.get("diagnosis") or []
    if diagnosis:
        th = (f"background:{_AMBER_BG};color:{_AMBER_TEXT};padding:6px 10px;text-align:left;"
              f"border:1px solid {_AMBER_BORDER};font-size:0.8em")
        td = "padding:6px 10px;border:1px solid #e8e0d0;vertical-align:top;color:#444;font-size:0.85em"
        rows = []
        for d in diagnosis:
            stage = (_label(t, "stage_" + d["stage"]) if d.get("stage") in _STAGES
                     else _esc(d.get("stage") or ""))
            conf = d.get("confidence")
            conf_txt = ("<br><span style='color:#888;font-size:0.9em'>"
                        + _label(t, "au_observed" if conf == "observed" else "au_hypothesis")
                        + "</span>" if conf else "")
            effect = (f"<br><span style='color:#888'>{_label(t, 'au_effect')}{t['colon']}</span> "
                      f"{_esc(d['expected_effect'])}" if d.get("expected_effect") else "")
            rows.append(
                f"<tr><td style='{td}'>{_esc(d.get('symptom', ''))}</td>"
                f"<td style='{td}'>{_esc(d.get('likely_cause', ''))}</td>"
                f"<td style='{td};white-space:nowrap'>{stage}{conf_txt}</td>"
                f"<td style='{td}'>{_esc(d.get('change', ''))}{effect}</td></tr>")
        parts.append(
            h4 + _label(t, "au_diagnosis") + "</h4>"
            f"<table style='border-collapse:collapse;width:100%;margin:4px 0'>"
            f"<thead><tr><th style='{th}'>{_label(t, 'au_symptom')}</th>"
            f"<th style='{th}'>{_label(t, 'au_cause')}</th>"
            f"<th style='{th}'>{_label(t, 'au_stage')}</th>"
            f"<th style='{th}'>{_label(t, 'au_change')}</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>"
            "<p style='margin:6px 0 0;color:#999;font-size:0.8em'>"
            + _label(t, "au_proposals") + "</p>")

    if result.get("missed"):
        parts.append(h4 + _label(t, "au_missed") + "</h4>"
                     + ul(_esc(m) for m in result["missed"]))

    if not parts:
        return ""
    return (
        f"<div style='margin-top:40px;border-top:2px solid {_AMBER_TITLE};padding-top:16px'>"
        f"<h3 style='color:{_AMBER_TITLE};font-size:0.85em;font-weight:600;margin:0 0 6px;"
        f"letter-spacing:0.05em'>{_label(t, 'au_report_title')}</h3>{''.join(parts)}</div>"
    )


def _render_audit_unavailable(message: str, t: dict | None = None) -> str:
    """Short notice under the digest when the audit failed: the email's run log is rendered
    before the audit runs, so without this an audit failure would leave no trace at all.
    The label is chrome (digest language); `message` is an English diagnostic, like the run
    log's lines."""
    t = t or CHROME_EN
    return (f"<div style='margin-top:30px;border-top:1px solid #ddd;padding-top:10px;"
            f"color:#b9770e;font-size:0.85em'>"
            f"{_label(t, 'au_unavailable', message=_esc(message))}</div>")


# ═══════════════════════════════════════════════════════════════════════════════
# The node
# ═══════════════════════════════════════════════════════════════════════════════

def make_audit_node(profile: dict, run_audit=None):
    """
    Builds the audit node. Enabled only if settings.yaml > audit.enabled is true.

    `run_audit` is the network entry point, injected to stay testable:
        run_audit(system, prompt, cfg) -> (text, tokens_in, tokens_out, searches[, notes])
    `notes` (optional 5th value) lists non-blocking warnings for the run report, such as an
    expiring subscription login. It raises any exception in case of problem; the node
    catches it and degrades. By default it follows `audit.backend`: headless Claude Code
    (`_run_audit_claude_cli`, "claude_cli", the default) or the Anthropic SDK
    (`_run_audit_anthropic`, "api").
    """
    settings     = profile["settings"]
    profile_name = profile["name"]
    cfg          = settings.get("audit", {}) or {}
    # What good coverage means for this reader, built from reader.yaml (trendsonar/reader.py)
    context      = reader.audit_context(profile["reader"])
    db_path      = profile_paths(profile).db(profile_name)

    # Two ways to reach the reviewer (settings.yaml > audit.backend):
    #   "claude_cli" (default) — headless Claude Code (`claude -p`), on the user's Claude
    #       subscription: no API billing, but it counts against the subscription's limits;
    #   "api" — the Anthropic SDK, billed to an Anthropic Console organization.
    #
    # Only the exact value "api" reaches the paid API. A typo ("claude-cli", "cli") must not
    # silently move every audit onto Console billing (found by the independent review,
    # 2026-11-27): an unknown value makes each audit degrade with an explicit message.
    backend = cfg.get("backend", "claude_cli")
    if run_audit is None:
        if backend == "claude_cli":
            run_audit = _run_audit_claude_cli
        elif backend == "api":
            run_audit = _run_audit_anthropic
        else:
            def run_audit(system, prompt, cfg):
                raise RuntimeError(f"unknown audit.backend {backend!r} — expected "
                                   f"\"claude_cli\" (subscription) or \"api\" (Console billing)")

    def audit(state: dict) -> dict:
        """
        Has the digest re-read, adds the section to the email and records the ratings.

        Never blocks the digest: any failure produces a ⚠️ line and leaves
        `digest_html` intact, audit marker removed.
        """
        t0 = time.monotonic()
        html = state.get("digest_html", "")
        # Section labels in the digest language (trendsonar/chrome.py); never raises
        t = chrome(profile)

        def insert_section(section_html: str, report_html: str = "") -> str:
            """Fills both audit slots: the summary under the digest, the full report at the
            bottom. An empty string removes a slot."""
            from trendsonar.nodes.synthesize import AUDIT_REPORT_SLOT, AUDIT_SLOT
            return html.replace(AUDIT_SLOT, section_html).replace(AUDIT_REPORT_SLOT, report_html)

        def degrade(message: str, summary: str) -> dict:
            """Output without audit, but visible in the email and the systemd journal."""
            print(f"[audit] ⚠️ {message}")
            errors = list(state.get("errors", [])) + [f"audit: {message}"]
            log_entry = {
                "node": "audit", "icon": "⚠️", "summary": summary,
                "duration_s": time.monotonic() - t0,
            }
            return {
                "digest_html": insert_section(_render_audit_unavailable(message, t)),
                "errors":      errors,
                "run_log":     list(state.get("run_log", [])) + [log_entry],
            }

        digest_md = state.get("digest_md", "")
        if not digest_md.strip():
            # Insufficient corpus or failed generation: there is nothing to judge.
            # This is not an audit failure, so no error is raised.
            log_entry = {
                "node": "audit", "icon": "🔍",
                "summary": "no digest to audit — audit skipped",
                "duration_s": time.monotonic() - t0,
            }
            return {
                "digest_html": insert_section(""),
                "run_log":     list(state.get("run_log", [])) + [log_entry],
            }

        corpus = state.get("corpus") or []
        if not corpus:
            return degrade("corpus unavailable for the review",
                           "⚠️ corpus unavailable — audit impossible")

        # Imported here, like AUDIT_SLOT above: synthesize must not be a load-time
        # dependency of this module. The judge answers in the digest's language.
        from trendsonar.nodes.synthesize import digest_language
        prompt = _build_audit_prompt(
            digest_md, corpus, context, digest_language(profile),
            instructions=state.get("synthesis_instructions", ""),
            grounding=state.get("grounding"), figures=state.get("figures"),
            settings=settings, coverage=state.get("checks_coverage"),
            summary_focus=reader.summary_focus(profile["reader"]),
            dossier=state.get("dossier_md", ""))

        try:
            # 4 values (API) or 5 (claude_cli: + non-blocking notes such as login expiry)
            content, tok_in, tok_out, searches, *extra = run_audit(SYSTEM_PROMPT, prompt, cfg)
        except Exception as e:
            return degrade(f"reviewer call impossible — {e}",
                           f"⚠️ reviewer unreachable ({e})")

        result = _parse_audit(content)
        if result is None:
            return degrade("reviewer response unusable (no readable rating)",
                           "⚠️ reviewer response unusable")

        notes = list(extra[0]) if extra else []
        for note in notes:
            print(f"[audit] ⚠️ {note}")
        cost = _cost_usd(tok_in, tok_out, cfg.get("pricing", {}) or {}, searches)
        model = cfg.get("model", DEFAULT_MODEL)

        # Persistence: this is what will let us say whether the local setup is improving.
        # A write failure must not deprive the email of its section.
        history = []
        try:
            history = load_history(db_path, profile_name)
            save_audit(db_path, state.get("run_date", ""), profile_name, model,
                       result, tok_in, tok_out, cost, backend)
        except Exception as e:
            print(f"[audit] ⚠️ ratings not saved: {e}")

        meta = {
            "model": model, "tokens_in": tok_in, "tokens_out": tok_out,
            "cost": cost, "duration_s": time.monotonic() - t0,
            "subscription": backend == "claude_cli",
            "notes": notes,
            "searches": searches,
            "average": (sum(history) / len(history)) if history else None,
            "n_history": len(history),
        }

        overall = result.get("overall")
        log_entry = {
            "node":       "audit",
            "icon":       "🔍",
            # Thousands separators become spaces on the numbers only: the note after the
            # cost has a comma of its own (the first version mangled it, 2026-11-27 run).
            "summary":    (f"{'not rated' if overall is None else f'{overall:.0f}/10'} · "
                          f"{model} · "
                          + f"{tok_in:,}→{tok_out:,} tokens · ${cost:.3f}".replace(",", " ")
                          + (" (API list price, billed to the Claude subscription)"
                             if backend == "claude_cli" else "")),
            "duration_s": time.monotonic() - t0,
        }
        output = {
            "digest_html": insert_section(_render_audit(result, meta, t),
                                          _render_audit_report(result, t)),
            "audit":       result,
            "run_log":     list(state.get("run_log", [])) + [log_entry],
        }
        if notes:
            # Into the errors list, which the email's run report displays: a warning that
            # stays in the systemd journal is a warning nobody reads.
            output["errors"] = list(state.get("errors", [])) + [f"audit: {n}" for n in notes]
        return output

    return audit


# Server-side web search tool. The type carries a version date: that is how Anthropic
# versions its tools, and an older variant remains usable if this one were withdrawn.
# Without this tool, the reviewer could not judge the corpus's representativeness — the
# only criterion that calls for a look outside the corpus.
WEB_SEARCH_TOOL = "web_search_20260209"

# Maximum number of round trips when the model pauses its generation to search the web
# (stop_reason "pause_turn"). Upper safety bound: without it, a badly terminated pause
# loop would run forever.
MAX_PAUSE_TURNS = 6

# Default reviewer model and output cap. Claude Opus 5.5 (2026-11 docs: $4 / $20 per million
# tokens) replaced claude-opus-5 on 2026-11-27. Its thinking cannot be turned off and is
# billed as output tokens, so the cap must leave room for thinking AND the verdict: the old
# 8,000 would cut the JSON off on a 60,000-token corpus. A cap that high requires streaming
# (the SDK refuses long non-streaming requests to avoid HTTP timeouts).
DEFAULT_MODEL = "claude-opus-5-5"
DEFAULT_MAX_TOKENS = 32_000


def _extract_text(blocks) -> str:
    """Concatenates the text blocks of a response, ignoring searches and reasoning."""
    return "\n".join(b.text for b in blocks if getattr(b, "type", None) == "text")


def _count_searches(response) -> int:
    """
    Number of billed web searches on this call.

    Read from `usage.server_tool_use`, which the SDK exposes, and not by counting content
    blocks: this counter is the one used for billing, hence the only one giving an exact
    cost. Absent on models or versions without server tools, hence the guards.
    """
    usage = getattr(response, "usage", None)
    server_tools = getattr(usage, "server_tool_use", None)
    return int(getattr(server_tools, "web_search_requests", 0) or 0)


def _run_audit_anthropic(system: str, prompt: str, cfg: dict):
    """
    Real call to the reviewer, with server-side web search.

    Returns (text, tokens_in, tokens_out, number_of_searches).
    Any exception bubbles up to the node, which degrades cleanly.

    Two points deserve attention:

    1. `pause_turn` — a long web search pauses the generation. The API must then be called
       again with what has already been produced, until a real end of turn is obtained.
       Not looping would leave a truncated response, hence a lost audit.
    2. Tokens accumulate over all the round trips. Counting only the last one would
       underestimate the real cost, yet this figure is used to decide whether the audit is
       worth its bill — it must be right.

    3. Stop reasons other than a normal end are turned into explicit errors: a safety
       refusal (`refusal`, with its category) or a cut-off answer (`max_tokens`) would
       otherwise surface as a vague "unusable response".

    The credential is never read here: the SDK resolves its source itself, in order —
    ANTHROPIC_API_KEY, then ANTHROPIC_AUTH_TOKEN, then the OAuth profile created by
    `ant auth login`. Both are billed to an Anthropic Console organization — API usage is
    never charged to a claude.ai plan (some plans include monthly API credits that can be
    linked to a Console organization). An unattended 7:00 run is better served by a key in
    .env: the `ant auth login` session expires after a few weeks. We let the SDK decide,
    and translate its refusal into an actionable message.
    """
    try:
        import anthropic
    except ImportError as e:
        raise RuntimeError(
            "anthropic SDK missing — install with `uv sync --extra audit`"
        ) from e

    client = anthropic.Anthropic(timeout=float(cfg.get("timeout_s", 300)))

    messages = [{"role": "user", "content": prompt}]
    tok_in = tok_out = searches = 0
    text_blocks = []

    for turn in range(MAX_PAUSE_TURNS):
        try:
            # Streaming, then the SDK's final-message helper: same response object as
            # messages.create, without the HTTP timeout risk of a long generation.
            with client.messages.stream(
                model=cfg.get("model", DEFAULT_MODEL),
                max_tokens=int(cfg.get("max_tokens", DEFAULT_MAX_TOKENS)),
                system=system,
                tools=[{
                    "type": WEB_SEARCH_TOOL,
                    "name": "web_search",
                    "max_uses": int(cfg.get("max_web_searches", 6)),
                }],
                # Explicit: on Claude Opus 5.5 the default effort is "medium", one level
                # below its predecessor. A trust review is intelligence-sensitive work.
                output_config={"effort": "high"},
                messages=messages,
            ) as stream:
                response = stream.get_final_message()
        except getattr(anthropic, "AuthenticationError", ()) as e:
            # The SDK found no usable credential. Both routes are equivalent for it; we
            # name both rather than letting people believe an API key is mandatory.
            raise RuntimeError(
                "no usable Anthropic credential — ANTHROPIC_API_KEY in .env "
                "(recommended for unattended runs), or `ant auth login`; both bill an "
                f"Anthropic Console organization ({e})"
            ) from e

        tok_in   += response.usage.input_tokens or 0
        tok_out  += response.usage.output_tokens or 0
        searches += _count_searches(response)
        text = _extract_text(response.content)
        if text:
            text_blocks.append(text)

        # A failed audit is not saved, so its cost would appear nowhere: it goes into the
        # error message, hence into the ⚠️ line of the run report.
        spent = (f"${_cost_usd(tok_in, tok_out, cfg.get('pricing', {}) or {}, searches):.3f} "
                 f"spent")
        if response.stop_reason == "refusal":
            # A safety classifier declined the request (HTTP 200). stop_details is filled
            # only for refusals; its category says which classifier, when known.
            details = getattr(response, "stop_details", None)
            category = getattr(details, "category", None) or "unspecified"
            raise RuntimeError(
                f"the reviewer declined the request (refusal, category: {category}; {spent})")
        if response.stop_reason == "max_tokens":
            # Thinking and verdict share the output cap: a cut-off answer has no JSON.
            raise RuntimeError(
                f"the reviewer's answer was cut off at max_tokens="
                f"{int(cfg.get('max_tokens', DEFAULT_MAX_TOKENS))} — raise audit.max_tokens "
                f"({spent})")
        if response.stop_reason != "pause_turn":
            break  # normal end of turn

        # Pause: we replay by supplying what the model has already produced.
        messages = messages + [{"role": "assistant", "content": response.content}]
    else:
        raise RuntimeError(
            f"the reviewer did not finish after {MAX_PAUSE_TURNS} pause resumptions"
        )

    return "\n".join(text_blocks), tok_in, tok_out, searches


# ═══════════════════════════════════════════════════════════════════════════════
# Reviewer through headless Claude Code (default backend)
# ═══════════════════════════════════════════════════════════════════════════════
#
# Why: the maintainer has a Claude subscription, and API usage is never billed to a claude.ai
# plan (2026-11-27). Claude Code, logged in with that subscription (/login), can run non-
# interactively (`claude -p`): the same model, paid for by the plan already in place.
#
# The call is isolated so that the reviewer sees only what we give it:
#   - run from an empty temporary directory: no project CLAUDE.md, no project .claude/
#     settings or hooks (the repo's pre-PR hook has nothing to do here);
#   - `--safe-mode`: CLAUDE.md, skills, plugins, hooks, MCP servers, custom agents do not
#     load, while authentication keeps working; `--setting-sources ""` and
#     `--strict-mcp-config` on top: no settings file, no MCP server;
#   - `--tools WebSearch` RESTRICTS the toolset to web search (no file access, no shell);
#     `--allowedTools WebSearch` pre-approves it, `--permission-mode dontAsk` denies anything
#     else that would prompt. Without web search the reviewer could not judge
#     representativeness;
#   - `--system-prompt`: our reviewer prompt REPLACES Claude Code's coding-agent prompt;
#   - `--no-session-persistence`: nothing is saved in ~/.claude for these runs.
# `--bare` would be the obvious isolation flag, but it accepts only ANTHROPIC_API_KEY and
# never reads the subscription login — the whole point of this backend.
#
# ANTHROPIC_API_KEY and ANTHROPIC_AUTH_TOKEN are REMOVED from the child's environment:
# main.py loads .env, and in -p mode Claude Code always uses a key when one is present
# (Claude Code authentication docs), silently switching the bill to the API.
#
# Terms (Claude Code legal-and-compliance page, read 2026-11-27): subscription OAuth is for
# "ordinary use of Claude Code" and does not prevent "an end user from signing in to the
# unmodified Claude Code binary with their own Claude subscription"; products or services
# for others must use an API key. One person's own digest on their own server is the former.
# If the digests ever go to third parties, switch this to backend "api".
#
# The subscription login EXPIRES and using it does not extend it (`claude auth status
# --text` > "Sign-in ends"). The JSON output carries `credential_expires_at`: under
# LOGIN_WARNING_DAYS days, a warning goes into the run report so the user runs /login in time
# instead of discovering a failed audit.
LOGIN_WARNING_DAYS = 10

CLAUDE_CLI_TOOLS = "WebSearch"


def _claude_cli_command(system: str, cfg: dict) -> list[str]:
    """Command line of the headless reviewer call. Pure function, tested as such."""
    return [
        cfg.get("claude_bin") or "claude", "-p",
        "--output-format", "json",
        "--model", cfg.get("model", DEFAULT_MODEL),
        "--effort", "high",
        "--system-prompt", system,
        "--safe-mode",
        "--tools", CLAUDE_CLI_TOOLS,
        "--allowedTools", CLAUDE_CLI_TOOLS,
        "--permission-mode", "dontAsk",
        "--setting-sources", "",
        "--strict-mcp-config",
        "--no-session-persistence",
        # One turn per web search plus the answer, with a margin: the bound that replaces
        # the API's `max_uses`, which Claude Code's WebSearch tool does not take.
        "--max-turns", str(int(cfg.get("max_web_searches", 6)) + 4),
    ]


def _claude_cli_env() -> dict:
    """Child environment without any API credential, so the subscription login is used."""
    env = dict(os.environ)
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        env.pop(var, None)
    return env


def _login_warning(expires_at: str | None, now=None) -> str:
    """
    Warning when the subscription login ends within LOGIN_WARNING_DAYS days, else "".
    Pure function (`now` injectable). An unreadable date gives no warning: say nothing
    rather than something wrong.
    """
    from datetime import datetime, timezone
    if not expires_at:
        return ""
    try:
        end = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
    except ValueError:
        return ""
    now = now or datetime.now(timezone.utc)
    days = (end - now).total_seconds() / 86_400
    if days > LOGIN_WARNING_DAYS:
        return ""
    return (f"the Claude subscription login used by the audit ends on {end.date().isoformat()} "
            f"({max(days, 0):.0f} day(s)) — run /login in Claude Code on the server")


def _parse_claude_cli_output(stdout: str, cfg: dict, returncode: int = 0):
    """
    Reads the JSON printed by `claude -p --output-format json`.
    Returns (text, tokens_in, tokens_out, searches, notes); raises an explicit error otherwise.
    `notes` lists non-blocking warnings for the run report (login about to expire).

    Input tokens are the sum of uncached, cache-written and cache-read tokens: Claude Code
    caches the prompt, and counting only `input_tokens` would show a 60,000-token corpus as
    a few dozen tokens. Searches: Claude Code may run WebSearch as a separate request, so
    both the main usage and the per-model breakdown are read, and the larger count is kept.
    """
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"claude -p output is not JSON: {stdout[:200]!r}") from e

    usage = data.get("usage") or {}
    tok_in = sum(int(usage.get(k) or 0) for k in
                 ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    tok_out = int(usage.get("output_tokens") or 0)
    searches = max(
        int((usage.get("server_tool_use") or {}).get("web_search_requests") or 0),
        sum(int(m.get("webSearchRequests") or 0) for m in (data.get("modelUsage") or {}).values()),
    )
    spent = f"${_cost_usd(tok_in, tok_out, cfg.get('pricing', {}) or {}, searches):.3f} at list price"

    # Exit code AND JSON: the docs say a failure inside the run is printed as the result on
    # stdout with a non-zero exit code; `is_error` alone is not documented as reliable.
    if returncode != 0 or data.get("is_error") or data.get("subtype") != "success":
        # Usage limit reached, authentication lost, max turns… Claude Code says which in
        # `result`; it goes into the ⚠️ line as is.
        raise RuntimeError(f"claude -p failed ({data.get('subtype')}): "
                           f"{str(data.get('result') or '')[:300]}")
    stop = data.get("stop_reason")
    if stop == "refusal":
        raise RuntimeError(f"the reviewer declined the request (refusal; {spent})")
    if stop == "max_tokens":
        raise RuntimeError(f"the reviewer's answer was cut off (max_tokens; {spent})")
    notes = [w for w in [_login_warning(data.get("credential_expires_at"))] if w]
    return str(data.get("result") or ""), tok_in, tok_out, searches, notes


def _run_audit_claude_cli(system: str, prompt: str, cfg: dict):
    """
    Reviewer call through headless Claude Code, on the Claude subscription.

    Returns (text, tokens_in, tokens_out, number_of_searches, notes): like
    _run_audit_anthropic, plus non-blocking warnings for the run report.
    Any failure raises; the node catches it and degrades with a ⚠️ line, as for the API.
    The prompt (~240,000 characters) goes through stdin, not the command line, which has a
    size limit.
    """
    command = _claude_cli_command(system, cfg)
    with tempfile.TemporaryDirectory(prefix="trendsonar-audit-") as cwd:
        try:
            done = subprocess.run(
                command, input=prompt, capture_output=True, text=True, cwd=cwd,
                env=_claude_cli_env(), timeout=float(cfg.get("timeout_s", 900)),
            )
        except FileNotFoundError as e:
            raise RuntimeError(
                f"`{command[0]}` not found — install Claude Code, or set audit.claude_bin "
                f"to its full path (systemd units have a minimal PATH)") from e
        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                f"claude -p did not answer within {cfg.get('timeout_s', 900)} s") from e
    if not done.stdout.strip():
        raise RuntimeError(f"claude -p exited with code {done.returncode} without output: "
                           f"{done.stderr.strip()[:300]}")
    return _parse_claude_cli_output(done.stdout, cfg, done.returncode)
