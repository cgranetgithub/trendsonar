"""
Node grounding — checks that trend claims are really supported.

See the doctrine at the top of CLAUDE.md: this project looks for major underlying trends,
not for news tracking. A trend claim must rest on several INDEPENDENT sources. Two posts
from the same blog are not two sources.

Why this node exists. On 2026-06-24, the local-ai digest wrote: "Multi-model orchestration,
illustrated by Sakana AI's Fugu system [8], points to a future where local performance will
no longer depend on a single massive model." One citation, one source, and the next
paragraph talked about "this trend". The reader only saw it by opening the article. Analysis
of the archive found 23 poorly supported claims out of 177, 11 of them without a single
citation.

Why this is Python and not an LLM. The defect is counted, not interpreted: a trend claim,
the article numbers it cites, the number of distinct sources behind it. No outside knowledge
is needed, everything is in the corpus. Same philosophy as the accounts and regulatory
nodes — deterministic, free, instant, and the result does not depend on a model's mood. An
LLM reviewer could judge other things, such as the gap between the scope of a claim and the
scope of its evidence, but not this one better than a count.

Language. The digest is written in the language chosen by the user (`digest.language`), so
the vocabulary patterns below (trend markers, disclaimers) exist in French AND in English.
Add a language here when a profile starts producing digests in it. The boxes' labels are
shown to the reader and come from the chrome catalog of the digest language
(trendsonar/chrome.py); the patterns are data matched against the digest, not chrome.
"""

import re
import time
from html import escape as html_escape

from trendsonar.chrome import CHROME_EN, chrome, html_text

# Vocabulary that turns an observation into a general claim. That slide is what must be
# supported: saying "Sakana AI published Fugu" commits to nothing, saying "this points to a
# future where…" commits to a reading of the whole industry.
# List calibrated on the 20 digests archived from June to September 2026.
# The patterns are matched against the DIGEST, so each one exists in French and in English
# (the digest language is the user's choice).
TREND_MARKERS = re.compile(
    # French
    r"tendance|convergen|pointe vers|de plus en plus|l'avenir|s'éloigne|"
    r"montre clairement|marque un tournant|se généralise|devient la norme|"
    r"l'industrie|le secteur|désormais la référence|"
    # Added on 2026-09-10: a digest can describe a trend without using the word.
    # That evening, a section traced a pattern over five weeks with eight sources while
    # writing "le même phénomène" — the check counted zero claims. Measured on the
    # archive: these patterns detect 8 more claims for 1 more alert, so they mostly catch
    # well-supported claims, without extra noise.
    r"sources? indépendantes?|le même phénomène|s'installe|se banalise|un même motif|"
    # Added on 2026-12-03: the letter now says why a subject is a trend in plain words and
    # never counts its sources ("since the autumn, several labs…"). Without these, a
    # single-citation section saying so went unflagged (review of the letter/dossier lot).
    r"plusieurs (?:laboratoires|labos|acteurs|éditeurs|entreprises|équipes|constructeurs)|"
    r"semaine après semaine|revien\w* (?:sans cesse|régulièrement|depuis)|"
    r"depuis (?:l'automne|l'été|le printemps|l'hiver|plusieurs semaines|des semaines)|"
    # (on the 62 archived digests these add no claim the older patterns missed: no noise)
    # English equivalents (same order as above). "convergen" already covers "convergence".
    r"trend|points? (?:to|towards?)|increasingly|the future|moves? away from|"
    r"clearly shows?|marks? a turning point|becoming widespread|becomes? the norm|"
    r"the industry|the sector|now the (?:reference|benchmark|standard)|"
    r"independent sources?|the same phenomenon|taking hold|becoming commonplace|"
    r"the same pattern|"
    r"several (?:labs|players|vendors|companies|teams|makers)|week after week|"
    r"(?:keeps?|kept) coming back|for weeks now|over the (?:past|last) (?:few )?weeks|"
    r"since the (?:autumn|fall|summer|spring|winter)",
    re.IGNORECASE,
)

# The digest is split by SECTION, that is from one Markdown heading to the next.
#
# The paragraph was the wrong unit, and it showed. Digests write a thesis at the opening of
# a section, without citation, then the detail paragraphs that carry the [N]. On
# 2026-09-07, the security digest opened with "This is the clearest convergence in the
# corpus, and it rests not on a single article but on at least five independent sources" —
# and the box answered "0 sources cited", while the section did cite five. The check
# contradicted a digest that was right.
#
# The section is the semantic unit of a claim: the thesis and its evidence live together
# there. Verified on the founding incident of 06-24 — its "To watch" section cites only two
# sources and is still flagged.
SECTION_SPLIT = re.compile(r"(?=^#{1,3} )", re.MULTILINE)

# Wordings by which the digest REFUSES to call something a trend.
# Flagging them would be absurd: it is exactly the behavior the doctrine asks for.
# On 2026-09-06, the box flagged "it's a personal hack, not a trend", and the security
# digest has a section "What I am not keeping". In both cases the model does the job, and
# the check blamed it for it.
# Like TREND_MARKERS, matched against the digest: French patterns, then English ones.
DISCLAIMERS = re.compile(
    # Quotation marks tolerated: « pas une « tendance » » escaped the pattern (digest of 2026-09-10)
    r"pas (?:une |de |encore une )?[«\"“]?\s*tendance|aucune tendance|n'est pas une convergence|"
    # « je ne peux pas qualifier ça de tendance » (local-ai, 2026-10-07)
    r"ne (?:peux|peut|peuvent) pas (?:\w+ ){0,2}qualifier|signal, pas|un incident unique|"
    r"ne (?:constitue|retiens|traite|présente|qualifie|réunit|atteint|dépasse)\w* pas|"
    r"pas (?:encore )?(?:assez|suffisamment) de sources|ne repose que sur|"
    r"trop (?:tôt|peu de sources)|une seule source|anecdote|hack personnel|"
    r"ne se dégage|rien de saillant|pas assez de sources|"
    # English equivalents. Straight and curly apostrophes both accepted ("isn't", "isn’t").
    r"(?:not|n['’]t) (?:a |an |yet a |really a |yet an )?[«\"“]?\s*trend|no (?:clear |real )?trend|"
    r"is not a convergence|isn['’]t a convergence|"
    r"(?:cannot|can['’]t|can not) (?:\w+ ){0,2}qualify|signal, not|a single incident|"
    r"(?:do|does)(?: not|n['’]t) (?:constitute|retain|qualify|meet|reach|exceed|amount)\w*|"
    r"(?:not|n['’]t) (?:yet )?(?:enough|sufficient) sources|rests? only on|"
    r"too (?:early|few sources)|only one source|a single source|anecdote|personal hack|"
    r"nothing (?:stands out|notable|salient)|what i(?: am|['’]m) not (?:keeping|retaining)|"
    r"what i (?:do not|don['’]t) (?:keep|retain)|does(?: not|n['’]t) emerge",
    re.IGNORECASE,
)


def _cited_sources(block: str, corpus: list) -> set[str]:
    """
    Distinct sources actually cited in a block of text.

    The [N] refer to the position in the corpus, as _format_articles numbers them
    (starting at 1). We go back to the source name, not the article number: that is the
    whole point. On 2026-06-11, the digest cited "[13] and [12] confirm that the future of
    local inference lies in automation" — two citations, a single blog.
    """
    sources = set()
    # [12] as well as [13, 24] or [13; 24]: five digests in the archive grouped their
    # citations, and the old pattern \[(\d+)\] read none of them — hence a red "1 source"
    # alert on a paragraph that cited five (security, 2026-09-18).
    for group in re.findall(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]", block):
        for n in re.split(r"\s*[,;]\s*", group):
            i = int(n) - 1
            if 0 <= i < len(corpus):
                if corpus[i].get("background"):
                    # a background page found for context (trendsonar/context.py): it
                    # explains a subject, it is never evidence that it is a trend
                    continue
                src = (corpus[i].get("source") or "").strip()
                if src:
                    sources.add(src)
    return sources


def _excerpt(block: str, limit: int = 180) -> str:
    """First sentence of the block containing the marker, so the alert is readable."""
    text = re.sub(r"\s+", " ", block).strip()
    for sentence in re.split(r"(?<=[.!?]) ", text):
        if TREND_MARKERS.search(sentence):
            return sentence[:limit] + ("…" if len(sentence) > limit else "")
    return text[:limit]


def check_grounding(digest_md: str, corpus: list, min_sources: int) -> list[dict]:
    """
    Returns one entry per insufficiently supported trend claim.

    Pure function: no network, no database, no LLM. Each entry carries the faulty excerpt,
    the number of sources found and which ones, so the defect can be checked at a glance
    without reopening the articles.
    """
    if not digest_md or not corpus:
        return []

    findings = []
    for block in SECTION_SPLIT.split(digest_md):
        if not block or not TREND_MARKERS.search(block):
            continue
        if DISCLAIMERS.search(block):
            # The digest warns itself: do not blame it for that.
            continue
        sources = _cited_sources(block, corpus)
        if len(sources) < min_sources:
            heading = block.split("\n", 1)[0]
            findings.append({
                # the section's heading, so the letter can mark it (mark_flagged_sections)
                "heading":  re.sub(r"^#{1,3} ", "", heading).strip()
                            if heading.startswith("#") else "",
                "excerpt":  _excerpt(block),
                "n_sources": len(sources),
                "sources":   sorted(sources),
            })
    return findings


def mark_flagged_sections(html: str, findings: list[dict], t: dict) -> str:
    """
    A small ⚠️ after the letter heading of each flagged section. Since 2026-12-03 the red box
    sits in the dossier under the letter (the maintainer: the letter is what he reads and
    may publish), so the letter itself must still say which section the box is about — a
    discreet note far down alone would repeat the founding incident. Only the first <h2>
    whose text matches is marked: the dossier repeats the headings as <h3>.
    """
    import html as html_mod
    for heading in {f["heading"] for f in findings if f.get("heading")}:
        plain = re.sub(r"[*_`]", "", heading).strip()
        for m in re.finditer(r"<h2>(.*?)</h2>", html):
            text = html_mod.unescape(re.sub(r"<[^>]+>", "", m.group(1))).strip()
            if text == plain:
                mark = (f" <span title='{html_mod.escape(t['gr_title'])}' "
                        f"style='font-size:0.7em'>⚠️</span>")
                html = html[:m.end(1)] + mark + html[m.end(1):]
                break
    return html


# ═══════════════════════════════════════════════════════════════════════════════
# Figures — every written figure must appear in the cited article
# ═══════════════════════════════════════════════════════════════════════════════
#
# The rule has been in the prompt since 2026-10-07 (local-ai had written "decision models
# de 1 à 7 B" for an article announcing 27B and 9B). A prompt rule does not verify itself;
# since the read node keeps the full text, it can be counted.
#
# Principle: for each digest line that cites articles, every written number must be found
# in the text of at least one of the cited articles. Deliberate asymmetry: on the digest
# side only clean numbers are extracted (no version, date, identifier), on the article side
# any notation is accepted. And if one of the cited articles was not read in full, the line
# is not checked: its summary does not say everything, and when in doubt we stay silent.

# Standalone number in the digest: neither glued to a letter, nor caught in a date (12/10),
# an identifier (CVE-2026-1234), a version (v0.40.1) or a time (07:00).
DIGEST_NUMBER = re.compile(
    r"(?<![\w/:.,\-–#°])"   # "#107" (newsletter number), "n°3": identifiers
    r"(\d{1,3}(?:[   ]\d{3})+|\d+(?:[.,]\d+)?)"
    r"(?![\w/:\-–]|[.,]\d)"
)
# Article side: anything that looks like a number, including glued ones ("2.3bn", "qwen3.8")
# Dates written in words: "le 14 octobre", "entre le 13 et le 14 octobre",
# "du 24 août au 9 octobre", "Oct. 14", "14 and 15 October". Removed before extraction: the
# digest reads them from the corpus publication dates, not from the article text. False
# positive of the first real trial (a business-watch digest, 2026-10-15).
# The month names and the connectors (et|au|à) are DATA matched against the digest text:
# French and English, hence kept as is (English connectors "and|to" added next to them).
_MONTHS = (r"(?:janv|févr|fevr|mars|avr|mai|juin|juil|août|aout|sept|oct|nov|déc|dec|"
           r"jan|feb|mar|apr|may|jun|jul|aug|sep)[a-zéû]*\.?")
DATE_IN_WORDS = re.compile(
    rf"\b\d{{1,2}}(?:er)?(?:\s*(?:,|et|au|à|and|to|-|–)\s*(?:le\s+)?\d{{1,2}}(?:er)?)*\s+{_MONTHS}"
    rf"|\b{_MONTHS}\s+\d{{1,2}}\b"
    # "(19 et 23/11)", "3, 5 et 9/10", "3, 5 and 9/10": only the last date carries the month
    # in digits, the previous ones were taken for numbers (local-ai false positive, 2026-11-26)
    rf"|\b\d{{1,2}}(?:\s*(?:,|et|au|à|and|to|-|–)\s*\d{{1,2}})+/\d{{1,2}}\b",
    re.IGNORECASE,
)
ARTICLE_NUMBER = re.compile(r"\d+(?:[.,   ]\d+)*")
CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def _values(raw: str) -> set[float]:
    """
    Possible values of a written number. "1,5" is 1.5; "1 500" is 1500; "1,500" is
    ambiguous (1500 in English, 1.5 in French): both are kept.
    """
    raw = raw.strip()
    compact = re.sub(r"[   ]", "", raw)
    values = set()
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", compact):
        values.add(float(re.sub(r"[.,]", "", compact)))        # thousands separator
    if re.fullmatch(r"\d+(?:[.,]\d+)?", compact):
        values.add(float(compact.replace(",", ".")))           # decimal separator
    elif re.fullmatch(r"\d+", re.sub(r"[.,]", "", compact)):
        values.add(float(re.sub(r"[.,]", "", compact)))
    return values


def _article_values(text: str) -> set[float]:
    """All the numeric values of an article text, under all their readings."""
    values = set()
    for m in ARTICLE_NUMBER.finditer(text or ""):
        chunk = m.group(0)
        values |= _values(chunk)
        # "2026 et 40" could have been read as a single number "2026 40": each piece
        # also counts on its own
        for part in re.split(r"[   ]", chunk):
            if part:
                values |= _values(part)
    return values


def _checkable(raw: str) -> bool:
    """
    Does a digest number deserve to be checked? Years and small integers are discarded:
    "2026", "three sources", "5 articles" talk about the digest itself or the calendar, and
    their presence in the article would prove nothing.
    """
    vals = _values(raw)
    if not vals:
        return False
    if re.fullmatch(r"\d+", raw):
        n = int(raw)
        if n < 10 or 1990 <= n <= 2040:
            return False
    return True


ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
SHORT_YEAR_RANGE = re.compile(r"\b\d{4}[-–/]\d{2}\b")          # "FY2025-26", "2025/26"
RANGE_DASH = re.compile(r"(?<![\w.])(\d+(?:[.,]\d+)?)\s*[-–]\s*(?=\d)")


def figures_not_in(text: str, source: str) -> list[str]:
    """
    The checkable numbers of `text` (same rules as the digest check: no dates, years or
    small integers) that cannot be found in `source`, under any of its writings. Used on the
    per-article summaries of the trend digest (2026-12-03): a figure the summariser wrote
    that the article does not contain was invented, rounded or computed.
    Pure function.

    What it does NOT catch: figures that all exist in the article but were merged across
    subjects ("78-122 tok/s for the 27B models" when 78 and 122 are two models' own
    measurements). Only the summary prompt guards against that. Known false positives
    (cost: one more summary call): numbers written in words in the article ("twelve"),
    scaled units ("1.5 million" for "1,500,000"), a model version only present as a slug
    ("opus-4-5").
    """
    known = _article_values(source)
    cleaned = DATE_IN_WORDS.sub(" ", SHORT_YEAR_RANGE.sub(" ", ISO_DATE.sub(" ", text or "")))
    # Unlike the digest check, both ends of a range are checked: DIGEST_NUMBER skips "78-"
    # and "-122", so a range end the article does not hold would pass unseen
    cleaned = RANGE_DASH.sub(r"\1 to ", cleaned)
    numbers = [m.group(1) for m in DIGEST_NUMBER.finditer(cleaned) if _checkable(m.group(1))]

    def found(raw: str) -> bool:
        if _values(raw) & known:
            return True
        # "Ollama 0.12" for "v0.12.3": the article side reads "0.12.3" as 123
        return bool(re.fullmatch(r"\d+\.\d+", raw)
                    and re.search(rf"(?<![\d.]){re.escape(raw)}\.\d", source or ""))

    return list(dict.fromkeys(raw for raw in numbers if not found(raw)))


def check_figures(digest_md: str, corpus: list,
                  prompt_context: str = "") -> tuple[list[dict], int]:
    """
    Returns (one entry per passage with a figure that cannot be found in the cited
    articles, number of figure-bearing passages actually checked). Pure function.

    `prompt_context`: what the synthesis prompt gave the model outside the articles
    (profile instructions, machine inventory). Its figures are accepted everywhere: the
    model got them from us, not from the article. Without this, every local-ai digest
    flagged "3090", "24" or "27" — the card, its memory, the installed model — as not found
    in the cited article, and the box contradicted a correct digest.
    """
    if not digest_md or not corpus:
        return [], 0
    from_prompt = _article_values(prompt_context)
    findings = []
    n_checked = 0
    for line in digest_md.splitlines():
        groups = CITATION.findall(line)
        if not groups or line.lstrip().startswith("#"):
            continue
        cited = []
        for g in groups:
            for n in re.split(r"\s*[,;]\s*", g):
                i = int(n) - 1
                if 0 <= i < len(corpus):
                    cited.append(i)
        if not cited:
            continue
        # A cited article not read in full: we do not know what it contains, stay silent
        if any(not corpus[i].get("full_text") for i in cited):
            continue
        known = set()
        for i in cited:
            a = corpus[i]
            known |= _article_values(" ".join(
                [a.get("title") or "", a.get("summary") or "", a.get("full_text") or ""]))
        text = DATE_IN_WORDS.sub(" ", CITATION.sub(" ", line))
        numbers = [m.group(1) for m in DIGEST_NUMBER.finditer(text) if _checkable(m.group(1))]
        if numbers:
            n_checked += 1
        missing = [raw for raw in numbers if not (_values(raw) & (known | from_prompt))]
        if missing:
            findings.append({
                "excerpt":  _clip(text),
                "figures": list(dict.fromkeys(missing)),
                "cited":    sorted({i + 1 for i in cited}),
            })
    return findings, n_checked


def _clip(text: str, limit: int = 220) -> str:
    cleaned = re.sub(r"\s+", " ", re.sub(r"[*_`]", "", text)).strip(" -")
    return cleaned[:limit] + ("…" if len(cleaned) > limit else "")


def render_figures(findings: list, t: dict | None = None) -> str:
    """
    Box of figures not found. Orange and not red: a missing figure can be a unit
    conversion ("1.2 billion" for "1,200 million"); it must be looked at, not necessarily
    thrown out. Empty string if everything is found.
    `t`: the chrome catalog of the digest language (trendsonar/chrome.py), English by default.
    """
    if not findings:
        return ""
    t = t or CHROME_EN
    orange = "#b9770e"
    items = "".join(
        f"<li style='margin:8px 0'><span style='color:#333'>« {html_escape(f["excerpt"])} »</span><br>"
        f"<span style='color:{orange};font-size:0.85em'>"
        + html_text(t, "fig_not_found",
                    figures=", ".join(html_escape(c) for c in f["figures"]),
                    cited=", ".join(f"[{n}]" for n in f["cited"]))
        + "</span></li>"
        for f in findings
    )
    return (
        f"<div style='margin:24px 0;border:1px solid {orange};border-left:4px solid {orange};"
        f"background:#fdf8ef;padding:14px 18px'>"
        f"<h3 style='color:{orange};font-size:0.9em;font-weight:600;margin:0 0 10px;"
        f"letter-spacing:0.03em'>{html_text(t, 'fig_title')}</h3>"
        f"<p style='margin:0 0 8px;color:#444;font-size:0.9em'>"
        f"{html_text(t, 'fig_intro', n=len(findings))}</p>"
        f"<ul style='margin:0;padding-left:20px;font-size:0.9em'>{items}</ul>"
        f"<p style='margin:10px 0 0;color:#888;font-size:0.78em'>"
        f"{html_text(t, 'fig_note')}</p>"
        f"</div>"
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Rendering — the alert must be impossible to miss
# ═══════════════════════════════════════════════════════════════════════════════

def render_grounding(findings: list, min_sources: int, n_trends: int,
                     t: dict | None = None) -> str:
    """
    Renders the alert box. Pure function.

    Placed high in the email and in red, deliberately. The founding incident was only
    discovered by opening the cited article: a discreet note at the bottom of the page
    would have changed nothing. What is doubtful must jump out before being believed.

    Empty string if everything is supported — silence is the normal and desirable behavior.
    `t`: the chrome catalog of the digest language (trendsonar/chrome.py), English by default.
    """
    if not findings:
        return ""
    t = t or CHROME_EN

    red = "#c0392b"
    items = []
    for f in findings:
        # Both come from the LLM's digest and the feeds (untrusted): escaped like the
        # figures box. Found by the phase 4 review — this box inserted them raw.
        srcs = (", ".join(html_escape(s, quote=False) for s in f["sources"]) if f["sources"]
                else html_text(t, "gr_no_source"))
        items.append(
            f"<li style='margin:8px 0'>"
            f"<span style='color:#333'>« {html_escape(f["excerpt"], quote=False)} »</span><br>"
            f"<span style='color:{red};font-size:0.85em'>"
            + html_text(t, "gr_count", n=f["n_sources"], required=min_sources, sources=srcs)
            + "</span></li>"
        )

    intro = (html_text(t, "gr_intro_of", n=len(findings), total=n_trends) if n_trends
             else html_text(t, "gr_intro", n=len(findings)))
    all_flagged = (f" <strong>{html_text(t, 'gr_all_flagged')}</strong>"
                   if n_trends and len(findings) >= n_trends else "")

    return (
        f"<div style='margin:24px 0;border:1px solid {red};border-left:4px solid {red};"
        f"background:#fdf3f2;padding:14px 18px'>"
        f"<h3 style='color:{red};font-size:0.9em;font-weight:600;margin:0 0 10px;"
        f"letter-spacing:0.03em'>{html_text(t, 'gr_title')}</h3>"
        f"<p style='margin:0 0 8px;color:#444;font-size:0.9em'>"
        f"{intro}{all_flagged} {html_text(t, 'gr_check')}</p>"
        f"<ul style='margin:0;padding-left:20px;font-size:0.9em'>{''.join(items)}</ul>"
        f"<p style='margin:10px 0 0;color:#888;font-size:0.78em'>"
        f"{html_text(t, 'gr_note')}</p>"
        f"</div>"
    )


def count_trend_claims(digest_md: str) -> int:
    """
    Number of sections carrying a trend claim, supported or not.
    Sections that explicitly refuse to call something a trend do not count: they claim
    nothing.
    """
    if not digest_md:
        return 0
    return sum(1 for b in SECTION_SPLIT.split(digest_md)
               if b and TREND_MARKERS.search(b) and not DISCLAIMERS.search(b))


# ═══════════════════════════════════════════════════════════════════════════════
# The node
# ═══════════════════════════════════════════════════════════════════════════════

def make_grounding_node(profile: dict):
    """
    Creates the verification node. Always active: it is free, local and instant.

    It never rewrites the digest. Programmatically removing a sentence produced by an LLM
    would damage the prose around it; we flag, we do not censor. The real fix is upstream,
    in the prompt.
    """
    settings = profile["settings"]
    min_sources = settings["pipeline"].get("min_sources_per_trend", 3)

    def grounding(state: dict) -> dict:
        t0 = time.monotonic()
        from trendsonar.nodes.synthesize import AUDIT_SLOT, DOSSIER_SLOT

        digest_md = state.get("digest_md", "")
        corpus    = state.get("corpus") or []
        html      = state.get("digest_html", "")

        if not digest_md.strip() or not corpus:
            # No digest written: nothing to check, and that is not an anomaly.
            return {"run_log": list(state.get("run_log", [])) + [{
                "node": "grounding", "icon": "🔎",
                "summary": "no digest to check",
                "duration_s": time.monotonic() - t0,
            }]}

        # Without section headings, the whole digest forms a single block: a disclaimer
        # placed anywhere then switches the check off for the entire text. Lived on
        # 2026-09-10, when a prompt tweak made the model produce bold lines instead of
        # headings — the check counted zero claims on a digest that traced a pattern over
        # five weeks with eight sources. Silent failure.
        no_headings = not re.search(r"^#{1,3} ", digest_md, re.MULTILINE)

        try:
            findings = check_grounding(digest_md, corpus, min_sources)
            n_trends = count_trend_claims(digest_md)
            figures, n_figures = check_figures(digest_md, corpus,
                                               state.get("prompt_context", ""))
        except Exception as e:
            # A regex that blows up must not cost the digest.
            print(f"[grounding] ⚠️ verification impossible: {e}")
            return {
                "errors": list(state.get("errors", [])) + [f"grounding: {e}"],
                "run_log": list(state.get("run_log", [])) + [{
                    "node": "grounding", "icon": "⚠️",
                    "summary": f"verification impossible ({e})",
                    "duration_s": time.monotonic() - t0,
                }],
            }

        # The box is inserted into the reserved slot, keeping the marker for the following
        # nodes. `send` always cleans it up at the end.
        # Labels in the digest language (trendsonar/chrome.py); never raises
        t = chrome(profile)
        section = (render_grounding(findings, min_sources, n_trends, t)
                   + render_figures(figures, t))
        if section:
            # In the dossier under the letter since 2026-12-03 (the maintainer: the letter is
            # what he may publish; the checks go with the writer's justification). A digest
            # rendered without a dossier keeps the old place, right under the text.
            slot = DOSSIER_SLOT if DOSSIER_SLOT in html else AUDIT_SLOT
            html = html.replace(slot, section + slot)
            if slot == DOSSIER_SLOT:
                html = mark_flagged_sections(html, findings, t)

        status = "all supported" if not findings else f"{len(findings)} poorly supported"
        # How many citing lines could be checked: without this figure, "0 figures not
        # found" would not say whether the check really covered anything.
        status += (f" · figures: {len(figures)}/{n_figures} figure-bearing passage(s) "
                   f"not found in the cited article" if figures
                   else f" · figures: {n_figures} figure-bearing passage(s) checked, all found")
        errors = list(state.get("errors", []))
        if no_headings:
            msg = ("grounding: digest without section headings — the check covers the "
                   "whole text and loses its precision")
            print(f"[grounding] ⚠️ {msg}")
            errors.append(msg)
            status += " · no section headings"

        return {
            "digest_html": html,
            "grounding":   findings,
            "figures":     figures,
            # What the checks actually covered: "nothing flagged" means little when no
            # figure could be checked or the digest had no headings. Read by the audit.
            "checks_coverage": {"trend_claims": n_trends, "figures_checked": n_figures,
                                "no_headings": no_headings},
            "errors":      errors,
            "run_log": list(state.get("run_log", [])) + [{
                "node": "grounding",
                "icon": "🔎" if not (findings or figures or no_headings) else "⚠️",
                "summary": (f"{n_trends} trend claim(s) · {status} "
                            f"(threshold {min_sources} independent sources)"),
                "duration_s": time.monotonic() - t0,
            }],
        }

    return grounding
