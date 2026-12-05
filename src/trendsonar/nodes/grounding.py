"""
Figures check — every figure the digest writes must appear in the cited article.

(v1 also counted the independent sources behind each trend claim here, with a vocabulary
of trend markers; v2 counts trends in Python before the writer (docs/v2-plan.md), so only
the figures check remains.)

The rule has been in the prompt since 2026-10-07 (local-ai had written "decision models
de 1 à 7 B" for an article announcing 27B and 9B). A prompt rule does not verify itself;
since the clean step keeps the full text, it can be counted. Deterministic, pure Python, no
LLM: the defect is counted, not interpreted. The month names and connectors below are data
matched against digests in several languages, French included.
"""

import re
from html import escape as html_escape

from trendsonar.chrome import CHROME_EN, html_text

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
