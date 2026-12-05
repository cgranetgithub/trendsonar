"""
What every digest shares, whatever writes it: the digest language, the machine inventory
the writer reads, and the Markdown-to-HTML rendering of the email (also used by the alert
emails of main.py and by report.py).

v1 also held here the digest memory, the article formatting and the archive helpers; they
went with the v1 writer (docs/v2-plan.md). The module keeps its name because its helpers
are imported across the package.
"""

import html
import re

import httpx

from trendsonar.chrome import CHROME_EN, display_date, html_text
from trendsonar.llm import backend as llm_backend, model_name as llm_model_name


# Context window for the synthesis.
# VRAM budget: 24,564 MB total − 15,000 MB model − 500 MB overhead = ~9,000 MB available.
# 32K KV cache = 32,768 × 144 KB = 4,608 MB → fits in VRAM → fast generation (~30 tok/s).
# 131K KV cache = 131,072 × 144 KB = 18,432 MB → spills into RAM → 4 tok/s (measured).
# The synthesis uses ~10K tokens at most (30 articles + thinking): 32K is plenty.
NUM_CTX_SYNTHESIZE = 32_768  # default of settings.yaml > ollama.num_ctx_synthesize


# ── Digest language ───────────────────────────────────────────────────────────

# Language codes accepted in `digest.language`, mapped to the name given to the model.
# A name works better than an ISO code in a prompt: "Write in French" is unambiguous.
LANGUAGE_NAMES = {
    "fr": "French", "en": "English", "de": "German", "es": "Spanish", "it": "Italian",
    "pt": "Portuguese", "nl": "Dutch",
}


def digest_language(profile: dict) -> str:
    """
    Language the digest is written in, as a name for the prompt ("French").

    Read from the profile's profile.yaml (`language:`) first, then from settings.yaml
    (`digest.language`), English by default. An unknown code is passed through as written,
    so `language: Catalan` works without touching this table.
    """
    code = (profile.get("language")
            or (profile.get("settings", {}).get("digest") or {}).get("language")
            or "en")
    return LANGUAGE_NAMES.get(str(code).lower(), str(code))


# ── Token & hardware stats ───────────────────────────────────────────────────

def _local_inventory(settings: dict) -> str:
    """
    Describe what REALLY runs on the machine: the models installed in Ollama, and those the
    pipeline uses. Factual block injected into the synthesis prompt.

    Why. Without this information, the model guesses — and guesses wrong. On 2026-09-10,
    the local-ai digest wrote "if you run qwen3.6:27b or Gemma 4:22b with a 32K context"
    when the synthesis had moved to qwen3.8:27b four days earlier, on this machine, and
    that was the model writing the sentence. Advice addressed to an imaginary setup is
    worthless.

    Deterministic and LLM-free: we read Ollama's local API and the configuration. If it is
    unavailable, we return an empty string rather than an invented list.
    """
    cfg = settings.get("ollama", {})
    try:
        with httpx.Client(timeout=5) as client:
            resp = client.get(f"{cfg.get('base_url', '')}/api/tags")
            resp.raise_for_status()
            installed = sorted(m["name"] for m in resp.json().get("models", []))
    except Exception as e:
        # Loud rather than silent: an empty inventory makes the model guess, and a broad
        # except swallows a network failure as readily as a typo. This function was born
        # precisely from a silent NameError on a missing import.
        print(f"[synthesize] ⚠️ local inventory unavailable: {e}")
        return ""

    if not installed:
        print("[synthesize] ⚠️ Ollama reports no installed model")
        return ""

    synth = cfg.get("model_synthesize", "?")
    filt  = cfg.get("model_filter", "?")
    others = [m for m in installed if m not in (synth, filt)]

    # For the example, we cite the model most EASILY CONFUSED with the one in service, not
    # the first of the alphabetical list: an embedding model would not be a credible
    # mix-up, whereas the previous version of the same model is — which is exactly the
    # error made on 2026-09-10 ("your qwen3.6:27b" instead of qwen3.8:27b).
    def _proximity(m: str) -> int:
        common = 0
        for a, b in zip(m, synth):
            if a != b:
                break
            common += 1
        return common

    example = max(others, key=_proximity) if others else ""

    # With the claude_code backend (llm.py) the reader's machine is unchanged — the inventory
    # still describes it — but the digest is written by another model. Saying "it is the one
    # writing this digest" would then be false, and Claude would call itself "your model".
    writer = llm_model_name(settings, "synthesize")
    if llm_backend(settings) != "ollama":
        return (
            "Actual setup of the reader's machine (verified facts, never to be contradicted "
            "or assumed):\n"
            f"- The reader's local analysis and writing model: {synth}\n"
            f"- The reader's local filtering model: {filt}\n"
            + (f"- Also installed but NOT used by the pipeline: {', '.join(others)}\n"
               if others else "")
            + f"- THIS digest is written by {writer} (a cloud model, for comparison), not by "
              f"the reader's local setup. When you say \"your model\", it means {synth}.\n"
        )

    return (
        "Actual setup of the machine (verified facts, never to be contradicted or assumed):\n"
        f"- THE model the reader uses for analysis and writing: {synth}\n"
        f"  It is the one writing this digest. When you say \"your model\", it is this one.\n"
        f"- Article filtering model: {filt}\n"
        f"- Also installed but NOT used by the pipeline: {', '.join(others)}\n"
        f"  Never present them as the reader's setup. Writing \"your {example}\"\n"
        f"  would be wrong: their analysis model is {synth}.\n"
        if others else
        "Actual setup of the machine (verified facts):\n"
        f"- THE analysis and writing model: {synth}\n"
        f"- Filtering model: {filt}\n"
    )


def _render_html(digest_md: str, run_date: str, article_count: int, profile_name: str,
                 lang: str = "en", display_name: str | None = None,
                 t: dict | None = None, model: str | None = None) -> str:
    """
    Wrap the Markdown digest, converted to HTML, in a complete email template.
    The styles are inline-compatible with Gmail (no external <style>).
    `display_name` comes from the profile's profile.yaml; without it, the folder name.
    `lang` is the digest language code (`<html lang>`, the header date); `t` the chrome
    catalog of that language (trendsonar/chrome.py), English by default.
    """
    t = t or CHROME_EN
    title = html_text(t, "watch_title",
                      name=html.escape(display_name or _display_name(profile_name)))
    shown_date = html.escape(display_date(run_date, lang))
    analyzed = html_text(t, "articles_analyzed", n=article_count)
    # the model that wrote the digest (it was "Ollama" even under the Claude backend)
    footer = (html_text(t, "footer", profile=html.escape(profile_name),
                        model=html.escape(model)) if model
              else html_text(t, "footer_plain", profile=html.escape(profile_name)))
    return f"""<!DOCTYPE html>
<html lang="{html.escape(lang)}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} — {shown_date}</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
      max-width: 680px; margin: 40px auto; padding: 0 20px;
      color: #1a1a2e; line-height: 1.7; background: #fafafa;
    }}
    .header {{ background: #16213e; padding: 24px 28px; border-radius: 8px; margin-bottom: 32px; }}
    .header h1 {{ margin: 0; font-size: 1.4em; color: #e94560; }}
    .header .meta {{ color: #a8a8c0; font-size: 0.85em; margin-top: 6px; }}
    h2 {{ color: #16213e; border-left: 3px solid #e94560; padding-left: 12px; margin-top: 32px; }}
    p {{ margin: 10px 0; }}
    a {{ color: #0f3460; text-decoration: none; border-bottom: 1px solid #0f346040; }}
    a:hover {{ border-bottom-color: #0f3460; }}
    .footer {{ margin-top: 48px; padding-top: 16px; border-top: 1px solid #ddd; color: #999; font-size: 0.8em; }}
  </style>
</head>
<body>
  <div class="header">
    <h1>{title}</h1>
    <div class="meta">{shown_date} · {analyzed}</div>
  </div>
  {_md_to_html(digest_md)}
  <div class="footer">{footer}</div>
</body>
</html>"""


def _display_name(profile_name: str) -> str:
    """
    Fallback header name when the profile declares no `display_name` (profile.yaml).
    `.title()` alone produced "General-Ai"; hyphens become spaces first.
    """
    return profile_name.replace("-", " ").replace("_", " ").title()


# Markdown list line: "- x", "* x" or "1. x" (indentation tolerated)
_LIST_ITEM = re.compile(r"^\s*(?:[-*]|\d+\.)\s+(.*)$")


def _md_to_html(text: str) -> str:
    """
    Convert the Markdown produced by the LLM into email-compatible HTML.

    The text is ESCAPED first: it comes from an LLM fed with RSS titles and summaries, and a
    booby-trapped title ("</a><a href=…>") would otherwise have become active HTML in the
    email (review of 2026-10-07). The digest has never contained intended HTML: checked
    against the whole Markdown archive.

    Order matters: tables must be parsed BEFORE the blocks, otherwise lines with | are
    wrapped in <p> and the table is broken.
    """
    text = html.escape(text, quote=False)
    text = _parse_tables(text)        # Markdown tables → <table> with inline styles
    text = re.sub(r"^### (.+)$", r"<h3>\1</h3>", text, flags=re.MULTILINE)
    text = re.sub(r"^## (.+)$", r"<h2>\1</h2>", text, flags=re.MULTILINE)
    text = re.sub(r"^# (.+)$", r"<h1>\1</h1>", text, flags=re.MULTILINE)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    # Italics: a star glued to the word, so as not to mistake a "* x" bullet for an <em>
    text = re.sub(r"(?<![\w*])\*(?=\S)(.+?)(?<=\S)\*(?![\w*])", r"<em>\1</em>", text)
    # Turn URLs in parentheses into clickable links, truncated to 60 chars
    text = re.sub(
        r"\((https?://[^)\s\"]+)\)",
        lambda m: f'(<a href="{m.group(1)}">{m.group(1)[:60]}…</a>)',
        text,
    )
    return _blocks_to_html(text)


def _blocks_to_html(text: str) -> str:
    """
    Group the lines into HTML blocks: headings and tables on their own, lists as <ul>/<ol>,
    the rest as paragraphs (separated by a blank line).

    Before 2026-10-07, each block became a <p>: the "-" lists of 32 digests out of 40 were
    displayed as "<p>- … - … </p>", a single paragraph bristling with dashes.
    """
    out, para, items, ordered = [], [], [], False

    def flush_para():
        if para:
            out.append(f"<p>{' '.join(para)}</p>")
            para.clear()

    def flush_list():
        if items:
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f"<li>{i}</li>" for i in items) + f"</{tag}>")
            items.clear()

    for line in text.split("\n"):
        stripped = line.strip()
        item = _LIST_ITEM.match(line)
        if not stripped:
            flush_para()
            flush_list()
        elif stripped.startswith(("<h1>", "<h2>", "<h3>", "<table")):
            flush_para()
            flush_list()
            out.append(stripped)
        elif item:
            flush_para()
            if not items:
                ordered = stripped[0].isdigit()
            items.append(item.group(1).strip())
        elif items:
            # Continuation line of a list item (line break from the LLM)
            items[-1] += " " + stripped
        else:
            para.append(stripped)
    flush_para()
    flush_list()
    return "\n".join(out)


def _parse_tables(text: str) -> str:
    """
    Detect and convert Markdown tables into HTML <table> with inline styles.
    Gmail ignores <style> blocks, so all styles are inline on each cell.
    Detection: a line with | followed by a separator line (|---|---|).
    """
    lines = text.split("\n")
    result = []
    i = 0
    while i < len(lines):
        # Detect the start of a table: line with | + next line = separator
        if (
            "|" in lines[i]
            and i + 1 < len(lines)
            and re.match(r"^\s*\|?[\s\-:|]+\|", lines[i + 1])
        ):
            # Collect all the lines of the table (header + separator already detected + data)
            table_lines = [lines[i]]
            i += 1  # skip the separator (|---|---|)
            i += 1
            while i < len(lines) and "|" in lines[i]:
                table_lines.append(lines[i])
                i += 1

            # Inline styles for Gmail
            ts = "border-collapse:collapse;width:100%;margin:16px 0;font-size:0.9em;"
            th_s = "background:#16213e;color:#fff;padding:8px 12px;text-align:left;border:1px solid #ddd;"
            td_s = "padding:8px 12px;border:1px solid #ddd;vertical-align:top;"
            td_alt = "padding:8px 12px;border:1px solid #ddd;vertical-align:top;background:#f5f5f8;"

            rows = []
            for j, line in enumerate(table_lines):
                cells = [c.strip() for c in line.strip().strip("|").split("|")]
                if j == 0:
                    # First line = headers
                    ths = "".join(f'<th style="{th_s}">{c}</th>' for c in cells)
                    rows.append(f"<thead><tr>{ths}</tr></thead><tbody>")
                else:
                    # Alternating lines for readability (zebra striping)
                    style = td_alt if j % 2 == 0 else td_s
                    tds = "".join(f'<td style="{style}">{c}</td>' for c in cells)
                    rows.append(f"<tr>{tds}</tr>")
            rows.append("</tbody>")
            result.append(f'<table style="{ts}">' + "".join(rows) + "</table>")
        else:
            result.append(lines[i])
            i += 1
    return "\n".join(result)


def _render_run_log(run_log: list, errors: list, t: dict | None = None) -> str:
    """
    Generate the HTML section of the execution log at the end of the email.
    Shows each node with its summary and duration.
    Inline styles for Gmail compatibility.

    Language: the title, column headers, "Total" and "Errors" come from the chrome catalog
    `t` (the digest language, English by default). The node summaries and error messages
    stay in English on purpose: they are technical diagnostics each node builds from
    dynamic pieces, read by whoever maintains the pipeline (trendsonar/chrome.py).
    """
    if not run_log:
        return ""
    t = t or CHROME_EN

    ts   = "border-collapse:collapse;width:100%;margin:8px 0;font-size:0.82em;"
    th_s = "background:#2a2a4e;color:#aaa;padding:6px 10px;text-align:left;border:1px solid #3a3a5e;font-weight:normal;"
    td_s = "padding:6px 10px;border:1px solid #e8e8f0;vertical-align:top;color:#444;"
    td_d = "padding:6px 10px;border:1px solid #e8e8f0;text-align:right;color:#888;white-space:nowrap;"

    rows = []
    total_s = 0.0
    for entry in run_log:
        dur = entry.get("duration_s", 0)
        total_s += dur
        dur_str = f"{dur:.0f}s" if dur >= 1 else f"{dur*1000:.0f}ms"
        rows.append(
            f"<tr>"
            f"<td style='{td_s}'>{entry.get('icon','')} {html.escape(str(entry.get('node','')))}</td>"
            f"<td style='{td_s}'>{html.escape(str(entry.get('summary','')))}</td>"
            f"<td style='{td_d}'>{dur_str}</td>"
            f"</tr>"
        )

    # Total line
    total_str = f"{total_s/60:.1f}min" if total_s >= 60 else f"{total_s:.0f}s"
    rows.append(
        f"<tr style='border-top:2px solid #ccc'>"
        f"<td style='{td_s}font-weight:600' colspan='2'>{html_text(t, 'log_total')}</td>"
        f"<td style='{td_d}font-weight:600'>{total_str}</td>"
        f"</tr>"
    )

    # Errors, if any
    errors_html = ""
    if errors:
        # Error messages may contain an excerpt of a remote page: escaped
        errs = "".join(f"<li style='color:#c0392b'>{html.escape(str(e))}</li>" for e in errors)
        errors_html = (f"<p style='margin:6px 0 0'><strong>{html_text(t, 'log_errors')}"
                       f"</strong><ul>{errs}</ul></p>")

    header = (
        f"<thead><tr>"
        f"<th style='{th_s}'>{html_text(t, 'log_node')}</th>"
        f"<th style='{th_s}'>{html_text(t, 'log_summary')}</th>"
        f"<th style='{th_s}text-align:right'>{html_text(t, 'log_duration')}</th>"
        f"</tr></thead>"
    )

    return (
        f"<div style='margin-top:40px;border-top:1px solid #ddd;padding-top:16px'>"
        f"<h3 style='color:#888;font-size:0.85em;font-weight:600;margin:0 0 8px;letter-spacing:0.05em'>"
        f"{html_text(t, 'log_title')}</h3>"
        f"<table style='{ts}'>{header}<tbody>{''.join(rows)}</tbody></table>"
        f"{errors_html}"
        f"</div>"
    )
