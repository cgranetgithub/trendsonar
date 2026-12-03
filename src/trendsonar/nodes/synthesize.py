"""
What every digest shares, whatever writes it: language, the memory of previous digests,
the article formatting the writer reads, the machine inventory, token statistics, the
Markdown-to-HTML rendering of the email, and where reports are archived.

Until 2026-12-03 this module also held the classic `synthesize` node (a 50-article selection
spread over publication days, briefed by the `brief` node, written with the profile's own
prompt). It was removed when the trend digest (nodes/trend_digest.py) became the only writing
path and profiles stopped carrying prompts (trendsonar/reader.py). The module keeps its name
because its helpers are imported across the package.
"""

import html
import re
import subprocess

import httpx
from pathlib import Path

from trendsonar.llm import backend as llm_backend, model_name as llm_model_name

from trendsonar.paths import resolve
from trendsonar.state import Article


# Context window for the synthesis.
# VRAM budget: 24,564 MB total − 15,000 MB model − 500 MB overhead = ~9,000 MB available.
# 32K KV cache = 32,768 × 144 KB = 4,608 MB → fits in VRAM → fast generation (~30 tok/s).
# 131K KV cache = 131,072 × 144 KB = 18,432 MB → spills into RAM → 4 tok/s (measured).
# The synthesis uses ~10K tokens at most (30 articles + thinking): 32K is plenty.
NUM_CTX_SYNTHESIZE = 32_768  # default of settings.yaml > ollama.num_ctx_synthesize

# Slot reserved for the audit node, inserted right under the digest body.
# The existing sections (sources, log, stats) all anchor on `<div class="footer">` and
# therefore pile up at the bottom of the page. The audit, however, must be read right
# under the text it challenges: it needs its own insertion point.
# It is an HTML comment — inert and invisible if nobody replaces it, which is the case
# when the audit is disabled.
AUDIT_SLOT = "<!--AUDIT_SLOT-->"

# Second slot for the audit: its FULL report (per-criterion explanations, strengths,
# defects, biases, diagnosis of the pipeline) is several screens long. Under the digest
# goes a short summary (AUDIT_SLOT); the full report goes at the bottom of the email, right
# before the run log — the maintainer's choice, 2026-11-27. Same contract: inert comment, removed
# by `send` whatever happened upstream.
AUDIT_REPORT_SLOT = "<!--AUDIT_REPORT_SLOT-->"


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


# ── Prompt & formatting helpers ────────────────────────────────────────────────

# Service sections that are not trends: they are not recalled to the model.
# Matched against the headings of FRENCH digests (the user's digest language), hence the
# French words: this is data matched against digest text, not project text.
_NOT_A_TREND = re.compile(r"écart|pour mémoire|à noter|à savoir|à retenir|en bref|brève|rien de saillant"
                          # Same headings in an English digest (digest.language: en)
                          r"|discarded|set aside|for the record|worth knowing|in brief|briefly"
                          r"|nothing (?:notable|salient)",
                          re.IGNORECASE)


def _previous_trends(profile_name: str, run_date: str, n_digests: int = 4,
                     reports_dir: Path | None = None) -> list[tuple[str, str]]:
    """
    Titles of the trends developed in the last n digests SENT for the profile.

    Read from the Markdown archives (data/reports/{profile}/{date}.md), which are the exact
    text produced by the model. --force runs (files "-force-HHMM") are ignored: they are
    tests, not digests the user received. Only days BEFORE run_date count, so that a second
    run on the same day does not cite itself.

    Returns [(date, title), …], from the most recent to the oldest.
    """
    folder = reports_dir or resolve().reports(profile_name)
    if not folder.is_dir():
        return []
    dated = sorted(
        (f for f in folder.glob("*.md")
         if "-force-" not in f.stem and f.stem < run_date),
        key=lambda f: f.stem, reverse=True,
    )[:n_digests]
    trends = []
    for f in dated:
        try:
            text = f.read_text(encoding="utf-8")
        except OSError:
            continue
        for line in text.splitlines():
            if line.startswith("## ") and not _NOT_A_TREND.search(line):
                trends.append((f.stem, line[3:].strip()))
    return trends


def _continuity_block(previous: list[tuple[str, str]]) -> str:
    """
    Block added at the end of ALL synthesis prompts (external evaluation of 2026-10-07).

    1. Memory: without it, each digest rediscovered the same subject. Security put "the AI
       agent" at the top five times in a row, with the same pieces and the same
       implication, without ever saying "already reported"; general-ai and local-ai gave
       two contradictory readings of the same corpus one day apart.
    2. Rigor: the defects the evaluation demonstrated in every profile — aggregate of
       heterogeneous facts under a "common thread", mechanism asserted without a source,
       political reaction counted as evidence, title period taken from the text of an
       article. And invented figures: on 2026-10-07, local-ai described "decision models
       of 1 to 7 B" when the cited article announced Clef in 27B and 9B.

    The language the digest is written in is set by the profile prompt (`{language}`);
    this block is written in English like the rest of the project.
    """
    lines = ["", "", "---", "MEMORY OF PREVIOUS DIGESTS"]
    if previous:
        lines.append("Trends already developed in the latest digests sent for this profile:")
        lines += [f"- {date}: {title}" for date, title in previous]
        lines.append(
            "If a trend of the corpus already appears above, DO NOT DEVELOP IT AGAIN. Write "
            "one line \"Already reported on <date>\" (in the digest language) followed ONLY "
            "by what is new since (later facts, sources or dates), or nothing if there is "
            "nothing new. Reserve the developments for what has not yet been said. If your "
            "reading of a subject already covered changes, say so explicitly and explain "
            "why.")
    else:
        lines.append("No previous digest archived for this profile.")
    lines += [
        "",
        "RIGOR RULES — they add to all the instructions above",
        "- A trend is about ONE object. Do not aggregate heterogeneous facts under a "
        "\"common thread\" or a \"pattern\": three different subjects make three "
        "anecdotes, not one trend.",
        "- \"Coordinated\", \"causal\", \"structural\", \"in reaction to\", "
        "\"triggered by\" assert a mechanism. Use them only if a source establishes it; "
        "otherwise write \"simultaneous\" or \"in the same period\".",
        "- An appointment, a statement or a political reaction is a REACTION, not evidence "
        "of the trend: do not count it among its sources.",
        "- Several media outlets commenting on the same announcement count as ONE source.",
        "- The period stated in a title is read from the publication dates of the cited "
        "articles, never from the text of an article.",
        "- Every figure you write (model size, score, price, percentage, delay, date) must "
        "appear in the article you cite. Otherwise, do not write it: an estimate of yours "
        "presented as a fact is an error, even if it looks plausible.",
        "- An article marked \"NOT read\" is known only by its summary: attribute to it no "
        "fact or figure absent from that summary.",
        "- Cite each article separately: [12][15], not [12, 15].",
    ]
    return "\n".join(lines)


def _publication_day(article: dict) -> str:
    """
    The article's publication day (YYYY-MM-DD), falling back on its collection date when the
    publication date is missing or unreadable — some RSS feeds provide none, and `collect`
    then puts the current time.
    """
    pub = (article.get("published") or "")[:10]
    if not (len(pub) == 10 and pub[4] == "-" and pub[:4].isdigit()):
        pub = (article.get("collected_at") or "")[:10]
    return pub


def _format_articles(articles: list) -> str:
    """
    Format the corpus as structured text for the LLM prompt.

    The date shown is the PUBLICATION date, not the collection date. The prompt asks the
    model to say over what period a trend is settling in; with the collection date it would
    be unable to, since the pipeline runs once a week and almost all articles then carry the
    same handful of dates. Publication spreads over several weeks and is the only axis on
    which a pattern can be told from a coincidence.
    """
    parts = []
    for i, a in enumerate(articles, 1):
        # Fall back on collected_at: some RSS feeds do not date their entries
        date_str = _publication_day(a)
        date_note = f" | Published: {date_str}" if date_str else ""
        # The trend digest's summary of the full text (stored under `brief`); otherwise the
        # feed summary, and the model is warned it knows nothing more.
        if a.get("brief"):
            content = f"Brief (article read in full): {a['brief']}"
        else:
            content = f"Feed summary (article NOT read): {(a.get('summary') or '')[:400]}"
        parts.append(
            f"[{i}] {a['title']}\n"
            f"Source: {a['source']} | Score: "
            f"{'?' if a.get('score') is None else format(a['score'], '.1f')}{date_note}\n"
            f"URL: {a['url']}\n"
            f"{content}\n"
        )
    return "\n".join(parts)


# ── Token & hardware stats ───────────────────────────────────────────────────

def _extract_token_stats(response, num_ctx: int) -> dict:
    """
    Extract the token metrics from response_metadata (filled in automatically by Ollama
    after each call).

    Key points:
    - prompt_eval_count  : tokens of the prompt sent (articles + instructions)
    - eval_count         : GENERATED tokens = thinking + answer (Ollama mixes them)
    - Thinking is not separated by langchain-ollama: it is estimated by subtraction
      (eval_count − approximate length of the textual answer)
    - The speeds (tok/s) reveal whether the KV cache fits in VRAM or spills into RAM:
      VRAM → 20-40 tok/s, RAM overflow → 2-8 tok/s
    """
    meta = getattr(response, 'response_metadata', {}) or {}

    # `or 0`, not a default: a key present with a None value (seen with an Ollama-compatible
    # server, independent review of 2026-11-28) made `None > 0` raise after the digest was
    # written, outside the node's try — the whole run was lost for a statistics table.
    tokens_in  = meta.get('prompt_eval_count') or 0
    tokens_out = meta.get('eval_count') or 0        # thinking + answer mixed

    # Estimate of the net answer tokens: len(content) / ~4 chars per token
    response_tokens_approx = max(0, len(response.content or '') // 4)
    thinking_tokens_approx = max(0, tokens_out - response_tokens_approx)

    prompt_dur_ns = meta.get('prompt_eval_duration') or 0
    eval_dur_ns   = meta.get('eval_duration') or 0
    # prefill = parallel reading of the prompt on the GPU → always fast (~500-2000 tok/s)
    prefill_tps = round(tokens_in  / (prompt_dur_ns / 1e9)) if prompt_dur_ns > 0 else 0
    # generation = sequential token-by-token decoding → sensitive to the KV cache location
    gen_tps     = round(tokens_out / (eval_dur_ns   / 1e9)) if eval_dur_ns   > 0 else 0

    tokens_total = tokens_in + tokens_out

    return {
        'tokens_in':       tokens_in,
        'tokens_out':      tokens_out,              # thinking + answer
        'tokens_thinking': thinking_tokens_approx,  # estimate
        'tokens_response': response_tokens_approx,  # estimate
        'tokens_total':    tokens_total,
        'num_ctx':         num_ctx,
        'ctx_pct':         round(tokens_total / num_ctx * 100, 1) if num_ctx else 0,
        'prefill_tps':     prefill_tps,
        'gen_tps':         gen_tps,
    }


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


def _get_hardware_snapshot() -> dict:
    """
    Capture a snapshot of the hardware resources right after the LLM call
    (when the GPU/RAM load is at its maximum):
    - GPU: VRAM used/free/total + utilization rate (nvidia-smi)
    - System RAM, swap, CPU (psutil)

    Returns an empty dict on error so as not to block the pipeline.
    """
    stats = {}

    # GPU via nvidia-smi — name + memory + utilization
    try:
        out = subprocess.run(
            ['nvidia-smi',
             '--query-gpu=name,memory.used,memory.free,memory.total,utilization.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=5
        ).stdout.strip()
        # format: "NVIDIA GeForce RTX 3090 Ti, 20000, 4000, 24564, 12"
        # the name may contain commas, so we split from the end
        parts = out.rsplit(',', 4)
        stats.update({
            'gpu_name':      parts[0].strip(),
            'vram_used_mb':  int(parts[1].strip()),
            'vram_free_mb':  int(parts[2].strip()),
            'vram_total_mb': int(parts[3].strip()),
            'gpu_util_pct':  int(parts[4].strip()),
        })
    except Exception:
        pass

    # RAM, swap and CPU via psutil
    try:
        import psutil
        vm = psutil.virtual_memory()
        sw = psutil.swap_memory()
        stats.update({
            'ram_used_gb':  vm.used   / 1024**3,
            'ram_total_gb': vm.total  / 1024**3,
            'ram_pct':      vm.percent,
            'swap_used_gb': sw.used   / 1024**3,
            'cpu_pct':      psutil.cpu_percent(interval=0.5),
        })
    except Exception:
        pass

    return stats


# ── HTML rendering ────────────────────────────────────────────────────────────────

def _render_html(digest_md: str, run_date: str, article_count: int, profile_name: str,
                 lang: str = "en", display_name: str | None = None) -> str:
    """
    Wrap the Markdown digest, converted to HTML, in a complete email template.
    The styles are inline-compatible with Gmail (no external <style>).
    `display_name` comes from the profile's profile.yaml; without it, the folder name.
    """
    title = html.escape(display_name or _display_name(profile_name))
    return f"""<!DOCTYPE html>
<html lang="{lang}">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>{title} Watch — {run_date}</title>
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
    <h1>{title} Watch</h1>
    <div class="meta">{run_date} · {article_count} articles analyzed</div>
  </div>
  {_md_to_html(digest_md)}
  {AUDIT_SLOT}
  <div class="footer">Generated locally · profile {profile_name} · Ollama</div>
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


def _progress_bar(pct: float, width: int = 14) -> str:
    """
    Inline Unicode progress bar for emails.
    Uses █ (full) and ░ (empty) blocks, readable in any mail client.
    """
    filled = round(max(0.0, min(100.0, pct)) / 100 * width)
    return (
        f'<span style="font-family:monospace;letter-spacing:1px;color:#666">'
        f'{"█" * filled}{"░" * (width - filled)}'
        f'</span>'
    )


def _render_stats_section(
    token_stats: dict, hw_stats: dict, source_stats: dict, model: str, num_ctx: int
) -> str:
    """
    Generate the HTML "Hardware & token stats" section added at the bottom of each digest.

    Designed to be educational: each line explains what the metric measures and what it
    reveals about how local AI works (VRAM, KV cache, thinking, generation speed...).

    100% inline styles (Gmail compatibility).
    """
    if not token_stats and not hw_stats:
        return ""

    ts   = "border-collapse:collapse;width:100%;margin:8px 0;font-size:0.82em;"
    th_s = ("background:#1a3a1a;color:#8fcc8f;padding:7px 10px;text-align:left;"
            "border:1px solid #2a5a2a;font-weight:600;font-size:0.88em;")
    td_k = ("padding:6px 10px;border:1px solid #e0f0e0;color:#444;"
            "white-space:nowrap;width:190px;font-weight:500;")
    td_v = "padding:6px 10px;border:1px solid #e0f0e0;color:#111;font-family:monospace;"
    td_c = "padding:6px 10px;border:1px solid #e0f0e0;color:#888;font-size:0.88em;"

    def row(key, val, comment=""):
        return (
            f"<tr>"
            f"<td style='{td_k}'>{key}</td>"
            f"<td style='{td_v}'>{val}</td>"
            f"<td style='{td_c}'>{comment}</td>"
            f"</tr>"
        )

    def section_header(title):
        return f"<tr><th colspan='3' style='{th_s}'>{title}</th></tr>"

    rows = []

    # ── Source: raw size of the articles sent ────────────────────────────
    if source_stats:
        rows.append(section_header("📰 Articles sent to the LLM"))
        rows.append(row(
            "Number of articles",
            f"{source_stats['n_articles']}",
            "articles kept after scoring — not all the collected articles"
        ))
        rows.append(row(
            "Total articles size",
            f"{source_stats['total_chars']:,} chars",
            "title + brief (full text) or RSS summary of each article kept"
        ))
        rows.append(row(
            "Full prompt sent",
            f"{source_stats['prompt_total_chars']:,} chars",
            "articles + system instructions sent to the LLM"
        ))

    # ── Tokens ────────────────────────────────────────────────────────────────
    if token_stats:
        rows.append(section_header("🔢 Tokens"))
        rows.append(row(
            "Prompt (input)",
            f"{token_stats['tokens_in']:,} tokens",
            "articles + instructions sent to the model"
        ))
        rows.append(row(
            "Thinking (estimated)",
            f"~{token_stats['tokens_thinking']:,} tokens",
            "qwen3 internal reasoning — not shown in the digest, but counts in GPU costs"
        ))
        rows.append(row(
            "Answer (estimated)",
            f"~{token_stats['tokens_response']:,} tokens",
            "the digest as written — what you receive"
        ))
        rows.append(row(
            "Total generated",
            f"{token_stats['tokens_out']:,} tokens",
            "thinking + answer (Ollama counts them together in eval_count)"
        ))
        ctx_bar = _progress_bar(token_stats['ctx_pct'])
        rows.append(row(
            "Context used",
            f"{token_stats['tokens_total']:,}&nbsp;/&nbsp;{token_stats['num_ctx']:,} "
            f"&nbsp;({token_stats['ctx_pct']}%)&nbsp; {ctx_bar}",
            "input + output over the configured window — if 100% → context exhausted → empty answer"
        ))
        # Speed diagnosis: reliable indicator of where the KV cache lives
        # (more reliable than the VRAM % which varies with the model size)
        gen = token_stats['gen_tps']
        if gen < 10:
            speed_note = "⚠️ slow — KV cache probably spilled into RAM"
        elif gen < 18:
            speed_note = "OK — KV cache in VRAM (normal for a 27B)"
        else:
            speed_note = "fast — KV cache well in VRAM ✓"
        rows.append(row(
            "Generation speed",
            f"{gen:,} tok/s",
            f"{speed_note} · <10 tok/s = KV cache in RAM, >10 = in VRAM"
        ))
        rows.append(row(
            "Prefill speed",
            f"{token_stats['prefill_tps']:,} tok/s",
            "prompt reading — GPU-parallelized, always fast (500-2000 tok/s)"
        ))

    # ── GPU ───────────────────────────────────────────────────────────────────
    if hw_stats.get('vram_total_mb'):
        gpu_label = hw_stats.get('gpu_name', 'GPU')
        rows.append(section_header(f"🖥️ {gpu_label}"))
        vram_pct = round(hw_stats['vram_used_mb'] / hw_stats['vram_total_mb'] * 100, 1)
        vram_bar = _progress_bar(vram_pct)
        rows.append(row(
            "VRAM used",
            f"{hw_stats['vram_used_mb']:,}&nbsp;/&nbsp;{hw_stats['vram_total_mb']:,} MB "
            f"&nbsp;({vram_pct}%)&nbsp; {vram_bar}",
            "model + KV cache + Ollama overhead"
        ))
        rows.append(row(
            "GPU utilization",
            f"{hw_stats['gpu_util_pct']}%",
            "low during sequential decoding, peak during prefill"
        ))
        # KV cache diagnosis based on the measured generation speed.
        # The VRAM % alone is misleading: a heavy model naturally occupies 80%+ even in VRAM.
        gen = token_stats.get('gen_tps', 0)
        if gen > 0 and gen < 10:
            kv_note = "⚠️ probable spill into RAM (speed < 10 tok/s)"
        else:
            kv_note = "in VRAM ✓"
        rows.append(row(
            "KV cache",
            kv_note,
            f"num_ctx = {num_ctx:,} tokens allocated when the model is loaded"
        ))

    # ── System RAM ───────────────────────────────────────────────────────────
    if hw_stats.get('ram_total_gb'):
        rows.append(section_header("💾 System RAM"))
        ram_bar = _progress_bar(hw_stats['ram_pct'])
        rows.append(row(
            "RAM used",
            f"{hw_stats['ram_used_gb']:.1f}&nbsp;/&nbsp;{hw_stats['ram_total_gb']:.1f} GB "
            f"&nbsp;({hw_stats['ram_pct']}%)&nbsp; {ram_bar}",
            "if VRAM is saturated, the KV cache spills here — slow but functional"
        ))
        swap_gb = hw_stats.get('swap_used_gb', 0)
        if swap_gb > 0.05:
            swap_val  = f"{swap_gb:.2f} GB"
            swap_note = "⚠️ disk swap in use — very slow, to be avoided"
        else:
            swap_val  = "0 GB"
            swap_note = "no disk access ✓"
        rows.append(row("Swap (disk)", swap_val, swap_note))
        rows.append(row(
            "CPU",
            f"{hw_stats['cpu_pct']}%",
            "high if the KV cache is offloaded out of VRAM (the CPU then handles the overflow layers)"
        ))

    # ── Model ────────────────────────────────────────────────────────────────
    rows.append(section_header("🤖 Synthesis model"))
    rows.append(row(
        "Model",
        model,
        "LLM used to write this digest"
    ))
    rows.append(row(
        "Context window",
        f"{num_ctx:,} tokens",
        "configured max input+output — the KV cache is allocated at this size at startup"
    ))

    header = (
        f"<thead><tr>"
        f"<th style='{th_s}'>Metric</th>"
        f"<th style='{th_s}'>Value</th>"
        f"<th style='{th_s}'>What it measures</th>"
        f"</tr></thead>"
    )

    return (
        f"<div style='margin-top:40px;border-top:1px solid #c0ddc0;padding-top:16px'>"
        f"<h3 style='color:#2a7a2a;font-size:0.85em;font-weight:600;"
        f"margin:0 0 8px;letter-spacing:0.05em'>📊 HARDWARE &amp; TOKEN STATS</h3>"
        f"<table style='{ts}'>{header}<tbody>{''.join(rows)}</tbody></table>"
        f"</div>"
    )


def _render_sources(articles: list[Article]) -> str:
    """
    Generate the HTML "Sources" section listing the numbered articles used by the LLM.
    The LLM cites [1], [2]... in its text: this list resolves the references.
    """
    if not articles:
        return ""

    li_s = "padding:3px 0;font-size:0.85em;color:#444;"
    num_s = "color:#999;min-width:24px;display:inline-block;font-family:monospace;"
    src_s = "color:#888;font-size:0.9em;"

    items = []
    for i, a in enumerate(articles, 1):
        # Titles, sources and URLs come as-is from the RSS feeds and the web search:
        # escaped, and only http(s) URLs become links (no javascript:).
        url = a.get('url', '') or ''
        title = html.escape(a.get('title', '') or '')
        source = html.escape(a.get('source', '') or '')
        score = a.get('score', 0) or 0
        safe_url = html.escape(url, quote=True) if url.startswith(("http://", "https://")) else ""
        link = (f'<a href="{safe_url}" style="color:#0f3460;text-decoration:none">{title}</a>'
                if safe_url else title)
        items.append(
            f"<li style='{li_s}'>"
            f"<span style='{num_s}'>[{i}]</span> "
            f"{link} "
            f"<span style='{src_s}'>— {source} · {score:.1f}/10</span>"
            f"</li>"
        )

    return (
        f"<div style='margin-top:40px;border-top:1px solid #ddd;padding-top:16px'>"
        f"<h3 style='color:#888;font-size:0.85em;font-weight:600;margin:0 0 8px;"
        f"letter-spacing:0.05em'>📚 SOURCES ({len(articles)} articles)</h3>"
        f"<ul style='margin:0;padding-left:0;list-style:none'>"
        f"{''.join(items)}"
        f"</ul>"
        f"</div>"
    )


def _render_run_log(run_log: list, errors: list) -> str:
    """
    Generate the HTML section of the execution log at the end of the email.
    Shows each node with its summary and duration.
    Inline styles for Gmail compatibility.
    """
    if not run_log:
        return ""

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
        f"<td style='{td_s}font-weight:600' colspan='2'>Total</td>"
        f"<td style='{td_d}font-weight:600'>{total_str}</td>"
        f"</tr>"
    )

    # Errors, if any
    errors_html = ""
    if errors:
        # Error messages may contain an excerpt of a remote page: escaped
        errs = "".join(f"<li style='color:#c0392b'>{html.escape(str(e))}</li>" for e in errors)
        errors_html = f"<p style='margin:6px 0 0'><strong>⚠️ Errors:</strong><ul>{errs}</ul></p>"

    header = (
        f"<thead><tr>"
        f"<th style='{th_s}'>Node</th>"
        f"<th style='{th_s}'>Summary</th>"
        f"<th style='{th_s}text-align:right'>Duration</th>"
        f"</tr></thead>"
    )

    return (
        f"<div style='margin-top:40px;border-top:1px solid #ddd;padding-top:16px'>"
        f"<h3 style='color:#888;font-size:0.85em;font-weight:600;margin:0 0 8px;letter-spacing:0.05em'>"
        f"📋 EXECUTION REPORT</h3>"
        f"<table style='{ts}'>{header}<tbody>{''.join(rows)}</tbody></table>"
        f"{errors_html}"
        f"</div>"
    )


def _report_path(run_date: str, profile_name: str, suffix: str, force: bool,
                 dry_run: bool = False, reports_dir: Path | None = None) -> Path:
    """
    Archive path, protecting the day's digest from being overwritten by a --force run.

    `--force` is for testing: it must not destroy the digest actually sent in the morning.
    On 2026-09-07, a validation run on `security` overwrote the 07:00 digest that the user
    had read — unrecoverable. A forced run therefore writes alongside, timestamped, as soon
    as a report already exists for the day.
    """
    folder = reports_dir or resolve().reports(profile_name)
    normal = folder / f"{run_date}{suffix}"
    # --dry-run: ALWAYS alongside, even without a digest for the day. Otherwise the test
    # would take the name of a real digest and the digest memory (_previous_trends) would
    # believe it was sent.
    if dry_run or (force and normal.exists()):
        from datetime import datetime
        return folder / f"{run_date}-force-{datetime.now():%H%M}{suffix}"
    return normal


def _save_markdown(digest_md: str, run_date: str, profile_name: str, force: bool = False,
                   dry_run: bool = False, reports_dir: Path | None = None):
    """
    Archive the digest as Markdown, next to the HTML.

    The HTML is made to be read, not analyzed: inline styles, bolted-on sections, structure
    rebuilt on the fly. Trying to recount the sources of a past digest from its HTML is
    tedious and unreliable archaeology — learned on 2026-09-07 while looking for the origin
    of two false alerts. The Markdown is the exact text the model produced, with its
    headings and its [N].
    """
    if not digest_md:
        return
    path = _report_path(run_date, profile_name, ".md", force, dry_run, reports_dir)
    # The archive must never prevent the send: full disk or permissions → warning only,
    # the email goes out anyway (resilience contract).
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(digest_md, encoding="utf-8")
    except OSError as e:
        print(f"[synthesize] ⚠️ Markdown archive not written ({path}): {e}")


def _save_report(html: str, run_date: str, profile_name: str, force: bool = False,
                 dry_run: bool = False, reports_dir: Path | None = None):
    """
    Save the HTML digest to disk in <data>/reports/{profile}/{date}.html.
    Makes it possible to reread old digests without digging through emails.

    In --force mode, if a report already exists for the day, we write alongside with a
    timestamp rather than overwrite: a test run must not destroy the digest actually sent.
    See _report_path.
    """
    path = _report_path(run_date, profile_name, ".html", force, dry_run, reports_dir)
    # Same rule as _save_markdown: an impossible archive does not prevent the send.
    # Returns None in that case, so the caller does not present a nonexistent path.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(html, encoding="utf-8")
    except OSError as e:
        print(f"[synthesize] ⚠️ HTML archive not written ({path}): {e}")
        return None
    return path
