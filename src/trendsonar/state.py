from typing import NotRequired, TypedDict


class Article(TypedDict):
    id: str          # sha256[:16] of the URL (of the canonical URL for a search result)
    title: str
    url: str
    source: str
    published: str   # ISO 8601 — the feed's date, or the collection time (date_known False)
    summary: str     # RSS excerpt, 500 chars max (read by the accounts node)
    origin: NotRequired[str]       # "rss" | "search"
    date_known: NotRequired[bool]  # True = date from the feed/search result
    score: NotRequired[float]      # v1 filter score — set only by the v1 modules still on
                                   # disk (filter, backfill), never by the v2 pipeline
    full_text: NotRequired[str]    # cleaned main text of the page (status ok)


class LogEntry(TypedDict):
    node:       str    # node name ("collect", "clean", …)
    icon:       str    # emoji for quick identification
    summary:    str    # one-line summary
    duration_s: float  # execution time in seconds


class WatchState(TypedDict):
    """
    The state shared by the nodes (docs/v2-plan.md "State").

    Pipeline of lot 1: collect → clean → analyse → [regulatory] → [accounts] → send.
    The keys of the later lots (similar, digest_md, corpus, figures, audit…) are declared
    now so the nodes plugged in lots 2-3 need no change here.
    """
    profile: str
    run_date: str                     # YYYY-MM-DD
    errors: list[str]
    run_log: list[LogEntry]           # execution log — each node appends its stats to it

    # ── collect ──
    window: dict                      # {"start": "YYYY-MM-DD", "end": "YYYY-MM-DD"}
    collected: list[Article]          # every entry of the window kept after the per-source
                                      # cap, RSS and search alike
    articles_raw: list[Article]       # = collected (the accounts node reads this key)
    collect_report: dict              # {"no_collect": bool,
                                      #  "sources": [{"name","url","entries","in_window",
                                      #               "kept","error"}],
                                      #  "search": {"enabled","queries","results": [{"title",
                                      #             "url","site","date","kept","reason"}],
                                      #             "error"}}
    # ── clean ──
    clean_report: list                # one row per collected article: id, url, title,
                                      # source, published, status, length, duplicate_of,
                                      # cached (bool)
    week: list                        # status-ok articles of the window FROM THE DATABASE
                                      # (also those read by an earlier run), with full_text
                                      # and, after analyse, summary, theses, themes, kind
    # ── analyse ──
    analysis_report: dict             # {"new", "cached", "failed": [{"id","title","error"}],
                                      #  "model"}
    # ── similar (lot 2) ──
    similar: dict                     # {"theses", "subjects", "trends"}
    # ── digest, check, audit (lot 3) ──
    digest_md: str                    # the digest (Markdown, `## ` sections) or the
                                      # no-trend line
    corpus: list                      # the articles the digest may cite, numbered [1..N]
    synthesis_instructions: str       # synthesis prompt as sent, articles removed (audit)
    prompt_context: str               # prompt text outside the articles: its figures are
                                      # not invented figures (figures check)
    figures: list                     # passages with a figure missing from the cited article
    checks_coverage: dict             # what the checks could cover (audit)
    audit: dict                       # verdict of the audit node (empty if disabled)
    # ── features ──
    regulatory_context: str           # HTML box of the regulatory deadlines (`regulatory`)
    regulatory_prompt: str            # same calendar as text, for the synthesis prompt
    audit_meta: dict                  # the audit call: model, tokens, cost, or "failure"
    writer_model: str                 # the model that wrote the digest ("" without a digest)
    accounts_html: str                # box of the accounts feature (rendered in the email)
    # ── send ──
    email_html: str                   # the email body, rendered before send (report.py)
    report_html: str                  # the full step-by-step report, attached and archived
