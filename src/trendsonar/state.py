from typing import NotRequired, TypedDict


class Article(TypedDict):
    id: str          # sha256[:16] of the URL
    title: str
    url: str
    source: str
    published: str   # ISO 8601
    summary: str     # RSS excerpt, 500 chars max
    score: float     # LLM score 0-10
    origin: NotRequired[str]  # "search" for a SearXNG result, absent for an RSS feed —
                              # only used by the execution log, never persisted
    full_text: NotRequired[str]  # cleaned main text of the page, set by the `read` node for
                                 # the articles it keeps (>= pipeline.min_article_chars);
                                 # the filter scores on it and stores it in the corpus


class LogEntry(TypedDict):
    node:       str    # node name ("collect", "dedup", …)
    icon:       str    # emoji for quick identification
    summary:    str    # one-line summary
    duration_s: float  # execution time in seconds


class WatchState(TypedDict):
    profile: str
    articles_raw: list[Article]       # after collect + dedup — every new article of the run
                                      # (the accounts node reads this list, not the gated one)
    articles_read: list[Article]      # after `read`: the new articles read in full whose text
                                      # reaches min_article_chars, each carrying `full_text` —
                                      # the only list the filter scores
    articles_rejected: list[Article]  # turned down for good by `read` (short, blocked, empty):
                                      # `send` marks them seen after a successful delivery so
                                      # they are not downloaded every week. Download failures
                                      # are in neither list: they come back on the next run
    articles_filtered: list[Article]  # after LLM scoring, above the threshold and capped
    articles_scored: list[Article]    # all those that received a reliable score (kept or not) —
                                      # this is the list `send` marks as "seen" after a successful send
    digest_html: str                  # final email
    dossier_md: str                   # the writer's justification under the letter (sources,
                                      # confidence, set aside) — not checked by grounding
    digest_md: str                    # raw digest before HTML rendering — this is the text the
                                      # audit node has reviewed, not the HTML with its styles
    audit: dict                       # verdict of the audit node (empty if audit disabled)
    grounding: list                   # trend claims that are insufficiently backed
    figures: list                     # passages with a figure missing from the cited article
    report_path: str                  # file written by synthesize, rewritten by send after
                                      # grounding and audit have added their sections to it
    corpus: list                      # sliding-window articles that served the digest —
                                      # passed on so that the audit judges exactly this material
    prompt_context: str               # text of the synthesis prompt outside the articles
                                      # (instructions, machine inventory) — its figures are not
                                      # invented figures, grounding accepts them
    checks_coverage: dict             # what grounding could check (trend claims, figure lines,
                                      # headings) — so the audit does not read silence as a pass
    synthesis_instructions: str       # synthesis prompt as sent, articles removed — given to
                                      # the audit so it can trace a defect to an instruction
    run_date: str                     # YYYY-MM-DD
    errors: list[str]
    regulatory_context: str           # HTML box of the regulatory deadlines (`regulatory`)
    regulatory_prompt: str            # same calendar as text, injected into the synthesis
                                      # prompt so that the model guesses no date
    trends: list                      # the week's signals from the `trends` node (trends.py):
                                      # spikes and rises of themes and families, strongest first
    trends_info: dict                 # what they were counted on: {"facts", "weeks"}
    run_log: list[LogEntry]           # execution log — each node appends its stats to it
