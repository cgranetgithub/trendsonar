# Architecture (v2)

trendsonar is a linear [LangGraph](https://github.com/langchain-ai/langgraph) pipeline that
turns hand-curated RSS feeds into a short trend digest followed by the newsletter of the
week, delivered by email or as an HTML file, with a full step-by-step report attached. Every
model call goes to a local [Ollama](https://ollama.com) server by default; the cloud is used
only by two optional switches, both off by default: the `audit` node, and the Claude backend
(`llm.backend: claude_code`, `src/trendsonar/llm.py`), which sends every LLM call to one
Claude model through headless Claude Code, with its own database and archive per model.

This is v2, rebuilt on 2026-12-05 (contract and decisions: [v2-plan.md](v2-plan.md)). The v1
pipeline (relevance filter, theme registry, spike counting, letter and dossier) and its
measurements are kept in [v1-history.md](v1-history.md).

## The idea in one paragraph

**Every step produces a report a human can verify.** Collect keeps every feed entry
published in the run's window; clean reads each new article once and keeps every text of at
least 1,500 characters — there is no relevance filter; analyse writes, per article, a short
summary (the newsletter), 1 to 4 **theses** each backed by a quote checked word for word,
themes and a kind, and stores one bge-m3 vector per thesis next to the full text. The
similarity step then compares each thesis of the week with **every thesis ever stored**, has
the model judge the closest pairs, and calls a subject a **trend** when at least three
distinct sites carry it (press releases excluded) and at least one of them published before
the window — counted in Python. The writer only develops those trends; a week without one
gets a single line, and the newsletter is the content.

## Pipeline, database and vectors

```mermaid
flowchart TD
    feeds[(RSS feeds)] --> collect
    searx[(SearXNG, optional)] -.-> collect
    collect["collect<br/>window + entries in window"] --> clean
    clean["clean<br/>download once, statuses,<br/>exact duplicates, the week"] --> analyse
    analyse["analyse - model_filter<br/>summary, theses + quotes,<br/>themes, kind"] --> similar
    similar["similar - cosine + model_filter judge<br/>subjects, trends (Python)"] --> regulatory
    regulatory["regulatory - optional<br/>verified deadlines"] --> digest
    digest["digest - model_synthesize<br/>one call, or one line"] --> check
    check["check<br/>figures in cited articles"] --> accounts
    accounts["accounts - optional<br/>company signals"] --> audit
    audit["audit - optional, cloud<br/>frontier-model review"] --> render
    render["render<br/>email body + full report"] --> send
    send["send<br/>smtp (report attached) or file"]

    embed[(Ollama /api/embed<br/>bge-m3)]
    analyse -- thesis texts --> embed
    embed -- normalised float32 --> analyse

    subgraph db [SQLite: one file per profile]
      articles[(articles)]
      vectors[(thesis_vectors)]
      links[(similarity_links)]
      meta[(meta)]
      audits[(digest_audits)]
    end

    collect -- "init_db / migrate; read last_sent" --> meta
    clean -- "read cache + duplicates; upsert rows; read the week" --> articles
    analyse -- "write summary, theses, themes, kind" --> articles
    analyse -- "write one vector per thesis" --> vectors
    similar -- "read ALL vectors (thesis_refs)" --> vectors
    similar -- "read / write judged pairs" --> links
    similar -- "read rows of trend articles" --> articles
    audit -- "write ratings, read history" --> audits
    send -- "write last_sent (real delivery only)" --> meta

    classDef optional stroke-dasharray: 5 5
    class regulatory,accounts,audit,searx optional
```

Dashed stages exist only when a feature (`regulatory`, `accounts`) or a setting
(`audit.enabled`, `search.enabled`) enables them; when one is absent the edge skips it.
`digest`, `check`, `render` and the feature nodes touch no table. `trendsonar backfill` runs
the analyse code (`analyse_rows`) over every stored article without an analysis — it writes
`articles` and `thesis_vectors` exactly like the node.

**Vectorisation happens in one place**: `nodes/analyse.py:analyse_rows`, right after each
article's analysis — `analysis.embed_texts` posts the thesis texts to Ollama's `/api/embed`
(`ollama.model_embed`, bge-m3), normalises each vector to unit length (float32) and
`store.save_vectors` writes them, index = position of the thesis. The similarity step only
reads them: cosine is a dot product over the whole base, in plain Python. Judged verdicts are
cached in `similarity_links`, so each run pays only for new pairs. Embeddings stay on Ollama
under the Claude backend (Claude has no embedding model); an embedding failure leaves the
article analysed without vectors (reported), and it simply cannot be matched.

## What each node does

| Node | Model | Reads | Produces (state) | Report |
|---|---|---|---|---|
| `collect` | — | feeds, SearXNG, `meta.last_sent` | `window`, `collected`, `articles_raw`, `collect_report` | §1 |
| `clean` | — | `collected`, `articles` | `clean_report`, `week` | §2 |
| `analyse` | `model_filter`, JSON, no thinking, `num_ctx` 16,384 | `week`, `articles` | `analysis_report`, `week` (with analyses) | §3, §4 |
| `similar` | `model_filter` (judge), same options | `week`, `thesis_vectors`, `similarity_links` | `similar` | §5 |
| `regulatory`* | — | `regulatory_calendar.yaml` | `regulatory_context`, `regulatory_prompt` | email box |
| `digest` | `model_synthesize`, thinking, `num_ctx_synthesize` | `similar`, `regulatory_prompt` | `digest_md`, `corpus`, `synthesis_instructions`, `prompt_context`, `writer_model` | §6 |
| `check` | — | `digest_md`, `corpus`, `prompt_context` | `figures`, `checks_coverage` | §6 |
| `accounts`* | — | `articles_raw`, `accounts.yaml` | `accounts_html` | email box |
| `audit`* | Opus | `digest_md`, `corpus`, `synthesis_instructions`, `figures`, `checks_coverage` | `audit`, `audit_meta` | §7 + email summary |
| `render` | — | the whole state | `email_html`, `report_html` | — |
| `send` | — | `email_html`, `report_html`, `digest_md`, `alert` | archive files, `meta.last_sent` | — |

Every node also appends to `errors` and `run_log` (report §8). The tallies at the top of the
report and of the email are computed from the state alone (`report.tallies`).

**collect** (`nodes/collect.py`). `store.init_db` creates or migrates the database, then
`store.window_start` fixes the window: `start = min(run_date − 7 days, last_sent)`, never
earlier than `run_date − 21 days`; `last_sent` absent = 7 days. Every RSS entry published on
or after `start` (feed date, or collection time with `date_known` false) is kept, then capped
per source (`pipeline.max_articles_per_source`, most recent first — the cap applies after the
window filter so old first entries do not crowd out fresh ones). Exact repeats of one entry id
are dropped. With search on, `nodes/search.py` adds kept results (`origin = 'search'`), each
result recorded kept or rejected with its reason. `run --no-collect` skips feeds and search.

**clean** (`nodes/clean.py`). For each collected article: already in the base with a final
status → reused (`cached`); same canonical URL as an article of the base or of this run →
`duplicate`; otherwise downloaded (`fulltext._download_all` → `fetch_article`, public
addresses only) and judged by `gate_text`: `ok` (cleaned text ≥ `min_article_chars`), `short`,
`paywall`, `empty`, `blocked`, or the retried `failed` / `refused`; an `ok` text whose
normalised sha256 matches another article read in full → `duplicate`. Every article is
upserted, its text only when `ok`. Then `week` = every `ok` article of the window **from the
database**, so articles read by an earlier run inside the window count too.

**analyse** (`nodes/analyse.py`, prompt and checks in `analysis.py`). One call per week
article not yet analysed: title, site, date and the first 20,000 characters. The JSON answer
(`summary`, `theses` with `quote`, `themes`, `kind`) is checked without a model:
`quote_ok` = the quote found word for word (`fulltext.verified_sentences`); a summary sentence
or a thesis holding a figure absent from the article is dropped. Invalid JSON → one retry,
then the article goes to `analysis_report.failed`, unanalysed, retried next run. Calls run
one at a time under Ollama, `analysis.workers` (4) at a time under Claude; SQLite writes stay
in the main thread.

**similar** (`nodes/similar.py`, pure logic in `similarity.py`):

1. `find_candidates` — for each week thesis, the `similarity.candidates` (6) closest theses of
   OTHER articles (any date, this week included) with cosine ≥ `similarity.min_cosine` (0.62).
2. `judge_article` — one call per week article with its unjudged pairs: `same_claim`,
   `same_object`, `contrary`, `unrelated` (anything else = unrelated). Stored in
   `similarity_links`; a failure leaves that article's pairs unjudged, retried next run.
3. `build_subjects` — a subject = one week thesis + its candidates with any verdict but
   `unrelated`; subjects merge (union-find) only when two WEEK theses are linked, never
   through a shared old article.
4. Trend = ≥ `pipeline.min_sources_per_trend` (3) distinct `source` names (kind
   `press_release` excluded) and one article published before `window.start`; every subject
   carries its `reason`. `rank_trends` sorts by sites then time span, keeps
   `similarity.max_trends` (3).

**digest** (`nodes/digest.py`). No trend → `digest_md` is the chrome line `rp_no_trend`, no
call. Otherwise `build_material` numbers each trend's articles [1..N] in publication order
(at most 8 per trend, 40,000 characters in all; an article shared by two trends keeps its
first number) with site, date, title, summary, theses and verified quotes, contrary articles
marked; each `corpus` entry keeps its block as `brief` for the audit. One call with the
reader brief (`reader`, `domain`, `focus`, `implication`, `tone`), the machine inventory
(feature `machine_inventory`) and the regulatory calendar: one `## ` section per trend (the
heading states the thesis), how it settled in from the oldest article to the newest, what
it changes for the reader, every fact with its [N], no meta talk. A failed call gives the
chrome line `rp_digest_failed`; the email still carries the newsletter and the report.

**check** (`nodes/check.py`). `grounding.check_figures`: every clean number on a citing line
must be in the full text of a cited article; figures of the prompt itself are accepted. It
flags, never edits.

**audit** (`nodes/audit.py`). Skipped without a corpus (no trend). The reviewer gets the
digest, the instructions minus the material, the figures results and coverage, each cited
article's `brief` next to its full text (8,000 characters), and `pipeline_description` — the
v2 pipeline as configured. Ratings go to `digest_audits`.

**render** (`nodes/render.py`, renderers in `report.py`). Pure functions of the state, labels
from the chrome catalog. A rendering failure falls back to a minimal page.

**send** (`nodes/send.py`). smtp: `MIMEMultipart("mixed")`, HTML body and
`report-<profile>-<date>.html` attached, 30 s timeout, verified TLS, 4 retries over ~8 min;
file: the archive is the delivery. Archive in `<data>/reports/<profile>/`: `<date>.html`,
`<date>-report.html`, `<date>.md`; `<date>-force-HHMM` for dry-runs and for forced runs when
the day's email exists. After a successful, non-dry-run, non-alert delivery:
`meta.last_sent = run_date`.

## Shared state

`WatchState` (`src/trendsonar/state.py`):

```
profile, run_date, errors, run_log
window            {"start", "end"}                                   collect
collected         every kept entry of the window (Article dicts)    collect
articles_raw      = collected (read by accounts)                     collect
collect_report    {"no_collect", "sources": [{name, url, entries, in_window, kept, error}],
                   "search": {enabled, queries, results: [{title, url, site, date, kept,
                   reason}], error}}                                 collect
clean_report      one row per collected article: id, url, title, source, published,
                  status, length, duplicate_of, cached                clean
week              status-ok articles of the window from the database, with full_text and,
                  after analyse, summary, theses, themes, kind        clean, analyse
analysis_report   {new, cached, failed: [{id, title, error}], no_vector, theses,
                   tokens_in, tokens_out, model}                      analyse
similar           {theses: [{article_id, idx, text, source, title, url, published,
                   candidates: [{article_id, idx, text, cosine, verdict, source, published,
                   url, title}]}],
                   subjects: [{theses, articles, sites, first, last, has_older, contrary,
                   trend, reason}],
                   trends (the trend subjects, ranked, capped),
                   articles {id: database row} of the trend articles,
                   stats}                                             similar
regulatory_context, regulatory_prompt                                 regulatory
digest_md, corpus, synthesis_instructions, prompt_context, writer_model   digest
figures, checks_coverage                                              check
accounts_html                                                         accounts
audit, audit_meta                                                     audit
email_html, report_html                                               render
alert             set by main.py's alert/failure emails: never moves last_sent
```

## The report

`report.render_report(state, t)` — a complete HTML document (inline styles, every text
escaped, a URL linked only when it is http(s)), attached to the email and archived. Sections
whose data is absent are left out:

| § | Section | From |
|---|---|---|
| — | Tallies (every step's numbers) | `report.tallies` over the state |
| 1 | Collect — per source: entries, in window, kept, error; per search result: kept or rejected and why; every article with title, link, site, date | `collect_report`, `collected` |
| 2 | Clean — every collected article grouped by status, with length, date, link, cache flag, duplicate target | `clean_report` |
| 3 | The newsletter — one summary per article read in full, most recent first | `week` |
| 4 | Analysis — theses with quote ✓/✗, themes, kind per article; failures | `week`, `analysis_report` |
| 5 | Similarities and subjects — per thesis its candidates with cosine, verdict, site, date, link; per subject sites, dates, trend or not and why | `similar` |
| 6 | The digest and the figures box | `digest_md`, `figures` |
| 7 | Audit — the full report | `audit` |
| 8 | Run log and errors | `run_log`, `errors` |

`report.render_email` — header, digest, figures box, regulatory and accounts boxes, audit
summary, tallies with "the full report is attached", then the newsletter within ~60 KB
(beyond it, linked titles only).

## Storage

`src/trendsonar/store.py`, one SQLite file per profile (`<data>/db/<profile>.db`), plus one
per Claude model (`<profile>--<model>.db`). Every helper opens a short-lived connection.

| Table | Key | Content |
|---|---|---|
| `articles` | `id` = sha256(url)[:16] | `url`, `canonical`, `title`, `source`, `origin` (rss/search), `published`, `date_known`, `collected_at`, `status`, `length`, `text_hash`, `duplicate_of`, `full_text` (status `ok` only), `read_at`; analysis: `summary`, `theses` (JSON `[{text, quote, quote_ok}]`), `themes` (JSON), `kind`, `analysis_lang`, `analysis_model`, `analysed_at` |
| `thesis_vectors` | (`article_id`, `idx`) | `model`, `vector` (normalised float32 bytes) |
| `similarity_links` | (`article_id`, `idx`, `other_id`, `other_idx`) | `cosine`, `verdict`, `model`, `judged_at` |
| `meta` | `key` | `schema_version` (2), `last_sent` |
| `digest_audits` | — | audit ratings (`audit.init_audit_db`, unchanged since v1) |

**Migration from v1** (`store.init_db`, idempotent): a database with `articles_corpus` and no
`schema_version` is copied to `<name>.db.v1-backup` (never overwritten); its rows read in full
(`fetch_status = 'ok'`, text ≥ `min_article_chars`) become status `ok` articles; the v1 tables
(`articles_corpus`, `seen_articles`, `themes`, `article_themes`, `theme_family`,
`registry_meta`, `background_docs`, `model_rankings`) are dropped; `schema_version = 2`. One
transaction: a failed migration leaves v1 in place and is redone next run. Migrated rows
carry no analysis until `trendsonar backfill`.

**Claude databases** (`llm.use_model_data`): seeded once from the local database (migrated
first), with every model output wiped — the analysis columns of `articles`, `thesis_vectors`,
`similarity_links`, `digest_audits` — built in a temp file and renamed. Afterwards it only
receives what its own runs collect.

## Resilience contract

- Each node wraps its body in `try/except`: an error goes to `errors` and a ❌ or ⚠️ line to
  `run_log`, and the run continues to `send`.
- No "seen" state: the window and the article cache decide what a run covers. Non-final
  statuses (`failed`, `refused`) are downloaded again; unanalysed and unjudged articles are
  retried next run.
- `last_sent` moves only after a successful, non-dry-run, non-alert delivery, so a failed
  run widens the next window (up to 21 days).
- A degraded email (nothing collected, no trend, writing failed) is still sent with its
  tallies, run log and errors.
- Preflight (`main.check_models`): waits up to 5 minutes for Ollama, then checks
  `model_filter`, `model_synthesize` and `model_embed` (Claude backend: the `claude` binary
  and `model_embed`); otherwise an alert email and exit 1.
- Last safety net in `main.run`: an exception outside the nodes sends "Run interrupted" and
  exits 1. Exit codes: 0 success (degraded included), 1 preflight / interruption / failed
  delivery, 2 invalid configuration.

## Command-line entry points

`trendsonar` (`trendsonar.main:main`; `python -m trendsonar` too). `--home DIR` before or
after the subcommand.

| Command | What it does |
|---|---|
| `run --profile NAME [--force] [--dry-run] [--llm …] [--no-collect]` | One run. `--force` only changes the archive name; `--dry-run` delivers nothing and keeps `last_sent` (implies `--force`); `--llm ollama\|claude\|claude:<model>`; `--no-collect` works on the stored week. |
| `backfill --profile NAME [--llm …] [--limit N]` | Analyses every stored `ok` article without an analysis, oldest first, article by article (resumable). |
| `check [--profile NAME]` | Configuration, SMTP variables, one attempt at Ollama and its models (embedding model included). |
| `init` | Copies the example settings (no profile); never overwrites a non-empty folder. |
| `configure [--profile NAME] [--sources] [--llm …]` | Interview that writes `reader.yaml`, then the sources step. |
| `daemon --profile NAME` | Troubleshooting: runs the profile every day at `digest.schedule_hour`. |
| `audit-report [--details] …` | Audit ratings over time, read-only. |

## External services

| Service | Required | Used by |
|---|---|---|
| Ollama (`ollama.base_url`) | yes | preflight, `analyse`, `similar`, `digest`, `backfill`, `check`, embeddings (always, even under Claude) |
| RSS feeds and article pages | yes | `collect`, `clean` (public addresses only, checked on every redirect hop) |
| SearXNG (`search.base_url`) | no | `collect` via `nodes/search.py` |
| SMTP server | with `delivery.method: smtp` | `send`, alert emails |
| Anthropic (Claude) | no | `audit` (`claude_cli` or `api`), every LLM call with `llm.backend: claude_code` |
