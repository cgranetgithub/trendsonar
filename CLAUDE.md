# trendsonar — Autonomous local trend detector

This file describes **v2** (rebuilt on 2026-12-05, contract in `docs/v2-plan.md`). The v1
pipeline, its incidents and its measurements are kept verbatim in `docs/v1-history.md`:
read it before reintroducing anything v2 removed (dedup, relevance filter, theme registry,
spike counting, context pages, rankings, letter/dossier, digest memory).

## Language

**This project overrides any shared parent rule** (for instance "code in English, comments in
another language"). Here **everything is in English**: code, comments, docstrings,
documentation, prompts, log lines (run-log summaries and error messages included), commit
messages and PR descriptions.

The one exception is **what the reader reads**, whose language is the user's choice:
`digest.language` in `settings.yaml` (`"en"` in the shipped examples, `src/trendsonar/examples/config/settings.yaml`).
A profile may override it with a `language:` key in its `profile.yaml`. `digest_language()`
(`src/trendsonar/nodes/synthesize.py`) gives it to the analyse step (summaries and theses),
the similarity judge and the digest writer. That covers the digest text, the newsletter AND
the chrome (header, date, tallies, section titles, boxes, footer, default subject, report,
alert emails), see « Email chrome ».

**Email chrome (since 2026-12-03).** Every reader-visible string the model did not write goes
through `src/trendsonar/chrome.py`: catalogs `CHROME_EN` (the reference) and `CHROME_FR`
(same keys and `{placeholders}`, tested), `chrome(profile)` for the digest language, and the
renderers take the catalog as `t` (English by default; report keys are prefixed `rp_`).
Another language is translated ONCE by the synthesis model (JSON, no thinking, prompt as a
message list) and cached in `<data>/i18n/chrome-*.json`; the helpers are shared with the
configurator (`src/trendsonar/i18n.py`). **The translation never costs a digest**: no model,
bad JSON or a lost placeholder gives English chrome plus a warning in `errors`, never an
exception; the outcome is memoised per process, and the alert emails and `send` read the
catalog with `translate=False` (no model call when Ollama may be what is down). **Run-log
lines stay in English** — technical diagnostics built by every node; only the run log's
title, headers, "Total" and "Errors" are chrome. Catalog values are plain text with plain
`{name}` fields (numbers formatted by the caller, no format spec), escaped before formatting
(`html_text`). Prompts stay English (the regulatory calendar's prompt text included).
Origin: a French digest opened on "Local AI Watch · 43 articles analyzed" — "otherwise it
really does not look professional", said the maintainer. A Claude run has its own
`i18n--<model>` folder (`Paths.data_suffix`), like its database. The footer names the model
that wrote the digest, and none when no model wrote one.

Strings that are **matched against digests or articles** are data, not code, and keep French
alongside English: month names, the figure patterns of the check, the trigger words of
`accounts`, the teaser markers of the clean step, and French search queries
(`search_queries`). Do not "translate away" the French entries — articles come in several
languages, the project's first digests were written in French, and removing those entries
would blind the checks for any French-language digest.

## Intent

trendsonar detects the underlying trends of a domain — not the news — from hand-curated RSS
feeds, and writes them up as a short digest followed by the newsletter of the week (by email
or as an HTML file), with a full step-by-step report attached. Every step is done by
open-weight LLMs running locally through Ollama, or by plain Python.
**Zero cloud dependency by default.** Everything runs on one machine with a local GPU (see
« Reference setup »); the two cloud uses (audit, Claude backend) are switches, off in the
shipped settings.

**The v2 rule (maintainer, 2026-12-05): every step produces a report a human can verify** —
what was collected, kept and why, with dates, lengths, statuses and clickable links, grouped
by outcome. A step whose result cannot be checked by hand does not belong in the pipeline.

## Doctrine — underlying trends, not news tracking

**This is the rule that overrides every other decision in this project.**

We try to identify the **major underlying trends**, when there are any. We look for neither
quantity, nor frequency, nor missing nothing. A short digest that says one solid thing is
infinitely better than a rich digest that embroiders.

**A week without a trend is a legitimate result, not a failure.** It is the most frequent
case in reality. Since v2 such a week gets ONE line ("no subject comes back this week",
chrome `rp_no_trend`) and no model call; the newsletter of the week — one short summary per
article read in full — is then the content of the email.

What is forbidden:
- Turning an isolated article into a trend. A hobbyist's serious tinkering remains a
  hobbyist's tinkering; it says nothing about the industry.
- Using the vocabulary of convergence without several **independent** sources that really
  converge. Two posts from the same blog are not two sources.
- Filling a section because it exists in the template.
- Confusing a vendor announcement with a result, a preprint with peer-reviewed work, a
  demonstration with a deployment.

What is encouraged, even if it costs more or produces less:
- Raising the number of independent sources required to qualify a trend
  (`pipeline.min_sources_per_trend`).
- Adding checks, including complementary searches, to back a claim before asserting it.
- Removing a section rather than filling it weakly.

**Trends emerge over time — the base is a memory of weak signals.** A trend is rarely visible
the week it starts. One author notices something; weeks or months later another,
independent, observes the same thing; then a third confirms it. Each article alone is an
invisible signal; together they become the topic of the moment. trendsonar exists to catch
that moment: it reads what is published on a theme, keeps every article read in full with
its theses, and lets a trend surface when enough independent sources converge, even if the
first of them are old. It is not a news feed: the latest news is noise unless it joins a
pattern. This holds for every profile.

**How v2 applies it.** What a trend is, is decided in code BEFORE the writer is called: the
`similar` step compares each thesis of the week with every stored thesis, a model judges
the closest pairs, and a **trend is a subject carried by at least
`pipeline.min_sources_per_trend` (3) distinct sites, press releases excluded, with at least
one article published before the window** — counted in Python. The writer only develops
those subjects; it never counts and never decides. An article is judged on its full text,
never on its title and RSS summary — titles are written to be clicked; a text under
`min_article_chars` (1,500) is a brief, not an article.

**Founding incident.** On 2026-06-24, the local-ai digest wrote: « L'orchestration
multi-modèles, illustrée par le système Fugu de Sakana AI [8], pointe vers un avenir où la
performance locale ne dépendra plus d'un seul modèle massif » ("Multi-model orchestration,
illustrated by Sakana AI's Fugu system [8], points to a future where local performance will no
longer depend on a single massive model"). One citation, one source, and the next paragraph
spoke of "this trend". The reader only discovered it by opening the article. Analysis of the
archive showed it was no accident: out of 177 trend claims, 23 rested on fewer than two
distinct sources and 11 cited none. Hence, in v1, the `grounding` node; in v2, trends counted
before writing (see `docs/v1-history.md` for the v1 check).

The central idea: deploy the best open-weight model available for each task, not a frozen stack.

## Reference setup

Every measurement in this file (VRAM footprints, speeds, context sizes) comes from one
reference machine:

- OS: Ubuntu 26.04
- GPU: RTX 3090 Ti, 24 GB VRAM
- Inference: Ollama (localhost:11434)
- Models: the ones named in `settings.yaml` (`model_filter`, `model_synthesize`,
  `model_embed`); `ollama list` shows what is installed

On another card, re-measure before trusting a number (see « Models & VRAM »);
`ollama.num_ctx_synthesize` is the first knob to lower on a smaller card.

**Default rule: local open-weight models through Ollama.** The pipeline is built for them, the
shipped settings use them, and model recommendations (which local model to run, VRAM fit) are
about open-weight models only — never suggest a closed model as the reader's setup.

**Two cloud uses, both switches, both off in the shipped settings** (relaxed by the maintainer
on 2026-12-02; until then the rule was absolute with the audit as its single exception):

- **The `audit` node** has the digest reread by a frontier model to say whether it can be
  trusted. It challenges the digest, never produces it: `audit.enabled` (`false` makes the node
  absent from the graph), the digest is identical with or without it (it can neither edit nor
  block it), and its findings are never fed back into the synthesis automatically.
- **The Claude backend** (`llm.backend: claude_code`, or `run --llm claude:<model>`,
  `src/trendsonar/llm.py`) sends EVERY LLM call — analysis, similarity judge, writing — to
  ONE Claude model through headless Claude Code (`claude -p`) on the maintainer's own
  subscription. Its purpose is to measure what a frontier model makes of exactly the same
  pipeline (same articles, same prompts, same code) against the local 27B; the maintainer
  compares two newsletters per profile, local `qwen3.8:27b` and `--llm claude:sonnet`.
  Embeddings (bge-m3) stay on Ollama. The call is isolated like the audit's (empty temp dir,
  `--safe-mode`, no tool, one turn, our system prompt, API keys removed from the environment
  so the subscription pays). Ollama options (`num_ctx`, thinking) do not apply; JSON mode
  becomes an instruction plus `clean_json`. Analyses and judge calls run `analysis.workers`
  (4) at a time under Claude, one at a time under Ollama. Terms: subscription login is for
  one's own use — digests sent to others need the API. With `machine_inventory`, the
  inventory still describes the reader's local models. **A Claude run never touches the
  local history**: it reads and writes its own database and archive, `<profile>--<model>`
  (`Paths.data_suffix`, e.g. `local-ai--sonnet`), seeded on first use from the local
  database — first migrated to v2 (`store.init_db`), then copied (SQLite backup API) with
  everything a model produced wiped: the analysis columns of `articles` (`MODEL_COLUMNS`),
  `thesis_vectors`, `similarity_links`, `digest_audits` (`MODEL_TABLES`). Then
  `trendsonar backfill --profile P --llm claude:<model>` analyses the history with that
  model. The seed is built in a temp file and renamed (a half-wiped copy must never pass for
  a finished one); the archive is not copied. **The seed happens once** (`use_model_data`
  returns as soon as the target exists): afterwards the Claude database only receives what
  its own runs collect, so `--no-collect` under Claude reads the Claude database's week, not
  the local one. Origin: the review of 2026-12-02 — every LLM
  output is cached and reused by later runs, so a Claude run on the shared database would
  leave local digests built on Claude analyses. A refusal on one article
  (`ClaudeAnswerError`) leaves that article unanalysed or unjudged (retried next run); it
  never stops the node, unlike a lost login or a usage limit. The digest header names the
  model.

## Tech stack

- **Python 3.12+** managed through `uv` (python3-venv absent on Ubuntu 26.04)
- **LangGraph** (linear StateGraph) and **langchain-ollama** (ChatOllama)
- **Ollama**: `model_filter` (analysis and similarity judge), `model_synthesize` (digest),
  `model_embed` (bge-m3, one vector per thesis through `/api/embed`)
- **feedparser + httpx**: RSS collection; **trafilatura**: local full-text extraction
- **SearXNG** (optional, `search.enabled`): complementary search, local Docker instance
  driven by the user unit `searxng-trendsonar.service` (`deploy/searxng/`)
- **Claude Code** (optional): the Claude backend and the audit's default backend
- **SQLite**: one database per profile (`<data>/db/{profile}.db`), see « Storage »
- **APScheduler**: troubleshooting daemon mode only (`digest.schedule_hour`, `digest.timezone`)
- **systemd user timers**: one timer per profile; `deploy/systemd/` ships a template service
  and example weekly timers (Mon security, Wed general-ai, Fri local-ai, 07:00)
- **Delivery**: `delivery.method` — `smtp` or `file` (the shipped default)

## Pipeline

```
Preliminary check — Ollama answers (wait up to 5 min at boot) and model_filter,
                    model_synthesize, model_embed exist (Claude backend: the `claude` binary
                    and model_embed)? otherwise: alert email + exit 1
    ↓ collect      — window (store.window_start); every RSS entry published inside it,
                     capped per source after the window filter (most recent first);
                     + SearXNG results if search.enabled                    → report §1
    ↓ clean        — each new article downloaded and read once (cache in `articles`);
                     status ok/short/paywall/empty/blocked/failed/refused/duplicate;
                     exact duplicates only; NO relevance filter; then `week` = every
                     status-ok article of the window FROM THE DATABASE       → report §2
    ↓ analyse      — per article not yet analysed: summary, 1-4 theses with a quote
                     checked word for word, themes, kind (model_filter, JSON, no thinking);
                     one bge-m3 vector per thesis; stored                    → report §3, §4
    ↓ similar      — each week thesis vs every stored thesis (cosine), the closest judged
                     by model_filter (same_claim/same_object/contrary/unrelated, cached);
                     subjects; trends counted in Python                      → report §5
    ↓ regulatory*  — verified deadlines (box + text for the writer). No LLM.
    ↓ digest       — one call (model_synthesize, thinking) for the trends, October tone;
                     no trend → one chrome line, no call                     → report §6
    ↓ check        — every figure of the digest in the cited article's full text  → §6
    ↓ accounts*    — signals on the companies of accounts.yaml, from the collected entries
    ↓ audit*       — cross-examination by a frontier model                   → report §7
    ↓ render       — email body + full report (report.py), from the state
    ↓ send         — smtp (report attached) or file; archive; meta.last_sent

* regulatory / accounts only for profiles declaring the feature
* audit only if settings.yaml > audit.enabled — otherwise absent from the graph
Report §8 = run log and errors. The tallies of every step head the report and the email.
```

The graph is strictly linear (`src/trendsonar/graph.py`): even with nothing collected the run
reaches `send` — the email always explains itself. The state is `WatchState`
(`src/trendsonar/state.py`); its keys per node are listed in `docs/architecture.md`.

**Window.** `start = min(run_date − 7 days, last_sent)`, never earlier than `run_date − 21
days` (`store.window_start`, `WINDOW_DAYS`, `WINDOW_MAX_DAYS`); `last_sent` is the date of
the last successful non-dry-run, non-alert delivery (`meta`); absent = `run_date − 7`. An
article is in the window when its publication date (feed date, or the collection time when
the feed gives none: `date_known = 0`) is `>= start`. A failed weekly run therefore loses no
week. `run --no-collect` reads no feed and works on the week already stored (to compare
models on identical articles).

**Statuses (clean).** Final (never downloaded again): `ok` (cleaned text ≥
`pipeline.min_article_chars`, text kept), `short`, `paywall` (teaser detected,
`fulltext.is_teaser`), `empty` (nothing extractable, 404/410), `blocked` (401/402/403/451),
`duplicate` (same canonical URL — `search.canonical_url` — or same sha256 of the normalised
text as an article already in the base or earlier in the run; `duplicate_of` set). Retried
next run: `failed` (network, 5xx and other HTTP errors), `refused` (non-public address). Only `ok` keeps its text.
Two different articles on the same story are both kept.

**The steps in a few rules** (details, state keys and report sections:
`docs/architecture.md`):
- **analyse** (`analysis.py`, `nodes/analyse.py`) — one call per article (first 20,000
  characters): `summary` (2-3 sentences, digest language), 1-4 `theses` (what the author
  ASSERTS, about one object, general enough to be met again — the similarity step's quality
  rests on these rules of `ANALYSIS_PROMPT`), each with a `quote` copied word for word,
  `themes`, `kind`. Checked without a model: `quote_ok` (`fulltext.verified_sentences`); a
  summary sentence or thesis holding a figure absent from the article is dropped. Invalid
  JSON → one retry, then `analysis_report.failed`, retried next run.
- **similar** (`similarity.py`, `nodes/similar.py`) — cosine shortlist
  (`similarity.candidates` 6, `similarity.min_cosine` 0.62, calibrated 2026-12-05) against OTHER
  articles of any date; one judge call per week article (`same_claim`, `same_object`,
  `contrary`, `unrelated`), each pair judged once; a subject = one week thesis + its linked
  candidates, merged only when two week theses make the **same claim** — never through an
  old article, never on a mere `same_object` link (first real run, 2026-12-05: chained
  `same_object` links put KV cache, engines, MCP and API security under one heading); trend
  rule above, strongest first, `similarity.max_trends` (3). The writer gets each subject's
  anchor thesis and its heading restates it. Only vectors of the week's size are compared
  (another `model_embed` gives another size).
- **digest** (`nodes/digest.py`) — the trends' articles in publication order, numbered [N],
  with summaries, theses and verified quotes (≤ 8 per trend, 40,000 characters); prompt from
  the reader brief, the inventory and the calendar. One `## ` section per trend whose heading
  states the thesis (no global title, no date): what it is, how it settled in from the
  oldest article to the newest, counterpoints, what it changes for the reader. Every fact
  with its [N]; no meta talk (counts, thresholds, "the material"). Tone: the October 2026
  digests (local-ai, 2026-10-16).
- **render / send** (`report.py`, `nodes/render.py`, `nodes/send.py`) — email: digest,
  figures box, problems of the run, feature boxes, audit summary, tallies, then the
  newsletter within ~60 KB (beyond it, linked titles), the whole body under 90 KB
  (`EMAIL_MAX_BYTES`: Gmail clips past ~102 KB — the first general-ai run made 118 KB). The
  digest is followed by its numbered sources (email, report and `.md`). A Claude run names
  its model in the subject. The full report is attached (`report-<profile>-<date>.html`)
  and archived in `<data>/reports/<profile>/` with `<date>.html` and `<date>.md`;
  `<date>-force-HHMM` for dry-runs and forced runs when the day's email exists (on
  2026-09-07 a validation run overwrote the digest the user had read).

## Storage

`src/trendsonar/store.py`, one SQLite file per profile (`<data>/db/<profile>.db`, plus
`<profile>--<model>.db` per Claude model): `articles` (every article met, id =
sha256(url)[:16]: collection columns, status, length, text hash, `duplicate_of`, the full
text for `ok` only, then the analysis columns `summary`, `theses` JSON
`[{text, quote, quote_ok}]`, `themes`, `kind`, `analysis_lang`, `analysis_model`,
`analysed_at`), `thesis_vectors` (one bge-m3 vector per thesis), `similarity_links` (judged
pairs with cosine and verdict), `meta` (`schema_version` = 2, `last_sent`), `digest_audits`
(unchanged since v1). Which node reads and writes which table: `docs/architecture.md`.

**Where vectorisation happens** (the maintainer asked for it to be written down): only in
`analyse_rows` (`nodes/analyse.py`, shared by the `analyse` node and `trendsonar backfill`),
right after each article's analysis — `analysis.embed_texts` posts the thesis texts to
Ollama's `/api/embed` (`ollama.model_embed`), normalises each vector (float32) and
`store.save_vectors` writes them. `similar` only READS vectors (cosine = dot product); it
never embeds. Verdicts are cached, so a later run pays only for new pairs.

**Migration from v1** (`store.init_db`, idempotent, called by collect, send and backfill):
a database with `articles_corpus` and no `schema_version` is copied to
`<name>.db.v1-backup` (never overwritten); its rows read in full (`fetch_status = 'ok'`,
text ≥ `min_article_chars`) become status `ok`; the v1 tables are dropped (`V1_TABLES`);
`schema_version = 2` — one transaction. Rows never read in full are not migrated (read again
if they come back). **Without a backfilled history nothing can "come back"**: run
`trendsonar backfill --profile P` once after the migration (oldest first, committed article
by article, resumable, `--limit N`).

## Resilience contract

An unattended agent must never lose a week silently:
- Each node wraps its body in a `try/except`: a failure degrades the run, it does not kill it.
  The error goes into `state["errors"]` and a ❌ line into `state["run_log"]`.
- There is no "seen" state any more: **the window and the article cache decide** what a run
  covers. Since `last_sent` moves the window, "retried next run" is made true explicitly
  for 21 days (`WINDOW_MAX_DAYS`): failed or refused downloads published in the last 21
  days are downloaded again even when no feed lists them (`store.retry_candidates`); a feed
  that failed is read from its first missed day once it answers (`meta.feed_failures`, one
  per-source cap per week covered); every unanalysed article of the last 21 days is
  analysed; theses without vectors are embedded again (any date). An article read for the
  first time this way but published before the window **joins the week** (else it reached
  the memory but never a newsletter). A lost Claude login or usage limit stops the analyses
  (`analysis_report.stopped`), the rest wait for the next run. A judge failure leaves the
  article unjudged; a similarity failure costs the trend section, never the newsletter. A
  failed, stopped or incomplete analysis or similarity step never reads as a quiet week
  (`rp_no_trend_incomplete`, `rp_trend_failed`).
- `meta.last_sent` moves only after a **successful, non-dry-run, non-alert** delivery: a
  failed run widens the next window (up to 21 days) instead of losing a week. A dry-run
  delivers nothing and moves nothing.
- A degraded email (no trend, writing failed, nothing collected) is still sent, with the
  tallies, the run log and the errors: an empty email must always explain itself.
- Sending is retried 4 times over ~8 min (`SEND_RETRY_DELAYS_S`), except on an authentication
  refusal; SMTP timeout 30 s; the TLS context verifies the certificate. A definitively failed
  send makes the service exit with an error (`systemctl --user --failed`). Origin: on
  2026-10-12, DNS dropped during the security run, the digest went to the bin with no further
  attempt and the service ended « OK ».
- `main.py` prints the full log at the end of the run — the email, rendered before `send`,
  cannot display the `send` line.
- Last safety net in `main.run`: an exception outside the nodes (or while seeding a Claude
  database) sends a « ❌ Run interrupted » email with the end of the trace, and the service
  exits with an error. An impossible archive (disk full) never prevents the send.
- An alert path that never runs must have a test (`tests/test_main_alert.py`): on 2026-10-07
  the « model not found » email had crashed on a `NameError` since 09-07.

## Actual code structure

```
src/trendsonar/       # The package (`trendsonar` command, `python -m trendsonar`)
  main.py            # CLI: run|check|init|configure|backfill|daemon|audit-report, --home;
                     # preflight, alerts, backfill
  graph.py           # The linear LangGraph pipeline
  state.py           # TypedDicts: Article, LogEntry, WatchState
  store.py           # v2 storage: schema, v1 migration, window, articles/vectors/links/meta
  analysis.py        # Analysis prompt, model-free checks, bge-m3 embeddings, cosine
  similarity.py      # Candidates, judge prompt, subjects, trend ranking (pure logic)
  report.py          # The full step report and the email body (pure renderers)
  llm.py             # Ollama or Claude Code per call; per-model databases and their seed
  reader.py          # The reader brief (reader.yaml): validation, text for the prompts
  configure.py       # `trendsonar configure`: interview that writes the reader brief
  sources.py         # Its sources step: proposals, search, feed discovery, sources.yaml
  chrome.py, i18n.py # Reader-visible labels in the digest language; translate-once cache
  paths.py           # --home > TRENDSONAR_HOME > checkout > XDG
  config.py          # Profile loading + validation (ConfigError), FEATURES
  audit_report.py    # Audit ratings over time (CLI, read-only) — input of /audit-review
  nodes/
    collect.py       # Window, RSS fetch and normalisation, per-source cap, search call
    search.py        # SearXNG: parsing, dates, canonical URLs, false multiples
    clean.py         # Download once, statuses, exact duplicates, the week from the database
    fulltext.py      # Download, trafilatura extraction, cleaning, teaser rule, length gate,
                     # public-address guard, verified_sentences
    analyse.py       # analyse node + analyse_rows (shared with backfill): analyses, vectors
    similar.py       # similar node: candidates, cached judge calls, subjects, trends
    digest.py        # The writer: one call for the trends, or one line
    check.py         # Figures check node (grounding.check_figures)
    grounding.py     # Figures helpers: check_figures, figures_not_in, render_figures
    synthesize.py    # Helpers: digest_language, machine inventory, Markdown→HTML, run log
    render.py        # Email body + report from the state, before send
    send.py          # smtp|file, report attached, archive, last_sent
    audit.py         # Cross-examination by a frontier model (optional)
    accounts.py      # Signals on followed companies (feature accounts)
    regulatory.py    # Verified regulatory deadlines (feature regulatory)
  examples/config/   # settings.yaml + .env.example, copied by `trendsonar init`

<config>/            # settings.yaml, profiles/{name}/, .env (see « Configuration layout »)
<data>/db/           # SQLite per profile (+ per Claude model, + .v1-backup after migration)
<data>/reports/{profile}/   # {date}.html, {date}-report.html, {date}.md; tests -force-HHMM
deploy/systemd/      # trendsonar@.service template + example weekly timers (wait for
                     # Ollama done in Python: ordering after ollama.service is impossible)
deploy/searxng/      # Local SearXNG instance: settings.yml, systemd unit, README
.claude/             # Versioned working method: /feature and /audit-review skills,
                     # implementer and reviewer agents, pre-PR gate hook
```

`/config/` and `/data/` are git-ignored: a checkout can serve as its own home without its
configuration or data ever being committed.

## Configuration layout

Nothing in the code assumes the repository's own config, its folder, or a profile name, and
the repository ships no live configuration: `trendsonar init` copies the example
`settings.yaml` and `.env.example` from `src/trendsonar/examples/config/` (it never
overwrites a non-empty folder). No example profile ships: a profile is written for its reader
(`reader.yaml`), and one written for someone else gives digests tuned for someone else;
`trendsonar configure` interviews the user and writes it. The code installs as a command:
`uv tool install --editable <checkout>` (a `git pull` then updates it; without `--editable`,
`uv tool install --reinstall` after every update).

**Where.** `src/trendsonar/paths.py` resolves the config and data folders once per run, first
match wins: `--home DIR` → `$TRENDSONAR_HOME` (both mean `DIR/config` + `DIR/data` +
`DIR/.env`) → the current directory if it holds `config/settings.yaml` (+ `./.env`) →
`~/.config/trendsonar` + `~/.local/share/trendsonar`, following `XDG_CONFIG_HOME`/
`XDG_DATA_HOME`. A non-existent explicit home fails instead of falling back. Nodes reach
files only through `profile_paths(profile)`. `tests/conftest.py` points the XDG folders at a
sandbox and unsets `TRENDSONAR_HOME` (a test database once landed in
`~/.local/share/trendsonar`). **`.env`** is read from the resolved configuration only
(`Paths.dotenv`), never by python-dotenv's upward search; variables already set win.

**What.** A profile folder holds `profile.yaml` (identity), `sources.yaml`, `reader.yaml`
and the data files of its features:

```yaml
# profile.yaml
display_name: "Local AI"          # email header; default: the folder name
language: en                      # optional, overrides settings > digest.language
features: [machine_inventory]
email: {subject: "Local AI — {date}", recipient: "you@example.com"}   # recipient required for smtp
```

`FEATURES` in `src/trendsonar/config.py`: `accounts` (node, `accounts.yaml`), `regulatory`
(node, `regulatory_calendar.yaml`), `machine_inventory` (the writer's prompt gets the
machine's models). **Never test a profile name in code** — that is what `features` replaced.

**Validation.** `load_profile` checks structure — required keys, types, known features and
delivery methods, the reader brief's keys and types, a `prompts.yaml` left in the folder —
and raises `ConfigError` listing every problem with its file. `run` prints it and exits 2,
without an email. A declared feature whose data file is missing is a warning: the node
reports it at run time and the digest still goes out. `trendsonar check` (all profiles, or
`--profile X`) runs the same validation plus the SMTP variables and one attempt at Ollama and
its models (the embedding model included, with either backend); exit 0 means ready.

**The reader brief.** A profile carries no prompt. `reader.yaml` says who reads (`reader`),
the `domain`, the `signals`, the `noise`, the `focus` (what the reader looks for inside an
article), the `implication` every trend must answer; optionally `coverage` (for the audit),
`tone`, and older keys (`too_broad`, `also_relevant`, `angles`, `threshold`) still accepted.
In v2 the analysis reads `reader`, `domain`, `focus` (priorities among details, never a
filter); the digest reads `reader`, `domain`, `focus`, `implication`, `tone`; the audit reads
`reader`, `signals`, `noise`, `coverage`. Every generic rule (doctrine, structure, rigor)
lives in the package prompts, never in the user's file. Brief text inserted into a template
goes through `str.format` values (never parsed for braces).

**Settings made explicit:** `ollama.num_ctx_synthesize` (32,768), `pipeline.min_article_chars`
(1,500), `pipeline.min_sources_per_trend` (3), `pipeline.max_articles_per_source`,
`analysis.workers` (4, Claude only), `similarity.candidates` (6), `similarity.min_cosine`
(0.62), `similarity.max_trends` (3), `digest.timezone` (daemon mode). Delivery: `smtp` (host,
port, `security: starttls|ssl`; credentials `EMAIL_SENDER`/`EMAIL_PASSWORD`; host and port
read before the retry loop) or `file`.

## Profiles

Each profile = `<config>/profiles/{name}/` with `profile.yaml`, `sources.yaml` (a
**hand-curated** list of RSS feeds plus 3 to 5 `search_queries` for SearXNG) and
`reader.yaml`. Report section 1 names the sources in error and those that deliver nothing in
the window: that is the signal to repair or remove a feed (audit of 2026-10-07: 13 dead or
mute feeds out of 108). `deploy/systemd/` has example timers named security, general-ai,
local-ai, to rename freely. `tests/fixtures/reader-local-ai.yaml` is the local-ai brief used
by the tests; it is not shipped.

**Lessons for writing a profile:**
- **Describe the interest from what the reader actually wants, never from a proxy.** A
  business-watch profile once derived its priority market from a prospect list dominated by
  one sector: its first digest talked about nothing else.
- **Two sections of one outlet are one source.** Give feeds of the same outlet the same `name`
  in `sources.yaml`: the similarity step counts sites by `source` name.
- **Unreliable feed summaries.** `ignore_summary: true` on a source makes its summary ignored
  (the RSS excerpt is only read by `accounts` in v2). The WordPress mention « L'article … est
  apparu en premier sur … » is stripped from all summaries.

## Configurator (`trendsonar configure`)

An interview that writes a profile's `reader.yaml` (and `profile.yaml` for a new one),
`src/trendsonar/configure.py`. Origin: the maintainer — a badly written profile gives bad
digests, so the tool must challenge the description until it is precise.

- **One model call per round** (`model_synthesize`, no thinking, JSON): it drafts the brief,
  scores six dimensions 0-10 on one anchored rubric (reader, scope, signals, noise, focus,
  implication), says whether the subject is too narrow to ever show a trend, and writes a
  question per weak dimension.
- **The code decides**: precision = weighted mean (signals 2, reader and scope 1.5, others 1),
  ready at ≥ 7 with no dimension under 5 and not too narrow; next question = widen first,
  then the largest weighted gap. A model asked for an overall grade drifts.
- **The draft holds only what the user said or accepted**, in their own words. The "be
  demanding" rubric anchors are deliberate (the first rubric gave 9/10 without a question).
- **Language** asked first; `MESSAGES_EN`/`MESSAGES_FR` built in, others translated once.
- **Writes only a valid brief** (`validate_reader`), keeps `reader.yaml.bak`, never touches an
  existing `profile.yaml`. Ctrl-D cancels. Prompts go as a message list (a bare string
  reached `--llm claude:*` split into characters). Refining keeps `CARRIED_KEYS`.

**Sources step** (`src/trendsonar/sources.py`, after the brief, or alone with `--sources`): the
model proposes outlets and queries; with search on, short discovery queries (categories
news+general, a year) give candidate HOSTS; each candidate's feed is found on the page or at
the usual paths, every request through `_check_request` (public addresses only), silent > 90
days dropped, five latest titles shown, Enter keeps; feeds the model marks `off_topic` are
shown last, Enter refuses. **The user qualifies sources, never the model.** Measured on
2026-12-03: the model's own list gave 1-2 working feeds out of 15; news+general search found
7 working specialist feeds out of 40. Freshness reads the entry's own dates (`_entry_date`);
an existing file is kept as `sources.yaml.bak`. (The v1 "check on real articles",
`--validate`, is gone with the filter: `docs/v1-history.md`.)

## Optional features: accounts and regulatory

Both are **deterministic, no LLM**, declared in `profile.yaml > features`, each with its data
file in the profile folder.

**`accounts` — signals on followed companies** (`nodes/accounts.py`, `accounts.yaml`). A box
in the email, absent if there is nothing: fundraisings, acquisitions, appointments,
difficulties or new funds concerning a company of the list. **The only assumed exception to
"no news tracking"**: an event on a specific company is the moment to get in touch.
- **Deterministic, no LLM.** An LLM asked whether an article concerns an account ends up
  finding one.
- It examines `articles_raw` (= every entry collected in the window, with its RSS excerpt).
- Name or alias as a whole word, case- and accent-insensitive, **plus** a trigger word,
  **plus** a context word (`context:`) for names that are common words and ubiquitous actors.
- Article less than `max_age_days` old (21 by default); unreadable date → ignored.
- `accounts.yaml > settings`: box `title`, `extra_triggers`, `max_age_days`, `max_signals`.
- Keep public actors (agencies, regional authorities) out of the list. The file holds
  **company names only** — never people, emails or notes.

**`regulatory` — verified deadlines** (`nodes/regulatory.py`, `regulatory_calendar.yaml`). A box
with upcoming application dates and a countdown, plus those just passed. **An application
date is read, never inferred**: each entry carries `date`, `text`, `what` and `source` (the
URL of the official text where the date was read). A half-readable file is refused whole. The
same calendar goes to the writer (`regulatory_prompt`), so it dates an implication without
guessing. Kept up to date by hand (the EUDR has been postponed twice).

## Models & VRAM

**Fundamental constraint:** `VRAM = model weights + KV cache`. The KV cache is pre-allocated
at `num_ctx` when the model loads. On the reference RTX 3090 Ti (24 GB):

| num_ctx | 27B KV cache | 27B total | Result |
|---|---|---|---|
| 8,192 | ~1.2 GB | ~16 GB | ✅ fast, but risk of exhaustion with thinking |
| 32,768 | ~4.5 GB | ~19.5 GB | ✅ optimal — all in VRAM, ~30 tok/s |
| 131,072 | ~18 GB | ~33 GB | ❌ RAM overflow → 4 tok/s |

**The estimate does not replace the measurement.** Same advertised size, same `num_ctx`
32,768:

| Model | Measured footprint | Placement | Measured on |
|---|---|---|---|
| `qwen3.6:27b` | 25 GB | 88% GPU / 12% CPU, overflow | 2026-09-04 |
| `qwen3.8:27b` | 17 GB | 100% GPU | 2026-09-06 |

Always check with `ollama ps` after the first load: the PROCESSOR column tells the truth.

**Choice per step** (the source of truth is `settings.yaml`):
- **analyse** and **similarity judge** — `model_filter` (`qwen3.8:27b`), `reasoning=False`,
  JSON mode, `num_ctx` 16,384, temperature 0, one call per article. (v1 measured the 9B as
  unstable when it scored in batches: `docs/v1-history.md`.)
- **digest** — `model_synthesize` (`qwen3.8:27b`), thinking on, `num_ctx`
  `ollama.num_ctx_synthesize` (32,768), temperature 0.3; the material is capped at 40,000
  characters so input, thinking and answer fit.
- **embeddings** — `model_embed` (`bge-m3`), required since v2 (the preflight checks it).

**Model selection rule:** never choose on weight size alone. Check that `weights + KV cache
for the target context ≤ VRAM − 1 GB` (23 GB on the reference card).

**Machine inventory (feature `machine_inventory`).** The writer's prompt receives the
machine's real models (`ollama list` through the local API, plus the configured ones,
`synthesize._local_inventory`). Without it the model guesses the reader's setup and gets it
wrong: on 2026-09-10 a digest advised « si tu tournes qwen3.6:27b » four days after the
switch to qwen3.8:27b — a sentence written by qwen3.8:27b itself. The figures of the
inventory are accepted by the figures check (`prompt_context`).

## Full-text reading (clean node)

- Download and main-text extraction by **trafilatura** — local, no LLM, no external service.
  An exponent right after a number (`2<sup>10400</sup>`) is kept as `2^10400`. Before calling
  a page `short`, it is extracted again with `favor_recall` and the longer text is kept.
- `clean_extracted` removes page chrome (GitHub session banners, the Nature JavaScript box, a
  French cookie banner, The Decoder's trailing subscription box).
- **Teaser rule** (`is_teaser`, status `paywall`): a marker (« Continue reading with »,
  « Réservé aux abonnés »…) counts only in the last 300 characters, or anywhere in a text
  shorter than twice the minimum — French outlets badge inline "read also" links « Réservé
  aux abonnés » inside FREE articles.
- **Length gate**: only a cleaned text ≥ `pipeline.min_article_chars` (1,500) is `ok` — same
  threshold for every source and profile. Measured 2026-11-30: median article 5,200
  characters; 72–81% of articles tried reach 1,500; 400-1,500 were briefs and release notes.
- **Never a written excerpt.** The model's summaries and theses are checked, not trusted:
  quotes word for word, figures against the text (a 9B once turned « recently departed
  employee » into « employé décédé récemment »).
- **Only public addresses are fetched** (`check_public_url`, a request hook on every hop
  including redirects): non-http(s) URLs and hosts resolving to loopback, private,
  link-local, shared, reserved or multicast addresses (IPv4 in IPv6 included) are `refused`,
  **retried** next run — a machine whose DNS answers private "fake" addresses would otherwise
  lose every article for good. DNS rebinding between check and connection is not caught.
- **`short` is tied to the threshold in force when it was set**: lowering
  `min_article_chars` later does not resurrect it (the text is not kept). A `--dry-run` also
  fills the article cache.

## Figures check (check node)

For each line of the digest that cites articles, every number written must be found in the
full text of at least one cited article (`grounding.check_figures`, since 2026-10-15).
Deterministic, no LLM. Deliberate asymmetry: on the digest side only clean numbers (no dates,
versions, identifiers, years, integers under 10); on the article side any writing (« 1,5 »,
« 1.5 », « 1 500 », « 2.3bn »). A line citing an article without full text is not checked.
Figures the prompt itself supplies (inventory, instructions) are accepted (`prompt_context`):
until 2026-11-20 almost every local-ai digest flagged « 3090 », « 24 » or « 27 ». Orange box:
a missing figure may be a unit conversion. Principles that stand from v1:
- **It flags, it never censors.** Removing a sentence an LLM wrote damages the prose around it.
- **The check must be finer than what it checks, never the reverse.** A box that contradicts
  a correct digest destroys trust in both. When in doubt, stay silent.

The trend-vocabulary check of v1 is gone: the similarity step decides trends before writing
(its design and incidents: `docs/v1-history.md`).

## Cross-examination of the digest (audit node, optional)

A frontier model with web access rereads the digest and scores six criteria out of 10:
factual grounding, over-interpretation, representativeness, source diversity, neutrality, and
clarity for a new reader (kept out of `overall`, which stays the judgment of trust). Scores
go to `digest_audits`: the question is not "is this digest good" but "is the local setup
improving". Disabled in the shipped settings; skipped on a week without a trend (nothing was
written from articles).

- **The judge**: `claude-opus-5-5`, effort `high` set explicitly, `max_tokens` 32,000 (its
  thinking counts as output). It receives the digest, the synthesis instructions as sent
  minus the material (`synthesis_instructions`), the figures check and what it covered, and
  for each cited article **what the writer received** (`brief`: summary, theses, quotes) next
  to its full text capped at 8,000 characters (`MAX_FULL_TEXT_CHARS`), plus
  `pipeline_description(settings)` — how v2 works and which checks are deliberately lenient
  and why (otherwise it proposes undoing them).
- **Two backends** (`audit.backend`): `claude_cli` (default) — `claude -p` on the user's
  subscription, isolated (empty temp dir, `--safe-mode`, `--setting-sources ""`,
  `--strict-mcp-config`, `--tools WebSearch` only, our system prompt,
  `--no-session-persistence`; **not `--bare`**, which ignores the subscription login;
  `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` removed from the child's environment). The login
  expires about monthly and use does not extend it: 10 days before, the audit warns in the
  report; then `/login`. `api` — the Anthropic SDK (`uv sync --extra audit`), billed to a
  Console organization (never to a claude.ai plan). Subscription terms: one's own use only.
- Measured in v1 (2026-11-27, general-ai): 101-201 s, 265,000-313,000 input tokens, $1.29-1.71
  at API list price (not billed under `claude_cli`). Pricing lives in `settings.yaml`.
- **Contract:** the audit can neither modify the digest nor prevent it from being sent; any
  failure lets the digest through with a ⚠️ line and an entry in `errors`. Its findings are
  never fed back automatically: `trendsonar audit-report [--details]` and the
  `/audit-review` skill read them and propose fixes through `/feature`.
- `docs/score-experiments.md` records every attempt to raise audit scores (v1 era). Read it
  before changing the prompts or the checks.

## Complementary search (SearXNG, optional)

RSS feeds are a fixed list: they cannot say whether a topic is seen **elsewhere**. With
`search.enabled`, `collect` sends the profile's `search_queries` to a local SearXNG instance
(`deploy/searxng/`); kept results become ordinary articles (`origin = 'search'`). **The goal
is the diversity of independent sources, not freshness.** Disabled in the shipped settings;
instance absent → ⚠️ line, error in the report, run continued. Image pinned to a version at
least two weeks old.

What measurement imposed (2026-10-07): category `news` only (`general` gave SEO listings and
undated results); relative dates in Bing News `metadata` (« 3 hours ago ») are interpreted to
the day; **source name = root domain** (subdomain for shared hosts like Substack, Medium) —
the name the similarity step counts, never "SearXNG". **False multiples**, the real
difficulty: `select_articles` applies canonical URL, exclusion of social networks and msn.com,
of press-release URL patterns, of domains already covered by the feeds, **same story**
(Jaccard ≥ 0.3 on title words between search results), then one article per domain, 15 at
most. Every result kept or rejected, with its reason, is in report section 1. Upstream
engines suspend themselves; the log lists them.

## Measurements (v2)

First real runs, 2026-12-05, reference machine (week from 2026-11-28; database = the v1
history migrated then backfilled).

- **Calibration of `min_cosine`** (Sonnet theses, bge-m3): pairs the judge called
  `same_claim` sit at cosine 0.64–0.86; under 0.62 only pairs that share a field, not an
  object → 0.62.
- **Backfill**: local qwen3.8:27b ~7 s per article (local-ai 222 articles in 26 min,
  general-ai 442 in 63 min); Sonnet, 4 workers, ~2 s per article (220 in 7 min).
- **local-ai, Sonnet** (77 articles, 52 newly ok): analysis 175 s (282 theses), similarity
  159 s (978 stored theses, 819 candidates, 74 judge calls, 185 links, 54 subjects, 3
  trends), digest 43 s, audit 204 s; email 66 KB. Two audits: **6/10** overall both times
  (grounding 7–8, over-interpretation 6, representativeness 4, diversity 6, neutrality
  7–8, clarity 7). What the audits blamed: model sizes and limits lost in summaries (the
  favourable figure kept, the 32 GB requirement dropped), a catch-all first section, the
  corpus missing releases the reader needs (feeds, not the pipeline). Prompts adjusted
  after each (limits kept, attributions, decision facts in summaries; same-claim merge).
- **local-ai, local** (75 articles): analysis 1,106 s (210 theses — fewer than Sonnet's
  282), similarity 626 s (443 candidates, 63 calls, 78 links — less than half of Sonnet's),
  33 subjects, 3 trends; digest 67 s; check: 3 of 12 figure passages not found (Sonnet: 0).
- **general-ai, Sonnet** (219-article week): similarity 257 s for 775 week theses, 3,055
  candidates, 206 judge calls. The 5-hour subscription limit hit mid-run: 132 articles
  unjudged, the digest call refused — the email still went out with the newsletter and the
  errors, as designed. A whole Sonnet week (backfill excluded) costs ~0.8 M input tokens
  for local-ai and ~1.5 M for general-ai, plus ~0.3 M per audit: one profile per 5-hour
  window is the safe pace on a subscription.

## Git & contribution workflow

**This repo has no human review step.** Branch settings: PR required, 0 approvals required,
review thread resolution required, squash only, branch deleted after merge. No CODEOWNERS:
Claude is the review. The maintainer does not review PRs line by line.

Consequence: **quality rests on what is done before opening the PR.** Since
2026-10-07, a GitHub Actions CI (`.github/workflows/ci.yml`: pytest + `ruff --select F`)
runs on every PR — wait for it to be green before merging (`gh pr checks N --watch`).

**Shared working method: the `/feature` skill** (`.claude/skills/feature/SKILL.md`), to follow
for any feature or non-trivial change, in every session, local or cloud. Study, questions to
the maintainer, a plan they approve (the only point of human approval), sequential execution
by default or `implementer` subagents in isolated worktrees when the batches are disjoint,
review by the `reviewer` agent (fresh context, diff only), merge of `origin/main` (no rebase:
squash at merge time, no force-push), auto-merge PR. The `.claude/` folder is versioned for
that reason: in the cloud, `~/.claude/` is recreated at every session, only the repo persists.

The `.claude/hooks/pre-pr-gate.sh` hook (PreToolUse) refuses to create a PR if the branch does
not contain `origin/main`, is not pushed, or if pytest/ruff fail. It is the only point enforced
by the harness rather than by the instructions. The PR body says what was verified and how,
and what was not — it is the only trace of review.

```bash
git checkout -b claude/feature-name
# ... modifications, checks, commit ...
git push -u origin claude/feature-name
PR_NUM=$(gh pr create --title "..." --body "..." | grep -oP '\d+$')
gh pr merge $PR_NUM --auto --squash   # merges as soon as CI is green
```

If `--auto` answers "not mergeable" right after a push, GitHub is still recomputing mergeability:
wait 10 s and retry.

Dependabot PRs (`.github/dependabot.yml`, weekly on Sunday) do not merge by themselves: check
them from a Claude session (changelog, `uv sync`, a `trendsonar run`), then arm auto-merge.

## Tests

```bash
uv sync --extra test --extra audit   # installs pytest (and the optional audit SDK)
uv run pytest                        # a few seconds, fully offline
uvx ruff@0.14.0 check src tests --select F   # before every PR: would have caught the send_alert NameError
```

The tests cover **pure functions** and rare paths, with network and LLM simulated: store
(schema, v1 migration and backup, window), collect, clean (statuses, cache, duplicates),
full-text reading (chrome cleaning, teaser rule, length gate, public-address guard), analysis
and judge parsing, subjects and the trend rule, the digest material, the figures check, the
report and email renderers (escaping, budget, chrome and its fallback), delivery (attachment,
archive names, retries, `last_sent`), `main.py` alerts, the Claude backend and its seed,
SearXNG parsing (real captured response, `tests/fixtures/searxng_news.json`), audit,
accounts, regulatory, configuration, paths. `tests/conftest.py` really cuts the network — a
connection attempt fails with an explicit message instead of timing out.

Priority to regexes and parsing: these are the points that break silently without a
digest looking abnormal.

## Useful commands

```bash
# From the checkout (uv run manages the venv); installed with `uv tool install`, drop `uv run`
uv run trendsonar init                               # create ~/.config/trendsonar (settings only)
uv run trendsonar configure                          # interview → a new profile's reader.yaml
uv run trendsonar configure --profile local-ai --llm claude:haiku   # refine a brief
uv run trendsonar configure --profile local-ai --sources            # sources step only
uv run trendsonar check                              # validate config, Ollama, credentials
uv run trendsonar backfill --profile local-ai        # analyse the stored history (resumable)
uv run trendsonar backfill --profile local-ai --llm claude:sonnet   # same, Sonnet's own database
uv run trendsonar run --profile security
uv run trendsonar run --profile local-ai --dry-run   # whole pipeline, nothing delivered, last_sent unchanged
uv run trendsonar run --profile local-ai --force     # archive alongside if today's email exists
uv run trendsonar run --profile local-ai --dry-run --no-collect --llm claude:sonnet   # Sonnet, on its database's week
uv run trendsonar --home ~/ts-home run --profile security        # config in ~/ts-home/config
uv run trendsonar audit-report --details             # audit ratings over time

ollama list                                          # installed models
journalctl --user -u "trendsonar@*.service" -f       # systemd logs
journalctl --user -u trendsonar@local-ai.service -n 50
```
