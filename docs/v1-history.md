# trendsonar v1 — history of the pipeline replaced on 2026-12-05

**Why this file exists.** On 2026-12-05 the maintainer judged the v1 pipeline worse than the
digests of October 2026: too complicated, impossible to check by hand, data lost at every
step (title-similarity dedup, relevance-filter scores, one theme per article, spike/rise
counting over theme labels, background web pages, a letter split from its dossier), and
audit scores of 3-4/10. He decided a rebuild, "v2" (contract: `docs/v2-plan.md`; the
result: `CLAUDE.md` and `docs/architecture.md`), whose rule is that **every step produces a
report a human can verify**, and whose pipeline is collect → clean → analyse → similar →
digest → check → [audit] → render → send.

Removed with v1: the dedup node and the `seen_articles` state, the relevance filter and its
scores, the theme registry, families, `backfill-themes` and `draft-families`, the spike/rise
counting, the background context pages, the model notoriety rankings, the letter/dossier
split, the fact of the week, the digest memory, the trend-vocabulary grounding check and
`configure --validate`.

The project documents its incidents and measurements: they are why the code is the way it
is, and several lessons outlive the machinery they were learned on (the axis of a selection
is publication, never collection; a model must never read its own output back as evidence;
a check must be finer than what it checks; never a written excerpt). So nothing of the v1
`CLAUDE.md` is dropped: **below is its full text as it stood on 2026-12-05, verbatim**, minus
the "Git & contribution workflow" section, which `CLAUDE.md` keeps unchanged. Present tense
in it means "in v1".

Where to look:

| v1 section below | Status in v2 |
|---|---|
| Language | kept in `CLAUDE.md`; the count-box labels (`localized_labels`) went with the theme counts |
| Intent, Doctrine | doctrine kept; "fact of the week", the 12-week counting gap and the filter wording are v1 |
| Reference setup | kept; the Claude backend now seeds a v2 database and `trendsonar backfill` redoes the history |
| Tech stack, Pipeline, Actual code structure | replaced (v2 diagram, tables, modules) |
| Configuration layout, Profiles | kept, minus `model_rankings`, the filter roles of `signals`/`noise`/`threshold`, "marked seen" |
| Configurator | kept, minus the "Check on real articles" step (`--validate`, removed) |
| Optional features | kept; `accounts` now reads every collected entry of the window (no filter any more) |
| Models & VRAM | kept; the per-node choices changed (analyse/judge, digest) |
| Model notoriety and inventory | rankings removed; the inventory is kept |
| Tests, Useful commands | rewritten for v2 |
| Synthesis corpus selection, Digest structure, Digest memory, Theme registry | removed |
| Full-text reading | essentials kept (`clean` node); the history below |
| Grounding verification | only the figures check is kept (`check` node) |
| Cross-examination (audit), Complementary search | kept, shortened in `CLAUDE.md`; full v1 text below |

---

## Language

**This project overrides any shared parent rule** (for instance "code in English, comments in
another language"). Here **everything is in English**: code, comments, docstrings,
documentation, prompts, log lines (run-log summaries and error messages included), commit
messages and PR descriptions.

The one exception is **what the reader reads**, whose language is the user's choice:
`digest.language` in `settings.yaml` (`"en"` in the shipped examples, `src/trendsonar/examples/config/settings.yaml`).
A profile may override it with a `language:` key in its `profile.yaml`. `trend_digest` passes
`{language}` to the synthesis prompt (`digest_language()` in `src/trendsonar/nodes/synthesize.py`).
That covers the digest text AND its chrome (header, date, count box, section titles, boxes,
footer, default subject, alert emails), see « Email chrome ».

**Email chrome (since 2026-12-03).** Every reader-visible string the model did not write goes
through `src/trendsonar/chrome.py`: catalogs `CHROME_EN` (the reference) and `CHROME_FR`
(same keys and `{placeholders}`, tested), `chrome(profile)` for the digest language, and the
renderers take the catalog as `t` (English by default). Another language is translated ONCE
by the synthesis model (JSON, no thinking, prompt as a message list) and cached in
`<data>/i18n/chrome-*.json`; the helpers are shared with the configurator
(`src/trendsonar/i18n.py`). **The translation never costs a digest**: no model, bad JSON or a
lost placeholder gives English chrome plus a warning in `errors`, never an exception; the
outcome is memoised per process, and the alert emails and `send` read the catalog with
`translate=False` (no model call when Ollama may be what is down). **Run-log lines stay in
English** — technical diagnostics built by every node; only the run log's title, headers,
"Total" and "Errors" are chrome. Catalog values are plain text with plain `{name}` fields
(numbers formatted by the caller, no format spec), escaped before formatting (`html_text`).
Prompts stay English (the regulatory calendar's prompt text included). Origin: a French digest
opened on "Local AI Watch · 43 articles analyzed" — "otherwise it really does not look
professional", said the maintainer.
Theme and family labels in the count box are stored in English (the registry must stay
stable for the counts) and translated at display time by `localized_labels` — one filter
call for the labels not yet seen, answered as an object keyed by the original label (exact
keys only: a reordered list would put a count under another subject's name), cached in
`<data>/i18n/labels-*.json`, English on any failure. A Claude run has its own
`i18n--<model>` folder (`Paths.data_suffix`), like its database. The footer names the model
that wrote the digest (it said "Ollama" even under the Claude backend), and none on a
degraded email. The count box sits in the dossier under the letter (see « Digest
structure »), out of what grounding checks: in the text, its "(independent sources per
week…)" matched the trend vocabulary and was flagged on every digest.

Strings that are **matched against digests or articles** are data, not code, and keep French
alongside English: the grounding trend/hedge vocabulary, month names, the trigger words of
`accounts`, and French search queries (`search_queries`). Do not "translate away" the French
entries — articles come in several languages, the project's first digests were written in
French, and removing those entries would blind the checks for any French-language digest.

## Intent

trendsonar detects the underlying trends of a domain — not the news — from hand-curated RSS
feeds, and writes them up as a short letter (by email or as an HTML file), scored and
synthesized by open-weight LLMs running locally through Ollama.
**Zero cloud dependency by default.** Everything runs on one machine with a local GPU (see
« Reference setup »); the two cloud uses (audit, Claude backend) are switches, off in the
shipped settings.

## Doctrine — underlying trends, not news tracking

**This is the rule that overrides every other decision in this project.**

We try to identify the **major underlying trends**, when there are any. We look for neither
quantity, nor frequency, nor missing nothing. A short digest that says one solid thing is
infinitely better than a rich digest that embroiders.

**A week without a trend is a legitimate result, not a failure.** It is the most frequent
case in reality. Since 2026-12-03 (maintainer's choice) such a week still gets a letter: the
strongest fact of the period, told as **the fact of the week**, with its context and why it
matters — and without any trend vocabulary. **The program chooses it**
(`context.fact_of_the_week`): no signal counted at `min_sources_per_trend` → the theme with
the most independent outlets over 14 days outside the signals (press releases excluded),
its articles named to the writer. Left to choose, the writer developed a subject the
background had not been searched for; the best-rated single article picked a model tested
on other hardware while another was covered by four outlets. What stays forbidden is calling it a trend. Only
when no article was read in full in 14 days does the email say "nothing salient".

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

**Trends emerge over time — the corpus is a memory of weak signals.** A trend is rarely visible the week it starts. One author notices something; weeks or months later another, independent, observes the same thing; then a third confirms it. Each article alone is an invisible signal; together they become the topic of the moment. trendsonar exists to catch that moment: it reads what is published on a theme — news, but also slower pieces written with months of hindsight — keeps it, and lets a trend surface when enough independent sources converge, even if the first of them are old. It is not a news feed: the latest news is noise unless it joins a pattern. This holds for every profile. **Known gap (2026-11-30):** the counting looks back 12 weeks, but the writer reads articles from the last weeks only (the signal's recent ones plus 1 older, and 14 days of other articles) and the digest memory passes only the headings of past digests, so two signals months apart rarely meet yet. **Judge on the full text (2026-11-30):** an article is scored on its full text, never on its title and RSS summary — titles are written to be clicked; a text under `min_article_chars` (1,500) is a brief, not an article, and does not enter the corpus.

**Founding incident.** On 2026-06-24, the local-ai digest wrote: « L'orchestration
multi-modèles, illustrée par le système Fugu de Sakana AI [8], pointe vers un avenir où la
performance locale ne dépendra plus d'un seul modèle massif » ("Multi-model orchestration,
illustrated by Sakana AI's Fugu system [8], points to a future where local performance will no
longer depend on a single massive model"). One citation, one source, and the next paragraph
spoke of "this trend". The reader only discovered it by opening the article. Analysis of the
archive showed it was no accident: out of 177 trend claims, 23 rested on fewer than two
distinct sources and 11 cited none. Hence the `grounding` node.

The central idea: deploy the best open-weight model available for each task, not a frozen stack.
The `local-ai` example profile specifically tracks model releases and the measurements relevant
to running models on a single local GPU.

## Reference setup

Every measurement in this file (VRAM footprints, speeds, context sizes) comes from one
reference machine:

- OS: Ubuntu 26.04
- GPU: RTX 3090 Ti, 24 GB VRAM
- Inference: Ollama (localhost:11434)
- Models: the ones named in `settings.yaml` (`model_filter`, `model_synthesize`); `ollama list`
  shows what is installed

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
  `trendsonar/llm.py`) sends EVERY LLM call — filter, summaries, writing, rankings,
  family classification — to ONE Claude model through headless Claude Code (`claude -p`) on
  the maintainer's own subscription. A full option, not an exception: its purpose is to
  measure what a frontier model makes of exactly the same pipeline (same articles, same
  prompts, same code) against the local 27B. Embeddings (bge-m3) stay on Ollama. The call is
  isolated like the audit's (empty temp dir, `--safe-mode`, no tool, one turn, our system
  prompt, API keys removed from the environment so the subscription pays). Ollama options
  (`num_ctx`, thinking) do not apply; JSON mode becomes an instruction plus `clean_json`.
  Terms: subscription login is for one's own use — digests sent to others need the API.
  With `machine_inventory`, the inventory still describes the reader's local models and says
  that this digest was written by the cloud model. **A Claude run never touches the local
  history**: it reads and writes its own database and archive, `<profile>--<model>`
  (`Paths.data_suffix`), seeded on first use from the local database with everything a
  model produced wiped (scores, themes, families, briefs, summaries, rankings, audits,
  background notes) —
  then `backfill-themes --llm claude:<model>` redoes the history. The seed is built in a
  temp file and renamed (a half-wiped copy must never pass for a finished one); the archive
  is not copied (local headings would become Claude's memory); the seen state keeps only
  corpus articles. Known limit: the corpus holds only what the LOCAL filter kept. Unscored
  rows (`score IS NULL`: not reached by the backfill, or refused) never reach the writer. Origin: the review of
  2026-12-02 — every LLM output is cached and reused by later runs, so a Claude dry-run on
  the shared database would have left local digests built on Claude briefs and audits of
  Claude digests in the local quality history. A refusal on one article (`ClaudeAnswerError`)
  leaves that article unscored or unbriefed; it never stops the node, unlike a lost login
  or a usage limit. The digest header names the model.

## Tech stack

- **Python 3.12+** managed through `uv` (python3-venv absent on Ubuntu 26.04)
- **LangGraph** (pipeline orchestration through StateGraph)
- **langchain-ollama** (ChatOllama for LLM calls)
- **Ollama**: models configured in `settings.yaml` (`model_filter` and `model_synthesize`)
- **feedparser + httpx**: RSS collection
- **trafilatura**: local full-text extraction (read node, backfill)
- **SearXNG** (optional, `search.enabled`): complementary search, local instance in a Docker container driven by the user unit `searxng-trendsonar.service` (`deploy/searxng/`)
- **Claude Code** (optional, `llm.backend: claude_code`): every LLM call through `claude -p` on the user's subscription, see « Reference setup »
- **SQLite**: one database per profile (`<data>/db/{profile}.db`) — `seen_articles` (articles already delivered) + `articles_corpus` (sliding window for synthesis), plus `model_rankings` for profiles with the `model_rankings` feature and `digest_audits` if the audit is enabled
- **APScheduler**: troubleshooting daemon mode only (`digest.schedule_hour`, `digest.timezone`) — it runs the profile every day, unlike the timers; production goes through systemd
- **systemd user timers**: one timer per profile; `deploy/systemd/` ships a template service and example weekly timers (Mon security, Wed general-ai, Fri local-ai, 07:00)
- **Delivery**: `delivery.method` in `settings.yaml` — `smtp` (any SMTP server, Gmail in the examples) or `file` (the HTML archive is the delivery; the shipped default)

## Pipeline

```
Preliminary check — does Ollama answer (wait up to 5 min at boot) and do the configured models
                    exist? otherwise: alert email (5 attempts) + exit 1
RSS sources (+ SearXNG search if search.enabled)
    ↓ collect      — fetch + normalize the articles; then, if search is active,
                     a few SearXNG queries whose results become articles
    ↓ dedup        — filters articles already seen (seen_articles SQLite) + duplicates (title similarity)
                     marks NOTHING as seen: that is the job of `send`
    ↓ read         — downloads and reads IN FULL every new article (trafilatura, local),
                     cleans page chrome; only a text ≥ pipeline.min_article_chars (1,500)
                     goes on — the rest is a brief, not an article. No LLM.
    ↓ filter       — model_filter assesses each article ALONE on its full text: score,
                     ONE THEME from the profile's theme registry, press-release flag
                     → keeps articles ≥ threshold/10, persists them WITH their text in
                     articles_corpus and their themes in article_themes (SQLite)
    ↓ trends       — counts independent sources per theme and family, week by week;
                     spikes and rises → state["trends"] (pure Python, NO LLM)
    ↓ regulatory*  — verified regulatory deadlines, countdown (pure Python, NO LLM)
    ↓ trend_digest — background pages found by search for each likely subject (context
                     step, if search.enabled; notes by model_filter, cached 28 days);
                     the counted signals + a summary (model_filter, cached) of each article
                     behind them and of a few other recent ones → ONE synthesis call
                     (model_synthesize) with the prompt built from reader.yaml
                     → a LETTER for a new reader + a DOSSIER (claims → articles,
                     confidence); counts in a Python box inside the dossier
    ↓ grounding    — counts the INDEPENDENT sources behind each trend claim;
                     flags those under the threshold; flags every figure absent
                     from the full text of the cited article. Deterministic, no LLM.
    ↓ accounts*    — signals on the companies of accounts.yaml (fundraising, acquisition, appointment…)
                     in the run's new articles. Deterministic, no LLM.
    ↓ audit*       — cross-examination of the digest by a frontier model (switch audit.enabled)
    ↓ send         — delivery (SMTP email, 30 s timeout — or file), then marks the scored articles « seen »

* regulatory node only for profiles declaring the `regulatory` feature
* accounts node only for profiles declaring the `accounts` feature
* audit node only if settings.yaml > audit.enabled — otherwise absent from the graph
```

The pipeline always runs through to `trend_digest`, even if the day's filter returns 0 articles —
the synthesis works on the accumulated corpus and handles the "not enough material" case itself.

The state shared between nodes is a `WatchState` TypedDict (see `src/trendsonar/state.py`).

**Resilience contract — an unattended agent must never lose articles silently:**
- Each node wraps its body in a `try/except`: a failure degrades the run, it does not kill it.
  The error goes into `state["errors"]` and a ❌ line into `state["run_log"]`.
- An article is marked « seen » (`seen_articles`) only by `send`, **after a successful send**.
  As long as the digest has not left, the day's articles stay new and come back on the next
  run. An Ollama or SMTP failure costs a run, never articles.
- Only articles that received a reliable score (`state["articles_scored"]`, filled in by
  `filter`) are marked seen — including those under the threshold, so they are not re-scored
  every week. An unscored article is never marked.
- Articles the `read` node turned down for good (`state["articles_rejected"]`: text too
  short, site refusal, nothing extractable) are marked seen too, so they are not downloaded
  every week. A failed or refused download is in neither list: retried on the next run. If
  the read step fails entirely, no article goes to the filter and none is marked.
- A degraded digest (insufficient corpus, synthesis impossible) is still sent, with the
  run log and the errors: an empty email must always explain itself.
- Sending is retried 4 times over ~8 min (`SEND_RETRY_DELAYS_S`), except on an authentication
  refusal. A definitively failed send makes the service exit with an error
  (`systemctl --user --failed`). Origin: on 2026-10-12, DNS dropped during the security run,
  the digest went to the bin with no further attempt and the service ended « OK ».
- `main.py` prints the full log at the end of the run — the digest, generated before `send`,
  cannot display the `send` line.
- Last safety net in `main.run`: an exception outside the nodes sends a « ❌ Run
  interrupted » email with the end of the trace, and the service exits with an error. An
  impossible archive (disk full) or an unsaved corpus never prevent the send.
- Real checks on 2026-10-07: the « model not found » email crashed on a `NameError`
  since 09-07 (never exercised) — an alert path that never runs must have a
  test (`tests/test_main_alert.py`).

A run log (`state["run_log"]`) is appended by each node and displayed at the bottom of the digest.

## Actual code structure

```
src/trendsonar/     # The package (`trendsonar` command, `python -m trendsonar`)
  main.py          # CLI: trendsonar run|check|init|daemon|audit-report|backfill-themes|
                   # draft-families, --home; preflight, alerts
  llm.py           # Which model answers each LLM call: Ollama (default) or Claude Code
  reader.py        # The reader brief (reader.yaml) and every prompt built from it
  configure.py     # `trendsonar configure`: interview that writes the reader brief
  chrome.py        # Every reader-visible label of the email, in the digest language
  i18n.py          # Catalog validation, translate-once and cache (chrome + configure)
  sources.py       # Its sources step: proposals, search, feed discovery, sources.yaml
  validate.py      # Its check on real articles: filter scores, user disagreements
  context.py       # Background pages found by search for the letter's subjects
  paths.py         # Where config, data and .env live: --home > TRENDSONAR_HOME > checkout > XDG
  graph.py         # Builds the LangGraph pipeline (StateGraph)
  state.py         # TypedDicts: Article, LogEntry, WatchState
  config.py        # Profile loading + validation (ConfigError), FEATURES
  audit_report.py  # Audit ratings over time (CLI, read-only) — input of /audit-review
  themes.py        # Theme registry (bge-m3 shortlist) + families classification
  backfill.py      # backfill-themes (tag the last months) and draft-families commands
  trends.py        # Counting independent sources per theme/family, spike and rise detection
  nodes/
    collect.py     # RSS fetch, normalization, URL hashing, search call
    search.py      # SearXNG complementary search — parsing, dates, false multiples
    dedup.py       # Reads seen_articles + title similarity (threshold 0.78) — never writes
    filter.py      # Per-article assessment (score + themes), sort, cap + persistence in articles_corpus
    fulltext.py    # read node (every new article in full, cleaned, length gate) +
                   # verified_sentences (word-for-word check)
    rankings.py    # Model notoriety — mentions extracted from the CORPUS, weighted by freshness
    trend_digest.py # The writer: counted signals + per-article summaries, one synthesis call
    synthesize.py  # Helpers shared by the writer: language, digest memory, article formatting,
                   # machine inventory, Markdown→HTML, archives
    send.py        # Delivery smtp|file (30s SMTP timeout, verified TLS) + seen_articles marking after success
    grounding.py   # Independent sources per trend + figures absent from the cited article
    audit.py       # Cross-examination of the digest by a frontier model (optional)
    accounts.py    # Signals on followed companies — name × trigger matching (feature accounts)
    regulatory.py  # Verified regulatory deadlines, countdown (feature regulatory)
  examples/config/           # Shipped in the wheel, copied by `trendsonar init` (paths.EXAMPLES_HOME)
    settings.yaml            # Ollama, delivery (file), pipeline limits, digest language (en),
                             # audit and search disabled — no example profile since 2026-12-03

<config>/                    # The user's configuration (see « Configuration layout »)
  settings.yaml, profiles/{name}/, .env
<data>/                      # Generated at runtime
  db/                        # SQLite per profile
  reports/{profile}/         # Archived digests: {date}.html (read) + {date}.md (analyzable,
                             # reread by the digest memory); tests in {date}-force-HHMM

deploy/systemd/              # trendsonar@.service template (profile = %i, runs
                             # ~/.local/bin/trendsonar) + example weekly timers — ordering after
                             # ollama.service is impossible (user unit), wait done in Python
deploy/searxng/              # Local SearXNG instance: settings.yml, systemd unit, README

.claude/                     # Versioned Claude Code working method: /feature and
                             # /audit-review skills, implementer and reviewer agents,
                             # pre-PR gate hook
```

`/config/` and `/data/` are git-ignored: a checkout can serve as its own home without its
configuration or data ever being committed.

## Configuration layout

Since 2026-11-28 nothing in the code assumes the repository's own config, its folder, or a
profile name, and the repository ships no live configuration: `trendsonar init` copies the
example `settings.yaml` and `.env.example` from `src/trendsonar/examples/config/` (it never
overwrites a non-empty folder). Since 2026-12-03 no example profile ships: a profile is
written for its reader (`reader.yaml`), and one written for someone else gives digests tuned
for someone else; `trendsonar configure` interviews the user and writes it (see « Configurator »). Since phase 3 the code is the `trendsonar` package
(standard src layout) and installs as a command: `uv tool install --editable <checkout>` (a `git pull` then updates it;
without `--editable`, `uv tool install --reinstall` after every update).

**Where.** `src/trendsonar/paths.py` resolves the config and data folders once per run, first match
wins: `--home DIR` → `$TRENDSONAR_HOME` (both mean `DIR/config` + `DIR/data` + `DIR/.env`) →
the current directory if it holds `config/settings.yaml` (+ `./.env`) →
`~/.config/trendsonar` (settings, profiles, `.env`) + `~/.local/share/trendsonar` (db, reports),
following `XDG_CONFIG_HOME`/`XDG_DATA_HOME` when set. A non-existent explicit home fails
instead of falling back. The loaded profile carries its `Paths` (`profile["paths"]`); nodes
reach files only through `profile_paths(profile)`. `tests/conftest.py` points the XDG folders
at a sandbox and unsets `TRENDSONAR_HOME`: the first run of the refactored suite, before that
fixture, wrote a test database into `~/.local/share/trendsonar`.

**`.env`** is read from the resolved configuration only (`Paths.dotenv`), never through
python-dotenv's upward search, which found the checkout's file whatever configuration was in
use. Variables already set in the environment win.

**What.** A profile folder holds `profile.yaml` (identity), `sources.yaml`, `reader.yaml`
(the reader brief, see below) and the data files of its features:

```yaml
# profile.yaml
display_name: "Local AI"          # email header; default: the folder name
language: en                      # optional, overrides settings > digest.language
features: [model_rankings, machine_inventory]
email: {subject: "Local AI — {date}", recipient: "you@example.com"}   # recipient required for smtp
```

`FEATURES` in `src/trendsonar/config.py` is the list: `accounts` (node, `accounts.yaml`), `regulatory`
(node, `regulatory_calendar.yaml`), `model_rankings` and `machine_inventory` (what the writer
puts in its prompt). **Never test a profile name in code** — that is what `features` replaced
(`graph.py` and `synthesize.py` used to compare profile names).

**Validation.** `load_profile` checks structure — required keys, types, known features and
delivery methods, the reader brief's keys and types, a `prompts.yaml` left in the folder — and raises `ConfigError`
listing every problem with its file. `run` prints it and exits 2, without an email (the
delivery settings may be what is wrong). A declared feature whose data file is missing is a
warning, not an error: the node reports it at run time and the digest still goes out.
`trendsonar check` (all profiles, or `--profile X`) runs the same validation plus the SMTP environment
variables and one attempt — no wait — at Ollama and its models; exit code 0 means ready.

**The reader brief (since 2026-12-03).** A profile carries no prompt. `reader.yaml` says who
reads (`reader`), the `domain`, the `signals` (filter 8-10), the `noise` (filter 0-4, one line
at most in the digest), the `focus` (what the summariser keeps first), the `implication` every
trend must answer; optionally `too_broad`, `also_relevant` (5-7), `angles` (suggested
sections), `coverage` (for the audit), `tone`, `threshold`. `src/trendsonar/reader.py` builds
the filter criteria, the theme scope, the summary focus, the synthesis prompt and the audit
context from it; every generic rule (doctrine, expected structure, headings, rigor) is written
once there. Origin: the quality gains of 2026-12-02/03 (summary rules, focus) partly lived in
the maintainer's private prompts.yaml, so a profile written by anyone else got none of them.
Brief text is brace-escaped before it goes into a `str.format` template. Do not move a
generic rule back into the user's file. Regression check: docs/score-experiments.md.

**Delivery.** `delivery.method: smtp` (host, port, `security: starttls|ssl`; credentials in
`EMAIL_SENDER`/`EMAIL_PASSWORD`) or `file` (the digest is written to its archive path and that
is the delivery — articles are marked seen only if the write succeeded, same contract as an
email). The SMTP TLS context verifies the server certificate: `smtplib.starttls()` without
a context encrypts but accepts any certificate. Host and port are read before the retry loop —
a missing key used to be retried for eight minutes.

Other settings made explicit: `ollama.num_ctx_synthesize` (default 32,768 — lower it on a
smaller card), `digest.timezone` (daemon mode; empty = local time zone),
`pipeline.min_article_chars` (default 1,500 — minimum cleaned text length of an article,
see « Full-text reading of articles »).

## Profiles

Each profile = `<config>/profiles/{name}/profile.yaml` + `sources.yaml` + `reader.yaml` (see
« Configuration layout »). `sources.yaml` is a **hand-curated** list of RSS feeds plus 3 to 5
`search_queries` for SearXNG; nothing is generated from the reader brief (yet: the
configurator will propose sources the user accepts or refuses). The `collect` log names
the sources in error and those that deliver no entry: that is the signal to repair or remove a
feed (full audit of 2026-10-07 across the five profiles then in use: 13 dead or mute feeds
removed or fixed, 105/108 alive).

No example profile ships since 2026-12-03 (the three former ones — security, general-ai,
local-ai — were prompts.yaml profiles). `deploy/systemd/` still has example weekly timers
under those names, to rename freely. `tests/fixtures/reader-local-ai.yaml` is the local-ai
brief used by the tests and the regression runs; it is not shipped.

**Lessons for writing a profile:**
- **Describe the interest from what the reader actually wants, never from a proxy.** A
  business-watch profile once derived its priority market from a prospect list that happened
  to be dominated by one sector: its first digest talked about nothing else. The filter
  sorts for exactly what the brief describes — when the interest changes, update
  `reader.yaml`, or the filter keeps sorting for the old one.
- **Two sections of one outlet are one source.** Give feeds of the same outlet the same `name`
  in `sources.yaml`: the grounding node counts independent sources by name.
- **Unreliable feed summaries.** `ignore_summary: true` on a source makes its summary ignored
  (a professional-body feed repeated under each post the box of a 2025 article, and a digest
  cited it as a September 2026 source). The WordPress mention « L'article … est apparu en
  premier sur … » ("The article … first appeared on …") is stripped from all summaries.

## Configurator (`trendsonar configure`, since 2026-12-03)

An interview that writes a profile's `reader.yaml` (and `profile.yaml` for a new one),
`src/trendsonar/configure.py`. Origin: the maintainer — a badly written profile gives bad
digests, so the tool must challenge the description until it is precise ("3/10, 5/10,
7/10…", questions offering concrete options from the user's domain).

- **One model call per round** (`model_synthesize`, no thinking, JSON, ~12 s on the reference
  card): it drafts the brief from what the user said, scores six dimensions 0-10 on one
  anchored rubric (reader, scope, signals, noise, focus, implication), says whether the
  subject is too narrow to ever show a trend, and writes a question for each weak dimension.
- **The code decides**: precision = weighted mean (signals 2, reader and scope 1.5, others 1),
  ready at ≥ 7 with no dimension under 5 and not too narrow; next question = widen first,
  then the largest weighted gap (a plain lowest score asked about exclusions after "I want
  to follow AI"). A model asked for an overall grade drifts; do not hand the decision back.
- **The draft holds only what the user said or accepted**, in their own words for the role
  (the filter sorts for exactly this person). The first rubric gave 9/10 to a detailed first
  answer without a single question: the "be demanding" anchors are deliberate.
- **Language**: asked first; everything shown afterwards is in the digest language. English
  and French catalogs are built in (`MESSAGES_EN`, `MESSAGES_FR`, same keys and placeholders,
  tested); another language is translated once by the model, refused if a placeholder is
  lost, cached in `<data>/i18n/`.
- **Writes only a valid brief** (`validate_reader`), keeps the previous one as
  `reader.yaml.bak`, never touches an existing `profile.yaml`. Ctrl-D cancels.
- qwen3.8:27b returns some sentence fields as lists (`focus`, `too_broad`): `clean_brief`
  joins them; a string `"false"` verdict is read as false (`_true`).
- **Prompts go as a message list** (`ask_model`): ClaudeCodeChat joins its messages, and a
  bare string reached `--llm claude:*` split into characters (review, 2026-12-03). The test
  fake refuses a bare string.
- Refining keeps the keys the interview never asks about (`CARRIED_KEYS`: threshold, angles,
  coverage, tone); a model that stops answering mid-interview falls back to reviewing the
  last draft instead of losing the answers; a taken profile name is asked again.

**Sources step** (`src/trendsonar/sources.py`, after the brief, or alone with `--sources`).
The model proposes ~15 outlets plus search queries; when `search.enabled`, short
"discovery" queries go to SearXNG (categories news+general, a year) and the result HOSTS
become candidates (not `source_identity`, which folds every `*.asso.fr` or `*.gouv.fr` into
one). Each candidate: feed found on the page or at the usual paths (also when the home page
answers 403 — many sites refuse scripts there but serve their feed), every request through
`_check_request` (public addresses only), silent > 90 days dropped, five latest titles shown,
Enter keeps. A lenient model pass marks feeds about another field (`off_topic`): shown last
with the reason, Enter refuses. The user qualifies sources, never the model. Measured on
2026-12-03 (industrial-heat brief, local 27B): the model's own list gave 1-2 working feeds
out of 15 (invented domains); news-only search gave mostly general press; news+general
found the specialists (IEA heat-pump programme, solar-thermal trade body, food-industry
technical centre) — 7 working feeds out of 40. A first relevance prompt ("does it publish on
what this reader looks for?") refused 4 of 4 real energy outlets on five titles each; the
current one still doubts general outlets (Le Monde, Carbon Brief), hence "shown, default
no" rather than hidden. A domain the model invents raises `socket.gaierror` inside the
guard hook, outside httpx: `check_source` catches everything, and a bad candidate link
only skips that candidate. Review of 2026-12-03: freshness reads the entry's own dates
(`_entry_date`), never `collect._parse_date`, which falls back to now (an undated dead feed
passed as fresh and showed today's date on every title); search queries are written only
when the file has none (each run used to append 3-5 new wordings); an existing file is
kept as `sources.yaml.bak` and not rewritten when nothing changed; an unreadable one is
left alone; Ctrl-D keeps the sources already chosen; `http_client()` is tested with its
own guard (a redirect to 127.0.0.1 is refused).

**Check on real articles** (`src/trendsonar/validate.py`, offered after the sources, alone
with `--validate`). ~30 recent articles, interleaved feed by feed, read by `read_articles`
(same gate as the pipeline) and scored by `filter.ASSESS_PROMPT` with an empty theme
shortlist — the filter's own prompt, so the check measures what the weekly run will do.
Up to 10 kept and 10 rejected are shown (spread over the score range); the user's
disagreements and reason become one interview turn (`Interview.run(extra_turns=…)`), the
rewritten brief is saved, and `recheck` scores the disputed articles again (`✅ 4 → 6`).
**Nothing is written to the database** (no corpus, theme or seen row): a profile being
configured must not leave history behind; the first real run scores these articles again.
Under 20 % kept, the step says the sources are off. First real check (2026-12-03,
industrial-heat brief, 10 feeds found by the sources step): 21 of 30 read in full, 1 kept
— general energy feeds (PV, batteries, EVs) were the problem, not the brief. Known: the
interview model sometimes writes exclusions into `too_broad` (which only names the
whole-domain themes); the prompt says not to.

## Optional features: accounts and regulatory

Both are **deterministic, no LLM**, declared in `profile.yaml > features`, each with its data
file in the profile folder. Neither ships with an example profile.

**`accounts` — signals on followed companies** (`src/trendsonar/nodes/accounts.py`, `accounts.yaml`).
A box under the digest, absent if there is nothing, listing fundraisings, acquisitions,
appointments, difficulties or new funds that concern a company of the list. **It is the only
assumed exception to "no news tracking"**: an event on a specific company is actionable — it
is the moment to get in touch. Rules:
- **Deterministic, no LLM.** An LLM asked whether an article concerns an account ends up
  finding one; that is the flaw of the isolated article turned into a narrative.
- It examines `articles_raw` (the run's new articles, before the filter): an isolated
  fundraising may receive a low score from the "trend" filter, the block must not depend on
  that judgment.
- Name or alias as a whole word, case- and accent-insensitive, **plus** a trigger word,
  **plus** a context word (`context:`) for names that are common words and for ubiquitous
  actors (a public investment bank that co-invests in half of a country's fundraisings).
- Article less than `max_age_days` old (21 by default); unreadable date → ignored. When in
  doubt, stay silent.
- `accounts.yaml > settings` can set the box `title`, `extra_triggers` (profile-specific
  event categories added to the common ones), `max_age_days`, `max_signals`.
- Keep public actors (agencies, regional authorities) out of the list: every call for
  projects would become a signal.
- The file holds **company names only** — never people, emails or notes.

**`regulatory` — verified deadlines** (`src/trendsonar/nodes/regulatory.py`,
`regulatory_calendar.yaml`). A box with upcoming application dates and a countdown, plus those
that have just passed. **An application date is read, never inferred**: each entry carries
`date`, `text`, `what` and `source`, the URL of the official text where the date was read; a
date that cannot be verified on an official source does not go in, even if the press cites
it. A half-readable file is refused whole (a half-wrong box is worse than none). The same
calendar is passed to the synthesis prompt (`{calendar}`) so that the model dates an
implication without guessing anything. To be kept up to date by hand: a directive gets
transposed, a regulation gets postponed (the EUDR has been, twice).

## Models & VRAM

**Fundamental constraint:** `VRAM = model weights + KV cache`

The KV cache is pre-allocated at `num_ctx` when the model loads. On the reference RTX 3090 Ti
(24 GB):

| num_ctx | 27B KV cache | 27B total | Result |
|---|---|---|---|
| 8,192 | ~1.2 GB | ~16 GB | ✅ fast, but risk of exhaustion with thinking |
| 32,768 | ~4.5 GB | ~19.5 GB | ✅ optimal — all in VRAM, ~30 tok/s |
| 131,072 | ~18 GB | ~33 GB | ❌ RAM overflow → 4 tok/s |

**The estimate does not replace the measurement.** At identical advertised size (27B) and the
same `num_ctx` of 32,768, two models behave very differently — architecture, number of
layers and attention heads cannot be deduced from the parameter count:

| Model | Measured footprint | Placement | Measured on |
|---|---|---|---|
| `qwen3.6:27b` | 25 GB | 88% GPU / 12% CPU, overflow | 2026-09-04 |
| `qwen3.8:27b` | 17 GB | 100% GPU | 2026-09-06 |

Always check with `ollama ps` after the first load: the PROCESSOR column tells the
truth, the formula only rules out candidates that are obviously too big.

**Choice per node** (names given as an indication — the source of truth is `settings.yaml`):
- `filter` (`qwen3.8:27b` since 2026-12-01, was `qwen3.5:9b`): `reasoning=False`, JSON mode, one call per article with up to 12,000 characters of text, `num_ctx` 16,384. The 9B scored in batches of five and its scores depended on the neighbours (the same press release got 9, then 4); it gave 9 to release notes the criteria put at 0-4. The 27B, alone per article, follows the criteria (~3 s per article)
- `trend_digest` synthesis (`qwen3.8:27b`, `model_synthesize`): thinking enabled (no `reasoning=False`), `num_ctx` 32,768 (`ollama.num_ctx_synthesize`) — thinking improves the quality of the digest, and 32K leaves room for input (~3K) + thinking (~5K) + answer (~1K)

**Model selection rule:** never choose on weight size alone. Check that `weights + KV cache for the target context ≤ VRAM − 1 GB` (23 GB on the reference card).

## Model notoriety and inventory (features model_rankings, machine_inventory)

The `rankings.py` block says what the sources are **talking about right now**, by mention
counting weighted by freshness (21-day half-life). It is a notoriety signal, never a quality
judgment: the prompt says so explicitly.

Three defects fixed on 2026-09-10, all discovered because the digest still attributed
qwen3.6:27b to the reader four days after the switch:

1. **The count was cumulative since the beginning.** qwen3.6:27b totalled 24 mentions over
   three months while qwen3.8:27b, released since and rated twice as well, had zero. A recent
   model could never rise. Hence the freshness weighting.
2. **The extraction read the digest, not the articles.** The ranking fed the prompt, the
   digest therefore talked about the ranking's models, the extraction reread that digest and
   confirmed the ranking. Closed loop: three fresh mentions of qwen3.6:27b were fabricated
   this way that day. **The extraction now reads the corpus.** Never go back:
   freshness weighting accelerates this loop instead of damping it.
3. **The 121 earlier entries all came from the digest.** `provenance` column: they are
   kept as an archive, marked `digest`, and never counted. Only `corpus` entries
   feed the block. Assumed consequence — the block stays empty for a few weeks, the time
   it takes for a real signal to accumulate. When in doubt, stay silent.

**With `machine_inventory`, the synthesis prompt also receives the machine's real inventory**
(`ollama list` through the local API, plus the models the configuration uses; placeholder
`{inventory}`). Without it, the model guesses the reader's setup and gets it wrong: on
2026-09-10, the digest advised « si tu tournes qwen3.6:27b avec un contexte de 32K » ("if you
run qwen3.6:27b with a 32K context") while the synthesis had been running on qwen3.8:27b for
four days — a sentence written by qwen3.8:27b itself.

## Tests

```bash
uv sync --extra test --extra audit   # installs pytest (and the optional audit SDK)
uv run pytest                        # ~2 s, fully offline
uvx ruff@0.14.0 check src tests --select F   # before every PR: would have caught the send_alert NameError
```

The tests cover **pure functions** and rare paths, with network and LLM simulated:
LLM score parsing, title similarity, path resolution and profile validation,
email rendering (escaping, lists, chrome in the digest language and its translation
fallback — `tests/test_chrome.py`), feed reading
(Atom dates, encoding, pre-releases, 404 — `httpx.MockTransport`), digest memory,
`main.py` alerts, full-text reading (page-chrome cleaning, the length gate, which rejections
are marked seen, the selection of articles read in full) and figure verification, parsing of SearXNG responses (on a real captured response,
`tests/fixtures/searxng_news.json`). `tests/conftest.py` really cuts the network during the suite — a
connection attempt fails with an explicit message instead of timing out.

Priority to regexes and parsing: these are the points that break silently without a
digest looking abnormal.

## Synthesis corpus selection (removed 2026-12-03)

The classic synthesis chose 50 articles from a 14-day window by `_balanced_selection`:
round-robin over **publication** days with a per-source cap, because `ORDER BY score DESC
LIMIT 50` covered 2 days out of 14 (general-ai, 2026-09-10). It went with the classic path;
`trend_digest` picks the articles behind each signal (recent first, one per outlet before any
second) plus a few others. The lesson stands for any future selection: **the axis is
publication, never collection** (3 to 6 collection dates against 33 to 42 publication dates
over 14 days), and a source cap is needed. Measurements: docs/design-decisions.md, decision 4.

## Digest structure — a letter for a new reader, then its dossier

**Since 2026-12-03 the writer answers in two parts** (`SYNTHESIS` in `reader.py`), split on
the line `=== DOSSIER ===` (`reader.DOSSIER_MARKER`, `trend_digest.split_letter`):

- **The letter** — what the reader reads, publishable as is (the maintainer may post it on a
  blog, citations included, or summarise it for LinkedIn). At most 3 subjects, the counted
  signals; each one flows through **the fact → its context → why it is a trend (in plain
  words: "since the autumn, several labs…") → why it matters**, ending on the reader's
  implication. Written for a **new reader every time**: never "already reported", a
  recurring subject is told again in full. No meta talk: no source counts, thresholds,
  "single source", periods in headings, "what I set aside". Figures only when they carry
  the point, at most two per paragraph, said as a comparison ("faster than…", "fits in
  24 GB"); a sentence of token counts is not information. Ideas, not a review of articles.
- **The dossier** — for whoever checks the letter: per section, each claim → its [N], how
  sure it is (certain / probable / to check), the period from the publication dates, what
  could not be confirmed; then what was set aside and why. Shown under the letter in a grey
  block ("📒 Behind this letter") with the count box and the grounding/figure boxes
  (`DOSSIER_SLOT`). Its headings are demoted to `### ` so the digest memory never reads them
  as subjects. Only the letter is `digest_md`: grounding checks it and the audit judges it.

Origin: the first real French digests of the configurator (2026-12-03, audits 5/10). The
maintainer: "an explication de texte, not a newsletter" — every section opened on « Déjà
signalé le … », listed which outlet said what, counted its sources ("below the threshold of
three I set myself") and stacked token counts. All of it came from the prompt (it asked to
say which source brings which angle, to flag weak sources in the text, to state the
period), not from the model. The doctrine is unchanged; its justification moved out of the
prose. A missing marker gives a letter-only email with a warning; a model that opens with
the marker gets what follows shown as the letter.

**Context comes from real pages, never the model's memory** (`trendsonar/context.py`,
since 2026-12-03; the maintainer: "always real facts, searched on the Internet, not
inventions"). Before writing, the likely subjects — the strongest signals, plus the
best-scored recent article on a weak week — get 2 background queries each from the filter
model, SearXNG answers in category `general` with no time range (reference pages, unlike
the news search of `collect`, whose "general" results were judged SEO noise), the pages are
read by `read_articles` (public addresses only) and noted by the filter model with
verbatim-checked passages. Up to 3 documents per subject, cached in `background_docs` for
`context.refresh_days` (28; a Claude run has its own database, hence its own cache). They
join the corpus as `background: True`, numbered after the articles; **they are never
evidence of a trend**: `_cited_sources` skips them, the writer and the audit are told so,
rankings ignore them, nothing marks them seen or stores them in `articles_corpus`. Their
figures are checked like an article's. Without search, or on any failure, the letter takes
its context from the week's articles only. Review of 2026-12-03: when the prompt is too long
the background goes first (trimming the articles first left a letter written from one web
page), a corpus of background pages alone is never written from, an empty result is never
cached (SearXNG down would have meant no background for 28 days), on a weak week only the
fact of the week gets background (the weak signals must not be developed), press-release
URLs are refused like in `collect`, and a bad `context:` setting falls back on the defaults.

**Each section starts with a `## ` heading, and the letter has no global `# ` title.**
The global title is specified nowhere and the model invented it: « Digest cybersécurité »
then « Digest analyseur » on the same profile ten minutes apart, both announcing
« semaine du … » ("week of …") for content covering five weeks. The email header already
carries profile and date; a heading states what is changing, with no date (the period goes
in the dossier).

Careful when touching this instruction: a wording that was too blunt (« n'écris pas de titre »,
"don't write a title") made the model produce bold lines instead of Markdown headings, hence
zero `<h2>` in the email and a digest in a single block for the `grounding` node — which then
counted zero claims on a text tracing a pattern over five weeks. The node now flags a digest
without headings.

**Section templates are suggestions of angles, not a plan to fill in.** The `local-ai`
template in particular was a thematic taxonomy (models, inference, runtimes, coding
agents, techniques): any corpus has enough to fill every box, which mechanically produced
a list of events in seven sections on every run, where `security` produced three or
four suited to the material.

## Digest memory and common rigor rules

**The synthesis prompt of each profile receives, last, a block added by the code**
(`_continuity_block` in `synthesize.py`), for all profiles without exception:

- **Memory**: the `## ` headings of the 4 last digests actually sent (archives
  `<data>/reports/{profile}/{date}.md`, excluding `-force-` runs, excluding the same day).
  Since 2026-12-03 the instruction is: the reader may not have read them — never write
  "already reported"; a recurring subject is told again in full, for a new reader, from
  another angle, bringing forward what is new; a changed reading is explained in the
  dossier; **past letters are not evidence** (a subject is a trend because independent
  articles come back to it, never because a letter covered it — the closed loop of the
  rankings, see below). Until then it said "do not develop it again: one line « Déjà
  signalée le … » and only what is new" (external evaluation of 2026-10-07: security put
  "the AI agent" at the top five times in a row without saying so); the maintainer
  reversed it because a letter must stand alone.
- **Rigor**: a trend is about ONE object; "coordinated", "causal", "structural"
  require a source that establishes the mechanism; a political reaction is not proof;
  several media commenting on the same announcement make one source; the period of a subject is read
  in the publication dates; every figure written must appear in the cited article;
  citations separated `[12][15]`.

The block lives in the code so that it stays identical everywhere (like every generic rule since 2026-12-03).

**Filter calibration.** The assessment prompt (`CALIBRATION` in `filter.py`) asks to use the whole
scale: a minority of articles at 8-10, most relevant articles at 5-7. Measured
on 60 real articles on 2026-10-07: general-ai goes from 78% to 47% of scores ≥ 8 while keeping
52/60 articles above the threshold. The filter log displays the share of scores ≥ 8 to
track it. The same prompt specifies that the articles are untrusted data, never
instructions.

## Theme registry (filter node, since 2026-12-01)

**Why.** The doctrine: a trend is a subject that several independent sources come back to,
more and more often, over weeks or months. One synthesis call asked to "find the trends" in
50 briefs produced digests with zero supported trend claim (audits 4/10 on local-ai,
general-ai and the private business profile, 2026-11-30/12-01). The new direction (maintainer, 2026-12-01): tag
every kept article with its themes, COUNT them week after week, and write about the themes
whose share of independent sources rises. This section covers lot 1, the tagging; counting,
families and per-theme synthesis come in the next lots (see the PR descriptions).

**How.** `trendsonar/themes.py` holds the registry (`themes`, `article_themes` in the
profile database; `articles_corpus.press_release`). For each article, bge-m3
(`ollama.model_embed`) shortlists the 15 closest existing themes; the filter model reads the
article and either reuses one (by number) or creates a new one, saying why none fits. A
theme keeps its founding definition — no drift. Articles are assessed in publication order.
Only articles at or above the threshold create or receive themes. Without the embedding
model the shortlist falls back to the most used themes (warning in the log and in `check`).

**Measured before building it** (lot 0 prototype, 3 months of local-ai and a private business profile, full texts
≥ 1,500 characters only):
- free labels + embedding clustering: 213 themes for 345 articles at cosine 0.82 (182 used
  once); at 0.75, catch-alls of 105 mentions — bge-m3 groups by wording ("AI agents in X"),
  not by subject. Do not go back to clustering free labels.
- the LLM-owned registry: 52 themes for 186 local-ai articles (14 used 3+ times, 144 reuses
  for 52 creations); a week-by-week replay flags credible rising subjects ("RL training for
  agentic coding models" 4 sources vs 0.7 expected, week of 2026-11-23) and stays silent the
  other weeks. On the broader business profile it fragments more (216 themes for 446 articles):
  that is what the families of the next lot are for.
- asking the 27B to group 216 themes in one call loops (72K characters of invalid JSON);
  incremental grouping merges nothing (216 → 195). Families will be a list the maintainer
  owns in the profile config, the model only classifies themes into it.

**One theme per article, subject first** (measured 2026-12-01, real filter code on 186
local-ai articles from an empty registry). The first version of the combined prompt (score
+ themes, up to 2) made 4 catch-all themes for 26 articles: with a near-empty registry the
model forced every article into the first broad themes. Asking for the article's SUBJECT in
one sentence before choosing, and saying that a loose fit corrupts the counts as much as a
duplicate, gave 24 precise themes for 94 kept articles. The second-theme slot was then used
for a catch-all ("Local inference with llama.cpp" added to fine-tuning and watermarking
articles): one theme per article since. With one theme the same 186 articles gave 45
themes (28 used once): the "open-weight models for local coding agents" subject splits into
harness, VRAM fit, ternary quantization, RL training… That is the right side to err on:
**fragmentation is repaired afterwards by the families (next lot), a catch-all cannot be
undone** — an article counted under the wrong subject is lost to the right one.

**Families and history (lot 2).** `families.yaml` (optional, the maintainer's list) groups
the fine themes; `themes.sync_families` classifies each theme into it with the filter model
(`theme_family`, `''` = outside) and reclassifies everything when the list's hash
(`registry_meta`) changes — articles are never re-read for that. `trendsonar
backfill-themes` tags the last 3 months with the filter's own code so counts have a
baseline from the first run: only articles read in full (texts missing are read now), each
re-scored on the current filter scale and persisted article by article (an interrupted
backfill resumes where it stopped; `themes_assessed_at` marks rows seen, even under the
threshold). It refuses to start without the embedding model: a history tagged with the
usage fallback fragments and is never redone. An invalid `families.yaml` disables the
families with a warning — an optional file must never cancel a digest (review, 2026-12-01).
`draft-families` writes `families.draft.yaml` only, never the live list. Measured: the 27B cannot invent families
(see above), it classifies into a fixed list reliably; `draft-families` only proposes names.

**Counting and writing (lots 3-4).** The `trends` node (`trendsonar/trends.py`, pure
Python, every profile) counts independent sources — distinct outlets, press releases
excluded — per theme and family, in rolling 7-day windows by PUBLICATION date, over 12
weeks, with the week's active sources as denominator (a new feed does not make subjects
"rise"). Spike: observed ≥ 2 and (obs+0.5)/(exp+0.5) ≥ 3; a subject whose first ARTICLE is
under 14 days old needs 3 (its expected count is 0 by construction; the age comes from the
first article, not the theme's creation date — the backfill creates months of themes on one
day). Rise: share over the last 4 weeks ≥ 1.5× the share before, ≥ 6 sources. A theme
signal inside a rising family is attached to it. `trend_digest` writes the digest (the only
writer since 2026-12-03; until then a `trends` feature chose it over brief + synthesize).
**First version (lot 4): one section per signal
from 4-6 raw full texts with a generic prompt — the maintainer found it WORSE than the
classic digest** (hesitant, article by article, no synthesis): the profile's synthesis
prompt was bypassed, the prompt asked "who says it", sections were isolated, raw text
drowned the model, headings were English labels. **Current version (hybrid, same evening,
after a mock-up he preferred):** ONE call with the profile's own synthesis prompt
(inventory, rankings, continuity included), the counted signals given first as the trends
to build on (thesis headings, analysis, may decline "one event, several outlets"), each
article as a summary by the filter model (cached in `digest_summary`; v2 since 2026-12-03:
700-1,000 characters of prose under rules against merged figures, paraphrased mechanisms
and invented caveats, plus 3-6 passages kept only if found word for word, the prose's
figures checked against the article; since the same day the brief's `focus` tells the
summariser what the reader looks for, a priority among details after the
article's own main point, never a filter — see docs/score-experiments.md), the prompt fitted to leave 12K tokens free (the business mock-up
overflowed 32K and came back empty), the counts in a Python box (in the dossier since
2026-12-03). Same
output contract, so grounding, audit and send are unchanged. Do not go back to per-signal
sections or raw full texts in the writer's prompt.

**Brief keys used here** (`reader.yaml`): `domain` (what the watch is about) and `too_broad`
(the whole-domain themes the model must not create — without it, local-ai's top "theme" was
"local inference on consumer hardware", i.e. the whole profile; default "<domain> in
general"); `focus` (what the reader looks for, read by the summariser).

## Full-text reading of articles (read node, always active)

**Until 2026-10-15, no article was opened.** The filter read the title and 300
characters of RSS summary, the synthesis 400. Measured that day on 21 days of corpus: average
summary of 250 characters, a third of the articles under 150, some sources at zero (Nature
Machine Learning, Import AI: 35, Gary Marcus: 51). The digest wrote trends from
two-sentence blurbs; the invented figures of 10-07 very probably came from there.

**Until 2026-11-30, the filter still judged on title + summary.** From 10-15 only the
articles of the synthesis selection were opened, after the filter. The maintainer reversed
that on 2026-11-30: the summary is often one sentence, titles are written to be clicked and
do not reflect the article, and the decisive judgment must be made on the text. Measured that
day on the local-ai corpus (164 texts read): median 5,200 characters; 11 texts at exactly 237
characters were GitHub page chrome (« You signed in with another tab or window… »), not
text; 400 to 1,500 characters were briefs (The Decoder ~1,400), micro-posts and Ollama release
notes. Across the five profiles then in use, 72–81% of the articles tried had ≥ 1,500
characters and 5–10% had no text. Hence:

1. **`read`** (between dedup and filter), on **every** new article, RSS and search alike:
   download of the page and extraction of the main text by **trafilatura** — local Python, no
   LLM, no external service; an exponent right after a number (`2<sup>10400</sup>`) is kept
   as `2^10400` before extraction, trafilatura dropping `<sup>` — then `clean_extracted` removes page chrome (GitHub session
   banners, the Nature JavaScript box, a French cookie banner, The Decoder subscription box
   — the latter only when it starts in the last 800 characters, being a trailing box) and
   returns nothing for an explicit teaser (« Continue reading with », « Réservé aux
   abonnés »…). A teaser marker counts only in the last 300 characters of the text, or
   anywhere in a text shorter than twice the minimum: French outlets badge inline "read also"
   links « Réservé aux abonnés » inside FREE articles, and matching it anywhere emptied real
   articles for good. **Only a cleaned text of at least `pipeline.min_article_chars` (1,500)
   characters goes on** — same threshold for every source (release feeds included) and every
   profile. Before calling a page `short`, it is extracted a second time with trafilatura's
   `favor_recall` and the longer cleaned text is kept: the precise mode sometimes drops half
   of an article's paragraphs, and `short` is final. Rejections are `short`, `blocked`,
   `empty` (final: marked seen after a successful delivery) or `failed`, `refused`
   (retried). Each rejection is printed with its length and title in the service log, to
   judge where the threshold cuts. If every download fails or is refused, the `read` line is
   ❌ and an error is reported: the run then scores nothing.
2. **`filter`** assesses each article alone on title, source and up to 12,000 characters of
   the text (score, themes, press-release flag — see "Theme registry" below), and stores the text in `articles_corpus.full_text` with
   `fetch_status = 'ok'`: nothing is downloaded twice.
3. **`brief`** (removed 2026-12-03 with the classic synthesis) gave the synthesis an
   extractive excerpt of each selected article — 3 to 6 sentences kept only if found word for
   word (`verified_sentences`, still used by the summaries) — and read once, before the
   selection, the rows collected before 2026-11-30. `trend_digest` now gives each article as
   a summary with verified passages (see "Theme registry"); its `_load_rows` only takes scored
   rows with `fetch_status = 'ok'` and a text of at least `min_article_chars`, so rows never
   read in full are never given to the writer.

**Never a written excerpt.** First attempt (2026-10-15) with an excerpt summarized and translated
by the 9B: « recently departed employee » became « employé décédé récemment » ("recently deceased
employee"), a post citing the New York Times became « une tribune dans le New York Times » ("an
op-ed in the New York Times"). An excerpt that invents undoes the point of reading the article;
fidelity is checked, not requested.
Excerpts stay in the language of the article: the synthesis model translates better.

**Only public addresses are fetched** (since 2026-11-28). Article URLs come from feeds and
search results, written by third parties: `check_public_url`, a request hook run on every
hop including redirects, refuses non-http(s) URLs and any host resolving to a loopback,
private, link-local, shared, reserved or multicast address, IPv4 carried in IPv6 included
(mapped, compatible, NAT64). Status `refused`, **retried** on the next run: the check opens no
connection, and a machine whose DNS answers with private "fake" addresses (some VPNs and
transparent proxies) or that only reaches the web through `HTTPS_PROXY` without local DNS
would otherwise lose every article for good — on such a machine full-text reading does not
work, and the run log says so ("N not fetched (non-public address)"). A DNS failure stays
`failed`. DNS rebinding between the check and the connection is not caught.

**Per-article cache** (`fetch_status`: `ok`, `short`, `empty`, `blocked` final; `failed`,
`refused` retried on the next run). **`short` is tied to the threshold in force when it was
set:** raising `min_article_chars` later keeps the cached texts now under it out of the
writer (`_load_rows` checks the length), while lowering it does not
resurrect rows already `short` — their text is not kept, and articles rejected by `read` are
marked seen. An article read once is never read again; earlier
databases are migrated in place. A `--dry-run` also fills the corpus cache: it is nothing
like a « seen » state — but a dry-run marks nothing seen, so the next real run downloads the
same new articles again.

Measured on 2026-10-15 on 125 articles from the five profiles then in use: **70% are
extracted in full**. The failures are refusals (402/403: Le Monde, Dark Reading, Dezeen, FT,
L'Usine Nouvelle) and very short release notes. Back then the filter still scored on title +
summary, on the grounds that reading 100 to 200 pages per run to discard half of them was not
worth the cost. **Reversed on 2026-11-30** (see above): measured that day on local-ai, reading
127 new articles took 10 s and scoring the 101 kept ones on their text 30 s (21 batches,
~94K input tokens, `qwen3.5:9b` 100% GPU at `num_ctx` 16,384) — and a judgment on a title is
not a judgment.

## Grounding verification (grounding node, always active)

Safety net of the doctrine. For each paragraph using the vocabulary of the
trend (« tendance », « convergence », « l'industrie », « pointe vers »… — French entries kept
next to their English equivalents, see Language), the node counts the **distinct**
sources cited via the `[N]`, and flags those under `pipeline.min_sources_per_trend`.

Deterministic, pure Python, no LLM — same philosophy as the accounts and regulatory nodes. The defect
is counted, not interpreted, and everything needed is already in the corpus.

Four design principles:
- **The unit is the SECTION, from one heading to the next.** Digests write a thesis at the opening
  of a section, without citation, then the detail paragraphs that carry the `[N]`. Counting per
  paragraph produced absurd alerts: on 2026-09-07, the box answered « 0 source
  cited » to a digest that opened with « au moins cinq sources indépendantes » ("at least five
  independent sources") — and that did cite five in the section. The check contradicted a digest that was right.
- **A hedge by the digest is never flagged.** « pas une tendance » ("not a trend"), « aucune tendance
  ne se dégage » ("no trend emerges"), « ce que je ne retiens pas » ("what I am not keeping"): this is exactly the behavior the doctrine
  asks for. Flagging it amounted to punishing the model for doing good work.
- **It flags, it never censors.** Programmatically removing a sentence produced by an LLM
  would damage the prose around it. The fundamental fix is upstream, in the prompt.
- **The alert is red, and the letter points to it.** The founding incident was only discovered by
  opening the cited article; a discreet note at the bottom of the page would have changed
  nothing. Until 2026-12-03 the box sat right under the digest; it is now in the dossier
  under the letter (the maintainer: the letter is what he reads and may publish), and the
  letter heading of each flagged section carries a small ⚠️ (`mark_flagged_sections`).
  Because the letter now says why a subject is a trend in plain words, `TREND_MARKERS`
  gained that vocabulary ("plusieurs laboratoires", "semaine après semaine", "since the
  autumn", "keeps coming back"…): without it a single-citation "several labs since the
  autumn" went unflagged (review, 2026-12-03). On the 62 archived digests the additions
  catch no claim the older patterns missed.

**The check must be finer than what it checks, never the reverse.** A box that
contradicts a correct digest destroys trust in both. When in doubt, stay silent.

**Figures (since 2026-10-15).** For each line of the digest that cites articles,
every number written must be found in the full text of at least one of the cited
articles (`check_figures`). Deliberate asymmetry: on the digest side, only clean numbers are
extracted — no dates, no versions, no identifiers, no years, no integers under 10; on the
article side, any writing is accepted (« 1,5 », « 1.5 », « 1 500 », « 2.3bn »). A line that
cites an article not read in full is not verified: when in doubt, stay silent. The figures that
the synthesis prompt itself supplies outside the articles (profile instructions, machine
inventory) are accepted everywhere (`prompt_context`): until 2026-11-20, almost every
local-ai digest flagged « 3090 », « 24 » or « 27 » — the card, its memory, the installed
model — as absent from the cited article. Orange
box and not red: a missing figure may be a unit conversion, you have to go and look.

The threshold is set in `settings.yaml`. Raising it makes digests rarer and
safer, which is the desired direction. The same number feeds the synthesis prompt and the
verification: a single source of truth.

## Cross-examination of the digest (audit node, optional)

The digest is written by a local model of 27 billion parameters. Nothing guarantees it
is right: it has already built a convincing narrative from a single article. The `audit` node has it
reread by a frontier model with web access, which scores six criteria out of 10:

| Criterion | Question |
|---|---|
| Factual grounding | Is each claim supported by an article of the corpus? |
| Over-interpretation | Does the digest generalize from too thin a base? |
| Representativeness | Does the corpus reflect what the sector actually talked about? |
| Source diversity | Enough and varied, without excessive dependence? |
| Neutrality | Bias, sensationalism, unjustified angle? |
| Clarity for a new reader | Can someone who never read a previous letter follow each subject? |

**Clarity** (since 2026-12-03) is kept out of `overall`, which stays the judgment of trust,
so the history of overall ratings remains comparable; older rows have it empty. The judge
also receives the **dossier** (`dossier_md`) and is told the letter is meant to stand alone
and the dossier carries the confidence and what was set aside: without it, it blamed the
letter for caveats "removed" that sat in the dossier, or asked for source counts in the prose
the letter deliberately leaves out.

The verdict is displayed under the digest, and the scores are persisted in `digest_audits`: the
fundamental question is not "is this digest good" but "is the local setup improving".

**Disabled in the shipped settings** (`audit.enabled: false`). The reference deployment has run
it on every profile since 2026-11-27; the measurements below come from there.

**The judge** is `claude-opus-5-5` (since 2026-11-27; it was `claude-opus-5`), effort `high`
set explicitly (Opus 5.5 defaults to `medium`), streaming with `max_tokens` 32,000: its
thinking cannot be turned off and counts as output, so the old 8,000 would cut the verdict
off. **It reads each article's full text**, capped at 8,000 characters (`MAX_FULL_TEXT_CHARS`),
or its RSS summary labelled "NOT read in full" — until 2026-11-27 it only saw 400 characters
of summary, so every figure taken from the body of an article looked ungrounded and the
first criterion was unanswerable. Measured that day on the four weekly profiles then in use:
220,000 to 270,000 characters for 50 articles, ~55,000 to 68,000 input tokens. A safety
`refusal` (with its category) and a cut-off answer (`max_tokens`) are reported as such, not as
an "unusable response".

**Two backends** (`audit.backend`):
- **`claude_cli` (default)** — headless Claude Code (`claude -p`), logged in with the user's
  own **Claude subscription**: nothing billed per call, the audit counts against the plan's
  usage limits. Isolated so the judge sees only what we give it: run from
  an empty temporary directory, `--safe-mode` (no CLAUDE.md, skills, plugins, hooks, MCP),
  `--setting-sources ""`, `--strict-mcp-config`, `--tools WebSearch` as the only tool,
  `--permission-mode dontAsk`, our reviewer prompt as `--system-prompt`,
  `--no-session-persistence`. **Not `--bare`**: it reads only `ANTHROPIC_API_KEY` and never
  the subscription login. `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` are removed from the
  child's environment: in `-p` mode Claude Code always prefers a key, and `.env` would
  silently move the bill to the API. Terms (Claude Code legal page): subscription login is
  for "ordinary use" and an end user's own subscription; products or services for others
  need an API key — switch to `api` if the digests ever go to third parties. **The
  login expires about monthly and using it does not extend it** (`claude auth status
  --text`, "Sign-in ends"): 10 days before, the audit adds a warning to the run report;
  then `/login` in Claude Code on the machine.
- **`api`** — the Anthropic SDK (`uv sync --extra audit`), `ANTHROPIC_API_KEY` in `.env` or
  `ant auth login`, billed to an Anthropic Console organization. **API usage is never
  charged to a claude.ai plan** (until 2026-11-27 this file said `ant auth login` used "a
  Claude plan" — wrong); Max includes monthly API credits that can be linked to one Console
  organization (claude.ai > Settings > Billing).

**First real audit, 2026-11-27** (general-ai, `--dry-run`, `claude_cli`): 101 s, 265,504
input tokens (each web search turn resends the ~60,000-token corpus) and 9,034 output
tokens, i.e. $1.29 at API list price — what the `api` backend would bill; nothing with the
subscription. Verdict 4/10, in French, precise and checkable: a convergence built from four
texts that do not talk about the same thing, several misattributions ("canards" for the
digital *canaries*, Meta instead of the local utility), the biggest events of the period
under-weighted. The cost is computed from the usage the call reports and displayed under the
verdict (labelled "covered by the Claude subscription" with `claude_cli`); the rates are in
`settings.yaml`, not in the code.

**A report that explains (since 2026-11-27; the requirement: "it must really help me
understand and improve").** The judge is told how the digest was made — a short pipeline
description (`pipeline_description(settings)`, built from settings.yaml, and stating which
checks are deliberately lenient and why — otherwise the reviewer proposes undoing them), the
synthesis prompt as actually sent minus the articles
(`synthesis_instructions` in the state), the results of the grounding and figure checks with what they could cover (`checks_coverage`),
and for each article the **brief the local model received** next to the full text. With
that it ties each defect to a stage. It returns, besides the five scores: per criterion
*why / what is right / what is wrong / what would raise it*, strengths, defects with
severity, biases, a **diagnosis** (symptom → likely cause → stage → change → expected
effect, each marked *observed* or *hypothesis*) and missed topics. The email shows the
rating, verdict, three findings to read first and one line per criterion under the digest
(`AUDIT_SLOT`), and the full report at the bottom, before the run log (`AUDIT_REPORT_SLOT`,
removed by `send` when unused). All reviewer text is HTML-escaped. **The email's run log
is rendered by the writer, before the audit runs**: an audit failure or an expiring-login
warning is therefore shown inside the audit section itself, never only in `errors`.
Second real audit (general-ai dry-run, 2026-11-27): 5/10, 201 s, 313,505 → 20,291 tokens
($1.71 at API list price, not billed). Its diagnoses were mostly *observed*: briefs that
miss the nuance of the full text (Inner Mongolia called a "gas" region while the article
says wind), newsletters whose brief picks the wrong item, **Nature pages whose "brief" is a
JavaScript error message counted as read in full** — removed by `clean_extracted` since 2026-11-30. It also proposed
counting trend sources per paragraph — exactly the design this file rejects (see grounding):
the reviewer had not been told why the checks are lenient, which is now in its description.
Known risk: the audit adds ~30 KB to the email (77.7 KB in total for general-ai); Gmail
clips messages over ~102 KB, which would hide the bottom of the report and the run log on a
large profile — watch the size when a profile has many sources.

**Score experiments (since 2026-11-28).** `docs/score-experiments.md` records every attempt to
raise the audit scores of two measured profiles — one atomic change per iteration, measured by
a dry-run of both profiles with their audit, kept only if it beats the baseline, and documented
either way with the scores and a plausible explanation. Read it before changing the brief,
the synthesis rules or the checks: it says what was already tried and why it failed.

**Following the audits over time.** `uv run trendsonar audit-report` prints, per profile,
one line per audit (six criteria, overall, cost), the trend of the recent half against the
earlier half (at least four audits; under one point is "stable"), and with `--details` the
verdicts, contested passages and missed topics. **The `/audit-review` skill**
(`.claude/skills/audit-review/SKILL.md`), run on request, reads those audits, keeps
only the defects that recur across audits or profiles, traces each one to the prompt rule or
check responsible, and proposes fixes through `/feature`. The audits are **never fed back
into the synthesis prompt automatically**: the cloud model challenges the digest, it must not
co-write it — that is what keeps the exception narrow.

**Contract:** the audit can neither modify the digest nor prevent it from being sent. Any failure on
its side lets the digest through with a ⚠️ line in the run report. The shared prompt
lives in `src/trendsonar/nodes/audit.py`; each profile's reader, signals, noise and `coverage`
(`reader.yaml`) tell the judge what good coverage means for its reader.

## Complementary search (SearXNG, optional)

RSS feeds are a fixed list: they cannot say whether a topic is seen **elsewhere**.
When `search.enabled` is `true`, the `collect` node sends after the feeds 3 to 5 queries
per profile (`search_queries` in `sources.yaml`) to a local SearXNG instance
(`deploy/searxng/`, see its README). The results become ordinary articles and
follow the whole pipeline. **The goal is the diversity of independent sources, not
freshness** — the doctrine applies here as everywhere. A profile with an angle that no RSS
feed covers depends on it.

**Disabled in the shipped settings** (`search.enabled: false`); the reference deployment has
run it since 2026-10-07 as the user systemd unit `searxng-trendsonar.service`, started at boot.
Image pinned to a version at least two weeks old (`2026.9.23-dcf1d477a`): a same-day image has
not had time to reveal its regressions. At `false`, the pipeline is strictly the RSS-feed one.
Instance absent → ⚠️ line in the log, error in the report, run continued.

**What measurement imposed (2026-10-07).**
- Category `news` only. `general` returned listing pages (« 65 adoption
  stats »), LinkedIn posts, and no date on 29 results.
- **Dates**: Bing News, the most productive engine, does not fill `publishedDate` but puts
  « 3 hours ago | Yahoo Finance » in `metadata`. We interpret this relative date, to the
  day. On two real trials, 15/15 then 14/15 results dated. A result without a
  date takes the query time, exactly like an undated RSS feed in `collect`, and
  it is counted in the log.
- **Source name = root domain** (`yahoo.com` for finance.yahoo.com and news.yahoo.com),
  except shared hosts (Substack, Medium…) where it is the subdomain. This is the name that
  `grounding` counts: never "SearXNG".

**False multiples — the real difficulty.** A search readily brings up the same announcement
relayed by several sites, which would fabricate as many "independent sources". In the
real run, four sites relayed the same UK government press release under four different
titles; the 0.78 similarity of the dedup node merged none of them. Hence, in
`select_articles`: canonical URL, exclusion of social networks and msn.com (republishing),
exclusion of press releases by URL pattern, exclusion of domains already covered by
our feeds, **same story** (Jaccard ≥ 0.3 on the words of the titles, between search
results), then **one article per domain**, fifteen at most. The "same story" check
remains imperfect: it merged three of the four titles, not the fourth. RSS titles are not
compared: that an outlet outside our feeds covers a topic from our feeds is
the information the search came to find.

**Measured effect, real general-ai run of 2026-10-07** (database copied, no email):

| | Before | After |
|---|---|---|
| Distinct sources in the 14-day window | 24 | 37 |
| Distinct sources in the synthesis selection (50) | 18 | 21 |
| Search articles in the selection | 0 | 2 |

15 articles brought in (out of 33 results from 5 queries), 13 pass the filter — which is
generous, it is an entry gate. The digest cited the two that reached the synthesis,
on a line of « À savoir » ("Good to know") and not as a trend. Both carried the same announcement: the
false multiple above, discovered this way, fixed afterwards.

**Assumed fragility.** Upstream engines suspend themselves (Brave, Google News, Reuters dropped
out during the trials); the log lists the suspended engines. If Bing News drops out
in turn, the search brings nothing more and says so.

## Useful commands

```bash
# From the checkout (uv run manages the venv); installed with `uv tool install`, drop `uv run`
uv run trendsonar init                               # create ~/.config/trendsonar (settings only)
uv run trendsonar configure                          # interview → a new profile's reader.yaml
uv run trendsonar configure --profile local-ai --llm claude:haiku   # refine a brief
uv run trendsonar configure --profile local-ai --sources            # sources step only
uv run trendsonar configure --profile local-ai --validate           # check on real articles
uv run trendsonar check                              # validate config, Ollama, credentials
uv run trendsonar run --profile security
uv run trendsonar run --profile local-ai --force    # bypass dedup
uv run trendsonar run --profile general-ai --dry-run   # whole pipeline, nothing delivered
# --force and --dry-run skip dedup: `read` downloads every feed entry and the filter scores
# them all — noticeably heavier than a normal weekly run
uv run trendsonar run --profile local-ai --dry-run --llm claude:opus   # every LLM call on Claude
uv run trendsonar run --profile local-ai --dry-run --no-collect     # stored corpus only, no feed
uv run trendsonar --home ~/ts-home run --profile security        # config in ~/ts-home/config
TRENDSONAR_HOME=~/ts-home uv run trendsonar run --profile security  # same, by variable
uv run trendsonar audit-report --details             # audit ratings over time

# Check the available Ollama models
ollama list

# systemd logs
journalctl --user -u "trendsonar@*.service" -f
journalctl --user -u trendsonar@local-ai.service -n 50
```
