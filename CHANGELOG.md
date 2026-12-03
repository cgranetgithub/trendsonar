# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this
project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Until 1.0.0,
a minor version may change the configuration format; such changes are listed here.

## [Unreleased]

### Changed (breaking)

- **A profile describes its reader; the package writes the prompts.** `reader.yaml` (reader,
  domain, signals, noise, focus, implication; optional too_broad, also_relevant, angles,
  coverage, tone, threshold) replaces `prompts.yaml`, which is now refused with a message.
  `trendsonar/reader.py` builds the filter criteria, theme scope, summary focus, synthesis
  prompt and audit context from it; the doctrine, structure and rigor rules live in the
  package. See docs/configuration.md and docs/writing-a-profile.md.
- **One writer.** The counted-signals digest (`trend_digest`) is the only one: the classic
  `brief` + `synthesize` path, its balanced selection and the `trends` feature are removed
  (an old `trends` in `features` is reported as unknown). The settings
  `synthesis_window_days`, `min_articles_for_synthesis`, `max_per_source_in_synthesis` and
  `synthesis_content_days` are no longer read.
- **No example profile.** `trendsonar init` copies `settings.yaml` and `.env.example` only.

### Added

- **`trendsonar configure`**: an interview, in the digest language, that writes a profile's
  `reader.yaml` (and `profile.yaml`). Each round the model drafts the brief and scores six
  dimensions; the code shows the precision out of 10 and asks about the weakest part; a
  subject too narrow to show a trend is flagged. `--profile NAME` refines an existing brief.
  A sources step follows: outlets named by the model and found by the local search engine,
  each feed autodiscovered, fetched through the public-address check and shown with its
  latest titles; the user keeps or refuses each one, and `sources.yaml` gets the kept feeds
  and generated search queries. `--sources` runs that step alone. Then a check on real
  articles: about 30 recent articles of the feeds, read in full and scored by the filter
  prompt; the user names the kept and rejected ones the filter got wrong, the interview
  rewrites the brief from those disagreements, and the disputed articles are scored again.
  Nothing is written to the database. `--validate` runs that check alone.

- **Claude backend for every LLM call** (`trendsonar/llm.py`, `settings.yaml > llm`):
  `backend: claude_code` sends the filter, brief, summary, writing, rankings and family
  calls to ONE Claude model through headless Claude Code (`claude -p`) on the user's own
  subscription; `ollama` (default) is unchanged. Embeddings stay on Ollama. `--llm ollama |
  claude | claude:<model>` on `run`, `backfill-themes` and `draft-families` overrides it.
- **`run --no-collect`**: no feed is read, the run works on the stored corpus — to compare
  models on identical articles.

- **Theme registry** (`trendsonar/themes.py`, tables `themes` and `article_themes`): the
  filter tags every kept article with ONE theme, reusing an existing theme (shortlisted
  by the embedding model `ollama.model_embed`, default `bge-m3`) or creating a new one. First
  step of trend detection by counting themes over time. Optional profile settings
  `themes.domain` and `themes.too_broad` in `prompts.yaml`.
- **Theme families** (`families.yaml`, optional, per profile): the maintainer's list of
  sections; the filter model classifies every theme into it (`theme_family`), and every
  theme is reclassified when the list changes.
- **`trendsonar backfill-themes`**: tags the last N months (default 3) of a profile's
  corpus with the filter's code, reading the texts still missing; only articles read in
  full count. Idempotent.
- **`trendsonar draft-families`**: drafts a `families.yaml` from the profile's themes.
- **`trends` node** (`trendsonar/trends.py`, after the filter, every profile): counts
  independent sources per theme and family in 7-day windows by publication date (press
  releases excluded, active sources as denominator) and detects spikes and rises; logged in
  the run log, passed on in `state["trends"]`. Settings under `trends.*`.
- **Feature `trends`**: the digest is written by `trend_digest` with the profile's own
  synthesis prompt, built on the counted signals and on summaries of the articles behind
  them (cached in `articles_corpus.digest_summary`), fitted to the context; the counts and
  weekly curves are written by the program in a box above the text. The audit judge is told
  how such a digest is made and sees each article's summary and full text.
- **Press-release flag** (`articles_corpus.press_release`), set by the filter.
- **Documentation**: README "How it works" overview (pipeline diagram with both writing
  modes, data model); `docs/architecture.md` describes themes, families, trend counting and
  the trend digest; design decision 21 records why trends are counted.

- **`read` node**, between `dedup` and `filter`: every new article (RSS and search) is
  downloaded and its main text extracted and cleaned of page chrome (`clean_extracted`:
  GitHub session banners, the Nature JavaScript box, a French cookie banner, The Decoder
  subscription box when it trails the text; explicit teasers are dropped, a marker counting
  only near the end of the text or in a short one). A page too short after the precise
  extraction gets a second, recall-oriented extraction. Only a cleaned text of at least
  `pipeline.min_article_chars` characters goes on to the filter; if every download fails,
  the run log line is ❌ and an error is reported.
- **Setting `pipeline.min_article_chars`** (default and shipped value 1,500): the minimum
  length of an article's text, the same for every source and every profile. Validated as an
  integer ≥ 0.

### Changed

- **The email chrome follows the digest language.** Every label around the digest — header
  ("Veille Local AI · 3 décembre 2026 · 43 articles analysés"), count box, sources, run-log
  title and headers, grounding, figures, accounts, regulatory and audit boxes, footer,
  default email subject, and the "model not found" and "run interrupted" alert emails — is
  now in `digest.language` (or the profile's `language:`), and `<html lang>` carries its
  code. English and French are built in (`trendsonar/chrome.py`); another language is
  translated once by the synthesis model and cached in `<data>/i18n/`, and any failure gives
  English labels with a warning in the run's errors, never a lost digest. The run-log lines
  and error messages stay in English (diagnostics). A custom `email.subject` and the
  accounts box's `settings.title` are shown as written.
- **The filter assesses each article alone** (one call, JSON answer: score, themes,
  press-release flag) on up to 12,000 characters of its text, in publication order,
  instead of batches of five excerpts: batch scores depended on the neighbouring articles.
  The shipped `model_filter` is now `qwen3.8:27b`. The calibration line adds that a press
  release without independent evidence stays at 0-4.

- **The filter scores the full text**, not the title and RSS summary (first in batches of 5
  showing 4,000 characters per article, then each article alone on 12,000 characters, see
  above), `num_ctx` 16,384 on the filter model. Profile prompts keep their `{summary}`
  placeholder, which the individual fallback now fills with the same text excerpt — no
  configuration change needed.
- **`fulltext` is renamed `brief`** in the graph and the run log. It no longer downloads new
  articles (the filter stores their text in the corpus); it only writes the extractive
  briefs, and on the first runs reads once the corpus rows collected before this change.
- **Only articles read in full can be selected** for the synthesis: `fetch_status = 'ok'`
  and a text of at least `min_article_chars`. `short` is a new final `fetch_status`.
- **Final rejections are marked seen**: articles turned down by `read` as `short`, `blocked`
  or `empty` are marked seen after a successful delivery, so they are not downloaded every
  week; failed or refused downloads are retried on the next run.

## [0.1.0] - Unreleased

First public release.

### Added

- **Pipeline** orchestrated with LangGraph, one run per profile: `collect` (RSS feeds, plus
  optional search) → `dedup` (articles already delivered, near-duplicate titles) → `filter`
  (light local LLM score, kept articles stored in a sliding-window corpus) → `fulltext`
  (local full-text extraction with trafilatura, verified extractive excerpts) → `synthesize`
  (balanced selection over publication days and sources, heavy local LLM, Markdown to HTML)
  → `grounding` (independent sources per trend claim, figures absent from the cited article;
  deterministic) → `send`.
- **Digest memory and rigor rules** added by the code to every synthesis prompt: headings of
  the last digests sent, so a trend already developed is not repeated.
- **Resilience contract**: each node degrades the run instead of killing it, articles are
  marked seen only after a successful delivery, a degraded digest still goes out with its run
  log, email delivery is retried, and an exception outside the nodes sends an alert and
  exits with an error. A preflight waits for Ollama and checks that the configured models exist.
- **Optional features** declared per profile in `profile.yaml > features`: `accounts`
  (deterministic signals on followed companies), `regulatory` (verified regulatory deadlines
  with a countdown), `model_rankings` (model notoriety weighted by freshness, extracted from
  the corpus) and `machine_inventory` (installed Ollama models passed to the synthesis).
- **Delivery** by `smtp` (STARTTLS or implicit TLS, certificate verified, credentials in
  `.env`) or `file` (the archived HTML digest is the delivery). Every digest is also archived
  as HTML and Markdown.
- **Digest language** chosen in `settings.yaml > digest.language`, overridable per profile.
- **CLI** `trendsonar` with `run` (`--profile`, `--force`, `--dry-run`), `check` (configuration,
  credentials, Ollama and models), `init` (scaffolds a configuration from the packaged
  examples), `daemon` (scheduler mode for troubleshooting) and `audit-report`; `--home` and
  `TRENDSONAR_HOME` select the configuration and data folders, XDG folders otherwise.
- **Configuration validation** listing every problem with its file before a run.
- **Packaged examples**: neutral `settings.yaml` and three example profiles (`security`,
  `general-ai`, `local-ai`), copied by `trendsonar init`.
- **SSRF guard**: full-text fetching refuses non-`http(s)` URLs and hosts resolving to
  non-public addresses, on every redirect hop.
- **Optional SearXNG search** (`search.enabled`, off by default) against a local instance,
  with protections against false multiples (same story relayed by several sites, press
  releases, republishers); a deployment in `deploy/searxng/`.
- **Optional audit** (`audit.enabled`, off by default): a frontier model rereads the digest
  and its corpus and rates it on five criteria, with a diagnosis per pipeline stage; it can
  neither edit nor block the digest. Backends `claude_cli` and `api`; ratings over time with
  `trendsonar audit-report`.
- **systemd user units** in `deploy/systemd/`: a template service and example weekly timers.
- Offline test suite (network cut during the run) and CI running pytest and ruff.
