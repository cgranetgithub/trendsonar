# Architecture

trendsonar is a linear [LangGraph](https://github.com/langchain-ai/langgraph) pipeline that
turns hand-curated RSS feeds into a trend digest, delivered by email or as an HTML file. Every
model call goes to a local [Ollama](https://ollama.com) server by default; the cloud is used
only by two optional switches, both off by default: the `audit` node, and the Claude backend
(`llm.backend: claude_code`, `trendsonar/llm.py`), which sends every LLM call to one Claude
model through headless Claude Code, with its own database and archive per model. This document describes how the pieces
fit together. Why they are built this way is in [design-decisions.md](design-decisions.md).

## The idea in one paragraph

trendsonar detects underlying trends, not news. Every new article is read in full and judged
alone on its text; each kept article is tagged with **one theme** from a registry that grows
with the corpus; themes are grouped into **families**, a list the maintainer owns. A trend is
then a fact computed in Python: the number of **independent sources** (distinct outlets,
press releases excluded) per theme and per family, **week by week**, compared with that
subject's own past. The digest explains only what the counting says is rising, and "nothing
salient this week" is a valid digest. Two writing modes exist side by side:

- **classic mode** (profiles without the `trends` feature — the three shipped examples):
  `brief` + `synthesize`, where the synthesis model receives a balanced selection of 50
  articles and is asked to find the trends itself. The counting still runs, and its signals
  are written to the run log only;
- **trend mode** (feature `trends`): `trend_digest` writes one digest with the profile's own
  synthesis prompt, built on the counted signals and on summaries of the articles behind
  them, with the counts written by Python.

## Pipeline

`src/trendsonar/graph.py` (`build_graph`) builds the graph for one profile. It is strictly
linear: there is no conditional exit, and the pipeline always reaches the writer
(`synthesize` or `trend_digest`) even when the day brings no new article, because the digest
works on an accumulated corpus and handles the "not enough material" case itself. The
writing mode and four stages are chosen when the graph is built, never at run time:

- `brief` + `synthesize` **or** `trend_digest` — the latter if the profile declares the
  `trends` feature;
- `regulatory` — present if the profile declares the `regulatory` feature;
- `accounts` — present if the profile declares the `accounts` feature;
- `audit` — present if `settings.yaml > audit.enabled` is `true`. When it is `false` the node
  is not in the graph at all and the pipeline is fully local.

The preflight check is not a graph node: `main.run` performs it before building the graph.

```mermaid
flowchart TD
    start(["trendsonar run --profile NAME"]) --> pre{"Preflight - main.py<br/>Ollama answers? models installed?"}
    pre -->|"no, after waiting up to 5 min"| alert["Alert email, exit 1"]
    pre -->|"yes"| collect

    collect["collect<br/>RSS feeds + optional SearXNG queries"] --> dedup["dedup<br/>already seen + similar titles"]
    dedup --> read["read<br/>every new article in full - trafilatura,<br/>cleaned, kept if at least min_article_chars"]
    read --> filter["filter<br/>per article: score + one theme + press flag<br/>model_filter, bge-m3 shortlist;<br/>then themes classified into families"]
    filter --> trends["trends<br/>independent sources per theme and family,<br/>per week: spikes and rises"]
    trends --> regulatory["regulatory<br/>verified deadlines - feature"]
    trends -.->|"without the regulatory feature"| writer
    regulatory --> writer{"feature trends?"}
    writer -->|"no: classic mode"| brief["brief<br/>extractive brief per selected article - model_filter"]
    brief --> synthesize["synthesize<br/>balanced 50-article selection + digest - model_synthesize"]
    synthesize --- rankings["rankings extraction, inside synthesize<br/>model_filter, feature model_rankings"]
    writer -->|"yes: trend mode"| trend_digest["trend_digest<br/>counted signals + article summaries,<br/>profile prompt - model_synthesize"]
    synthesize --> grounding["grounding<br/>independent sources + figures"]
    trend_digest --> grounding
    grounding --> accounts["accounts<br/>signals on followed companies - feature"]
    grounding -.->|"without the accounts feature"| audit
    accounts --> audit["audit<br/>frontier-model review - audit.enabled"]
    accounts -.->|"audit disabled"| send
    grounding -.->|"neither accounts nor audit"| send
    audit --> send["send<br/>SMTP or file, then mark seen"]
    send --> done(["exit 0, or exit 1 if delivery failed"])

    classDef llm fill:#fde2c4,stroke:#c26a00,color:#000
    classDef det fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef optional stroke-dasharray: 5 5
    classDef cloud fill:#f3e8ff,stroke:#7e22ce,color:#000
    class filter,brief,synthesize,rankings,trend_digest llm
    class collect,dedup,read,trends,regulatory,grounding,accounts,send det
    class audit cloud
    class regulatory,rankings,accounts,audit optional
```

Legend: orange nodes call a local LLM through Ollama; blue nodes are deterministic Python;
the purple node calls a cloud model; a dashed border marks a stage that only exists when a
feature or setting enables it. Dotted arrows show the edge `build_graph` adds instead when an
optional stage is absent. The `feature trends?` diamond is not a node: `build_graph` puts
either `brief` → `synthesize` or `trend_digest` in the graph. `rankings` is not a node
either: it is a second LLM call made by `synthesize` after the digest is written, with its
own run-log line.

### What each node does

| Node | Module | LLM | Reads | Produces |
|---|---|---|---|---|
| `collect` | `nodes/collect.py`, `nodes/search.py` | no | `sources.yaml` feeds; SearXNG if `search.enabled` and the profile has `search_queries` | `articles_raw` |
| `dedup` | `nodes/dedup.py` | no | `seen_articles` (unless `--force`) | `articles_raw` without already-seen articles and without titles more similar than `SIMILARITY_THRESHOLD` (0.78) |
| `read` | `nodes/fulltext.py` (`make_read_node`) | no | `articles_raw`; every page downloaded (public addresses only), extracted, cleaned (`clean_extracted`) | `articles_read` (text ≥ `pipeline.min_article_chars`, each with `full_text`), `articles_rejected` (`short`, `blocked`, `empty`) |
| `filter` | `nodes/filter.py`, `themes.py` | `model_filter`, `reasoning=False`, JSON mode, `num_ctx` 16,384, one call per article in publication order; `model_embed` (bge-m3) for the theme shortlist | `articles_read` (title, source, up to 12,000 characters of the text), the profile's filter criteria, `threshold`, `themes` settings and `families.yaml`, the theme registry | `articles_scored`, `articles_filtered`; inserts the kept articles with their `full_text` and `press_release` into `articles_corpus`, their theme into `themes` / `article_themes`; classifies new themes into `theme_family` |
| `trends` | `nodes/trends.py`, `trends.py` | no | `article_themes`, `themes`, `theme_family`, `articles_corpus` (source, publication date, press flag) over the last 12 weeks | `trends` (the week's signals, strongest first, 5 at most), `trends_info`; one run-log line |
| `regulatory` | `nodes/regulatory.py` | no | `regulatory_calendar.yaml` | `regulatory_context` (HTML box), `regulatory_prompt` (text for the writer's prompt) |
| `brief` (classic) | `nodes/fulltext.py` (`make_brief_node`) | `model_filter`, `reasoning=False` (sentence picking) | the same selection `synthesize` will load (`_load_corpus`); before it, the window's rows never read (transition) and the cached texts (cleaned again) | `brief` in `articles_corpus`; for transition rows also `full_text`, `fetch_status`, `fetched_at` |
| `synthesize` (classic) | `nodes/synthesize.py`, `nodes/rankings.py` | `model_synthesize`, thinking on, `num_ctx` = `ollama.num_ctx_synthesize`; plus `model_filter` for the rankings extraction | `articles_corpus` (balanced selection), previous Markdown archives, `regulatory_prompt`, rankings and machine inventory when the features are on | `digest_md`, `digest_html`, `corpus`, `prompt_context`, `synthesis_instructions`, `report_path`; writes the archives |
| `trend_digest` (trend mode) | `nodes/trend_digest.py` | `model_synthesize`, thinking on, temperature 0.3, `num_ctx` = `ollama.num_ctx_synthesize`; one call per signal | `trends`, `trends_info`, the articles behind each signal (`articles_corpus.full_text`), `regulatory_prompt` | the same keys as `synthesize`: `digest_md`, `digest_html`, `corpus`, `prompt_context`, `synthesis_instructions`, `report_path`; writes the archives |
| `grounding` | `nodes/grounding.py` | no | `digest_md`, `corpus` (with full texts), `prompt_context` | `grounding`, `figures`, `checks_coverage`; inserts its alert boxes into `digest_html` |
| `accounts` | `nodes/accounts.py` | no | `accounts.yaml`, `articles_raw` (every new article, before the `read` gate) | a signals box inserted into `digest_html` |
| `audit` | `nodes/audit.py` | cloud frontier model (`audit.model`) | `digest_md`, `corpus`, `synthesis_instructions`, `grounding`, `figures`, `checks_coverage`; told which mode wrote the digest | `audit`; summary and full report inserted into `digest_html`; a row in `digest_audits` |
| `send` | `nodes/send.py` | no | `digest_html`, `report_path`, `articles_scored`, `articles_rejected` | the delivery; then rows in `seen_articles` |

Because `trend_digest` keeps the output contract of `synthesize`, `grounding`, `accounts`,
`audit` and `send` work unchanged in both modes. The audit is told how a trend digest is made
and is shown the same full-text excerpts the writer read (`given_chars` on each corpus
article).

Where the models are used: assessing articles and classifying themes into families
(`filter`, `model_filter`), shortlisting themes (`model_embed`), choosing which sentences of
an article to keep (`brief`, whose output is verified word for word), and writing
(`synthesize` with its rankings extraction, or `trend_digest`). Deciding what is a trend
(`trends`, in trend mode), judging the digest (`grounding`), and anything that could tempt a
model to find what it is looking for (`accounts`, `regulatory`) are deterministic.

## Themes and families

`src/trendsonar/themes.py` holds the vocabulary the trends are counted in.

**Themes.** For each article it assesses, the filter is shown the 15 existing themes closest
to the article (`SHORTLIST_SIZE`; bge-m3 embedding of the title and first 1,500 characters
against each theme's "label: description"). In the same JSON answer as the score, the model
first states the article's subject in one sentence, then either reuses one of the shown
themes by number or creates a new theme (3–8 word label, one-sentence description, and why
no existing theme fits). Rules enforced in code:

- **one theme per article** — with two slots the second became a catch-all that inflated one
  theme's counts; only the first theme answered is kept;
- only articles **at or above the filter threshold** get a theme: an off-topic article must
  not create one;
- a theme keeps its founding definition (no centroid drift); a new label equal to an
  existing one (case-insensitive) reuses that theme;
- an article that already has a theme keeps it (no pile-up on `--force` or after a failed
  send);
- articles are assessed in publication order, so a theme founded by an earlier article can be
  reused by a later one;
- without the embedding model the shortlist falls back to the most used themes (warning in
  the run log and in `check`); themes created meanwhile get their vector later, and vectors
  of another embedding model (another dimension) are recomputed.

Optional profile settings `themes.domain` and `themes.too_broad` (`prompts.yaml`) tell the
model what the watch is about and which whole-domain themes it must not create.

**Families.** One theme per article fragments broad subjects (on local-ai, "open-weight
models for local coding agents" splits into harness, VRAM fit, quantization, RL training…).
`families.yaml` in the profile folder is the maintainer's list of sections
(`families: [{label, description}]`). `sync_families` asks `model_filter` to put each theme
into one family, or outside them all (`theme_family.family = ''`). Measured before building
it: the 27B could not invent a good grouping of ~200 themes, but classifies into a fixed list
reliably — so the list is human, the classification is the model's.

**Lifecycle.**

- `sync_families` runs at the end of the `filter` node (when it assessed articles) and at the
  end of `backfill-themes`. It classifies the themes not classified yet; an unusable answer
  leaves a theme unclassified, retried at the next sync. Never fatal.
- The list's fingerprint (`families_hash`: labels and descriptions, in order) is stored in
  `registry_meta`. When `families.yaml` changes, `theme_family` is emptied and **every theme
  is reclassified** (about 0.5 s per theme). Articles are never re-read for that, and since
  counts are recomputed from dated rows, a new family has its whole history at once.
- An invalid `families.yaml` disables the families with a warning (`check`, run log); it never
  cancels a run. Without the file, counting happens at theme level only.
- `trendsonar draft-families --profile NAME` asks `model_synthesize` for 10–20 families from
  the current themes and writes a validated draft to `families.draft.yaml`, never to the live
  file: the maintainer reviews it and renames it.

**Backfill.** `trendsonar backfill-themes --profile NAME [--months 3] [--limit N]`
(`backfill.py`) tags the last months of an existing corpus with the filter's own code, so the
trend counts have a baseline from their first run:

- it takes the corpus rows published in the window that have no theme and were never
  assessed (`themes_assessed_at` is null), oldest first;
- rows without a usable text are read now, with the same download, cleaning and length gate
  as `read`; final read statuses (`short`, `blocked`, `empty`) are never downloaded again;
  only articles read in full (≥ `min_article_chars`) enter the history;
- each article is assessed exactly as in `filter` and re-scored on the current scale; score,
  press-release flag and `themes_assessed_at` are written article by article, so an
  interrupted backfill resumes where it stopped;
- it refuses to start without the embedding model: a history tagged with the usage fallback
  would fragment, and tagged rows are never redone;
- it must not run while a timer run of the same profile is in progress (each process holds
  its own copy of the registry). Measured: about 3 to 5 s per article on `qwen3.8:27b`.

## Trend counting

`src/trendsonar/trends.py` (pure Python) turns tagged articles into signals; the `trends`
node (`nodes/trends.py`) runs it after `filter`, on every profile, and never fails the run
(a counting error leaves `trends` empty and is reported). Nothing is stored: every run
recomputes from the database.

**Facts.** One row per tagged article that is **not a press release**: article id, source,
day, theme, family (`''` outside the families, none without `families.yaml`). The day is the
**publication** date (the collection date as fallback, capped at today): the collection date
would pile weeks of backlog onto the first run.

**Weeks.** Rolling 7-day buckets ending on the run date: bucket 0 is the last 7 days, bucket 1
the 7 before, and so on up to `baseline_weeks` (12). Each subject's curve is its number of
independent sources per bucket, oldest to newest (13 values).

**Independent sources.** Distinct `source` values (feed or search outlet names) per bucket:
an outlet writing three times on a subject in a week counts once; press releases never count
(a release syndicated by five sites is one voice).

**Active sources** of a bucket are all the distinct sources with at least one fact in it. They
are the denominator of every share, so adding or losing a feed does not make subjects rise or
fall.

Each theme and each family is a subject. For each one:

- **Spike** (this week against its own past). `expected` = (the subject's sources summed over
  buckets 1–12 ÷ active sources summed over buckets 1–12) × active sources in bucket 0. A
  spike needs `observed ≥ 2` (`spike_min_sources`) and
  `(observed + 0.5) / (expected + 0.5) ≥ 3` (`spike_ratio`); the +0.5 keeps 2 against 0 from
  being infinitely surprising. A subject whose **first article** was published less than 14
  days ago (`new_subject_days`) has an expected count of about 0 by construction, so it needs
  3 sources (`new_min_sources`). The age comes from the first article, not from the theme's
  creation date: the backfill creates months of themes in a single day.
- **Rise** (the slow build-up over a month that no single week shows), checked when there is
  no spike. Share of active sources over the last 4 buckets (`rise_weeks`) ≥ 1.5 ×
  (`rise_ratio`) its share over buckets 4–12, with at least 6 **distinct** outlets over the
  recent 4 weeks (`rise_min_sources`; at least 3 for a new subject). Shares compare
  source-weeks with source-weeks; the threshold and the number shown are distinct outlets,
  so two outlets writing every week are two sources, not eight.

**Ranking.** Strength is `ratio × √observed` for a spike and
`(share_recent / share_before) × √distinct` for a rise. A theme signal whose family also has a
signal is attached to that family (`themes`) instead of being listed twice, and the family is
ranked by its strongest signal, its themes included. The `max_signals` (5) strongest go to
`state["trends"]`; `state["trends_info"]` records how many facts and weeks they were counted
on. Every threshold is a `settings.yaml > trends.*` key (see
[configuration.md](configuration.md#trends-optional)).

Measured after the local-ai backfill (77 tagged non-press articles over 12 weeks): one spike,
the family "Consumer and edge AI hardware", 4 independent sources this week against 1.0
expected, curve `0 0 0 0 0 0 0 1 1 0 1 0 4`; silent on everything else.

## The trend digest

`nodes/trend_digest.py`, used instead of `brief` + `synthesize` when the profile declares the
`trends` feature. **Counting decides what the trends are; the profile's own synthesis prompt
decides how they are written.**

A first version (one section per signal, 4-6 raw full texts each, a generic prompt) was
judged worse than the classic digest by the maintainer on 2026-12-01: hesitant, article by
article, no synthesis, the profile's tone and sections lost. The hybrid below replaced it
the same evening, after a mock-up he preferred to both.

- **Material.** For each signal (at most 5), up to 4 articles behind it (`select_articles`:
  recent first — 7 days for a spike, 4 weeks for a rise — one per outlet before any second,
  then 1 older one to show the change), plus up to 8 other articles kept in the last 14 days
  for the profile's other sections.
- **Summaries.** Each article is given to the writer as a summary that `model_filter`
  writes from its full text (up to 24,000 characters): 700-1,000 characters of prose (what is
  claimed, by whom, each figure attached to one subject, the date, only the caveats the
  article states, vendor claim vs measurement), then 3-6 passages copied from the article and
  kept only if found word for word (`verified_sentences`). A figure of the prose absent from
  the article (`grounding.figures_not_in`) gets the summary asked once more, then reduced to
  its verified passages. Cached in `articles_corpus.digest_summary` with a `[summary v2]` tag
  (an untagged v1 summary is written again). The writer may quote only those passages.
  With `summary.focus` in prompts.yaml the summariser is told what the reader looks for, to
  choose among details after the article's own main point; the cache tag then carries a hash
  of the focus.
- **One synthesis call** with the profile's `synthesize.prompt` (tone, sections, and
  `{inventory}` / `{rankings}` when the profile has those features) and the continuity block
  of the previous digests. The articles placeholder receives a "counted signals" block first:
  the trends to develop are these signals, each with a heading that states its thesis, as an
  analysis rather than a walk through the articles; the model may decline a signal that the
  articles show is one event covered by several outlets.
- **Context fit.** The prompt is estimated at 3.75 characters per token and must leave 12K
  tokens free for the thinking and the answer: other articles are dropped first, then the
  last article of the largest signal group. (The business-profile mock-up overflowed 32K
  without it and came back empty.)
- **Numbers by Python.** A short box above the text lists the signals with their counts and
  weekly sparkline; the model is told not to restate them.
- **Audit.** The corpus passed on carries each article's summary (as `brief`) and full text,
  so the judge can tell a summary defect from a writing defect.
- **Edge cases.** No article read in full in 14 days: a fixed "nothing salient" text, no model
  call. A failure: an explanation in the email. Neither is checked nor audited (`digest_md`
  stays empty).

## Shared state

The nodes communicate through a `WatchState` TypedDict (`src/trendsonar/state.py`). Each node
returns only the keys it changes; LangGraph merges them. `main.run` builds the initial state
with empty values for most fields. "The writer" below is `synthesize` (classic mode) or
`trend_digest` (trend mode).

| Field | Type | Filled by | Read by |
|---|---|---|---|
| `profile` | `str` | `main.run` | — (identification) |
| `run_date` | `str` (YYYY-MM-DD) | `main.run` | `trends`, `regulatory`, the writer, `audit`, `send` |
| `articles_raw` | `list[Article]` | `collect`, narrowed by `dedup` | `dedup`, `read`, `accounts` |
| `articles_read` | `list[Article]` | `read`: the new articles read in full whose cleaned text reaches `min_article_chars`, each with `full_text` | `filter` (the only list it scores) |
| `articles_rejected` | `list[Article]` | `read`: final rejections (`short`, `blocked`, `empty`); failed or refused downloads are in no list | `send` (marked seen with `articles_scored`) |
| `articles_scored` | `list[Article]` | `filter`: every article that received a reliable score, above the threshold or not | `send` (the list it marks as seen) |
| `articles_filtered` | `list[Article]` | `filter`: above the threshold, sorted, capped | `synthesize` (run statistics only), `main.run` (final log line) |
| `trends` | `list[dict]` | `trends`: the week's signals, strongest first, at most `trends.max_signals`. Each has `kind` (`spike` or `rise`), `level` (`theme` or `family`), `label`, `observed`, `expected` or `share_recent` / `share_before`, `new`, `strength`, `curve` (sources per week, oldest first), `article_ids` (newest first) and, for a family, the attached theme signals (`themes`) | `trend_digest` (classic mode: run log only) |
| `trends_info` | `dict` | `trends`: `{"facts": tagged articles counted, "weeks": weeks with data}` | `trend_digest` (intro and "nothing salient" lines) |
| `regulatory_context` | `str` | `regulatory` | the writer (inserts the box) |
| `regulatory_prompt` | `str` | `regulatory` | the writer (`{calendar}` placeholder, or appended to each section prompt) |
| `corpus` | `list` | the writer: the articles the digest was written from (`trend_digest` adds `given_chars`, the characters the model was given) | `grounding`, `audit`, `main.run` |
| `digest_md` | `str` | the writer; empty when no text was written by a model (insufficient corpus, quiet week, total failure) | `grounding`, `audit` |
| `digest_html` | `str` | the writer; boxes added by `grounding`, `accounts`, `audit` | `send` |
| `prompt_context` | `str` | the writer: the prompt(s) minus the articles | `grounding` (figures it supplies are not invented) |
| `synthesis_instructions` | `str` | the writer: the prompt(s) as sent, articles replaced by a placeholder | `audit` |
| `report_path` | `str` | the writer: the HTML archive it wrote | `send` (rewrites it with the final HTML) |
| `grounding` | `list` | `grounding`: trend claims under the source threshold | `audit` |
| `figures` | `list` | `grounding`: lines with a figure absent from the cited article | `audit` |
| `checks_coverage` | `dict` | `grounding`: how many trend claims and figure lines it could check, and whether the digest had headings | `audit` |
| `audit` | `dict` | `audit` | — (kept in the final state) |
| `errors` | `list[str]` | any node | the writer (rendered in the run log), `main.run` (exit code) |
| `run_log` | `list[LogEntry]` | every node appends one `LogEntry` (`node`, `icon`, `summary`, `duration_s`) | the writer (rendered under the digest), `main.run` (printed in full) |

An `Article` carries `id` (sha256 prefix of the URL), `title`, `url`, `source`, `published`
(ISO 8601), `summary`, `score`, `full_text` once the `read` node has kept it, and, for search
results only, `origin` (`"search"`, never persisted). The filter also sets `press_release`
on the articles it judged.

## Storage

Each profile has one SQLite database, `<data>/db/{profile}.db`, and one archive folder,
`<data>/reports/{profile}/`. Tables are created on first use (`CREATE TABLE IF NOT EXISTS`)
and older databases are migrated in place by adding missing columns.

```mermaid
flowchart LR
    subgraph db["data/db/PROFILE.db"]
        seen[("seen_articles<br/>id, url, title, seen_at")]
        corpus[("articles_corpus<br/>id, url, title, source, summary,<br/>published, score, collected_at,<br/>full_text, brief, fetch_status, fetched_at,<br/>press_release, themes_assessed_at")]
        themes[("themes<br/>id, label, description, created_at,<br/>created_from, why_new, embedding")]
        at[("article_themes<br/>article_id, theme_id")]
        tf[("theme_family<br/>theme_id, family")]
        meta[("registry_meta<br/>key, value")]
        rank[("model_rankings<br/>id, date, model, use_case,<br/>source, note, provenance")]
        aud[("digest_audits<br/>id, run_date, profile, model,<br/>5 criteria, overall, verdict, report_json,<br/>tokens_in, tokens_out, cost_usd, created_at, backend")]
    end
    subgraph reports["data/reports/PROFILE/"]
        html[/"DATE.html - digest as delivered"/]
        md[/"DATE.md - raw Markdown digest"/]
    end

    dedup["dedup"] -->|"reads"| seen
    send["send"] -->|"writes, after delivery"| seen
    filter["filter + backfill-themes"] -->|"kept articles, full text, press flag"| corpus
    filter -->|"creates, shortlists"| themes
    filter -->|"one theme per kept article"| at
    filter -->|"sync_families"| tf
    filter -->|"families hash"| meta
    trends["trends"] -->|"reads"| corpus
    trends -->|"reads"| at
    trends -->|"reads"| tf
    trend_digest["trend_digest"] -->|"reads full texts"| corpus
    brief["brief"] -->|"reads selection, writes brief"| corpus
    synthesize["synthesize"] -->|"reads selection"| corpus
    synthesize -->|"reads and writes, feature model_rankings"| rank
    audit["audit"] -->|"writes, reads history"| aud
    report["trendsonar audit-report"] -->|"reads"| aud
    synthesize -->|"writes"| html
    trend_digest -->|"writes"| html
    synthesize -->|"writes, reads 4 previous digests"| md
    trend_digest -->|"writes"| md
    send -->|"rewrites final HTML"| html
```

| Store | Created by | Written by | Read by |
|---|---|---|---|
| `seen_articles` | `dedup` (`_init_db`) | `send` (`_mark_seen`), only after a successful delivery and never with `--force` or `--dry-run` | `dedup` (`_filter_seen`) |
| `articles_corpus` | `filter` (`_init_corpus_db`); the four full-text columns are added by `init_fulltext_columns`, `press_release` and `themes_assessed_at` by `init_theme_tables` | `filter` (`_save_to_corpus`: `INSERT OR IGNORE` with `full_text`, `fetch_status = 'ok'` and `press_release`); `backfill-themes` (score, `press_release`, `themes_assessed_at`, texts it read); `brief` (`brief`; `full_text`, `fetch_status`, `fetched_at` for the transition rows and the texts cleaned again) | `trends` (source, dates, press flag); `trend_digest` (full texts of the articles behind a signal); `brief` and `synthesize`, both through `_load_corpus` with the same `min_article_chars`, so they see the same selection — only rows with `fetch_status = 'ok'` and a text of at least that length |
| `themes` | `init_theme_tables` (`ThemeRegistry`) | `filter` and `backfill-themes` (`ThemeRegistry.create`; vectors filled in later if the embedding model was down) | the filter's shortlist, `trends`, `draft-families` |
| `article_themes` | `init_theme_tables` | `filter` and `backfill-themes` (`ThemeRegistry.assign`), one theme per kept article, never replaced | `trends` (the facts), `draft-families` (theme sizes) |
| `theme_family` | `init_family_tables` | `sync_families` (end of `filter`, end of `backfill-themes`); emptied and rebuilt when the families list changes | `trends` |
| `registry_meta` | `init_family_tables` | `sync_families` (`families_hash`) | `sync_families` |
| `model_rankings` (feature `model_rankings`) | `synthesize` via `init_rankings_db` | `extract_and_save_rankings`, rows marked `provenance = 'corpus'` | `load_rankings_context`, which counts only `corpus` rows, weighted by freshness |
| `digest_audits` (audit enabled) | `audit` (`init_audit_db`) | `save_audit` | `load_history` (the trend shown under the verdict), `trendsonar audit-report` |
| `reports/{profile}/{date}.html` | the writer (`_save_report`) | the writer, then `send` rewrites it with the final HTML; with `delivery.method: file` that file is the delivery. `main.send_alert` and `main.send_failure` also archive their emails here | the reader |
| `reports/{profile}/{date}.md` | the writer (`_save_markdown`) | the writer | `_previous_trends` in `synthesize` (digest memory: the `## ` headings of the last 4 digests, excluding `-force-` files and the same day) |

`fetch_status` takes the values `ok`, `short`, `empty` and `blocked` (final: never fetched
again) or `failed` and `refused` (retried on the next run). `--force` and `--dry-run` runs
write their archives as `{date}-force-HHMM.html` / `.md` so they never overwrite or
impersonate a digest that was actually sent. Note that a dry run still writes to the corpus
and the theme registry: the articles it keeps and the themes it creates are real.

## Resilience contract

An unattended agent must never lose articles silently. The contract:

- **Each node wraps its body in `try/except`.** A failure degrades the run instead of
  killing it: the message goes into `errors` and a ❌ or ⚠️ line into `run_log`. Examples:
  `dedup` lets articles through unfiltered if the database is unreadable; `read` passes no
  article to the filter and marks none (they come back on the next run); a database error
  while tagging costs one article its theme, not the run; families that cannot be synced are
  retried next run; `trends` leaves no signal and the digest still goes out; `brief` lets the
  synthesis use RSS summaries for articles without a brief; `synthesize` and `trend_digest`
  send a digest that explains why writing was impossible; `audit` lets the digest through
  with a warning line.
- **Only `send` marks articles as seen, and only after a successful delivery.** `dedup`
  never writes. Until the digest has left, the run's articles stay new and come back on the
  next run: an Ollama or SMTP failure costs a run, never articles.
- **Only reliably scored articles are marked** (`articles_scored`), including those under the
  threshold so they are not re-scored every week. An unscored article is never marked. If
  the filter model or the theme registry is unavailable, nothing is scored and nothing is
  marked.
- **A degraded digest is still delivered**, with the run log and the errors: an empty email
  always explains itself.
- **Delivery is retried** 4 times over about 8 minutes (`SEND_RETRY_DELAYS_S` in
  `nodes/send.py`), except on an authentication refusal. A definitive failure makes the
  service exit with an error, so it shows in `systemctl --user --failed`.
- **The preflight check** (`check_models` / `wait_for_ollama` in `main.py`) waits up to 5
  minutes for Ollama at boot, then checks that `model_filter` and `model_synthesize` are
  installed. If not, `send_alert` sends an alert email through the send node's retry loop
  and the run exits 1 without touching any article. The embedding model is optional for a
  run (`check` warns when it is missing; `backfill-themes` refuses to start without it).
- **Last safety net in `main.run`:** an exception outside the nodes sends a "Run interrupted"
  email with the end of the trace (`send_failure`) and exits 1.
- **An invalid configuration** exits 2 with every problem listed (`ConfigError`), without an
  email, since the delivery settings themselves may be what is wrong. An invalid
  `families.yaml` is the exception: it only disables the families, with a warning.
- `main.run` prints the full run log at the end, because the digest is rendered before `send`
  and cannot contain the `send` line.

## Configuration resolution

`src/trendsonar/paths.py` resolves the configuration and data folders once per run, first match
wins: `--home DIR`, then `$TRENDSONAR_HOME` (both mean `DIR/config`, `DIR/data`, `DIR/.env`),
then the current directory if it holds `config/settings.yaml`, then the XDG folders
(`~/.config/trendsonar` and `~/.local/share/trendsonar`). A non-existent explicit home fails
instead of falling back. The loaded profile carries its `Paths`, and nodes reach files only
through `profile_paths(profile)`. `src/trendsonar/config.py` loads and validates the profile
(`load_profile`, `ConfigError`), including the optional `families.yaml`, and lists the
optional features (`FEATURES`). The full reference is in [configuration.md](configuration.md).

## Package layout

```
src/trendsonar/
  main.py          CLI, preflight, alert and failure emails
  paths.py         config / data / .env resolution
  config.py        profile loading and validation, FEATURES, has_feature, validate_families
  graph.py         build_graph: the LangGraph StateGraph, classic or trend mode
  state.py         Article, LogEntry, WatchState
  themes.py        theme registry (bge-m3 shortlist), families classification (sync_families)
  trends.py        counting independent sources per theme and family, spike and rise detection
  backfill.py      backfill-themes and draft-families commands
  audit_report.py  audit ratings over time (read-only)
  nodes/
    collect.py     RSS fetch and normalization; calls search.py
    search.py      SearXNG queries, result dates, false-multiple filtering
    dedup.py       seen_articles lookup, title similarity
    fulltext.py    read node (every new article downloaded — public addresses only —, extracted,
                   cleaned, length gate) and brief node (verified extractive briefs)
    filter.py      per-article assessment (score + one theme + press flag), articles_corpus
                   persistence, families sync
    trends.py      the trends node (wraps trendsonar/trends.py)
    regulatory.py  verified regulatory deadlines (feature regulatory)
    synthesize.py  classic writer: balanced corpus selection, prompt assembly, Markdown to
                   HTML, archives
    rankings.py    model mentions extracted from the corpus (feature model_rankings)
    trend_digest.py  trend-mode writer: counted signals + summaries, profile prompt (feature trends)
    grounding.py   independent sources per trend claim, figures absent from cited articles
    accounts.py    company signals (feature accounts)
    audit.py       frontier-model review (audit.enabled)
    send.py        SMTP or file delivery, retries, seen marking
  examples/config/ settings.yaml and three example profiles, copied by `trendsonar init`
deploy/systemd/    trendsonar@.service template and example weekly timers
deploy/searxng/    local SearXNG instance (settings, user unit, README)
```

## Command-line entry points

The package installs one command, `trendsonar` (`trendsonar.main:main`; `python -m trendsonar`
works too). `--home DIR` is accepted before or after the subcommand.

| Command | Function | What it does |
|---|---|---|
| `trendsonar run --profile NAME [--force] [--dry-run]` | `main.run` | One pipeline run. `--force` ignores the seen state; `--dry-run` runs everything, delivers nothing, marks nothing seen, and archives apart (it implies `--force`). |
| `trendsonar check [--profile NAME]` | `main.check` | Validates the configuration, the SMTP environment variables, and makes one attempt (no wait) at Ollama and its models; warns when the embedding model is missing or `families.yaml` is invalid. Exit 0 means ready. |
| `trendsonar init` | `main.init` | Copies the shipped examples into the configuration folder; never overwrites a non-empty folder. |
| `trendsonar daemon --profile NAME` | `main.daemon` | Troubleshooting only: an APScheduler loop running the profile every day at `digest.schedule_hour`. Production uses the systemd timers in `deploy/systemd/`. |
| `trendsonar backfill-themes --profile NAME [--months N] [--limit N]` | `backfill.backfill_themes` | Tags the last N months (default 3) of the corpus with themes, so counts have a history; resumable. Not while a run of the same profile is in progress. |
| `trendsonar draft-families --profile NAME` | `backfill.draft_families` | Writes a draft family list to `families.draft.yaml`, for the maintainer to review and rename `families.yaml`. |
| `trendsonar audit-report [--details] ...` | `audit_report.main` | Prints the audit ratings per profile over time, read-only. |

Exit codes of `run`: 0 on success (including a degraded digest that was delivered), 1 when
the preflight fails, the run is interrupted, or delivery definitively fails, 2 on an invalid
configuration.

## External services

| Service | Required | Used by | Notes |
|---|---|---|---|
| Ollama (`ollama.base_url`, `localhost:11434` in the examples) | yes | preflight, `filter`, `brief`, `synthesize`, `trend_digest`, `backfill-themes`, `draft-families`, `check` | Local. `model_filter` and `model_synthesize` must be installed; `model_embed` (bge-m3) is strongly recommended (`/api/embed`). With the `machine_inventory` feature, `synthesize` also lists the installed models through the local API. |
| RSS feeds and article pages | yes | `collect`, `read`, `backfill-themes` (texts still missing), `brief` (transition rows only) | Plain HTTP(S). Article pages are fetched only from public addresses (`check_public_url`, checked on every redirect hop). |
| SearXNG (`search.base_url`) | no (`search.enabled: false` by default) | `collect` via `nodes/search.py` | A local instance, see `deploy/searxng/`. Absent instance: a ⚠️ line, the run continues on RSS alone. |
| SMTP server | only with `delivery.method: smtp` | `send`, alert emails | Credentials in `EMAIL_SENDER` / `EMAIL_PASSWORD`; the TLS context verifies the server certificate. With `delivery.method: file` (the shipped default) no network delivery happens. |
| Anthropic (Claude) | no (`audit.enabled: false` by default) | `audit`, and every LLM call with `llm.backend: claude_code` | Audit backend `claude_cli` (headless Claude Code with the user's own subscription) or `api` (Anthropic SDK, `ANTHROPIC_API_KEY`). It reviews the digest; it never writes or blocks it. |
