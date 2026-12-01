# Architecture

trendsonar is a linear [LangGraph](https://github.com/langchain-ai/langgraph) pipeline that
turns hand-curated RSS feeds into a trend digest, delivered by email or as an HTML file. Every
model call goes to a local [Ollama](https://ollama.com) server; the only cloud call in the
project is the optional `audit` node, off by default. This document describes how the pieces
fit together. Why they are built this way is in [design-decisions.md](design-decisions.md).

## Pipeline

`src/trendsonar/graph.py` (`build_graph`) builds the graph for one profile. It is strictly
linear: there is no conditional exit, and the pipeline always reaches `synthesize` even when
the day brings no new article, because the synthesis works on an accumulated corpus and
decides by itself whether it has enough material. Three stages are optional and are added to
the graph, or not, when it is built:

- `regulatory` — present if the profile declares the `regulatory` feature;
- `accounts` — present if the profile declares the `accounts` feature;
- `audit` — present if `settings.yaml > audit.enabled` is `true`. When it is `false` the node
  is not in the graph at all and the pipeline is fully local.

The preflight check is not a graph node: `main.run` performs it before building the graph.

```mermaid
flowchart TD
    start(["trendsonar run --profile NAME"]) --> pre{"Preflight (main.py)<br/>Ollama answers? models installed?"}
    pre -->|"no, after waiting up to 5 min"| alert["Alert email, exit 1"]
    pre -->|"yes"| collect

    collect["collect<br/>RSS feeds + optional SearXNG queries"] --> dedup["dedup<br/>already seen + similar titles"]
    dedup --> read["read<br/>every new article in full (trafilatura),<br/>cleaned, kept if ≥ min_article_chars"]
    read --> filter["filter<br/>per-article score + themes on the full text (model_filter)"]
    filter --> regulatory["regulatory<br/>verified deadlines (feature)"]
    filter -.->|"without the regulatory feature"| brief
    regulatory --> brief["brief<br/>extractive brief per selected article (model_filter)"]
    brief --> synthesize["synthesize<br/>corpus selection + digest (model_synthesize)"]
    synthesize --- rankings["rankings extraction, inside synthesize<br/>(model_filter, feature model_rankings)"]
    synthesize --> grounding["grounding<br/>independent sources + figures"]
    grounding --> accounts["accounts<br/>signals on followed companies (feature)"]
    grounding -.->|"without the accounts feature"| audit
    accounts --> audit["audit<br/>frontier-model review (audit.enabled)"]
    accounts -.->|"audit disabled"| send
    grounding -.->|"neither accounts nor audit"| send
    audit --> send["send<br/>SMTP or file, then mark seen"]
    send --> done(["exit 0, or exit 1 if delivery failed"])

    classDef llm fill:#fde2c4,stroke:#c26a00,color:#000
    classDef det fill:#dbeafe,stroke:#1d4ed8,color:#000
    classDef optional stroke-dasharray: 5 5
    classDef cloud fill:#f3e8ff,stroke:#7e22ce,color:#000
    class filter,brief,synthesize,rankings llm
    class collect,dedup,read,regulatory,grounding,accounts,send det
    class audit cloud
    class regulatory,rankings,accounts,audit optional
```

Legend: orange nodes call a local LLM through Ollama; blue nodes are deterministic Python;
the purple node calls a cloud model; a dashed border marks a stage that only exists when a
feature or setting enables it. Dotted arrows show the edge `build_graph` adds instead when an
optional stage is absent. `rankings` is not a graph node: it is a second LLM call made by
`synthesize` after the digest is written, and it logs its own line in the run log.

### What each node does

| Node | Module | LLM | Reads | Produces |
|---|---|---|---|---|
| `collect` | `nodes/collect.py`, `nodes/search.py` | no | `sources.yaml` feeds; SearXNG if `search.enabled` and the profile has `search_queries` | `articles_raw` |
| `dedup` | `nodes/dedup.py` | no | `seen_articles` (unless `--force`) | `articles_raw` without already-seen articles and without titles more similar than `SIMILARITY_THRESHOLD` (0.78) |
| `read` | `nodes/fulltext.py` (`make_read_node`) | no | `articles_raw`; every page downloaded (public addresses only), extracted, cleaned (`clean_extracted`) | `articles_read` (text ≥ `pipeline.min_article_chars`, each with `full_text`), `articles_rejected` (`short`, `blocked`, `empty`) |
| `filter` | `nodes/filter.py`, `themes.py` | `model_filter`, `reasoning=False`, JSON mode, `num_ctx` 16,384, one call per article in publication order; `model_embed` (bge-m3) for the theme shortlist | `articles_read` (title, source, up to 12,000 characters of the text), the profile's filter criteria, `threshold` and `themes` settings, the theme registry | `articles_scored`, `articles_filtered`; inserts the kept articles with their `full_text` and `press_release` into `articles_corpus`, their themes into `themes` / `article_themes` |
| `regulatory` | `nodes/regulatory.py` | no | `regulatory_calendar.yaml` | `regulatory_context` (HTML box), `regulatory_prompt` (text for the synthesis prompt) |
| `brief` | `nodes/fulltext.py` (`make_brief_node`) | `model_filter`, `reasoning=False` (sentence picking) | the same selection `synthesize` will load (`_load_corpus`); before it, the window's rows never read (transition) and the cached texts (cleaned again) | `brief` in `articles_corpus`; for transition rows also `full_text`, `fetch_status`, `fetched_at` |
| `synthesize` | `nodes/synthesize.py`, `nodes/rankings.py` | `model_synthesize`, thinking on, `num_ctx` = `ollama.num_ctx_synthesize`; plus `model_filter` for the rankings extraction | `articles_corpus` (balanced selection), previous Markdown archives, `regulatory_prompt`, rankings and machine inventory when the features are on | `digest_md`, `digest_html`, `corpus`, `prompt_context`, `synthesis_instructions`, `report_path`; writes the archives |
| `grounding` | `nodes/grounding.py` | no | `digest_md`, `corpus` (with full texts), `prompt_context` | `grounding`, `figures`, `checks_coverage`; inserts its alert boxes into `digest_html` |
| `accounts` | `nodes/accounts.py` | no | `accounts.yaml`, `articles_raw` (every new article, before the `read` gate) | a signals box inserted into `digest_html` |
| `audit` | `nodes/audit.py` | cloud frontier model (`audit.model`) | `digest_md`, `corpus`, `synthesis_instructions`, `grounding`, `figures`, `checks_coverage` | `audit`; summary and full report inserted into `digest_html`; a row in `digest_audits` |
| `send` | `nodes/send.py` | no | `digest_html`, `report_path`, `articles_scored`, `articles_rejected` | the delivery; then rows in `seen_articles` |

The LLM calls are deliberately limited to three places: scoring (`filter`), choosing which
sentences of an article to keep (`brief`, whose output is verified word for word), and
writing (`synthesize`, plus the rankings extraction it runs). Every check that judges the
digest (`grounding`) or that could tempt a model to find what it is looking for (`accounts`,
`regulatory`) is deterministic.

## Shared state

The nodes communicate through a `WatchState` TypedDict (`src/trendsonar/state.py`). Each node
returns only the keys it changes; LangGraph merges them. `main.run` builds the initial state
with empty values for most fields.

| Field | Type | Filled by | Read by |
|---|---|---|---|
| `profile` | `str` | `main.run` | — (identification) |
| `run_date` | `str` (YYYY-MM-DD) | `main.run` | `regulatory`, `synthesize`, `audit`, `send` |
| `articles_raw` | `list[Article]` | `collect`, narrowed by `dedup` | `dedup`, `read`, `accounts` |
| `articles_read` | `list[Article]` | `read`: the new articles read in full whose cleaned text reaches `min_article_chars`, each with `full_text` | `filter` (the only list it scores) |
| `articles_rejected` | `list[Article]` | `read`: final rejections (`short`, `blocked`, `empty`); failed or refused downloads are in no list | `send` (marked seen with `articles_scored`) |
| `articles_scored` | `list[Article]` | `filter`: every article that received a reliable score, above the threshold or not | `send` (the list it marks as seen) |
| `articles_filtered` | `list[Article]` | `filter`: above the threshold, sorted, capped | `synthesize` (run statistics only), `main.run` (final log line) |
| `regulatory_context` | `str` | `regulatory` | `synthesize` (inserts the box) |
| `regulatory_prompt` | `str` | `regulatory` | `synthesize` (`{calendar}` placeholder) |
| `corpus` | `list` | `synthesize`: the articles the digest was written from | `grounding`, `audit`, `main.run` |
| `digest_md` | `str` | `synthesize` (empty when no digest was written) | `grounding`, `audit` |
| `digest_html` | `str` | `synthesize`; boxes added by `grounding`, `accounts`, `audit` | `send` |
| `prompt_context` | `str` | `synthesize`: the prompt minus the articles | `grounding` (figures it supplies are not invented) |
| `synthesis_instructions` | `str` | `synthesize`: the prompt as sent, articles replaced by a placeholder | `audit` |
| `report_path` | `str` | `synthesize`: the HTML archive it wrote | `send` (rewrites it with the final HTML) |
| `grounding` | `list` | `grounding`: trend claims under the source threshold | `audit` |
| `figures` | `list` | `grounding`: lines with a figure absent from the cited article | `audit` |
| `checks_coverage` | `dict` | `grounding`: how many trend claims and figure lines it could check, and whether the digest had headings | `audit` |
| `audit` | `dict` | `audit` | — (kept in the final state) |
| `errors` | `list[str]` | any node | `synthesize` (rendered in the run log), `main.run` (exit code) |
| `run_log` | `list[LogEntry]` | every node appends one `LogEntry` (`node`, `icon`, `summary`, `duration_s`) | `synthesize` (rendered under the digest), `main.run` (printed in full) |

An `Article` carries `id` (sha256 prefix of the URL), `title`, `url`, `source`, `published`
(ISO 8601), `summary`, `score`, `full_text` once the `read` node has kept it, and, for search
results only, `origin` (`"search"`, never persisted).

## Storage

Each profile has one SQLite database, `<data>/db/{profile}.db`, and one archive folder,
`<data>/reports/{profile}/`. Tables are created on first use (`CREATE TABLE IF NOT EXISTS`)
and older databases are migrated in place by adding missing columns.

```mermaid
flowchart LR
    subgraph db["data/db/PROFILE.db"]
        seen[("seen_articles<br/>id, url, title, seen_at")]
        corpus[("articles_corpus<br/>id, url, title, source, summary,<br/>published, score, collected_at,<br/>full_text, brief, fetch_status, fetched_at")]
        rank[("model_rankings<br/>id, date, model, use_case,<br/>source, note, provenance")]
        aud[("digest_audits<br/>id, run_date, profile, model,<br/>5 criteria, overall, verdict, report_json,<br/>tokens_in, tokens_out, cost_usd, created_at, backend")]
    end
    subgraph reports["data/reports/PROFILE/"]
        html[/"DATE.html - digest as delivered"/]
        md[/"DATE.md - raw Markdown digest"/]
    end

    dedup["dedup"] -->|"reads"| seen
    send["send"] -->|"writes, after delivery"| seen
    filter["filter"] -->|"inserts kept articles with their full text"| corpus
    brief["brief"] -->|"reads selection, writes brief"| corpus
    synthesize["synthesize"] -->|"reads selection"| corpus
    synthesize -->|"reads and writes, feature model_rankings"| rank
    audit["audit"] -->|"writes, reads history"| aud
    report["trendsonar audit-report"] -->|"reads"| aud
    synthesize -->|"writes"| html
    synthesize -->|"writes"| md
    synthesize -->|"reads 4 previous digests"| md
    send -->|"rewrites final HTML"| html
```

| Store | Created by | Written by | Read by |
|---|---|---|---|
| `seen_articles` | `dedup` (`_init_db`) | `send` (`_mark_seen`), only after a successful delivery and never with `--force` or `--dry-run` | `dedup` (`_filter_seen`) |
| `articles_corpus` | `filter` (`_init_corpus_db`); the four full-text columns are added by `init_fulltext_columns` | `filter` (`_save_to_corpus`: `INSERT OR IGNORE` with `full_text` and `fetch_status = 'ok'`); `brief` (`brief`; `full_text`, `fetch_status`, `fetched_at` for the transition rows and the texts cleaned again) | `brief` and `synthesize`, both through `_load_corpus` with the same `min_article_chars`, so they see the same selection — only rows with `fetch_status = 'ok'` and a text of at least that length |
| `model_rankings` (feature `model_rankings`) | `synthesize` via `init_rankings_db` | `extract_and_save_rankings`, rows marked `provenance = 'corpus'` | `load_rankings_context`, which counts only `corpus` rows, weighted by freshness |
| `digest_audits` (audit enabled) | `audit` (`init_audit_db`) | `save_audit` | `load_history` (the trend shown under the verdict), `trendsonar audit-report` |
| `reports/{profile}/{date}.html` | `synthesize` (`_save_report`) | `synthesize`, then `send` rewrites it with the final HTML; with `delivery.method: file` that file is the delivery. `main.send_alert` and `main.send_failure` also archive their emails here | the reader |
| `reports/{profile}/{date}.md` | `synthesize` (`_save_markdown`) | `synthesize` | `_previous_trends` (digest memory: the `## ` headings of the last 4 digests, excluding `-force-` files and the same day) |

`fetch_status` takes the values `ok`, `short`, `empty` and `blocked` (final: never fetched
again) or `failed` and `refused` (retried on the next run). `--force` and `--dry-run` runs write their
archives as `{date}-force-HHMM.html` / `.md` so they never overwrite or impersonate a digest
that was actually sent.

## Resilience contract

An unattended agent must never lose articles silently. The contract:

- **Each node wraps its body in `try/except`.** A failure degrades the run instead of
  killing it: the message goes into `errors` and a ❌ or ⚠️ line into `run_log`. Examples:
  `dedup` lets articles through unfiltered if the database is unreadable; `read` passes no
  article to the filter and marks none (they come back on the next run); `brief` lets the
  synthesis use RSS summaries for articles without a brief; `synthesize` sends a digest that explains why the synthesis was
  impossible; `audit` lets the digest through with a warning line.
- **Only `send` marks articles as seen, and only after a successful delivery.** `dedup`
  never writes. Until the digest has left, the run's articles stay new and come back on the
  next run: an Ollama or SMTP failure costs a run, never articles.
- **Only reliably scored articles are marked** (`articles_scored`), including those under the
  threshold so they are not re-scored every week. An unscored article is never marked.
- **A degraded digest is still delivered**, with the run log and the errors: an empty email
  always explains itself.
- **Delivery is retried** 4 times over about 8 minutes (`SEND_RETRY_DELAYS_S` in
  `nodes/send.py`), except on an authentication refusal. A definitive failure makes the
  service exit with an error, so it shows in `systemctl --user --failed`.
- **The preflight check** (`check_models` / `wait_for_ollama` in `main.py`) waits up to 5
  minutes for Ollama at boot, then checks that `model_filter` and `model_synthesize` are
  installed. If not, `send_alert` sends an alert email through the send node's retry loop
  and the run exits 1 without touching any article.
- **Last safety net in `main.run`:** an exception outside the nodes sends a "Run interrupted"
  email with the end of the trace (`send_failure`) and exits 1.
- **An invalid configuration** exits 2 with every problem listed (`ConfigError`), without an
  email, since the delivery settings themselves may be what is wrong.
- `main.run` prints the full run log at the end, because the digest is rendered before `send`
  and cannot contain the `send` line.

## Configuration resolution

`src/trendsonar/paths.py` resolves the configuration and data folders once per run, first match
wins: `--home DIR`, then `$TRENDSONAR_HOME` (both mean `DIR/config`, `DIR/data`, `DIR/.env`),
then the current directory if it holds `config/settings.yaml`, then the XDG folders
(`~/.config/trendsonar` and `~/.local/share/trendsonar`). A non-existent explicit home fails
instead of falling back. The loaded profile carries its `Paths`, and nodes reach files only
through `profile_paths(profile)`. `src/trendsonar/config.py` loads and validates the profile
(`load_profile`, `ConfigError`) and lists the optional features (`FEATURES`). The full
reference is in [configuration.md](configuration.md).

## Package layout

```
src/trendsonar/
  main.py          CLI, preflight, alert and failure emails
  paths.py         config / data / .env resolution
  config.py        profile loading and validation, FEATURES, has_feature
  graph.py         build_graph: the LangGraph StateGraph
  state.py         Article, LogEntry, WatchState
  audit_report.py  audit ratings over time (read-only)
  nodes/
    collect.py     RSS fetch and normalization; calls search.py
    search.py      SearXNG queries, result dates, false-multiple filtering
    dedup.py       seen_articles lookup, title similarity
    filter.py      batch LLM scoring, articles_corpus persistence
    regulatory.py  verified regulatory deadlines (feature regulatory)
    fulltext.py    read node (every new article downloaded — public addresses only —, extracted,
                   cleaned, length gate) and brief node (verified extractive briefs)
    synthesize.py  balanced corpus selection, prompt assembly, Markdown to HTML, archives
    rankings.py    model mentions extracted from the corpus (feature model_rankings)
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
| `trendsonar check [--profile NAME]` | `main.check` | Validates the configuration, the SMTP environment variables, and makes one attempt (no wait) at Ollama and its models. Exit 0 means ready. |
| `trendsonar init` | `main.init` | Copies the shipped examples into the configuration folder; never overwrites a non-empty folder. |
| `trendsonar daemon --profile NAME` | `main.daemon` | Troubleshooting only: an APScheduler loop running the profile every day at `digest.schedule_hour`. Production uses the systemd timers in `deploy/systemd/`. |
| `trendsonar audit-report [--details] ...` | `audit_report.main` | Prints the audit ratings per profile over time, read-only. |

Exit codes of `run`: 0 on success (including a degraded digest that was delivered), 1 when
the preflight fails, the run is interrupted, or delivery definitively fails, 2 on an invalid
configuration.

## External services

| Service | Required | Used by | Notes |
|---|---|---|---|
| Ollama (`ollama.base_url`, `localhost:11434` in the examples) | yes | preflight, `filter`, `brief`, `synthesize`, `check` | Local. `model_filter` and `model_synthesize` must be installed. With the `machine_inventory` feature, `synthesize` also lists the installed models through the local API. |
| RSS feeds and article pages | yes | `collect`, `read`, `brief` (transition rows only) | Plain HTTP(S). Article pages are fetched only from public addresses (`check_public_url`, checked on every redirect hop). |
| SearXNG (`search.base_url`) | no (`search.enabled: false` by default) | `collect` via `nodes/search.py` | A local instance, see `deploy/searxng/`. Absent instance: a ⚠️ line, the run continues on RSS alone. |
| SMTP server | only with `delivery.method: smtp` | `send`, alert emails | Credentials in `EMAIL_SENDER` / `EMAIL_PASSWORD`; the TLS context verifies the server certificate. With `delivery.method: file` (the shipped default) no network delivery happens. |
| Anthropic (Claude) | no (`audit.enabled: false` by default) | `audit` only | The single cloud exception. Backend `claude_cli` (headless Claude Code with the user's own subscription) or `api` (Anthropic SDK, `ANTHROPIC_API_KEY`). It reviews the digest; it never writes or blocks it. |
