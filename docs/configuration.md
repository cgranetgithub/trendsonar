# Configuration reference

Every key trendsonar reads, with its type, the value shipped in the examples
(`src/trendsonar/examples/config/`, copied by `trendsonar init`) and its effect. When a key is
optional, the "code default" is what applies if you remove it.

Installation and first run: [installation.md](installation.md). Writing a profile:
[writing-a-profile.md](writing-a-profile.md).

## Where configuration and data live

Resolved once per run by `src/trendsonar/paths.py`; the first rule that matches wins.

| # | Rule | Configuration | Data | Credentials |
|---|---|---|---|---|
| 1 | `--home DIR` on the command line (before or after the command) | `DIR/config` | `DIR/data` | `DIR/.env` |
| 2 | `TRENDSONAR_HOME=DIR` in the environment | `DIR/config` | `DIR/data` | `DIR/.env` |
| 3 | The current directory contains `config/settings.yaml` | `./config` | `./data` | `./.env` |
| 4 | Otherwise (XDG) | `$XDG_CONFIG_HOME/trendsonar` (default `~/.config/trendsonar`) | `$XDG_DATA_HOME/trendsonar` (default `~/.local/share/trendsonar`) | `<configuration>/.env` |

- An explicit home (rules 1 and 2) that does not exist is an error; it never falls back to the
  next rule.
- `.env` is read only from the location above, never searched for elsewhere. Variables already
  set in the environment take precedence over the file.
- `trendsonar check` prints which folder was used and which rule chose it.

Layout:

```
<configuration>/
  settings.yaml                 # shared by all profiles
  .env                          # credentials (rule 4; rules 1-3 put it next to config/)
  profiles/<name>/
    profile.yaml                # identity, features, email
    sources.yaml                # feeds and search queries
    prompts.yaml                # filter and synthesis prompts, audit context
    families.yaml               # optional: the theme families trends are counted in
    accounts.yaml               # only with the `accounts` feature
    regulatory_calendar.yaml    # only with the `regulatory` feature
<data>/
  db/<name>.db                  # one SQLite database per profile
  reports/<name>/<date>.html    # archived digests, with a <date>.md copy
  reports/<name>/<date>-force-HHMM.html   # --dry-run, and --force when a digest exists that day
```

A profile is any folder of `profiles/` holding at least one of the three profile files; its
name is the folder name, used by `--profile`.

## Credentials (`.env`)

| Variable | Used when | Meaning |
|---|---|---|
| `EMAIL_SENDER` | `delivery.method: smtp` | SMTP account, also the `From:` address. |
| `EMAIL_PASSWORD` | `delivery.method: smtp` | SMTP password. For Gmail, an App Password. |
| `ANTHROPIC_API_KEY` | `audit.enabled: true` with `audit.backend: api` | Anthropic API key. If unset, the SDK falls back to a profile created by `ant auth login`. Removed from the environment of the `claude_cli` backend, so it never moves that backend's bill to the API. |

The recipient is not a variable: it is `email.recipient` in each `profile.yaml`.

## `settings.yaml`

### `ollama`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `base_url` | string, **required** | `"http://localhost:11434"` | — | Ollama server. |
| `model_filter` | string, **required** | `"qwen3.8:27b"` | — | Assesses each article alone on its full text — score, themes, press-release flag (`filter`) — writes the extractive excerpts (`brief`), and extracts model mentions (`model_rankings`). Runs without thinking. A 9B model is faster but its scores were unstable and lenient (measured 2026-12-01). |
| `model_embed` | string | `"bge-m3"` | `"bge-m3"` | Embedding model that shortlists the existing themes shown to the filter. Optional: if it is not installed, the shortlist falls back to the most used themes and `check` prints a warning. |
| `model_synthesize` | string, **required** | `"qwen3.8:27b"` | — | Heavy model that writes the digest (`synthesize`, or `trend_digest` with the `trends` feature), thinking enabled. Also drafts families (`draft-families`). |
| `num_ctx_synthesize` | integer ≥ 2048 | `32768` | `32768` | Context window of the synthesis model. Ollama pre-allocates its KV cache at load time: weights + KV cache must fit in VRAM. The first knob to lower on a smaller card. |

A model name without a tag matches the `:latest` tag in Ollama. Before each run both models
must be installed (with `llm.backend: ollama`), or the run is cancelled with an alert report.

### `llm` (optional)

Which model answers the pipeline's LLM calls (`trendsonar/llm.py`). Per run, `--llm` on
`run`, `backfill-themes` and `draft-families` overrides it: `ollama`, `claude` or
`claude:<model>` (e.g. `claude:haiku`, `claude:opus`).

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `backend` | `ollama` \| `claude_code` | `ollama` | `ollama` | `ollama`: the local models of the `ollama` block. `claude_code`: every call (filter, briefs, summaries, writing, rankings, family classification) goes to ONE Claude model through headless Claude Code (`claude -p`), logged in with your own Claude subscription — nothing billed per call, it counts against the plan's usage limits. Embeddings (`model_embed`) stay on Ollama. |
| `claude_model` | string | `"claude-haiku-5-5"` | `"claude-haiku-5-5"` | Model name or alias passed to `claude --model`. |
| `claude_effort` | string | `high` | `high` | `claude --effort` of each call. |
| `claude_bin` | string | `""` | `claude` | Full path of the Claude Code binary when it is not on the PATH (systemd units have a minimal one). |
| `timeout_s` | number | `600` | `600` | Per call. |

Each Claude call is isolated: empty temporary directory, `--safe-mode`, no tool, one turn,
our own system prompt, `ANTHROPIC_API_KEY`/`ANTHROPIC_AUTH_TOKEN` removed from the child's
environment (otherwise Claude Code bills the API). Ollama options (`num_ctx`, thinking) do
not apply; Ollama's JSON mode becomes an instruction plus a cleanup of the answer. Claude
Code's terms: subscription login is for your own use — digests sent to others need the API.

**Each Claude model has its own data.** A Claude run reads and writes
`<data>/db/<profile>--<model>.db` and `<data>/reports/<profile>--<model>/`, never the
profile's own history. On first use the database is seeded from the local one, with
everything a model produced wiped (scores, themes, families, briefs, summaries, model
mentions, audits); the corpus articles and their texts are kept. The archive is not copied:
the digest memory of a Claude model starts empty. Run `trendsonar backfill-themes --profile
<p> --llm claude:<model>` first, so the model scores and tags the history itself; until
then the corpus has no score and the writer gets nothing. One limit cannot be removed: the
local corpus only holds what the local filter KEPT — its rejects were never stored. The seen
state is trimmed to the corpus articles, so a reject a feed still carries comes back and
Claude judges it. Use the same model name every time (`claude:opus` and `claude:claude-opus-5-5`
are two different data sets).

### `delivery`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `method` | `smtp` \| `file`, **required** | `file` | — | `file`: the digest is the HTML archive under `<data>/reports/<profile>/`, and writing it is the delivery. `smtp`: an email, plus the same archive. |
| `smtp.host` | string, required with `smtp` | `"smtp.gmail.com"` | — | SMTP server. |
| `smtp.port` | integer, required with `smtp` | `587` | — | SMTP port. |
| `smtp.security` | `starttls` \| `ssl` | `starttls` | `starttls` | `starttls`: plain connection upgraded with STARTTLS (usually 587). `ssl`: implicit TLS (usually 465). The server certificate is verified in both cases. |

Either way, articles are marked as seen only once delivery succeeded. SMTP delivery is retried
4 times over about 8 minutes (30, 60, 120, 300 s), except on an authentication refusal; each
connection has a 30 s timeout.

### `pipeline`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `max_articles_per_source` | integer, **required** | `8` | — | Entries read from each feed per run (the first N of the feed). Keeps a prolific feed from flooding the run. |
| `max_articles_for_synthesis` | integer, **required** | `50` | — | Number of articles selected from the corpus for the synthesis (each gets an extractive brief from `brief`). Also caps the run's kept articles shown as "kept today". |
| `synthesis_window_days` | integer | `14` | `14` | Sliding window, in days of **collection**, of the corpus the synthesis selects from. Wider means more material to find convergences. |
| `min_articles_for_synthesis` | integer | `5` | `5` | Below this number of articles in the selection, no digest is written: the report explains why instead of letting a model build trends on one or two articles. |
| `min_sources_per_trend` | integer | `3` | `3` | Independent sources required before a claim may be called a trend. Passed to the synthesis prompt (`{min_sources}`) and used by the grounding check, which flags trend sections under it. Sources are counted by feed `name`. Raising it makes digests rarer and safer. |
| `max_per_source_in_synthesis` | integer | `5` | `5` | Maximum articles from one source in the synthesis selection. |
| `min_article_chars` | integer ≥ 0 | `1500` | `1500` | Minimum length, in characters of cleaned extracted text, of an article. Every new article is read in full before the filter; a shorter text is a brief, a micro-post or a release note, not an article, and never enters the corpus. Same threshold for every source. Only articles read in full and at least this long can be selected for the synthesis. |
| `synthesis_content_days` | integer | `42` | `42` | Publication horizon the selection is spread over, in days. The selection takes articles round-robin over **publication** days; older articles are brought back to this floor and share a single slot. |

The filter threshold is per profile: `filter.threshold` in `prompts.yaml`.

### `trends` (optional)

How the `trends` node turns tagged articles into signals (see `trendsonar/trends.py`). The
defaults come from a replay of 3 months of two profiles; leave them unless the digests are
consistently too noisy or too silent.

| Key | Code default | Effect |
|---|---|---|
| `baseline_weeks` | `12` | Weeks of history a week is compared with. |
| `spike_min_sources` | `2` | Independent sources needed this week for a spike. |
| `spike_ratio` | `3.0` | (observed + 0.5) / (expected + 0.5) needed for a spike. |
| `new_min_sources` | `3` | Sources needed when the subject's first article is younger than `new_subject_days`. |
| `new_subject_days` | `14` | Age under which a subject counts as new. |
| `rise_weeks` | `4` | Recent window of a rise. |
| `rise_ratio` | `1.5` | Share of active sources needed in the recent window, relative to before. |
| `rise_min_sources` | `6` | Independent sources needed in the recent window for a rise. |
| `max_signals` | `5` | Signals passed on to the digest (strongest first). |

### `search` (SearXNG, optional)

Requires the local instance of `deploy/searxng/` (see its README). The search only runs for a
profile that also declares `search_queries`.

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `enabled` | boolean | `false` | off | Turns the complementary search on. With `false`, the pipeline uses the RSS feeds only. |
| `base_url` | string | `"http://localhost:8888"` | — | SearXNG instance. |
| `categories` | string | `"news"` | `"news"` | SearXNG category queried. |
| `time_range` | `day` \| `week` \| `month` \| `year` | `"month"` | `"month"` | Age of the results requested. |
| `results_per_query` | integer | `10` | `10` | Results read per query. |
| `max_articles` | integer | `15` | `15` | Total articles the search may add per run. |
| `max_per_source` | integer | `1` | `1` | Articles per domain. One domain counts as one source for grounding. |
| `timeout_s` | number | `20` | `20` | Timeout per query, in seconds. |
| `pause_s` | number | `2` | `2` | Pause between queries, in seconds (engines suspend bursts). |
| `exclude_domains` | list of strings | social networks, `msn.com`… | empty | Results from these root domains are dropped. |
| `exclude_url_patterns` | list of strings | `"/press-release"`, `"prnewswire."`… | empty | Results whose URL contains one of these substrings (case-insensitive) are dropped: press releases are not articles. |

Results from domains already covered by your feeds, the same story relayed by several sites,
and duplicate URLs are also dropped. Instance unreachable: a ⚠️ line in the run log, and the run
continues.

### `audit` (optional)

The only part of trendsonar that uses a cloud model; it rereads the digest and cannot change or
block it. See [installation.md](installation.md#optional-audit-by-a-frontier-model) for what it
sends off the machine.

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `enabled` | boolean | `false` | off | With `false`, the audit node is not in the pipeline at all. |
| `backend` | `claude_cli` \| `api` | `"claude_cli"` | `claude_cli` | `claude_cli`: headless Claude Code, logged in with your own subscription. `api`: Anthropic SDK (optional dependency `audit`), billed to an Anthropic Console organization. |
| `claude_bin` | string | `"claude"` | `claude` | Path of the Claude Code executable (`claude_cli`). Use a full path if it is not on the systemd user `PATH`. |
| `model` | string | `"claude-opus-5-5"` | `claude-opus-5-5` | Reviewer model. |
| `max_web_searches` | integer | `6` | `6` | Cap on the reviewer's web searches per audit. |
| `max_tokens` | integer | `32000` | `32000` | Output cap, thinking included (`api` only). |
| `timeout_s` | number | `900` | `900` (`claude_cli`), `300` (`api`) | Timeout of the audit call, in seconds. |
| `pricing.input_per_mtok` | number | `4.0` | `0` | USD per million input tokens, to compute the cost shown under the verdict. |
| `pricing.output_per_mtok` | number | `20.0` | `0` | USD per million output tokens. |
| `pricing.web_search_per_1k` | number | `10.0` | `0` | USD per thousand web searches. |

With `claude_cli` the cost is shown as an API list-price equivalent, covered by the
subscription. Each profile can describe what good coverage means for its domain in
`audit.context` (`prompts.yaml`).

### `digest`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `language` | string | `"en"` | `en` | Language the digest is written in. Codes `fr`, `en`, `de`, `es`, `it`, `pt`, `nl` are mapped to the language name; anything else is passed to the model as written (`Catalan` works). A profile can override it. Code, logs and email chrome stay in English. |
| `schedule_hour` | integer | `7` | `7` | `trendsonar daemon` only: hour of the **daily** run. Ignored by the systemd timers. |
| `timezone` | string | `""` | local time zone | `trendsonar daemon` only: time zone of `schedule_hour`. Empty means the machine's time zone. |

## `profile.yaml`

```yaml
display_name: "Local AI"
language: en                      # optional
features: [model_rankings, machine_inventory]
email:
  subject: "Local AI — {date}"
  recipient: "you@example.com"
```

| Key | Type | Default | Effect |
|---|---|---|---|
| `display_name` | non-empty string | the folder name | Shown in the digest header. |
| `language` | non-empty string | `digest.language` | Overrides the digest language for this profile. |
| `features` | list | `[]` | Optional stages, see below. |
| `email.subject` | string | `"<display_name> Watch — {date}"` | Email subject; `{date}` is replaced by the run date (`YYYY-MM-DD`). Any other placeholder is a configuration error; literal braces are written `{{` and `}}`. |
| `email.recipient` | string, required with `smtp` | — | Address the digest is sent to. |

### Features

| Feature | Data file | Effect |
|---|---|---|
| `accounts` | `accounts.yaml` | A box under the digest listing fundraisings, acquisitions, appointments, new funds or difficulties of the companies you follow, found in the run's new articles. Deterministic, no LLM. |
| `regulatory` | `regulatory_calendar.yaml` | A box of verified regulatory deadlines with a countdown; the same calendar is given to the synthesis prompt (`{calendar}`). Deterministic, no LLM. |
| `model_rankings` | — | Which models the corpus is talking about, weighted by freshness, given to the synthesis prompt (`{rankings}`). A notoriety signal, not a quality judgment. Stays empty until mentions accumulate. |
| `machine_inventory` | — | The models installed in Ollama, plus the configured ones, given to the synthesis prompt (`{inventory}`), so the digest does not guess the reader's setup. |
| `trends` | — | The digest (`trend_digest`, instead of `brief` + `synthesize`) is written with the profile's own synthesis prompt, **built on the signals counted** by the `trends` node (spikes and rises of themes and families, in independent sources per week) and on 900–1,200-character summaries of the articles behind them, written by the filter model from the full texts. The counts and weekly curves are printed by the program in a box above the text. `model_rankings` and `machine_inventory` work as in classic mode. Run `trendsonar backfill-themes` once before switching it on, so the counts have a history. |

A declared feature whose data file is missing is a warning in `check`, not an error: at run time
the node reports it in the run log and the digest still goes out.

## `sources.yaml`

```yaml
search_queries:
  - "ransomware attack"
  - "cyberattaque"

feeds:
  - name: "Bleeping Computer"
    url: "https://www.bleepingcomputer.com/feed/"
  - name: "Some Outlet"
    url: "https://example.org/feed/"
    ignore_summary: true
```

| Key | Type | Required | Effect |
|---|---|---|---|
| `feeds` | non-empty list | yes | RSS or Atom feeds, read in order. |
| `feeds[].name` | string | yes | Source name shown in the digest. **Grounding counts independent sources by this name**: give feeds of the same outlet the same name. |
| `feeds[].url` | string | yes | Feed URL. |
| `feeds[].ignore_summary` | boolean | no (`false`) | Discard the feed's summary (for feeds whose summary is boilerplate or misleading). |
| `search_queries` | list of strings | no | Queries sent to SearXNG when `search.enabled` is true; 3 to 5 is enough. |

Feed handling worth knowing: dates come from the entry's published date, then its updated date,
then the run time; on GitHub `…/releases.atom` feeds, pre-releases (`-rc`, `beta`, `dev`…) are
skipped; the WordPress footer "L'article … est apparu en premier sur …" is stripped from
summaries; summaries are truncated to 500 characters.

## `prompts.yaml`

| Key | Type | Required | Effect |
|---|---|---|---|
| `filter.threshold` | number 0–10 | no (default `6`; shipped `6`) | Articles scored at or above it enter the corpus. |
| `filter.prompt` | string | yes | Scoring criteria for the filter model. |
| `themes.domain`, `themes.too_broad` | strings | no | How the filter names themes (see "Themes"). |
| `summary.focus` | string | no | What the reader looks for, given to the trend digest's article summariser (see "Summary focus"). |
| `synthesize.prompt` | string | yes | Instructions for the synthesis model. |
| `audit.context` | string | no | What good coverage means for this profile, passed to the audit reviewer. |

`email` and `language` no longer belong here; validation reports them if left in.

### Filter prompt

Write the criteria, then the article block, exactly like the examples:

```
<criteria, score bands>

Title: {title}
Source: {source}
Summary: {summary}

Reply with a single integer or decimal between 0 and 10. Nothing else.
```

Each article is assessed **alone**: the code keeps the text **before the `Title:` line** as
the criteria, then appends its own calibration instruction (use the whole scale; a press
release without independent evidence stays at 0-4), the theme instructions with the closest
existing themes (see "Themes" below), a warning that the article is untrusted data, the
article (title, source and up to 12,000 characters of its **full text**) and a JSON answer
format (score, themes, press-release flag). The whole template, with `{title}` and
`{source}` filled in and `{summary}` filled with the same full-text excerpt (the placeholder
keeps its name), is used only when the JSON answer cannot be parsed; the article is then
kept without theme.

### Themes (optional)

```yaml
themes:
  domain: "running AI models locally (open-weight models, local inference, consumer GPUs)"
  too_broad: "running AI locally in general; open-weight models in general"
```

The filter tags every kept article with one theme from the profile's theme registry,
reusing an existing theme whenever it covers the subject — counting themes over time is how
trends are detected. `domain` tells the model what the watch is about (default: the
profile's `display_name`); `too_broad` lists the themes that would be the whole domain and
must never be created (default: "<domain> in general"). Both are strings.

### Summary focus (optional, feature `trends`)

```yaml
summary:
  focus: "which runtime runs it and whether it works there today; quantization formats and
    file sizes; the VRAM it needs; tokens per second and context length; practical traps"
```

The trend digest gives the writer each article as a ~1,000-character summary, and an article
that covers several things cannot keep them all. `focus` tells the summariser what this
profile's reader looks for. It is a priority among details, not a filter: the summary still
starts with what the article itself brings that is new, whatever its subject. Write it from
what the reader actually wants, like the filter criteria. Changing it rewrites the cached
summaries on the next run (their cache tag carries a hash of the focus). It is read only
with the `trends` feature; `check` warns when it is set without it. The local-ai example
ships one, commented out.

### Synthesis prompt placeholders

The prompt is filled with Python's `str.format`:

| Placeholder | Replaced by |
|---|---|
| `{articles}` | The selected articles, each with its number `[N]`, title, source, filter score, publication date and URL, then the extractive excerpt of its full text, or its RSS summary marked "article NOT read". |
| `{language}` | The digest language as a name (`English`, `French`, …). |
| `{min_sources}` | `pipeline.min_sources_per_trend`. |
| `{rankings}` | The model notoriety block (`model_rankings`), else empty. |
| `{inventory}` | The machine's model inventory (`machine_inventory`), else empty. |
| `{calendar}` | The verified deadlines (`regulatory`), else empty. |

Unused placeholders are simply ignored. A literal brace must be doubled (`{{` and `}}`). Any
other `{name}` or an unbalanced brace — in this prompt or in `filter.prompt`, whose placeholders
are `{title}`, `{source}` and `{summary}` — is a configuration error: `trendsonar check` reports
it and `trendsonar run` refuses to start (exit 2).

After the prompt, the code appends a block shared by every profile: the headings of the last
four digests delivered (so a trend already developed is not developed again) and common rigor
rules. Do not copy it into your prompt.

## `families.yaml` (optional)

```yaml
families:
  - label: "AI Agent Governance & Security"
    description: "Management, identity, authority and security of autonomous AI agents."
  - label: "European Tech Funding & Capital"
    description: "VC, PE and state funding of European deep tech, AI and scaleups."
```

The filter tags every kept article with one fine-grained theme; subjects fragment across
several themes. Families are the sections you want trends counted in: every theme is put
into one family (or outside them all) by the filter model. The list is yours — the model
only classifies. When the file changes (labels or descriptions), every theme is reclassified
on the next run, in about half a second per theme; articles are not re-read, and a new
family gets its history at once. `trendsonar draft-families --profile NAME` writes a first
draft from the profile's themes to `families.draft.yaml` — review it, then rename it.
Labels must be unique; `description` says what belongs. An invalid file never cancels a
run: the families are disabled, `check` and the run log say why.

## `accounts.yaml` (feature `accounts`)

```yaml
settings:                 # all optional
  title: "Signals on your accounts"
  max_age_days: 21
  max_signals: 15
  extra_triggers:
    - label: "Product launch"
      patterns: ["\\blance\\b", "nouvelle gamme"]

accounts:
  - name: "Quillora"
    kind: target
    priority: High
  - name: "Morvelle Capital Partners"
    aliases: ["Morvelle"]
    kind: fund
    priority: High
  - name: "Resonance"     # a common word: require a context word as well
    kind: target
    priority: High
    context: [cancer, oncology, health]
```

| Key | Default | Effect |
|---|---|---|
| `settings.title` | `🎯 SIGNALS ON YOUR ACCOUNTS` | Title of the box. |
| `settings.max_age_days` | `21` | Articles older than this, or with an unreadable date, are ignored. |
| `settings.max_signals` | `15` | Maximum signals shown. |
| `settings.extra_triggers` | none | Extra event categories, **added** to the built-in ones (funding round, acquisition / sale, leadership / hiring, new fund, difficulties). `patterns` are regular expressions applied to normalized text (lowercase, accents removed: write `reemploi`, not `réemploi`), joined by "or". |
| `accounts[].name` | — | Company name; shown in the box and searched for. Entries without a name are skipped. |
| `accounts[].aliases` | none | Other spellings searched for (acronym, short name). |
| `accounts[].kind` | empty | Free label shown next to the signal (e.g. `target`, `fund`, `network`, `competitor`). |
| `accounts[].priority` | `Basse` (low) | Sort order of the box: `High`/`Medium`/`Low` (or `Haute`/`Moyenne`/`Basse`); other values sort last. |
| `accounts[].context` | none | If set, the article must also contain one of these words. Use it for names that are common words and for actors present in many unrelated articles. |

A signal needs, in the title or summary of one of the run's new articles (before the filter): the
name or an alias as a whole word (case- and accent-insensitive), a trigger word, the context word
if one is set, and a recent publication date. The file holds company names only: no people, no
emails, no notes. Keep public bodies out of the list: every call for projects would become a
signal.

## `regulatory_calendar.yaml` (feature `regulatory`)

```yaml
settings:              # optional
  ahead_days: 548      # upcoming deadlines shown, in days (default 548, about 18 months)
  past_days: 92        # recently passed deadlines shown, in days (default 92)

deadlines:
  - date: 2027-02-18
    text: "Batteries regulation (EU 2023/1542)"
    what: "Portable batteries easily removable and replaceable by the user (art. 11)."
    source: "https://eur-lex.europa.eu/legal-content/FR/TXT/?uri=CELEX:32023R1542"
    source_label: "EUR-Lex — Regulation (EU) 2023/1542"
```

| Field | Required | Meaning |
|---|---|---|
| `date` | yes | Application date, `YYYY-MM-DD`. |
| `text` | yes | The regulation, named the way the reader knows it. |
| `what` | yes | What applies on that day, in one sentence. |
| `source` | yes | URL of the official text where the date was read. |
| `source_label` | no | Link label (default "official text"). |

The file is refused whole if any entry is invalid (missing field, unreadable date): the run log
names the entry, and the digest goes out without the box. Only enter a date you read in the
official text, never one inferred or quoted by the press; keep the file up to date by hand when a
text is postponed or transposed.

## Validation and exit codes

`load_profile` (`src/trendsonar/config.py`) validates structure before anything runs, and lists
every problem with its file and key:

- the three profile files and `settings.yaml` exist and are YAML mappings;
- `ollama.base_url`, `ollama.model_filter`, `ollama.model_synthesize` are non-empty strings;
  `ollama.num_ctx_synthesize`, if present, is an integer ≥ 2048;
- `pipeline.max_articles_per_source` and `pipeline.max_articles_for_synthesis` are integers;
- `delivery.method` is `smtp` or `file`; with `smtp`, `delivery.smtp.host` (string),
  `delivery.smtp.port` (integer) and a `security` of `starttls` or `ssl`;
- `features` is a list of known features; `display_name` and `language`, if present, are
  non-empty strings; `email.subject`, if present, is a string whose only placeholder is
  `{date}`; with `smtp`, `email.recipient`
  is set;
- `feeds` is a non-empty list whose entries each have a `name` and a `url`; `search_queries`,
  if present, is a list of strings;
- `filter.prompt` and `synthesize.prompt` are set and use only their own placeholders, with
  balanced braces; `filter.threshold`, if present, is a number
  between 0 and 10; no `email` or `language` key is left in `prompts.yaml`.

It checks structure, not taste: thresholds and prompts are yours. `trendsonar check` adds the
feature data files (warnings), the SMTP variables, and Ollama with its two models.

| Command | Exit 0 | Exit 1 | Exit 2 |
|---|---|---|---|
| `trendsonar run` | Digest delivered (it may be a degraded digest that explains itself). | Ollama unreachable after 5 minutes or a model missing (alert report delivered instead); delivery failed after retries; unexpected error ("Run interrupted" report). | Invalid configuration or unknown profile; nothing is delivered (the delivery settings may be what is wrong). |
| `trendsonar check` | Configuration ready. | Anything not ready, including an invalid configuration. | — |
| `trendsonar init` | Configuration created. | Target folder not empty; nothing copied. | — |
| `trendsonar daemon` | — | — | Invalid configuration or unknown profile. |
