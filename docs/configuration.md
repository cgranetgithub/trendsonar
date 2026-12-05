# Configuration reference

Every key trendsonar reads, with its type, the value shipped in the example settings
(`src/trendsonar/examples/config/settings.yaml`, copied by `trendsonar init`; no example
profile is shipped) and its effect. When a key is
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
    reader.yaml                 # the reader brief: the prompts are built from it
    accounts.yaml               # only with the `accounts` feature
    regulatory_calendar.yaml    # only with the `regulatory` feature
<data>/
  db/<name>.db                  # one SQLite database per profile (articles, vectors, links)
  reports/<name>/<date>.html          # the archived email
  reports/<name>/<date>-report.html   # the full step-by-step report (attached to the email)
  reports/<name>/<date>.md            # the digest as Markdown
  reports/<name>/<date>-force-HHMM.*  # --dry-run, and --force when an email exists that day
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
| `model_filter` | string, **required** | `"qwen3.8:27b"` | — | The analysis model: reads each article in full and writes its summary, theses with quotes, themes and kind (`analyse`), and judges the closest thesis pairs (`similar`, the judge). JSON mode, no thinking, one short call at a time. |
| `model_embed` | string | `"bge-m3"` | `"bge-m3"` | Embedding model of the theses: one vector per thesis, written by `analyse` and compared by `similar`. **Required in practice since v2**: `check` and the preflight fail when it is not installed (and under the Claude backend it still runs on Ollama). |
| `model_synthesize` | string, **required** | `"qwen3.8:27b"` | — | Heavy model that writes the digest (`digest`), thinking enabled. |
| `num_ctx_synthesize` | integer ≥ 2048 | `32768` | `32768` | Context window of the synthesis model. Ollama pre-allocates its KV cache at load time: weights + KV cache must fit in VRAM. The first knob to lower on a smaller card. |

A model name without a tag matches the `:latest` tag in Ollama. Before each run the three models
must be installed (with `llm.backend: ollama`), or the run is cancelled with an alert report.

### `llm` (optional)

Which model answers the pipeline's LLM calls (`trendsonar/llm.py`). Per run, `--llm` on
`run`, `backfill` and `configure` overrides it: `ollama`, `claude` or
`claude:<model>` (e.g. `claude:haiku`, `claude:opus`).

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `backend` | `ollama` \| `claude_code` | `ollama` | `ollama` | `ollama`: the local models of the `ollama` block. `claude_code`: every call (analysis, similarity judge, writing) goes to ONE Claude model through headless Claude Code (`claude -p`), logged in with your own Claude subscription — nothing billed per call, it counts against the plan's usage limits. Embeddings (`model_embed`) stay on Ollama. |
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
profile's own history. On first use the database is seeded from the local one, with every
model output wiped (the analysis columns of the articles, the thesis vectors, the similarity
verdicts, the audits); the articles and their full texts are kept. The archive is not copied.
Run `trendsonar backfill --profile <p> --llm claude:<model>` first so the model analyses the
history itself (vectors are still computed by Ollama); until then the Claude database has
nothing to match this week against and finds no trend. Use the same model name every time
(`claude:opus` and `claude:claude-opus-5-5` are two different data sets). Under Claude,
`analysis.workers` analyses run in parallel.

### `delivery`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `method` | `smtp` \| `file`, **required** | `file` | — | `file`: the digest is the HTML archive under `<data>/reports/<profile>/`, and writing it is the delivery. `smtp`: an email, plus the same archive. |
| `smtp.host` | string, required with `smtp` | `"smtp.gmail.com"` | — | SMTP server. |
| `smtp.port` | integer, required with `smtp` | `587` | — | SMTP port. |
| `smtp.security` | `starttls` \| `ssl` | `starttls` | `starttls` | `starttls`: plain connection upgraded with STARTTLS (usually 587). `ssl`: implicit TLS (usually 465). The server certificate is verified in both cases. |

Either way, the date of the last delivery (`last_sent`, stored in the profile's database)
moves only once delivery succeeded, and the next run's window starts there (see `pipeline`
below): a failed run loses nothing. A `--dry-run` never moves it. SMTP delivery is retried
4 times over about 8 minutes (30, 60, 120, 300 s), except on an authentication refusal; each
connection has a 30 s timeout. The email carries the full report as an HTML attachment
(`report-<profile>-<date>.html`); with `file` the report is archived next to the digest.

### `pipeline`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `max_articles_per_source` | integer, **required** | `8` | — | Entries kept from each feed per run, most recent first. The cap applies after the window filter, so old entries never crowd out fresh ones. Keeps a prolific feed from flooding the run. |
| `min_sources_per_trend` | integer | `3` | `3` | Distinct sites required before a subject is a trend. Counted in Python by the `similar` node over the sites (feed `name`) of the articles whose theses match, press releases excluded, and one of them must have been published before the run's window. Also told to the writer and the audit. Raising it makes digests rarer and safer. |
| `min_article_chars` | integer ≥ 0 | `1500` | `1500` | Minimum length, in characters of cleaned extracted text, of an article. Every collected article is downloaded once and read in full by `clean`; a shorter text is a brief, a micro-post or a release note, not an article, and is not analysed. Same threshold for every source. |

**The run's window.** There is no setting for it. A run covers the articles published since
`min(run date − 7 days, last_sent)`, never earlier than 21 days before the run: a weekly run
covers a week, a run after a failed or skipped week covers up to three. Without a delivery
yet (first run, dry-runs only), 7 days.

`max_articles_for_synthesis`, the filter `threshold`, and the v1-only keys
(`synthesis_window_days`, `min_articles_for_synthesis`, `max_per_source_in_synthesis`,
`synthesis_content_days`) are no longer read; they are ignored if left in.

### `analysis`

The per-article analysis (`nodes/analyse.py`): summary, 1 to 4 theses each with a verified
quote, themes and a kind, then one bge-m3 vector per thesis.

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `workers` | integer ≥ 1 | `4` | `4` | Analyses run in parallel with the Claude backend only (independent `claude -p` processes). With Ollama, one at a time: one request at a time on one GPU. |

### `similarity`

How the `similar` node finds the theses of the week that come back from earlier articles of
other sites (`nodes/similar.py`, `similarity.py`). A trend itself is defined by
`pipeline.min_sources_per_trend`.

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `candidates` | integer | `6` | `6` | Closest earlier theses (cosine) compared with each thesis of the week, from other articles. |
| `min_cosine` | number | `0.62` | `0.62` | bge-m3 cosine under which a pair is not even shown to the judge. Calibrated on 2026-12-05: same-claim pairs of French theses sit at 0.64-0.86; under 0.62 only theses sharing a field, not an object. |
| `max_trends` | integer | `3` | `3` | Trends developed in the digest, strongest first (most sites, then longest time span). The others stay in the report. |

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
| `max_per_source` | integer | `1` | `1` | Articles per domain. One domain counts as one source in the trend count. |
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
subscription. The reviewer is told who the reader is and what good coverage means for them,
from `reader.yaml` (`reader`, `signals`, `noise`, `coverage`). It also receives each cited article's analysis next to its full text.

### `digest`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `language` | string | `"en"` | `en` | Language the digest is written in. Codes `fr`, `en`, `de`, `es`, `it`, `pt`, `nl` are mapped to the language name; anything else is passed to the model as written (`Catalan` works). A profile can override it. The email chrome (header and date, tallies, section titles, boxes, footer, default subject, alert emails, the report's labels) follows it: English and French are built in, another language is translated once by the synthesis model and cached in `<data>/i18n/chrome-*.json` (delete the file to have it translated again); if that translation fails the labels stay in English and the run's errors say so. The run-log lines and error messages stay in English. |
| `schedule_hour` | integer | `7` | `7` | `trendsonar daemon` only: hour of the **daily** run. Ignored by the systemd timers. |
| `timezone` | string | `""` | local time zone | `trendsonar daemon` only: time zone of `schedule_hour`. Empty means the machine's time zone. |

## `profile.yaml`

```yaml
display_name: "Local AI"
language: en                      # optional
features: [machine_inventory]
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
| `accounts` | `accounts.yaml` | A box under the digest listing fundraisings, acquisitions, appointments, new funds or difficulties of the companies you follow, found in the articles collected in the run's window. Deterministic, no LLM. |
| `regulatory` | `regulatory_calendar.yaml` | A box of verified regulatory deadlines with a countdown; the same calendar is given to the writer's prompt (`{calendar}`). Deterministic, no LLM. |
| `machine_inventory` | — | The models installed in Ollama, plus the configured ones, given to the writer's prompt (`{inventory}`), so the digest does not guess the reader's setup. |

A declared feature whose data file is missing is a warning in `check`, not an error: at run time
the node reports it in the run log and the digest still goes out. `model_rankings` (v1) is
retired: a profile that still declares it gets a warning and the feature does nothing; the
`trends` feature is gone too.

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
| `feeds[].name` | string | yes | Source name shown in the digest. **The trend count counts independent sites by this name**: give feeds of the same outlet the same name. |
| `feeds[].url` | string | yes | Feed URL. |
| `feeds[].ignore_summary` | boolean | no (`false`) | Discard the feed's summary (for feeds whose summary is boilerplate or misleading). |
| `search_queries` | list of strings | no | Queries sent to SearXNG when `search.enabled` is true; 3 to 5 is enough. |

Feed handling worth knowing: dates come from the entry's published date, then its updated date,
then the run time; on GitHub `…/releases.atom` feeds, pre-releases (`-rc`, `beta`, `dev`…) are
skipped; the WordPress footer "L'article … est apparu en premier sur …" is stripped from
summaries; summaries are truncated to 500 characters (the RSS summary only feeds the `accounts` box; analysis reads the full text).

## `reader.yaml`

The reader brief. A profile carries no prompt: the code builds the analysis context, the
writer's prompt and the audit context from this file (`src/trendsonar/reader.py`). The rules
every digest follows — only counted trends, a week without one gets one line, no claim
without an article behind it, no meta talk, the rigor rules — live in the package and
improve with it. A profile folder that still holds a `prompts.yaml` is refused with a message
pointing here.

| Key | Type | Required | Used by |
|---|---|---|---|
| `reader` | string | yes | Who reads the digest and what they decide with it. Context of the analysis prompt, opening of the writer's prompt, told to the audit reviewer. |
| `domain` | string | yes | What the watch is about. Analysis context and writer's prompt. |
| `signals` | list of strings | yes | What counts for this reader. Required by validation; read by the audit reviewer (`reader.audit_context`). |
| `noise` | list of strings | yes | What this reader does not want. Required by validation; read by the audit reviewer. |
| `focus` | string | yes | What the reader looks for inside an article. Given to the analysis as a priority among details, after the article's own main point — never a filter — and to the writer. |
| `implication` | string | yes | The concrete question every developed trend must answer for this reader; the writer ends each section on it. |
| `coverage` | string | no | What good coverage means, for the audit reviewer. |
| `tone` | string | no | How the digest talks to the reader; default: direct, an expert talking to a peer. |
| `too_broad`, `also_relevant` | string, list | no | Accepted and validated (the configurator still writes them) but **not read by any v2 node**: they steered the v1 theme registry and relevance filter. |
| `angles` | list of `{title, description}` | no | Accepted but unused since v2 (kept so old briefs validate). |
| `threshold` | number 0-10 | no | Accepted but unused since v2: the relevance filter is gone. |

Unknown keys are reported, so a typo does not silently drop a part of the brief. Text from the
brief is inserted into the prompts as is; braces need no escaping.

### How the analysis uses it

`analyse` reads each article alone, in full (the first 20,000 characters). Its prompt carries
a short paragraph built from `reader`, `domain` and `focus` — who reads and what they look for
first — so the summary and the choice of theses lean towards it. It does **not** score or
reject anything: every article of at least `min_article_chars` is analysed, whatever the
brief says. `signals` and `noise` therefore no longer sort articles; they tell the audit
reviewer what good coverage means.

### How the digest uses it

`digest` gives the writer the counted trends only: for each, its articles numbered in
publication order with site, date, title, summary, theses and verified quotes (articles that
say the contrary are marked). The prompt is the package's, with `reader`, `domain`, `focus`,
`implication` and `tone` inserted, the digest language, `pipeline.min_sources_per_trend`,
and the blocks of the profile's features (`machine_inventory`, `regulatory`). With no
trend, there is no writer call: the digest is one line, and the newsletter is the content.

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

A signal needs, in the title or summary of an article collected in the run's window: the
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
  `ollama.model_embed`, if present, is a non-empty string; `ollama.num_ctx_synthesize`, if
  present, is an integer ≥ 2048;
- `llm.backend` is a known backend and the other `llm` keys have the right types;
- `pipeline.max_articles_per_source` is an integer, `pipeline.min_article_chars`, if present,
  an integer ≥ 0;
- `delivery.method` is `smtp` or `file`; with `smtp`, `delivery.smtp.host` (string),
  `delivery.smtp.port` (integer) and a `security` of `starttls` or `ssl`;
- `features` is a list of known features (retired ones are accepted with a warning);
  `display_name` and `language`, if present, are non-empty strings; `email.subject`, if
  present, is a string whose only placeholder is `{date}`; with `smtp`, `email.recipient`
  is set;
- `feeds` is a non-empty list whose entries each have a `name` and a `url`; `search_queries`,
  if present, is a list of strings;
- `reader.yaml` holds every required key with the right type and no unknown key; no
  `prompts.yaml` is left in the folder.

It checks structure, not taste: what the reader brief says is yours. `trendsonar check` adds the
feature data files (warnings), the SMTP variables, and Ollama with its three models
(`model_filter`, `model_synthesize`, `model_embed`).

| Command | Exit 0 | Exit 1 | Exit 2 |
|---|---|---|---|
| `trendsonar run` | Digest delivered (it may be a degraded digest that explains itself). | Ollama unreachable after 5 minutes or a model missing (alert report delivered instead); delivery failed after retries; unexpected error ("Run interrupted" report). | Invalid configuration or unknown profile; nothing is delivered (the delivery settings may be what is wrong). |
| `trendsonar check` | Configuration ready. | Anything not ready, including an invalid configuration. | — |
| `trendsonar init` | Configuration created. | Target folder not empty; nothing copied. | — |
| `trendsonar configure` | Profile saved. | No `settings.yaml`, the user stopped or cancelled (Ctrl-D), the model never answered usably; nothing written. | — |
| `trendsonar backfill` | Every pending article analysed (or none pending). | A model is missing (embedding model included), or some analyses failed (retried next time). | Invalid configuration or unknown profile. |
| `trendsonar daemon` | — | — | Invalid configuration or unknown profile. |
