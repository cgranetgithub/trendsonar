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
    reader.yaml                 # the reader brief: every prompt is built from it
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
| `model_filter` | string, **required** | `"qwen3.8:27b"` | — | Assesses each article alone on its full text — score, themes, press-release flag (`filter`) — writes the per-article summaries the digest is built on (`trend_digest`), and extracts model mentions (`model_rankings`). Runs without thinking. A 9B model is faster but its scores were unstable and lenient (measured 2026-12-01). |
| `model_embed` | string | `"bge-m3"` | `"bge-m3"` | Embedding model that shortlists the existing themes shown to the filter. Optional: if it is not installed, the shortlist falls back to the most used themes and `check` prints a warning. |
| `model_synthesize` | string, **required** | `"qwen3.8:27b"` | — | Heavy model that writes the digest (`trend_digest`), thinking enabled. Also drafts families (`draft-families`). |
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
| `max_articles_for_synthesis` | integer, **required** | `50` | — | Caps the run's kept articles passed on after the filter ("kept today"); every kept article still enters the corpus. |
| `min_sources_per_trend` | integer | `3` | `3` | Independent sources required before a claim may be called a trend. Passed to the synthesis prompt (`{min_sources}`) and used by the grounding check, which flags trend sections under it. Sources are counted by feed `name`. Raising it makes digests rarer and safer. |
| `min_article_chars` | integer ≥ 0 | `1500` | `1500` | Minimum length, in characters of cleaned extracted text, of an article. Every new article is read in full before the filter; a shorter text is a brief, a micro-post or a release note, not an article, and never enters the corpus. Same threshold for every source. Only articles read in full and at least this long reach the writer. |

The filter threshold is per profile: `threshold` in `reader.yaml`. `synthesis_window_days`,
`min_articles_for_synthesis`, `max_per_source_in_synthesis` and `synthesis_content_days` fed the
classic synthesis removed on 2026-12-03; they are ignored if left in.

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

### `context` (background of the letter's subjects, optional)

Works only when `search.enabled` is true: before writing, the subjects the letter is likely
to develop get background pages from SearXNG (category `general`, no time range), read in
full and turned into notes the writer may cite for context — never as evidence of a trend.
See docs/architecture.md, « The trend digest ».

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `enabled` | boolean | `true` | `true` | `false` turns the step off; the letter then takes context from the week's articles only. |
| `max_subjects` | integer | `3` | `3` | Subjects searched: the strongest signals, plus the fact of the week on a weak week. |
| `queries_per_subject` | integer | `2` | `2` | Background queries the filter model writes per subject. |
| `results_per_query` | integer | `5` | `5` | Results looked at per query. |
| `docs_per_subject` | integer | `3` | `3` | Documents kept per subject, at most. |
| `refresh_days` | integer | `28` | `28` | A subject's documents are reused for this many days (table `background_docs`). |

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
from `reader.yaml` (`reader`, `signals`, `noise`, `coverage`).

### `digest`

| Key | Type | Shipped | Code default | Effect |
|---|---|---|---|---|
| `language` | string | `"en"` | `en` | Language the digest is written in. Codes `fr`, `en`, `de`, `es`, `it`, `pt`, `nl` are mapped to the language name; anything else is passed to the model as written (`Catalan` works). A profile can override it. The email chrome (header and date, count box, section titles, boxes, footer, default subject, alert emails) follows it: English and French are built in, another language is translated once by the synthesis model and cached in `<data>/i18n/chrome-*.json` (delete the file to have it translated again); if that translation fails the labels stay in English and the run's errors say so. The run-log lines and error messages stay in English. |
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

A declared feature whose data file is missing is a warning in `check`, not an error: at run time
the node reports it in the run log and the digest still goes out. The `trends` feature of
December 2026 is gone: the digest built on counted signals is now the only one.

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

## `reader.yaml`

The reader brief. Since 2026-12-03 a profile carries no prompt: the code builds the filter's
criteria, the theme scope, the summary focus, the synthesis prompt and the audit context from
this file (`src/trendsonar/reader.py`). The rules every digest follows — underlying trends,
not news; "nothing notable" is a valid answer; at most three trends read over several weeks;
the heading rules; the rigor rules — live in the package and improve with it. A profile
folder that still holds a `prompts.yaml` is refused with a message pointing here.

| Key | Type | Required | Drives |
|---|---|---|---|
| `reader` | string | yes | Who reads the digest and what they decide with it. Opens the filter criteria and the synthesis prompt; told to the audit reviewer. |
| `domain` | string | yes | What the watch is about. Theme instructions of the filter (`trend detector about: …`). |
| `signals` | list of strings | yes | What counts for this reader: the filter's 8-10 band. |
| `noise` | list of strings | yes | What this reader does not want: the filter's 0-4 band, and a synthesis rule (one line at most for such a topic). |
| `focus` | string | yes | What the reader looks for inside an article. Given to the summariser as a priority among details, after the article's own main point — never a filter. Changing it rewrites the cached summaries on the next run (their cache tag carries a hash of it). |
| `implication` | string | yes | The concrete question every developed trend must answer for this reader; the synthesis ends each topic on it. |
| `too_broad` | string | no (default `<domain> in general`) | Themes that would be the whole domain, never created. |
| `also_relevant` | list of strings | no | The filter's 5-7 band; default: a real development in the domain that is not among the signals. |
| `angles` | list of `{title, description}` | no | Suggested sections of the digest, presented as angles to pick from, never a plan to fill. |
| `coverage` | string | no | What good coverage means, for the audit reviewer. |
| `tone` | string | no | How the digest talks to the reader; default: direct, an expert to a peer, informal second person of the digest language. |
| `threshold` | number 0–10 | no (default `6`) | Minimum filter score to enter the corpus. |

Unknown keys are reported, so a typo does not silently drop a part of the brief. Text from the
brief is inserted into the prompts as is; braces need no escaping.

### How the filter uses it

Each article is assessed **alone**: the code writes the criteria from `reader`, `signals`,
`also_relevant` and `noise` in three score bands, then appends its own calibration
instruction (use the whole scale; a press release without independent evidence stays at 0-4),
the theme instructions with the closest existing themes, a warning that the article is
untrusted data, the article (title, source and up to 12,000 characters of its **full text**)
and a JSON answer format (score, theme, press-release flag). When the JSON answer cannot be
parsed, the same criteria are asked for a plain score and the article is kept without theme.

The filter tags every kept article with one theme from the profile's theme registry,
reusing an existing theme whenever it covers the subject — counting themes over time is how
trends are detected. `domain` tells the model what the watch is about; `too_broad` lists the
themes that would be the whole domain and must never be created.

### How the digest uses it

`trend_digest` gives the writer the counted signals of the week first, then each article as a
summary written from its full text (700-1,000 characters, steered by `focus`, plus passages
kept only if found word for word). The synthesis prompt is the package's, with `reader`,
`tone`, `noise`, `implication` and `angles` inserted, and filled with the digest language,
`pipeline.min_sources_per_trend`, and the blocks of the profile's features (`model_rankings`,
`machine_inventory`, `regulatory`). After it, the code appends the block shared by every
profile: the headings of the last four digests delivered (so a trend already developed is not
developed again) and common rigor rules.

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
- `reader.yaml` holds every required key with the right type, no unknown key, and a
  `threshold`, if present, between 0 and 10; no `prompts.yaml` is left in the folder.

It checks structure, not taste: what the reader brief says is yours. `trendsonar check` adds the
feature data files (warnings), the SMTP variables, and Ollama with its two models.

| Command | Exit 0 | Exit 1 | Exit 2 |
|---|---|---|---|
| `trendsonar run` | Digest delivered (it may be a degraded digest that explains itself). | Ollama unreachable after 5 minutes or a model missing (alert report delivered instead); delivery failed after retries; unexpected error ("Run interrupted" report). | Invalid configuration or unknown profile; nothing is delivered (the delivery settings may be what is wrong). |
| `trendsonar check` | Configuration ready. | Anything not ready, including an invalid configuration. | — |
| `trendsonar init` | Configuration created. | Target folder not empty; nothing copied. | — |
| `trendsonar configure` | Profile saved. | No `settings.yaml`, the user stopped or cancelled (Ctrl-D), the model never answered usably; nothing written. | — |
| `trendsonar daemon` | — | — | Invalid configuration or unknown profile. |
