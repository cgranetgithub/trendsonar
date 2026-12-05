# trendsonar

Detects the underlying trends of a domain — not the news — from hand-curated RSS feeds, with
open-weight LLMs running locally through Ollama. Each week it sends a short trend digest,
the newsletter of the week (one summary per article read), and a full report of every step
you can check by hand. Zero cloud dependency.

trendsonar runs unattended on one machine with a local GPU (a systemd timer per profile),
and delivers by email or as HTML files.

## Why

trendsonar looks for the **major underlying trends**, when there are any — not news, not
volume, not completeness. A short digest that says one solid thing beats a rich one that
embroiders. A week without a trend is the most frequent case: the digest is then one line,
and the newsletter of the week is the content.

The project exists because local models embroider. An early digest built "a trend" out of a
single cited article, and the next paragraph kept calling it "this trend". Going back through
the archive showed it was a pattern: out of 177 trend claims, 23 rested on fewer than two
distinct sources and 11 cited none.

## How it works

A **trend is a claim that comes back**: something this week's articles assert that earlier
articles of other sites already put forward. trendsonar keeps every article it reads in
full, with the claims ("theses") each one makes, so that the week can be matched against
months of history. Whether a subject is a trend is decided by counting, before any text is
written — the model never decides it.

```mermaid
flowchart TD
    collect["collect<br/>RSS feeds + optional SearXNG,<br/>entries of the last 7 days"] --> clean
    clean["clean<br/>every new article read in full;<br/>under 1,500 chars, paywalls, duplicates out"] --> analyse
    analyse["analyse - LLM, one call per article<br/>summary, 1-4 theses with a verified quote,<br/>themes; one vector per thesis"] --> similar
    similar["similar - vectors + LLM judge<br/>this week's theses vs every stored thesis;<br/>trend = 3+ sites, one before the week"] --> digest
    digest["digest - LLM<br/>one section per trend, or one line"] --> check
    check["check - Python<br/>figures found in the cited articles"] --> audit
    audit["audit - optional, cloud<br/>frontier-model review"] --> send
    send["send<br/>email or file + full report attached"]

    classDef optional stroke-dasharray: 5 5
    class audit optional
```

- **collect** — the profile's feeds (plus a few SearXNG queries if search is on), keeping
  every entry published in the window: the last 7 days, widened back to the last delivery
  when a week was missed.
- **clean** (no LLM) — downloads each new article once, extracts its main text with
  trafilatura, removes page chrome. A text under 1,500 characters is a brief, not an article;
  paywalls, unreadable pages and exact duplicates are set aside. There is **no relevance
  filter**: every article read in full goes on.
- **analyse** (`model_filter`) — per article: a 2-3 sentence summary (the newsletter), 1 to 4
  theses — what the author asserts — each backed by a sentence quoted from the article and
  checked word for word, a few themes, a kind (news, analysis, press release…). Each thesis
  gets a bge-m3 vector. All of it is stored with the full text.
- **similar** — compares each thesis of the week with every stored thesis, has the model
  judge the closest pairs (same claim, same object, contrary, unrelated), and groups them
  into subjects. A **trend** is a subject carried by at least three distinct sites (press
  releases excluded), one of which published before the week.
- **digest** (`model_synthesize`, thinking on) — one section per trend (three at most): what
  it is, how it settled in from the oldest article to the newest, what it changes for you,
  every fact cited [N]. No trend → one line, no model call.
- **check** (no LLM) — every figure of the digest must be found in the cited article's text;
  anything missing is flagged, never edited.
- **send** — the email carries the digest, the checks, the newsletter and per-step tallies;
  the **full report** (every source, every article with its status, length and link, every
  thesis and its matches, every subject and why it is or is not a trend) is attached and
  archived.

Each profile has one SQLite database holding every article read in full, its analysis, the
thesis vectors and the judged matches. Existing v1 databases are migrated in place on the
first run (a `.v1-backup` copy is kept); run `trendsonar backfill` once afterwards so the
history has theses to match against.

Going deeper: [docs/architecture.md](docs/architecture.md) (every node, the database, the
report), [docs/v2-plan.md](docs/v2-plan.md) (why v2), [docs/v1-history.md](docs/v1-history.md)
(the previous pipeline and its lessons), [docs/configuration.md](docs/configuration.md)
(settings).

## How it keeps the model honest

- **Counting decides, the model explains** — the trend rule (sites, dates, press releases
  excluded) is applied in Python before the writer is called.
- **Every step is checkable** — the attached report lists what was collected, kept and why,
  with links, dates and lengths.
- **Quotes and figures checked** — a thesis's quote must be found word for word in the
  article; a summary sentence or thesis with a figure the article lacks is dropped; every
  figure of the digest must appear in a cited article.
- **Judged on the full text** — never on a title or an RSS summary.
- **Optional audit** — a frontier model can reread the digest and score it. Off by default,
  and it can neither edit nor block the digest.
- **Optional Claude backend** — `--llm claude:sonnet` sends every LLM call to one Claude model
  through headless Claude Code on your own subscription, on a separate database, to compare
  a frontier model with the local one on the same pipeline. Off by default.

## Quickstart

```bash
# 1. Install the `trendsonar` command (into ~/.local/bin)
git clone https://github.com/cgranetgithub/trendsonar ~/trendsonar
uv tool install --editable ~/trendsonar

# 2. Create your configuration folder with the example settings (~/.config/trendsonar)
trendsonar init

# 3. Pull the models named in ~/.config/trendsonar/settings.yaml
ollama pull qwen3.8:27b   # model_filter and model_synthesize
ollama pull bge-m3        # model_embed: one vector per thesis (required)

# 4. Describe what you want to follow: an interview writes the profile's reader brief,
#    then proposes sources, checks their feeds, and you keep or refuse each one
trendsonar configure

# 5. Validate files, Ollama and its models
trendsonar check

# 6. First run
trendsonar run --profile my-watch
```

The example settings use `delivery.method: file`: nothing is emailed, the email and its
report are written to `~/.local/share/trendsonar/reports/my-watch/` (`{date}.html` and
`{date}-report.html`) — open them in a browser. `--editable` means a `git pull` in the
checkout is all an update takes.

Trends need history: the first weeks mostly give the newsletter. With an existing database,
`trendsonar backfill --profile NAME` analyses what is stored so that this week can be matched
against it.

Next steps:
- [docs/writing-a-profile.md](docs/writing-a-profile.md) — the reader brief, feeds, testing;
- [docs/installation.md](docs/installation.md) — requirements, email delivery, systemd timers,
  the optional SearXNG instance;
- [docs/configuration.md](docs/configuration.md) — `settings.yaml`, where configuration and
  data live (`--home`, `TRENDSONAR_HOME`, XDG folders), the audit switch.

## Requirements

- Linux (developed on Ubuntu), Python 3.12+, [uv](https://github.com/astral-sh/uv)
- [Ollama](https://ollama.com), running locally, with the models named in `settings.yaml`
  (the embedding model included)
- A GPU that holds the synthesis model and its context. The examples target a 24 GB card
  (a 27B model at a 32K context); on a smaller card, choose smaller models and lower
  `ollama.num_ctx_synthesize`, then check with `ollama ps` that the model sits fully on the
  GPU — see [docs/installation.md](docs/installation.md).
- Optional: an SMTP account for email delivery, a local SearXNG instance for complementary
  search, Claude Code or an Anthropic API key for the audit or the Claude backend.

## Profiles

No profile ships with the package: a profile is written for its reader, and one written for
someone else gives digests tuned for someone else. A profile is a folder of three files:
`profile.yaml` (name, language, optional features, email), `sources.yaml` (a hand-curated
list of RSS feeds, plus a few search queries used only when SearXNG search is enabled) and
`reader.yaml` (who reads, what counts for them, what they look for in an article, what every
trend must answer for them). The feeds decide what is collected; the reader brief decides
how articles are summarised and how the digest is written. The digest language is set by
`digest.language` (English in the example settings) and can be overridden per profile. How
to write one: [docs/writing-a-profile.md](docs/writing-a-profile.md).

## Commands

`--home DIR` is accepted by every command, before or after it.

| Command | What it does | Main options |
|---|---|---|
| `trendsonar run` | Run the pipeline once for a profile | `--profile NAME` (required), `--dry-run` (whole pipeline, nothing delivered, last delivery date unchanged, archive set apart), `--force` (archive alongside when today's email exists), `--llm ollama\|claude:<model>` (which model answers every LLM call), `--no-collect` (read no feed, work on the week already stored) |
| `trendsonar backfill` | Analyse every stored article that has no analysis yet (summary, theses, vectors), oldest first; resumable | `--profile NAME` (required), `--llm`, `--limit N` |
| `trendsonar check` | Validate configuration, credentials, Ollama and its models; exit 0 means ready | `--profile NAME` (default: all profiles) |
| `trendsonar init` | Create a configuration folder with the example settings (no profile); never overwrites a non-empty one | — |
| `trendsonar configure` | Interview, in the digest language, that writes a profile's reader brief (it scores how precise the description is and asks about its weakest part until it is precise enough), then proposes sources whose feeds it has checked, shown with their latest titles | `--profile NAME` (refine an existing profile), `--sources` (sources step only), `--llm` |
| `trendsonar daemon` | Troubleshooting fallback: run a profile every day at `digest.schedule_hour` (production uses systemd timers) | `--profile NAME` (required) |
| `trendsonar audit-report` | Audit ratings over time, read-only | `--profile NAME`, `--last N`, `--details`, `--json` |

## Limits — what it does not do

- **It needs a capable local GPU.** The examples assume 24 GB of VRAM; smaller cards work
  with smaller models, at a cost in quality.
- **Trends need history.** A trend needs an article published before the week: without a
  stored history (or a `backfill`), the first weeks give the newsletter and rarely a trend.
- **Not every article can be read.** Pages behind a paywall, refused (402/403) or whose text
  is under 1,500 characters (briefs, micro-posts, short release notes) are set aside — and
  listed in the report. In a measurement on 2026-11-30, 72–81% of the articles tried passed.
- **Matching rests on the theses.** A claim phrased too narrowly by the analysis model is
  never met again; the report shows every thesis and its candidates so you can judge.
- **Search is fragile.** Upstream engines behind SearXNG suspend themselves from time to time;
  when that happens the search brings nothing and the report says so.
- **The checks are lenient where in doubt.** They flag, they never censor, and they stay
  silent rather than contradict a digest that may be right.
- **The audit is not free.** When enabled, it counts against your Claude plan's usage limits
  or is billed through the API (one measured audit of a large corpus: about $1.29 at API list
  price), and it sends the digest and the (public) cited articles off the machine.
- **It is not a news tracker.** It will not tell you everything that happened this week in
  its digest — the newsletter lists what was read, the digest only what comes back.

## Contributing, security, license

- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) — pull requests with a green CI (pytest and
  `ruff --select F`); see also the [Code of Conduct](CODE_OF_CONDUCT.md).
- Security: report vulnerabilities as described in [SECURITY.md](SECURITY.md).
- Changes: [CHANGELOG.md](CHANGELOG.md).
- License: Apache-2.0, see [LICENSE](LICENSE).
