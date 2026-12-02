# trendsonar

Detects the underlying trends of a domain — not the news — from hand-curated RSS feeds, and
writes them up as a short letter, with open-weight LLMs running locally through Ollama. Zero
cloud dependency.

trendsonar runs unattended on one machine with a local GPU (a systemd timer per profile),
and delivers each digest as an HTML file or by email.

## Why

trendsonar looks for the **major underlying trends**, when there are any — not news, not
volume, not completeness. A short digest that says one solid thing beats a rich one that
embroiders, and a digest that announces "nothing salient this week" is a good digest: it is
the most frequent case, and saying so is useful.

The project exists because local models embroider. An early digest built "a trend" out of a
single cited article, and the next paragraph kept calling it "this trend". Going back through
the archive showed it was a pattern: out of 177 trend claims, 23 rested on fewer than two
distinct sources and 11 cited none.

## How it works

trendsonar is a **trend detector, not a news feed**. Each new article is read in full and
judged on its text, and each kept article is tagged with the one theme it is about. A trend is
then a fact computed from the database, not something a model is asked to notice:
**independent sources are counted per theme, week by week**, and in trend mode the digest
explains only the subjects whose count rises. A week where nothing rises gives a "nothing
salient" digest, which is a correct result.

```mermaid
flowchart TD
    collect["collect<br/>RSS feeds + optional SearXNG"] --> dedup["dedup<br/>already seen, similar titles"]
    dedup --> read["read<br/>every new article in full;<br/>under 1,500 chars dropped"]
    read --> filter["filter - LLM, one call per article<br/>score + ONE theme + press-release flag"]
    filter --> trends["trends - Python<br/>independent sources per theme and family,<br/>week by week: spikes and rises"]
    trends --> regulatory["regulatory - optional<br/>verified deadlines"]
    regulatory --> mode{"profile feature<br/>trends?"}
    mode -->|"no: classic mode"| brief["brief - LLM<br/>verified extractive briefs"]
    brief --> synthesize["synthesize - LLM<br/>finds trends in a 50-article selection"]
    mode -->|"yes: trend mode"| trend_digest["trend_digest - LLM<br/>the profile's synthesis, built on<br/>the counted signals and article summaries"]
    synthesize --> grounding["grounding - Python<br/>sources and figures checked"]
    trend_digest --> grounding
    grounding --> accounts["accounts - optional<br/>signals on followed companies"]
    accounts --> audit["audit - optional, cloud<br/>frontier-model review"]
    audit --> send["send<br/>file or SMTP, then mark articles seen"]

    classDef optional stroke-dasharray: 5 5
    class regulatory,accounts,audit optional
```

Dashed stages exist only when a feature or setting enables them; when one is absent, the
edge skips it. The mode is chosen when the graph is built, not at run time.

- **collect, dedup** (no LLM) — fetch the profile's feeds (plus a few SearXNG queries if
  search is on) and drop articles already delivered or with a near-identical title.
- **read** (no LLM) — download every new article, extract its main text with trafilatura,
  clean page chrome; a text under `pipeline.min_article_chars` (1,500) is a brief, not an
  article, and goes no further.
- **filter** (`model_filter`, `qwen3.8:27b` in the examples, no thinking) — assesses each
  article **alone** on up to 12,000 characters of its text: a 0–10 score against the
  profile's criteria, whether it is a press release, and, for articles at or above the
  threshold, **one theme**. An embedding model (`model_embed`, bge-m3) shortlists the 15
  closest existing themes; the model reuses one or creates a new one and says why. Kept
  articles go into the corpus with their full text. Themes are then classified into the
  profile's **families** (`families.yaml`, a list the maintainer owns).
- **trends** (no LLM, every profile) — recomputes, from the database, the number of
  distinct outlets per theme and per family in rolling 7-day windows by publication date
  over 12 weeks, press releases excluded, relative to the sources active each week. A
  **spike** is a week clearly above what the subject's own past predicts; a **rise** is a
  share of sources that grew by at least 50% over the last 4 weeks, across at least 6
  outlets. The strongest signals (5 at most) are passed on.
- **Writing — two modes.** *Classic* (profiles without the `trends` feature, as all three
  examples ship): `brief` makes verified extractive briefs of a balanced 50-article
  selection of the last 14 days of collection, and `synthesize` (`model_synthesize`, thinking on) is asked
  to find the trends in them; the counted signals only appear in the run log. *Trend mode*
  (feature `trends`): `trend_digest` makes one synthesis with the profile's own prompt, built
  on the counted signals and on summaries of the articles behind them (written by the filter
  model from the full texts); the counts and weekly curves are written by Python, in a box
  above the text.
- **grounding** (no LLM) — counts the independent sources cited behind every trend claim
  and checks every figure against the cited article's full text; it flags, it never edits.
- **send** — delivers (HTML file or SMTP), then marks the run's articles as seen, and only
  then: a failed run costs a run, never articles.

Each profile has one SQLite database holding everything the counting needs:

| Table | One row per | Role |
|---|---|---|
| `seen_articles` | article delivered or finally rejected | `dedup` skips them; written only by `send`, after delivery |
| `articles_corpus` | kept article | title, source, publication date, score, full text, press-release flag; the material every digest is written from |
| `themes` | theme | label, description, founding article, embedding; created by the filter, never redefined |
| `article_themes` | (article, theme) pair | the tag the counts are made of: one theme per kept article |
| `theme_family` | theme | the family it was classified into (`''` = none); rebuilt when `families.yaml` changes |
| `registry_meta`, `digest_audits`, `model_rankings` | — | families-list fingerprint; audit results (audit on); model mentions (feature `model_rankings`) |

No count is stored: signals are recomputed from dated rows at every run, so editing
`families.yaml` gives the new families their full history at once, without re-reading any
article. `trendsonar backfill-themes` tags the last months of an existing corpus so the
counts have a baseline from the first run.

Going deeper: [docs/architecture.md](docs/architecture.md) (every node, the state, the
counting rules, storage), [docs/design-decisions.md](docs/design-decisions.md) (why, with the
measurements), [docs/configuration.md](docs/configuration.md) (every setting).

## How it keeps the model honest

- **Counting decides, the model explains** (trend mode) — whether a subject is a trend is a
  count of independent sources, in Python; the model never decides it and never writes the
  numbers shown.
- **Independent sources per trend** — a deterministic check (`grounding`, no LLM) counts the
  distinct sources cited behind every trend claim and flags, in a red box right under the
  digest, those under `pipeline.min_sources_per_trend` (3 in the example settings). Two
  articles from the same outlet are one source, and press releases are never counted as
  sources of a signal.
- **Figures checked** — each clean number in the digest (not dates, years, versions or
  integers under 10) must appear in the full text of an article it cites; anything missing is
  flagged.
- **Judged on the full text** — every new article is read in full before it is scored, and
  scored alone (scores no longer depend on the neighbouring articles). The writer reads full
  texts (trend mode) or briefs whose sentences were all found word for word in the article
  (classic mode).
- **Balanced corpus selection** (classic mode) — the 50 synthesis slots are spread over
  publication days with a per-source cap, instead of "the 50 best scores".
- **Digest memory** (classic mode) — the synthesis sees the headings of the last digests
  sent, so an already-reported trend is not reported again as new.
- **Optional audit** — a frontier model can reread the digest and score it. Off by default,
  and it can neither edit nor block the digest.
- **Optional Claude backend** — `llm.backend: claude_code` (or `run --llm claude:opus`) sends
  every LLM call to one Claude model through headless Claude Code on your own subscription,
  to compare a frontier model with the local one on the same pipeline. Off by default.

The reasoning behind each of these, and what was tried before: [docs/design-decisions.md](docs/design-decisions.md).

## Quickstart

```bash
# 1. Install the `trendsonar` command (into ~/.local/bin)
git clone https://github.com/cgranetgithub/trendsonar ~/trendsonar
uv tool install --editable ~/trendsonar

# 2. Create your configuration from the shipped examples (~/.config/trendsonar)
trendsonar init

# 3. Pull the models named in ~/.config/trendsonar/settings.yaml
ollama pull qwen3.8:27b   # model_filter and model_synthesize
ollama pull bge-m3        # model_embed: theme shortlist

# 4. Validate files, Ollama and its models
trendsonar check

# 5. First digest
trendsonar run --profile security
```

The example settings use `delivery.method: file`: nothing is emailed, the digest is written
to `~/.local/share/trendsonar/reports/security/{date}.html` — open it in a browser.
`--editable` means a `git pull` in the checkout is all an update takes.

The examples run in classic mode. To switch a profile to the trend digest: let it collect for
a while (or tag its existing corpus with `trendsonar backfill-themes --profile NAME`), add a
`families.yaml` if you want themes grouped (`trendsonar draft-families` proposes one), then
add `trends` to the `features` of its `profile.yaml` — see
[docs/configuration.md](docs/configuration.md).

Next steps:
- [docs/installation.md](docs/installation.md) — requirements, email delivery, systemd timers,
  the optional SearXNG instance;
- [docs/configuration.md](docs/configuration.md) — `settings.yaml`, where configuration and
  data live (`--home`, `TRENDSONAR_HOME`, XDG folders), the audit switch.

## Requirements

- Linux (developed on Ubuntu), Python 3.12+, [uv](https://github.com/astral-sh/uv)
- [Ollama](https://ollama.com), running locally, with the models named in `settings.yaml`
- A GPU that holds the synthesis model and its context. The examples target a 24 GB card
  (a 27B model at a 32K context); on a smaller card, choose smaller models and lower
  `ollama.num_ctx_synthesize`, then check with `ollama ps` that the model sits fully on the
  GPU — see [docs/installation.md](docs/installation.md).
- Optional: an SMTP account for email delivery, a local SearXNG instance for complementary
  search, Claude Code or an Anthropic API key for the audit.

## Example profiles

Three example profiles ship with the package (`src/trendsonar/examples/config/profiles/`) and
are copied by `trendsonar init`:

| Profile | Theme | Sources |
|---|---|---|
| `security` | CVE, CERT-FR, threat intel, application security | 15 feeds + 4 search queries |
| `general-ai` | General AI, research, strategy & economics | 29 feeds + 5 search queries |
| `local-ai` | Local inference, open-weight model releases, measurements on a single GPU | 17 feeds + 4 search queries |

A profile's `sources.yaml` is a hand-curated list of RSS feeds, plus a few search queries used
only when SearXNG search is enabled. Nothing is generated from the prompts: the prompts decide
how collected articles are scored and written up, the feeds decide what is collected. The
digest language is set by `digest.language` (English in the examples) and can be overridden per
profile. How to build your own: [docs/writing-a-profile.md](docs/writing-a-profile.md).

## Commands

`--home DIR` is accepted by every command, before or after it.

| Command | What it does | Main options |
|---|---|---|
| `trendsonar run` | Run the pipeline once for a profile | `--profile NAME` (required), `--force` (ignore the "seen" state), `--dry-run` (whole pipeline, nothing delivered or marked seen, archive set apart), `--llm ollama\|claude:<model>` (which model answers every LLM call), `--no-collect` (read no feed, work on the stored corpus) |
| `trendsonar check` | Validate configuration, credentials, Ollama and its models; exit 0 means ready | `--profile NAME` (default: all profiles) |
| `trendsonar init` | Create a configuration folder from the shipped examples; never overwrites a non-empty one | — |
| `trendsonar daemon` | Troubleshooting fallback: run a profile every day at `digest.schedule_hour` (production uses systemd timers) | `--profile NAME` (required) |
| `trendsonar backfill-themes` | Tag the last months of a profile's corpus with themes, so trend counts have a history from day one; resumable, ~3 s per article; refuses to start without the embedding model; not while a run of the same profile is in progress | `--profile NAME` (required), `--months N` (default 3), `--limit N` |
| `trendsonar draft-families` | Draft families from a profile's themes into `families.draft.yaml`, to review and rename `families.yaml` | `--profile NAME` (required) |
| `trendsonar audit-report` | Audit ratings over time, read-only | `--profile NAME`, `--last N`, `--details`, `--json` |

## Limits — what it does not do

- **It needs a capable local GPU.** The examples assume 24 GB of VRAM; smaller cards work
  with smaller models, at a cost in digest quality.
- **The first digests are thin.** The classic synthesis works on a 14-day corpus, and below
  5 articles it writes no digest at all. The trend counts compare a week with the 12 before
  it: without a tagged history (`backfill-themes`) they stay silent for weeks. Expect a few
  weekly runs before either mode has material.
- **Themes fragment.** One theme per article keeps counts clean but splits a broad subject
  into several fine themes; families repair that, and the family list is yours to write and
  maintain — the model only classifies themes into it.
- **Not every article can be read, and only articles are kept.** Every new article is read in
  full before it is scored; a page that cannot be read (paywalls, 402/403) or whose text is
  under 1,500 characters (news briefs, micro-posts, short release notes) never enters the
  corpus. In a measurement on 2026-11-30, 72–81% of the articles tried passed.
- **Search is fragile.** Upstream engines behind SearXNG suspend themselves from time to time;
  when that happens the search brings nothing and the run log says so.
- **The grounding check is deliberately lenient where in doubt.** It flags, it never censors,
  and it stays silent rather than contradict a digest that may be right — it will miss some
  defects.
- **The audit is not free.** When enabled, it either counts against your Claude plan's usage
  limits or is billed per call through the API (one measured audit of a large corpus: about
  $1.29 at API list price). It also sends the digest and the (public) corpus articles off the
  machine.
- **It is not a news tracker.** It will not tell you everything that happened this week, and it
  is designed to say "nothing salient" rather than fill a section.

## Contributing, security, license

- Contributing: [CONTRIBUTING.md](CONTRIBUTING.md) — pull requests with a green CI (pytest and
  `ruff --select F`); see also the [Code of Conduct](CODE_OF_CONDUCT.md).
- Security: report vulnerabilities as described in [SECURITY.md](SECURITY.md).
- Changes: [CHANGELOG.md](CHANGELOG.md).
- License: Apache-2.0, see [LICENSE](LICENSE).
