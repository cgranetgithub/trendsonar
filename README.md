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

## How it keeps the model honest

- **Independent sources per trend** — a deterministic check (`grounding`, no LLM) counts the
  distinct sources cited behind every trend claim and flags, in a red box right under the
  digest, those under `pipeline.min_sources_per_trend` (3 in the example settings).
- **Figures checked** — each clean number in the digest (not dates, years, versions or
  integers under 10) must appear in the full text of an article it cites; anything missing is
  flagged. Lines citing an article that could not be read in full are not checked.
- **Articles read in full** — the articles the synthesis receives are downloaded and
  extracted locally (trafilatura); their briefs are extractive, and only sentences found word
  for word in the article are kept. An unreadable article is labelled as such.
- **Balanced corpus selection** — the 50 synthesis slots are spread over publication days of
  a 14-day sliding window, with a per-source cap, instead of "the 50 best scores".
- **Digest memory** — the synthesis sees the headings of the last digests sent, so an
  already-reported trend is not reported again as new.
- **Optional audit** — a frontier model can reread the digest and score it. It is the single
  cloud exception, off by default, and it can neither edit nor block the digest.

The reasoning behind each of these, and what was tried before: [docs/design-decisions.md](docs/design-decisions.md).

## Pipeline

```mermaid
flowchart LR
    pre["preflight: Ollama and models"] --> collect["collect: RSS + optional SearXNG"]
    collect --> dedup["dedup"]
    dedup --> read["read: every article in full, under 1,500 chars dropped"]
    read --> filter["filter: light LLM score on the text"]
    filter --> brief["brief: verified extractive briefs"]
    brief --> synth["synthesize: heavy LLM, 14-day corpus"]
    synth --> grounding["grounding: sources and figures"]
    grounding --> send["send, then mark articles seen"]
    grounding -.->|"if audit.enabled"| audit["audit (optional)"]
    audit -.-> send
```

Each node degrades the run instead of killing it, and an article is marked "seen" only after
the digest has actually been delivered: a failed Ollama call or SMTP send costs a run, never
articles. Two optional deterministic nodes (`regulatory`, `accounts`) are added for profiles
that declare those features. Details: [docs/architecture.md](docs/architecture.md).

## Quickstart

```bash
# 1. Install the `trendsonar` command (into ~/.local/bin)
git clone https://github.com/cgranetgithub/trendsonar ~/trendsonar
uv tool install --editable ~/trendsonar

# 2. Create your configuration from the shipped examples (~/.config/trendsonar)
trendsonar init

# 3. Pull the models named in ~/.config/trendsonar/settings.yaml
ollama pull qwen3.5:9b
ollama pull qwen3.8:27b

# 4. Validate files, Ollama and its models
trendsonar check

# 5. First digest
trendsonar run --profile security
```

The example settings use `delivery.method: file`: nothing is emailed, the digest is written
to `~/.local/share/trendsonar/reports/security/{date}.html` — open it in a browser.
`--editable` means a `git pull` in the checkout is all an update takes.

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
| `trendsonar run` | Run the pipeline once for a profile | `--profile NAME` (required), `--force` (ignore the "seen" state), `--dry-run` (whole pipeline, nothing delivered or marked seen, archive set apart) |
| `trendsonar check` | Validate configuration, credentials, Ollama and its models; exit 0 means ready | `--profile NAME` (default: all profiles) |
| `trendsonar init` | Create a configuration folder from the shipped examples; never overwrites a non-empty one | — |
| `trendsonar daemon` | Troubleshooting fallback: run a profile every day at `digest.schedule_hour` (production uses systemd timers) | `--profile NAME` (required) |
| `trendsonar backfill-themes` | Tag the last months of a profile's corpus with themes, so trend counts have a history from day one; resumable, ~3 s per article; refuses to start without the embedding model; not while a run of the same profile is in progress | `--profile NAME` (required), `--months N` (default 3), `--limit N` |
| `trendsonar draft-families` | Draft families from a profile's themes into `families.draft.yaml`, to review and rename `families.yaml` | `--profile NAME` (required) |
| `trendsonar audit-report` | Audit ratings over time, read-only | `--profile NAME`, `--last N`, `--details`, `--json` |

## Limits — what it does not do

- **It needs a capable local GPU.** The examples assume 24 GB of VRAM; smaller cards work
  with smaller models, at a cost in digest quality.
- **The first digests are thin.** The synthesis works on a 14-day corpus, and below 5 articles
  it writes no digest at all; expect a few weekly runs before it has material.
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
