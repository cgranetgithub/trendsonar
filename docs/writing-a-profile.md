# Writing a profile

A profile is one watch theme: a folder of `<configuration>/profiles/` (by default
`~/.config/trendsonar/profiles/`) holding `profile.yaml`, `sources.yaml` and `reader.yaml`.
`reader.yaml` describes the reader — who they are, what counts for them, what is noise — and
the code builds every prompt from it: the rules of the digest (underlying trends, structure,
rigor) live in the package, so they improve with it.

**The quick way: `trendsonar configure`.** An interview, in the language of your digest,
writes `reader.yaml` and `profile.yaml` for you. You say what you want to follow; each round
the tool shows how precise the description is (out of 10, from six parts: who you are, where
the subject stops, what counts as news, what you do not want, what you look for in an article,
the question a trend must answer) and asks about the weakest part, with concrete options from
your domain. It warns when a subject is too narrow to ever show a trend. When the description
is precise enough, it shows the brief; you accept it or say what to change. An empty line
stops at any time. `trendsonar configure --profile NAME` refines an existing profile (the
previous brief is kept as `reader.yaml.bak`).

The interview then moves to the **sources**. The model names outlets it knows; when the local
search engine is on (`search.enabled`), short headline-like queries find the sites that write
about the subject now. Each candidate's feed is looked for (the page's feed link, then the
usual paths), fetched through the same public-address check as the articles, and shown with
its five latest titles: you keep it (Enter) or refuse it. A feed silent for 90 days is not
shown, nor a feed without publication dates (its articles could not be counted by week).
Feeds the model doubts are on your subject come last, with its reason, and Enter refuses
them. You can paste the address of a site you already read, and ask for more proposals;
Ctrl-D ends the step and keeps what you chose. `sources.yaml` gets the feeds you kept and,
if it has none yet, 3 to 5 search queries (shown); an existing file keeps its feeds and its
own queries, and is saved first as `sources.yaml.bak` — rewriting it drops its comments. `trendsonar configure --profile NAME --sources` runs this step
alone. Most candidates fail — measured on 2026-12-03, 7 working feeds out of 40 candidates
(invented domains, sites without a feed, home pages refused to scripts): the step says so
rather than inventing addresses. Check what it wrote against step 2 below; the outlets that
matter most to you are often the ones you name yourself.

This tutorial builds a profile by hand, and explains what each key does — read it to edit
what `configure` wrote. Every key is described in [configuration.md](configuration.md).

## The rule behind every choice

trendsonar looks for **underlying trends**, not news. It does not aim at quantity, frequency or
exhaustiveness. A short digest that says one solid thing is better than a rich digest that
pads. A week without a trend is the most frequent case: the digest is then a single line, and the
newsletter of the week (one short summary per article) is the content.

What a profile must not push the model into:

- turning an isolated article into a trend (a hobbyist's serious tinkering says nothing about
  an industry);
- using the vocabulary of convergence without several **independent** sources (two posts from
  the same blog are one source);
- filling a section because it exists in the template;
- confusing a vendor announcement with a result, a preprint with peer-reviewed work, a demo with
  a deployment.

The pipeline enforces this itself: what is a trend is **counted in Python**. A trend is a
thesis of the week that earlier articles of other sites already put forward: at least
`pipeline.min_sources_per_trend` distinct sites (press releases excluded), one of them
published before the run's window. The model only extracts theses, judges candidate pairs and
writes up the trends it is given, every fact with its `[N]`; a week without a counted trend
gets one line, and the `check` node flags any figure of the digest absent from the cited
article. These rules are the package's, the same for every profile. Your profile decides the
rest: what is collected, and who the reader is — which decides what the summaries and theses
lean towards and what the digest concludes.

## 1. Create the folder

```bash
mkdir -p ~/.config/trendsonar/profiles/my-watch
```

The folder name is the profile name (`--profile my-watch`). Write `my-watch/profile.yaml`:

```yaml
display_name: "My Watch"
features: []
email:
  subject: "My Watch — {date}"
  recipient: "you@example.com"   # only used with delivery.method: smtp
```

Add `language: fr` (or any language) if this digest should not use `digest.language`.
`trendsonar check --profile my-watch` validates the folder at any step and names every
missing or invalid key.

## 2. Choose and verify the feeds

`sources.yaml` is a **hand-curated** list. Nothing is generated from the reader brief, and the quality
of the digest is bounded by it.

```yaml
feeds:
  - name: "Some Outlet"
    url: "https://example.org/feed/"
```

**Prefer independent voices to volume.** The digest needs several independent sources to call
anything a trend; ten feeds that relay the same wire stories give it one. Mix the kinds of
sources the field really has (specialist media, researchers, official bodies, practitioners'
blogs), and keep feeds that write about the theme, not general feeds where it is one topic among
fifty.

**One outlet, one name.** The trend count counts independent sites by the feed `name`. Two sections
of the same outlet must share the same `name`, or one outlet is counted as two sources:

```yaml
  - name: "Some Outlet"
    url: "https://example.org/security/feed/"
  - name: "Some Outlet"
    url: "https://example.org/research/feed/"
```

**Check that each feed is alive and dated** before adding it. trendsonar sends a browser-like
User-Agent; some sites refuse the default one of command-line tools:

```bash
URL="https://example.org/feed/"
curl -sSL -A "Mozilla/5.0 (X11; Linux x86_64) trendsonar/1.0" -o feed.xml \
     -w '%{http_code} %{content_type}\n' "$URL"
grep -cE '<item[ >]|<entry[ >]' feed.xml                       # number of entries
grep -m3 -oE '<(pubDate|published|updated)>[^<]+' feed.xml      # are entries dated, and recent?
```

You want a `200`, an XML content type, entries, and dates. An entry without a date is dated with
the day it was collected, which breaks the reading over publication dates that the window
and the "before the window" test of a trend rely on. A feed whose last entries are a year old adds nothing.

Things to know about how feeds are read:

| Behaviour | Consequence for you |
|---|---|
| Only the entries published in the run's window (since the last delivery, 7 days at least, 21 at most) are kept, and of those the `pipeline.max_articles_per_source` (8 shipped) most recent per feed. | A feed that publishes dozens of posts a week is only partly read. Prefer a topical sub-feed of a high-volume outlet. |
| Every collected article is downloaded once and read in full; a cleaned text under `pipeline.min_article_chars` (1,500 characters) is not analysed, and there is no relevance filter: what is long enough is kept. | A feed of news briefs, micro-posts or short release notes brings almost nothing; a site that refuses downloads (paywall, 403) brings nothing at all. Check the `clean` section of the report. |
| `ignore_summary: true` discards a feed's summary. | Use it when the summary is boilerplate or misleading (for instance the same old text repeated under every post); the summary only feeds the `accounts` box. |
| On GitHub `…/releases.atom` feeds, pre-releases are skipped. | Release feeds can be used for projects you track. |

After each run, the `collect` line of the run log (and section 1 of the report, per source) names the feeds that **failed** and those that
answered with **no entries**: that is the signal to repair or remove a feed.

## 3. Write the search queries (optional)

`search_queries` are only used when SearXNG is set up and `search.enabled` is true (see
[installation.md](installation.md#optional-complementary-search-searxng)). Their purpose is to
see whether a topic is covered by outlets your feeds do not read: diversity of sources, not
freshness.

```yaml
search_queries:
  - "ransomware attack"
  - "software supply chain attack"
  - "cyberattaque"
```

- Describe a **theme**, never an event or a product launch.
- Three to five queries: each extra query risks getting the upstream engines to suspend you, and
  `search.max_articles` caps the contribution anyway.
- A query in another language reaches another press.

## 4. Describe the reader (`reader.yaml`)

Everything the models are told about your watch comes from this file. Write it in the reader's
terms, from what they actually want:

```yaml
reader: >-
  an early-stage investor in digital health, who decides which subjects to look into
domain: "connected medical devices, diagnostic AI, hospital software"
signals:                      # what this reader looks for (read by the audit reviewer)
  - a regulatory clearance (FDA, CE) of a connected device or a diagnostic AI
  - a clinical trial result with its numbers
  - a deployment in hospitals, with its scale
noise:                        # what this reader does not want (read by the audit reviewer)
  - consumer wellness apps
  - press releases with no evidence
focus: >-                     # what the analysis keeps first, after the article's main point
  the indication, the regulatory stage, the clinical evidence, the amount raised
implication: >-               # the question every developed trend must answer
  what does it change for where to invest in the next year?
# optional
coverage: >-                  # for the audit reviewer, if enabled
  the major FDA decisions of the period; vendor claims told apart from trial results
tone: "direct, an investor talking to an investor"
```

`threshold`, `angles`, `too_broad` and `also_relevant` are still accepted (older briefs, and
the configurator, write them) but no v2 node reads them: they steered the relevance filter,
the theme registry and the section plan, all removed.

What each key drives:

- **`reader`, `domain` and `focus`** become the context of the analysis prompt: who reads, what
  the watch is about, what to look for first. The analysis **does not score or reject**
  anything, so nothing here keeps an article out; it only steers the summary and which theses
  are drawn from it. `focus` is a priority among details, after the article's own main point
  — never a filter. Measured on 2026-12-03 (v1 summaries): a five-model test kept the facts the
  reader needed in 3 runs out of 3 with it, 0 out of 4 without.
- **`reader`, `domain`, `focus`, `implication` and `tone`** are also inserted in the writer's
  prompt: every developed trend ends on `implication`, in the `tone`.
- **`signals`, `noise` and `coverage`** are required by validation (`signals` and `noise`) and
  are what the audit reviewer is told about the reader and what good coverage means for them.
  They no longer sort articles.

**Describe what the reader actually wants, never a proxy.** The analysis and the writer lean
towards exactly what the brief describes. A business-watch profile once derived its priority
market from a prospect list that happened to be dominated by one sector: its first digest
talked about nothing else. When the interest changes, update `reader.yaml`. The analysis of an
article is stored with it and never redone: a new brief affects the articles analysed from
then on, not those already analysed.

**Do not restate the rules.** The doctrine (underlying trends, "nothing notable" is a valid
answer), the expected structure (one section per counted trend, at most three), the heading
rules and the rigor rules are the package's, built into the writer's prompt. Writing them in
the brief only adds noise.

## 6. Choose features

| Feature | Use it when | Needs |
|---|---|---|
| `accounts` | You follow specific companies and want their fundraisings, acquisitions, appointments or difficulties listed in a box. The one deliberate exception to "no news tracking": an event on a company you follow is actionable. | `accounts.yaml` |
| `regulatory` | Your readers depend on regulatory application dates. | `regulatory_calendar.yaml`, each date read in the official text |
| `machine_inventory` | The digest gives advice about the reader's own machine. | Nothing: the inventory is added to the writer's prompt. |

A trend needs history: it is a subject that earlier articles already put forward. A new profile
starts with whatever its feeds still carry; for an existing database whose articles have no
analysis yet (a v1 database migrated in place, or a Claude database seeded from the local
one), `trendsonar backfill --profile NAME` analyses them, oldest first, so this week's theses
have something to be matched against. `model_rankings` (v1) is retired and does nothing.

File formats and matching rules: [configuration.md](configuration.md#features). Both `accounts`
and `regulatory` are deterministic (no LLM) and stay silent when in doubt.

## 7. Test

```bash
trendsonar check --profile my-watch
trendsonar run --profile my-watch --dry-run
```

`--dry-run` runs the whole pipeline and delivers nothing; it does not move `last_sent`, so the
next real run still covers the same window. The email and the report are archived as
`~/.local/share/trendsonar/reports/my-watch/<date>-force-HHMM.*`. A dry run is not entirely
without effect: pages read in full, analyses and similarity verdicts are stored (nothing is
downloaded or analysed twice), which is what lets the base build up while you iterate.
`--no-collect` redoes the run on the week already stored, with no feed or search request.

A new profile starts with an empty base, and a trend needs an article published before the
window: judge the profile after a few weekly runs, not after the first digest.

When the profile is ready, schedule it with a timer (see
[installation.md](installation.md#schedule-with-systemd)).

## 8. Read the run log and the report

The full run log is printed on the terminal (and in the systemd journal) at the end of each
run, and is section 8 of the **report**, the HTML document attached to the email (and archived
as `<date>-report.html`) that shows every step's data: what was collected and kept, every
article by clean status, the summaries, theses with their quotes, and each thesis with its
candidate matches and verdicts. One line per stage:

| Line | What to look at |
|---|---|
| `collect` | `N/M sources parsed · entries, published since <date> · kept`; `failed:` and `no entries:` name the feeds to fix. With search on, a second line says what SearXNG brought and what it rejected. |
| `clean` | Articles by status: `ok` (read in full, long enough), `short`, `paywall`, `empty`, `blocked`, `duplicate`, and the retried `failed` / `refused`; `week` = the articles of the window. Many `short` on one feed: it publishes briefs, not articles. The terminal and journal list every non-ok article with its length and title. |
| `analyse` | `N analysed, K already analysed, F failed · theses · tokens · model`. Failed articles are retried on the next run. |
| `similar` | `theses of the week vs stored · candidates ≥ min_cosine · judge calls, pairs cached · links · subjects · trend(s)`. No trend on a young base is normal. |
| `digest` | Trends, articles in the material, prompt size and tokens; or `0 trends` with no writer call. |
| `check` | Figure-bearing passages checked and those with a figure not found in the cited article (orange box in the digest). Terminal and journal only, like `accounts`, `audit` and `send`. |


Errors also appear in red in the digest. A digest that says nothing salient, with a clean run
log, is the profile working as intended.
