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

Last, the interview offers to **check the description on real articles**. It fetches the
latest articles of your feeds (about 30, taken feed by feed), reads them in full and scores
them with the filter's own prompt, as a weekly run would. It then shows up to ten articles
the filter would keep and ten it would reject, and you give the numbers of those it got
wrong, with a sentence on why. Your disagreements go back into the interview, which
rewrites the description; once you accept it, the disputed articles are scored again and you
see whether the change took (`✅ 4 → 6`). When few articles pass at all, the step says that
the sources, not the description, are off. Nothing is recorded: no corpus, no theme, nothing
marked seen. `trendsonar configure --profile NAME --validate` runs this check alone; a few
minutes on the reference card (~3 s an article).

This tutorial builds a profile by hand, and explains what each key does — read it to edit
what `configure` wrote. Every key is described in [configuration.md](configuration.md).

## The rule behind every choice

trendsonar looks for **underlying trends**, not news. It does not aim at quantity, frequency or
exhaustiveness. A short digest that says one solid thing is better than a rich digest that
pads. A week without a trend is the most frequent case: the letter then tells the strongest
fact of the week, without calling it a trend.

What a profile must not push the model into:

- turning an isolated article into a trend (a hobbyist's serious tinkering says nothing about
  an industry);
- using the vocabulary of convergence without several **independent** sources (two posts from
  the same blog are one source);
- filling a section because it exists in the template;
- confusing a vendor announcement with a result, a preprint with peer-reviewed work, a demo with
  a deployment.

The pipeline enforces this itself: what is a trend is decided by counting independent
sources per theme week by week, the model only explains what the count found, the prompt is
told how many independent sources a trend needs (`pipeline.min_sources_per_trend`), and the
grounding check flags, in a red box right under the digest, any trend section citing fewer
distinct sources. These rules are the package's, the same for every profile. Your profile
decides the rest: what is collected, and who the reader is — which decides what passes the
filter, what the summaries keep and what the digest concludes.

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

**One outlet, one name.** Grounding counts independent sources by the feed `name`. Two sections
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
the day it was collected, which breaks the reading over publication dates that the synthesis
relies on. A feed whose last entries are a year old adds nothing.

Things to know about how feeds are read:

| Behaviour | Consequence for you |
|---|---|
| Only the first `pipeline.max_articles_per_source` entries (8 shipped) of each feed are read per run. | A feed that publishes dozens of posts between two weekly runs is only partly read. Prefer a topical sub-feed of a high-volume outlet. |
| Every new article is downloaded and read in full; a cleaned text under `pipeline.min_article_chars` (1,500 characters) is dropped, and the filter scores the text, not the summary. | A feed of news briefs, micro-posts or short release notes brings almost nothing; a site that refuses downloads (paywall, 403) brings nothing at all. Check the `read` line of the run log. |
| `ignore_summary: true` discards a feed's summary. | Use it when the summary is boilerplate or misleading (for instance the same old text repeated under every post), so it is never cited as content. |
| On GitHub `…/releases.atom` feeds, pre-releases are skipped. | Release feeds can be used for projects you track. |

After each run, the `collect` line of the run log names the feeds that **failed** and those that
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
signals:                      # scores 8-10: what this reader looks for
  - a regulatory clearance (FDA, CE) of a connected device or a diagnostic AI
  - a clinical trial result with its numbers
  - a deployment in hospitals, with its scale
noise:                        # scores 0-4: what this reader does not want
  - consumer wellness apps
  - press releases with no evidence
focus: >-                     # what the summaries keep first, after the article's main point
  the indication, the regulatory stage, the clinical evidence, the amount raised
implication: >-               # the question every developed trend must answer
  what does it change for where to invest in the next year?
# optional
too_broad: "digital health in general; medical AI in general"
also_relevant:                # scores 5-7
  - an analysis of reimbursement with practical consequences
angles:                       # possible sections, never a plan to fill
  - title: "Regulation"
    description: "clearances, refusals, new rules, and what they unlock"
coverage: >-                  # for the audit reviewer, if enabled
  the major FDA decisions of the period; vendor claims told apart from trial results
tone: "direct, an investor talking to an investor"
threshold: 6                  # minimum filter score to enter the corpus
```

What each key drives:

- **`reader`, `signals`, `also_relevant`, `noise`** become the filter's scoring criteria, in
  three bands (8-10, 5-7, 0-4). The filter is an **entry gate**, deliberately generous:
  diversity of sources matters more than severity. The `filter` line of the run log shows
  `N% scored ≥ 8`: if most articles get 8 or more, `signals` is too broad.
- **`domain` and `too_broad`** tell the filter what a theme is: never the whole domain.
  Without `too_broad`, a profile's most frequent "theme" tends to be the profile itself.
- **`focus`** tells the summariser what to keep among an article's details, after its own
  main point. Measured on 2026-12-03: a five-model test kept the facts the reader needed in
  3 runs out of 3 with it, 0 out of 4 without.
- **`noise` and `implication`** become rules of the synthesis: a topic in `noise` gets one
  line at most, and every developed trend ends on `implication`.
- **`angles`** are suggested sections. Keep them few: a thematic taxonomy of seven sections
  mechanically produced a list of events in seven sections, because any corpus has something
  for every box.

**Describe what the reader actually wants, never a proxy.** The filter sorts for exactly what
the brief describes. A business-watch profile once derived its priority market from a prospect
list that happened to be dominated by one sector: its first digest talked about nothing else.
When the interest changes, update `reader.yaml`, or the filter keeps sorting for the old one.
Note that the corpus keeps the score an article received when it first entered it: a new
brief affects new articles, not those already in the corpus.

**Do not restate the rules.** The doctrine (underlying trends, "nothing notable" is a valid
answer), the expected structure (at most 3 trends, read over several weeks, a final section
for what was set aside), the heading rules and the rigor rules are the package's, built into
every synthesis prompt. Writing them in the brief only adds noise.

## 6. Choose features

| Feature | Use it when | Needs |
|---|---|---|
| `accounts` | You follow specific companies and want their fundraisings, acquisitions, appointments or difficulties listed in a box. The one deliberate exception to "no news tracking": an event on a company you follow is actionable. | `accounts.yaml` |
| `regulatory` | Your readers depend on regulatory application dates. | `regulatory_calendar.yaml`, each date read in the official text |
| `model_rankings` | The theme is local models and you want the digest to know which ones the sources discuss. | Nothing: the block is added to the synthesis prompt. |
| `machine_inventory` | The digest gives advice about the reader's own machine. | Nothing: the inventory is added to the synthesis prompt. |

Counting themes needs history: `trendsonar backfill-themes` tags the last months of an existing
corpus, and a `families.yaml` (`trendsonar draft-families` proposes one) groups fine themes so
that a subject told in several words still rises as one.

File formats and matching rules: [configuration.md](configuration.md#features). Both `accounts`
and `regulatory` are deterministic (no LLM) and stay silent when in doubt.

## 7. Test

```bash
trendsonar check --profile my-watch
trendsonar run --profile my-watch --dry-run
```

`--dry-run` runs the whole pipeline, delivers nothing and marks nothing as seen, so you can
repeat it. The digest is archived as
`~/.local/share/trendsonar/reports/my-watch/<date>-force-HHMM.html`. Articles that pass the filter
do enter the profile's corpus, and pages read in full are cached: a dry run is not entirely
without effect, which is what lets the corpus build up while you iterate.

A new profile starts with an empty corpus, and real trends need several weeks of publication
dates: judge the profile after a few weekly runs, not after the first digest.

When the profile is ready, schedule it with a timer (see
[installation.md](installation.md#schedule-with-systemd)).

## 8. Read the run log

The full run log is printed on the terminal (and in the systemd journal) at the end of each run.
The copy at the bottom of the digest is rendered by the writer (`trend_digest`), so it stops
there: the
`grounding`, `accounts`, `audit` and `send` lines appear only in the terminal and journal (their
results are visible in the digest as boxes). One line per stage:

| Line | What to look at |
|---|---|
| `collect` | `N/M sources parsed`; `failed:` and `no entries:` name the feeds to fix. With search on, a second line says what SearXNG brought and what it rejected. |
| `dedup` | Articles already seen or duplicated by title. |
| `read` | `N downloaded · K kept (≥1,500 chars) · rejected: … short, … blocked, … empty · … failed (retried)`. Only kept articles are scored. Many `short` on one feed: it publishes briefs, not articles. The terminal and journal list every rejected article with its length and title. |
| `filter` | `N assessed one by one · K kept (threshold ≥6/10)`, `N% scored ≥ 8`, press releases, and the themes reused or created (plus the families classification). Almost everything kept: `signals` is too broad. Almost nothing: too narrow, or the feeds are off-topic. Mostly new themes week after week: the subjects are scattered, or `too_broad` is missing. |
| `trends` | `N tagged articles over W weeks · K signal(s)` and their labels, or `nothing salient this week`. |
| `trend_digest` | Signals, articles summarised (new ones, asked again for a figure not in the article, reduced to verbatim passages), prompt size and model, or `nothing salient`. |
| `grounding` | Trend claims counted and those under the source threshold (terminal and journal only — see below). In the digest, a red box right under the text points to the sections concerned; an orange box lists figures not found in the cited article. |

Errors also appear in red in the digest. A digest that says nothing salient, with a clean run
log, is the profile working as intended.
