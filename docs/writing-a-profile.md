# Writing a profile

A profile is one watch theme: a folder of `<configuration>/profiles/` (by default
`~/.config/trendsonar/profiles/`) holding `profile.yaml`, `sources.yaml` and `prompts.yaml`. This
tutorial builds one from a copied example. Every key is described in
[configuration.md](configuration.md).

## The rule behind every choice

trendsonar looks for **underlying trends**, not news. It does not aim at quantity, frequency or
exhaustiveness. A short digest that says one solid thing is better than a rich digest that
pads, and **a digest that says "nothing salient this week" is a good digest**: it is the most
frequent case, and saying so is useful.

What a profile must not push the model into:

- turning an isolated article into a trend (a hobbyist's serious tinkering says nothing about
  an industry);
- using the vocabulary of convergence without several **independent** sources (two posts from
  the same blog are one source);
- filling a section because it exists in the template;
- confusing a vendor announcement with a result, a preprint with peer-reviewed work, a demo with
  a deployment.

The pipeline enforces part of this itself: the synthesis is skipped below
`pipeline.min_articles_for_synthesis` articles, the prompt is told how many independent sources a
trend needs (`pipeline.min_sources_per_trend`), and the grounding check flags, in a red box right
under the digest, any trend section citing fewer distinct sources. With the `trends` feature
(step 6) it goes further: what is a trend is decided by counting independent sources per theme
week by week, and the model only explains what the count found. Your profile decides the rest:
what is collected, what passes the filter, and what the digest is asked to look for.

## 1. Start from an example

Copy the shipped profile closest to your theme:

```bash
cd ~/.config/trendsonar/profiles
cp -r security my-watch
```

The folder name is the profile name (`--profile my-watch`). Edit `my-watch/profile.yaml`:

```yaml
display_name: "My Watch"
features: []
email:
  subject: "My Watch — {date}"
  recipient: "you@example.com"   # only used with delivery.method: smtp
```

Add `language: fr` (or any language) if this digest should not use `digest.language`. Then
check the copy is valid before changing anything else:

```bash
trendsonar check --profile my-watch
```

## 2. Choose and verify the feeds

`sources.yaml` is a **hand-curated** list. Nothing is generated from the prompts, and the quality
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

## 4. Write the filter prompt

The filter model (`ollama.model_filter`) reads every new article in full and scores it from 0
to 10 against `filter.prompt`, one article per call; articles at or above `filter.threshold` (6
in the examples) enter the corpus and are tagged with one theme. The filter is an **entry gate**,
deliberately generous: diversity of sources matters more here than severity.

```yaml
filter:
  threshold: 6
  prompt: |
    Rate this <theme> news item from 0 to 10 based on relevance and substance.
    <what the reader wants, in their terms>

    Score 8-10: <material that could anchor a trend lasting several weeks>
    Score 5-7: <relevant and substantial, the bulk of what you keep>
    Score 0-4: <marketing, routine announcements, duplicates, empty pages>

    Title: {title}
    Source: {source}
    Summary: {summary}

    Reply with a single integer or decimal between 0 and 10. Nothing else.
```

Keep the `Title:` / `Source:` / `Summary:` block at the end as above: the filter uses
everything before the `Title:` line as your criteria, and adds its own instructions for the
theme and the press-release flag (see [configuration.md](configuration.md#filter-prompt)).

**Name the domain for the themes** (optional, recommended). `themes.domain` says what the watch
is about, and `themes.too_broad` names the themes that would be the whole domain — without it,
a profile's most frequent "theme" tends to be the profile itself (see
[configuration.md](configuration.md#themes-optional)).

**Describe what the reader actually wants, never a proxy.** The filter sorts for exactly what
the prompt describes. A business-watch profile once derived its priority market from a prospect
list that happened to be dominated by one sector: its first digest talked about nothing else.
When the interest changes, update the prompt, or the filter keeps sorting for the old one.

**Use the whole scale.** The code already asks the model to keep 8–10 for a minority. Help it
with score bands that name concrete kinds of articles. The `filter` line of the run log shows
`N% scored ≥ 8`: if most articles get 8 or more, the filter no longer sorts and the corpus
selection becomes a lottery; tighten the 8–10 band.

Note that the corpus keeps the score an article received when it first entered it: a new filter
prompt affects new articles, not those already in the window.

## 5. Write the synthesis prompt

`synthesize.prompt` tells the heavy model how to read the selected corpus. It is used in classic
mode only: with the `trends` feature the digest is written one section per counted signal by a
prompt shared by every profile, and this prompt is ignored. Start from the copied example and
change the angle, not the skeleton. What to keep:

- **The placeholders.** `{articles}` is where the articles go; `{language}` and `{min_sources}`
  keep the instructions in line with the settings. `{rankings}`, `{inventory}` and `{calendar}`
  are only filled by their features. A literal `{` or `}` must be doubled (`{{`, `}}`); any
  other `{name}` is reported by `trendsonar check` as a configuration error.
- **The rule that overrides the others**: underlying trends, not news; "nothing notable" is an
  expected answer; what is forbidden.
- **The expected structure**: at most 3 developed trends, often fewer; a trend is read over
  several weeks of publication dates and the digest says over which period; what deserves
  mention without being a trend takes one line in a short final section; a last section says
  what was set aside and why.
- **Headings**: every section starts with a `## ` Markdown heading, the period covered goes in
  the first trend's heading, and there is no `# ` title (the email header already carries the
  profile and date). A digest without `## ` headings is flagged by grounding, which counts per
  section.

What to change:

- the role and the reader ("a senior analyst talking to a CTO");
- how to qualify sources in this field (what counts as a weak source here);
- **the suggested angles**. Present them as angles to pick from, not a plan to fill: a
  thematic taxonomy of seven sections mechanically produces a list of events in seven
  sections, because any corpus has something for every box. Say that sections without material
  are removed, and that a two-section digest is a good digest.

**Do not duplicate the shared block.** After your prompt, the code appends a block identical for
every profile: the headings of the last four delivered digests, with the instruction not to
develop again a trend already covered, and common rigor rules (a trend is about one object;
"coordinated", "causal", "structural" need a source establishing the mechanism; several media
commenting on one announcement are one source; every figure must appear in the cited article;
citations written `[12][15]`). Restating these rules in your prompt only adds noise.

**`audit.context`** (optional) tells the audit reviewer, if you enable it, what good coverage
means for this domain. It is never seen by the local models.

## 6. Choose features

| Feature | Use it when | Needs |
|---|---|---|
| `accounts` | You follow specific companies and want their fundraisings, acquisitions, appointments or difficulties listed in a box. The one deliberate exception to "no news tracking": an event on a company you follow is actionable. | `accounts.yaml` |
| `regulatory` | Your readers depend on regulatory application dates. | `regulatory_calendar.yaml`, each date read in the official text |
| `model_rankings` | The theme is local models and you want the digest to know which ones the sources discuss. | Put `{rankings}` in the synthesis prompt. |
| `machine_inventory` | The digest gives advice about the reader's own machine. | Put `{inventory}` in the synthesis prompt. |
| `trends` | You want the digest to report only what the counts say is rising: one section per spike or rise of a theme or family, explained from the articles behind it, numbers computed by the program, "nothing salient" otherwise. | A tagged history (`trendsonar backfill-themes`, or several weeks of runs); ideally a `families.yaml` (`trendsonar draft-families` proposes one). `model_rankings` and `machine_inventory` have no effect with it yet. |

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

A new profile starts with an empty corpus. The synthesis needs
`pipeline.min_articles_for_synthesis` articles, and real trends need several weeks of
publication dates: judge the profile after a few weekly runs, not after the first digest.

When the profile is ready, schedule it with a timer (see
[installation.md](installation.md#schedule-with-systemd)).

## 8. Read the run log

The full run log is printed on the terminal (and in the systemd journal) at the end of each run.
The copy at the bottom of the digest is rendered by the writer (`synthesize` or
`trend_digest`), so it stops there: the
`grounding`, `accounts`, `audit` and `send` lines appear only in the terminal and journal (their
results are visible in the digest as boxes). One line per stage:

| Line | What to look at |
|---|---|
| `collect` | `N/M sources parsed`; `failed:` and `no entries:` name the feeds to fix. With search on, a second line says what SearXNG brought and what it rejected. |
| `dedup` | Articles already seen or duplicated by title. |
| `read` | `N downloaded · K kept (≥1,500 chars) · rejected: … short, … blocked, … empty · … failed (retried)`. Only kept articles are scored. Many `short` on one feed: it publishes briefs, not articles. The terminal and journal list every rejected article with its length and title. |
| `filter` | `N assessed one by one · K kept (threshold ≥6/10)`, `N% scored ≥ 8`, press releases, and the themes reused or created (plus the families classification). Almost everything kept: the prompt is too broad. Almost nothing: too narrow, or the feeds are off-topic. Mostly new themes week after week: the subjects are scattered, or `themes.too_broad` is missing. |
| `trends` | `N tagged articles over W weeks · K signal(s)` and their labels, or `nothing salient this week`. In classic mode this line is informative only. |
| `brief` | (classic mode) How many selected articles got their extractive brief, and on the first runs after an upgrade, the older corpus rows read once (transition). |
| `synthesize` | Corpus size and the window, or `insufficient corpus` with the numbers (classic mode). |
| `trend_digest` | Sections written and articles read in full, or `nothing salient` (trend mode). |
| `grounding` | Trend claims counted and those under the source threshold (terminal and journal only — see below). In the digest, a red box right under the text points to the sections concerned; an orange box lists figures not found in the cited article. |

Errors also appear in red in the digest. A digest that says nothing salient, with a clean run
log, is the profile working as intended.
