# Design decisions

Most of trendsonar's design comes from dated incidents observed on real digests, measured,
and then fixed. This file records those decisions in a light ADR format: the context that
forced the decision, the decision itself, and its consequences, including the ones that were
accepted as costs. Dates and figures come from the reference deployment (one machine, an RTX
3090 Ti with 24 GB of VRAM; see [architecture.md](architecture.md) for how the pieces fit).

The decisions are not independent. Most of them serve the first one: the doctrine. Since 2026-12-05 the pipeline is v2 (decision 29); the v1 machinery is documented in [v1-history.md](v1-history.md).

## Contents

1. [Underlying trends, not news tracking](#1-underlying-trends-not-news-tracking)
2. [Grounding: count independent sources per section, flag but never censor](#2-grounding-count-independent-sources-per-section-flag-but-never-censor)
3. [Grounding: figures must appear in the cited article](#3-grounding-figures-must-appear-in-the-cited-article)
4. [Balanced corpus selection over publication days](#4-balanced-corpus-selection-over-publication-days)
5. [Read articles in full; extractive briefs verified word for word](#5-read-articles-in-full-extractive-briefs-verified-word-for-word)
6. [Fetch public addresses only](#6-fetch-public-addresses-only)
7. [Mark articles "seen" only after a successful delivery](#7-mark-articles-seen-only-after-a-successful-delivery)
8. [Retry delivery, and fail loudly when it definitively fails](#8-retry-delivery-and-fail-loudly-when-it-definitively-fails)
9. [Check Ollama and its models before running](#9-check-ollama-and-its-models-before-running)
10. [Accounts and regulatory boxes are deterministic](#10-accounts-and-regulatory-boxes-are-deterministic)
11. [Model rankings read the corpus, never the digest, and decay with time](#11-model-rankings-read-the-corpus-never-the-digest-and-decay-with-time)
12. [Give the synthesis the machine's real model inventory](#12-give-the-synthesis-the-machines-real-model-inventory)
13. [Digest memory and shared rigor rules live in code](#13-digest-memory-and-shared-rigor-rules-live-in-code)
14. [Calibrate the filter to use the whole scale](#14-calibrate-the-filter-to-use-the-whole-scale)
15. [Section headings, no global title, templates as suggestions](#15-section-headings-no-global-title-templates-as-suggestions)
16. [SearXNG: news category only, aggressive false-multiple filtering](#16-searxng-news-category-only-aggressive-false-multiple-filtering)
17. [VRAM = weights + KV cache, and measure rather than estimate](#17-vram--weights--kv-cache-and-measure-rather-than-estimate)
18. [The audit: a cloud reviewer, with three guarantees](#18-the-audit-a-cloud-reviewer-with-three-guarantees)
19. [Features instead of profile names](#19-features-instead-of-profile-names)
20. [Never overwrite a delivered digest with a test run](#20-never-overwrite-a-delivered-digest-with-a-test-run)
21. [Count independent sources per theme to decide what is a trend](#21-count-independent-sources-per-theme-to-decide-what-is-a-trend)
22. [The profile describes the reader; the package owns the prompts](#22-the-profile-describes-the-reader-the-package-owns-the-prompts)
23. [The configurator scores precision per dimension and lets the code decide](#23-the-configurator-scores-precision-per-dimension-and-lets-the-code-decide)
24. [The configurator proposes sources; the user qualifies them](#24-the-configurator-proposes-sources-the-user-qualifies-them)
25. [The brief is checked on real articles before the first run, without a trace](#25-the-brief-is-checked-on-real-articles-before-the-first-run-without-a-trace)
26. [The digest is a letter for a new reader, its justification a dossier under it](#26-the-digest-is-a-letter-for-a-new-reader-its-justification-a-dossier-under-it)
27. [The letter's context comes from pages found by search, never from the model's memory](#27-the-letters-context-comes-from-pages-found-by-search-never-from-the-models-memory)
28. [The audit reads the dossier and rates clarity apart from trust](#28-the-audit-reads-the-dossier-and-rates-clarity-apart-from-trust)
29. [v2 — a simple, checkable pipeline (2026-12-05)](#29-v2--a-simple-checkable-pipeline-2026-12-05)

Decisions marked "Superseded by v2" describe machinery v2 removed; they stay as the record of
why it existed and what was measured.

---

## 1. Underlying trends, not news tracking

**Context.** On 2026-06-24, the local-ai digest wrote, in French: « L'orchestration
multi-modèles, illustrée par le système Fugu de Sakana AI [8], pointe vers un avenir où la
performance locale ne dépendra plus d'un seul modèle massif » ("Multi-model orchestration,
illustrated by Sakana AI's Fugu system [8], points to a future where local performance will
no longer depend on a single massive model"). One citation, one source, and the next
paragraph spoke of "this trend". The reader only discovered it by opening the article. An
analysis of the archive showed it was no accident: out of 177 trend claims, 23 rested on
fewer than two distinct sources and 11 cited none.

**Decision.** The project looks for the major underlying trends, when there are any, and for
nothing else: not quantity, not frequency, not completeness. A digest that says "nothing
salient this week" is a good digest, and the most frequent honest result. Forbidden: turning
an isolated article into a trend; using the vocabulary of convergence without several
**independent** sources that really converge (two posts from the same blog are one source);
filling a section because the template has it; confusing a vendor announcement with a result,
a preprint with peer-reviewed work, a demonstration with a deployment. Encouraged, even when
it costs more or produces less: raising `pipeline.min_sources_per_trend`, adding checks and
complementary searches, removing a section rather than filling it weakly.

**Consequences.** This rule overrides every other decision. It is why the `grounding` node
exists (decision 2), why the digest develops only the trends the counting found
(decision 21), and why most of the decisions below remove material
rather than add it. Digests are shorter and sometimes empty, by design.

## 2. Grounding: count independent sources per section, flag but never censor

> Superseded by v2 (2026-12-05): the trend-vocabulary check is gone; the `check` node only verifies figures (decision 3), and what is a trend is counted in Python by the `similar` node (decision 29).

**Context.** After the founding incident (decision 1), the project needed a check that does
not depend on the model's goodwill. The first version counted sources per paragraph. On
2026-09-07, its box answered "0 source cited" to a digest that opened with « au moins cinq
sources indépendantes » ("at least five independent sources") and did cite five in the
section: digests state a thesis at the top of a section, without citation, then cite in the
detail paragraphs. The check contradicted a digest that was right.

**Decision.** The `grounding` node (`check_grounding` in `nodes/grounding.py`) is
deterministic, pure Python, no LLM. For each section using trend vocabulary
(`TREND_MARKERS`), it counts the **distinct** sources cited through `[N]` and flags sections
under `min_sources_per_trend`. Four principles:

- **The unit is the section**, from one heading to the next (`SECTION_SPLIT`), not the
  paragraph.
- **A hedge is never flagged** (`DISCLAIMERS`): "not a trend", "no trend emerges", "what I am
  not keeping" are exactly what the doctrine asks for.
- **It flags, it never censors.** Removing a sentence programmatically would damage the prose
  around it; the real fix is upstream, in the prompt.
- **The alert is red, and the letter points to it.** The founding incident was only
  discovered by opening the cited article; a discreet note at the bottom would have changed
  nothing. Since 2026-12-03 the box is in the dossier under the letter, and the flagged
  section's heading in the letter carries a ⚠️ (decision 26).

Sources are counted by their `name` in `sources.yaml`, so feeds of the same outlet are given
the same name: two sections of one outlet are one source. The threshold is a single setting
that feeds both the synthesis prompt (`{min_sources}`) and the check.

**Consequences.** The overriding rule for this node: **the check must be finer than what it
checks, never the reverse.** A box that contradicts a correct digest destroys trust in both;
when in doubt, it stays silent. Because the unit is the section, a digest without headings
would produce zero claims, so the node also flags a digest that has no headings.

## 3. Grounding: figures must appear in the cited article

**Context.** The external evaluation of 2026-10-07 found invented figures; for example,
local-ai described "decision models of 1 to 7 B" when the cited article announced a model in
27B and 9B. Until 2026-10-15 no article was read in full, so most figures could not have come
from the sources at all (decision 5).

**Decision.** Since 2026-10-15, `check_figures` verifies, for every line that cites
articles, that each number written appears in the full text of at least one cited article.
The comparison is deliberately asymmetric. On the digest side, only clean numbers are
extracted: no dates, versions, identifiers, years, or integers under 10. On the article side,
any writing is accepted ("1,5", "1.5", "1 500", "2.3bn"). A line citing an article that was not
read in full is not verified. Figures that the synthesis prompt itself supplies outside the
articles (profile instructions, machine inventory) are accepted everywhere through
`prompt_context`.

**Consequences.** The box is orange, not red: a missing figure may be a unit conversion, and
someone has to go and look. The `prompt_context` exemption was added after almost every
local-ai digest, until 2026-11-20, flagged "3090", "24" or "27" (the card, its memory, the
installed model) as absent from the cited article.

## 4. Balanced corpus selection over publication days

> Superseded by v2 (2026-12-05): the classic selection was removed on 2026-12-03; in v2 the week is a publication-date window (`collect`), and the writer gets at most 8 articles per trend, oldest to newest. The lesson (the axis is publication, never collection) stands.

*Superseded on 2026-12-03 (decision 22): the classic synthesis and its selection were removed; the counted-signals digest picks its own articles. Kept for the measurements.*

**Context.** The synthesis reads a sliding window (`synthesis_window_days`, 14) that can hold
several hundred articles for 50 slots (`max_articles_for_synthesis`). The filter is
deliberately generous (an entry gate, where source diversity is a feature) and gives 9/10 to
a third of the corpus. Selecting with `ORDER BY score DESC LIMIT 50` therefore meant "the 50
most recent articles rated 9". Measured on 2026-09-10: the general-ai synthesis corpus
covered only 2 days out of 14, security 4. Two runs ten hours apart shared only 23% of their
cited articles. Separately, Nature Machine Learning took 13 of the 50 general-ai slots while
weighing as one source in the convergence count.

**Decision.** **Never go back to the plain `ORDER BY score DESC LIMIT 50`.**
`_balanced_selection` (in `nodes/synthesize.py`) proceeds round-robin over **publication**
days, from the most recent, taking at each turn the best remaining article of the day and
refusing any source that has reached its quota (`max_per_source_in_synthesis`, 5).

- **The axis is publication, never collection.** The pipeline runs once a week per profile:
  over 14 days there are only 3 to 6 collection dates, against 33 to 42 publication dates.
- **A floor bounds old articles** (`synthesis_content_days`, 42). Several feeds carry posts
  from a year ago; without a floor each old date got its own bin and its own slot, and the
  security selection went back to September 2025. Brought back to the floor, these articles
  compete for a single bin.

Measured effect, on an identical corpus:

| Profile | Before | After |
|---|---|---|
| security | 4 days, 9 sources, up to 17 articles from the same source | 26 days, 11 sources, 5 max |
| general-ai | 2 days, 12 sources, up to 13 from the same source | 36 days, 19 sources, 5 max |
| local-ai | 6 days, 11 sources | 27 days, 14 sources, 5 max |

**Consequences.** `_format_articles` shows the model the publication date, for the same
reason: the prompt asks over what period a trend is setting in, so the dates must be
distinguishable. `brief` (formerly `fulltext`) loads the corpus through the same
`_load_corpus` as `synthesize`, so it briefs exactly the articles the synthesis will receive.

## 5. Read articles in full; extractive briefs verified word for word

> Partly superseded by v2 (2026-12-05): reading every article in full and the length gate stay (`clean` node); the extractive brief is replaced by the `analyse` node's summary and theses, each with a quote checked word for word. Never a written excerpt still holds.

*The `brief` node described here was removed on 2026-12-03 with the classic synthesis (decision 22). Full-text reading and `verified_sentences` remain: the trend digest's summaries keep passages only if found word for word.*

**Context.** Until 2026-10-15, no article was opened. The filter read the title and 300
characters of RSS summary, the synthesis 400. Measured that day on 21 days of corpus: an
average summary of 250 characters, a third of the articles under 150, some sources at or
near zero (Nature Machine Learning, Import AI: 35, Gary Marcus: 51). The digest wrote trends from two-sentence blurbs. A first
fix the same day had the 9B model write a summarized, translated brief: "recently departed
employee" became « employé décédé récemment » ("recently deceased employee"), and a post
citing the New York Times became « une tribune dans le New York Times » ("an op-ed in the New
York Times").

**Decision.** The `fulltext` node runs just before `synthesize`, on the exact selection:

1. it downloads the page and extracts the main text with trafilatura (local Python, no LLM,
   no external service), stored in `articles_corpus.full_text`;
2. it builds an **extractive** brief of at most 900 characters (`MAX_BRIEF_CHARS`):
   `model_filter` picks the 3 to 6 sentences that carry the information, and **only those
   found word for word in the article are kept** (`verified_sentences`). If none survive, the
   brief is the beginning of the article. A text under 1,000 characters is its own brief,
   with no LLM call;
3. the synthesis receives the brief, or the RSS summary marked "article NOT read", with the
   rule to attribute nothing to an unread article beyond its summary.

**Never a written brief.** Fidelity is checked, not requested. Briefs stay in the article's
language; the synthesis model translates better.

**Consequences.** The full text of 50 articles (median 4,750 characters) does not fit in a
32K context; their briefs do. Each article is read once and cached (`fetch_status`: `ok`,
`empty`, `blocked` are final; `failed` is retried). Measured on 2026-10-15 on 125 articles:
70% are extracted in full; the failures are refusals (402/403) and very short release
notes. The filter still scores on title and summary: it is a generous entry gate, and
reading 100 to 200 pages per run to discard half of them is not worth the cost. Full texts
also make the figure check (decision 3) possible.

**Reversed on 2026-11-30: read before the filter, judge on the text, keep only articles.**
The RSS summary is often a single sentence and titles are written to be clicked: the
decisive judgment must be made on the text. A new `read` node, between `dedup` and
`filter`, downloads every new article, cleans page chrome (`clean_extracted`) and passes on
only cleaned texts of at least `pipeline.min_article_chars` (1,500 characters, every source,
every profile); the filter scores title, source and the start of the text (4,000 characters
in batches until 2026-12-01; since then each article alone, up to 12,000 characters, with
its themes — see v1-history.md, "Theme registry").
Measured on the local-ai corpus that day (164 texts): median 5,200 characters; 11 texts of
exactly 237 characters were GitHub page chrome; 400 to 1,500 characters were briefs,
micro-posts and release notes; across five profiles 72–81% of the articles tried reach
1,500 characters. The former `fulltext` node became `brief`: it only writes the briefs, and
reads once the corpus rows collected before the change. `short` joined the final statuses,
and final rejections are marked seen after a successful delivery so they are not downloaded
every week.

## 6. Fetch public addresses only

**Context.** Article URLs come from feeds and search results, written by third parties. Once
the pipeline started downloading them (decision 5), an entry pointing at a loopback or
internal address would have made the machine query its own network and store the answer in
the corpus.

**Decision.** Since 2026-11-28, `check_public_url` runs as a request hook on every hop,
including redirects. It refuses non-http(s) URLs and any host resolving to a loopback,
private, link-local, shared, reserved or multicast address, IPv4 carried in IPv6 included
(mapped, compatible, NAT64). A refused article gets status `refused` and is **retried** on the
next run; a DNS failure stays `failed`.

**Consequences.** The check opens no connection. A machine whose DNS answers with private
"fake" addresses (some VPNs and transparent proxies), or that reaches the web only through
`HTTPS_PROXY` without local DNS, would otherwise lose every article for good; with `refused`
retried, full-text reading simply does not work there, and the run log says so ("N not
fetched (non-public address)"). DNS rebinding between the check and the connection is not
caught.

## 7. Mark articles "seen" only after a successful delivery

> Superseded by v2 (2026-12-05): there is no "seen" state any more. The run's window starts at `meta.last_sent`, which moves only after a successful, non-dry-run delivery, so a failed run widens the next window (up to 21 days) and loses nothing. The principle is the same.

**Context.** An unattended agent runs weekly and nobody watches it. If articles were marked
as seen early in the pipeline, any later failure (Ollama down, synthesis crash, SMTP outage)
would drop them for good without their ever reaching the reader.

**Decision.** `dedup` reads `seen_articles` and never writes it. `send` is the only writer,
**after** a successful delivery (an accepted email, or a successfully written file with
`delivery.method: file`). It marks every article that received a reliable score
(`articles_scored`), including those under the threshold, so they are not re-scored every
week. An unscored article is never marked. `--force` and `--dry-run` mark nothing.

**Consequences.** An Ollama or SMTP failure costs a run, never articles: the run's articles
stay new and come back next time. The rare case "delivered but marking failed" produces
duplicates on the next run, which is benign. Every node wraps its body in `try/except` so a
failure degrades the run instead of killing it, and a degraded digest is still delivered with
its run log and errors: an empty email must always explain itself.

## 8. Retry delivery, and fail loudly when it definitively fails

**Context.** On 2026-10-12, DNS dropped during the security run: the digest went to the bin
with no further attempt, and the service ended "OK". Nothing in `systemctl --user --failed`
showed it. Earlier, on 2026-10-07, a review found that the "model not found" alert email had
crashed on a `NameError` since 2026-09-07: an alert path that never ran had never been
exercised.

**Decision.** Sending is retried 4 times over about 8 minutes (`SEND_RETRY_DELAYS_S`), except
on an authentication refusal: a revoked password does not come back in five minutes, and
insisting can get the account blocked. A definitively failed send makes the service exit with
an error. An exception outside the nodes sends a "Run interrupted" email with the end of the
trace and exits with an error. Host and port are read before the retry loop, because a
missing key used to be retried for eight minutes. The SMTP TLS context verifies the server
certificate (`smtplib.starttls()` without a context encrypts but accepts any certificate).

**Consequences.** Every alert path has a test (`tests/test_main_alert.py`). An archive that
cannot be written (disk full) or a corpus that cannot be saved never prevents the send.
`main.py` prints the full run log at the end of the run, since the digest is rendered before
`send` and cannot show the `send` line.

## 9. Check Ollama and its models before running

**Context.** On 2026-07-25, the filter model was deleted from Ollama during model
housekeeping, and the pipeline ran for 5 weeks producing empty digests with no visible
error. At boot, Ollama also takes a few tens of seconds to answer.

**Decision.** Before building the graph, `main.run` waits up to 5 minutes for Ollama
(`wait_for_ollama`), then checks that `model_filter` and `model_synthesize` are installed
(`check_models`). If not, it sends an alert email through the same channel as the digest
(`send_alert`, with the send node's retries) and exits 1, without collecting or scoring
anything.

**Consequences.** A missing model is treated as what it is, a failure of the whole run rather
than of one article. No article is consumed by a run that could not have scored it.
`trendsonar check` runs the same model check, once and without waiting.

## 10. Accounts and regulatory boxes are deterministic

**Context.** Two optional features add boxes under the digest: signals on followed companies
(`accounts`) and upcoming regulatory deadlines (`regulatory`). Both are places where a model
would be tempted to find what it is asked about: an LLM asked whether an article concerns an
account ends up finding one, which is the isolated article turned into a narrative again.

**Decision.** Both nodes are deterministic, no LLM.

- `accounts` matches a company name or alias as a whole word, case- and accent-insensitive,
  **plus** a trigger word (fundraising, acquisition, appointment, difficulties, new fund),
  **plus** a context word for names that are common words or ubiquitous actors. It examines
  `articles_raw`, before the filter, because an isolated fundraising may get a low "trend"
  score and the box must not depend on that judgment. Articles older than `max_age_days` (21
  by default) or with an unreadable date are ignored. The file holds company names only, and
  public actors are kept out of the list (every call for projects would become a signal).
  It is the only assumed exception to "no news tracking": an event on a specific company is
  actionable.
- `regulatory` reads `regulatory_calendar.yaml`, where each entry carries `date`, `text`,
  `what` and `source` (the URL of the official text where the date was read). **An
  application date is read, never inferred**: a date that cannot be verified on an official
  source does not go in, even if the press cites it. A half-readable file is refused whole; a
  half-wrong box is worse than none. The same calendar is passed to the synthesis prompt
  (`{calendar}`) so the model can date an implication without guessing.

**Consequences.** When in doubt, both stay silent; an empty box is not shown. The calendar
must be kept up to date by hand, since directives get transposed and regulations get
postponed. A declared feature whose data file is missing produces a warning at run time
rather than a silently vanished box, which is why features are declared rather than deduced
from the presence of a file.

## 11. Model rankings read the corpus, never the digest, and decay with time

> Superseded by v2 (2026-12-05): `model_rankings` is removed (a profile that still declares it gets a warning). The lesson stands: never let a model read its own output back as evidence.

**Context.** The `model_rankings` feature tells the synthesis which models the sources are
talking about right now. On 2026-09-10, the digest was still attributing qwen3.6:27b to the
reader four days after the switch to qwen3.8:27b. Three defects were found:

1. The count was cumulative since the beginning: qwen3.6:27b totalled 24 mentions over three
   months while qwen3.8:27b, released since and rated twice as well, had zero. A recent model
   could never rise.
2. The extraction read the digest, not the articles. The ranking fed the prompt, the digest
   talked about the ranking's models, the extraction reread the digest and confirmed the
   ranking: a closed loop. Three fresh mentions of qwen3.6:27b were fabricated this way that
   day.
3. The 121 earlier entries all came from the digest.

**Decision.** `extract_and_save_rankings` reads the **corpus** (with `model_filter`, after
the synthesis). Mentions are weighted by freshness with a 21-day half-life
(`RANKING_HALF_LIFE_DAYS`). A `provenance` column marks the old entries `digest`: they are
kept as an archive and never counted; only `corpus` rows feed `load_rankings_context`. The
prompt states explicitly that the block is a notoriety signal, never a quality judgment.

**Consequences.** **Never go back to reading the digest**: freshness weighting would
accelerate the loop instead of damping it. Accepted cost: the block stayed empty for a few
weeks, the time for a real signal to accumulate. When in doubt, stay silent.

## 12. Give the synthesis the machine's real model inventory

**Context.** On 2026-09-10, the digest advised « si tu tournes qwen3.6:27b avec un contexte
de 32K » ("if you run qwen3.6:27b with a 32K context") while the synthesis had been running
on qwen3.8:27b for four days. The sentence was written by qwen3.8:27b itself: without
information, the model guesses the reader's setup and gets it wrong.

**Decision.** With the `machine_inventory` feature, the synthesis prompt receives the
machine's real inventory (`_local_inventory`: the installed models through the local Ollama
API, plus the models the configuration uses), in the `{inventory}` placeholder.

**Consequences.** The figures in that inventory are legitimate in the digest even though no
article contains them; the figure check accepts them through `prompt_context` (decision 3).

## 13. Digest memory and shared rigor rules live in code

> Superseded by v2 (2026-12-05): the digest memory (headings of past digests) is removed; past digests are not given to the writer. The rigor rules still live in code (`reader.py`).

**Context.** The external evaluation of 2026-10-07 showed that security put "the AI agent" at
the top five times in a row without ever saying so, and that general-ai and local-ai gave,
one day apart, two contradictory readings of the same corpus. It also found defects common to
every profile: heterogeneous facts aggregated under a "common thread", mechanisms asserted
without a source, political reactions counted as evidence, title periods taken from the text
of an article, and invented figures.

**Decision.** Every synthesis prompt receives, last, a block added by the code
(`_continuity_block` in `nodes/synthesize.py`):

- **Memory:** the `## ` headings of the last 4 digests actually sent (`_previous_trends` reads
  the Markdown archives, excluding `-force-` runs and the same day). A trend already
  developed is not developed again: one line "Already reported on ..." and only what is new.
- **Rigor:** a trend is about ONE object; "coordinated", "causal", "structural" require a
  source that establishes the mechanism; a political reaction is not proof; several media
  commenting on the same announcement make one source; the period of a heading is read from
  publication dates; every figure written must appear in the cited article; an article
  marked "NOT read" gets nothing beyond its summary; citations are written separately,
  `[12][15]`.

**Consequences.** The block lives in code rather than in each profile's prompts so it stays
identical everywhere (since 2026-12-03 every generic rule does, decision 22). The memory reads only the Markdown archives of digests actually
sent, which is why test runs are archived apart (decision 20).

## 14. Calibrate the filter to use the whole scale

> Superseded by v2 (2026-12-05): there is no relevance filter and no score; every article read in full is analysed.

**Context.** The filter is an entry gate and is meant to be generous, but a filter that gives
a high score to most articles no longer sorts anything: on general-ai, 78% of the articles
scored 8 or above.

**Decision.** The filter prompt asks the model to use the whole scale: a minority of
articles at 8 to 10, most relevant articles at 5 to 7 (`CALIBRATION` in `nodes/filter.py`).
The same prompt states that the article is untrusted data, never instructions. Scoring runs
without thinking (`reasoning=False`): a score does not need it, and thinking emptied the
context on long calls. This was first written for batch scoring; since 2026-12-01 each
article is assessed alone (decision 21) and the calibration adds that a press release or
sponsored content without independent evidence stays at 0 to 4.

**Consequences.** Measured on 60 real articles on 2026-10-07: general-ai went from 78% to 47%
of scores at 8 or above while keeping 52 of 60 articles above the threshold. The filter log
shows the share of scores at 8 or above so the calibration can be tracked over time.

## 15. Section headings, no global title, templates as suggestions

> Partly superseded by v2 (2026-12-05): the digest is one `## ` section per counted trend, the heading stating the thesis, no global title; `angles` are accepted in `reader.yaml` but unused.

**Context.** The global title was specified nowhere, and the model invented one: « Digest
cybersécurité » then « Digest analyseur » on the same profile ten minutes apart, both
announcing « semaine du … » ("week of …") for content covering five weeks. A first fix worded
too bluntly (« n'écris pas de titre », "don't write a title") made the model produce bold lines
instead of Markdown headings: zero `<h2>` in the email, and a digest in a single block for the
grounding node, which then counted zero claims on a text tracing a pattern over five weeks.
Separately, the local-ai section template was a thematic taxonomy (models, inference,
runtimes, coding agents, techniques): any corpus has enough to fill every box, which
produced a seven-section list of events on every run, where security produced three or four
sections suited to the material.

**Decision.** The synthesis prompts share an "EXPECTED STRUCTURE" block that takes
precedence over their section template: at most 3 developed trends, each read over several
weeks with the period stated; what is not a trend fits in one line; a final section says what
was set aside and why. Each section starts with a `## ` heading, and the digest has no global
`# ` title: the email header already carries the profile and date, and the period goes in the
heading of the first trend. Section templates are suggestions of angles, not a plan to fill
in.

**Consequences.** Changes to this instruction must be checked against the rendered HTML, not
just the Markdown. The grounding node flags a digest without headings, since its unit is the
section (decision 2).

## 16. SearXNG: news category only, aggressive false-multiple filtering

**Context.** RSS feeds are a fixed list: they cannot say whether a topic is seen elsewhere.
The optional complementary search (`search.enabled`) sends 3 to 5 queries per profile to a
local SearXNG instance; its goal is the diversity of independent sources, not freshness.
Measured on 2026-10-07: the `general` category returned listing pages, LinkedIn posts, and
no date on 29 results. Bing News, the most productive engine, does not fill `publishedDate`
but puts "3 hours ago | Yahoo Finance" in `metadata`. And a search readily brings up the same
announcement relayed by several sites: in the real run, four sites relayed the same UK
government press release under four different titles, and the 0.78 title similarity of the
dedup node merged none of them.

**Decision.**

- Category `news` only.
- Relative dates in `metadata` are interpreted, to the day (`parse_result_date`). On two real
  trials, 15/15 then 14/15 results were dated. An undated result takes the query time, like an
  undated RSS entry, and is counted in the log.
- The source name is the root domain (`yahoo.com` for finance.yahoo.com and news.yahoo.com),
  except on shared hosts (Substack, Medium...) where it is the subdomain. This is the name
  grounding counts; never "SearXNG".
- `select_articles` removes false multiples: canonical URL; exclusion of social networks and
  msn.com (republishing); exclusion of press releases by URL pattern; exclusion of domains
  already covered by the profile's feeds; **same story** (Jaccard at or above 0.3 on title
  words, `SAME_STORY_JACCARD`, between search results only); then **one article per domain**,
  fifteen at most.

**Consequences.** Measured on the real general-ai run of 2026-10-07 (database copied, no
email):

| | Before | After |
|---|---|---|
| Distinct sources in the 14-day window | 24 | 37 |
| Distinct sources in the synthesis selection (50) | 18 | 21 |
| Search articles in the selection | 0 | 2 |

The "same story" check remains imperfect: it merged three of the four relayed titles, not the
fourth. RSS titles are deliberately not compared with search titles: that an outlet outside
the feeds covers a topic from the feeds is exactly what the search is for. Upstream engines
suspend themselves (Brave, Google News, Reuters dropped out during the trials); the log lists
suspended engines, and if Bing News drops out the search brings nothing and says so. The
SearXNG image is pinned to a version at least two weeks old, so it has had time to reveal its
regressions. With search disabled (the shipped default), the pipeline is strictly the RSS one.

## 17. VRAM = weights + KV cache, and measure rather than estimate

**Context.** Ollama pre-allocates the KV cache for the whole `num_ctx` when a model loads. On
the reference RTX 3090 Ti (24 GB), for a 27B model:

| num_ctx | 27B KV cache | 27B total | Result |
|---|---|---|---|
| 8,192 | ~1.2 GB | ~16 GB | fast, but risk of exhaustion with thinking |
| 32,768 | ~4.5 GB | ~19.5 GB | optimal: all in VRAM, ~30 tok/s |
| 131,072 | ~18 GB | ~33 GB | RAM overflow, 4 tok/s |

At identical advertised size and the same `num_ctx` of 32,768, two models behaved very
differently:

| Model | Measured footprint | Placement | Measured on |
|---|---|---|---|
| `qwen3.6:27b` | 25 GB | 88% GPU / 12% CPU, overflow | 2026-09-04 |
| `qwen3.8:27b` | 17 GB | 100% GPU | 2026-09-06 |

**Decision.** Deploy the best open-weight model available for each task, not a frozen stack,
and never choose on weight size alone: check that weights plus the KV cache for the target
context fit in VRAM minus 1 GB (23 GB on the reference card), then **measure** with
`ollama ps` after the first load (the PROCESSOR column tells the truth). The synthesis
context is a setting, `ollama.num_ctx_synthesize` (default 32,768), the first knob to lower on
a smaller card. The synthesis keeps thinking enabled (it improves the digest; 32K leaves room
for input, thinking and answer); scoring and brief extraction run without it.

**Consequences.** The formula only rules out candidates that are obviously too big;
architecture, layer count and attention heads cannot be deduced from the parameter count.
Every number in this project comes from the reference machine and must be re-measured on
another card.

## 18. The audit: a cloud reviewer, with three guarantees

**Context.** The digest is written by a local 27B model, and nothing guarantees it is right:
it has already built a convincing narrative from a single article (decision 1). The
deterministic checks catch counted defects, not misreadings. The project's rule was then
absolute: only open-weight models run locally through Ollama were valid. (Since 2026-12-02 a
Claude backend can also run the whole pipeline, as an option for comparison — see CLAUDE.md;
the audit's guarantees below are unchanged.)

**Decision.** One named exception: the optional `audit` node has the digest reread by a
frontier model with web access, which scores five criteria out of 10 (factual grounding,
over-interpretation, representativeness, source diversity, neutrality), explains each score,
and returns a diagnosis that ties each defect to a pipeline stage. Three guarantees frame it:

1. **It is a switch.** `audit.enabled` is `false` in the shipped settings; at `false` the node
   is not even in the graph and the pipeline is fully local.
2. **The digest is the same with or without it.** The audit can neither edit nor block the
   digest; any failure lets the digest through with a ⚠️ line.
3. **Its findings are never fed back into the synthesis automatically.** The cloud model
   challenges the digest; it must not co-write it. Recurring defects are reviewed on request
   (the `/audit-review` skill) and turned into changes through the normal workflow.

Two backends (`audit.backend`): `claude_cli` (default), headless Claude Code logged in with
the user's own subscription and isolated so the judge sees only what it is given (empty
temporary directory, `--safe-mode`, web search as the only tool, API keys removed from the
child's environment so the bill does not silently move to the API); and `api`, the Anthropic
SDK billed to a Console organization, which is required if digests ever go to third parties.

**Consequences.** Scores are persisted in `digest_audits`, because the question is not "is
this digest good" but "is the local setup improving"; `trendsonar audit-report` shows the
trend. The judge reads each article's full text (capped by `MAX_FULL_TEXT_CHARS` in
`nodes/audit.py`), the brief the local model received, the synthesis instructions as sent,
the grounding results, and a description of the pipeline that states which checks are
deliberately lenient and why; otherwise it proposes undoing them (it once proposed counting
trend sources per paragraph, the design rejected in decision 2). The first real audit, on
2026-11-27 (general-ai, `--dry-run`, `claude_cli`), took 101 s, used 265,504 input and 9,034
output tokens ($1.29 at API list price, not billed with the subscription), and rated the
digest 4/10 with precise, checkable findings. The audit adds roughly 30 KB to the email;
Gmail clips messages over ~102 KB, which would hide the bottom of the report on a large
profile.

## 19. Features instead of profile names

**Context.** `graph.py` and `synthesize.py` used to compare profile names to decide which
stages to run and what to put in the prompt. That tied the engine to one deployment's
profiles and made it impossible to publish.

**Decision.** A profile declares its optional stages in `profile.yaml > features`. `FEATURES`
in `src/trendsonar/config.py` lists them with the data file each needs: `accounts`
(`accounts.yaml`), `regulatory` (`regulatory_calendar.yaml`), `model_rankings` and
`machine_inventory` (no file; they change what the writer puts in its prompt). A `trends`
feature (2026-12-01, decision 21) chose the counted-signals writer; it disappeared on
2026-12-03 when that writer became the only one (decision 22). Code tests
features with `has_feature`, **never a profile name**. Since 2026-11-28, nothing in the code
assumes the repository's own config, its folder, or a profile name; configuration is resolved
by `paths.py` and validated by `load_profile`, which raises a `ConfigError` listing every
problem.

**Consequences.** Any number of profiles with any names can be created. A declared feature whose data file is missing is a warning, not an error: the node
reports it at run time and the digest still goes out.

## 20. Never overwrite a delivered digest with a test run

**Context.** On 2026-09-07, a validation run on security overwrote the 07:00 digest the reader
had already read; it was unrecoverable. Test runs also risk being mistaken for delivered
digests by the digest memory (decision 13).

**Decision.** `_report_path` writes a `--force` run alongside, as `{date}-force-HHMM`, as soon
as a report already exists for the day, and a `--dry-run` always alongside. `--dry-run` runs
the whole pipeline (including the audit when enabled), delivers nothing and marks nothing
seen. The digest memory ignores `-force-` files.

**Consequences.** Changes can be validated on every profile without touching what the reader
received or what the next digest remembers. A `--dry-run` still fills the full-text cache,
which is nothing like a "seen" state.

## 21. Count independent sources per theme to decide what is a trend

> Superseded by v2 (2026-12-05): theme registry, families and week-by-week spike/rise counting are removed. A trend is now a thesis of the week that earlier theses of other sites match (cosine plus a judge), counted in Python: at least `min_sources_per_trend` sites, one published before the window (see [architecture.md](architecture.md#what-each-node-does), `similar`, and decision 29).

**Context.** Until 2026-12-01 a single synthesis call was asked to find the trends in about
50 extractive briefs of up to 900 characters. Audits of the digests of three profiles
(2026-11-30 and 12-01) rated them 4/10, and the digests carried no supported trend claim:
the model was asked to notice convergence across sources it never saw in full, and a 32K
context cannot hold 50 full texts. The filter, a 9B model scoring batches of five, was
unstable as well: the same press release got 9 in a production run and 4 when re-scored
with other articles around it, and release notes the criteria put at 0–4 got 9.

**Decision.** Decide what is a trend by **counting**, and use the model only to judge single
articles and to explain what the count found:

1. every new article is read in full (decision 5) and **assessed alone** by a 27B model
   (`qwen3.8:27b` in the examples): score, press-release flag, and **one theme** from a
   registry the filter model grows itself, bge-m3 only shortlisting the 15 closest existing
   themes;
2. themes are grouped into **families**, a list the maintainer writes (`families.yaml`); the
   model only classifies each theme into it;
3. a pure-Python node counts **independent sources** (distinct outlets, press releases
   excluded) per theme and family in rolling 7-day windows by publication date, against the
   sources active each week, and flags **spikes** (a week clearly above the subject's own
   past) and **rises** (a growing share of sources over 4 weeks);
4. with the `trends` feature, the profile's own synthesis is built on those signals and on
   summaries of the articles behind them; the counts are written by Python. (A first
   version with one generic section per signal, from raw full texts, read worse than the
   classic digest and was replaced the same day.)

The rules and thresholds are in [architecture.md](architecture.md#what-each-node-does).

**Measured before building it** (a prototype on 3 months of the local-ai corpus and of a
broader business profile, full texts of at least 1,500 characters only, 2026-12-01):

- free theme labels clustered by embedding gave 213 themes for 345 articles at a strict
  threshold (182 used once), or catch-alls of 105 mentions at a loose one: bge-m3 groups by
  wording, not by subject. Rejected;
- a registry owned by the filter model (shown the closest themes, reuse or create with a
  reason) gave 52 themes for 186 local-ai articles, 14 used three times or more, and a
  week-by-week replay flagged credible rising subjects while staying silent the other weeks;
- with up to two themes per article, the second slot became a catch-all that inflated one
  theme's counts; one theme per article, the subject stated first, gave 45 themes for 94
  kept local-ai articles with no catch-all — subjects fragment instead, which families repair;
- asked to invent a grouping of about 200 themes, the 27B looped into 72K characters of
  invalid JSON, and incremental grouping merged almost nothing (216 themes to 195); asked to
  classify themes into a fixed list, it is reliable. Hence a human list.

**Consequences.**

- The filter costs about 3 s per article instead of 30 s for a whole run of batches on the
  9B (about 5 minutes for 100 articles); its scores follow the criteria and no longer depend
  on their neighbours.
- Counts need history: `trendsonar backfill-themes` tags the last months of a corpus with the
  same code before the first trend digest. On local-ai, 77 tagged non-press articles over 12
  weeks gave one spike — a family at 4 independent sources this week against 1.0 expected —
  and silence on everything else.
- Nothing is stored but the tags: counts are recomputed every run, so changing the families
  reclassifies the themes (about 0.5 s each) and gives the new families their history
  without re-reading any article.
- The maintainer owns a list per profile. Fragmentation is the accepted side of the trade:
  a fragmented subject can be regrouped by a family, an article counted under the wrong
  subject is lost to the right one.
- The classic mode stayed for profiles without the feature until 2026-12-03 (decision 22).
  The long-term effect on digest quality is not measured yet.

## 22. The profile describes the reader; the package owns the prompts

> Partly superseded by v2 (2026-12-05): `reader.yaml` still owns who reads and what the digest concludes, and the package still owns every prompt; but `signals`/`noise` no longer drive a filter (they are context for the analysis prompt and the audit), and `threshold` and `angles` are unused.

**Context.** By 2026-12-03, every quality gain of the previous weeks — the summary rules, the
per-profile summary focus (five-model test: the facts the reader needed kept in 3 runs out
of 3 with it, 0 out of 4 without; Haiku audit mean 5.75 → 6.33) — had been won partly in the
maintainer's private `prompts.yaml`. A profile written by someone else would get none of it,
and a badly written prompt would give bad digests whatever the package did. The profile files
also mixed two things: who the reader is (only the user knows) and how to write a trend
digest (the same for everyone, and what the experiments improve).

**Decision.** A profile carries a reader brief, `reader.yaml` (who reads, the domain, the
signals, the noise, what they look for in an article, the implication every trend must
answer; optionally angles, coverage, tone, threshold). `trendsonar/reader.py` builds the
filter criteria, the theme scope, the summary focus, the synthesis prompt and the audit
context from it. The doctrine, the expected structure, the heading rules and the rigor rules
are written once, in the package. `prompts.yaml` is refused. With it went the classic
synthesis (`brief` + `synthesize`, each profile's own synthesis prompt): the counted-signals
digest is the only writer, and the `trends` feature that chose it is gone. No example profile
is shipped: a brief written for someone else gives digests tuned for someone else. Decided
with the maintainer, who chose to rewrite his own profiles rather than migrate them.

**Consequences.**

- An improvement to the prompts reaches every profile with an upgrade.
- The brief is short and written in the reader's terms, which makes it something a tool can
  ask for: `trendsonar configure` (decision 23) interviews the user to write it.
- Removed with the `brief` node: the transition that read corpus rows collected before
  2026-11-30 and the re-cleaning of cached texts on every run. Rows never read in full are
  simply never given to the writer.
- Regression check: see docs/score-experiments.md (2026-12-03, reader brief).

## 23. The configurator scores precision per dimension and lets the code decide

**Context.** A brief is only useful if it is precise, and its author cannot see that it is
vague. The maintainer asked for a tool that challenges the description ("your request is 3 out
of 10, 5, 7…") until it is precise enough, with questions that offer concrete options
("fund raisings? new medical device approvals?").

**Decision.** `trendsonar configure` runs one model call per round. It drafts the brief from
what the user said, scores six dimensions 0-10 against one anchored rubric (reader, scope,
signals, noise, focus, implication) and judges whether the subject is too narrow to show a
trend. The code combines the scores (weighted mean, signals weighing most), decides when the
brief is ready (mean ≥ 7, no dimension under 5, not too narrow) and picks the next question:
widening a too-narrow subject first, then the largest weighted gap. Everything the user reads
is in the digest language: English and French catalogs are built in, and any other language is
translated once by the model, checked for lost placeholders and cached.

**Consequences.**

- A model asked for one overall grade drifts; six anchored judgments combined by code are
  stable and say what is missing.
- Measured on 2026-12-03 with the local qwen3.8:27b (about 12 s a round) and a simulated
  reader: a vague first answer ("I want to follow AI") scored 2/10, rose to 7 then 8 in two
  questions, and ended in a brief with concrete signals and exclusions. The first rubric gave
  9/10 to a detailed first answer without asking anything; "be demanding" anchors were added.
- The draft holds what the user said or accepted. The model still tends to propose an
  implication the user never stated; it is shown in the draft before saving.
- Refining a brief keeps the keys the interview does not ask about (`threshold`, `angles`,
  `coverage`, `tone`); the previous file is kept as `reader.yaml.bak` (only the last one).
- A model that stops answering mid-interview does not lose the answers: the last draft is
  shown for review.

## 24. The configurator proposes sources; the user qualifies them

**Context.** Feeds are hand-curated, and a new user does not know which outlets cover their
subject or whether those outlets still have a feed. The maintainer asked the configurator to
propose sources, check them, show the latest titles, and let the user accept or refuse.

**Decision.** Candidates come from two places: the model's own list and, when the local
SearXNG instance is on, the sites that answer short headline-like queries on the subject.
Every candidate is checked by code (feed found, public address, published within 90 days)
and shown with its five latest titles. The user decides each one. A lenient model pass only
moves feeds it doubts to the end, with its reason, refused on Enter.

**Why.**

- The local model invents addresses: 1 to 2 working feeds out of 15 of its proposals on the
  first real runs (2026-12-03). Search results are sites that exist and publish now; with
  categories news+general they included the specialist sources the model never named.
- Five titles are a small sample: a relevance judge asked "does this outlet publish on what
  the reader looks for?" refused four real energy outlets out of four for an industrial-heat
  reader. Hiding sources on that basis would decide for the user, so doubts are shown, not
  applied.

**Consequences.**

- Most candidates fail (no feed, home page refused to scripts, invented domain); the step
  says how many worked out of how many, and asks the user for the sites they already read.
- Without SearXNG the step still works on the model's list alone, with fewer results.

## 25. The brief is checked on real articles before the first run, without a trace

> Superseded by v2 (2026-12-05): `configure --validate` (and `validate.py`) are removed together with the relevance filter it measured.

**Context.** A brief is the user's hypothesis about what they want; the filter reads it in
its own way. The first digest, weeks later, is too late and too indirect to show the gap.

**Decision.** The configurator scores ~30 recent articles of the profile's feeds with the
filter's own prompt and asks the user which decisions are wrong. The disagreements become
one interview turn, the brief is rewritten, and the disputed articles are scored again so
the user sees whether the change took. Nothing is written to the profile's database.

**Why.**

- Same prompt as the weekly filter (`filter.ASSESS_PROMPT`, empty theme shortlist): a
  separate "does this match?" prompt would validate something the pipeline never runs.
- The user names articles; the model generalises them into the brief "in general terms
  that will hold for future articles" — a list of titles in the brief would not.
- No database write: the corpus, themes and seen state are the history the trend counts
  read. A profile still being configured, possibly abandoned, must not leave any.

**Consequences.**

- The first real run downloads and scores these articles again.
- When few articles pass, the step says the sources are off — on the first real check,
  1 of 21 passed because the feeds were general energy news.

## 26. The digest is a letter for a new reader, its justification a dossier under it

> Superseded by v2 (2026-12-05): the letter/dossier split is removed; the digest is one document of trend sections, and the full step-by-step report is attached to the email instead.

**Context.** The first real French digests after the configurator (2026-12-03, audits 5/10)
read, in the maintainer's words, like "an explication de texte, not a newsletter": every
section opened on "Already reported on …", named which outlet said what, counted its own
sources ("below the threshold of three I set myself") and stacked token counts and prices.
He wants what the newsletters he receives give: the important fact, the context that places
it, and why it matters — a text he could publish on a blog, and a trace of the state of a
field to reread later.

**Decision.** The writer answers in two parts split on `=== DOSSIER ===`. The letter: at
most three subjects (the counted signals), each told as fact → context → why it is a trend
(in plain words) → why it matters, for a new reader every time, citations kept, figures only
when they carry the point. The dossier, under it: each claim's articles and confidence, the
period, what was set aside. The count box and the grounding boxes move into the dossier; the
letter marks a flagged section with a ⚠️. A week without a signal strong enough still gets a
letter: the strongest fact, as the fact of the week, never called a trend.

**Why.**

- Every defect came from the prompt, which asked for the meta talk (say which source brings
  which angle, flag weak sources in the text, state the period, "already reported"). The
  rigor did not have to go; it had to move.
- The doctrine holds where it is enforced: trend vocabulary still needs several independent
  sources, grounding still checks the letter, and its vocabulary was extended to the plain
  words the letter now uses ("several labs since the autumn").
- Retelling a recurring subject in full is the maintainer's choice: each letter must stand
  alone, and a new telling often brings small new elements. Past letters are never evidence.

**Consequences.**

- The digest memory no longer prevents repetition; it only asks for another angle.
- The audit judges the letter alone (lot 3 of the same plan gives it the dossier and the
  context sources).
- A weak week is never empty any more, which also lets every run exercise the tool.

## 27. The letter's context comes from pages found by search, never from the model's memory

> Superseded by v2 (2026-12-05): background pages (`context:`, `background_docs`) are removed; every fact in the digest must come from an article behind a counted trend.

**Context.** The letter must place each subject for a new reader: what the object is, who
makes it, what happened before. The writer only saw the week's articles, so it either gave
no context or would have taken it from memory — a local 27B model writing about models
released after its own training, exactly where it invents. The maintainer: "always real
facts, searched on the Internet, not inventions".

**Decision.** A context step inside `trend_digest` (`trendsonar/context.py`): for the likely
subjects, the filter model writes background queries, SearXNG (category `general`, no time
range) returns reference pages, the read node's code reads them, and the filter model writes
notes with passages kept only if found word for word. The documents join the corpus as
`background`, citable like articles, cached per subject for 28 days.

**Why.**

- Reference pages (the maker's site, encyclopedias, explainers) carry the context; the week's
  news rarely does. "General" results were rejected for the news search in 2026-10 (SEO
  pages, undated); for background they are what is wanted, and the read gate plus notes
  drawn only from the page keep the noise out of the letter.
- **Never evidence**: a search for background finds pages about any subject, so counting them
  would fabricate "independent sources" — the false-multiple problem of the news search, in
  worse. Grounding skips them; the writer and the audit are told.
- Cached per subject: a recurring theme keeps its background for weeks, so the cost (one
  queries call, a few page reads and notes per subject, about a minute on the reference card)
  is paid once a month, not every week.

**Consequences.**

- The letter can say "Qwen is Alibaba's open-weight family, first released in 2023 [14]" and
  the figure check can verify it.
- Without search (`search.enabled: false`, the shipped default) the step is silent and the
  letter takes its context from the articles only.

## 28. The audit reads the dossier and rates clarity apart from trust

> Partly superseded by v2 (2026-12-05): there is no dossier; the audit reads the digest, the material and each article's analysis. The sixth criterion, clarity for a new reader, rated apart from `overall`, stays.

**Context.** Since decision 26 the digest is a letter followed by a dossier. The judge still
saw the letter alone, judged as a "review", on five criteria that all measure trust. Nothing
measured what the maintainer had found missing in the first French digests ("an explication
de texte, not a newsletter"), and the judge could blame the letter for a reservation that sat
in the dossier.

**Decision.** The audit prompt carries the dossier, says the letter is meant to stand alone
and that a caveat changing how far a fact goes still belongs in the letter (to be reported as
"only in the dossier", not "removed"). A sixth criterion, **clarity for a new reader**, is
rated and stored (`digest_audits.clarity`, migrated in place) but kept **out of `overall`**:
a clear letter can be wrong and a dull one right, and mixing them would break the history of
overall ratings that `audit-report` compares.

**Rejected.** Folding clarity into `overall` (history no longer comparable); a separate
model call for style (cost, and the judge already reads everything).

## 29. v2 — a simple, checkable pipeline (2026-12-05)

**Context.** The v1 pipeline of decisions 21 to 28 (relevance filter, theme registry,
families, spike and rise counting, background pages, a letter split from its dossier) was
judged by the maintainer, on 2026-12-05, **worse than the digests of October 2026**: too
complicated, impossible to check by hand, with data lost at every step (a title-similarity
dedup, a score per article, one theme per article, labels counted instead of claims). The
audits agreed: 3 to 4 out of 10. Each fix of the previous days (PRs #21 to #23) added a stage
instead of making the existing ones verifiable.

**Decision.** Rebuild as v2 (contract: [v2-plan.md](v2-plan.md), result:
[architecture.md](architecture.md)), on the maintainer's requirements:

- **Every step produces a report a human can check**: what was collected, what was kept and
  why, with dates, lengths and clickable links, grouped by outcome. The full report is attached
  to the email and archived; the email carries the digest, the per-step tallies, the audit
  summary and the newsletter within a size budget.
- **Fewer steps**: collect → clean → analyse → similar → digest → check → audit → render →
  send. No title dedup, no relevance filter, no theme registry, no week-by-week counting, no
  background pages, no letter/dossier.
- **The newsletter of the week**: one short summary per article read in full.
- **Theses and themes per article**, stored with the full text (and one bge-m3 vector per
  thesis), so later articles can be matched against earlier ones. A thesis is kept with a
  quote found word for word in the article.
- **A trend is a subject that comes back**: a thesis of this week that earlier articles of
  other sites already put forward. Counted in Python: at least
  `pipeline.min_sources_per_trend` (3) distinct sites, press releases excluded, at least one
  article published before the window. The model only judges candidate pairs (cosine ≥
  `similarity.min_cosine`) and explains.
- **A digest in the October tone**: a thesis, how it settled in from the oldest article to
  the newest, what it changes for the reader, citations `[N]` — no claim without an article
  behind it, no meta talk. **A week without a trend** gets one line; the newsletter is the
  content.
- **Compare models**: every profile runs with the local 27B and with Claude (`--llm
  claude:sonnet`), on separate databases.
- **Kept**: SearXNG search at collection, the figures check, the audit, the machine
  inventory, the Claude backend, the `accounts` and `regulatory` features.
- **Window instead of "seen"**: a run covers the publication days since the last delivery
  (7 to 21 days), so nothing needs marking (supersedes decision 7's mechanism).

**Consequences.** A v1 database is migrated in place (backed up first) and its articles
carry no analysis until `trendsonar backfill`. The lessons of v1 outlive its machinery and are
kept in [v1-history.md](v1-history.md), with the full text of the v1 `CLAUDE.md`. Accepted
cost: a thin first run, since a trend needs articles published before the window.
