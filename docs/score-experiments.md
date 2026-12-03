# Score experiments — improving the audited quality of the digests

Started 2026-11-28 at the maintainer's request: iterate on the pipeline in **atomic changes** (one
area of the software at a time), measure each change by running the `business` (a business-watch profile of the
reference deployment, not shipped) and `local-ai`
digests with their audit, keep what raises the scores, revert what does not, and record
**every** attempt here, kept or not, with a plausible explanation. `security` and
`general-ai` are not measured (the maintainer's choice); a change in shared code reaches them too.

## Method

- **One iteration = one change**, on a `claude/score-loop-N-*` branch. Both profiles are run
  with `trendsonar run --profile <p> --dry-run` (whole pipeline, audit
  included, no email). The scores come from `digest_audits` (`trendsonar audit-report --details`).
- **Noise.** One audit is one reviewer's opinion on one stochastic digest. The baseline was
  measured twice on unchanged code, same day, same corpus: `business` went from 5 to 4 overall
  with no change at all. One point is noise.
- **Decision rule.** A change is kept when the sum of the two overall scores beats the best
  baseline sum (10) **and** the mean of the five trust criteria (clarity, added on 2026-12-03, excluded) over both profiles does not drop
  below the baseline mean (5.3). Anything else is reverted.
- **Caches.** Briefs and full texts are cached in each profile's database. A change to the
  brief clears the briefs of both profiles before the run; a reverted change restores the
  cache saved before it.
- **Limits.** Same-day runs share almost the same corpus, so the comparison is fair, but a
  single run per profile per iteration remains a small sample: a kept change is "better on
  this measurement", not proven.

## Baseline (code of the pre-release repository, before the trendsonar rename)

| Run | business overall | business criteria (G/O/R/D/N) | local-ai overall | local-ai criteria |
|---|---|---|---|---|
| base 1 | 5 | 6 / 5 / 4 / 6 / 5 | 5 | 5 / 6 / 6 / 6 / 6 |
| base 2 | 4 | 5 / 3 / 4 / 6 / 4 | 5 | 4 / 6 / 6 / 7 / 6 |

G grounding, O overreach (10 = none), R representativeness, D diversity, N neutrality.
Best overall sum: 10. Criteria mean over both profiles and both runs: 5.3.

What the reviewer blamed most, on both profiles: the **brief** (the ≤ 900-character
extract the local model writes from) keeps the opening and loses the nuance — the sponsor of
a survey, a hedge ("likely", "in one case"), the thesis of the article, the scope of a
figure. The synthesis prompt already forbids presenting a vendor survey as neutral; it
cannot apply the rule when the brief cut the sentence that names the vendor.

## Iteration 1 — brief prompt asks for thesis, sponsor, scope and caveats · REVERTED

**Change** (`src/trendsonar/nodes/fulltext.py`, `BRIEF_PROMPT` only). The extractive brief prompt asked
for "what is announced or established, by whom, and the important figures". The new wording
asked the 9B to pick, from the whole text, the central claim, who is behind it (vendor,
sponsor of a survey, method, sample), the figures with their scope, and at least one
sentence carrying a caveat when the text states one; plus the antecedent of a sentence
that refers back. Same 900-character cap, same word-for-word verification. Briefs of both
profiles cleared so the selection was re-briefed (business 43, local-ai 46).

| | business overall | business G/O/R/D/N | local-ai overall | local-ai G/O/R/D/N |
|---|---|---|---|---|
| iteration 1 | 4 | 5 / 3 / 4 / 5 / 4 | 4 | 4 / 4 / 5 / 6 / 6 |

Overall sum 8 (baseline best 10), criteria mean 4.6 (baseline 5.3): **reverted**. (The
first local-ai audit of this iteration failed — "reviewer response unusable (no readable
rating)" — and was rerun; the failure is an audit-side incident, not a measurement.)

**Why it did not work — what the reviewer saw.**
- The change reached its target: the reviewer noted that the counterweights were now *in*
  the briefs (business: "57% still require human review", "ambitious", "his startup is an
  outlier"; local-ai: the regression 65.5 → 54.1 tok/s next to the gain). But the 27B
  **dropped them while writing** — it kept the half that served its thesis. The bottleneck
  moved from the brief to the synthesis.
- The 900 characters are a zero-sum budget. Spending them on method and sponsor sentences
  cost facts: the local-ai multi-model benchmark brief became pure methodology ("I
  benchmarked five local LLMs…", "All figures are actual measurements…") with no model
  name and no result, so the digest called DaisyRose "single source" when that very article
  had measured it. Lost facts produced new errors (a v1.0.0 feature presented as new in
  v1.1.0, overreach 6 → 4).
- Lesson: asking the brief for *more kinds* of sentences under the same cap trades one
  defect for another. Nuance must either get its own budget or be enforced at the
  synthesis step, where it is being dropped.

## Iteration 2 — "faithful citing" rules in the shared rigor block · REVERTED (inconclusive)

**Change** (`src/trendsonar/nodes/synthesize.py`, `_continuity_block` only — the block appended to every
synthesis prompt). Three rules added after the rigor rules: when a brief states a limit, a
counter-result, a hedge or an interested party, the sentence citing that article keeps it
("never cite only the half of an article that serves your point"); write nothing the brief
does not state (mechanism, direction, platform, version, scope); a recommendation either
comes from a cited article or is written as an explicit hypothesis, without figure or
forecast. Briefs unchanged (the iteration-1 cache was restored first).

| | business overall | business G/O/R/D/N | local-ai overall | local-ai G/O/R/D/N |
|---|---|---|---|---|
| iteration 2 | 5 | 5 / 6 / 4 / 6 / 7 | 4 | 4 / 5 / 6 / 6 / 7 |

Overall sum 9 (baseline best 10): **reverted** by the rule. The criteria mean, however,
rose to 5.6 (baseline 5.3): business's overreach 6 and neutrality 7 are the best values seen,
and both profiles reached neutrality 7. A mixed signal inside the noise band — worth
retesting later together with a fix of what still failed.

**Why it did not clear the bar — what the reviewer saw.**
- Partly obeyed: business flagged vendor interests (DesignVerse, Vistra) and owned a "nothing new
  this period" answer; local-ai qualified a Hugging Face post as a vendor announcement.
- Partly ignored: the 27B still dropped hedges that were in the briefs ("in one case,
  estimated" on business [41], "rather than a guaranteed speed increase" on local-ai [17]),
  and local-ai still wrote an unsourced bold recommendation ("update Ollama and enjoy
  targeted bpw quantization"). The reviewer's hypothesis: the local-ai profile prompt says
  "ALWAYS anchor the implication in the concrete" and gives a "Pour toi" template; a rule at
  the very end of a long prompt loses against an earlier, emphatic one.
- What the rules cannot touch caused most remaining errors: briefs that cut the meaning of
  a figure (business "22–35%"), Metal/MLX-only changes read from unread release notes, and
  junk pages labelled "read in full" — the subject of iteration 3.

## Iteration 3 — strip page chrome, reject explicit teasers · REVERTED (target reached, score in the noise)

**Change** (`src/trendsonar/nodes/fulltext.py` only). A `clean_extracted()` step after trafilatura
removes page chrome — the GitHub session UI ("You signed in with another tab or window…"),
the Nature JavaScript error, Le Monde Informatique's cookie banner, The Decoder's
subscription box — and returns nothing for an explicit teaser ("Continue reading with…",
"Le contenu de cet article sera bientôt disponible", "Réservé aux abonnés"). What remains
goes through the existing "more than the RSS summary" test, so a page that was only chrome
falls back to its summary — for a GitHub release, the summary *is* the release note.
Already-cached texts are cleaned on the next run. 5 new tests (445 passing). Dry check on
every cached text: business 1 page made unread, local-ai 14 (llama.cpp / OpenCode releases),
general-ai 20 (Nature), The Decoder articles kept without their box.

| | business overall | business G/O/R/D/N | local-ai overall | local-ai G/O/R/D/N |
|---|---|---|---|---|
| iteration 3 | 4 | 5 / 4 / 4 / 5 / 5 | 4 | 5 / 6 / 6 / 7 / 7 |

Overall sum 8 (baseline best 10): **reverted** by the rule. Criteria mean 5.4 (baseline
5.3); local-ai's criteria mean 6.2 is the best of all runs.

**Why the score did not move — what the reviewer saw.**
- The target was reached: the local-ai audit no longer mentions GitHub pages labelled "read
  in full" (every previous local-ai audit did). But only 5 articles of the two selections
  changed (business 1, local-ai 4): too small a share of 100 articles to move a 1-to-10 rating
  whose noise is one point.
- The errors that set the overall score were elsewhere: briefs that kept the "summary up
  front" and cut the per-model measurements (DaisyRose's 16.6 GB / 79 tok/s, again), a
  3090/5090 comparison inverted by the 27B on a syntactically tricky sentence, a "trend
  already reported" redeveloped in four paragraphs, Sifted's obfuscated paywall text (not
  covered by this change) and sponsor boxes at the top of business pages.
- This change is a correctness fix more than a score lever: it removes text that is false
  by construction ("read in full" on a login page). It was reverted to follow the protocol;
  it is the strongest candidate to merge on its own merits (it would also fix the 20 Nature
  pages of general-ai that the first audit found).

## After three iterations — what the loop taught

| Run | business | local-ai | sum | criteria mean |
|---|---|---|---|---|
| base 1 | 5 | 5 | 10 | 5.5 |
| base 2 | 4 | 5 | 9 | 5.1 |
| it. 1 brief prompt | 4 | 4 | 8 | 4.6 |
| it. 2 faithful citing | 5 | 4 | 9 | 5.6 |
| it. 3 page chrome | 4 | 4 | 8 | 5.4 |

- **The instrument is coarser than the changes.** Overall scores moved between 4 and 5 in
  every run, baseline included. An atomic change touches a handful of articles or one
  behaviour of the 27B; a single audit per profile cannot tell it from noise. The criteria
  are finer (overreach 3 → 6, neutrality 4 → 7 across runs), but just as noisy. To decide
  on atomic changes, the loop needs either several runs per variant or a finer measure
  (count of high-severity defects, or the specific defect the change targets).
- **The brief is the dominant cause**, on both profiles and in every audit: the 9B's 3 to 6
  sentences under 900 characters keep the opening and lose the measurement, the scope or
  the antecedent. Iteration 1 showed that asking for more kinds of sentences in the same
  budget trades one loss for another. Untried directions: a per-profile priority (local-ai:
  sentences with GB, tok/s, VRAM, quantization; business: sponsor and method), a larger budget
  for high-score articles, splitting multi-topic newsletters and multi-model comparisons.
- **The 27B drops hedges that are in front of it** (iterations 1 and 2): fixing the input
  is not enough, and a rule at the end of a long prompt loses against the profile's
  emphatic "always conclude with the implication". The profile prompts are the next place
  to act on.
- **Recurring defects not yet addressed**: the memory passes only trend titles (the model
  cannot know which articles were already covered), out-of-window articles (a 2022 post in
  local-ai), the business corpus lacks regulatory and PE sources (Loi Résilience/NIS2 missed in
  every business audit), and the filter scores 37/50 business articles 9.0.

## Memory experiment (2026-12-02) — does the "already reported" memory hurt the digest?

**Question (maintainer).** Both audits of the first Claude-backend comparison (Haiku 6/10,
Opus 7/10 on `local-ai`) said the digest memory makes the writer mark whole subjects
"Déjà signalé" ("already reported") and skip what is new in them. Would the digest improve
without it, or with a finer memory?

**Protocol.** Hybrid trend digest (`trend_digest`), every LLM call on Claude Haiku 5.5
(`--llm claude:haiku`), `local-ai`, `run --dry-run --no-collect` on a copy of the same
database: same 192-article history, same counted signal (one rise, "llama.cpp release feature
updates"), same 12 summarised articles, same summaries (cached after the first run). Three
variants of the memory block, selected by a temporary `digest.memory` setting, **two runs
each**, each audited by Opus 5.5 as usual:

- `headings` — the current block: `## ` headings of the last 4 sent digests, with the rule
  "a trend already developed gets one line, only what is new".
- `none` — no memory section at all (the rigor rules stay).
- `citations` — instead of headings, the articles cited by the last 4 sent digests
  (the `href` URLs of their HTML archives) are marked "Already cited on <date>" in the
  article list, with the rule "develop only what such an article adds".

| Variant | Overall | G | O | R | D | N | Words | "Déjà signalé" | Articles cited |
|---|---|---|---|---|---|---|---|---|---|
| headings, run 1 | 6 | 6 | 8 | 5 | 6 | 8 | 887 | 3 | 12 |
| headings, run 2 | 6 | 7 | 8 | 5 | 6 | 8 | 788 | 4 | 11 |
| none, run 1 | 5 | 6 | 5 | 6 | 6 | 7 | 1,374 | 0 | 12 |
| none, run 2 | 6 | 7 | 7 | 5 | 6 | 7 | 1,042 | 0 | 12 |
| citations, run 1 | 6 | 7 | 9 | 4 | 4 | 8 | 528 | 1 | 12 |
| citations, run 2 | 6 | 7 | 5 | 6 | 5 | 8 | 797 | 3 | 7 |

**Result: no variant beats the current memory; kept as it is.** The experiment code
(branch `claude/memory-experiment`) was not merged.

- **Without memory** the digest grows by 40 % and overreach gets worse (8, 8 → 5, 7): the
  writer fills the room with recommendations the sources do not support (one audit: a Bonsai
  recommendation contradicted by its own source). This is the risk the memory was added for
  (security put "the AI agent" at the top five times in a row, 2026-10-07).
- **Marking cited articles** gives no net gain and the widest spread (overreach 9 then 5):
  most of the 12 articles had already been cited by earlier digests, so little material is
  left to develop — the digest gets shorter, not better.
- The facts the first audits said the memory was hiding (Bonsai's Q2_0 format) appear in
  **no** variant: the memory was not what suppressed them.
- Two runs per variant: the run-to-run spread is as large as the spread between variants.
  No difference here is significant.

**What every audit blamed instead, whatever the memory.** Errors born in the per-article
summaries (`digest_summary`, written by the filter model — here Haiku): the MoE expert cache
described the wrong way round in 3 audits out of 6, a pooling condition lost, caveats
dropped. A cached summary is reused by every later run, so one wrong summary repeats in
every digest. And a thin corpus (12 summarised articles behind one signal) caps
representativeness at 4-6 whatever the writer does. The next lever is the fidelity of the
summaries, not the memory.

## Summary v2 (2026-12-03) — faithful per-article summaries for the trend digest

**Change.** The per-article summary (`trend_digest.SUMMARY_PROMPT`) asked for 900-1,200
characters of prose "with the caveats". The six audits of the memory experiment blamed it for
four recurring defects: figures of several models merged into one range, a mechanism
paraphrased ambiguously and then read the wrong way round (the MoE expert cache), caveats the
article never states, and key facts of multi-model articles dropped. v2: 700-1,000 characters
of prose with targeted rules (one figure = one subject, one sentence per tested model,
mechanisms in the article's words, only stated caveats), plus 3-6 passages copied word for
word and kept only if found in the article; a prose figure absent from the article asks the
summary once more, then keeps only the passages; input raised from 12,000 to 24,000
characters; the writer may put quotation marks only around those passages.

**Protocol.** On the cloud (maintainer's choice, 2026-12-03: iterate fast on Haiku, confirm on
the GPU once a good level is reached). Every LLM call on Haiku 5.5, `local-ai`,
`run --dry-run --no-collect` on copies of the same database, same run date, summary cache
emptied in every sandbox so each run writes its own summaries. 2 baseline runs (v1), 4 v2
runs (the last two after the review's fixes: truncated versions and short-year ranges no
longer flagged, both answers' passages kept). One qwen baseline run on the GPU, started
before the switch to the cloud, is given for reference.

| Run | Overall | G | O | R | D | N | Defects the audit traced to the summary stage |
|---|---|---|---|---|---|---|---|
| v1 Haiku 1 | 5 | 6 | 6 | 6 | 5 | 7 | 2 |
| v1 Haiku 2 | 6 | 5 | 8 | 5 | 6 | 8 | 3 |
| v2 Haiku 1 | 6 | 6 | 8 | 6 | 6 | 7 | 2 |
| v2 Haiku 2 | 6 | 6 | 7 | 7 | 7 | 6 | 3 |
| v2 Haiku 3 | 5 | 5 | 8 | 6 | 6 | 6 | 1 |
| v2 Haiku 4 | 6 | 6 | 8 | 6 | 7 | 8 | 2 |
| v1 qwen (GPU, reference) | 6 | 6 | 8 | 6 | 7 | 7 | 3 |

Means: overall 5.5 → 5.75, summary-stage defects 2.5 → 2.0. **Kept**, on its own merits more
than on the score, which stays within noise:

- **The targeted defects are gone.** No merged range in any v2 summary (the two ranges found
  are verbatim passages: "78.2–80.5 tokens per second", one model). The MoE cache is
  described in the article's words and its line is quoted verbatim; the pooling condition is
  kept; no invented caveat was traced by any v2 audit. The figure check never fired (0
  retries in 48 summaries): Haiku did not write a figure absent from the article. It is a
  guard for the local model, untested on it yet.
- **What remains is selection.** Every run, v1 and v2, misses that Bonsai 2.5 runs under
  Ollama in Q2_0 (7.67 GB, 12.7 GB of VRAM, the `:Q2_0` pull trap): the summary of a
  five-model test spends its 1,000 characters on the Japanese prompts and the agent scores,
  not on what the reader of this profile needs (does it run on my machine, in which format).
  Two v2 audits also trace figures attributed to the wrong article by the writer (DaisyRose's
  21.2 GB given to Bonsai), a writer-stage defect.
- Next lever: tell the summariser what the profile's reader looks for (a per-profile summary
  focus: runtimes, formats, VRAM, tok/s for local-ai), so a multi-topic article keeps the
  facts that matter to this reader.

## Summary focus and longer summaries (2026-12-03) — what the summariser keeps

**Question.** Summary v2 left one defect in every run: the summary of a five-model test kept
the Japanese prompts and agent scores and dropped what the local-ai reader needs (Bonsai 2.5
runs under Ollama in Q2_0, a 7.67 GB file, 12.7 GB of VRAM, the `:Q2_0` pull trap). Two
explanations, tested side by side against the four v2 runs of the same day:

- **A — summary focus.** The profile says what its reader looks for (`summary.focus`:
  runtime, formats and file sizes, VRAM, tok/s and context, licence, practical traps), given
  to the summariser as a priority among DETAILS: "first say what the article itself brings
  that is new, whatever its subject, above all when it is unexpected or outside this list".
  The maintainer's concern was that a focus list would drop a fact nobody planned for; the
  wording puts the article's main point first, and the off-focus articles were checked.
- **B — twice the room.** 1,400-2,000 characters of prose instead of 700-1,000, same rules.
  Also the maintainer's question "should the writer get 64K instead of 32K": measured the
  same day on the RTX 3090 Ti, qwen3.8:27b takes 17 GB at 32K (100% GPU, 58 tok/s), 18 GB at
  64K (6% on the CPU, 49 tok/s on a short prompt), 20 GB at 128K (31% on the CPU) — its
  hybrid attention keeps a KV cache on few layers. But the v2 writer prompt is ~32,000
  characters for a 77,880-character budget at 32K: the context is not what limits the
  summaries, their length rule is. B's prompts (~42,000 characters) still fit in 32K.

Same protocol as summary v2 (Haiku 5.5 for every call, `local-ai`, copies of the same
database, same run date, summary cache emptied), 3 runs each. "Five-model summary" = whether
that article's summary names Q2_0 / 7.67 GB / 12.7 GB; "digest" = whether the digest says Q2_0.

| Run | Overall | G | O | R | D | N | Summary-stage defects | High-severity defects | Five-model summary | Digest says Q2_0 |
|---|---|---|---|---|---|---|---|---|---|---|
| v2 1-4 (baseline, mean) | 5.75 | 5.75 | 7.75 | 6.25 | 6.5 | 6.75 | 2, 3, 2, 4 | 3, 2, 1, 2 | 0/4 | 0/4 |
| A focus 1 | 6 | 6 | 8 | 7 | 7 | 8 | 2 | 2 | Q2_0, 7.67 | yes |
| A focus 2 | 6 | 7 | 6 | 5 | 5 | 8 | 2 | 1 | Q2_0, 7.67, 12.7 | yes |
| A focus 3 | 7 | 8 | 9 | 5 | 6 | 9 | 1 | 0 | Q2_0, 7.67, 12.7 | yes |
| B long 1 | 6 | 6 | 7 | 4 | 5 | 8 | 3 | 2 | none | no |
| B long 2 | 5 | 6 | 8 | 4 | 6 | 6 | 3 | 3 | none | no |
| B long 3 | 5 | 6 | 7 | 5 | 6 | 6 | 4 | 2 | none | no |

(The summary-stage counts of the v2 runs are recounted with the same script as A and B, which
also counts diagnoses whose cause names the summary; the summary v2 section above counted
stage `brief` only.)

Means: overall v2 5.75, **A 6.33**, B 5.33; summary-stage defects v2 2.75, **A 1.67**, B 3.33;
high-severity defects v2 2.0, **A 1.0**, B 2.33. Three and four runs: the overall means are
within the noise described above. **A is kept on the targeted check, not on the means**
(the five-model facts in 3/3 A summaries against 0/4 v2 and 0/3 B); B is dropped.

- **The focus fixes the selection, the room does not.** All three A summaries of the
  five-model test name Bonsai's Q2_0 file under Ollama and its size, and all three digests
  say it; no v2 or B summary does. With twice the room, the summariser spends it on more of
  the same headline (more Japanese-prompt detail, more agent scores): what it keeps depends
  on what it is told matters, not on how much it may write. B's audits also blame its longer
  summaries more (3.33), and its representativeness falls (4-5): more text per article did
  not make the writer weigh the corpus better.
- **The main point survives off focus.** The two llama.cpp 1.0 articles (API and versioning
  policy, nothing about VRAM or formats) keep their main point in every A run, and one of them
  states the versioning policy that its v2 summary had left out. One side effect, fixed
  before merging and not re-measured: A summaries wrote what the article does NOT give ("no
  speed, memory or file-size figures"); the focus block now says not to.
- **Remaining defects** are mostly at the writer stage (a warning in an article written as a
  fact, scores and speeds confused) and one summary omission (DaisyRose's lineage). Not
  confirmed on the GPU yet: per the maintainer's plan, qwen comes back once the Haiku
  iterations reach a good level.

## Reader brief (2026-12-03) — non-regression of moving the prompts into the package

**Question.** Decision 22 replaced each profile's `prompts.yaml` by a reader brief
(`reader.yaml`) from which the package builds every prompt, and removed the classic writer.
Does a brief equivalent to the local-ai `prompts.yaml` of the "A focus" runs above give the
same digests? Not an attempt to raise the score: a check that nothing was lost in the move.

Same protocol as above (Haiku 5.5 for every call, `local-ai`, copies of the same sandbox,
`--dry-run --no-collect`, summary cache cleared, judge Opus 5.5). The brief is
`tests/fixtures/reader-local-ai.yaml`, written by hand from the live prompts: same reader,
signals, noise, focus, implication, tone, seven angles and coverage; the `trends` feature
dropped from `profile.yaml` (the trend digest is now the only writer).

| Run | Overall | Grounding | Over-interp. | Repr. | Diversity | Neutrality | Summary-stage defects | High defects | Five-model facts in the summary | In the digest |
|---|---|---|---|---|---|---|---|---|---|---|
| A focus 1 | 6 | 6 | 8 | 7 | 7 | 8 | 2 | 2 | Q2_0, 7.67, Ollama | Q2_0, Ollama |
| A focus 2 | 6 | 7 | 6 | 5 | 5 | 8 | 2 | 1 | Q2_0, 7.67, 12.7, Ollama | Q2_0, Ollama |
| A focus 3 | 7 | 8 | 9 | 5 | 6 | 9 | 1 | 0 | Q2_0, 7.67, 12.7, Ollama | Q2_0, Ollama |
| brief 1 | 6 | 7 | 5 | 4 | 5 | 7 | 2 | 1 | Q2_0, 7.67, 12.7, Ollama | Ollama |
| brief 2 | 6 | 6 | 8 | 6 | 6 | 6 | 3 | 1 | Q2_0, 7.67, 12.7, Ollama | Q2_0, Ollama |
| brief 3 | 7 | 7 | 8 | 6 | 6 | 8 | 1 | 1 | Q2_0, 7.67, 12.7, Ollama | Ollama |

Means: overall **6.33 both**; summary-stage defects A 1.67, brief 2.0; high-severity defects
A 1.0, brief 1.0. Every brief run summarised the same 12 articles with no figure foreign to
the article, and all three summaries of the five-model test keep the four facts the focus
asks for (A: 2 of 3 complete). **No regression: kept.**

- The digests mention the Q2_0 file under Ollama in 1 brief run out of 3 against 3 of 3 for
  A — the summaries carry it every time, so the loss is at the writer stage. Three runs are
  within the run-to-run noise described above; to watch in the next measurements, not acted
  on.
- The audits' remaining defects are the same kind as A's: a warning or a measurement
  re-labelled by the writer ("unverified scores"), DaisyRose's lineage dropped by one summary.

## Letter and dossier (2026-12-03) — a newsletter for a new reader

**Change.** The writer answers with a publishable letter (fact → context → why it is a
trend → why it matters, for a new reader, no meta talk) and a dossier under it (claims →
articles, confidence, set aside); see design decision 26. The goal is readability, which no
audit criterion measures: the check here is that the audit does not drop.

**Protocol.** Production model (`qwen3.8:27b`) on the GPU, `run --dry-run --no-collect` on
copies of the local-ai and general-ai databases (same run date, summaries cached from the
real run of the same day), audited by Opus 5.5. Baseline: the real runs of the same day,
old format. Run 2 adds the faithfulness rule (keep the caveat that limits a fact, the exact
status — draft, adopted —, the strongest counter-view in the corpus).

| Run | local-ai | G | O | R | D | N | general-ai | G | O | R | D | N |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| old format (real run) | 5 | | | | | | 5 | | | | | |
| letter, run 1 | 4 | 5 | 5 | 5 | 5 | 4 | 4 | 5 | 4 | 6 | 5 | 4 |
| letter + faithfulness, run 2 | 5 | 6 | 6 | 6 | 6 | 7 | 4 | 4 | 5 | 4 | 6 | 6 |

**Reading.** Within the run-to-run noise of a single audit; kept for readability. Every
letter followed the new form: no "already reported", no source counts, a fact of the week
on local-ai (its only signal had 2 sources), a "Behind this letter" dossier with claims,
confidence and what was set aside. The audits' defects are about the local model's
reasoning, not the form: a draft Japanese law written as "already law" and dropped
counter-views (run 1, fixed in the prompt for run 2), then an invented causal link, a
licence clause read too broadly, a file size taken for VRAM (run 2). Run 1's audits also
blamed reservations "removed" that were in the dossier, which the judge does not see yet
(lot 3).

## Background documents (2026-12-03) — context from pages found by search

**Change.** The context step (design decision 27): background pages found by SearXNG for the
letter's subjects, read in full and noted, cited for context, never counted as trend sources.
Then the fact of the week chosen by the program (the most covered theme outside the signals)
so that the letter and its background are about the same subject.

**Protocol.** As above: `qwen3.8:27b`, dry-runs on copies of the two databases, Opus 5.5 audit.

| Run | local-ai | Background | Letter subject | general-ai | Background |
|---|---|---|---|---|---|
| context, writer chooses the weak-week subject | 5 | 3 docs, unused | llama.cpp 1.1.0 | 4 | 9 docs, 1 cited |
| + background labelled by subject, best-rated article as fact of the week | 4 | 3 docs, unused | Nemotron Bolt (best score) | 4 | 9 docs, cited for NIST's standards |
| + weak week read from the count, fact = most covered theme | 4 | 3 docs, 1 cited | Inkling 2 Mini and Nemotron (5-6 outlets) | — | — |

**Reading.** No audit change (4-5 throughout, the noise of one audit). What changed is what
the maintainer asked for: general-ai's post-quantum section opens on "to place it: NIST
finalised three post-quantum standards after eight years" from two background pages, and
local-ai now writes about the subject the period actually covered, compared with the reader's
own model. The audits keep blaming the local model's reasoning (a measurement taken out of
its context, a vendor's 32 GB recommendation dropped, two figures merged) and **summaries
without prose** ([1], [10], [11]: verbatim passages only, so figures without model names) —
the next lever is the summary stage, not the letter's form.

## Audit reads the dossier, clarity criterion, two summary-stage fixes (2026-12-03)

**Changes.** The judge receives the dossier and a sixth criterion, clarity for a new reader,
outside `overall` (design decision 28). Then two causes the audits had observed on every run:
a second unknown figure now drops only the sentences holding it (`keep_checked_sentences`)
instead of the whole prose, and an exponent after a number survives extraction (`2^10400`).

| Run | local-ai overall | clarity | general-ai overall | clarity |
|---|---|---|---|---|
| audit with dossier + clarity | 4 | 7 | 4 | 6 |
| + sentence-level figure drop (3 passages-only summaries rewritten) | 4 | 6 | — | — |

**Reading.** Clarity 6-7: the judge finds the letters fluent and the four-step movement
respected; it asks for acronyms explained at first use (CNSA 2.0, ONCD, behind-the-meter) and
complains when a paragraph stacks five figures. The summaries without prose are gone
("0 reduced to verbatim passages"), but the overall rating does not move: what the audits
blame now is the local writer's reasoning — a measurement attributed to the wrong outlet, a
ratio it derived itself, a vendor's 32 GB recommendation dropped, "fits in 24 GB" asserted
without a measurement on such a card. Next candidates: keep hardware, backend and
quantisation inside the same verified passage as each measurement; forbid derived ratios in
the letter (they are not in any article, and the figure check cannot see them).
