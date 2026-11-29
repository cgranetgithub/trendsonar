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
  baseline sum (10) **and** the mean of the five criteria over both profiles does not drop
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
