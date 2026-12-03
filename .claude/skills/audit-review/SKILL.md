---
name: audit-review
description: Reread the recorded digest audits (the Claude Opus 5.5 counter-reviews stored in digest_audits), find the defects that come back across audits or profiles, trace each one to the prompt rule or code check responsible, and propose fixes through /feature. Run it when the maintainer asks to review the audits (typically once a month), never automatically.
---

# /audit-review — from recorded audits to prompt fixes

The `audit` node has every digest reread by a frontier model, which rates five trust criteria (plus clarity for a new reader, kept out of `overall`) and
lists contested passages and missed topics (`src/trendsonar/nodes/audit.py`, table `digest_audits`).
One audit is one reviewer's opinion on one week. This skill looks for what **comes back**,
because only a recurring defect is worth changing a prompt for — the same doctrine as the
digests themselves: no trend from a single article, no fix from a single audit.

**What this skill never does:** feed the audits back into the synthesis prompt
automatically. The audit is framed as a cloud *reviewer* precisely because it only *challenges* the
digest; letting its output steer the next digest would make the cloud
model a co-author. Fixes are written by hand, reviewed, and go through a PR.

Talk to the user in their language; everything written in the repo is English (see `CLAUDE.md`,
Language).

## 1. Read the audits

```bash
uv run trendsonar audit-report --last 12              # overview: scores, trends, cost
uv run trendsonar audit-report --last 12 --details    # verdicts, contested, missed
uv run trendsonar audit-report --last 12 --json       # full data, justifications included
```

Fewer than 4 audits for a profile: say so and stop for that profile — there is no series
to read yet. Open the archived digests the contested passages come from
(`data/reports/{profile}/{run_date}.md`) to see each passage in context; the corpus behind a
digest is not archived, so judge from the digest text and the reviewer's justification.

## 2. Find what recurs

Group the findings into **defects**, not into sentences. A defect is recurring when it
appears in **at least two audits**, of the same profile on different weeks or of different
profiles. For each recurring defect, write down:

- the criterion it hurts (grounding, overreach, representativeness, diversity, neutrality);
- every occurrence: profile, date, the quoted passage or missed topic;
- whether the reviewer could be wrong. Read the reviewer critically: it is itself a language
  model. A passage it calls ungrounded may cite an article it saw only as a summary (the
  corpus labels unread articles); a "missed topic" may be news, which the doctrine
  deliberately leaves out. Discard what the doctrine already answers.

Single occurrences go in a short "seen once" list, with no proposal.

## 3. Trace each defect to its cause

Before proposing anything, find **why** the pipeline produced it. Read the relevant section
of `CLAUDE.md` first — most rules have a dated incident behind them.

| Symptom | Where to look |
|---|---|
| Trend on too few sources, generalization | the synthesis prompt (`SYNTHESIS` in `src/trendsonar/reader.py`), the counted signals (`src/trendsonar/trends.py`), `_continuity_block` in `src/trendsonar/nodes/synthesize.py`, `src/trendsonar/nodes/grounding.py` (did the check flag it? if not, why?) |
| Figure or fact not in the cited article | `check_figures` in grounding, the article summaries (`SUMMARY_PROMPT` and the figure check in `src/trendsonar/nodes/trend_digest.py`), the rigor rules of `_continuity_block` |
| Corpus not representative, topics missed | the profile's `sources.yaml` and `search_queries`, the reader brief (`reader.yaml`: signals, noise, threshold) and how `reader.py` turns it into filter criteria, the article choice of `select_articles` in `trend_digest.py` |
| One source dominates | `select_articles` in `trend_digest.py` (one per outlet before any second), the feeds' `max_articles_per_source` |
| Biased or sensational angle | the reader brief's `tone`, the doctrine and forbidden moves of `SYNTHESIS` in `reader.py` |

A defect the deterministic checks could have caught is worth more than a prompt rule: a
check counts, a prompt asks. Prefer a check when one is possible, and remember the grounding
principle — the check must be finer than what it checks, or it destroys trust in both.

## 4. Report to the maintainer, then fix through /feature

Present, in this order:

1. the score series per profile and the trend, in two or three lines;
2. each recurring defect: occurrences, cause found, proposed fix (prompt wording, check,
   source), and what would show it worked in the next audits;
3. the "seen once" list and the findings you discarded, with why.

Ask the maintainer which fixes to make. Each accepted fix follows `/feature` from step 3 (the
plan they approve): a prompt change gets a `--dry-run` of the profile and a before/after reading of
the digest in the PR body. Record in `CLAUDE.md` any rule added because of an audit, with the
dates of the audits that showed the defect — the same way the repo records its incidents.
