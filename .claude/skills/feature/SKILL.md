---
name: feature
description: trendsonar working method for any feature or non-trivial change — study, questions to the maintainer, plan in batches, execution (subagents if the batches are independent), independent review, integration of main, auto-merge PR. Use it as soon as a request touches more than an obvious local fix.
---

# /feature — from request to merged PR

This repo merges without human review: the PR goes to auto-merge as soon as the CI is green. The
only moment the maintainer approves is **the plan, at step 3**. Everything after it must be
rigorous enough to do without them.

**Proportionality.** One-line fix, typo, version bump: skip steps 2 and 3, keep 5 to 8. When in
doubt, use the full method.

**Language.** Everything written in the repo is English (code, comments, docs, prompts, commit
messages, PR bodies) — see the Language section of `CLAUDE.md`. Talk to the user in their language.

## 1. Study — nothing is written

`git fetch origin main` and start from a branch that contains `origin/main`. Read the relevant
sections of `CLAUDE.md`, the code involved, its tests, the history (`git log -- <file>`): this repo
documents its incidents, and a rule that looks arbitrary almost always has a dated origin.
Check that the request is compatible with the doctrine and the model rule (local by default;
cloud only through the audit node and the opt-in Claude backend); if it is not, say so before
anything else.

## 2. Ask — in this session, never in a subagent

Subagents cannot ask the maintainer anything: every ambiguity must be resolved here. Ask
(question tool) only the questions whose answer changes what you will do, with your recommendation first. For
the rest, make an assumption and write it down. Several rounds if needed; stop when you can
write the done criterion without hesitating.

## 3. Plan — the last point of human approval

Split into batches. For each batch: goal, files touched, tests to write, done criterion,
dependencies. Also state what will be updated in `CLAUDE.md` (the repo records architecture,
measurements and incidents there) and what cannot be verified here (in the cloud there is no
Ollama: no `trendsonar run` possible, not even `--dry-run`).

Choose the execution mode and justify it:
- **Sequential (default).** The batches touch coupled files (a node, its prompt, its tests), or
  there is a single substantial batch. Parallelizing would cost more in coordination than it
  brings.
- **Parallel.** At least two substantial batches on **disjoint** files, with no dependency.

Present the plan and wait for the maintainer's explicit go-ahead.

## 4. Execute

**Sequential**: execute batch by batch yourself, or delegate each batch to the `implementer`
agent without isolation, one after the other. One commit per batch.

**Parallel**: one `implementer` agent per batch, launched in the same message, **each with
`isolation: "worktree"`** — never two agents in the same working directory (shared git index:
concurrent `index.lock`, commits that carry another agent's files, tests on a mixed state). Each
agent's prompt contains everything it needs: goal, allowed files, tests, done criterion,
assumptions from step 2. It does not have this conversation.

Integrating parallel batches, in plan order: get each worktree's branch (from the agent's report,
otherwise `git worktree list`), then `git merge --no-edit <branch>` or `git cherry-pick` onto the
session branch. A conflict between batches that were supposed to be disjoint signals a planning
error: understand it before resolving it. Then remove the worktrees.

Read every agent report with suspicion: a deviation from the plan or an unsettled question is
dealt with here, not by looking away.

## 5. Verify

```bash
uv run --extra test --extra audit pytest -q
uvx ruff@0.14.0 check src tests --select F
uv run python -c "import trendsonar.main"
```

If the pipeline is touched and Ollama is reachable (the reference machine), a
`trendsonar run --profile <p> --dry-run`. Otherwise, record it as not verified.

## 6. Independent review

Launch the `reviewer` agent with the range `origin/main...HEAD` and the functional goal in two
sentences — **not** your detailed plan or your justifications: a reviewer who has read the
reasoning validates it. Handle every blocking or "to fix" finding: fix it, or write why it is
wrong. If the fixes are substantial, run a new review on the new diff.

## 7. Integrate main

```bash
git fetch origin main
git merge --no-edit origin/main
```

**Merge, not rebase**: the merge is a squash, the branch history disappears, and merging avoids
any force-push. Conflict → resolve, then redo step 5. Push: `git push -u origin <branch>`.

## 8. PR

The `.claude/hooks/pre-pr-gate.sh` hook refuses the creation if main is not integrated, if the
branch is not pushed or if tests/ruff fail. Do not bypass it: fix.

PR body (it is the repo's only trace of review):
- **Goal** and decisions made with the maintainer at step 2;
- **Changes** per batch;
- **Verified**: what and how (commands, results);
- **Not verified**: what and why (e.g. no Ollama in the cloud);
- **Review**: the reviewer's findings and how they were handled.

Then enable squash auto-merge. Ask the maintainer whether they want the session to watch the PR.
Red CI → fix on the branch. PR "behind main" (if the "up to date before merging" setting is
active, auto-merge waits) → update the branch (`update_pull_request_branch` or step 7), the CI
restarts.
