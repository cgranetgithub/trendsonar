#!/usr/bin/env bash
# Gate before opening a PR (PreToolUse hook). Exit 2 = call refused, stderr sent back to Claude.
# The repo has no human review: what is not checked here is checked by nobody before the CI.
# The checks are those of .github/workflows/ci.yml, plus the integration of main.
set -uo pipefail

# python3 rather than jq: jq is not installed by default on Ubuntu.
read -r tool cmd < <(python3 -c '
import json, sys
d = json.load(sys.stdin)
cmd = str(d.get("tool_input", {}).get("command", "")).replace("\n", " ; ")
print(d.get("tool_name", ""), " ".join(cmd.split()))
')
if [[ "$tool" == "Bash" ]]; then
  # In command position only: an "echo" or a commit message that quotes the command must
  # not trigger the gate.
  re='(^|[;&|(])[[:space:]]*gh[[:space:]]+pr[[:space:]]+create([[:space:]]|$)'
  [[ "$cmd" =~ $re ]] || exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}" || { echo "pre-pr-gate: project directory not found" >&2; exit 2; }

fail() { echo "PR refused by .claude/hooks/pre-pr-gate.sh: $*" >&2; exit 2; }

[[ -z "$(git status --porcelain --untracked-files=no)" ]] \
  || fail "uncommitted changes."

git fetch -q origin main || fail "git fetch origin main failed, cannot check that main is integrated."
git merge-base --is-ancestor origin/main HEAD \
  || fail "the branch does not contain origin/main. Run: git merge --no-edit origin/main, retest, push."

upstream=$(git rev-parse -q --verify '@{u}' 2>/dev/null) \
  || fail "branch without upstream. Run: git push -u origin $(git branch --show-current)."
[[ "$upstream" == "$(git rev-parse HEAD)" ]] \
  || fail "HEAD differs from the remote branch: push before opening the PR."

out=$(uv run --extra test --extra audit pytest -q 2>&1) \
  || fail "tests failing:
$(tail -n 30 <<<"$out")"

out=$(uvx ruff@0.14.0 check src tests --select F 2>&1) \
  || fail "ruff (F rules) failing:
$(tail -n 30 <<<"$out")"

exit 0
