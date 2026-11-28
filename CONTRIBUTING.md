# Contributing to trendsonar

Thank you for considering a contribution. trendsonar is a small project with a strong opinion
about what a watch digest should be; this page explains how to work on it and which rules a
change must respect to be accepted.

## Setting up

The project is managed with [uv](https://docs.astral.sh/uv/) and needs Python 3.12 or later.

```bash
git clone <your fork>
cd trendsonar
uv sync --extra test --extra audit   # runtime deps + pytest + the optional audit SDK
```

Running the pipeline itself needs a local [Ollama](https://ollama.com) with the models named in
`settings.yaml`; the test suite does not.

## Tests and lint

```bash
uv run pytest                                  # a few seconds, fully offline
uvx ruff@0.14.0 check src tests --select F     # undefined names, unused imports: bugs, not style
```

The suite is **offline by design**: `tests/conftest.py` cuts the network for the whole run, so
a test that tries to open a connection fails with an explicit message instead of hanging. HTTP
is simulated with `httpx.MockTransport`, LLM calls with fakes. The same fixture points the XDG
folders at a sandbox, so a test can never write into your real configuration or data.

Both commands run in CI on every pull request (Python 3.12 and 3.13) and must pass.

## The doctrine, in a few lines

trendsonar looks for **underlying trends, not news**. It does not try to miss nothing; a short
digest that says one solid thing is better than a rich one that embroiders, and a digest that
says "nothing salient this week" is a good digest. An isolated article is not a trend, two
posts from the same outlet are not two sources, and a section is removed rather than filled
weakly.

The checks that guard this (grounding, figures, accounts, regulatory) follow one rule: **a
check must be finer than what it checks**. A box that contradicts a correct digest destroys
trust in both; when in doubt, a check stays silent.

`CLAUDE.md` holds the full doctrine and the history behind each design decision. Read the
section of the area you are changing before you change it: many "obvious improvements" were
already tried and measured.

## Rules a change must respect

- **Only open-weight models running locally through Ollama.** Closed cloud/API models are
  never a valid option, as a default, a fallback or a recommendation. The single exception is
  the optional `audit` node, which has a frontier model reread the digest: it is off by
  default, absent from the graph when disabled, can neither edit nor block the digest, and its
  findings are never fed back into the synthesis automatically.
- **The resilience contract.** Each node wraps its body in a `try/except`: a failure degrades
  the run (an entry in `state["errors"]` and a line in `state["run_log"]`), it never kills it.
  Nothing is marked "seen" anywhere except in `send`, and only **after a successful
  delivery**: an Ollama or SMTP failure may cost a run, never articles. A degraded digest is
  still delivered, with the run log explaining why.
- **Checks are deterministic, without an LLM.** Grounding, figures, accounts and regulatory
  are pure Python. They flag; they never rewrite or censor the model's text.
- **Never test a profile name in code.** Behaviour specific to some profiles is declared in
  `profile.yaml > features` (see `FEATURES` in `src/trendsonar/config.py`); add a feature
  rather than an `if profile == "…"`.
- **A test for every parser, regex and rare path.** Parsing and regexes break silently, without
  the digest looking abnormal; alert paths that never run in normal operation break unnoticed
  (an alert email once crashed on a `NameError` for a month). Network and LLM are simulated.
- **English everywhere** — code, comments, docstrings, logs, email chrome, commit messages —
  except the digest text, whose language is set by `digest.language`. Strings matched against
  articles (trend vocabulary, month names, trigger words, search queries) are data and keep
  their French entries alongside English.
- **No personal data in the repository**: no real configuration, addresses or credentials.
  `/config/` and `/data/` are git-ignored; credentials live in the configuration folder's
  `.env`.

## Pull requests

- Keep a pull request to one coherent change. Commit messages follow the repository's format:
  `feat(node): …`, `fix(scope): …`, `docs: …`, `chore(deps): …`.
- Update the documentation the change affects (`README.md`, `docs/`, `CLAUDE.md`).
- The description says **what was verified and how** (commands run, a dry-run of a profile,
  numbers measured) and **what was not verified**. A change to a prompt or a check should say
  on what material its effect was observed.
- Pull requests are squash-merged once CI is green.

## Working with Claude Code (optional)

The `.claude/` folder versions the working method used to develop this project with Claude
Code: a `/feature` skill (study, questions, an approved plan, implementation, independent
review), `implementer` and `reviewer` agents, and a hook that refuses to open a pull request
when tests or lint fail. It is entirely optional: contributions written any other way follow
the same rules above.

## Reporting a vulnerability

Please do not open a public issue; see [SECURITY.md](SECURITY.md).

## Code of conduct

Participation in this project is governed by the [Code of Conduct](CODE_OF_CONDUCT.md).
