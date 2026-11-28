## Goal

<!-- The problem this pull request solves, in one or two sentences. -->

## Changes

<!-- What changed, file or area by area. -->

## Verified

<!-- What you checked and how: commands run and their result, a dry-run of a profile,
numbers measured. -->

```
uv run pytest
uvx ruff@0.14.0 check src tests --select F
```

## Not verified

<!-- What you could not or did not check, and why. "Nothing" is rarely true. -->

## Checklist

- [ ] Tests added or updated for every parser, regex or rare path touched
- [ ] `uv run pytest` passes (offline)
- [ ] `uvx ruff@0.14.0 check src tests --select F` is clean
- [ ] Documentation updated (`README.md`, `docs/`, `CLAUDE.md`) where the change affects it
- [ ] No cloud model outside the optional audit node; nothing marked seen outside `send`
