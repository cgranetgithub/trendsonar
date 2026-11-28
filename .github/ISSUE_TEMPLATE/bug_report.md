---
name: Bug report
about: Something does not work as documented
title: ""
labels: bug
assignees: ""
---

<!--
Security problem? Do not open a public issue: use the repository's private
vulnerability reporting (Security tab > Report a vulnerability), see SECURITY.md.

Before posting logs, remove anything private: email addresses, credentials, private
feed URLs, company names from an accounts list.
-->

## What happened

<!-- What you did, what you expected, what you got instead. -->

## How to reproduce

<!-- Command run (e.g. `trendsonar run --profile local-ai --dry-run`), profile and settings
involved, and a minimal feed or URL if the problem depends on content. -->

## Environment

- trendsonar version or commit (`git rev-parse --short HEAD` in the checkout):
- Install method (`uv tool install --editable`, `uv run` from a checkout, other):
- OS and version:
- GPU and VRAM (or CPU only):
- Ollama version (`ollama --version`):
- Models configured (`model_filter`, `model_synthesize`) and installed (`ollama list`):
- Delivery method (`smtp` or `file`), search and audit enabled or not:

## `trendsonar check` output

```
paste here
```

## Run log excerpt

<!-- The run log printed at the end of the run, or the relevant lines of
`journalctl --user -u trendsonar@<profile>.service`. -->

```
paste here
```
