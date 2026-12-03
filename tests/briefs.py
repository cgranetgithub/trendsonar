"""Reader briefs shared by the tests (reader.yaml, trendsonar/reader.py)."""

from pathlib import Path

import yaml

# The smallest valid brief: every required key, nothing optional
READER = {
    "reader": "a test reader who decides what to try next",
    "domain": "local AI",
    "signals": ["new open-weight model with measurements"],
    "noise": ["cloud-only products"],
    "focus": "runtime, VRAM, speed",
    "implication": "does it change what I run?",
}

# The local-ai brief written from the maintainer's hand-written prompts.yaml of 2026-12-03
# (the regression reference of the reader-brief change, docs/score-experiments.md)
LOCAL_AI = yaml.safe_load(
    (Path(__file__).resolve().parent / "fixtures" / "reader-local-ai.yaml").read_text())
