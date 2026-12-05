"""
PLACEHOLDER — the analyse node of v2 lot 1 is written by another batch (analysis.py and the
real node). This pass-through keeps the graph `collect → clean → analyse → …` buildable in
the meantime; it is replaced at integration.
"""

import time


def make_analyse_node(profile: dict):
    """Pass-through node: changes nothing, adds one run-log line."""

    def analyse(state: dict) -> dict:
        t0 = time.monotonic()
        return {"run_log": list(state.get("run_log", [])) + [{
            "node": "analyse", "icon": "⏭️", "summary": "analyse: not implemented yet",
            "duration_s": time.monotonic() - t0}]}

    return analyse
