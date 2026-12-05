"""
The check node (v2): every figure of the digest must be found in the full text of the
article it cites — `grounding.check_figures`, unchanged since 2026-10-15, deterministic,
no model.

What v2 no longer checks here: the trend vocabulary (« tendance », « convergence »…)
against the number of cited sources. In v1 the writer decided what a trend was and the
check counted its citations afterwards; in v2 the similarity step decides it by counting
sites before the writer is called, and the writer only develops those subjects.

Contract: it flags, it never edits the digest; a failure degrades with an error and the
digest still goes out (CLAUDE.md, resilience contract).
"""

import time

from trendsonar.nodes.grounding import check_figures


def make_check_node(profile: dict):
    """Builds the figures check node (the profile is not needed; kept for symmetry)."""

    def check(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        digest_md = state.get("digest_md") or ""
        corpus = state.get("corpus") or []
        if not corpus:
            # No trend this week (one line, nothing cited) or the writing failed
            run_log.append({"node": "check", "icon": "⏭️",
                            "summary": "nothing cited · no figure to check",
                            "duration_s": time.monotonic() - t0})
            return {"figures": [], "checks_coverage": {"figures_checked": 0},
                    "run_log": run_log}
        try:
            figures, n_checked = check_figures(digest_md, corpus,
                                               state.get("prompt_context", ""))
        except Exception as e:
            errors.append(f"check: figures check failed — {e}")
            run_log.append({"node": "check", "icon": "❌",
                            "summary": f"figures check failed ({e})",
                            "duration_s": time.monotonic() - t0})
            return {"figures": [], "checks_coverage": {"figures_checked": 0},
                    "errors": errors, "run_log": run_log}
        summary = (f"{n_checked} figure-bearing passage(s) checked, "
                   + (f"{len(figures)} with a figure not found in the cited article"
                      if figures else "all found"))
        run_log.append({"node": "check", "icon": "⚠️" if figures else "🔎",
                        "summary": summary, "duration_s": time.monotonic() - t0})
        return {"figures": figures, "checks_coverage": {"figures_checked": n_checked},
                "run_log": run_log}

    return check
