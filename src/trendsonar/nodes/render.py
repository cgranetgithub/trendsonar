"""
The render node (v2): the email body and the full step report, rendered from the state
just before `send` (trendsonar/report.py, in the digest language — trendsonar/chrome.py).

Why a node and not a step inside `send`: `send` must stay a delivery step that cannot fail
on presentation, and the dry-run archive needs the same HTML. The run log shown in both
documents therefore stops before `send`; `main.py` prints the full log at the end of the
run (CLAUDE.md, resilience contract).

A rendering failure must not cost the email: the fallback is a minimal page with the
digest as text, the run log and the error.
"""

import html
import time

from trendsonar import report
from trendsonar.chrome import chrome, language_code


def make_render_node(profile: dict):
    """Builds the render node for a profile."""
    display_name = profile.get("display_name") or profile.get("name") or ""

    def render(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        writer = state.get("writer_model") or ""
        try:
            t = chrome(profile)
            # the language code for dates ("5 décembre 2026"), read by report._header
            shown = {**state, "lang": language_code(profile)}
            email_html = report.render_email(shown, t, display_name, writer)
            report_html = report.render_report(shown, t, display_name, writer)
        except Exception as e:
            errors.append(f"render: {e}")
            body = "\n".join(f"<pre>{html.escape(str(x))}</pre>" for x in (
                state.get("digest_md") or "", "\n".join(errors),
                "\n".join(f"{r.get('node')}: {r.get('summary')}" for r in run_log)))
            email_html = (f"<!DOCTYPE html><html><body><h2>{html.escape(display_name)}</h2>"
                          f"<p>The email could not be rendered: {html.escape(str(e))}</p>"
                          f"{body}</body></html>")
            report_html = ""
        run_log.append({"node": "render", "icon": "🖨️",
                        "summary": f"email {len(email_html) / 1024:.0f} KB · report "
                                   f"{len(report_html) / 1024:.0f} KB",
                        "duration_s": time.monotonic() - t0})
        return {"email_html": email_html, "report_html": report_html, "errors": errors,
                "run_log": run_log}

    return render
