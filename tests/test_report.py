"""
The v2 report and email (trendsonar/report.py): pure renderers over the run state. Every key
of the state may be missing; every text from an article is escaped; non-http URLs are never
linked; the email's newsletter respects its size budget. No network, no model.
"""

from trendsonar.chrome import CHROME_EN, CHROME_FR
from trendsonar.report import (render_email, render_report, render_tallies, section_analysis,
                               section_audit, section_clean, section_collect, section_digest,
                               section_newsletter, section_run_log, section_similar, tallies)


def _art(i, **kw):
    """A week article, already analysed."""
    a = {"id": f"a{i}", "title": f"Title {i}", "url": f"https://site{i}.example/p{i}",
         "source": f"site{i}", "published": f"2026-12-0{i}", "length": 2000 + i,
         "summary": f"Summary number {i}.", "themes": [f"theme{i}"], "kind": "news",
         "theses": [{"text": f"Thesis {i}", "quote": f"Quote {i}", "quote_ok": i % 2 == 1}]}
    a.update(kw)
    return a


def _state():
    """A hand-built state that fills every section implemented in lot 1 and 2."""
    week = [_art(1), _art(2), _art(3, summary="")]
    return {
        "profile": "local-ai", "run_date": "2026-12-05",
        "window": {"start": "2026-11-28", "end": "2026-12-05"},
        "collected": [{"id": "a1", "url": "https://site1.example/p1", "title": "Title 1",
                       "source": "site1", "published": "2026-12-01"},
                      {"id": "a2", "url": "https://site2.example/p2", "title": "Title 2",
                       "source": "site2", "published": "2026-12-02"}],
        "collect_report": {
            "sources": [{"name": "site1", "url": "https://site1.example/feed", "entries": 10,
                         "in_window": 4, "error": ""},
                        {"name": "site2", "url": "https://site2.example/feed", "entries": 0,
                         "in_window": 0, "error": "HTTP 404"}],
            "search": {"enabled": True, "queries": ["q"], "error": "",
                       "results": [{"title": "S1", "url": "https://s.example/1",
                                    "site": "s.example", "date": "2026-12-01", "kept": True,
                                    "reason": ""},
                                   {"title": "S2", "url": "https://s.example/2",
                                    "site": "s.example", "date": "2026-12-01", "kept": False,
                                    "reason": "press release"}]}},
        "clean_report": [
            {"id": "a1", "url": "https://site1.example/p1", "title": "Title 1", "source": "site1",
             "published": "2026-12-01", "status": "ok", "length": 3000, "cached": True},
            {"id": "a4", "url": "https://x.example/4", "title": "Short one", "source": "x",
             "published": "2026-12-02", "status": "short", "length": 400},
            {"id": "a5", "url": "https://x.example/5", "title": "Dup", "source": "x",
             "published": "2026-12-02", "status": "duplicate", "duplicate_of": "a1"},
            {"id": "a6", "url": "https://x.example/6", "title": "Down", "source": "x",
             "published": "2026-12-03", "status": "failed"},
            {"id": "a7", "url": "https://x.example/7", "title": "Paid", "source": "x",
             "published": "2026-12-03", "status": "paywall"}],
        "week": week,
        "analysis_report": {"new": 2, "cached": 1, "failed": [{"id": "a9", "title": "t",
                                                               "error": "bad json"}]},
        "similar": {
            "theses": [{"article_id": "a1", "idx": 0, "text": "Thesis 1", "candidates": [
                {"article_id": "a2", "idx": 0, "text": "Older thesis", "cosine": 0.8123,
                 "verdict": "same_claim", "source": "site2", "published": "2026-10-01",
                 "url": "https://site2.example/p2", "title": "Old title"},
                {"article_id": "a3", "idx": 0, "text": "Other", "cosine": 0.71,
                 "verdict": "unrelated", "source": "site3", "published": "2026-10-02",
                 "url": "https://site3.example/p3", "title": "Unrelated title"}]},
                       {"article_id": "a2", "idx": 0, "text": "No candidate", "candidates": []}],
            "subjects": [{"theses": [("a1", 0)], "articles": ["a1", "a2"], "sites": 3,
                          "first": "2026-10-01", "last": "2026-12-01", "has_older": True,
                          "trend": True, "reason": "3 sites"},
                         {"theses": [("a2", 0)], "articles": ["a2"], "sites": 1,
                          "first": "2026-12-02", "last": "2026-12-02", "has_older": False,
                          "trend": False, "reason": "one site"}],
            "trends": [{"sites": 3}]},
        "digest_md": "## A thesis\n\nIt grew [1].",
        "figures": [{"excerpt": "costs 40 dollars", "figures": ["40"], "cited": [1]}],
        "run_log": [{"node": "collect", "icon": "📡", "summary": "ok", "duration_s": 1.2}],
        "errors": ["something odd"],
    }


# ── empty and partial states ────────────────────────────────────────────────────────────
def test_empty_state_renders():
    for state in ({}, {"profile": "p"}):
        report = render_report(state)
        email = render_email(state)
        assert report.startswith("<!DOCTYPE html>") and report.endswith("</html>")
        assert email.startswith("<!DOCTYPE html>") and email.endswith("</html>")
    assert render_tallies({}) == ""


def test_sections_absent_without_data():
    for fn in (section_collect, section_clean, section_newsletter, section_analysis,
               section_similar, section_digest, section_audit, section_run_log):
        assert fn({}) == ""
        assert fn({"week": [], "similar": {}, "figures": [], "audit": {}}) == ""
    # the report of an empty state has no numbered heading at all
    assert "<h2" not in render_report({})


def test_sections_present_with_data():
    s = _state()
    assert "1. Collect" in section_collect(s)
    assert "2. Clean" in section_clean(s)
    assert "3. The newsletter" in section_newsletter(s)
    assert "4. Analysis" in section_analysis(s)
    assert "5. Similarities and subjects" in section_similar(s)
    assert "6. The digest" in section_digest(s)
    assert "8. Run log" in section_run_log(s)
    audit_state = {"audit": {"overall": 6, "verdict": "ok", "criteria": {}}}
    assert "7. Audit" in section_audit(audit_state) or section_audit(audit_state) == ""
    report = render_report(s)
    for n in range(1, 7):
        assert f">{n}. " in report
    assert "local-ai" in report.lower() or "Local Ai" in report
    assert "2026-11-28 → 2026-12-05" in report


def test_partial_state_missing_similar_keeps_the_rest():
    s = _state()
    del s["similar"]
    report = render_report(s)
    assert "5. Similarities" not in report and "3. The newsletter" in report


# ── collect ─────────────────────────────────────────────────────────────────────────────
def test_collect_section_content():
    html = section_collect(_state())
    assert 'href="https://site1.example/feed"' in html
    assert "HTTP 404" in html and "#c0392b" in html           # error in red
    assert "press release" in html                             # rejection reason
    assert html.index("kept") < html.index("rejected")
    assert 'href="https://site2.example/p2"' in html          # articles by source


# ── clean ───────────────────────────────────────────────────────────────────────────────
def test_clean_groups_order_and_counts():
    html = section_clean(_state())
    order = [html.index(label) for label in
             ("Complete", "Too short", "Paywall", "Duplicates", "Failed (retried")]
    assert order == sorted(order)
    assert "Complete <span" in html and "(1)" in html
    assert "3,000 characters" in html and "cached" in html
    # the duplicate links to the article it duplicates
    assert "duplicate of" in html and 'href="https://site1.example/p1">a1</a>' in html.replace(
        " style='color:#0f3460;text-decoration:none;border-bottom:1px solid #0f346040'", "")
    assert "Empty" not in html                                 # no empty group shown


# ── newsletter, analysis, similar ───────────────────────────────────────────────────────
def test_newsletter_order_and_not_analysed():
    html = section_newsletter(_state())
    assert html.index("Title 3") < html.index("Title 2") < html.index("Title 1")
    assert "Summary number 1." in html
    assert "not analysed" in html                              # article 3 has no summary


def test_analysis_quote_marks():
    html = section_analysis(_state())
    assert "theme1" in html and "Thesis 1" in html and "Quote 1" in html
    assert "✓" in html and "✗" in html                         # quote 1 ok, quote 2 not


def test_similar_candidates_and_subjects():
    html = section_similar(_state())
    assert "0.81" in html and "same claim" in html and "unrelated" in html
    assert "No candidate" not in html.split("Subjects")[0]     # no table for a thesis alone
    assert "3 site(s)" in html and "2026-10-01 – 2026-12-01" in html
    assert "not a trend" in html and "one site" in html
    assert "#eaf6ee" in html                                   # the trend is highlighted


def test_digest_and_figures():
    html = section_digest(_state())
    assert "<h2" in html and "It grew" in html and "costs 40 dollars" in html


def test_run_log_errors_without_log():
    assert "something odd" in section_run_log({"errors": ["something odd"]})
    assert "something odd" in section_run_log(_state())


# ── escaping and links ──────────────────────────────────────────────────────────────────
def test_escaping_and_non_http_urls():
    evil = _art(1, title="<script>alert(1)</script>", summary="<img onerror=x>",
                url='https://e.example/"onmouseover="x', source="<b>s</b>",
                themes=["<i>t</i>"],
                theses=[{"text": "<u>x</u>", "quote": "<script>q</script>", "quote_ok": True}])
    js = _art(2, url="javascript:alert(1)", title="Bad link")
    s = {"profile": "p", "week": [evil, js], "collected": [evil, js],
         "clean_report": [{"id": "z", "url": "ftp://x/y", "title": "FTP", "status": "ok",
                           "source": "s", "published": "2026-12-01"}]}
    for doc in (render_report(s), render_email(s)):
        assert "<script>" not in doc and "<img onerror" not in doc
        assert "&lt;script&gt;" in doc
        assert 'href="javascript' not in doc
        assert '"onmouseover="x' not in doc          # the quote of the URL is escaped
    assert "Bad link" in render_report(s) and "href=\"ftp" not in render_report(s)
    assert 'href="https://e.example/&quot;onmouseover=&quot;x"' in render_report(s)


# ── tallies ─────────────────────────────────────────────────────────────────────────────
def test_tallies_numbers():
    n = tallies(_state())
    assert n["collected"] == 2 and n["sources_total"] == 2
    assert n["sources_ok"] == 1 and n["sources_failed"] == 1
    assert n["search_kept"] == 1 and n["search_rejected"] == 1
    assert n["clean"]["ok"] == 1 and n["clean"]["short"] == 1 and n["clean"]["failed"] == 1
    assert n["clean"]["duplicate"] == 1 and n["clean"]["paywall"] == 1
    assert n["week_ok"] == 3 and n["summaries"] == 2
    assert n["analysed_new"] == 2 and n["analysed_cached"] == 1 and n["analysed_failed"] == 1
    assert n["theses"] == 2 and n["candidates"] == 2 and n["links"] == 1
    assert n["subjects"] == 2 and n["trends"] == 1


def test_tallies_of_empty_state_are_zero():
    n = tallies({})
    assert n["collected"] == 0 and n["links"] == 0 and n["trends"] == 0
    assert not (n["has_collect"] or n["has_clean"] or n["has_analysis"] or n["has_similar"])


def test_render_tallies_lines():
    html = render_tallies(_state())
    assert "1. Collect — 2 articles from 2 sources (1 failed) · search 1 kept / 1 rejected" in html
    assert "2. Clean — 1 complete · 1 too short · 1 paywall · 1 duplicate(s) · 1 failed" in html
    assert "3. Newsletter — 2 summaries (2 new)" in html
    assert "4. Similarities — 2 theses · 1 link(s) · 2 recurring subject(s) · 1 trend(s)" in html


# ── email ───────────────────────────────────────────────────────────────────────────────
def test_email_structure():
    email = render_email(_state(), writer_model="qwen-x", display_name="Local AI")
    assert email.index("It grew") < email.index("Step by step") < email.index(
        "The newsletter of the week")
    assert "The full report of every step is attached." in email
    assert "costs 40 dollars" in email
    assert "written by qwen-x" in email and "Local AI" in email
    # the report-only sections are not in the email body
    assert ">2. Clean</h2>" not in email and "4. Analysis" not in email


def test_email_without_model_has_plain_footer():
    assert "written by" not in render_email(_state())


def test_newsletter_budget_cuts_to_titles():
    week = [_art(i, summary="S" * 500) for i in range(1, 6)]
    state = {"profile": "p", "week": week}
    full = render_email(state)
    assert "attached report" not in full and full.count("S" * 500) == 5
    tiny = render_email(state, newsletter_budget=1)
    # no summary at all, every title still there as a link, with the pointer line
    assert "S" * 500 not in tiny
    for i in range(1, 6):
        assert f'>Title {i}</a>' in tiny
    assert "5 more article(s), titles only" in tiny
    # a middle budget keeps the first (most recent) entries only
    mid = render_email(state, newsletter_budget=len(full) - 1200)
    assert 0 < mid.count("S" * 500) < 5 and "more article(s)" in mid


# ── French ──────────────────────────────────────────────────────────────────────────────
def test_french_catalog_used():
    s = _state()
    report = render_report(s, CHROME_FR)
    assert "Étape par étape" in report and "1. Collecte" in report
    assert "Fenêtre : 2026-11-28 → 2026-12-05" in report
    assert "Doublons" in report and "Step by step" not in report
    email = render_email(s, CHROME_FR)
    assert "est en pièce jointe" in email or "en pièce jointe" in email


def test_report_keys_in_both_catalogs():
    import re
    en = {k for k in CHROME_EN if k.startswith("rp_")}
    fr = {k for k in CHROME_FR if k.startswith("rp_")}
    assert en == fr and en
    for k in en:
        assert (sorted(re.findall(r"\{(\w+)\}", CHROME_EN[k]))
                == sorted(re.findall(r"\{(\w+)\}", CHROME_FR[k]))), k


def test_similar_section_counts_unrelated_candidates_and_lists_subject_articles():
    """Unrelated candidates are counted, not listed; each subject names its articles."""
    from trendsonar.report import section_similar
    cand = lambda aid, verdict, cos: {"article_id": aid, "idx": 0, "text": f"cand {aid}",
                                      "cosine": cos, "verdict": verdict, "source": f"s-{aid}",
                                      "published": "2026-10-01", "url": f"https://x/{aid}",
                                      "title": f"T {aid}"}
    state = {"similar": {
        "theses": [
            {"article_id": "w", "idx": 0, "text": "linked thesis", "source": "s-w",
             "published": "2026-12-02", "url": "https://x/w", "title": "T w",
             "candidates": [cand("a", "same_claim", 0.8), cand("b", "unrelated", 0.7),
                            cand("c", "unrelated", 0.65)]},
            {"article_id": "w", "idx": 1, "text": "lonely thesis", "source": "s-w",
             "published": "2026-12-02", "url": "https://x/w", "title": "T w",
             "candidates": [cand("d", "unrelated", 0.66)]},
            {"article_id": "w", "idx": 2, "text": "no candidate thesis", "source": "s-w",
             "published": "2026-12-02", "url": "https://x/w", "title": "T w",
             "candidates": []}],
        "subjects": [{"theses": [("w", 0)], "articles": ["w", "a"], "sites": 2,
                      "first": "2026-10-01", "last": "2026-12-02", "trend": False,
                      "reason": "only 2 sites"}]}}
    html = section_similar(state)
    assert "cand a" in html and "cand b" not in html and "cand d" not in html
    assert "+ 2 other candidate(s) judged unrelated" in html
    assert "1 candidate(s), all judged unrelated (best cosine 0.66)" in html
    assert "no earlier thesis above the cosine threshold" in html
    assert 'href="https://x/a"' in html or "href='https://x/a'" in html


def test_the_email_lists_the_cited_sources_and_dates_the_header_in_the_digest_language():
    from trendsonar.chrome import CHROME_FR
    from trendsonar.report import render_email
    state = {"profile": "p", "run_date": "2026-12-05", "lang": "fr",
             "digest_md": "## Titre\n\nUn fait [1].",
             "corpus": [{"title": "Un <article>", "url": "https://x/a", "source": "site-a",
                         "published": "2026-12-01"}]}
    html = render_email(state, CHROME_FR)
    assert "5 décembre 2026" in html
    assert "[1]</span>" in html and "Un &lt;article&gt;" in html and "https://x/a" in html


def test_the_email_body_shows_the_run_problems():
    from trendsonar.report import render_email
    html = render_email({"profile": "p", "run_date": "2026-12-05", "digest_md": "x",
                         "errors": ["similar: <judge> down"]})
    assert "Problems during this run (1)" in html and "similar: &lt;judge&gt; down" in html
    assert "Problems during this run" not in render_email({"profile": "p", "digest_md": "x"})


def test_a_large_week_keeps_the_email_under_gmail_clipping():
    from trendsonar.report import EMAIL_MAX_BYTES, render_email
    week = [{"id": str(i), "title": f"A long enough title number {i} " * 3,
             "url": f"https://x/{i}", "source": "site", "published": "2026-12-01",
             "summary": "A summary sentence that takes some room. " * 8} for i in range(400)]
    html = render_email({"profile": "p", "run_date": "2026-12-05", "digest_md": "x",
                         "week": week})
    assert len(html.encode()) < EMAIL_MAX_BYTES + 5_000


def test_the_report_shows_what_was_not_analysed_and_retries():
    from trendsonar.report import section_analysis, section_clean
    html = section_analysis({"week": [], "analysis_report": {
        "failed": [{"id": "a", "title": "T <1>", "error": "bad JSON"}],
        "stopped": "login expired", "skipped": 4}})
    assert "Not analysed (1)" in html and "T &lt;1&gt;" in html
    assert "Analyses stopped (login expired): 4 article(s)" in html
    clean = section_clean({"clean_report": [{"id": "x", "url": "https://x", "title": "X",
                                             "source": "s", "published": "2026-11-20",
                                             "status": "ok", "length": 2000,
                                             "cached": False, "retry": True}]})
    assert "earlier failure, tried again" in clean
