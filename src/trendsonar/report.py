"""
The v2 report and the email body (docs/v2-plan.md, "Report and email").

Two pure renderers over the run state, no network, no database, no model:

- `render_report(state, t)` — the FULL HTML document, attached to the email and archived: the
  per-step tallies, then one numbered section per step (collect, clean, newsletter, analysis,
  similarities, digest, audit, run log). Its purpose is that a human can check every step:
  what was collected, kept and why, with dates, lengths and clickable links.
- `render_email(state, t, ...)` — the email body: header, digest, figures box, audit summary,
  tallies and, last, the newsletter within a size budget.

Rules shared by every renderer here:
- Every key of the state may be missing or empty: a section whose data is absent returns ""
  (steps not built yet simply do not show), nothing raises on a half-filled state.
- All styles inline (Gmail strips <style>). Every text coming from an article or a model is
  HTML-escaped; a URL becomes a link only when it is http(s), and is escaped too.
- Labels come from the chrome catalog `t` (English by default, keys prefixed `rp_`), numbers
  are formatted by the caller and passed as plain `{placeholders}` (trendsonar/chrome.py).
"""

import html

from trendsonar.chrome import CHROME_EN, display_date, html_text
from trendsonar.nodes.audit import _render_audit, _render_audit_report
from trendsonar.nodes.grounding import render_figures
from trendsonar.nodes.synthesize import _md_to_html, _render_run_log

# ── palette and inline styles (same family as the existing email) ───────────────────────
NAVY, RED, GREEN, GREY = "#16213e", "#c0392b", "#1e8449", "#888"
WRAP = ("font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',Roboto,sans-serif;"
        "max-width:760px;margin:30px auto;padding:0 20px;color:#1a1a2e;line-height:1.55;"
        "background:#fafafa;")
H2 = (f"color:{NAVY};border-left:3px solid #e94560;padding-left:12px;margin:36px 0 12px;"
      "font-size:1.15em;")
H3 = f"color:{NAVY};font-size:0.95em;margin:20px 0 6px;"
TABLE = "border-collapse:collapse;width:100%;margin:8px 0;font-size:0.82em;"
TH = ("background:#2a2a4e;color:#ddd;padding:5px 8px;text-align:left;"
      "border:1px solid #3a3a5e;font-weight:normal;")
TD = "padding:5px 8px;border:1px solid #e8e8f0;vertical-align:top;color:#444;"
SMALL = f"color:{GREY};font-size:0.82em;"
TAG = ("display:inline-block;background:#eceef6;color:#44456a;border-radius:3px;"
       "padding:1px 6px;margin:0 4px 2px 0;font-size:0.78em;")

# Statuses of the clean step, in the order the report shows them (ok first)
CLEAN_STATUSES = ["ok", "short", "paywall", "duplicate", "empty", "blocked", "failed", "refused"]

# Verdicts of the similarity judge that make a link ("unrelated" never does)
LINK_VERDICTS = ("same_claim", "same_object", "contrary")


# ═══════════════════════════════════════════════════════════════════════════════
# Small helpers
# ═══════════════════════════════════════════════════════════════════════════════
def _esc(value) -> str:
    """Escape any value for an HTML text node or attribute (quotes included)."""
    return html.escape("" if value is None else str(value), quote=True)


def _link(url, label) -> str:
    """
    `label` (plain text, escaped here) linked to `url` when that is an http(s) URL; the bare
    escaped label otherwise. A `javascript:` or `data:` URL from a feed must never become a link.
    """
    url = str(url or "").strip()
    text = _esc(label)
    if url.lower().startswith(("http://", "https://")):
        return (f"<a href=\"{_esc(url)}\" style='color:#0f3460;text-decoration:none;"
                f"border-bottom:1px solid #0f346040'>{text}</a>")
    return text


def _day(value) -> str:
    """The date part of an ISO date or datetime ('' when unknown)."""
    return str(value or "")[:10]


def _title_of(row: dict) -> str:
    """A linked title, falling back on the URL when the article has no title."""
    return _link(row.get("url"), row.get("title") or row.get("url") or "—")


def _th(label: str, extra: str = "") -> str:
    return f"<th style='{TH}{extra}'>{label}</th>"


def _td(content: str, extra: str = "") -> str:
    return f"<td style='{TD}{extra}'>{content}</td>"


def _heading(t: dict, key: str) -> str:
    return f"<h2 style='{H2}'>{html_text(t, key)}</h2>"


def _short_error(value) -> str:
    return _esc(str(value)[:300])


# ═══════════════════════════════════════════════════════════════════════════════
# Tallies
# ═══════════════════════════════════════════════════════════════════════════════
def tallies(state: dict) -> dict:
    """
    The numbers of each step, from the state alone. Keys:
    collected, sources_total, sources_ok, sources_failed, search_kept, search_rejected,
    clean (status -> count), week_ok, summaries, analysed_new, analysed_cached,
    analysed_failed, theses, candidates, links, subjects, trends; plus `has_*` flags saying
    which steps have data, so a renderer can leave out a step that did not run instead of
    printing zeros. A missing piece of state counts as zero.
    """
    collect = state.get("collect_report") or {}
    sources = collect.get("sources") or []
    results = (collect.get("search") or {}).get("results") or []
    clean = state.get("clean_report") or []
    week = state.get("week") or []
    analysis = state.get("analysis_report") or {}
    similar = state.get("similar") or {}
    sim_theses = similar.get("theses") or []

    counts = {s: 0 for s in CLEAN_STATUSES}
    for row in clean:
        status = row.get("status") or ""
        counts[status] = counts.get(status, 0) + 1

    # theses: those of the similarity step when it ran, else those stored on the week articles
    theses = len(sim_theses) if sim_theses else sum(len(a.get("theses") or []) for a in week)
    candidates = sum(len(th.get("candidates") or []) for th in sim_theses)
    links = sum(1 for th in sim_theses for c in th.get("candidates") or []
                if c.get("verdict") in LINK_VERDICTS)
    return {
        "collected": len(state.get("collected") or []) or len(clean),
        "sources_total": len(sources),
        "sources_failed": sum(1 for s in sources if s.get("error")),
        "sources_ok": sum(1 for s in sources if not s.get("error")),
        "search_kept": sum(1 for r in results if r.get("kept")),
        "search_rejected": sum(1 for r in results if not r.get("kept")),
        "clean": counts,
        "week_ok": len(week),
        "summaries": sum(1 for a in week if a.get("summary")),
        "analysed_new": int(analysis.get("new") or 0),
        "analysed_cached": int(analysis.get("cached") or 0),
        "analysed_failed": len(analysis.get("failed") or []),
        "theses": theses,
        "candidates": candidates,
        "links": links,
        "subjects": len(similar.get("subjects") or []),
        "trends": len(similar.get("trends") or []),
        "has_collect": bool(sources or results or state.get("collected")),
        "has_clean": bool(clean),
        "has_analysis": bool(week or analysis),
        "has_similar": bool(sim_theses or similar.get("subjects")),
    }


def render_tallies(state: dict, t: dict | None = None) -> str:
    """
    A compact block, one line per step that has data ("1. Collect — 136 articles from 18
    sources (2 failed) · search 14 kept / 23 rejected"). "" when no step has data.
    """
    t = t or CHROME_EN
    n = tallies(state)
    lines = []

    if n["has_collect"]:
        failed = (html_text(t, "rp_t_failed", n=n["sources_failed"])
                  if n["sources_failed"] else "")
        search = (html_text(t, "rp_t_search", kept=n["search_kept"], rejected=n["search_rejected"])
                  if n["search_kept"] or n["search_rejected"] else "")
        lines.append(html_text(t, "rp_t_collect", articles=n["collected"],
                               sources=n["sources_total"], failed=failed, search=search))

    if n["has_clean"]:
        parts = [html_text(t, f"rp_c_{s}", n=n["clean"][s])
                 for s in CLEAN_STATUSES if n["clean"].get(s)]
        lines.append(html_text(t, "rp_t_clean", parts=" · ".join(parts)))

    if n["has_analysis"]:
        failed = (html_text(t, "rp_t_analysis_failed", n=n["analysed_failed"])
                  if n["analysed_failed"] else "")
        lines.append(html_text(t, "rp_t_newsletter", summaries=n["summaries"],
                               new=n["analysed_new"], failed=failed))

    if n["has_similar"]:
        lines.append(html_text(t, "rp_t_similar", theses=n["theses"], links=n["links"],
                               subjects=n["subjects"], trends=n["trends"]))

    if not lines:
        return ""
    items = "".join(f"<div style='margin:3px 0'>{line}</div>" for line in lines)
    return (f"<div style='margin:20px 0;padding:12px 16px;background:#f0f1f8;border-radius:6px;"
            f"font-size:0.9em;color:#333'>"
            f"<div style='font-weight:600;color:{NAVY};margin-bottom:6px'>"
            f"{html_text(t, 'rp_tallies_title')}</div>{items}</div>")


# ═══════════════════════════════════════════════════════════════════════════════
# Sections of the report
# ═══════════════════════════════════════════════════════════════════════════════
def section_collect(state: dict, t: dict | None = None) -> str:
    """
    1. Collect: the sources table (name linked to the feed, entries, in window, kept, error in
    red), the search results (kept or rejected with the reason), then every collected article
    grouped by source (date, linked title). "" without collect data.
    """
    t = t or CHROME_EN
    report = state.get("collect_report") or {}
    sources = report.get("sources") or []
    search = report.get("search") or {}
    results = search.get("results") or []
    collected = state.get("collected") or []
    if not (sources or results or collected or search.get("error")):
        return ""
    out = [_heading(t, "rp_h_collect")]

    if sources:
        # "kept" per source = collected articles of that source (they are all in the window)
        kept: dict = {}
        for a in collected:
            kept[a.get("source")] = kept.get(a.get("source"), 0) + 1
        num = "text-align:right;"
        head = "".join([_th(html_text(t, "rp_col_source")),
                        _th(html_text(t, "rp_col_entries"), num),
                        _th(html_text(t, "rp_col_window"), num),
                        _th(html_text(t, "rp_col_kept"), num),
                        _th(html_text(t, "rp_col_error"))])
        rows = []
        for s in sources:
            err = (f"<span style='color:{RED}'>{_short_error(s['error'])}</span>"
                   if s.get("error") else "")
            rows.append("<tr>"
                        + _td(_link(s.get("url"), s.get("name") or s.get("url") or "—")
                              + (f" <span style='{SMALL}'>"
                                 f"{html_text(t, 'rp_since', date=s['since'])}</span>"
                                 if s.get("since") else ""))
                        + _td(_esc(s.get("entries", "")), num)
                        + _td(_esc(s.get("in_window", "")), num)
                        + _td(_esc(kept.get(s.get("name"), 0)), num)
                        + _td(err) + "</tr>")
        out.append(f"<table style='{TABLE}'><thead><tr>{head}</tr></thead>"
                   f"<tbody>{''.join(rows)}</tbody></table>")

    if results or search.get("error"):
        out.append(f"<h3 style='{H3}'>{html_text(t, 'rp_search_title')}</h3>")
        if search.get("error"):
            out.append(f"<p style='color:{RED};font-size:0.85em'>"
                       f"{_short_error(search['error'])}</p>")
        rows = []
        for r in results:
            verdict = (f"<span style='color:{GREEN}'>{html_text(t, 'rp_kept')}</span>"
                       if r.get("kept") else
                       f"<span style='color:{GREY}'>{html_text(t, 'rp_rejected')}</span>")
            reason = (f" <span style='{SMALL}'>— {_esc(r.get('reason'))}</span>"
                      if r.get("reason") else "")
            rows.append("<tr>" + _td(_esc(_day(r.get("date"))), "white-space:nowrap;")
                        + _td(_esc(r.get("site")))
                        + _td(_link(r.get("url"), r.get("title") or r.get("url") or "—"))
                        + _td(verdict + reason) + "</tr>")
        if rows:
            out.append(f"<table style='{TABLE}'><tbody>{''.join(rows)}</tbody></table>")

    # every collected article, grouped by source, most recent first inside a source
    if collected:
        out.append(f"<h3 style='{H3}'>{html_text(t, 'rp_articles_by_source')}</h3>")
        groups: dict = {}
        for a in collected:
            groups.setdefault(a.get("source") or "—", []).append(a)
        for name in sorted(groups, key=lambda s: str(s).lower()):
            rows = "".join(
                f"<div style='margin:2px 0;font-size:0.85em'><span style='{SMALL}'>"
                f"{_esc(_day(a.get('published')))}</span> {_title_of(a)}</div>"
                for a in sorted(groups[name], key=lambda a: str(a.get("published") or ""),
                                reverse=True))
            out.append(f"<div style='margin:10px 0 4px;font-weight:600;font-size:0.88em'>"
                       f"{_esc(name)} <span style='{SMALL}'>({len(groups[name])})</span>"
                       f"</div>{rows}")
    return "".join(out)


def section_clean(state: dict, t: dict | None = None) -> str:
    """
    2. Clean: the collected articles grouped by status (ok first, then short, paywall,
    duplicate, empty, blocked, failed, refused), the count in each group header. Each row:
    date, site, linked title, length in characters, a "cached" marker; a duplicate links to
    the article it duplicates when that URL is known. "" without clean data.
    """
    t = t or CHROME_EN
    rows_in = state.get("clean_report") or []
    if not rows_in:
        return ""
    # id -> url, to link a duplicate to its original (the week first, then the clean rows)
    urls = {r.get("id"): r.get("url") for r in (state.get("week") or [])}
    urls.update({r.get("id"): r.get("url") for r in rows_in})

    by_status: dict = {}
    for r in rows_in:
        by_status.setdefault(r.get("status") or "", []).append(r)
    # known statuses in the documented order, then any unexpected one
    order = [s for s in CLEAN_STATUSES if s in by_status]
    order += [s for s in by_status if s not in CLEAN_STATUSES]

    out = [_heading(t, "rp_h_clean")]
    for status in order:
        group = by_status[status]
        label = html_text(t, f"rp_g_{status}") if status in CLEAN_STATUSES else _esc(status)
        out.append(f"<h3 style='{H3}'>{label} <span style='{SMALL}'>({len(group)})</span></h3>")
        body = []
        for r in sorted(group, key=lambda r: str(r.get("published") or ""), reverse=True):
            extras = []
            if r.get("length"):
                extras.append(html_text(t, "rp_chars", n=f"{int(r['length']):,}"))
            if r.get("cached"):
                extras.append(html_text(t, "rp_cached"))
            if r.get("retry"):
                extras.append(html_text(t, "rp_retry"))
            if status == "duplicate" and r.get("duplicate_of"):
                orig = urls.get(r["duplicate_of"])
                extras.append(html_text(t, "rp_duplicate_of") + " "
                              + (_link(orig, r["duplicate_of"]) if orig
                                 else _esc(r["duplicate_of"])))
            body.append(
                "<tr>" + _td(_esc(_day(r.get("published"))), "white-space:nowrap;")
                + _td(_esc(r.get("source")))
                + _td(_title_of(r))
                + _td(f"<span style='{SMALL}'>{' · '.join(extras)}</span>")
                + "</tr>")
        out.append(f"<table style='{TABLE}'><tbody>{''.join(body)}</tbody></table>")
    return "".join(out)


def _newsletter_entry(a: dict, t: dict) -> str:
    """One newsletter entry: linked title, site and date, summary (or "not analysed")."""
    summary = (f"<div style='font-size:0.9em;color:#333'>{_esc(a['summary'])}</div>"
               if a.get("summary") else
               f"<div style='font-size:0.85em;color:{GREY}'>{html_text(t, 'rp_not_analysed')}</div>")
    return (f"<div style='margin:14px 0'><div style='font-weight:600'>{_title_of(a)}</div>"
            f"<div style='{SMALL}'>{_esc(a.get('source'))} · {_esc(_day(a.get('published')))}</div>"
            f"{summary}</div>")


def _week_recent_first(state: dict) -> list:
    return sorted(state.get("week") or [], key=lambda a: str(a.get("published") or ""),
                  reverse=True)


def section_newsletter(state: dict, t: dict | None = None) -> str:
    """3. The newsletter: the week's articles, most recent first, each with its summary."""
    t = t or CHROME_EN
    week = _week_recent_first(state)
    if not week:
        return ""
    return _heading(t, "rp_h_newsletter") + "".join(_newsletter_entry(a, t) for a in week)


def section_analysis(state: dict, t: dict | None = None) -> str:
    """
    4. Analysis, per analysed article: linked title, kind, themes as small tags, then each
    thesis with its quote (green check when the quote was found in the text, grey cross
    otherwise). Articles without any analysis are left out. "" when none was analysed.
    """
    t = t or CHROME_EN
    analysed = [a for a in _week_recent_first(state)
                if a.get("theses") or a.get("themes") or a.get("kind")]
    report = state.get("analysis_report") or {}
    failed = report.get("failed") or []
    if not analysed and not failed and not report.get("stopped"):
        return ""
    out = [_heading(t, "rp_h_analysis")]
    # What was NOT analysed first: retried on the next runs, invisible to the trend step
    if report.get("stopped"):
        out.append(f"<p style='color:{RED}'>"
                   + html_text(t, "rp_analysis_stopped", n=report.get("skipped") or 0,
                               reason=str(report["stopped"])[:200]) + "</p>")
    if failed:
        items = "".join(f"<li style='font-size:0.88em'>{_esc(f.get('title') or f.get('id'))}"
                        f" <span style='{SMALL}'>{_esc(str(f.get('error') or '')[:200])}"
                        f"</span></li>" for f in failed)
        out.append(f"<h3 style='{H3}'>{html_text(t, 'rp_analysis_failed', n=len(failed))}"
                   f"</h3><ul>{items}</ul>")
    for a in analysed:
        kind = (f" <span style='{SMALL}'>· {html_text(t, 'rp_kind')}{html_text(t, 'colon')} "
                f"{_esc(a['kind'])}</span>" if a.get("kind") else "")
        tags = "".join(f"<span style='{TAG}'>{_esc(x)}</span>" for x in a.get("themes") or [])
        theses = []
        for th in a.get("theses") or []:
            mark = (f"<span style='color:{GREEN}'>✓</span>" if th.get("quote_ok")
                    else "<span style='color:#aaa'>✗</span>")
            quote = (f"<div style='{SMALL}margin-left:18px;font-style:italic'>"
                     f"{mark} « {_esc(th.get('quote'))} »</div>" if th.get("quote") else "")
            theses.append(f"<li style='margin:6px 0;font-size:0.88em'>{_esc(th.get('text'))}"
                          f"{quote}</li>")
        out.append(f"<div style='margin:16px 0'><div style='font-weight:600'>{_title_of(a)}{kind}</div>"
                   f"<div style='margin:4px 0'>{tags}</div>"
                   f"<ul style='margin:4px 0;padding-left:20px'>{''.join(theses)}</ul></div>")
    return "".join(out)


def section_similar(state: dict, t: dict | None = None) -> str:
    """
    5. Similarities and subjects, in the order a reader checks them:
    - the subjects first (trends highlighted), each with its articles in date order (site,
      date, linked title) so that every counted site can be opened;
    - then each week thesis that has at least one link: a table of its linked candidates
      (cosine with two decimals, verdict, site, date, linked title, candidate thesis) and a
      line counting the candidates judged unrelated;
    - then the theses with no link, one line each (candidates all unrelated, or none above
      the cosine threshold).
    Unrelated candidates are counted, not listed: listing them made this section 1.1 MB of
    a 1.6 MB report on the first real run (2026-12-05). "" without similarity data.
    """
    t = t or CHROME_EN
    sim = state.get("similar") or {}
    all_theses = sim.get("theses") or []
    subjects = sim.get("subjects") or []
    if not (any(th.get("candidates") for th in all_theses) or subjects):
        return ""
    out = [_heading(t, "rp_h_similar")]

    # article id -> (site, date, title, url), from the week theses and their candidates
    meta: dict = {}
    for th in all_theses:
        meta.setdefault(th.get("article_id"), th)
        for c in th.get("candidates") or []:
            meta.setdefault(c.get("article_id"), c)

    if subjects:
        out.append(f"<h3 style='{H3}'>{html_text(t, 'rp_subjects_title')}</h3>")
        # (article id, thesis index) -> text, to name each subject by its week theses
        texts = {(th.get("article_id"), th.get("idx")): th.get("text") for th in all_theses}
        ordered = sorted(subjects, key=lambda s: (not s.get("trend"), -(s.get("sites") or 0)))
        for s in ordered:
            trend = bool(s.get("trend"))
            names = "<br>".join(_esc(texts.get(tuple(k), "")) for k in s.get("theses") or [])
            dates = f"{_esc(_day(s.get('first')))} – {_esc(_day(s.get('last')))}"
            verdict = (f"<strong style='color:{GREEN}'>{html_text(t, 'rp_trend_yes')}</strong>"
                       if trend else
                       f"<span style='color:{GREY}'>{html_text(t, 'rp_trend_no')}</span>")
            reason = f" — {_esc(s.get('reason'))}" if s.get("reason") else ""
            bg = ("background:#eaf6ee;border-left:4px solid #1e8449;" if trend
                  else "background:#fff;border-left:4px solid #ddd;")
            arts = sorted((meta[a] for a in s.get("articles") or [] if a in meta),
                          key=lambda m: m.get("published") or "")
            lines = "".join(
                f"<div style='margin:2px 0 2px 10px'>{_esc(_day(m.get('published')))} · "
                f"{_esc(m.get('source'))} · {_link(m.get('url'), m.get('title') or m.get('url') or '—')}"
                f"</div>" for m in arts)
            out.append(f"<div style='{bg}padding:8px 12px;margin:8px 0;font-size:0.88em'>"
                       f"<div style='font-weight:600'>{names}</div>"
                       f"<div style='{SMALL}'>"
                       f"{html_text(t, 'rp_sites', n=_esc(s.get('sites', 0)))}"
                       f" · {dates} · {verdict}{reason}</div>{lines}</div>")

    linked, unlinked = [], []
    for th in all_theses:
        cands = th.get("candidates") or []
        (linked if any(c.get("verdict") in LINK_VERDICTS for c in cands) else unlinked).append(th)

    if linked:
        out.append(f"<h3 style='{H3}'>{html_text(t, 'rp_links_title')}</h3>")
        head = "".join(_th(html_text(t, k)) for k in
                       ("rp_col_cosine", "rp_col_verdict", "rp_col_site", "rp_col_date",
                        "rp_col_title", "rp_col_thesis"))
    for th in linked:
        rows = []
        n_unrelated = 0
        for c in th["candidates"]:
            verdict = c.get("verdict") or ""
            if verdict not in LINK_VERDICTS:
                n_unrelated += 1
                continue
            cos = c.get("cosine")
            rows.append("<tr>"
                        + _td(f"{cos:.2f}" if isinstance(cos, (int, float)) else "",
                              "white-space:nowrap;")
                        + _td(f"<span style='color:{NAVY}'>"
                              f"{html_text(t, f'rp_v_{verdict}')}</span>")
                        + _td(_esc(c.get("source")))
                        + _td(_esc(_day(c.get("published"))), "white-space:nowrap;")
                        + _td(_link(c.get("url"), c.get("title") or c.get("url") or "—"))
                        + _td(_esc(c.get("text"))) + "</tr>")
        more = (f"<div style='{SMALL}margin:2px 0 0'>"
                f"{html_text(t, 'rp_unrelated_more', n=n_unrelated)}</div>"
                if n_unrelated else "")
        out.append(f"<div style='margin:18px 0 2px;font-weight:600;font-size:0.9em'>"
                   f"{_esc(th.get('text'))} <span style='{SMALL}font-weight:400'>"
                   f"{_esc(th.get('source'))} · {_esc(_day(th.get('published')))}</span></div>"
                   f"<table style='{TABLE}'><thead><tr>{head}</tr></thead>"
                   f"<tbody>{''.join(rows)}</tbody></table>{more}")

    if unlinked:
        out.append(f"<h3 style='{H3}'>{html_text(t, 'rp_no_link_title')}</h3>")
        for th in unlinked:
            cands = th.get("candidates") or []
            if cands:
                best = max((c.get("cosine") or 0) for c in cands)
                note = html_text(t, "rp_all_unrelated", n=len(cands), cos=f"{best:.2f}")
            else:
                note = html_text(t, "rp_no_candidate")
            out.append(f"<div style='margin:3px 0;font-size:0.85em'>{_esc(th.get('text'))} "
                       f"<span style='{SMALL}'>{_esc(th.get('source'))} · {note}</span></div>")
    return "".join(out)


def render_errors(errors: list, t: dict | None = None) -> str:
    """
    The run's problems, in the email body: a degraded run must explain itself where it is
    read, not only in the attachment (CLAUDE.md, resilience contract). Escaped; "" when
    the run had none.
    """
    if not errors:
        return ""
    t = t or CHROME_EN
    items = "".join(f"<li style='margin:2px 0'>{_esc(e)}</li>" for e in errors)
    return (f"<div style='background:#fdecea;border-left:4px solid #c0392b;padding:10px 14px;"
            f"margin:18px 0;font-size:0.85em'><div style='font-weight:600;color:#c0392b'>"
            f"{html_text(t, 'rp_errors_title', n=len(errors))}</div>"
            f"<ul style='margin:6px 0 0;padding-left:18px'>{items}</ul></div>")


def render_sources(corpus: list, t: dict | None = None) -> str:
    """
    The numbered list of the articles the digest may cite: [N] linked title — site · date.
    The writer cites [1], [2]…; without this list the citations lead nowhere. Titles, sites
    and URLs come from feeds and search results: escaped, links only for http(s) URLs.
    "" without a corpus (no-trend week).
    """
    if not corpus:
        return ""
    t = t or CHROME_EN
    items = "".join(
        f"<li style='padding:3px 0;font-size:0.85em;color:#444'>"
        f"<span style='color:#999;min-width:28px;display:inline-block;font-family:monospace'>"
        f"[{i}]</span> {_link(a.get('url'), a.get('title') or a.get('url') or '—')} "
        f"<span style='{SMALL}'>— {_esc(a.get('source'))} · {_esc(_day(a.get('published')))}"
        f"</span></li>" for i, a in enumerate(corpus, start=1))
    return (f"<div style='margin-top:28px;border-top:1px solid #ddd;padding-top:12px'>"
            f"<div style='color:#888;font-size:0.85em;font-weight:600;margin:0 0 6px'>"
            f"{html_text(t, 'rp_sources_title', n=len(corpus))}</div>"
            f"<ul style='margin:0;padding-left:0;list-style:none'>{items}</ul></div>")


def section_digest(state: dict, t: dict | None = None) -> str:
    """6. The digest (Markdown rendered) and the figures box. "" when there is neither."""
    t = t or CHROME_EN
    body = _md_to_html(state["digest_md"]) if state.get("digest_md") else ""
    figures = render_figures(state.get("figures") or [], t)
    if not (body or figures):
        return ""
    return (_heading(t, "rp_h_digest") + body
            + render_sources(state.get("corpus") or [], t) + figures)


def section_audit(state: dict, t: dict | None = None) -> str:
    """7. The full audit report. "" without an audit result."""
    t = t or CHROME_EN
    report = _render_audit_report(state.get("audit") or {}, t)
    return _heading(t, "rp_h_audit") + report if report else ""


def section_run_log(state: dict, t: dict | None = None) -> str:
    """8. Run log lines and errors. "" when there are neither."""
    t = t or CHROME_EN
    log = state.get("run_log") or []
    errors = state.get("errors") or []
    if not (log or errors):
        return ""
    if log:
        return _heading(t, "rp_h_log") + _render_run_log(log, errors, t)
    # errors without any log line: _render_run_log shows nothing then, so list them here
    items = "".join(f"<li style='color:{RED}'>{_esc(e)}</li>" for e in errors)
    return (_heading(t, "rp_h_log")
            + f"<strong>{html_text(t, 'log_errors')}</strong><ul>{items}</ul>")


# ═══════════════════════════════════════════════════════════════════════════════
# Documents
# ═══════════════════════════════════════════════════════════════════════════════
def _header(state: dict, t: dict, display_name: str, with_window: bool) -> tuple[str, str]:
    """(title text, header block) shared by the report and the email."""
    profile = state.get("profile") or ""
    name = display_name or profile.replace("-", " ").replace("_", " ").title()
    run_date = state.get("run_date") or ""
    title = html_text(t, "watch_title", name=_esc(name))
    # the date in the digest language ("5 décembre 2026"); `lang` is set by the render node
    meta = [_esc(display_date(run_date, state.get("lang") or "en"))] if run_date else []
    window = state.get("window") or {}
    if with_window and window.get("start") and window.get("end"):
        meta.append(html_text(t, "rp_window", start=_esc(window["start"]),
                              end=_esc(window["end"])))
    block = (f"<div style='background:{NAVY};padding:22px 26px;border-radius:8px;"
             f"margin-bottom:24px'>"
             f"<div style='margin:0;font-size:1.35em;font-weight:600;color:#e94560'>{title}</div>"
             f"<div style='color:#a8a8c0;font-size:0.85em;margin-top:6px'>{' · '.join(meta)}</div>"
             f"</div>")
    return title, block


def _document(title: str, body: str) -> str:
    return (f"<!DOCTYPE html><html><head><meta charset=\"utf-8\">"
            f"<meta name=\"viewport\" content=\"width=device-width, initial-scale=1\">"
            f"<title>{title}</title></head><body style=\"margin:0;background:#fafafa\">"
            f"<div style=\"{WRAP}\">{body}</div></body></html>")


def _footer(state: dict, t: dict, writer_model: str) -> str:
    """Footer naming the profile and, when given, the model that wrote the digest."""
    profile = _esc(state.get("profile") or "")
    text = (html_text(t, "footer", profile=profile, model=_esc(writer_model)) if writer_model
            else html_text(t, "footer_plain", profile=profile))
    return (f"<div style='margin-top:40px;padding-top:14px;border-top:1px solid #ddd;"
            f"color:#999;font-size:0.8em'>{text}</div>")


def render_report(state: dict, t: dict | None = None, display_name: str = "",
                  writer_model: str = "") -> str:
    """
    The full report, a complete HTML document: title (display name, run date, window
    "start → end"), the tallies, then sections 1 to 8 with numbered headings. Sections whose
    data is absent are left out; an empty state still gives a valid document.
    """
    t = t or CHROME_EN
    title, header = _header(state, t, display_name, with_window=True)
    sections = [section_collect, section_clean, section_newsletter, section_analysis,
                section_similar, section_digest, section_audit, section_run_log]
    body = header + render_tallies(state, t) + "".join(s(state, t) for s in sections)
    body += _footer(state, t, writer_model)
    return _document(f"{title} — {_esc(state.get('run_date') or '')}", body)


# Upper bound of the email body: Gmail clips messages over ~102 KB (the footer and the end
# of the newsletter would disappear behind "message clipped")
EMAIL_MAX_BYTES = 90_000


def render_email(state: dict, t: dict | None = None, display_name: str = "",
                 writer_model: str = "", newsletter_budget: int = 60_000) -> str:
    """
    The email body, a complete HTML document: header, the digest (and the figures box), the
    audit summary, the tallies followed by "the full report is attached", then the newsletter:
    full entries while the accumulated HTML stays under `newsletter_budget` bytes, then the
    remaining articles as linked titles only with a line saying the full summaries are in the
    attached report. Footer naming the writer model when given.

    The audit summary needs the call's meta (model, tokens, cost); it is read from
    `state["audit_meta"]` when the audit node stored it, empty otherwise.
    """
    t = t or CHROME_EN
    title, header = _header(state, t, display_name, with_window=False)
    parts = [header]

    # digest and figures box, no numbered heading: they ARE the email
    if state.get("digest_md"):
        parts.append(_md_to_html(state["digest_md"]))
    parts.append(render_sources(state.get("corpus") or [], t))
    parts.append(render_figures(state.get("figures") or [], t))
    parts.append(render_errors(state.get("errors") or [], t))
    # the feature boxes, rendered by their own nodes (verified regulatory calendar,
    # signals on followed companies); empty when the feature is off or has nothing
    parts.append(state.get("regulatory_context") or "")
    parts.append(state.get("accounts_html") or "")
    parts.append(_render_audit(state.get("audit") or {}, state.get("audit_meta") or {}, t))

    tallies_html = render_tallies(state, t)
    if tallies_html:
        parts.append(tallies_html + f"<div style='{SMALL}margin:-8px 0 12px'>"
                                    f"{html_text(t, 'rp_attached')}</div>")

    # the newsletter within the budget: full entries first, then titles only
    week = _week_recent_first(state)
    if week:
        parts.append(_heading(t, "rp_news_title"))
        used = sum(len(p.encode()) for p in parts)
        cut = len(week)
        for i, a in enumerate(week):
            entry = _newsletter_entry(a, t)
            if used + len(entry.encode()) > newsletter_budget:
                cut = i
                break
            parts.append(entry)
            used += len(entry.encode())
        rest = week[cut:]
        if rest:
            # Titles only for the rest, while the whole email stays under EMAIL_MAX_BYTES:
            # Gmail clips a message over ~102 KB, hiding its end. The first general-ai run
            # (219 articles) made a 118 KB email with every remaining title listed.
            lines = []
            for a in rest:
                line = (f"<div style='margin:3px 0;font-size:0.88em'>{_title_of(a)} "
                        f"<span style='{SMALL}'>{_esc(a.get('source'))} · "
                        f"{_esc(_day(a.get('published')))}</span></div>")
                if used + len(line.encode()) > EMAIL_MAX_BYTES:
                    break
                lines.append(line)
                used += len(line.encode())
            parts.append(f"<div style='margin-top:18px'>{''.join(lines)}</div>"
                         f"<div style='{SMALL}margin-top:8px'>"
                         f"{html_text(t, 'rp_more_titles', n=len(rest))}</div>")

    parts.append(_footer(state, t, writer_model))
    return _document(f"{title} — {_esc(state.get('run_date') or '')}", "".join(parts))
