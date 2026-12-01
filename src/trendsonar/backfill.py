"""
Commands that prepare a profile's theme history (lot 2 of trend detection, 2026-12-01).

`trendsonar backfill-themes --profile P [--months 3]`
    Tags the articles of the corpus published in the last N months that have no theme yet,
    with the SAME code as the filter (one call per article, publication order, same prompt,
    same registry). Trend detection compares this week to the weeks before: without a tagged
    history, the first digests would have no baseline. Decided with the maintainer: 2-3
    months is enough, and only articles read in full (>= pipeline.min_article_chars) count —
    "better a smaller history of quality than a sparse one". A row without a usable text is
    read now (same download, cleaning and gate as the `read` node); if it still has none, it
    is left out of the history.

    Each assessed article gets the filter's current score (one scale across the whole
    history) and its press-release flag; only those at or above the threshold get a theme,
    as in the filter. Idempotent: an article that already has a theme is skipped, so the
    command can be stopped and restarted. Measured: ~3 s per article on qwen3.8:27b
    (local-ai: 186 articles in 13 min; a business profile: 446 in 33 min).

`trendsonar draft-families --profile P`
    Writes families.draft.yaml from the profile's themes, for the maintainer to review and
    rename families.yaml. The model only proposes names: grouping is then done by
    classifying every theme into the edited list (themes.sync_families). Never written
    live: the list is the maintainer's, and an unreviewed draft must not become it.

Do not run backfill-themes while a timer run of the same profile is in progress: each
process holds its own copy of the registry, and themes created by one are invisible to the
other (near-duplicates). The daily runs are at 07:00.
"""

import json
import sqlite3
import time
from pathlib import Path

import yaml
from langchain_core.messages import HumanMessage
from langchain_ollama import ChatOllama

from trendsonar.nodes import filter as flt
from trendsonar.config import validate_families
from trendsonar.nodes.fulltext import (REJECTED_FINAL, _download_all, gate_text,
                                       init_fulltext_columns, min_article_chars)
from trendsonar.paths import profile_paths
from trendsonar.themes import sync_families


def _rows_to_tag(db_path: Path, months: int) -> list[dict]:
    """Corpus rows published in the window that have no theme yet, oldest first."""
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        return [dict(r) for r in conn.execute(
            """SELECT id, url, title, source, summary, published, collected_at, full_text,
                      fetch_status
               FROM articles_corpus
               WHERE COALESCE(NULLIF(published, ''), collected_at) >= date('now', ?)
                 AND themes_assessed_at IS NULL
                 AND id NOT IN (SELECT article_id FROM article_themes)
               ORDER BY COALESCE(NULLIF(published, ''), collected_at)""",
            (f"-{months} months",))]


def _read_missing(db_path: Path, rows: list[dict], min_chars: int) -> int:
    """
    Reads the rows that have no usable text yet and records the outcome in the corpus.
    Returns the number of rows that gained a text. `failed` and `refused` are not recorded:
    they stay retryable, like in the `read` node.
    """
    # `short`, `blocked` and `empty` are final verdicts of the read step: not downloaded again
    missing = [r for r in rows
               if r["fetch_status"] not in REJECTED_FINAL
               and not (r["fetch_status"] == "ok" and len(r["full_text"] or "") >= min_chars)]
    if not missing:
        return 0
    gained = 0
    results = _download_all([r["url"] for r in missing], min_chars)
    with sqlite3.connect(db_path) as conn:
        for row, (status, text) in zip(missing, results):
            status, cleaned = gate_text(status, text, min_chars)
            if status == "ok":
                row["full_text"], row["fetch_status"] = cleaned, "ok"
                gained += 1
                conn.execute("UPDATE articles_corpus SET full_text = ?, fetch_status = 'ok', "
                             "fetched_at = datetime('now') WHERE id = ?", (cleaned, row["id"]))
            elif status in ("short", "blocked", "empty"):
                row["fetch_status"] = status
                conn.execute("UPDATE articles_corpus SET fetch_status = ?, "
                             "fetched_at = datetime('now') WHERE id = ?", (status, row["id"]))
    return gained


def backfill_themes(profile: dict, months: int = 3, limit: int | None = None,
                    log=print) -> dict:
    """Tags the history of a profile; see the module docstring. Returns counters."""
    settings = profile["settings"]
    db_path = profile_paths(profile).db(profile["name"])
    min_chars = min_article_chars(settings["pipeline"])
    threshold = profile["prompts"]["filter"].get("threshold", 6)
    registry = flt.open_registry(profile, db_path)
    init_fulltext_columns(db_path)
    # Without embeddings the shortlist falls back to "most used themes": reuse gets poor and
    # subjects fragment. In the daily run that costs one week; here it would shape months of
    # history that a rerun skips (tagged rows are never redone). So: refuse.
    if registry.embed(["probe"]) is None:
        model = settings["ollama"].get("model_embed", "bge-m3")
        log(f"[{profile['name']}] ❌ embedding model `{model}` unavailable (ollama pull {model}) "
            f"— backfill not started: a history tagged without it cannot be redone")
        return {"aborted": True}

    rows = _rows_to_tag(db_path, months)[:limit]
    log(f"[{profile['name']}] {len(rows)} corpus articles of the last {months} months "
        f"without theme · {len(registry)} themes in the registry")
    gained = _read_missing(db_path, rows, min_chars)
    usable = [r for r in rows
              if r["fetch_status"] == "ok" and len(r["full_text"] or "") >= min_chars]
    log(f"[{profile['name']}] {gained} texts read now · {len(usable)} with a full text "
        f">= {min_chars} chars · {len(rows) - len(usable)} left out of the history")

    articles = [{"id": r["id"], "url": r["url"], "title": r["title"] or "",
                 "source": r["source"] or "", "summary": r["summary"] or "",
                 "published": r["published"] or r["collected_at"] or "",
                 "full_text": r["full_text"], "score": 0.0} for r in usable]
    t0 = time.monotonic()

    def progress(done, total):
        if done % 25 == 0 or done == total:
            rate = (time.monotonic() - t0) / done
            log(f"[{profile['name']}] {done}/{total} assessed · {len(registry)} themes · "
                f"{rate:.1f} s/article · ~{rate * (total - done) / 60:.0f} min left")

    def persist(article):
        """Score, press-release flag and 'assessed' mark, at once: an interrupted backfill
        (Ctrl-C, Ollama restart) leaves no article tagged on the old score scale."""
        with sqlite3.connect(db_path) as conn:
            conn.execute("UPDATE articles_corpus SET score = ?, "
                         "themes_assessed_at = datetime('now') WHERE id = ?",
                         (article["score"], article["id"]))
            if "press_release" in article:   # the plain-score fallback does not judge it
                conn.execute("UPDATE articles_corpus SET press_release = ? WHERE id = ?",
                             (int(bool(article["press_release"])), article["id"]))

    domain, too_broad = flt.theme_scope(profile)
    llm = flt.make_filter_llm(settings)
    stats = flt._assess_all(llm, registry, articles, profile["prompts"]["filter"]["prompt"],
                            threshold, domain, too_broad, progress=progress,
                            on_scored=persist)

    scored = [a for a in articles if a.get("_scored")]
    kept = sum(1 for a in scored if a["score"] >= threshold)

    families = profile.get("families")
    fam = sync_families(db_path, families, lambda p: flt._invoke(llm, p).content) \
        if families else None
    summary = {"rows": len(rows), "texts_read": gained, "assessed": len(scored),
               "kept": kept, "themes": len(registry), "reused": stats["reused"],
               "untagged": stats["untagged"], "families": fam,
               "minutes": round((time.monotonic() - t0) / 60, 1)}
    log(f"[{profile['name']}] done in {summary['minutes']} min · {len(scored)} assessed, "
        f"{kept} at or above {threshold} tagged · {len(registry)} themes"
        + (f" · families: {fam['classified']} classified, {fam['outside']} outside, "
           f"{fam['failed']} failed" if fam else " · no families.yaml"))
    if not registry.embedding_ok:
        log(f"[{profile['name']}] ⚠️ embeddings failed during the run: the shortlist fell back "
            f"to usage for part of the history")
    if stats["db_errors"]:
        log(f"[{profile['name']}] ⚠️ themes not recorded for {len(stats['db_errors'])} "
            f"article(s) — {stats['db_errors'][0]}")
    summary["embedding_ok"] = registry.embedding_ok
    summary["db_errors"] = len(stats["db_errors"])
    for a in articles:
        a.pop("_scored", None)
    return summary


DRAFT_PROMPT = """Here are the themes a trend detector about {domain} found in its articles,
with the number of articles for each.

{themes}

Propose between 10 and 20 FAMILIES to organise them: the sections an analyst would use in a
weekly report for this domain. A family groups themes about the same underlying subject
(e.g. "Governance of AI agents", "European tech funding", "Digital sovereignty").
- Not the whole domain, not a catch-all ("other", "AI industry news").
- Group by SUBJECT, not by type of news: "funding" or "M&A" alone is not a subject;
  "European deeptech funding" is.
- Together the families should cover the themes that have several articles.

Answer ONLY with JSON:
{{"families": [{{"label": "2-6 words", "description": "one sentence saying what belongs"}}]}}"""


def draft_families(profile: dict, log=print) -> Path | None:
    """Writes a draft families list from the registry; see the module docstring."""
    settings = profile["settings"]
    db_path = profile_paths(profile).db(profile["name"])
    flt.open_registry(profile, db_path)
    with sqlite3.connect(db_path) as conn:
        rows = conn.execute(
            "SELECT t.label, COUNT(a.article_id) n FROM themes t LEFT JOIN article_themes a "
            "ON a.theme_id = t.id GROUP BY t.id ORDER BY n DESC").fetchall()
    if not rows:
        log(f"[{profile['name']}] no theme yet: run `trendsonar backfill-themes` first")
        return None
    domain, _ = flt.theme_scope(profile)
    # Thinking helps on a small registry; on ~200 themes it ran past the output budget and
    # returned nothing (measured on a business profile, 2026-12-01).
    llm = ChatOllama(model=settings["ollama"]["model_synthesize"],
                     base_url=settings["ollama"]["base_url"], temperature=0,
                     reasoning=len(rows) < 100, num_ctx=32_768, num_predict=12_000,
                     format="json")
    listing = "\n".join(f"- {label} ({n})" for label, n in rows)
    answer = llm.invoke([HumanMessage(content=DRAFT_PROMPT.format(domain=domain,
                                                                  themes=listing))])
    folder = profile_paths(profile).profile_dir(profile["name"])
    out = folder / "families.draft.yaml"
    try:
        families = json.loads(answer.content)["families"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        log(f"[{profile['name']}] ❌ unusable draft from the model ({e}): nothing written")
        return None
    problems = validate_families(families, out)
    if problems:
        log(f"[{profile['name']}] ❌ invalid draft, nothing written: {'; '.join(problems)}")
        return None
    header = (f"# Draft families for {profile['name']}, written by `trendsonar draft-families` "
              f"from {len(rows)} themes.\n# Review it, then rename it families.yaml: every "
              f"theme is reclassified into the list on the next run.\n")
    out.write_text(header + yaml.safe_dump({"families": families}, allow_unicode=True,
                                           sort_keys=False, width=100))
    log(f"[{profile['name']}] {len(families)} families drafted from {len(rows)} themes → {out}")
    return out
