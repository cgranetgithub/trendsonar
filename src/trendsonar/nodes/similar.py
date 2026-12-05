"""
The similarity node (v2): which theses of the week come back from earlier articles of
other sites — the step that decides what a trend is (docs/v2-plan.md, "Similarity"; the
pure logic lives in trendsonar/similarity.py).

1. Each thesis of a week article is compared, by its bge-m3 vector, with every stored
   thesis of the OTHER articles of the base (any date, this week included); the best
   `similarity.candidates` above `similarity.min_cosine` are kept.
2. The model reads each week article's theses and their candidates (ONE call per article)
   and says, for each pair, same claim / same object / contrary / unrelated — cosine alone
   links texts that share a field ("local AI") rather than an object. A pair is judged
   once: verdicts are stored in `similarity_links` and reused by later runs.
3. Subjects are built from the links and a trend is a subject with at least
   `pipeline.min_sources_per_trend` distinct sites (press releases excluded) including one
   article published before the window — counted in Python, never by the writer.

Output `state["similar"]`: {"theses", "subjects", "trends", "articles"} — `articles` holds
the full database rows of every article a trend involves, for the writer and the figures
check. Contract: a failure here costs the trend section, never the newsletter; a judge
failure on one article leaves that article's candidates unjudged (reported).
"""

import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from trendsonar import similarity, store
from trendsonar.llm import chat_model, model_name as llm_model_name
from trendsonar.nodes.analyse import workers
from trendsonar.nodes.synthesize import digest_language
from trendsonar.paths import profile_paths


# Under this many stored theses outside the week, the history is too thin for the trend
# step to mean anything: the run says so (and `trendsonar backfill` fills it)
MIN_HISTORY = 100


def judge_llm(settings: dict):
    """The judge: the analysis model (role "filter"), JSON, no thinking."""
    return chat_model(settings, "filter", reasoning=False, format="json",
                      num_ctx=16384, temperature=0)


def find_similar(profile: dict, week: list, window_start: str, judge: bool = True) -> dict:
    """
    The whole step for a list of week articles (database rows with their theses). Returns
    {"theses", "subjects", "trends", "articles", "stats"}. `judge=False` only computes the
    candidates (calibration of `min_cosine`, no model call).
    """
    settings = profile["settings"]
    cfg = settings.get("similarity") or {}
    k = int(cfg.get("candidates") or similarity.DEFAULT_CANDIDATES)
    min_cosine = float(cfg.get("min_cosine") or similarity.DEFAULT_MIN_COSINE)
    max_trends = int(cfg.get("max_trends") or similarity.DEFAULT_MAX_TRENDS)
    min_sources = int(settings["pipeline"].get("min_sources_per_trend") or 3)
    db_path = profile_paths(profile).db(profile["name"])
    model = llm_model_name(settings, "filter")
    language = digest_language(profile)

    refs = store.thesis_refs(db_path)
    week_ids = {a["id"] for a in week}
    # Vectors of another embedding model (ollama.model_embed changed) have another size: a
    # cosine across them is meaningless (zip would silently truncate). Only the vectors of
    # the size the week's theses have are compared.
    sizes = Counter(len(r["vector"]) for r in refs if r["article_id"] in week_ids)
    if sizes:
        size = sizes.most_common(1)[0][0]
        refs = [r for r in refs if len(r["vector"]) == size]
    week_theses = [r for r in refs if r["article_id"] in week_ids]
    candidates = similarity.find_candidates(week_theses, refs, k=k, min_cosine=min_cosine)

    # Verdicts already judged by an earlier run: {(aid, idx, other_id, other_idx): verdict}
    cached = {}
    for aid in week_ids:
        for link in store.load_links(db_path, aid):
            cached[(link["article_id"], link["idx"], link["other_id"],
                    link["other_idx"])] = link["verdict"]

    by_article: dict = {}
    for ref in week_theses:
        by_article.setdefault(ref["article_id"], []).append(ref)
    articles_meta = {a["id"]: a for a in week}

    verdicts = dict(cached)
    failed = []
    n_calls = 0
    if judge:
        # One job per week article that still has unjudged pairs, with those pairs only
        jobs = []
        for aid, theses in by_article.items():
            twc = []
            for ref in theses:
                todo = [(c, cos) for c, cos in candidates.get((aid, ref["idx"]), [])
                        if (aid, ref["idx"], c["article_id"], c["idx"]) not in cached]
                if todo:
                    twc.append((ref, todo))
            if twc:
                jobs.append((aid, twc))

        llm = judge_llm(settings) if jobs else None

        def one(job):
            aid, twc = job
            try:
                return aid, twc, similarity.judge_article(
                    llm, articles_meta.get(aid) or {}, twc, language), None
            except Exception as e:  # unusable answer, refusal, transport error
                return aid, twc, None, str(e)[:300]

        n_workers = workers(settings)
        if n_workers == 1:
            results = map(one, jobs)
        else:
            pool = ThreadPoolExecutor(max_workers=n_workers)
            results = pool.map(one, jobs)
        for aid, twc, answer, error in results:
            n_calls += 1
            if error:
                failed.append({"id": aid, "title": (articles_meta.get(aid) or {}).get("title"),
                               "error": error})
                continue
            for t_n, (ref, cands) in enumerate(twc, start=1):
                for c_n, (cand, cos) in enumerate(cands, start=1):
                    verdict = answer.get((t_n, c_n))
                    if verdict is None:
                        continue   # skipped by the model: not stored, asked again next run
                    key = (aid, ref["idx"], cand["article_id"], cand["idx"])
                    verdicts[key] = verdict
                    store.save_link(db_path, aid, ref["idx"], cand["article_id"],
                                    cand["idx"], cos, verdict, model)
        if n_workers > 1:
            pool.shutdown()

    # links for build_subjects, and the theses list for the report
    links: dict = {}
    theses_out = []
    for ref in week_theses:
        key = (ref["article_id"], ref["idx"])
        judged = []
        shown = []
        for cand, cos in candidates.get(key, []):
            verdict = verdicts.get((ref["article_id"], ref["idx"], cand["article_id"],
                                    cand["idx"]))
            if verdict:
                judged.append((cand, cos, verdict))
            shown.append({"article_id": cand["article_id"], "idx": cand["idx"],
                          "text": cand["text"], "cosine": round(cos, 3),
                          "verdict": verdict or "", "source": cand["source"],
                          "published": cand["published"], "url": cand["url"],
                          "title": cand["title"]})
        links[key] = judged
        theses_out.append({"article_id": ref["article_id"], "idx": ref["idx"],
                           "text": ref["text"], "source": ref["source"],
                           "title": ref["title"], "url": ref["url"],
                           "published": ref["published"], "candidates": shown})

    subjects = similarity.build_subjects(week_theses, links, window_start, min_sources)
    trends = similarity.rank_trends(subjects, max_trends)
    needed = {aid for s in trends for aid in s["articles"]}
    rows = store.known_articles(db_path, needed) if needed else {}
    # Earlier theses to compare with: without a backfill (or after an automatic migration)
    # the memory is nearly empty and "nothing comes back" means nothing
    earlier = len(refs) - len(week_theses)
    return {"theses": theses_out, "subjects": subjects, "trends": trends, "articles": rows,
            "stats": {"week_theses": len(week_theses), "base_theses": len(refs),
                      "earlier_theses": earlier, "thin_history": earlier < MIN_HISTORY,
                      "candidates": sum(len(v) for v in candidates.values()),
                      "calls": n_calls, "failed": failed, "cached": len(cached),
                      "min_cosine": min_cosine, "model": model}}


def make_similar_node(profile: dict):
    """Builds the similarity node for a profile (see the module docstring)."""

    def similar(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        week = [a for a in state.get("week") or [] if a.get("theses")]
        start = (state.get("window") or {}).get("start") or ""
        try:
            result = find_similar(profile, week, start)
        except Exception as e:
            errors.append(f"similar: {e}")
            run_log.append({"node": "similar", "icon": "❌",
                            "summary": f"similarity failed ({e}) · no trend this week",
                            "duration_s": time.monotonic() - t0})
            return {"similar": {}, "errors": errors, "run_log": run_log}
        stats = result["stats"]
        if stats["thin_history"]:
            errors.append(f"similar: only {stats['earlier_theses']} earlier theses in the "
                          f"base — run `trendsonar backfill --profile {profile['name']}`, "
                          f"or nothing can come back")
        if stats["failed"]:
            errors.append(f"similar: {len(stats['failed'])} article(s) not judged "
                          f"(retried next run)")
        n_links = sum(1 for th in result["theses"] for c in th["candidates"]
                      if c["verdict"] and c["verdict"] != "unrelated")
        summary = (f"{stats['week_theses']} theses of the week vs {stats['base_theses']} "
                   f"stored · {stats['candidates']} candidates ≥ {stats['min_cosine']} · "
                   f"{stats['calls']} judge call(s), {stats['cached']} pairs cached · "
                   f"{n_links} links · {len(result['subjects'])} subjects · "
                   f"{len(result['trends'])} trend(s)"
                   + (f" · {len(stats['failed'])} not judged" if stats["failed"] else ""))
        run_log.append({"node": "similar", "icon": "⚠️" if stats["failed"] else "🔗",
                        "summary": summary, "duration_s": time.monotonic() - t0})
        return {"similar": result, "errors": errors, "run_log": run_log}

    return similar
