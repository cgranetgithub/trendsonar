"""
The analyse node (v2): every article read in full gets its analysis — a short summary, 1 to
4 theses each with a quote checked word for word, themes and a kind — and one bge-m3 vector
per thesis (docs/v2-plan.md, "Analysis"; the prompt and the model-free checks live in
trendsonar/analysis.py).

An article is analysed ONCE: the result is stored in its database row (`articles.summary`,
`theses`, `themes`, `kind`, `analysed_at`) next to its full text, and the vectors in
`thesis_vectors`. A later run inside the same window, or the next week's similarity step,
reads them from there. The same code serves the `trendsonar backfill` command, which
analyses the whole history so that the similarity step has earlier theses to compare with.

Which articles: every status-ok article published within the last store.WINDOW_MAX_DAYS
(21) days that has no analysis yet, oldest first — not only the week's. An article whose
analysis failed last week has left the week; restricting the node to the week left it
unanalysed forever. Then every analysed article that has theses but no vector (any date)
gets its vectors computed again (`reembed_missing`).

Contract: an article whose analysis fails (invalid JSON twice, model refusal, transport
error) is listed in `analysis_report.failed` and left unanalysed — retried on the next runs
(up to 21 days after its publication; the backfill takes any date). A lost Claude login or
a usage limit stops the analyses of this run (every remaining call would fail the same
way): the articles not reached are counted in `analysis_report.skipped`, retried next run.
An embedding failure leaves the article analysed but without vectors (reported); the next
run embeds it again. The node never raises: a failure costs the trend step, never the
newsletter, which only needs what is already stored.
"""

import re
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from datetime import date, timedelta

from trendsonar import analysis, store
from trendsonar.llm import ClaudeAnswerError, backend, chat_model, model_name as llm_model_name
from trendsonar.nodes.synthesize import digest_language
from trendsonar.paths import profile_paths

# Analysis calls run in parallel with the Claude backend only: `claude -p` calls are
# independent processes, while Ollama serves one request at a time on one GPU
DEFAULT_CLAUDE_WORKERS = 4

# Errors that say nothing about the article and everything about the next call: the Claude
# login is lost or expired, a usage/rate limit is hit, or the `claude` binary is missing.
# llm.py raises them as plain RuntimeError carrying Claude Code's own message
# ("claude -p failed (…): …", parse_output), so they are recognised by their wording.
# ClaudeAnswerError (a refusal or a cut answer for ONE prompt) is never one of them: that
# article fails alone and the others go on.
_SYSTEMIC = re.compile(
    r"/login|\blog ?in\b|logged in|oauth|authenticat|invalid api key|"
    r"usage limit|rate limit|limit reached|hit your [\w-]* ?limit|limit will reset|"
    r"credit balance|usage credits|"
    r"install claude code",
    re.IGNORECASE)


def is_systemic(error: BaseException) -> bool:
    """True when an analysis error means every following call will fail the same way."""
    if isinstance(error, ClaudeAnswerError):
        return False
    return bool(_SYSTEMIC.search(str(error)))


def analysis_llm(settings: dict):
    """The model that analyses articles: role "filter", JSON, no thinking (plan, Analysis)."""
    return chat_model(settings, "filter", reasoning=False, format="json",
                      num_ctx=16384, temperature=0)


def workers(settings: dict) -> int:
    """How many analyses run at once: `analysis.workers` (default 4) under Claude, else 1."""
    if backend(settings) != "claude_code":
        return 1
    return max(1, int((settings.get("analysis") or {}).get("workers")
                      or DEFAULT_CLAUDE_WORKERS))


def empty_report(settings: dict) -> dict:
    """The report of analyse_rows when there was nothing to analyse."""
    return {"new": 0, "failed": [], "skipped": 0, "stopped": "", "no_vector": 0,
            "theses": 0, "tokens_in": 0, "tokens_out": 0,
            "model": llm_model_name(settings, "filter")}


def analyse_rows(profile: dict, rows: list, progress=None) -> dict:
    """
    Analyses `rows` (database rows with full_text), stores each result as soon as it is
    ready (an interrupted backfill resumes where it stopped), and returns a report:
    {"new": n, "failed": [{"id","title","error"}], "skipped": n, "stopped": reason or "",
     "no_vector": n, "theses": n, "tokens_in": n, "tokens_out": n, "model": name}.
    `skipped` counts the articles not analysed because a lost login or a usage limit
    stopped the run (`stopped` says which error); they stay pending, retried next run.
    `progress(i, n, row, outcome)` is called after each article when given (backfill).
    """
    settings = profile["settings"]
    db_path = profile_paths(profile).db(profile["name"])
    language = digest_language(profile)
    reader_ctx = analysis.reader_context(profile.get("reader") or {})
    model = llm_model_name(settings, "filter")
    embed_model = settings["ollama"].get("model_embed") or "bge-m3"
    base_url = settings["ollama"]["base_url"]
    llm = analysis_llm(settings)
    report = {**empty_report(settings), "model": model}
    done_count = 0

    def one(row: dict):
        """Analyse and embed one article; returns (row, result or None, error or None)."""
        try:
            result = analysis.analyse_article(row, llm, language, reader_ctx)
        except Exception as e:  # AnalysisError, refusal, transport: retried next run
            return row, None, e
        vectors = analysis.embed_texts(base_url, embed_model,
                                       [th["text"] for th in result["theses"]])
        return row, (result, vectors), None

    def record(outcome) -> None:
        """Store one outcome (main thread only: SQLite writes stay sequential)."""
        nonlocal done_count
        row, done, error = outcome
        done_count += 1
        if error is not None and (report["stopped"] or is_systemic(error)):
            # Lost login / usage limit: not this article's fault — counted as skipped,
            # left pending, and no further article is started
            report["stopped"] = report["stopped"] or str(error)[:300]
            report["skipped"] += 1
            outcome_text = "skipped: " + str(error)[:200]
        elif error is not None:
            report["failed"].append({"id": row["id"], "title": row.get("title") or "",
                                     "error": str(error)[:300]})
            outcome_text = str(error)[:300]
        else:
            result, vectors = done
            store.save_analysis(db_path, row["id"], result, model, language)
            if vectors is None:
                report["no_vector"] += 1
            else:
                store.save_vectors(db_path, row["id"], vectors, embed_model)
            report["new"] += 1
            report["theses"] += len(result["theses"])
            report["tokens_in"] += result.get("tokens_in", 0)
            report["tokens_out"] += result.get("tokens_out", 0)
            outcome_text = "ok"
        if progress:
            progress(done_count, len(rows), row, outcome_text)

    n_workers = workers(settings)
    if n_workers == 1:
        for row in rows:
            if report["stopped"]:
                break
            record(one(row))
    else:
        # Bounded submission: at most 2 jobs per worker in flight. ThreadPoolExecutor.map
        # submitted every article up front, so Ctrl-C or a SQLite error during a Claude
        # backfill waited for every queued `claude -p` call before stopping.
        pool = ThreadPoolExecutor(max_workers=n_workers)
        queue = iter(rows)
        in_flight: set = set()
        try:
            while True:
                while not report["stopped"] and len(in_flight) < n_workers * 2:
                    row = next(queue, None)
                    if row is None:
                        break
                    in_flight.add(pool.submit(one, row))
                if not in_flight:
                    break
                finished, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                for future in finished:
                    record(future.result())
        finally:
            # Queued jobs are dropped; only the calls already running are waited for
            pool.shutdown(wait=True, cancel_futures=True)
    # Articles never started because the run stopped: still pending, retried next run
    report["skipped"] += len(rows) - done_count
    return report


def reembed_missing(profile: dict) -> dict:
    """
    Computes again the vectors of every analysed article that has theses but no vector
    (store.missing_vectors, any date): the embedding model was unreachable when it was
    analysed, and thesis_refs ignores a thesis without a vector — it would be missing from
    the similarity memory for good. Stops after two failures in a row (the model is still
    down: the others would fail too, each after a timeout). Returns {"done": n, "left": n}.
    """
    settings = profile["settings"]
    db_path = profile_paths(profile).db(profile["name"])
    embed_model = settings["ollama"].get("model_embed") or "bge-m3"
    base_url = settings["ollama"]["base_url"]
    rows = store.missing_vectors(db_path)
    done = 0
    misses = 0
    for row in rows:
        vectors = analysis.embed_texts(base_url, embed_model,
                                       [th.get("text") or "" for th in row["theses"]])
        if not vectors:
            # two misses in a row: the model is down, stop paying timeouts; a single miss
            # (one text the model chokes on) must not block every later article
            misses += 1
            if misses >= 2:
                break
            continue
        misses = 0
        store.save_vectors(db_path, row["id"], vectors, embed_model)
        done += 1
    return {"done": done, "left": len(rows) - done}


def make_analyse_node(profile: dict):
    """Builds the analyse node for a profile (see the module docstring)."""
    db_path = profile_paths(profile).db(profile["name"])

    def analyse(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        week = state.get("week") or []
        run_date = state.get("run_date") or date.today().isoformat()
        since = (date.fromisoformat(run_date[:10])
                 - timedelta(days=store.WINDOW_MAX_DAYS)).isoformat()
        week_ids = {a["id"] for a in week}
        try:
            # Every unanalysed article of the last 21 days, oldest first: the week's, and
            # the earlier ones whose analysis failed (or that a retry read late)
            pending = store.pending_analysis(db_path, since=since)
            report = (analyse_rows(profile, pending) if pending
                      else empty_report(profile["settings"]))
            report["cached"] = len(week_ids - {r["id"] for r in pending})
            report["outside_week"] = sum(1 for r in pending if r["id"] not in week_ids)
        except Exception as e:
            errors.append(f"analyse: {e}")
            run_log.append({"node": "analyse", "icon": "❌",
                            "summary": f"analysis failed ({e}) · no trend step this week",
                            "duration_s": time.monotonic() - t0})
            return {"analysis_report": {"new": 0, "cached": 0, "failed": [], "error": str(e)},
                    "errors": errors, "run_log": run_log}

        # Theses analysed without vectors (now or on an earlier run): embedded again.
        # A failure here costs the vectors only.
        try:
            vectors = reembed_missing(profile)
        except Exception as e:
            vectors = {"done": 0, "left": 0}
            errors.append(f"analyse: vectors could not be computed again — {e}")
        report["revectored"] = vectors["done"]
        report["no_vector_left"] = vectors["left"]

        # The week again from the database, now with the analyses
        try:
            # by id, in the same order: the week may hold recovered articles published
            # before the window (clean step), which a date query would drop
            rows = store.known_articles(db_path, [a["id"] for a in week])
            week = [rows.get(a["id"], a) for a in week]
        except Exception as e:
            errors.append(f"analyse: the week could not be reloaded — {e}")

        failed = report["failed"]
        if failed:
            errors.append(f"analyse: {len(failed)} article(s) not analysed (retried on the "
                          f"next runs, up to {store.WINDOW_MAX_DAYS} days after publication)")
        if report["stopped"]:
            errors.append(f"analyse: stopped after a lost login or usage limit — "
                          f"{report['skipped']} article(s) not analysed, retried next run "
                          f"({report['stopped']})")
        if vectors["left"]:
            errors.append(f"analyse: {vectors['left']} article(s) without vectors "
                          f"(embedding model unreachable?) — embedded again next run")
        summary = (f"{report['new']} analysed, {report['cached']} already analysed"
                   + (f", {len(failed)} failed" if failed else "")
                   + (f", {report['skipped']} skipped (stopped: login or usage limit)"
                      if report["stopped"] else "")
                   + (f" · {report['outside_week']} pending article(s) published before "
                      f"the week tried again" if report["outside_week"] else "")
                   + f" · {report['theses']} new theses"
                   + (f" · vectors computed again for {vectors['done']} article(s)"
                      if vectors["done"] else "")
                   + (f" · {vectors['left']} without vectors" if vectors["left"] else "")
                   + f" · {report['tokens_in']:,}→{report['tokens_out']:,} tokens"
                   + f" · {report['model']}")
        icon = "⚠️" if failed or report["stopped"] or vectors["left"] else "🧠"
        run_log.append({"node": "analyse", "icon": icon,
                        "summary": summary, "duration_s": time.monotonic() - t0})
        return {"analysis_report": report, "week": week, "errors": errors,
                "run_log": run_log}

    return analyse
