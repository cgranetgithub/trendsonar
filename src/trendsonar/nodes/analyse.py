"""
The analyse node (v2): every article of the week read in full gets its analysis — a short
summary, 1 to 4 theses each with a quote checked word for word, themes and a kind — and one
bge-m3 vector per thesis (docs/v2-plan.md, "Analysis"; the prompt and the model-free checks
live in trendsonar/analysis.py).

An article is analysed ONCE: the result is stored in its database row (`articles.summary`,
`theses`, `themes`, `kind`, `analysed_at`) next to its full text, and the vectors in
`thesis_vectors`. A later run inside the same window, or the next week's similarity step,
reads them from there. The same code serves the `trendsonar backfill` command, which
analyses the whole history so that the similarity step has earlier theses to compare with.

Contract: an article whose analysis fails (invalid JSON twice, model refusal, transport
error) is listed in `analysis_report.failed` and left unanalysed — retried on the next run.
An embedding failure leaves the article analysed but without vectors (reported, and the
similarity step simply cannot link it). The node never raises: a failure costs the trend
step, never the newsletter, which only needs what is already stored.
"""

import time
from concurrent.futures import ThreadPoolExecutor

from trendsonar import analysis, store
from trendsonar.llm import backend, chat_model, model_name as llm_model_name
from trendsonar.nodes.synthesize import digest_language
from trendsonar.paths import profile_paths

# Analysis calls run in parallel with the Claude backend only: `claude -p` calls are
# independent processes, while Ollama serves one request at a time on one GPU
DEFAULT_CLAUDE_WORKERS = 4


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


def analyse_rows(profile: dict, rows: list, progress=None) -> dict:
    """
    Analyses `rows` (database rows with full_text), stores each result as soon as it is
    ready (an interrupted backfill resumes where it stopped), and returns a report:
    {"new": n, "failed": [{"id","title","error"}], "no_vector": n, "theses": n,
     "tokens_in": n, "tokens_out": n, "model": name}.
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
    report = {"new": 0, "failed": [], "no_vector": 0, "theses": 0,
              "tokens_in": 0, "tokens_out": 0, "model": model}

    def one(row: dict):
        """Analyse and embed one article; returns (row, result or None, error or None)."""
        try:
            result = analysis.analyse_article(row, llm, language, reader_ctx)
        except Exception as e:  # AnalysisError, refusal, transport: retried next run
            return row, None, str(e)[:300]
        vectors = analysis.embed_texts(base_url, embed_model,
                                       [th["text"] for th in result["theses"]])
        return row, (result, vectors), None

    def record(i: int, outcome) -> None:
        row, done, error = outcome
        if error:
            report["failed"].append({"id": row["id"], "title": row.get("title") or "",
                                     "error": error})
        else:
            result, vectors = done
            # Stored at once, in the main thread: SQLite writes stay sequential
            store.save_analysis(db_path, row["id"], result, model, language)
            if vectors is None:
                report["no_vector"] += 1
            else:
                store.save_vectors(db_path, row["id"], vectors, embed_model)
            report["new"] += 1
            report["theses"] += len(result["theses"])
            report["tokens_in"] += result.get("tokens_in", 0)
            report["tokens_out"] += result.get("tokens_out", 0)
        if progress:
            progress(i, len(rows), row, error or "ok")

    n_workers = workers(settings)
    if n_workers == 1:
        for i, row in enumerate(rows, start=1):
            record(i, one(row))
    else:
        with ThreadPoolExecutor(max_workers=n_workers) as pool:
            for i, outcome in enumerate(pool.map(one, rows), start=1):
                record(i, outcome)
    return report


def make_analyse_node(profile: dict):
    """Builds the analyse node for a profile (see the module docstring)."""
    db_path = profile_paths(profile).db(profile["name"])

    def analyse(state: dict) -> dict:
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        week = state.get("week") or []
        start = (state.get("window") or {}).get("start") or ""
        try:
            pending = store.pending_analysis(db_path, [a["id"] for a in week])
            report = analyse_rows(profile, pending) if pending else {
                "new": 0, "failed": [], "no_vector": 0, "theses": 0,
                "tokens_in": 0, "tokens_out": 0,
                "model": llm_model_name(profile["settings"], "filter")}
            report["cached"] = len(week) - len(pending)
            # The week again from the database, now with the analyses
            if start:
                week = store.week_articles(db_path, start)
        except Exception as e:
            errors.append(f"analyse: {e}")
            run_log.append({"node": "analyse", "icon": "❌",
                            "summary": f"analysis failed ({e}) · no trend step this week",
                            "duration_s": time.monotonic() - t0})
            return {"analysis_report": {"new": 0, "cached": 0, "failed": [], "error": str(e)},
                    "errors": errors, "run_log": run_log}

        failed = report["failed"]
        if failed:
            errors.append(f"analyse: {len(failed)} article(s) not analysed (retried next run)")
        if report["no_vector"]:
            errors.append(f"analyse: {report['no_vector']} article(s) without vectors "
                          f"(embedding model unreachable?)")
        summary = (f"{report['new']} analysed, {report['cached']} already analysed"
                   + (f", {len(failed)} failed" if failed else "")
                   + f" · {report['theses']} new theses"
                   + (f" · {report['no_vector']} without vectors" if report["no_vector"] else "")
                   + f" · {report['tokens_in']:,}→{report['tokens_out']:,} tokens"
                   + f" · {report['model']}")
        run_log.append({"node": "analyse", "icon": "⚠️" if failed else "🧠",
                        "summary": summary, "duration_s": time.monotonic() - t0})
        return {"analysis_report": report, "week": week, "errors": errors,
                "run_log": run_log}

    return analyse
