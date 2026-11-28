import json
import re
import sqlite3
from pathlib import Path

from langchain_ollama import ChatOllama
from langchain_core.messages import HumanMessage


# Tracked categories — fixed values the extraction LLM must use exactly
RANKING_CATEGORIES = ("general", "coding", "small")

# Half-life of a mention's weight, in days. A mention from 21 days ago weighs half as much
# as one from today, one from 42 days ago a quarter, and so on.
#
# Why a weighting and not a plain count. Until 2026-09-10, the ranking added up all
# mentions since the beginning. qwen3.6:27b totalled 24 mentions accumulated over three
# months while qwen3.8:27b, released since and objectively better (41.4 versus 29.0 on
# Artificial Analysis), had zero. A recent model could therefore never climb, and the
# digest claimed that "no source challenges qwen3.6:27b at the top" with the authority of
# a number that only measured age.
#
# This ranking says what sources are talking about NOW, not what scores best: it must be
# named for what it is, a notoriety signal.
RANKING_HALF_LIFE_DAYS = 21.0

# Labels shown in the block injected into the synthesis prompt (padded for alignment)
_CATEGORY_LABELS = {
    "general": "General analysis",
    "coding":  "Coding          ",
    "small":   "Quick task      ",
}

# Extraction prompt: light model, JSON-only answer, reasoning=False
_EXTRACT_PROMPT = """\
Analyze these articles about local AI. Extract ONLY explicit model recommendations.
Do not infer — extract only what is clearly presented as good/best for a use case.
Attribute each recommendation to the source of the article where you read it.
Return ONLY a valid JSON array, nothing else before or after.

Exact format:
[{{"model": "qwen3.6:27b", "use_case": "general", "source": "Hugging Face Blog", "note": "brief context"}}]

Valid values for use_case (use EXACTLY these strings):
- "general" : general-purpose model, analysis, reasoning, synthesis
- "coding"  : code generation or review
- "small"   : light/fast model <=14B, low latency

If there is no explicit recommendation: return []

Articles:
{articles}"""


def init_rankings_db(db_path: Path):
    """
    Creates the model_rankings table in the local-ai profile's DB (shared with seen_articles).
    Idempotent — CREATE TABLE IF NOT EXISTS, no effect if the table already exists.
    """
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS model_rankings (
                id       INTEGER PRIMARY KEY AUTOINCREMENT,
                date     TEXT NOT NULL,
                model    TEXT NOT NULL,
                use_case TEXT NOT NULL,
                source   TEXT,
                note     TEXT
            )
        """)
        _migrate_provenance(conn)


def _migrate_provenance(conn):
    """
    Adds the `provenance` column and marks existing rows as coming from the digest.

    All entries prior to 2026-09-10 were extracted from the digest the pipeline had just
    written — hence from our own prose, not from the sources. Yet the block injected into
    the prompt claims to say "what the sources are talking about". Those rows cannot be
    counted without lying about their origin.

    We keep them, marked `digest`, rather than deleting them: they retain archive value
    and the decision stays reversible. Only `corpus` entries feed the ranking. Accepted
    consequence: the block stays empty for a few weeks, the time for real mentions to
    accumulate. "When in doubt, stay silent."
    """
    columns = {r[1] for r in conn.execute("PRAGMA table_info(model_rankings)")}
    if "provenance" not in columns:
        conn.execute("ALTER TABLE model_rankings ADD COLUMN provenance TEXT DEFAULT 'digest'")
        conn.execute("UPDATE model_rankings SET provenance = 'digest' WHERE provenance IS NULL")


def load_rankings_context(db_path: Path) -> str:
    """
    Queries the DB for the 3 most cited models per category, each mention being weighted
    by its freshness (exponential decay, half-life RANKING_HALF_LIFE_DAYS).
    Returns a compact text block ready to be injected into the prompt.

    Fixed volume: 3 lines max whatever the age of the database — the prompt does not grow.
    Returns "" if the table is empty or the DB is missing.
    """
    if not db_path.exists():
        return ""

    try:
        with sqlite3.connect(db_path) as conn:
            _migrate_provenance(conn)
            total = conn.execute(
                "SELECT COUNT(*) FROM model_rankings WHERE provenance = 'corpus'"
            ).fetchone()[0]
            if total == 0:
                return ""

            # The weight decays by half-life: 0.5 ^ (age in days / half-life).
            # Computed in SQL to stay on a single query per category.
            weight = (f"POWER(0.5, (julianday('now') - julianday(date)) "
                     f"/ {RANKING_HALF_LIFE_DAYS})")

            lines = []
            for use_case, label in _CATEGORY_LABELS.items():
                rows = conn.execute(f"""
                    SELECT model, SUM({weight}) AS score, COUNT(*) AS raw_count,
                           MAX(date) AS latest
                    FROM model_rankings
                    WHERE use_case = ? AND provenance = 'corpus'
                    GROUP BY model
                    ORDER BY score DESC
                    LIMIT 3
                """, (use_case,)).fetchall()
                if rows:
                    # We display the latest mention rather than the weighted score: a
                    # decimal number with no unit would teach the model nothing, a date
                    # tells it whether the signal is fresh.
                    entries = ", ".join(f"{m} (seen {d})" for m, _s, _b, d in rows)
                    lines.append(f"- {label}: {entries}")

    except Exception:
        return ""

    if not lines:
        return ""

    return (
        "What the sources are talking about right now (recent mentions in the articles, "
        "weighted by freshness — this is a notoriety signal, NOT a quality judgment: "
        "being cited often does not mean a model is better):\n"
        + "\n".join(lines)
        + "\n"
    )


# Summary length per article sent to the extraction. 50 articles at 250 characters fit in
# the light model's context with room to spare for the prompt and the answer.
_EXTRACT_SUMMARY_CHARS = 250


def _format_for_extraction(corpus: list) -> str:
    """Articles formatted for the extraction: title, source, truncated summary."""
    return "\n\n".join(
        f"[{i}] {a.get('title', '')}\n"
        f"Source: {a.get('source', '')}\n"
        f"{(a.get('summary') or '')[:_EXTRACT_SUMMARY_CHARS]}"
        for i, a in enumerate(corpus, 1)
    )


def extract_and_save_rankings(
    corpus: list,
    db_path: Path,
    run_date: str,
    llm: ChatOllama,
) -> list[dict]:
    """
    Extracts model recommendations from THE ARTICLES, not from the digest.

    Why this distinction is vital. Until 2026-09-10, the extraction read the digest the
    pipeline had just written. That digest had been written with, in its prompt, the
    ranking coming from the previous extractions. The loop closed on itself: the ranking
    put qwen3.6:27b first, so the digest talked about it, the extraction recorded new
    mentions of qwen3.6:27b, and the ranking confirmed itself. That day, three fresh
    mentions were created this way, four days after the machine had moved to qwen3.8:27b.

    Measuring on the articles breaks the loop: the signal comes from the sources, which is
    what the block's label has claimed all along. The `source` field becomes verifiable.

    Robust: silently returns [] if the LLM does not return valid JSON.
    """
    if not corpus:
        return []
    prompt = _EXTRACT_PROMPT.format(articles=_format_for_extraction(corpus))

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        raw = response.content.strip()

        # Strips the <think>...</think> tags produced by some models even with reasoning=False
        raw = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL).strip()

        # Try to parse directly, then with a fallback regex if stray text surrounds the JSON
        try:
            entries = json.loads(raw)
        except json.JSONDecodeError:
            match = re.search(r"\[.*\]", raw, re.DOTALL)
            if not match:
                return []
            try:
                entries = json.loads(match.group())
            except json.JSONDecodeError:
                return []

        if not isinstance(entries, list):
            return []

        # Validate each entry and filter out the invalid ones
        valid = []
        for e in entries:
            if not isinstance(e, dict):
                continue
            model    = str(e.get("model", "")).strip()
            use_case = str(e.get("use_case", "")).strip()
            if not model or use_case not in RANKING_CATEGORIES:
                continue
            valid.append({
                "model":    model[:100],
                "use_case": use_case,
                "source":   str(e.get("source", "")).strip()[:200],
                "note":     str(e.get("note", "")).strip()[:300],
            })

        if not valid:
            return []

        with sqlite3.connect(db_path) as conn:
            conn.executemany(
                "INSERT INTO model_rankings "
                "(date, model, use_case, source, note, provenance) "
                "VALUES (?, ?, ?, ?, ?, 'corpus')",
                [(run_date, e["model"], e["use_case"], e["source"], e["note"])
                 for e in valid],
            )

        return valid

    except Exception as e:
        # Best effort (the digest is already written), but no longer silent: an extraction
        # dead for weeks was visible nowhere (review of 2026-10-07).
        print(f"[rankings] ⚠️ mention extraction impossible: {type(e).__name__}: {e}")
        return []
