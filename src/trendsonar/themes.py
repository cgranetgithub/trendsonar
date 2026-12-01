"""
Theme registry of a profile: the vocabulary trends are counted in.

Why (decision of 2026-12-01). trendsonar detects underlying trends: a subject that several
independent sources come back to, more and more often, over weeks or months. Asking one LLM
call to spot trends in 50 article briefs gave digests with no supported trend claim (audits
4/10 on every profile). The new approach counts instead of guessing: every article kept by
the filter is tagged with the THEME it is about (one per article), and a theme's frequency over time is
a fact computed from dated rows.

Counting only works if the same subject always gets the same theme. Measured on 3 months of
the local-ai corpus and a private business profile (lot 0 prototype, 2026-12-01):
  - free labels + embedding clustering: 213 themes for 345 articles at a strict threshold
    (182 used once), or catch-alls of 105 mentions at a loose one — bge-m3 groups by
    wording ("AI agents in X"), not by subject;
  - the registry below (the filter model sees the closest existing themes and picks one,
    or creates a new one and says why none fits): 52 themes for 186 local-ai articles,
    14 used 3+ times, and a replay that flags credible rising subjects.

So the registry is incremental and owned by the filter model; bge-m3 only SHORTLISTS the
existing themes shown to it (the whole list would not fit in the prompt once it grows).
A theme keeps its founding definition: no centroid drift.

Storage, in the profile database:
  themes          one row per theme (label, description, founding article, embedding)
  article_themes  (article_id, theme_id) — article_id is articles_corpus.id
Counts per week are always recomputed from article_themes and the articles' publication
dates: no counter is stored, so the history of any theme (or family, later) is available
retroactively.
"""

import hashlib
import json
import math
import re
import sqlite3
from array import array
from pathlib import Path

import httpx


# Number of existing themes shown to the model for each article. 15 lines of
# "label — description" is ~600 tokens: cheap, and wide enough that the right theme is
# almost always in it (measured: 144 reuses for 52 creations on local-ai).
SHORTLIST_SIZE = 15

# Characters of the article used to find the closest themes: the title and the lead say
# what it is about.
SHORTLIST_TEXT_CHARS = 1_500

EMBED_TIMEOUT_S = 120


def init_theme_tables(db_path: Path):
    """Creates the theme tables and the corpus `press_release` column if missing."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS themes (
                id           INTEGER PRIMARY KEY AUTOINCREMENT,
                label        TEXT NOT NULL,
                description  TEXT NOT NULL DEFAULT '',
                created_at   TEXT DEFAULT (datetime('now')),
                created_from TEXT,      -- id of the article that founded the theme
                why_new      TEXT,      -- the model's reason for not reusing a theme
                embedding    BLOB       -- float32 vector of "label: description", or NULL
            );
            CREATE TABLE IF NOT EXISTS article_themes (
                article_id TEXT NOT NULL,
                theme_id   INTEGER NOT NULL,
                PRIMARY KEY (article_id, theme_id)
            );
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(articles_corpus)")}
        if columns and "press_release" not in columns:
            # 1 = press release or sponsored content: kept in the corpus, never counted as
            # an independent source of a trend (a release syndicated by 5 sites is 1 voice)
            conn.execute("ALTER TABLE articles_corpus ADD COLUMN press_release INTEGER")
        if columns and "themes_assessed_at" not in columns:
            # Set by backfill-themes when it has assessed a row, tagged or not: a rerun
            # only takes the rows it has never seen (an article re-scored under the
            # threshold has no theme, and would otherwise be assessed again every time)
            conn.execute("ALTER TABLE articles_corpus ADD COLUMN themes_assessed_at TEXT")


# Vectors are plain float32 arrays (array('f')): a few hundred themes of 1,024 dimensions
# is a few hundred thousand multiplications per article — no need for numpy.
Vector = array


def _normalise(values) -> Vector:
    norm = math.sqrt(sum(x * x for x in values)) or 1.0
    return array("f", (x / norm for x in values))


def _dot(a: Vector, b: Vector) -> float:
    return sum(x * y for x, y in zip(a, b))


def embed_texts(base_url: str, model: str, texts: list[str]) -> list[Vector] | None:
    """
    Normalised embeddings from Ollama's /api/embed, or None if the model is unavailable.
    None is not an error for the run: the registry falls back to a shortlist without
    similarity (see ThemeRegistry.shortlist).
    """
    if not texts:
        return []
    try:
        r = httpx.post(f"{base_url}/api/embed", timeout=EMBED_TIMEOUT_S,
                       json={"model": model, "input": texts})
        r.raise_for_status()
        return [_normalise(v) for v in r.json()["embeddings"]]
    except Exception:
        return None


class ThemeRegistry:
    """
    The themes of one profile, loaded in memory for a run and written through to SQLite.

    `embed` is a function list[str] -> list[Vector] | None (embed_texts bound to the
    settings); injected so the tests run without Ollama.
    """

    def __init__(self, db_path: Path, embed):
        self.db_path = db_path
        self._embed = embed
        self.embedding_ok = True   # False once an embedding call failed: logged by the node,
                                   # and no further call is made during the run (each failed
                                   # call can wait EMBED_TIMEOUT_S)
        init_theme_tables(db_path)
        with sqlite3.connect(db_path) as conn:
            rows = conn.execute(
                "SELECT t.id, t.label, t.description, t.embedding, "
                "       (SELECT COUNT(*) FROM article_themes a WHERE a.theme_id = t.id) "
                "FROM themes t ORDER BY t.id").fetchall()
        self.ids = [r[0] for r in rows]
        self.labels = {r[0]: r[1] for r in rows}
        self.descriptions = {r[0]: r[2] for r in rows}
        self.uses = {r[0]: r[4] for r in rows}
        self.vectors = {r[0]: array("f", r[3]) for r in rows if r[3] is not None}
        # Vectors of another embedding model (`model_embed` changed) have another dimension
        # and cannot be compared: they are dropped and recomputed. The reference dimension is
        # that of the model configured now, probed with one tiny call.
        if self.vectors:
            probe = self.embed(["dimension probe"])
            if probe:
                ref_dim = len(probe[0])
                self.vectors = {t: v for t, v in self.vectors.items() if len(v) == ref_dim}
        self._backfill_missing_vectors()

    def embed(self, texts: list[str]):
        """Embeddings, or None — and None for the rest of the run after a first failure."""
        if not self.embedding_ok:
            return None
        vectors = self._embed(texts)
        if vectors is None:
            self.embedding_ok = False
        return vectors

    def _backfill_missing_vectors(self):
        """Themes created while the embedding model was down get their vector now."""
        missing = [t for t in self.ids if t not in self.vectors]
        if not missing:
            return
        vecs = self.embed([self._theme_text(t) for t in missing])
        if vecs is None:
            return
        with sqlite3.connect(self.db_path) as conn:
            for t, v in zip(missing, vecs):
                self.vectors[t] = v
                conn.execute("UPDATE themes SET embedding = ? WHERE id = ?", (v.tobytes(), t))

    def _theme_text(self, theme_id: int) -> str:
        return f"{self.labels[theme_id]}: {self.descriptions[theme_id]}"

    def __len__(self):
        return len(self.ids)

    def shortlist(self, title: str, text: str, k: int = SHORTLIST_SIZE) -> list[int]:
        """
        The k existing themes closest to the article (by embedding of title + lead).
        Fallback when embeddings are unavailable: the k most used themes, then the most
        recent — the model still sees the established vocabulary.
        """
        if not self.ids:
            return []
        with_vec = [t for t in self.ids if t in self.vectors]
        if with_vec:
            query = self.embed([f"{title}\n{text[:SHORTLIST_TEXT_CHARS]}"])
            if query is not None:
                ranked = sorted(with_vec, key=lambda t: -_dot(self.vectors[t], query[0]))
                # A theme without vector (created while embeddings failed) cannot be ranked;
                # the most recent ones are appended so they are not invisible for the run
                without = [t for t in reversed(self.ids) if t not in self.vectors][:3]
                return ranked[:k - len(without)] + without
        by_use = sorted(self.ids, key=lambda t: (-self.uses.get(t, 0), -t))
        return by_use[:k]

    def describe(self, theme_ids: list[int]) -> str:
        """The shortlist as shown in the prompt: 'id. label — description' lines."""
        return "\n".join(f"{t}. {self.labels[t]} — {self.descriptions[t]}" for t in theme_ids)

    def create(self, label: str, description: str, article_id: str, why_new: str = "") -> int:
        """
        Adds a theme and returns its id. Its embedding is computed now when possible.
        A label identical to an existing theme's (case-insensitive) returns that theme: the
        model sometimes "creates" a theme it was not shown (fallback shortlist, or a theme
        just outside the 15), and a duplicate would split its counts.
        """
        label = label.strip()[:120]
        description = description.strip()[:400]
        for t in self.ids:
            if self.labels[t].casefold() == label.casefold():
                return t
        vec = self.embed([f"{label}: {description}"])
        blob = vec[0].tobytes() if vec is not None and len(vec) else None
        with sqlite3.connect(self.db_path) as conn:
            cur = conn.execute(
                "INSERT INTO themes (label, description, created_from, why_new, embedding) "
                "VALUES (?, ?, ?, ?, ?)", (label, description, article_id, why_new[:400], blob))
            theme_id = cur.lastrowid
        self.ids.append(theme_id)
        self.labels[theme_id] = label
        self.descriptions[theme_id] = description
        self.uses[theme_id] = 0
        if blob is not None:
            self.vectors[theme_id] = vec[0]
        return theme_id

    def tagged(self, article_id: str) -> bool:
        """True if the article already has themes: a re-assessment (--force, a send that
        failed, a run interrupted) must not pile new themes on top of them."""
        with sqlite3.connect(self.db_path) as conn:
            return conn.execute("SELECT 1 FROM article_themes WHERE article_id = ? LIMIT 1",
                                (article_id,)).fetchone() is not None

    def assign(self, article_id: str, theme_ids: list[int]):
        """Links an article to its themes (INSERT OR IGNORE: same pair twice adds nothing)."""
        with sqlite3.connect(self.db_path) as conn:
            for t in dict.fromkeys(theme_ids):
                cur = conn.execute("INSERT OR IGNORE INTO article_themes VALUES (?, ?)",
                                   (article_id, t))
                if cur.rowcount:
                    self.uses[t] = self.uses.get(t, 0) + 1


# ── Families ─────────────────────────────────────────────────────────────────
#
# One theme per article fragments subjects (measured 2026-12-01: on local-ai, "open-weight
# models for local coding agents" splits into harness, VRAM fit, ternary quantization, RL
# training…). FAMILIES regroup them: the sections an analyst would give a weekly report
# ("Governance of AI agents", "European tech funding"). The list is the maintainer's
# (`families.yaml` in the profile folder): measured on the lot 0 prototype, the 27B cannot
# invent a good grouping (one call over 216 themes looped into 72K characters of invalid
# JSON; incremental grouping merged nothing, 216 → 195), but it classifies a theme into a
# FIXED list reliably.
#
# Storage: `theme_family` (theme_id → family label, '' = outside the families) and
# `registry_meta` (hash of the families list). When the list changes, every theme is
# reclassified (~0.5 s per theme); the articles are never re-read. Counts are recomputed
# from dated rows, so a new family has its history at once.

OUTSIDE = ""   # family of a theme that fits none of the list

FAMILY_PROMPT = """Put this theme into ONE of the families below, or answer 0 if none of them
is really about the theme's subject (do not force it).

FAMILIES:
{families}

THEME: {label} — {description}

Answer ONLY with JSON: {{"family": <number>}}"""


def families_hash(families: list[dict]) -> str:
    """Fingerprint of the families list: labels and descriptions, in order."""
    text = "\n".join(f"{f['label']}\t{f.get('description', '')}" for f in families)
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def init_family_tables(db_path: Path):
    with sqlite3.connect(db_path) as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS theme_family (
                theme_id INTEGER PRIMARY KEY,
                family   TEXT NOT NULL      -- a family label, or '' outside the families
            );
            CREATE TABLE IF NOT EXISTS registry_meta (
                key   TEXT PRIMARY KEY,
                value TEXT
            );
        """)


def parse_family_answer(content: str, n_families: int) -> int | None:
    """The family number (1-based) from the model's JSON, 0 for outside, None if unusable."""
    match = re.search(r'\{.*\}', content or "", flags=re.DOTALL)
    if not match:
        return None
    try:
        value = json.loads(match.group(0)).get("family")
    except (json.JSONDecodeError, AttributeError):
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= n_families:
        return None
    return value


def sync_families(db_path: Path, families: list[dict] | None, ask) -> dict:
    """
    Brings `theme_family` in line with the families list.

    `ask(prompt) -> str` calls the model (injected: tests run without Ollama).
    - No families file: nothing to do (theme-level counting only).
    - The list changed since the last sync (hash): every theme is reclassified.
    - Otherwise: only the themes not classified yet (created since the last sync).
    An unusable answer leaves the theme unclassified: it is retried at the next sync.
    Returns counters for the log: {"classified", "outside", "failed", "reclassified_all"}.
    """
    stats = {"classified": 0, "outside": 0, "failed": 0, "reclassified_all": False}
    if not families:
        return stats
    init_theme_tables(db_path)
    init_family_tables(db_path)
    listing = "\n".join(f"{i}. {f['label']} — {f.get('description', '')}"
                        for i, f in enumerate(families, 1))
    current = families_hash(families)
    with sqlite3.connect(db_path) as conn:
        row = conn.execute("SELECT value FROM registry_meta WHERE key = 'families_hash'").fetchone()
        if not row or row[0] != current:
            conn.execute("DELETE FROM theme_family")
            stats["reclassified_all"] = True
        todo = conn.execute(
            "SELECT id, label, description FROM themes "
            "WHERE id NOT IN (SELECT theme_id FROM theme_family) ORDER BY id").fetchall()
    for theme_id, label, description in todo:
        answer = parse_family_answer(
            ask(FAMILY_PROMPT.format(families=listing, label=label, description=description)),
            len(families))
        if answer is None:
            stats["failed"] += 1
            continue
        family = families[answer - 1]["label"] if answer else OUTSIDE
        with sqlite3.connect(db_path) as conn:
            conn.execute("INSERT OR REPLACE INTO theme_family VALUES (?, ?)", (theme_id, family))
        stats["outside" if answer == 0 else "classified"] += 1
    with sqlite3.connect(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO registry_meta VALUES ('families_hash', ?)",
                     (current,))
    return stats
