"""
Which model answers the pipeline's LLM calls: local Ollama (default) or Claude through
headless Claude Code on the user's own subscription.

Why (maintainer, 2026-12-02): to see what a frontier model makes of exactly the same
pipeline — same articles, same prompts, same code — and compare it with the local 27B.
Every LLM call site asks this module for its model with `chat_model(settings, role, ...)`;
the backend is chosen once, in settings.yaml (`llm.backend`) or per run with
`trendsonar run --llm claude:<model>`.

  ollama       — ChatOllama, exactly as before. The Ollama options each call site passes
                 (num_ctx, reasoning, format="json", num_predict, temperature) apply.
  claude_code  — ONE model (`llm.claude_model`) for every role: the maintainer chose a
                 single model per run, not one per role. Each call is one `claude -p`
                 process; the Ollama options are ignored except `format="json"`, which
                 becomes an instruction plus a cleanup of the answer (see below).

Embeddings (bge-m3, theme shortlist) always stay on Ollama: Claude has no embedding model.

The claude_code call is isolated like the audit's reviewer (nodes/audit.py, where each flag
is explained): empty temporary directory, `--safe-mode`, no settings file, no MCP server,
NO tool at all (`--tools ""`), one turn, our own system prompt, nothing saved in ~/.claude.
ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN are removed from the child's environment, or
Claude Code would silently bill the API instead of the subscription.
"""
import dataclasses
import json
import os
import re
import shutil
import sqlite3
import subprocess
import tempfile

from langchain_core.messages import AIMessage

BACKENDS = ("ollama", "claude_code")
DEFAULT_CLAUDE_MODEL = "claude-haiku-5-5"
DEFAULT_CLAUDE_EFFORT = "high"
DEFAULT_TIMEOUT_S = 600

# Our system prompt REPLACES Claude Code's coding-agent prompt: the model must behave as a
# plain text model called by a script, like the Ollama model it stands in for.
SYSTEM_PROMPT = (
    "You are a text-processing model called by an automated pipeline, not a chat "
    "assistant. Follow the user's instructions exactly and return only the requested "
    "output: no preamble, no closing remark, no questions back."
)
JSON_INSTRUCTION = (
    " The answer must be a single valid JSON value and nothing else: no Markdown code "
    "fence, no text before or after it."
)


def llm_settings(settings: dict) -> dict:
    """The `llm` block of settings.yaml with its defaults (absent block = Ollama)."""
    cfg = dict(settings.get("llm") or {})
    cfg.setdefault("backend", "ollama")
    cfg.setdefault("claude_model", DEFAULT_CLAUDE_MODEL)
    cfg.setdefault("claude_effort", DEFAULT_CLAUDE_EFFORT)
    cfg.setdefault("timeout_s", DEFAULT_TIMEOUT_S)
    return cfg


def backend(settings: dict) -> str:
    return llm_settings(settings)["backend"]


def model_name(settings: dict, role: str) -> str:
    """
    The model that answers `role` ("filter" or "synthesize"), as shown in logs, the digest
    footer and the audit's pipeline description.
    """
    cfg = llm_settings(settings)
    if cfg["backend"] == "claude_code":
        return cfg["claude_model"]
    return settings["ollama"][f"model_{role}"]


def apply_llm_override(settings: dict, spec: str) -> None:
    """
    Applies the `--llm` command-line option to the loaded settings, in place.
      "ollama"          → local models of settings.yaml
      "claude"          → Claude Code with llm.claude_model
      "claude:<model>"  → Claude Code with this model ("haiku", "opus", "claude-opus-5-5"…)
    Raises ValueError on anything else: a typo must not silently run another backend.
    """
    spec = (spec or "").strip()
    cfg = dict(settings.get("llm") or {})
    if spec == "ollama":
        cfg["backend"] = "ollama"
    elif spec == "claude" or spec.startswith("claude:"):
        cfg["backend"] = "claude_code"
        model = spec.partition(":")[2].strip()
        if spec.startswith("claude:") and not model:
            raise ValueError("--llm claude:<model> needs a model name, e.g. claude:haiku")
        if model:
            cfg["claude_model"] = model
    else:
        raise ValueError(f"--llm must be `ollama`, `claude` or `claude:<model>`, got {spec!r}")
    settings["llm"] = cfg


def chat_model(settings: dict, role: str, **ollama_options):
    """
    The chat model for one call site. `role` is "filter" or "synthesize" (which Ollama model
    to use); `ollama_options` are the ChatOllama options of that call site.
    Both backends return an object whose `.invoke([messages])` gives a message with
    `.content` and `.response_metadata` (prompt_eval_count / eval_count).
    """
    cfg = llm_settings(settings)
    if cfg["backend"] == "claude_code":
        return ClaudeCodeChat(
            model=cfg["claude_model"], effort=cfg["claude_effort"],
            json_mode=ollama_options.get("format") == "json",
            claude_bin=cfg.get("claude_bin") or "claude",
            timeout_s=float(cfg["timeout_s"]))
    # Imported here: the claude_code backend does not need langchain-ollama at all
    from langchain_ollama import ChatOllama
    return ChatOllama(model=settings["ollama"][f"model_{role}"],
                      base_url=settings["ollama"]["base_url"], **ollama_options)


# ═══════════════════════════════════════════════════════════════════════════════
# Separate data per cloud model
# ═══════════════════════════════════════════════════════════════════════════════
#
# Every LLM output is cached in the profile's database and reused by later runs: the
# filter's scores, themes and families, the briefs, the trend-digest summaries, the model
# mentions, the audits — and the archived digests feed the memory of the next ones. A
# Claude run writing into the local database would leave a history nobody can tell apart
# (independent review, 2026-12-02). So a Claude run gets its own database and archive,
# "<profile>--<model>": the local history is never touched, each model has its own course.
#
# On first use that data is SEEDED from the local database: the corpus articles with their
# texts and read verdicts are copied, everything a model produced is wiped, and the model
# redoes the history with `backfill-themes --llm claude:<model>`. Two limits, stated rather
# than hidden (review 2026-12-02):
#   - the corpus only holds the articles the LOCAL filter kept: those it rejected were never
#     stored and cannot be offered to Claude. To soften it, the seen state keeps only the
#     corpus articles: a rejected article that a feed still carries comes back and Claude
#     scores it itself.
#   - the archived digests are NOT copied: their headings would feed the local model's
#     readings into Claude's memory ("already flagged on…"). Claude's memory starts empty.

# What a model produced, wiped from the seed. Columns of articles_corpus, then whole tables.
MODEL_COLUMNS = ("score", "press_release", "brief", "digest_summary", "themes_assessed_at")
MODEL_TABLES = ("article_themes", "themes", "theme_family", "registry_meta",
                "model_rankings", "digest_audits",
                # background notes and the queries behind them were written by a model
                "background_docs")


def data_suffix(settings: dict) -> str:
    """'' for Ollama; '--<model>' (file-name safe) for the Claude backend."""
    cfg = llm_settings(settings)
    if cfg["backend"] != "claude_code":
        return ""
    return "--" + re.sub(r"[^A-Za-z0-9._-]+", "-", str(cfg["claude_model"])).strip("-")


def use_model_data(profile: dict) -> str:
    """
    Points the profile at the data of its LLM backend (profile["paths"]), seeding it on first
    use. Returns a message for the console when it has just been created, else "".
    """
    from trendsonar.paths import profile_paths
    suffix = data_suffix(profile["settings"])
    if not suffix:
        return ""
    base = profile_paths(profile)
    paths = dataclasses.replace(base, data_suffix=suffix)
    profile["paths"] = paths
    name = profile["name"]
    target, source = paths.db(name), base.db(name)
    if target.exists():
        return ""
    target.parent.mkdir(parents=True, exist_ok=True)
    if not source.exists():
        return f"new data for {suffix[2:]}: {target} (no local database to seed it from)"
    seed_model_db(source, target)
    return (f"new data for {suffix[2:]}: {target}, seeded from {source} without anything a "
            f"model produced — run `trendsonar backfill-themes --profile {name} --llm "
            f"claude:{llm_settings(profile['settings'])['claude_model']}` first, or the "
            f"corpus has no score and the digest no history")


def seed_model_db(source, target) -> None:
    """
    Consistent copy (SQLite backup API, safe while another process reads), wipe, then an
    atomic rename. Built in a temporary file: a wipe that fails halfway (locked database,
    full disk) must not leave a target full of local outputs that the next run would take
    for a finished seed and never redo.
    """
    tmp = target.with_name(target.name + f".seeding-{os.getpid()}")
    tmp.unlink(missing_ok=True)
    try:
        with sqlite3.connect(source) as src, sqlite3.connect(tmp) as dst:
            src.backup(dst)
        _wipe_model_outputs(tmp)
        os.replace(tmp, target)
    finally:
        tmp.unlink(missing_ok=True)


def _wipe_model_outputs(db) -> None:
    with sqlite3.connect(db) as conn:
        cols = {r[1] for r in conn.execute("PRAGMA table_info(articles_corpus)")}
        wiped = [c for c in MODEL_COLUMNS if c in cols]
        if wiped:
            conn.execute("UPDATE articles_corpus SET " + ", ".join(f"{c} = NULL" for c in wiped))
        tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        for table in MODEL_TABLES:
            if table in tables:
                conn.execute(f"DELETE FROM {table}")
        # Seen state: only the corpus articles (see the block comment above)
        if {"seen_articles", "articles_corpus"} <= tables:
            conn.execute("DELETE FROM seen_articles WHERE id NOT IN "
                         "(SELECT id FROM articles_corpus)")
    # sqlite3's context manager commits but does not close: closed before the rename
    conn.close()


def claude_available(settings: dict) -> str:
    """'' when the Claude Code binary can be found, otherwise the problem (preflight)."""
    binary = llm_settings(settings).get("claude_bin") or "claude"
    if shutil.which(binary):
        return ""
    return (f"`{binary}` not found — install Claude Code, or set llm.claude_bin to its full "
            f"path (systemd units have a minimal PATH)")


# ═══════════════════════════════════════════════════════════════════════════════
# Claude Code backend
# ═══════════════════════════════════════════════════════════════════════════════

class ClaudeCodeChat:
    """Stands in for ChatOllama: one `claude -p` process per invoke."""

    def __init__(self, model: str, effort: str = DEFAULT_CLAUDE_EFFORT,
                 json_mode: bool = False, claude_bin: str = "claude",
                 timeout_s: float = DEFAULT_TIMEOUT_S):
        self.model = model
        self.effort = effort
        self.json_mode = json_mode
        self.claude_bin = claude_bin
        self.timeout_s = timeout_s

    def command(self) -> list[str]:
        """Command line of one call. Pure, tested as such."""
        system = SYSTEM_PROMPT + (JSON_INSTRUCTION if self.json_mode else "")
        cmd = [
            self.claude_bin, "-p",
            "--output-format", "json",
            "--model", self.model,
            *(["--effort", self.effort] if self.effort else []),
            "--system-prompt", system,
            "--safe-mode",
            "--tools", "",                 # no tool: a text model, like the Ollama one
            "--permission-mode", "dontAsk",
            "--setting-sources", "",
            "--strict-mcp-config",
            "--no-session-persistence",
            "--max-turns", "1",
        ]
        return cmd

    def invoke(self, messages) -> AIMessage:
        """
        Sends the messages' text on stdin (a prompt can be ~100,000 characters: too long
        for a command line) and returns an AIMessage. Any failure raises RuntimeError:
        each call site already treats an exception as "model unavailable".
        """
        prompt = "\n\n".join(_text(m) for m in messages)
        with tempfile.TemporaryDirectory(prefix="trendsonar-llm-") as cwd:
            try:
                done = subprocess.run(self.command(), input=prompt, capture_output=True,
                                      text=True, cwd=cwd, env=claude_env(),
                                      timeout=self.timeout_s)
            except FileNotFoundError as e:
                raise RuntimeError(f"`{self.claude_bin}` not found — install Claude Code, "
                                   f"or set llm.claude_bin to its full path") from e
            except subprocess.TimeoutExpired as e:
                raise RuntimeError(f"claude -p ({self.model}) did not answer within "
                                   f"{self.timeout_s:.0f} s") from e
        if not done.stdout.strip():
            raise RuntimeError(f"claude -p exited with code {done.returncode} without output: "
                               f"{done.stderr.strip()[:300]}")
        text, tok_in, tok_out = parse_output(done.stdout, done.returncode)
        if self.json_mode:
            text = clean_json(text)
        return AIMessage(content=text, response_metadata={
            "model": self.model, "prompt_eval_count": tok_in, "eval_count": tok_out})


def _text(message) -> str:
    content = getattr(message, "content", message)
    if isinstance(content, list):   # LangChain content blocks
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content)


def claude_env() -> dict:
    """Child environment without any API credential, so the subscription login is used."""
    env = dict(os.environ)
    for var in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        env.pop(var, None)
    return env


class ClaudeAnswerError(RuntimeError):
    """
    Claude answered, but not usably for THIS prompt (refusal, cut-off answer). Unlike a lost
    login or a usage limit it says nothing about the next call: the filter treats it as one
    unscored article, not as "model unavailable" — a security write-up refused under
    Claude must not stop the scoring of every article (independent review, 2026-12-02).
    """


def parse_output(stdout: str, returncode: int = 0) -> tuple[str, int, int]:
    """
    Reads the JSON printed by `claude -p --output-format json`: (text, tokens_in,
    tokens_out). Input tokens include cache writes and reads (Claude Code caches the
    prompt). Raises RuntimeError on any failure — usage limit, lost login, refusal, a cut
    answer — with Claude Code's own message, so the run log says which.
    """
    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"claude -p output is not JSON: {stdout[:200]!r}") from e
    if returncode != 0 or data.get("is_error") or data.get("subtype") != "success":
        raise RuntimeError(f"claude -p failed ({data.get('subtype')}): "
                           f"{str(data.get('result') or '')[:300]}")
    stop = data.get("stop_reason")
    if stop in ("refusal", "max_tokens"):
        raise ClaudeAnswerError(f"claude -p answer unusable (stop_reason {stop})")
    usage = data.get("usage") or {}
    tok_in = sum(int(usage.get(k) or 0) for k in
                 ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    return str(data.get("result") or ""), tok_in, int(usage.get("output_tokens") or 0)


_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def clean_json(text: str) -> str:
    """
    What Ollama's JSON mode guarantees by construction, done after the fact: strip a
    Markdown fence, then keep from the first { or [ to the matching last } or ]. A text
    with no JSON in it is returned as is — the caller's parser then reports it unusable.
    """
    text = text.strip()
    fenced = _FENCE.match(text)
    if fenced:
        text = fenced.group(1).strip()
    starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
    if not starts:
        return text
    start = min(starts)
    try:
        # raw_decode stops at the end of the first JSON value: a remark after it that
        # contains braces ("(see {note})") does not get glued onto it
        _, end = json.JSONDecoder().raw_decode(text, start)
        return text[start:end]
    except json.JSONDecodeError:
        end = text.rfind("}" if text[start] == "{" else "]")
        return text[start:end + 1] if end > start else text
