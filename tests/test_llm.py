"""
Backend switch of the LLM calls (trendsonar/llm.py): Ollama by default, Claude through
headless Claude Code on request. No process is started: subprocess.run is replaced.
"""
import json
import subprocess

import pytest
from langchain_core.messages import HumanMessage

from trendsonar import llm
from trendsonar.config import validate_settings
from trendsonar.main import build_parser, check_models


def _settings(**llm_cfg):
    s = {"ollama": {"base_url": "http://x", "model_filter": "small:9b",
                    "model_synthesize": "big:27b"}}
    if llm_cfg:
        s["llm"] = llm_cfg
    return s


def _cli_json(result="ok", subtype="success", **extra):
    data = {"type": "result", "subtype": subtype, "is_error": subtype != "success",
            "result": result, "stop_reason": "end_turn",
            "usage": {"input_tokens": 3, "cache_creation_input_tokens": 1000,
                      "cache_read_input_tokens": 500, "output_tokens": 42}}
    data.update(extra)
    return json.dumps(data)


# ── choosing the backend ──────────────────────────────────────────────────────

def test_default_backend_is_ollama_with_the_role_model():
    s = _settings()
    assert llm.backend(s) == "ollama"
    assert llm.model_name(s, "filter") == "small:9b"
    assert llm.model_name(s, "synthesize") == "big:27b"
    model = llm.chat_model(s, "synthesize", temperature=0.3, num_ctx=4096)
    assert type(model).__name__ == "ChatOllama" and model.model == "big:27b"


def test_claude_backend_uses_one_model_for_every_role():
    s = _settings(backend="claude_code", claude_model="claude-opus-5-5")
    assert llm.model_name(s, "filter") == llm.model_name(s, "synthesize") == "claude-opus-5-5"
    model = llm.chat_model(s, "filter", format="json", num_ctx=16_384, reasoning=False)
    assert isinstance(model, llm.ClaudeCodeChat)
    assert model.json_mode and model.model == "claude-opus-5-5" and model.effort == "high"
    assert not llm.chat_model(s, "synthesize", num_ctx=32_768).json_mode


@pytest.mark.parametrize("spec, backend, model", [
    ("ollama", "ollama", None),
    ("claude", "claude_code", None),
    ("claude:haiku", "claude_code", "haiku"),
    ("claude:claude-opus-5-5", "claude_code", "claude-opus-5-5"),
])
def test_llm_override(spec, backend, model):
    s = _settings(claude_model="preset")
    llm.apply_llm_override(s, spec)
    assert s["llm"]["backend"] == backend
    assert s["llm"]["claude_model"] == (model or "preset")


@pytest.mark.parametrize("spec", ["claude:", "opus", "claude-code", ""])
def test_llm_override_refuses_anything_else(spec):
    with pytest.raises(ValueError):
        llm.apply_llm_override(_settings(), spec)


def test_settings_validation_rejects_an_unknown_backend(tmp_path):
    s = _settings(backend="claude-cli")
    s.update({"pipeline": {"max_articles_per_source": 1, "max_articles_for_synthesis": 1},
              "delivery": {"method": "file"}})
    problems = validate_settings(s, tmp_path / "settings.yaml")
    assert any("llm.backend" in p for p in problems)
    s["llm"]["backend"] = "claude_code"
    assert validate_settings(s, tmp_path / "settings.yaml") == []


def test_cli_accepts_llm_and_no_collect():
    args = build_parser().parse_args(["run", "--profile", "p", "--llm", "claude:opus",
                                      "--no-collect", "--dry-run"])
    assert args.llm == "claude:opus" and args.no_collect and args.dry_run
    args = build_parser().parse_args(["backfill-themes", "--profile", "p", "--llm", "claude"])
    assert args.llm == "claude"


def test_preflight_with_claude_checks_the_binary_and_never_fails_on_ollama(monkeypatch):
    profile = {"settings": _settings(backend="claude_code", claude_bin="no-such-claude-xyz")}
    polled = []
    monkeypatch.setattr("trendsonar.main.wait_for_ollama", lambda url: polled.append(url))
    missing = check_models(profile)
    assert len(missing) == 1 and "no-such-claude-xyz" in missing[0]
    assert polled == []                      # binary missing: nothing else is waited for
    monkeypatch.setattr(llm.shutil, "which", lambda b: "/usr/bin/" + b)
    # Ollama down (wait returns None) only costs the embeddings: not a missing model
    assert check_models(profile) == [] and polled == ["http://x"]


def test_bad_llm_option_exits_2(monkeypatch, tmp_path, capsys):
    import trendsonar.main as main
    monkeypatch.setattr(main, "load_profile", lambda name, paths: {"settings": _settings()})
    with pytest.raises(SystemExit) as exc:
        main.run("p", llm="gpt-5")
    assert exc.value.code == 2


# ── separate data per cloud model ─────────────────────────────────────────────

def _seed_db(path):
    import sqlite3
    with sqlite3.connect(path) as c:
        c.execute("CREATE TABLE articles_corpus (id TEXT, full_text TEXT, fetch_status TEXT, "
                  "score REAL, brief TEXT, digest_summary TEXT, press_release INT, "
                  "themes_assessed_at TEXT)")
        c.execute("INSERT INTO articles_corpus VALUES ('a', 'text', 'ok', 9, 'b', 's', 1, 'now')")
        c.execute("CREATE TABLE themes (id INT, label TEXT)")
        c.execute("INSERT INTO themes VALUES (1, 'x')")
        c.execute("CREATE TABLE seen_articles (id TEXT)")
        # 'a' is in the corpus; 'rejected' was scored under the threshold by the local filter
        c.execute("INSERT INTO seen_articles VALUES ('a'), ('rejected')")


def test_claude_run_gets_its_own_seeded_data(tmp_path):
    import sqlite3
    from trendsonar.paths import Paths
    paths = Paths(tmp_path / "config", tmp_path / "data")
    paths.db_dir.mkdir(parents=True)
    _seed_db(paths.db("local-ai"))
    (paths.reports("local-ai")).mkdir(parents=True)
    (paths.reports("local-ai") / "2026-11-29.md").write_text("## old")
    profile = {"name": "local-ai", "paths": paths,
               "settings": _settings(backend="claude_code", claude_model="claude-opus-5-5")}

    note = llm.use_model_data(profile)
    new_db = tmp_path / "data" / "db" / "local-ai--claude-opus-5-5.db"
    assert "backfill-themes" in note and profile["paths"].db("local-ai") == new_db
    with sqlite3.connect(new_db) as c:
        # texts and seen state kept, everything a model produced wiped
        assert c.execute("SELECT full_text, fetch_status, score, brief, digest_summary, "
                         "press_release, themes_assessed_at FROM articles_corpus").fetchone() \
            == ("text", "ok", None, None, None, None, None)
        assert c.execute("SELECT count(*) FROM themes").fetchone() == (0,)
        assert c.execute("SELECT count(*) FROM seen_articles").fetchone() == (1,)
    with sqlite3.connect(paths.db("local-ai")) as c:   # the local history is untouched
        assert c.execute("SELECT score, brief FROM articles_corpus").fetchone() == (9, "b")
        assert c.execute("SELECT count(*) FROM seen_articles").fetchone() == (2,)
    # The local digests are not copied: their headings would become Claude's memory
    assert not profile["paths"].reports("local-ai").exists()
    assert not list((tmp_path / "data" / "db").glob("*.seeding-*"))

    # Second run: the model's data is reused as it is, no new seed
    profile["paths"] = paths
    assert llm.use_model_data(profile) == ""


def test_a_seed_that_fails_halfway_leaves_no_target(tmp_path, monkeypatch):
    """A half-wiped copy must never be taken for a finished seed by the next run."""
    src, target = tmp_path / "local.db", tmp_path / "local--m.db"
    _seed_db(src)

    def boom(db):
        raise llm.sqlite3.OperationalError("database is locked")
    monkeypatch.setattr(llm, "_wipe_model_outputs", boom)
    with pytest.raises(llm.sqlite3.OperationalError):
        llm.seed_model_db(src, target)
    assert not target.exists() and not list(tmp_path.glob("*.seeding-*"))


def test_unscored_rows_never_reach_the_writer(tmp_path):
    """Rows of a seeded Claude database that the backfill did not score stay out."""
    from trendsonar.nodes.filter import _init_corpus_db
    from trendsonar.nodes import synthesize as syn
    from trendsonar.nodes import trend_digest as td
    db = tmp_path / "p.db"
    _init_corpus_db(db)
    from trendsonar.nodes.fulltext import init_fulltext_columns
    init_fulltext_columns(db)
    with llm.sqlite3.connect(db) as c:
        for i, score in (("a", 8.0), ("b", None)):
            c.execute("INSERT INTO articles_corpus (id, url, title, source, summary, published, "
                      "score, collected_at, full_text, fetch_status) VALUES "
                      "(?, ?, 'T', ?, 's', date('now'), ?, datetime('now'), ?, 'ok')",
                      (i, f"https://x/{i}", f"S{i}", score, "word " * 400))
    td.init_summary_column(db)
    corpus = list(td._load_rows(db, 1500).values())
    assert [a["id"] for a in corpus] == ["a"]
    # and the formatter itself no longer crashes on a missing score
    assert "Score: ?" in syn._format_articles([{**corpus[0], "score": None}])


def test_ollama_keeps_the_profile_data():
    from trendsonar.paths import Paths
    paths = Paths("c", "d")
    profile = {"name": "p", "paths": paths, "settings": _settings()}
    assert llm.use_model_data(profile) == "" and profile["paths"] is paths
    assert llm.data_suffix(_settings(backend="claude_code", claude_model="opus")) == "--opus"


# ── the claude -p call ────────────────────────────────────────────────────────

def test_command_is_isolated_and_toolless():
    cmd = llm.ClaudeCodeChat("claude-haiku-5-5", effort="high", json_mode=True).command()
    assert cmd[:2] == ["claude", "-p"]
    assert cmd[cmd.index("--model") + 1] == "claude-haiku-5-5"
    assert cmd[cmd.index("--effort") + 1] == "high"
    assert cmd[cmd.index("--tools") + 1] == ""
    assert cmd[cmd.index("--max-turns") + 1] == "1"
    for flag in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
        assert flag in cmd
    assert "JSON" in cmd[cmd.index("--system-prompt") + 1]
    assert "--bare" not in cmd      # --bare ignores the subscription login
    assert "--effort" not in llm.ClaudeCodeChat("m", effort="").command()


def test_invoke_sends_prompt_on_stdin_without_api_keys(monkeypatch):
    seen = {}
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-should-not-leak")

    def fake_run(cmd, input, env, cwd, **kw):
        seen.update(input=input, env=env, cwd=cwd)
        return subprocess.CompletedProcess(cmd, 0, stdout=_cli_json("```json\n{\"score\": 7}\n```"),
                                           stderr="")
    monkeypatch.setattr(llm.subprocess, "run", fake_run)
    answer = llm.ClaudeCodeChat("haiku", json_mode=True).invoke([HumanMessage(content="rate it")])
    assert seen["input"] == "rate it"
    assert "ANTHROPIC_API_KEY" not in seen["env"]
    assert answer.content == '{"score": 7}'
    assert answer.response_metadata["prompt_eval_count"] == 1503
    assert answer.response_metadata["eval_count"] == 42


def test_invoke_failures_raise(monkeypatch):
    def run_with(stdout, code=0):
        monkeypatch.setattr(llm.subprocess, "run", lambda cmd, **kw:
                            subprocess.CompletedProcess(cmd, code, stdout=stdout, stderr="boom"))
        return llm.ClaudeCodeChat("haiku")
    with pytest.raises(RuntimeError, match="usage limit"):
        run_with(_cli_json("usage limit reached", subtype="error_during_execution"), 1).invoke(["x"])
    with pytest.raises(RuntimeError, match="without output"):
        run_with("", 1).invoke(["x"])
    with pytest.raises(RuntimeError, match="refusal"):
        run_with(_cli_json(stop_reason="refusal")).invoke(["x"])

    def missing(cmd, **kw):
        raise FileNotFoundError(cmd[0])
    monkeypatch.setattr(llm.subprocess, "run", missing)
    with pytest.raises(RuntimeError, match="not found"):
        llm.ClaudeCodeChat("haiku").invoke(["x"])


@pytest.mark.parametrize("raw, expected", [
    ('{"a": 1}', '{"a": 1}'),
    ('```json\n{"a": 1}\n```', '{"a": 1}'),
    ('Here it is: {"a": {"b": 2}} done', '{"a": {"b": 2}}'),
    ('[1, 2]', '[1, 2]'),
    ('no json at all', 'no json at all'),
    ('{"score": 7} (see {note})', '{"score": 7}'),
])
def test_clean_json(raw, expected):
    assert llm.clean_json(raw) == expected


def test_no_collect_skips_every_feed(monkeypatch):
    from trendsonar.nodes import collect as col
    monkeypatch.setattr(col, "fetch_feed", lambda *a, **k: pytest.fail("feed read"),
                        raising=False)
    profile = {"sources": [{"name": "A", "url": "http://a"}], "no_collect": True,
               "settings": {"pipeline": {"max_articles_per_source": 5}}}
    out = col.make_collect_node(profile)({"errors": [], "run_log": []})
    assert out["articles_raw"] == [] and "no-collect" in out["run_log"][-1]["summary"]


def test_a_refused_article_does_not_stop_the_filter():
    """A refusal on one article leaves it unscored; scoring of the others goes on."""
    from trendsonar.nodes import filter as flt

    class Refuses:
        def invoke(self, messages):
            raise llm.ClaudeAnswerError("refusal")
    assert flt._invoke(Refuses(), "x").content == ""

    class Down:
        def invoke(self, messages):
            raise RuntimeError("usage limit reached")
    with pytest.raises(flt.LLMUnavailableError):
        flt._invoke(Down(), "x")
