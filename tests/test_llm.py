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


def test_preflight_with_claude_only_checks_the_binary(monkeypatch):
    profile = {"settings": _settings(backend="claude_code", claude_bin="no-such-claude-xyz")}
    # Ollama must not even be asked: it would wait 5 minutes when down
    monkeypatch.setattr("trendsonar.main.wait_for_ollama",
                        lambda url: pytest.fail("Ollama polled with the Claude backend"))
    missing = check_models(profile)
    assert len(missing) == 1 and "no-such-claude-xyz" in missing[0]
    monkeypatch.setattr(llm.shutil, "which", lambda b: "/usr/bin/" + b)
    assert check_models(profile) == []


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
