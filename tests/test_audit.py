"""
Tests for the audit node — the counter-review of the digest by a frontier model.

This node is the only one in the pipeline to depend on an external service. Two
requirements govern it, and these tests lock them in:

  1. It can NEVER prevent the digest from going out. Network failure, missing key,
     unreadable response: the digest goes out intact, with a ⚠️ line in the run report.
  2. It never fails silently — the lesson of the five weeks of empty digests in July.

No network access: the network entry point is injected into the node factory, and
everything else is made of pure functions.
"""

import json
import sqlite3
from pathlib import Path

import pytest

from trendsonar.nodes.audit import (
    CRITERIA,
    _build_audit_prompt,
    _cost_usd,
    _parse_audit,
    _render_audit,
    _source_distribution,
    load_history,
    make_audit_node,
    save_audit,
)

from tests.briefs import READER

# ── Test data ───────────────────────────────────────────────────────────

CORPUS = [
    {"title": "Faille critique dans OpenSSH", "source": "CERT-FR", "summary": "Un résumé.",
     "published": "2026-09-01T08:00:00+00:00", "kind": "news", "url": "https://x.invalid/1"},
    {"title": "Nouveau modèle open-weight", "source": "HackerNews", "summary": "Un autre.",
     "published": "2026-09-02T08:00:00+00:00", "url": "https://x.invalid/2"},
    {"title": "Analyse du marché", "source": "CERT-FR", "summary": "Un troisième.",
     "published": "2026-09-03T08:00:00+00:00", "url": "https://x.invalid/3"},
]

VERDICT = {
    "grounding": 7, "overreach": 4, "representativeness": 6,
    "diversity": 8, "neutrality": 7, "overall": 6,
    "verdict": "Factuel mais généralise trop.",
    "justifications": {"grounding": "Traçable.", "overreach": "Une conclusion sur un article."},
    "contested": ["« l'industrie converge » repose sur un seul article"],
    "missed": ["la sortie de Llama 5"],
}


def _response(payload: dict, before: str = "", after: str = "") -> str:
    """Model response as it arrives: some text, a JSON block, sometimes text after."""
    return f"{before}\n```json\n{json.dumps(payload, ensure_ascii=False)}\n```\n{after}"


def _state(digest_md="# Digest\n\nUn paragraphe.", corpus=None) -> dict:
    """A v2 state after the digest node: no digest_html (send renders from the state)."""
    return {
        "digest_md":   digest_md,
        "corpus":      CORPUS if corpus is None else corpus,
        "run_date":    "2026-09-05",
        "errors":      [],
        "run_log":     [],
    }


def _profile(tmp_path: Path, enabled=True) -> dict:
    return {
        "name": "test",
        "settings": {"audit": {"enabled": enabled, "model": "claude-opus-5",
                               "pricing": {"input_per_mtok": 5.0, "output_per_mtok": 25.0}}},
        "reader": {**READER, "coverage": "Une veille de test."},
    }


# ── Prompt construction ────────────────────────────────────────────────────

class TestPromptConstruction:
    def test_digest_and_corpus_are_present(self):
        p = _build_audit_prompt("# Mon digest\n\nDu texte.", CORPUS)
        assert "Mon digest" in p
        for a in CORPUS:
            assert a["title"] in p

    def test_no_score_and_no_background_in_the_corpus(self):
        """v2 corpus entries have no score and no background flag; the corpus is the
        material of the trends only and the judge is told so."""
        p = _build_audit_prompt("d", CORPUS)
        assert "local score" not in p and "BACKGROUND" not in p
        assert "kind: news" in p
        assert "articles of the trends only" in p

    def test_full_text_is_passed_when_the_article_was_read(self):
        """
        The judge must see what the article says, not only its RSS summary: with summaries
        only, every figure taken from the body of an article looked "not grounded".
        """
        from trendsonar.nodes.audit import _format_corpus
        corpus = [dict(CORPUS[0], brief="Fiche.",
                       full_text="Le corps de l'article cite 42 serveurs touchés.")]
        out = _format_corpus(corpus)
        assert "Full text (article read in full)" in out
        assert "42 serveurs touchés" in out
        assert "Un résumé." not in out           # the summary is replaced, not added

    def test_unread_article_is_labelled_and_keeps_its_summary(self):
        """An article behind a paywall: the judge must know the digest only had the summary."""
        from trendsonar.nodes.audit import _format_corpus
        out = _format_corpus([dict(CORPUS[0], full_text=None)])
        assert "Summary only (no full text available)" in out
        assert "Un résumé." in out

    def test_full_text_is_capped_and_says_so(self):
        from trendsonar.nodes.audit import MAX_FULL_TEXT_CHARS, _format_corpus
        long_text = "x" * (MAX_FULL_TEXT_CHARS + 500)
        out = _format_corpus([dict(CORPUS[0], brief="Fiche.", full_text=long_text)])
        assert "x" * MAX_FULL_TEXT_CHARS in out
        assert "x" * (MAX_FULL_TEXT_CHARS + 1) not in out
        assert f"truncated, stored text is {len(long_text):,} characters" in out

    def test_full_text_without_brief_counts_as_unread(self):
        """
        Same rule as the synthesis: no brief means the synthesis only saw the summary (the
        light model failed while writing briefs). The judge must not be told the article
        was read, or it will blame the digest for facts it never had.
        """
        from trendsonar.nodes.audit import _format_corpus
        out = _format_corpus([dict(CORPUS[0], brief=None, full_text="Le texte complet.")])
        assert "Summary only (no full text available)" in out
        assert "Le texte complet." not in out and "Un résumé." in out

    def test_missing_publication_date_does_not_crash(self):
        from trendsonar.nodes.audit import _format_corpus
        assert "published  " in _format_corpus([dict(CORPUS[0], published=None)])

    def test_source_distribution_is_computed(self):
        d = _source_distribution(CORPUS)
        assert "2 distinct sources for 3 articles" in d
        assert d.index("CERT-FR") < d.index("HackerNews")  # most represented first

    def test_profile_context_is_inserted(self):
        p = _build_audit_prompt("d", CORPUS, "Attention aux CVE non confirmées.")
        assert "Attention aux CVE non confirmées." in p

    def test_without_context_no_empty_section(self):
        assert "Expectations specific" not in _build_audit_prompt("d", CORPUS, "   ")

    def test_judge_is_asked_to_answer_in_the_digest_language(self):
        """
        The verdict and justifications are displayed right under the digest: they must be
        written in the digest's language, whatever the language of the prompt.
        """
        p = _build_audit_prompt("d", CORPUS, language="French")
        assert "in French" in p
        # no language given: no instruction at all (the judge follows the review it reads)
        assert "in French" not in _build_audit_prompt("d", CORPUS)

    def test_five_criteria_are_requested(self):
        p = _build_audit_prompt("d", CORPUS)
        for key, _, _ in CRITERIA:
            assert key in p


# ── Reading the response ─────────────────────────────────────────────────────

class TestResponseReading:
    def test_nominal_response(self):
        r = _parse_audit(_response(VERDICT))
        assert r["overall"] == 6.0
        assert r["verdict"] == "Factuel mais généralise trop."
        assert r["contested"] == VERDICT["contested"]

    def test_text_before_and_after_the_json(self):
        r = _parse_audit(_response(VERDICT, before="Voici mon analyse.", after="J'espère que ça aide."))
        assert r["overall"] == 6.0

    def test_json_without_code_block(self):
        assert _parse_audit(f"Mon avis :\n{json.dumps(VERDICT)}")["grounding"] == 7.0

    def test_last_json_wins(self):
        """
        The instruction asks to end with the JSON. If the model quotes one as an example
        before, the last one is authoritative.
        """
        example = {"grounding": 0, "overall": 0}
        content = f"Par exemple {json.dumps(example)} mais voici mon verdict :\n{json.dumps(VERDICT)}"
        assert _parse_audit(content)["overall"] == 6.0

    def test_out_of_range_ratings_clamped(self):
        r = _parse_audit(_response({**VERDICT, "grounding": 15, "neutrality": -3}))
        assert r["grounding"] == 10.0 and r["neutrality"] == 0.0

    def test_partial_ratings_accepted(self):
        # A missing rating must not invalidate the whole audit
        r = _parse_audit(_response({"overall": 5, "verdict": "Moyen."}))
        assert r["overall"] == 5.0 and r["grounding"] is None

    @pytest.mark.parametrize("content", [
        None, "", "Je ne peux pas évaluer ce digest.",
        '```json\n{"grounding": 7,\n```',          # truncated JSON
        _response({"verdict": "Bien.", "contested": []}),  # no rating
    ])
    def test_unusable_content(self, content):
        assert _parse_audit(content) is None

    def test_booleans_are_not_ratings(self):
        # True equals 1 in Python: without a guard, a "grounding": true would pass for 1/10
        assert _parse_audit(_response({"grounding": True, "overall": 5}))["grounding"] is None


# ── Cost ──────────────────────────────────────────────────────────────────────

class TestCost:
    def test_computation(self):
        # 50,000 input tokens at $5/M + 3,000 output tokens at $25/M
        assert _cost_usd(50_000, 3_000, {"input_per_mtok": 5.0, "output_per_mtok": 25.0}) \
            == pytest.approx(0.25 + 0.075)

    def test_missing_prices_give_zero(self):
        assert _cost_usd(50_000, 3_000, {}) == 0.0

    def test_missing_tokens(self):
        assert _cost_usd(0, 0, {"input_per_mtok": 5.0, "output_per_mtok": 25.0}) == 0.0


# ── Rendering ─────────────────────────────────────────────────────────────────────

class TestRendering:
    def test_rating_and_verdict_appear(self):
        h = _render_audit(VERDICT, {"model": "claude-opus-5"})
        assert "6/10" in h and "Factuel mais généralise trop." in h

    def test_inline_styles_only(self):
        # Gmail strips <style> blocks: everything must be inline
        h = _render_audit(VERDICT, {})
        assert "<style>" not in h and 'style="' in h or "style='" in h

    def test_five_criteria_are_displayed(self):
        h = _render_audit(VERDICT, {})
        for _, label, _ in CRITERIA:
            assert label in h

    def test_contested_passages_and_missed_topics(self):
        """They now live in the full report at the bottom of the email."""
        from trendsonar.nodes.audit import _render_audit_report
        h = _render_audit_report(_parse_audit(_response(VERDICT)))
        assert "l'industrie converge" in h and "Llama 5" in h

    def test_empty_lists_hidden(self):
        h = _render_audit({**VERDICT, "contested": [], "missed": []}, {})
        assert "Contested passages" not in h and "missed" not in h

    def test_survives_missing_fields(self):
        h = _render_audit({"overall": None, "verdict": ""}, {})
        assert "not rated" in h and len(h) > 100

    def test_empty_verdict_renders_nothing(self):
        assert _render_audit({}, {"model": "x"}) == ""

    def test_cost_and_average_appear(self):
        h = _render_audit(VERDICT, {"model": "claude-opus-5", "cost": 0.312,
                                    "average": 6.5, "n_history": 4})
        assert "$0.312" in h and "6.5/10" in h

    def test_disclaimer_on_the_nature_of_the_judgment(self):
        # The reader must know that this verdict is itself produced by a model
        assert "produced by a language model" in _render_audit(VERDICT, {})


# ── Persistence ───────────────────────────────────────────────────────────────

class TestPersistence:
    def test_write_and_read_back(self, tmp_path):
        db = tmp_path / "test.db"
        save_audit(db, "2026-09-05", "test", "claude-opus-5", VERDICT, 100, 20, 0.01)
        save_audit(db, "2026-09-12", "test", "claude-opus-5", {**VERDICT, "overall": 8}, 100, 20, 0.01)
        assert load_history(db, "test") == [8.0, 6.0]   # from most recent to oldest

    def test_full_report_is_kept(self, tmp_path):
        db = tmp_path / "test.db"
        save_audit(db, "2026-09-05", "test", "m", VERDICT, 1, 1, 0.0)
        raw = sqlite3.connect(db).execute("SELECT report_json FROM digest_audits").fetchone()[0]
        assert json.loads(raw)["contested"] == VERDICT["contested"]

    def test_history_isolated_per_profile(self, tmp_path):
        db = tmp_path / "test.db"
        save_audit(db, "2026-09-05", "security", "m", VERDICT, 1, 1, 0.0)
        assert load_history(db, "general-ai") == []

    def test_missing_database_does_not_crash(self, tmp_path):
        assert load_history(tmp_path / "nothing.db", "test") == []


# ── The node ───────────────────────────────────────────────────────────────────

class TestNode:
    def test_nominal_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        node = make_audit_node(_profile(tmp_path),
                               run_audit=lambda s, p, c: (_response(VERDICT), 50_000, 3_000, 5))
        res = node(_state())
        # v2: the node renders nothing, it returns the result and the call's meta
        assert "digest_html" not in res
        assert res["audit"]["overall"] == 6.0
        meta = res["audit_meta"]
        assert meta["model"] == "claude-opus-5" and meta["tokens_in"] == 50_000
        assert meta["tokens_out"] == 3_000 and meta["searches"] == 5
        assert meta["cost"] == pytest.approx(0.325) and meta["subscription"] is True
        assert meta["notes"] == [] and meta["average"] is None and meta["n_history"] == 0
        assert "failure" not in meta
        assert res["run_log"][-1]["icon"] == "🔍"
        assert "$0.325" in res["run_log"][-1]["summary"]
        assert not res.get("errors")
        # what send renders from it
        assert "COUNTER-REVIEW" in _render_audit(res["audit"], meta)

    def test_prompt_sent_to_the_reviewer_names_the_digest_language(self, tmp_path, monkeypatch):
        """The node passes digest_language(profile) to the prompt: "fr" becomes "French"."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        seen = {}

        def spy(system, prompt, cfg):
            seen["prompt"] = prompt
            return _response(VERDICT), 1, 1, 0

        profile = _profile(tmp_path)
        profile["settings"]["digest"] = {"language": "fr"}
        make_audit_node(profile, run_audit=spy)(_state())
        assert "in French" in seen["prompt"]

    def test_unreachable_reviewer(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        def boom(s, p, c):
            raise RuntimeError("connection refused")
        res = make_audit_node(_profile(tmp_path), run_audit=boom)(_state())
        assert "digest_html" not in res and res["audit"] == {}
        assert "connection refused" in res["audit_meta"]["failure"]
        assert any("audit" in e for e in res["errors"])
        assert res["run_log"][-1]["icon"] == "⚠️"

    def test_sdk_missing_before_wiring(self, tmp_path, monkeypatch):
        """The real entry point raises NotImplementedError as long as it is not wired up."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        def not_wired(s, p, c):
            raise NotImplementedError("not wired yet")
        res = make_audit_node(_profile(tmp_path), run_audit=not_wired)(_state())
        assert res["errors"] and "not wired yet" in res["errors"][0]

    def test_unusable_response(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        res = make_audit_node(_profile(tmp_path),
                              run_audit=lambda s, p, c: ("I do not know", 10, 5, 0))(_state())
        assert "unusable" in res["run_log"][-1]["summary"]
        assert "unusable" in res["audit_meta"]["failure"] and res["audit"] == {}
        assert res["errors"] and "digest_html" not in res

    def test_without_digest_no_audit_and_no_error(self, tmp_path, monkeypatch):
        """
        Insufficient corpus or failed generation: there is nothing to judge. This is not an
        audit failure, so nothing must be reported as an error.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        def never(s, p, c):
            raise AssertionError("the reviewer must not be called")
        res = make_audit_node(_profile(tmp_path), run_audit=never)(_state(digest_md="   "))
        assert not res.get("errors")
        assert "skipped" in res["run_log"][-1]["summary"]
        assert res["audit"] == {} and "digest_html" not in res

    def test_a_week_without_trend_skips_the_audit(self, tmp_path, monkeypatch):
        """The digest is the one-line chrome text and the corpus is empty: skipped with a
        run-log line, never an error, and the reviewer is not called."""
        from trendsonar.chrome import CHROME_EN
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        def never(s, p, c):
            raise AssertionError("the reviewer must not be called")
        res = make_audit_node(_profile(tmp_path), run_audit=never)(
            _state(digest_md=CHROME_EN["rp_no_trend"], corpus=[]))
        assert not res.get("errors") and res["audit"] == {}
        assert "no trend" in res["run_log"][-1]["summary"] and "skipped" in res["run_log"][-1]["summary"]
        assert _render_audit(res["audit"], res["audit_meta"]) == ""

    def test_previous_errors_are_kept(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        def boom(s, p, c):
            raise RuntimeError("x")
        state = {**_state(), "errors": ["collect: feed down"]}
        res = make_audit_node(_profile(tmp_path), run_audit=boom)(state)
        assert "collect: feed down" in res["errors"] and len(res["errors"]) == 2

    def test_ratings_are_recorded(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        node = make_audit_node(_profile(tmp_path),
                               run_audit=lambda s, p, c: (_response(VERDICT), 100, 20, 2))
        node(_state())
        db = tmp_path / "data/db/test.db"
        assert db.exists()
        row = sqlite3.connect(db).execute(
            "SELECT overall, tokens_in, cost_usd FROM digest_audits").fetchone()
        assert row[0] == 6.0 and row[1] == 100

    def test_average_appears_on_the_second_audit(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        node = make_audit_node(_profile(tmp_path),
                               run_audit=lambda s, p, c: (_response(VERDICT), 1, 1, 0))
        node(_state())                       # first audit: no history
        res = node(_state())                 # second: the average of the previous one is displayed
        assert res["audit_meta"]["n_history"] == 1 and res["audit_meta"]["average"] == 6.0
        assert "previous audits" in _render_audit(res["audit"], res["audit_meta"])


# ── The real call, simulated ──────────────────────────────────────────────────────

class _Block:
    """Content block as the SDK returns it."""
    def __init__(self, type_, text=""):
        self.type, self.text = type_, text


class _ServerTools:
    def __init__(self, searches):
        self.web_search_requests = searches
        self.web_fetch_requests = 0


class _Usage:
    def __init__(self, tokens_in, tokens_out, searches=0):
        self.input_tokens, self.output_tokens = tokens_in, tokens_out
        # The real SDK exposes this counter: it is the one used for billing
        self.server_tool_use = _ServerTools(searches)


class _Response:
    def __init__(self, blocks, stop_reason="end_turn", tokens_in=100, tokens_out=50, searches=0,
                 stop_details=None):
        self.content, self.stop_reason = blocks, stop_reason
        self.usage = _Usage(tokens_in, tokens_out, searches)
        self.stop_details = stop_details


class _FakeHttpResponse:
    """Minimum required by the SDK exceptions' constructor."""
    def __init__(self, code):
        self.status_code = code
        self.headers = {}
        self.request = None


class _FakeClient:
    """Fake Anthropic client: returns the prepared responses, one after the other."""
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []
        self.messages = self

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self._responses.pop(0)

    def stream(self, **kwargs):
        """Same shape as the SDK: a context manager whose get_final_message() returns the
        response. Goes through create() so that a test can replace create to raise."""
        client = self

        class _Stream:
            def __enter__(self):
                self.response = client.create(**kwargs)
                return self

            def __exit__(self, *exc):
                return False

            def get_final_message(self):
                return self.response

        return _Stream()


@pytest.fixture
def _sdk(monkeypatch):
    """
    Installs a fake `anthropic` module and a dummy key, to exercise the calling mechanics
    without network. The conftest.py circuit breaker stays active: if the code tried a
    real connection, the test would fail loudly.
    """
    import sys, types

    def _install(responses):
        import anthropic as reel
        fake = types.ModuleType("anthropic")
        client = _FakeClient(responses)
        fake.Anthropic = lambda **kw: client
        # The code translates AuthenticationError into an actionable message: the class must exist
        fake.AuthenticationError = reel.AuthenticationError
        monkeypatch.setitem(sys.modules, "anthropic", fake)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
        return client

    return _install


class TestRealCall:
    def test_single_turn_response(self, _sdk):
        from trendsonar.nodes.audit import _run_audit_anthropic
        _sdk([_Response([_Block("text", _response(VERDICT))], tokens_in=48_000, tokens_out=2_900)])
        text, tin, tout, searched = _run_audit_anthropic("sys", "prompt", {})
        assert _parse_audit(text)["overall"] == 6.0
        assert (tin, tout, searched) == (48_000, 2_900, 0)

    def test_web_search_tool_is_declared(self, _sdk):
        from trendsonar.nodes.audit import WEB_SEARCH_TOOL, _run_audit_anthropic
        client = _sdk([_Response([_Block("text", _response(VERDICT))])])
        _run_audit_anthropic("sys", "prompt", {"max_web_searches": 4})
        tool = client.calls[0]["tools"][0]
        assert tool["type"] == WEB_SEARCH_TOOL and tool["max_uses"] == 4

    def test_searches_are_counted(self, _sdk):
        """
        The count comes from usage.server_tool_use, the billing source, and not from the
        content blocks: it is the only way to get an exact cost.
        """
        from trendsonar.nodes.audit import _run_audit_anthropic
        _sdk([_Response([_Block("text", _response(VERDICT))], searches=2)])
        assert _run_audit_anthropic("sys", "p", {})[3] == 2

    def test_usage_without_server_tools(self, _sdk):
        """A model without server tools does not expose this counter: zero, not an error."""
        from trendsonar.nodes.audit import _count_searches
        class _Bare:
            usage = type("u", (), {"input_tokens": 1, "output_tokens": 1})()
        assert _count_searches(_Bare()) == 0

    def test_pause_loop(self, _sdk):
        """
        A long web search pauses the generation. Without resumption, the response would be
        truncated and the audit lost. Tokens accumulate over all turns: counting only the
        last one would underestimate the real cost.
        """
        from trendsonar.nodes.audit import _run_audit_anthropic
        client = _sdk([
            _Response([_Block("text", "Searching...")], stop_reason="pause_turn",
                     tokens_in=1_000, tokens_out=100, searches=1),
            _Response([_Block("text", _response(VERDICT))], tokens_in=2_000, tokens_out=300),
        ])
        text, tin, tout, searched = _run_audit_anthropic("sys", "prompt", {})
        assert len(client.calls) == 2
        assert _parse_audit(text)["overall"] == 6.0
        assert (tin, tout, searched) == (3_000, 400, 1)   # cumulated, not only the last one

    def test_context_is_replayed_after_a_pause(self, _sdk):
        from trendsonar.nodes.audit import _run_audit_anthropic
        client = _sdk([
            _Response([_Block("text", "…")], stop_reason="pause_turn"),
            _Response([_Block("text", _response(VERDICT))]),
        ])
        _run_audit_anthropic("sys", "prompt", {})
        # The second call must replay the prompt AND the model's partial response
        messages = client.calls[1]["messages"]
        assert len(messages) == 2 and messages[1]["role"] == "assistant"

    def test_endless_pause_gives_up(self, _sdk):
        from trendsonar.nodes.audit import MAX_PAUSE_TURNS, _run_audit_anthropic
        _sdk([_Response([_Block("text", "…")], stop_reason="pause_turn")] * (MAX_PAUSE_TURNS + 2))
        with pytest.raises(RuntimeError, match="pause resumptions"):
            _run_audit_anthropic("sys", "prompt", {})

    def test_truncated_response_is_an_explicit_error(self, _sdk):
        """
        Token cap reached: the partial text must not pass for a verdict, and the error says
        which setting to raise — on Claude Opus 5.5 thinking shares the output cap.
        """
        from trendsonar.nodes.audit import _run_audit_anthropic
        _sdk([_Response([_Block("text", '```json\n{"grounding": 7,')], stop_reason="max_tokens",
                        tokens_in=100_000, tokens_out=100_000)])
        with pytest.raises(RuntimeError, match=r"max_tokens=32000.*audit.max_tokens.*\$2\.400 spent"):
            # the cost already incurred is reported: a failed audit is never saved
            _run_audit_anthropic("sys", "p", {"pricing": {"input_per_mtok": 4.0,
                                                          "output_per_mtok": 20.0}})

    def test_refusal_is_an_explicit_error_with_its_category(self, _sdk):
        """A safety refusal comes back as HTTP 200 with stop_reason "refusal": it must not
        be reported as a vague "unusable response"."""
        from trendsonar.nodes.audit import _run_audit_anthropic
        details = type("d", (), {"category": "cyber"})()
        _sdk([_Response([], stop_reason="refusal", stop_details=details)])
        with pytest.raises(RuntimeError, match="declined.*refusal.*cyber"):
            _run_audit_anthropic("sys", "p", {})

    def test_refusal_without_details(self, _sdk):
        from trendsonar.nodes.audit import _run_audit_anthropic
        _sdk([_Response([], stop_reason="refusal")])
        with pytest.raises(RuntimeError, match="category: unspecified"):
            _run_audit_anthropic("sys", "p", {})

    def test_request_shape(self, _sdk):
        """Default model and output cap, explicit effort: Claude Opus 5.5 defaults to
        "medium" effort, and its always-on thinking needs room in max_tokens."""
        from trendsonar.nodes.audit import _run_audit_anthropic
        client = _sdk([_Response([_Block("text", _response(VERDICT))])])
        _run_audit_anthropic("sys", "p", {})
        call = client.calls[0]
        assert call["model"] == "claude-opus-5-5"
        assert call["max_tokens"] == 32_000
        assert call["output_config"] == {"effort": "high"}
        # Sampling parameters return a 400 on API version 2026-10-21 (SDK 2.x)
        assert not {"temperature", "top_p", "top_k", "thinking"} & set(call)

    def test_no_credential_names_both_routes(self, _sdk, monkeypatch):
        """
        The SDK resolves its credential source itself: environment variable or OAuth
        profile created by `ant auth login`. The node must therefore never require the
        variable — that would forbid subscription-plan authentication — and its error
        message must name both routes.
        """
        import anthropic as reel
        from trendsonar.nodes.audit import _run_audit_anthropic

        client = _sdk([])
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)

        def refusal(**kw):
            raise reel.AuthenticationError(
                "invalid x-api-key",
                response=_FakeHttpResponse(401),
                body=None,
            )
        client.create = refusal

        with pytest.raises(RuntimeError) as e:
            _run_audit_anthropic("sys", "prompt", {})
        assert "ant auth login" in str(e.value)
        assert "ANTHROPIC_API_KEY" in str(e.value)
        # Neither route is a claude.ai plan: the message must not suggest it is
        assert "plan" not in str(e.value)

    def test_environment_variable_is_not_required(self, _sdk, monkeypatch):
        """Without ANTHROPIC_API_KEY, the call must still go out: an OAuth profile is enough."""
        from trendsonar.nodes.audit import _run_audit_anthropic
        _sdk([_Response([_Block("text", _response(VERDICT))])])
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        text, *_ = _run_audit_anthropic("sys", "prompt", {})
        assert _parse_audit(text)["overall"] == 6.0

    def test_sdk_missing(self, monkeypatch):
        import builtins
        from trendsonar.nodes.audit import _run_audit_anthropic
        real_import = builtins.__import__

        def without_anthropic(name, *a, **kw):
            if name == "anthropic":
                raise ImportError("No module named 'anthropic'")
            return real_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", without_anthropic)
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-dummy")
        with pytest.raises(RuntimeError, match="uv sync --extra audit"):
            _run_audit_anthropic("sys", "prompt", {})


# ── Reviewer through headless Claude Code (claude_cli backend) ─────────────────

def _cli_json(**over):
    """Shape of `claude -p --output-format json`, from a real run on 2026-11-27."""
    data = {
        "type": "result", "subtype": "success", "is_error": False, "stop_reason": "end_turn",
        "result": _response(VERDICT), "num_turns": 3,
        "usage": {"input_tokens": 20, "cache_creation_input_tokens": 60_000,
                  "cache_read_input_tokens": 5_000, "output_tokens": 9_000,
                  "server_tool_use": {"web_search_requests": 0, "web_fetch_requests": 0}},
        "modelUsage": {"claude-opus-5-5": {"webSearchRequests": 3}},
        "credential_expires_at": "2099-01-01T00:00:00Z",
    }
    data.update(over)
    return json.dumps(data)


class TestClaudeCli:
    def test_command_is_isolated_and_keeps_the_subscription(self):
        """
        Only web search, no settings, hooks, plugins, MCP or CLAUDE.md — and never --bare,
        which reads only ANTHROPIC_API_KEY and would ignore the subscription login.
        """
        from trendsonar.nodes.audit import _claude_cli_command
        cmd = _claude_cli_command("SYSTEM", {"max_web_searches": 6})
        assert cmd[:2] == ["claude", "-p"] and "--bare" not in cmd
        for flag in ("--safe-mode", "--strict-mcp-config", "--no-session-persistence"):
            assert flag in cmd
        assert cmd[cmd.index("--tools") + 1] == "WebSearch"
        assert cmd[cmd.index("--permission-mode") + 1] == "dontAsk"
        assert cmd[cmd.index("--setting-sources") + 1] == ""
        assert cmd[cmd.index("--system-prompt") + 1] == "SYSTEM"
        assert cmd[cmd.index("--model") + 1] == "claude-opus-5-5"
        assert cmd[cmd.index("--effort") + 1] == "high"
        assert cmd[cmd.index("--max-turns") + 1] == "10"

    def test_claude_bin_can_be_a_full_path(self):
        """systemd user units have a minimal PATH: the binary path must be configurable."""
        from trendsonar.nodes.audit import _claude_cli_command
        assert _claude_cli_command("s", {"claude_bin": "/home/x/.local/bin/claude"})[0] == \
            "/home/x/.local/bin/claude"

    def test_api_credentials_are_removed_from_the_child(self, monkeypatch):
        """In -p mode Claude Code always prefers a key: left in place (main.py loads .env),
        it would silently move the bill from the subscription to the API."""
        from trendsonar.nodes.audit import _claude_cli_env
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "tok")
        env = _claude_cli_env()
        assert "ANTHROPIC_API_KEY" not in env and "ANTHROPIC_AUTH_TOKEN" not in env
        assert "PATH" in env

    def test_output_is_parsed(self):
        from trendsonar.nodes.audit import _parse_claude_cli_output
        text, tin, tout, searches, notes = _parse_claude_cli_output(_cli_json(), {})
        assert _parse_audit(text)["overall"] == 6.0
        # cached prompt tokens count: the corpus would otherwise look like 20 tokens
        assert (tin, tout) == (65_020, 9_000)
        assert searches == 3            # from the per-model breakdown, the larger count
        assert notes == []

    def test_failure_reports_claude_code_message(self):
        """Usage limit, expired login…: Claude Code puts the reason in `result`."""
        from trendsonar.nodes.audit import _parse_claude_cli_output
        out = _cli_json(subtype="error_during_execution", is_error=True,
                        result="You've hit your weekly limit")
        with pytest.raises(RuntimeError, match="claude -p failed.*weekly limit"):
            _parse_claude_cli_output(out, {})

    def test_non_zero_exit_code_is_a_failure_even_if_json_says_success(self):
        from trendsonar.nodes.audit import _parse_claude_cli_output
        with pytest.raises(RuntimeError, match="claude -p failed"):
            _parse_claude_cli_output(_cli_json(), {}, returncode=1)

    def test_refusal_and_cut_off(self):
        from trendsonar.nodes.audit import _parse_claude_cli_output
        with pytest.raises(RuntimeError, match="refusal"):
            _parse_claude_cli_output(_cli_json(stop_reason="refusal"), {})
        with pytest.raises(RuntimeError, match="max_tokens"):
            _parse_claude_cli_output(_cli_json(stop_reason="max_tokens"), {})

    def test_not_json(self):
        from trendsonar.nodes.audit import _parse_claude_cli_output
        with pytest.raises(RuntimeError, match="not JSON"):
            _parse_claude_cli_output("Error: something", {})

    def test_login_warning(self):
        from datetime import datetime, timezone
        from trendsonar.nodes.audit import _login_warning
        now = datetime(2026, 12, 18, tzinfo=timezone.utc)
        assert "2026-12-25" in _login_warning("2026-12-25T13:02:56.411Z", now)
        assert "/login" in _login_warning("2026-12-25T13:02:56.411Z", now)
        assert _login_warning("2027-02-01T00:00:00Z", now) == ""
        assert _login_warning(None, now) == "" and _login_warning("garbage", now) == ""

    def test_subprocess_errors_are_explicit(self, monkeypatch):
        import subprocess
        from trendsonar.nodes import audit
        def missing(*a, **kw): raise FileNotFoundError("claude")
        monkeypatch.setattr(subprocess, "run", missing)
        with pytest.raises(RuntimeError, match="audit.claude_bin"):
            audit._run_audit_claude_cli("s", "p", {})
        def slow(*a, **kw): raise subprocess.TimeoutExpired("claude", 900)
        monkeypatch.setattr(subprocess, "run", slow)
        with pytest.raises(RuntimeError, match="did not answer within"):
            audit._run_audit_claude_cli("s", "p", {})

    def test_prompt_goes_through_stdin_from_an_empty_directory(self, monkeypatch, tmp_path):
        """240,000 characters do not fit a command line; and the working directory must not
        be the repo (its CLAUDE.md and .claude/ hooks would load)."""
        import os, subprocess
        from trendsonar.nodes import audit
        seen = {}
        def fake_run(cmd, **kw):
            seen.update(kw, cwd_files=os.listdir(kw["cwd"]))
            return subprocess.CompletedProcess(cmd, 0, stdout=_cli_json(), stderr="")
        monkeypatch.setattr(subprocess, "run", fake_run)
        text, *_ = audit._run_audit_claude_cli("s", "THE PROMPT", {})
        assert seen["input"] == "THE PROMPT" and seen["cwd_files"] == []
        assert "trendsonar-audit-" in seen["cwd"]
        assert _parse_audit(text)["overall"] == 6.0

    def test_empty_output_reports_stderr(self, monkeypatch):
        import subprocess
        from trendsonar.nodes import audit
        monkeypatch.setattr(subprocess, "run", lambda cmd, **kw:
                            subprocess.CompletedProcess(cmd, 2, stdout="", stderr="boom"))
        with pytest.raises(RuntimeError, match="code 2.*boom"):
            audit._run_audit_claude_cli("s", "p", {})

    def test_node_defaults_to_claude_cli_and_reports_notes(self, tmp_path, monkeypatch):
        """Default backend is the subscription; a login-expiry note lands in the errors (the
        email's run report) and the cost is labelled as covered by the subscription."""
        from trendsonar.nodes import audit
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        calls = []
        def fake_cli(system, prompt, cfg):
            calls.append(cfg)
            return _response(VERDICT), 60_000, 9_000, 2, ["login ends soon — run /login"]
        monkeypatch.setattr(audit, "_run_audit_claude_cli", fake_cli)
        node = audit.make_audit_node(_profile(tmp_path))
        res = node(_state())
        assert calls and "audit: login ends soon — run /login" in res["errors"]
        assert res["audit_meta"]["notes"] == ["login ends soon — run /login"]
        assert "covered by the Claude subscription" in _render_audit(res["audit"], res["audit_meta"])
        assert res["run_log"][-1]["summary"].endswith(
            "60 000→9 000 tokens · $0.525 (API list price, billed to the Claude subscription)")

    def test_api_backend_is_still_available(self, tmp_path, monkeypatch):
        from trendsonar.nodes import audit
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        used = []
        monkeypatch.setattr(audit, "_run_audit_anthropic",
                            lambda s, p, c: used.append("api") or (_response(VERDICT), 1, 1, 0))
        profile = _profile(tmp_path)
        profile["settings"]["audit"]["backend"] = "api"
        res = audit.make_audit_node(profile)(_state())
        assert used == ["api"] and res["audit_meta"]["subscription"] is False
        assert "covered by the Claude subscription" not in _render_audit(res["audit"], res["audit_meta"])


    def test_unknown_backend_never_falls_back_to_the_paid_api(self, tmp_path, monkeypatch):
        """A typo must not silently move every audit onto Console billing."""
        from trendsonar.nodes import audit
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        monkeypatch.setattr(audit, "_run_audit_anthropic",
                            lambda *a: pytest.fail("the paid API must not be called"))
        profile = _profile(tmp_path)
        profile["settings"]["audit"]["backend"] = "claude-cli"
        res = audit.make_audit_node(profile)(_state())
        assert any("unknown audit.backend 'claude-cli'" in e for e in res["errors"])
        assert "unknown audit.backend" in res["audit_meta"]["failure"]

    def test_backend_is_saved_with_the_audit(self, tmp_path, monkeypatch):
        import sqlite3
        from trendsonar.nodes import audit
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        monkeypatch.setattr(audit, "_run_audit_claude_cli",
                            lambda *a: (_response(VERDICT), 1, 1, 0, []))
        audit.make_audit_node(_profile(tmp_path))(_state())
        with sqlite3.connect(tmp_path / "data/db/test.db") as conn:
            assert conn.execute("SELECT backend FROM digest_audits").fetchone() == ("claude_cli",)



# ── Detailed report (2026-11-27): explanations, strengths, biases, diagnosis ───────────

DETAILED = {
    "grounding": 5, "overreach": 3, "representativeness": 5, "diversity": 6, "neutrality": 5,
    "overall": 4,
    "verdict": "Prudente en apparence, mais le fil principal est une convergence fabriquée.",
    "top_findings": ["Convergence fabriquée sur quatre textes", "Attributions fausses",
                     "IPO record sous-pondérée", "quatrième de trop"],
    "criteria": {
        "overreach": {"why": "Relie quatre textes sans lien.", "good": "Section écartés honnête.",
                      "missing": "« les fournisseurs vont se retrouver dans les 95 % »",
                      "to_improve": "Exiger un objet commun aux sources."},
        "grounding": "Chiffres exacts, attributions fausses.",
    },
    "strengths": ["La section « Mis de côté » justifie chaque exclusion."],
    "defects": [
        {"passage": "2 millions de canards", "problem": "canaries = canaris", "severity": "low"},
        {"passage": "admission explicite d'OpenAI", "problem": "source anonyme", "severity": "high"},
        {"passage": "x", "problem": "y", "severity": "critical"},
    ],
    "biases": [{"bias": "Thèse gaz", "evidence": "omet les 85 % de renouvelables"}, "biais libre"],
    "diagnosis": [{"symptom": "Convergence forcée", "likely_cause": "La fiche de [12] omet la nuance",
                   "stage": "material", "confidence": "observed",
                   "change": "Fiches plus longues pour les articles cités en tendance",
                   "expected_effect": "Moins de contresens ; coût de contexte"}],
    "missed": ["Correction du Nasdaq"],
}


class TestDetailedReport:
    def test_new_format_is_parsed(self):
        r = _parse_audit(_response(DETAILED))
        assert r["overall"] == 4.0 and len(r["top_findings"]) == 3     # capped at three
        assert r["criteria"]["overreach"]["to_improve"] == "Exiger un objet commun aux sources."
        # a criterion answered as a plain string still counts, as its "why"
        assert r["criteria"]["grounding"]["why"] == "Chiffres exacts, attributions fausses."
        assert r["justifications"]["overreach"] == "Relie quatre textes sans lien."
        assert r["defects"][2]["severity"] == ""          # unknown severity dropped, item kept
        assert r["biases"][1] == {"bias": "biais libre", "evidence": ""}
        assert r["diagnosis"][0]["stage"] == "material"
        assert r["contested"][0] == "2 millions de canards"

    def test_old_format_still_renders(self):
        """Audits stored before 2026-11-27 (justifications + contested) keep rendering."""
        from trendsonar.nodes.audit import _render_audit_report
        r = _parse_audit(_response(VERDICT))
        assert r["criteria"]["grounding"]["why"] == "Traçable."
        assert r["defects"][0]["passage"].startswith("« l'industrie converge »")
        assert "Each rating explained" in _render_audit_report(r)

    def test_summary_shows_top_findings_and_points_to_the_report(self):
        h = _render_audit(_parse_audit(_response(DETAILED)), {})
        assert "To read first" in h and "Convergence fabriquée sur quatre textes" in h
        assert "Relie quatre textes sans lien." in h          # why, in the criteria table
        assert "Full audit report" in h and "bottom of this email" in h
        assert "Exiger un objet commun" not in h              # details stay in the report

    def test_full_report_sections(self):
        from trendsonar.nodes.audit import _render_audit_report
        h = _render_audit_report(_parse_audit(_response(DETAILED)))
        for heading in ("Each rating explained", "What works — to keep", "Defects", "Biases",
                        "Why the pipeline produced this — and what to change",
                        "What the review missed"):
            assert heading in h
        assert h.index("admission explicite") < h.index("canards")   # high before low
        assert "La fiche de [12] omet la nuance" in h and ">Material<" in h and "observed" in h
        assert "/audit-review" in h

    def test_empty_report_renders_nothing(self):
        from trendsonar.nodes.audit import _render_audit_report
        assert _render_audit_report(_parse_audit(_response({"overall": 5}))) == ""

    def test_model_text_is_escaped(self):
        """A quoted passage containing markup must render as text."""
        from trendsonar.nodes.audit import _render_audit_report
        r = _parse_audit(_response({**DETAILED, "verdict": "<b>gras</b> & co",
                                    "strengths": ["<script>x</script>"]}))
        assert "&lt;b&gt;gras&lt;/b&gt; &amp; co" in _render_audit(r, {})
        assert "<script>" not in _render_audit_report(r)

    def test_prompt_carries_how_the_digest_was_made(self):
        corpus = [dict(CORPUS[0], brief="Phrase de la fiche.", full_text="Texte complet long.")]
        p = _build_audit_prompt("d", corpus, instructions="RULES: at most 3 trends",
                                grounding=[{"excerpt": "cette tendance", "n_sources": 1,
                                            "sources": ["The Decoder"]}],
                                figures=[{"excerpt": "42 %", "figures": ["42"], "cited": [3]}])
        assert "Brief given to the writing model: Phrase de la fiche." in p
        assert "RULES: at most 3 trends" in p and "How this review was produced" in p
        assert "1 independent source(s) (The Decoder)" in p and "Figure(s) 42" in p
        assert '"diagnosis"' in p and '"strengths"' in p

    def test_checks_absent_or_clean(self):
        from trendsonar.nodes.audit import _format_checks
        assert _format_checks(None, None) == "Not available for this run."
        assert "Nothing flagged" in _format_checks([], [])
        # v2: no trend-claim check any more, only figures and coverage
        only_figures = _format_checks(None, [], {"figures_checked": 3})
        assert "covered 3 citing line(s)." in only_figures and "Nothing flagged" in only_figures
        assert "Trend claim" not in only_figures

    def test_notes_are_shown_in_the_audit_section(self, tmp_path, monkeypatch):
        from trendsonar.nodes import audit
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        node = audit.make_audit_node(_profile(tmp_path),
                                     run_audit=lambda *a: (_response(DETAILED), 1, 1, 0,
                                                           ["login ends soon"]))
        res = node(_state())
        assert "digest_html" not in res
        assert "⚠️ login ends soon" in _render_audit(res["audit"], res["audit_meta"])
        assert "FULL AUDIT REPORT" in audit._render_audit_report(res["audit"])

    def test_failure_is_visible_in_the_email(self, tmp_path, monkeypatch):
        """send renders from the state: the failure must travel in audit_meta."""
        from trendsonar.nodes import audit
        monkeypatch.chdir(tmp_path)
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        def down(*a): raise RuntimeError("You've hit your weekly limit")
        res = audit.make_audit_node(_profile(tmp_path), run_audit=down)(_state())
        html = _render_audit(res["audit"], res["audit_meta"])
        assert "Counter-review unavailable" in html and "weekly limit" in html
        assert audit._render_audit_report(res["audit"]) == ""


class TestReviewFixes:
    def test_pipeline_description_follows_settings(self):
        """Built from settings.yaml: a model change must be described as it is."""
        from trendsonar.nodes.audit import pipeline_description
        d = " ".join(pipeline_description({
            "ollama": {"model_filter": "small:4b", "model_synthesize": "big:70b"},
            "pipeline": {"min_sources_per_trend": 4, "min_article_chars": 2000}}).split())
        for expected in ("small:4b", "big:70b", "at least 4 distinct sites", "2,000 characters"):
            assert expected in d

    def test_the_judge_is_told_the_summary_focus(self):
        """Otherwise it blames the summariser for a detail the focus ranked lower (2026-12-03)."""
        from trendsonar.nodes.audit import pipeline_description
        d = pipeline_description({}, summary_focus="VRAM and formats")
        assert '"VRAM and formats"' in d and "main point dropped is a defect" in d
        assert "reader looks for" not in pipeline_description({})

    def test_pipeline_description_states_deliberate_leniency(self):
        """Without it the reviewer proposed per-paragraph counting, which CLAUDE.md rejects."""
        from trendsonar.nodes.audit import pipeline_description
        d = " ".join(pipeline_description({}).split())
        assert "when in doubt, the check stays silent" in d
        assert "has no full text are not checked" in d and "respect these choices" in d
        assert "section ON PURPOSE" not in d

    def test_checks_coverage_is_stated(self):
        from trendsonar.nodes.audit import _format_checks
        silent = _format_checks(None, [], {"figures_checked": 0})
        assert "silence proves nothing" in silent
        ok = _format_checks(None, [], {"figures_checked": 7})
        assert "covered 7 citing line(s)." in ok and "Nothing flagged" in ok

    def test_items_answered_as_objects_are_readable(self):
        r = _parse_audit(_response({**VERDICT, "top_findings": [{"title": "A", "detail": "B"}],
                                    "strengths": [{"point": "C"}]}))
        assert r["top_findings"] == ["A — B"] and r["strengths"] == ["C"]


def test_pipeline_description_of_the_v2_pipeline():
    """The judge must know the v2 steps: no filter, theses, similarity, what a trend is."""
    from trendsonar.nodes.audit import pipeline_description
    d = " ".join(pipeline_description(
        {"ollama": {"model_filter": "f:27b", "model_synthesize": "w:27b"}}).split())
    assert "f:27b" in d and "w:27b" in d
    assert "NO relevance filter" in d and "theses" in d and "Similarity" in d
    assert "bge-m3" in d and "BEFORE the week" in d and "at least 3 distinct sites" in d
    assert "word for word" in d and "figure" in d
    assert "ONLY the articles of the trends" in d
    # the removed v1 steps are gone
    for gone in ("theme registry", "SPIKE", "fact of the week", "DOSSIER", "BACKGROUND"):
        assert gone not in d
    # the claude backend names its model for both roles
    c = pipeline_description({"llm": {"backend": "claude_code", "claude_model": "sonnet"}})
    assert "sonnet" in c and "f:27b" not in c


def test_the_judge_gets_the_reader_brief_as_context(tmp_path):
    from trendsonar import reader
    ctx = reader.audit_context({**READER, "coverage": "COVERAGE-LINE"})
    assert ctx.startswith("The reader: a test reader") and "COVERAGE-LINE" in ctx
    assert "cloud-only products" in ctx


# ── the letter, its dossier and the clarity criterion (2026-12-03) ───────────

def test_the_prompt_has_no_dossier_and_rates_clarity():
    p = _build_audit_prompt("## Un fait\n\nTexte [1].", CORPUS)
    assert "dossier" not in p.lower()
    assert '"clarity": 0' in p and "six criteria" in p and "`clarity` is not part of it" in p


def test_clarity_is_stored_and_old_tables_are_migrated(tmp_path):
    import sqlite3
    db = tmp_path / "p.db"
    with sqlite3.connect(db) as conn:            # a table from before the clarity column
        conn.execute("CREATE TABLE digest_audits (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                     "run_date TEXT NOT NULL, profile TEXT NOT NULL, model TEXT, "
                     "grounding REAL, overreach REAL, representativeness REAL, diversity REAL, "
                     "neutrality REAL, overall REAL, verdict TEXT, report_json TEXT, "
                     "tokens_in INTEGER, tokens_out INTEGER, cost_usd REAL, "
                     "created_at TEXT, backend TEXT)")
    save_audit(db, "2026-12-03", "p", "m", {**VERDICT, "clarity": 8}, 1, 1, 0.0)
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT clarity FROM digest_audits").fetchone()[0] == 8


def test_a_reply_rating_only_clarity_is_unusable():
    from trendsonar.nodes.audit import _parse_audit
    assert _parse_audit('```json\n{"clarity": 7}\n```') is None
    parsed = _parse_audit(_response(VERDICT, after='\n{"clarity": 7}'))
    assert parsed is not None and parsed["overall"] == VERDICT["overall"]


def test_clarity_is_said_to_be_outside_the_overall_rating():
    h = _render_audit({**VERDICT, "clarity": 8}, {})
    assert "not in the overall rating" in h
