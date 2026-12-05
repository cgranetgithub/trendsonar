"""Tests of the per-article analysis: prompt, tolerant parsing, checks, retry, embeddings."""
import json

import httpx
import pytest
from langchain_core.messages import HumanMessage

from trendsonar import analysis
from trendsonar.analysis import AnalysisError

TEXT = ("Liquid AI released a new family of small-active mixture-of-experts models. "
        "The authors say these models are becoming the target of local inference on laptops. "
        "On a laptop the model reaches 40 tokens per second in their own benchmark.")
QUOTE = "The authors say these models are becoming the target of local inference on laptops."
ARTICLE = {"title": "Liquid AI ships {MoE} models", "source": "example.com",
           "published": "2026-12-01", "full_text": TEXT}


def answer(**over):
    data = {"summary": "A lab released small MoE models. They run on laptops.",
            "theses": [{"text": "small-active MoE models are becoming the target of local inference",
                        "quote": QUOTE}],
            "themes": ["local inference", "MoE"], "kind": "news"}
    data.update(over)
    return json.dumps(data)


class Resp:
    def __init__(self, content, meta=None):
        self.content = content
        self.response_metadata = meta or {}


class FakeLLM:
    """Returns the queued answers; refuses a bare-string prompt like the Claude backend."""
    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []

    def invoke(self, messages):
        assert isinstance(messages, list) and all(isinstance(m, HumanMessage) for m in messages)
        self.calls.append(messages)
        return Resp(self.answers.pop(0), {"prompt_eval_count": 100, "eval_count": 20})


def test_valid_answer():
    r = analysis.parse_analysis(answer(), TEXT)
    assert r["kind"] == "news" and r["themes"] == ["local inference", "MoE"]
    assert r["theses"][0]["quote_ok"] is True
    assert r["dropped"] == {"summary_sentences": 0, "theses": 0}


@pytest.mark.parametrize("wrap", [
    lambda s: f"Here is the analysis:\n{s}\nHope it helps.",
    lambda s: f"```json\n{s}\n```",
    lambda s: f"<think>{{not json}} hmm</think>{s}",
])
def test_wrapped_answers(wrap):
    assert analysis.parse_analysis(wrap(answer()), TEXT)["theses"]


def test_quote_not_found():
    bad = answer(theses=[{"text": "MoE models run on laptops", "quote": "A sentence never written."}])
    assert analysis.parse_analysis(bad, TEXT)["theses"][0]["quote_ok"] is False


def test_quote_normalisation():
    # typographic apostrophes / spacing differences still verify
    text = "The lab’s   new model is  small enough to run on a laptop today."
    bad = answer(theses=[{"text": "small models run on laptops",
                          "quote": "The lab's new model is small enough to run on a laptop today."}])
    assert analysis.parse_analysis(bad, text)["theses"][0]["quote_ok"] is True


def test_summary_sentence_with_invented_figure_dropped():
    r = analysis.parse_analysis(
        answer(summary="A lab released small MoE models. It reaches 85 tokens per second. "
                       "They run on laptops."), TEXT)
    assert "85" not in r["summary"] and "laptops" in r["summary"]
    assert r["dropped"]["summary_sentences"] == 1


def test_thesis_with_invented_figure_dropped():
    bad = answer(theses=[{"text": "the model beats rivals by 73 percent", "quote": QUOTE},
                         {"text": "MoE models target laptops", "quote": QUOTE}])
    r = analysis.parse_analysis(bad, TEXT)
    assert [t["text"] for t in r["theses"]] == ["MoE models target laptops"]
    assert r["dropped"]["theses"] == 1


def test_theses_capped_and_empty_dropped():
    many = [{"text": f"claim {i}", "quote": QUOTE} for i in range(7)] + [{"text": " ", "quote": ""}]
    r = analysis.parse_analysis(answer(theses=many), TEXT)
    assert len(r["theses"]) == 4


def test_themes_deduplicated_capped():
    r = analysis.parse_analysis(
        answer(themes=["A", "a", "B", "C", "D", "E", "F", 3]), TEXT)
    assert r["themes"] == ["A", "B", "C", "D", "E"]


def test_bad_kind_becomes_news():
    assert analysis.parse_analysis(answer(kind="blog"), TEXT)["kind"] == "news"
    assert analysis.parse_analysis(answer(kind="Research"), TEXT)["kind"] == "research"


def test_errors():
    with pytest.raises(AnalysisError):
        analysis.parse_analysis("no json at all", TEXT)
    with pytest.raises(AnalysisError):
        analysis.parse_analysis(answer(summary="", theses=[]), TEXT)


def test_analyse_retry_then_success():
    llm = FakeLLM("sorry, I cannot", answer())
    r = analysis.analyse_article(ARTICLE, llm, "en", "ctx")
    assert len(llm.calls) == 2
    assert "JSON object only" in llm.calls[1][0].content
    assert (r["tokens_in"], r["tokens_out"]) == (200, 40)


def test_analyse_two_failures_raise():
    with pytest.raises(AnalysisError):
        analysis.analyse_article(ARTICLE, FakeLLM("nope", "still nope"), "en", "ctx")


def test_tokens_default_zero():
    class Bare:
        content = answer()

    class BareLLM:
        def invoke(self, messages):
            return Bare()

    r = analysis.analyse_article(ARTICLE, BareLLM(), "en", "ctx")
    assert (r["tokens_in"], r["tokens_out"]) == (0, 0)


def test_reader_context():
    c = analysis.reader_context({"reader": "An engineer", "domain": "local AI",
                                 "focus": "VRAM fit"})
    assert "An engineer" in c and "local AI" in c and "VRAM fit" in c
    assert analysis.reader_context({})   # never empty


def test_prompt_contains_language_title_and_braces_survive():
    msgs = analysis.build_messages(ARTICLE, "French", "A {weird} reader")
    content = msgs[0].content
    assert isinstance(msgs[0], HumanMessage)
    assert "French" in content and "Liquid AI ships {MoE} models" in content
    assert "A {weird} reader" in content and "{language}" not in content
    long = dict(ARTICLE, full_text="@" * 30_000)
    assert analysis.build_messages(long, "en", "")[0].content.count("@") == analysis.MAX_INPUT_CHARS


def _mock_post(monkeypatch, handler):
    """Route httpx.post through a MockTransport (the suite cuts real sockets)."""
    transport = httpx.MockTransport(handler)
    monkeypatch.setattr(httpx, "post", lambda url, **kw: httpx.Client(
        transport=transport).post(url, **{k: v for k, v in kw.items() if k != "timeout"}))


def test_embed_texts_normalised(monkeypatch):
    _mock_post(monkeypatch, lambda req: httpx.Response(
        200, json={"embeddings": [[3.0, 4.0], [0.0, 2.0]]}))
    vecs = analysis.embed_texts("http://x", "bge-m3", ["a", "b"])
    assert len(vecs) == 2 and all(isinstance(v, bytes) for v in vecs)
    assert analysis.cosine(vecs[0], vecs[0]) == pytest.approx(1.0)
    assert analysis.cosine(vecs[0], vecs[1]) == pytest.approx(0.8)


def test_embed_texts_failure(monkeypatch):
    _mock_post(monkeypatch, lambda req: httpx.Response(500))
    assert analysis.embed_texts("http://x", "bge-m3", ["a"]) is None
    _mock_post(monkeypatch, lambda req: httpx.Response(200, json={"oops": 1}))
    assert analysis.embed_texts("http://x", "bge-m3", ["a"]) is None
    assert analysis.embed_texts("http://x", "bge-m3", []) == []
