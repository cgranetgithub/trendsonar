"""
The validation step of `trendsonar configure` (trendsonar/validate.py): a sample of real
articles from the profile's feeds, scored by the filter prompt, judged by the user; the
disagreements refine the brief. Network and models are simulated.
"""
import json
from types import SimpleNamespace

import httpx
import yaml

from trendsonar import configure as cf
from trendsonar import validate as va
from trendsonar.paths import resolve
from trendsonar.sources import http_client

from tests.test_configure import FULL_BRIEF, ScriptedIO, assessment


class FilterLLM:
    """Scores an article by its title: {title: score}; anything unlisted gets 2."""

    def __init__(self, scores, subject="the subject"):
        self.scores, self.subject, self.prompts = scores, subject, []

    def invoke(self, messages):
        assert isinstance(messages, list)
        prompt = messages[0].content
        self.prompts.append(prompt)
        title = prompt.split("\nTitle: ", 1)[1].split("\n", 1)[0]
        return SimpleNamespace(content=json.dumps({
            "subject": self.subject, "score": self.scores.get(title, 2),
            "themes": [], "press_release": False}))


class InterviewLLM:
    """The interview model: always the same assessment; records the prompts."""

    def __init__(self, answer):
        self.answer, self.prompts = answer, []

    def invoke(self, messages):
        self.prompts.append(messages[0].content)
        return SimpleNamespace(content=self.answer)


def article(i, source="S", published="2026-12-01"):
    return {"id": str(i), "title": f"Article {i}", "url": f"https://s.example/{i}",
            "source": source, "published": published, "summary": "", "score": 0.0}


def fake_read(articles, min_chars):
    return {"kept": [{**a, "full_text": "text " * 400} for a in articles], "rejected": [],
            "retry": [], "details": [], "counts": {}}


BRIEF = cf.brief_of(FULL_BRIEF)


# ── pure helpers ─────────────────────────────────────────────────────────────

def test_spread_keeps_the_ends_and_the_count():
    assert va.spread(list(range(5)), 10) == [0, 1, 2, 3, 4]
    picked = va.spread(list(range(25)), 10)
    assert len(picked) == 10 and picked[0] == 0 and picked[-1] == 24


def test_numbers_reads_free_answers():
    assert va.numbers("2, 5 et 7", 10) == [2, 5, 7]
    assert va.numbers("12 0 3 3", 10) == [3]
    assert va.numbers("", 10) == []


def test_score_article_uses_the_filter_prompt_and_reads_the_subject():
    llm = FilterLLM({"Article 1": 8}, subject="heat pumps in a dairy")
    score, subject = va.score_article(llm, BRIEF, {**article(1), "full_text": "body"})
    assert (score, subject) == (8, "heat pumps in a dairy")
    assert "(none yet)" in llm.prompts[0]                 # no theme registry touched
    assert BRIEF["signals"][0] in llm.prompts[0]


def test_score_article_falls_back_on_the_plain_score():
    class Broken:
        calls = 0

        def invoke(self, messages):
            Broken.calls += 1
            return SimpleNamespace(content="no json" if Broken.calls == 1 else "7")
    assert va.score_article(Broken(), BRIEF, {**article(1), "full_text": "x"}) == (7.0, "")


def test_sample_interleaves_feeds_and_reports_failures():
    def rss(prefix, n):
        items = "".join(
            f"<item><title>{prefix}{i}</title><link>https://{prefix}.example/{i}</link>"
            f"<pubDate>Tue, 0{i + 1} Dec 2026 10:00:00 GMT</pubDate></item>" for i in range(n))
        return f'<?xml version="1.0"?><rss version="2.0"><channel>{items}</channel></rss>'

    def handler(request):
        if request.url.host == "93.184.216.1":
            return httpx.Response(200, content=rss("a", 5).encode())
        if request.url.host == "93.184.216.2":
            return httpx.Response(200, content=rss("b", 2).encode())
        return httpx.Response(404)
    feeds = [{"name": "A", "url": "https://93.184.216.1/f"},
             {"name": "B", "url": "https://93.184.216.2/f"},
             {"name": "Dead", "url": "https://93.184.216.3/f"}]
    client = http_client(transport=httpx.MockTransport(handler))
    articles, failed = va.sample_articles(feeds, client=client, total=5)
    assert failed == ["Dead"]
    assert [a["source"] for a in articles] == ["A", "B", "A", "B", "A"]
    assert articles[0]["title"] == "a4"                   # newest first within a feed


# ── the step ─────────────────────────────────────────────────────────────────

def test_disagreements_become_one_interview_turn():
    articles = [article(i) for i in range(1, 9)]
    llm = FilterLLM({"Article 1": 9, "Article 2": 8, "Article 3": 7})
    io = ScriptedIO("2", "5", "vendor news is not news")    # unwanted 2, wanted 5, why
    out = va.validate_brief(llm, io, cf.MESSAGES_EN, BRIEF, [{"name": "S", "url": "u"}],
                            1500, fetch=lambda feeds: (articles, []), read=fake_read)
    kept_lines = [line for line in io.said if line.startswith("   ") and "[" in line]
    assert len(kept_lines) == 8                            # 3 kept, 5 rejected shown
    assert "The filter KEPT these" in out["turn"] and "Article 2" in out["turn"]
    assert "REJECTED" in out["turn"] and "vendor news is not news" in out["turn"]
    # kept are numbered 1-3, rejected 4-8 (Article 4…8): number 5 is Article 5
    assert [(a["title"], want) for a, want in out["disputed"]] == [
        ("Article 2", False), ("Article 5", True)]


def test_agreement_returns_nothing():
    io = ScriptedIO("", "")
    out = va.validate_brief(FilterLLM({"Article 1": 9}), io, cf.MESSAGES_EN, BRIEF,
                            [{"name": "S", "url": "u"}], 1500,
                            fetch=lambda feeds: ([article(i) for i in range(1, 7)], []),
                            read=fake_read)
    assert out is None and any("description holds" in line for line in io.said)
    assert any("Few articles pass" in line for line in io.said)      # 1 kept out of 6


def test_too_few_articles_read_stops_without_scoring():
    llm = FilterLLM({})
    out = va.validate_brief(llm, ScriptedIO(), cf.MESSAGES_EN, BRIEF, [], 1500,
                            fetch=lambda feeds: ([article(1)], ["Gone"]), read=fake_read)
    assert out is None and llm.prompts == []


def test_configure_validate_refines_the_brief_and_rechecks(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "settings.yaml").write_text(yaml.safe_dump(
        {"digest": {"language": "en"}, "delivery": {"method": "file"}}))
    paths = resolve(tmp_path)
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    (folder / "reader.yaml").write_text(yaml.safe_dump(BRIEF))
    (folder / "sources.yaml").write_text("feeds: [{name: S, url: 'https://s.example/f'}]\n")
    refined = {**FULL_BRIEF, "noise": ["consumer wellness apps", "vendor product news"]}
    interview = InterviewLLM(assessment(8, brief=refined))
    filt = FilterLLM({"Article 1": 9, "Article 2": 8})
    # language, unwanted "2", wanted none, why, ready (Enter), accept (Enter)
    io = ScriptedIO("", "2", "", "vendor news", "", "")
    code = cf.configure(paths, profile_name="p", io=io, llm=interview, validate_only=True,
                        filter_llm=filt, hooks={
                            "fetch": lambda feeds: ([article(i) for i in range(1, 7)], []),
                            "read": fake_read})
    assert code == 0
    assert "vendor product news" in yaml.safe_load((folder / "reader.yaml").read_text())["noise"]
    assert (folder / "reader.yaml.bak").is_file()
    assert "Disagreements of the reader" in interview.prompts[0]
    assert "Article 2" in interview.prompts[0]
    # the disputed article was scored again with the new brief (still 8: not fixed)
    assert "vendor product news" in filt.prompts[-1]
    assert any("0 of 1 now decided" in line for line in io.said)


def test_configure_validate_needs_feeds(tmp_path):
    config = tmp_path / "config"
    config.mkdir()
    (config / "settings.yaml").write_text(yaml.safe_dump({"digest": {"language": "en"}}))
    paths = resolve(tmp_path)
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    (folder / "reader.yaml").write_text(yaml.safe_dump(BRIEF))
    io = ScriptedIO("")
    assert cf.configure(paths, profile_name="p", io=io, llm=InterviewLLM("{}"),
                        validate_only=True, filter_llm=FilterLLM({})) == 1
    assert any("no feed yet" in line for line in io.said)
