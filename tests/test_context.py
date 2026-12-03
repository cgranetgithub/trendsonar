"""
The background step (trendsonar/context.py, 2026-12-03): pages found by search give the
letter's subjects their context; they are never evidence of a trend. Network, SearXNG and
models are simulated.
"""

import json

import httpx

from trendsonar import context as ctx
from trendsonar.nodes.grounding import check_grounding

PAGE = ("Qwen is a family of large language models developed by Alibaba Cloud. The first "
        "Qwen model was released in 2023. " + "Background text about the family. " * 60)


class FakeLLM:
    """Answers the queries prompt and the notes prompt; counts calls."""

    def __init__(self, notes=None):
        self.calls = []
        self.notes = notes or ("SUMMARY: Qwen is a family of large language models developed "
                               "by Alibaba Cloud; the first model was released in 2023. "
                               + "It is open-weight. " * 12 +
                               "\nPASSAGES:\nThe first Qwen model was released in 2023.")

    def invoke(self, messages):
        assert isinstance(messages, list)
        prompt = messages[0].content
        self.calls.append(prompt)
        if prompt.startswith("You prepare the BACKGROUND"):
            content = json.dumps({"queries": ["Qwen model family Alibaba", "Qwen history"]})
        else:
            content = self.notes
        return type("R", (), {"content": content})()


def _searx(results):
    def handler(request):
        assert request.url.params["categories"] == "general"
        assert "time_range" not in request.url.params
        return httpx.Response(200, json={"results": results})
    return httpx.Client(transport=httpx.MockTransport(handler))


def _read(pages, min_chars):
    return {"kept": [{**p, "full_text": PAGE} for p in pages if "short" not in p["url"]]}


SETTINGS = {"search": {"enabled": True, "base_url": "http://searx", "pause_s": 0},
            "context": {"docs_per_subject": 2}}
RESULTS = [{"url": "https://en.wikipedia.org/wiki/Qwen", "title": "Qwen - Wikipedia"},
           {"url": "https://www.youtube.com/watch?v=x", "title": "video"},
           {"url": "https://short.example/q", "title": "too short"},
           {"url": "https://already.example/a", "title": "an article of the week"},
           {"url": "https://qwenlm.github.io/blog/", "title": "Qwen blog"}]


def test_the_fact_of_the_week_is_the_most_covered_theme():
    arts = [{"id": "n", "title": "Nemotron Bolt", "source": "kingy", "score": 9.0},
            {"id": "i1", "title": "Inkling 2 Mini", "source": "hf", "score": 8.0},
            {"id": "i2", "title": "Run Inkling", "source": "kdnuggets", "score": 8.0},
            {"id": "i3", "title": "Inkling released", "source": "ott", "score": 8.0},
            {"id": "pr", "title": "Inkling PR", "source": "wire", "score": 9.5},
            {"id": "x", "title": "Ternary", "source": "decoder", "score": 9.0}]
    themes = {"i1": "MoE models", "i2": "MoE models", "i3": "MoE models", "pr": "MoE models",
              "n": "Big models", "x": "Ternary"}
    label, chosen = ctx.fact_of_the_week(arts, themes, {"pr"})
    assert label == "MoE models" and {a["id"] for a in chosen} <= {"i1", "i2", "i3", "pr"}
    # without themes: the best-rated article alone
    assert ctx.fact_of_the_week(arts[:2], {}, set()) == ("Nemotron Bolt", [arts[0]])
    assert ctx.fact_of_the_week([], {}, set()) is None


def test_pick_subjects_takes_only_the_fact_of_the_week_on_a_weak_week():
    weak = [{"label": "Open-weight landscape"}]
    group = [{"source": "A", "title": "a"}]
    fact = ("MoE models", [{"title": "Inkling"}])
    assert ctx.pick_subjects(weak, [group], fact, 3) == [fact]
    assert [s for s, _ in ctx.pick_subjects(weak, [group], None, 3)] == ["Open-weight landscape"]


def test_bad_context_settings_fall_back_on_defaults():
    assert ctx.settings_of({"context": True}) == ctx.DEFAULTS
    assert ctx.settings_of({"context": {"max_subjects": "2", "enabled": "no"}}) == \
        {**ctx.DEFAULTS, "max_subjects": 2}


def test_parse_queries_is_lenient_and_bounded():
    assert ctx.parse_queries('{"queries": ["a b", "A  B", "c d", "e f"]}', 2) == ["a b", "c d"]
    assert ctx.parse_queries("not json", 2) == []
    assert ctx.parse_queries('{"queries": "a"}', 2) == []


def test_search_pages_skips_social_and_known_urls():
    found, errors = ctx.search_pages({"base_url": "http://searx", "pause_s": 0}, ["q"],
                                     {"https://already.example/a"}, 5, client=_searx(RESULTS))
    assert [f["url"] for f in found] == ["https://en.wikipedia.org/wiki/Qwen",
                                         "https://short.example/q",
                                         "https://qwenlm.github.io/blog/"]
    assert errors == [] and found[0]["source"]


def test_notes_drop_a_figure_the_page_does_not_hold():
    doc = {"title": "Qwen", "source": "wikipedia.org", "full_text": PAGE}
    assert ctx.write_notes(FakeLLM(notes="SUMMARY: NOTHING\nPASSAGES:"), "Qwen", doc) == ""
    invented = ("SUMMARY: Qwen has 151448 derivatives. " + "Filler sentence. " * 20 +
                "\nPASSAGES:\nThe first Qwen model was released in 2023.\n"
                "Qwen is a family of large language models developed by Alibaba Cloud.")
    notes = ctx.write_notes(FakeLLM(notes=invented), "Qwen", doc)
    assert "151448" not in notes and "released in 2023" in notes


def test_gather_background_reads_notes_and_caches(tmp_path):
    db = tmp_path / "p.db"
    llm = FakeLLM()
    subjects = [("Qwen 3.8", [{"title": "Qwen 3.8 tops the derivatives"}])]
    docs, stats, errors = ctx.gather_background(SETTINGS, db, "2026-12-03", subjects,
                                                {"https://already.example/a"}, 1500, llm,
                                                read=_read, client=_searx(RESULTS))
    assert [d["url"] for d in docs] == ["https://en.wikipedia.org/wiki/Qwen",
                                        "https://qwenlm.github.io/blog/"]
    assert all(d["background"] and d["brief"] and d["full_text"] for d in docs)
    assert stats["docs"] == 2 and stats["queries"] == 2 and errors == []
    # a week later the cache answers: no model call, no search
    llm2 = FakeLLM()
    again, stats2, _ = ctx.gather_background(SETTINGS, db, "2026-12-10", subjects, set(),
                                             1500, llm2, read=_read, client=None)
    assert len(again) == 2 and stats2["cached"] == 2 and llm2.calls == []
    # past refresh_days it searches again
    llm3 = FakeLLM()
    ctx.gather_background(SETTINGS, db, "2027-02-01", subjects, set(), 1500, llm3,
                          read=_read, client=_searx(RESULTS))
    assert llm3.calls


def test_no_search_no_background_and_never_raises(tmp_path):
    off = {"search": {"enabled": False}}
    assert ctx.gather_background(off, tmp_path / "p.db", "2026-12-03", [("s", [])], set(),
                                 1500, FakeLLM())[0] == []

    class Down:
        def invoke(self, messages):
            raise ConnectionError("ollama down")
    docs, _, errors = ctx.gather_background(SETTINGS, tmp_path / "p.db", "2026-12-03",
                                            [("s", [{"title": "t"}])], set(), 1500, Down(),
                                            read=_read, client=_searx(RESULTS))
    assert docs == [] and "background of 's' failed" in errors[0]


def test_background_pages_never_count_as_trend_sources():
    corpus = [{"source": "A", "title": "a", "url": "u1"},
              {"source": "wikipedia.org", "title": "w", "url": "u2", "background": True},
              {"source": "qwenlm.github.io", "title": "q", "url": "u3", "background": True}]
    text = "## X\n\nUne tendance de fond [1][2][3]."
    assert check_grounding(text, corpus, 2)[0]["n_sources"] == 1


def test_press_releases_are_not_background():
    results = [{"url": "https://www.prnewswire.com/news/x", "title": "pr"},
               {"url": "https://Example.org/a", "title": "ok"}]
    found, _ = ctx.search_pages({"base_url": "http://searx", "pause_s": 0,
                                 "exclude_url_patterns": ["prnewswire."],
                                 "exclude_domains": ["EXAMPLE.net"]}, ["q"], set(), 5,
                                client=_searx(results))
    assert [f["title"] for f in found] == ["ok"]


def test_a_failed_search_is_not_cached(tmp_path):
    def down(request):
        return httpx.Response(503)
    db = tmp_path / "p.db"
    subjects = [("Qwen", [{"title": "t"}])]
    docs, _, errors = ctx.gather_background(SETTINGS, db, "2026-12-03", subjects, set(), 1500,
                                            FakeLLM(), read=_read,
                                            client=httpx.Client(transport=httpx.MockTransport(down)))
    assert docs == [] and errors
    llm = FakeLLM()
    docs, _, _ = ctx.gather_background(SETTINGS, db, "2026-12-10", subjects, set(), 1500, llm,
                                       read=_read, client=_searx(RESULTS))
    assert docs and llm.calls                     # searched again, not "nothing" from cache


def test_a_corrupt_cache_row_is_ignored(tmp_path):
    db = tmp_path / "p.db"
    ctx.init_cache(db)
    ctx.save_cache(db, "Qwen", "2026-12-03", ["not a dict", {"title": "no url"}])
    docs, stats, errors = ctx.gather_background(SETTINGS, db, "2026-12-04", [("Qwen", [])],
                                                set(), 1500, FakeLLM())
    assert docs == [] and stats["cached"] == 0 and errors == []


def test_a_claude_run_does_not_inherit_background_notes(tmp_path):
    from trendsonar.llm import MODEL_TABLES
    assert "background_docs" in MODEL_TABLES
