"""Tests of the pure similarity logic (no database, no network, model simulated)."""
import math
import random
import time
from array import array

import pytest

from trendsonar import similarity as sim


def vec(*values):
    """Normalised float32 vector as bytes."""
    norm = math.sqrt(sum(v * v for v in values))
    return array("f", [v / norm for v in values]).tobytes()


def ref(aid, idx=0, v=(1, 0, 0), source=None, published="2026-11-20", kind="news", text=None):
    return {"article_id": aid, "idx": idx, "text": text or f"thesis {aid}/{idx}",
            "vector": vec(*v), "source": source or f"site-{aid}", "published": published,
            "kind": kind, "title": f"Title {aid}", "url": f"https://x/{aid}"}


# ---- candidates ----

def test_candidates_exclude_same_article_and_sort():
    week = [ref("w1", 0, (1, 0, 0))]
    base = [ref("w1", 1, (1, 0, 0)),            # same article: excluded
            ref("a", 0, (1, 0.5, 0)),
            ref("b", 0, (1, 0.1, 0)),
            ref("c", 0, (0, 1, 0))]             # cosine 0: under min
    out = sim.find_candidates(week, base)[("w1", 0)]
    assert [r["article_id"] for r, _ in out] == ["b", "a"]
    assert out[0][1] > out[1][1] >= 0.70


def test_candidates_respect_k_and_week_articles_allowed():
    week = [ref("w1", 0, (1, 0, 0)), ref("w2", 0, (1, 0.01, 0))]
    base = week + [ref(f"o{i}", 0, (1, i * 0.01, 0)) for i in range(5)]
    out = sim.find_candidates(week, base, k=3)
    assert len(out[("w1", 0)]) == 3
    wide = sim.find_candidates(week, base, k=10)[("w1", 0)]
    assert "w2" in [r["article_id"] for r, _ in wide]


def test_candidates_key_present_when_empty():
    assert sim.find_candidates([ref("w", 0)], [ref("a", 0, (0, 1, 0))]) == {("w", 0): []}


# ---- judge messages ----

def test_messages_hold_theses_and_candidates():
    twc = [(ref("w", 0, text="MoE is the target"),
            [(ref("a", 0, source="blog.fr", published="2026-08-01", text="small MoE wins"), 0.9)])]
    msgs = sim.build_judge_messages("Hello", "site", twc, "en")
    assert isinstance(msgs, list)
    body = msgs[0].content
    for needle in ("T1. MoE is the target", "C1.", "blog.fr", "2026-08-01", "small MoE wins",
                   "same_claim", "unrelated", "Hello"):
        assert needle in body


# ---- parse_verdicts ----

PAIRS = [(1, 1), (1, 2), (2, 1)]


def test_parse_fenced_think_and_prose():
    text = ('<think>hmm {x}</think>Here you go:\n```json\n{"verdicts": ['
            '{"thesis": 1, "candidate": 1, "verdict": "Same_Claim"},'
            '{"thesis": 1, "candidate": 2, "verdict": "contrary"},'
            '{"thesis": "2", "candidate": 1, "verdict": "same_object"}]}\n```\nbye')
    assert sim.parse_verdicts(text, PAIRS) == {
        (1, 1): "same_claim", (1, 2): "contrary", (2, 1): "same_object"}


def test_parse_unknown_label_is_unrelated_and_skipped_pairs_are_absent():
    """A judged pair with an unknown label is unrelated; a skipped pair is not judged."""
    text = ('{"verdicts": [{"thesis": 1, "candidate": 1, "verdict": "maybe"}, '
            '"junk", {"thesis": "x"}]}')
    assert sim.parse_verdicts(text, PAIRS) == {PAIRS[0]: "unrelated"}


def test_parse_an_answer_judging_nothing_raises():
    """{} or an empty list is no judgment: raised, so nothing is cached as unrelated."""
    for text in ('{}', '{"verdicts": []}', '{"verdicts": [{"thesis": "T1", "candidate": "C1"}]}'):
        with pytest.raises(sim.SimilarityError):
            sim.parse_verdicts(text, PAIRS)


def test_an_older_press_release_does_not_make_a_trend():
    """The vendor's October release + three outlets this week: no article before the window
    among the counted ones, so no trend."""
    week = [ref("w", source="s1", published="2026-12-02")]
    links = {("w", 0): [(ref("pr", source="vendor", published="2026-10-01",
                             kind="press_release"), 0.9, "same_claim"),
                        (ref("b", source="s2", published="2026-12-01"), 0.9, "same_claim"),
                        (ref("c", source="s3", published="2026-12-03"), 0.9, "same_claim")]}
    [subject] = sim.build_subjects(week, links, "2026-11-28")
    assert subject["sites"] == 3 and not subject["trend"]


def test_parse_no_json_raises():
    with pytest.raises(sim.SimilarityError):
        sim.parse_verdicts("I cannot do that", PAIRS)


# ---- judge_article ----

class FakeLLM:
    def __init__(self, answers):
        self.answers, self.calls = list(answers), 0

    def invoke(self, messages):
        self.calls += 1
        return type("R", (), {"content": self.answers.pop(0)})()


TWC = [(ref("w", 0), [(ref("a", 0), 0.9)])]
GOOD = '{"verdicts": [{"thesis": 1, "candidate": 1, "verdict": "same_claim"}]}'


def test_judge_retry_then_success():
    llm = FakeLLM(["nope", GOOD])
    out = sim.judge_article(llm, {"title": "t", "source": "s"}, TWC, "en")
    assert out == {(1, 1): "same_claim"}
    assert llm.calls == 2


def test_judge_double_failure_raises():
    llm = FakeLLM(["nope", "still nope"])
    with pytest.raises(sim.SimilarityError):
        sim.judge_article(llm, {}, TWC, "en")
    assert llm.calls == 2


# ---- subjects ----

def test_trend_three_sites_one_older():
    w = ref("w", 0, source="s0")
    links = {("w", 0): [(ref("a", 0, source="s1", published="2026-09-01"), 0.9, "same_claim"),
                        (ref("b", 0, source="s2"), 0.8, "same_object"),
                        (ref("c", 0, source="s3"), 0.8, "unrelated")]}
    [s] = sim.build_subjects([w], links, "2026-11-15")
    assert s["sites"] == 3 and s["has_older"] and s["trend"]
    assert s["first"] == "2026-09-01" and set(s["articles"]) == {"w", "a", "b"}
    assert "3 sites" in s["reason"]


def test_not_trend_all_in_window():
    w = ref("w", 0, source="s0")
    links = {("w", 0): [(ref("a", 0, source="s1"), 0.9, "same_claim"),
                        (ref("b", 0, source="s2"), 0.9, "same_claim")]}
    [s] = sim.build_subjects([w], links, "2026-11-15")
    assert not s["trend"] and s["reason"] == "all articles inside the window"


def test_not_trend_two_sites():
    w = ref("w", 0, source="s0")
    links = {("w", 0): [(ref("a", 0, source="s1", published="2026-01-01"), 0.9, "same_claim")]}
    [s] = sim.build_subjects([w], links, "2026-11-15")
    assert not s["trend"] and s["reason"] == "only 2 sites"


def test_press_release_not_a_site_and_same_source_once():
    w = ref("w", 0, source="s0")
    links = {("w", 0): [(ref("a", 0, source="s1", published="2026-01-01"), 0.9, "same_claim"),
                        (ref("a2", 0, source="s1", published="2026-02-01"), 0.9, "same_claim"),
                        (ref("p", 0, source="vendor", kind="press_release",
                             published="2026-03-01"), 0.9, "same_claim")]}
    [s] = sim.build_subjects([w], links, "2026-11-15")
    assert s["sites"] == 2 and not s["trend"]


def test_week_theses_linked_merge():
    w1, w2 = ref("w1", 0, source="s0"), ref("w2", 0, source="s1")
    links = {("w1", 0): [(w2, 0.9, "same_claim"),
                         (ref("a", 0, source="s2", published="2026-01-01"), 0.8, "same_claim")],
             ("w2", 0): [(ref("b", 0, source="s3", published="2026-02-01"), 0.8, "same_claim")]}
    subjects = sim.build_subjects([w1, w2], links, "2026-11-15")
    assert len(subjects) == 1
    assert set(subjects[0]["articles"]) == {"w1", "w2", "a", "b"}
    assert subjects[0]["sites"] == 4


def test_stars_sharing_old_article_do_not_merge():
    w1, w2 = ref("w1", 0, source="s0"), ref("w2", 0, source="s1")
    old = ref("old", 0, source="s9", published="2026-01-01")
    links = {("w1", 0): [(old, 0.9, "same_claim")], ("w2", 0): [(old, 0.9, "same_claim")]}
    assert len(sim.build_subjects([w1, w2], links, "2026-11-15")) == 2


def test_unlinked_not_returned_and_contrary_counted():
    w1, w2 = ref("w1", 0), ref("w2", 0)
    links = {("w1", 0): [(ref("a", 0), 0.9, "unrelated")],
             ("w2", 0): [(ref("b", 0), 0.9, "contrary")]}
    [s] = sim.build_subjects([w1, w2], links, "2026-11-15")
    assert s["theses"] == [("w2", 0)] and s["contrary"] == 1


# ---- rank ----

def test_rank_order_and_cap():
    subs = [{"trend": True, "sites": 3, "first": "2026-01-01", "last": "2026-11-01"},
            {"trend": True, "sites": 5, "first": "2026-10-01", "last": "2026-11-01"},
            {"trend": True, "sites": 3, "first": "2026-06-01", "last": "2026-11-01"},
            {"trend": False, "sites": 9, "first": "", "last": ""},
            {"trend": True, "sites": 4, "first": "2026-10-01", "last": "2026-11-01"}]
    out = sim.rank_trends(subs, max_trends=3)
    assert [s["sites"] for s in out] == [5, 4, 3]
    assert out[2]["first"] == "2026-01-01"          # wider span wins the tie


# ---- performance ----

def test_performance_smoke():
    rnd = random.Random(1)

    def rv():
        return vec(*[rnd.gauss(0, 1) for _ in range(64)])

    base = [{**ref(f"b{i}"), "vector": rv()} for i in range(300)]
    week = [{**ref(f"w{i}"), "vector": rv()} for i in range(50)]
    t0 = time.time()
    out = sim.find_candidates(week, base, min_cosine=0.0)
    assert time.time() - t0 < 2 and len(out) == 50


def test_week_theses_about_the_same_object_only_do_not_merge():
    """Two week theses linked as same_object stay two subjects; same_claim merges them."""
    w1 = ref("w1", source="s1", published="2026-12-02")
    w2 = ref("w2", source="s2", published="2026-12-03")
    old = ref("o", source="s3", published="2026-10-01")
    for verdict, n in (("same_object", 2), ("same_claim", 1)):
        links = {("w1", 0): [(w2, 0.8, verdict), (old, 0.8, "same_claim")],
                 ("w2", 0): [(w1, 0.8, verdict)]}
        assert len(sim.build_subjects([w1, w2], links, "2026-11-28")) == n
