"""
trend_digest (lot 4): one section per counted signal, numbers written by Python, article
numbers global across sections. LLM simulated; corpus in a temporary database.
"""

import sqlite3

import trendsonar.nodes.trend_digest as td
from trendsonar.nodes.filter import _init_corpus_db
from trendsonar.nodes.fulltext import init_fulltext_columns
from trendsonar.paths import Paths

BODY = "text " * 400


class FakeLLM:
    def __init__(self, fail_on=None):
        self.prompts, self.fail_on = [], fail_on

    def invoke(self, messages):
        prompt = messages[0].content
        self.prompts.append(prompt)
        if self.fail_on and self.fail_on in prompt:
            raise ConnectionError("ollama down")
        return type("R", (), {"content": "Explained [1].\n\n**À suivre :** more."})()


def _profile(tmp_path, language="fr"):
    return {"name": "p", "display_name": "P", "language": language,
            "paths": Paths(tmp_path / "c", tmp_path / "d"),
            "prompts": {"filter": {"prompt": "Rate for a local-AI reader.\n\nTitle: {title}"},
                        "themes": {"domain": "local AI"}},
            "settings": {"ollama": {"model_synthesize": "s", "base_url": "u"},
                         "pipeline": {"max_articles_for_synthesis": 50},
                         "digest": {}}}


def _corpus(tmp_path, rows):
    db = tmp_path / "d" / "db" / "p.db"
    _init_corpus_db(db)
    init_fulltext_columns(db)
    with sqlite3.connect(db) as conn:
        for i, source, day in rows:
            conn.execute("INSERT INTO articles_corpus (id, url, title, source, summary, "
                         "published, score, full_text, fetch_status) "
                         "VALUES (?,?,?,?,?,?,?,?,?)",
                         (i, f"https://x/{i}", f"Title {i}", source, "", day, 8.0, BODY, "ok"))


SPIKE = {"kind": "spike", "level": "theme", "label": "Agent identity", "observed": 3,
         "expected": 0.4, "new": False, "curve": [0, 1, 0, 3], "family": None,
         "article_ids": ["c", "b", "a", "old"]}


def _run(tmp_path, monkeypatch, signals, llm=None, language="fr"):
    llm = llm or FakeLLM()
    monkeypatch.setattr(td, "ChatOllama", lambda **kw: llm)
    state = {"run_date": "2026-12-01", "trends": signals, "errors": [], "run_log": [],
             "trends_info": {"facts": 120, "weeks": 13}}
    return td.make_trend_digest_node(_profile(tmp_path, language))(state), llm


def test_section_per_signal_numbers_by_python(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("b", "S2", "2026-11-30"),
                       ("c", "S3", "2026-11-30"), ("old", "S4", "2026-10-01")])
    out, llm = _run(tmp_path, monkeypatch, [SPIKE])
    md = out["digest_md"]
    assert md.startswith("1 signal(s) cette semaine, comptés sur 120 articles")
    assert "## Agent identity" in md
    assert "**3 sources indépendantes cette semaine** (≈ 0.4 attendues" in md
    assert "`·▃·█`" in md and "Explained [1]." in md
    # the model is told the signal, sees full texts numbered from 1, and the older article
    assert "SIGNAL: Agent identity (theme): 3 independent sources" in llm.prompts[0]
    assert "[1] Title c" in llm.prompts[0] and "Title old" in llm.prompts[0]
    assert [a["id"] for a in out["corpus"]] == ["c", "b", "a", "old"]
    assert "SOURCES (4 articles)" in out["digest_html"]
    assert out["run_log"][-1]["node"] == "trend_digest"


def test_numbers_are_global_across_sections(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("b", "S2", "2026-11-30"),
                       ("x", "S5", "2026-11-30")])
    second = {**SPIKE, "label": "Other", "article_ids": ["x"]}
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["b", "a"]}, second])
    assert "[3] Title x" in llm.prompts[1]


def test_nothing_salient(tmp_path, monkeypatch):
    _corpus(tmp_path, [])
    out, llm = _run(tmp_path, monkeypatch, [])
    assert out["digest_md"].startswith("## Rien de saillant cette semaine")
    assert "120 articles étiquetés sur 13 semaines" in out["digest_md"]
    assert llm.prompts == [] and out["corpus"] == []


def test_english_digest(tmp_path, monkeypatch):
    _corpus(tmp_path, [])
    out, _ = _run(tmp_path, monkeypatch, [], language="en")
    assert out["digest_md"].startswith("## Nothing salient this week")


def test_rise_numbers(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    rise = {"kind": "rise", "level": "family", "label": "Edge AI", "observed": 9,
            "share_recent": 0.21, "share_before": 0.09, "curve": [1, 1, 3],
            "article_ids": ["a"], "family": None,
            "themes": [{"label": "facet one"}, {"label": "facet two"}]}
    out, llm = _run(tmp_path, monkeypatch, [rise])
    assert "**21% des sources actives** sur les dernières semaines, contre 9% avant" in out["digest_md"]
    assert "Themes behind it: facet one, facet two" in llm.prompts[0]


def test_failed_section_does_not_kill_the_digest(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("x", "S5", "2026-11-30")])
    other = {**SPIKE, "label": "Other", "article_ids": ["x"]}
    out, _ = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}, other],
                  llm=FakeLLM(fail_on="SIGNAL: Other"))
    assert "Section non rédigée" in out["digest_md"] and "Explained [1]." in out["digest_md"]
    assert any("section 'Other' not written" in e for e in out["errors"])


def test_select_articles_one_per_source_first_then_older():
    rows = {f"r{k}": {"id": f"r{k}", "source": "SAME" if k < 4 else f"S{k}",
                      "published": "2026-11-30", "full_text": BODY} for k in range(8)}
    rows["old1"] = {"id": "old1", "source": "O", "published": "2026-09-01", "full_text": BODY}
    rows["short"] = {"id": "short", "source": "Z", "published": "2026-11-30", "full_text": "x"}
    signal = {"article_ids": [f"r{k}" for k in range(8)] + ["short", "old1"]}
    picked = td.select_articles(signal, rows, 1500, 7)
    ids = [r["id"] for r in picked]
    assert len(ids) == td.ARTICLES_PER_SIGNAL and "short" not in ids and ids[-1] == "old1"
    assert sum(1 for r in picked if r["source"] == "SAME") == 1   # independent sources first


def test_graph_uses_trend_digest_with_the_feature(tmp_path):
    from trendsonar.graph import build_graph
    from trendsonar.config import load_profile
    import yaml
    paths = Paths(tmp_path / "config", tmp_path / "data", "test")
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    paths.settings_file.write_text(yaml.safe_dump({
        "ollama": {"base_url": "http://x", "model_filter": "f", "model_synthesize": "s"},
        "pipeline": {"max_articles_per_source": 8, "max_articles_for_synthesis": 50},
        "delivery": {"method": "file"}}))
    (folder / "profile.yaml").write_text(yaml.safe_dump({"features": ["trends"]}))
    (folder / "prompts.yaml").write_text(yaml.safe_dump(
        {"filter": {"prompt": "Rate {title}"}, "synthesize": {"prompt": "Write {articles}"}}))
    (folder / "sources.yaml").write_text(yaml.safe_dump(
        {"feeds": [{"name": "F", "url": "https://e/rss"}]}))
    edges = {(e.source, e.target)
             for e in build_graph(load_profile("p", paths)).get_graph().edges}
    assert {("filter", "trends"), ("trends", "trend_digest"),
            ("trend_digest", "grounding")} <= edges
    assert not any("brief" in e or "synthesize" in e for e in edges)
