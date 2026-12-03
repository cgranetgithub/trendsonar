"""
trend_digest, hybrid version (2026-12-01): counted signals as the backbone, the profile's own
synthesis prompt, articles given as cached summaries, prompt fitted to the context, numbers
written by Python in a box. LLM simulated; corpus in a temporary database.
"""

import sqlite3

import trendsonar.llm as llm_mod
import trendsonar.nodes.trend_digest as td
from trendsonar.nodes.filter import _init_corpus_db
from trendsonar.nodes.fulltext import init_fulltext_columns
from trendsonar.paths import Paths

from tests.briefs import LOCAL_AI, READER

BODY = "text " * 400
SYNTH = ("You write for a local-AI reader in {language}. {inventory}{rankings}{calendar}"
         "Min {min_sources} sources.\n\nArticles:\n{articles}\n\nWrite.")


class FakeLLM:
    def __init__(self, reply="## La thèse\n\nAnalyse [1].", fail=False):
        self.prompts, self.reply, self.fail = [], reply, fail

    def invoke(self, messages):
        prompt = messages[0].content
        self.prompts.append(prompt)
        if self.fail:
            raise ConnectionError("ollama down")
        if prompt.startswith("Summarise this article"):
            title = prompt.split("Title: ")[1].split("\n")[0]
            return type("R", (), {"content": f"SUMMARY OF {title}. " + "s" * 300})()
        return type("R", (), {"content": self.reply})()


def _profile(tmp_path, features=(), num_ctx=32_768, focus=None):
    # A validated brief always has a focus; without one (focus=None here) the summariser
    # writes exactly the v2 summary, which most tests below rely on
    return {"name": "p", "display_name": "P", "language": "fr", "features": list(features),
            "paths": Paths(tmp_path / "c", tmp_path / "d"),
            "reader": {**READER, "focus": focus or ""},
            "settings": {"ollama": {"model_synthesize": "s", "model_filter": "f",
                                    "base_url": "u", "num_ctx_synthesize": num_ctx},
                         "pipeline": {"max_articles_for_synthesis": 50}, "digest": {}}}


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
    return db



class _Labels:
    """Answers the theme-label translation of chrome.localized_labels."""

    def invoke(self, messages):
        return type("R", (), {"content": '{"Agent identity": "Identité des agents"}'})()


SPIKE = {"kind": "spike", "level": "theme", "label": "Agent identity", "observed": 3,
         "expected": 0.4, "new": False, "curve": [0, 1, 0, 3], "family": None,
         "article_ids": ["c", "b", "a"]}


def _run(tmp_path, monkeypatch, signals, llm=None, real_template=False, **profile_kw):
    llm = llm or FakeLLM()
    monkeypatch.setattr(td, "chat_model", lambda *a, **kw: llm)
    # the theme-label translation (chrome.localized_labels) imports trendsonar.llm's own
    monkeypatch.setattr(llm_mod, "chat_model", lambda *a, **kw: _Labels())
    if not real_template:
        # A short synthesis template keeps these tests about the node's mechanics; the
        # template built from the reader brief is tested in test_reader.py and below
        monkeypatch.setattr(td.reader, "synthesis_template", lambda brief: SYNTH)
    state = {"run_date": "2026-12-01", "trends": signals, "errors": [], "run_log": [],
             "trends_info": {"facts": 120, "weeks": 13}}
    return td.make_trend_digest_node(_profile(tmp_path, **profile_kw))(state), llm


def test_one_synthesis_with_the_profile_prompt_and_summaries(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("b", "S2", "2026-11-30"),
                       ("c", "S3", "2026-11-30"), ("other", "S9", "2026-11-25")])
    out, llm = _run(tmp_path, monkeypatch, [SPIKE])
    synth = [p for p in llm.prompts if p.startswith("You write for a local-AI reader")]
    assert len(synth) == 1                                    # ONE synthesis call
    prompt = synth[0]
    assert "in French" in prompt and "Min 3 sources" in prompt
    assert "COUNTED SIGNALS OF THE WEEK" in prompt
    assert "- Agent identity — spike: 3 independent sources this week" in prompt
    assert "SUMMARY OF Title c" in prompt and BODY not in prompt  # summaries, not raw text
    assert "Title other" in prompt                            # other recent article included
    # the letter alone is checked and audited; the counts are in the dossier, under it
    assert out["digest_md"] == "## La thèse\n\nAnalyse [1]."
    html = out["digest_html"]
    assert html.index("La thèse") < html.index("LES COULISSES DE CETTE LETTRE") \
        < html.index("Ce que le comptage a détecté cette semaine")
    assert "Identité des agents — 3 sources cette semaine, ≈0.4 attendues" in html
    assert td.DOSSIER_SLOT in html
    # the audit sees summary (as brief) and full text
    assert out["corpus"][0]["brief"].startswith("SUMMARY OF") and out["corpus"][0]["full_text"]
    assert "[THE SIGNALS AND ARTICLES WERE HERE" in out["synthesis_instructions"]


def test_summaries_are_cached(tmp_path, monkeypatch):
    db = _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}])
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT digest_summary FROM articles_corpus").fetchone()[0] \
            .startswith(td.SUMMARY_TAG + "SUMMARY OF Title a")
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}])
    assert not any(p.startswith("Summarise this article") for p in llm.prompts)


def test_prompt_is_fitted_to_the_context(tmp_path, monkeypatch):
    """The business-profile mock-up overflowed 32K and came back empty: fit, never overflow."""
    rows = [(f"r{k}", f"S{k}", "2026-11-30") for k in range(12)]
    _corpus(tmp_path, rows)
    signal = {**SPIKE, "article_ids": [f"r{k}" for k in range(4)]}
    out, llm = _run(tmp_path, monkeypatch, [signal], num_ctx=12_000 + 1_000)
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert len(synth) <= 1_000 * td.CHARS_PER_TOKEN or len(out["corpus"]) == 1
    assert len(out["corpus"]) < 12


def test_no_signal_still_writes_from_recent_articles(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    out, llm = _run(tmp_path, monkeypatch, [])
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert "(no signal this week)" in synth
    assert "aucun sujet n'a nettement gagné" in out["digest_html"]


def test_no_corpus_is_shown_not_audited(tmp_path, monkeypatch):
    _corpus(tmp_path, [])
    out, llm = _run(tmp_path, monkeypatch, [])
    assert llm.prompts == [] and out["digest_md"] == ""
    assert "Rien de saillant cette semaine" in out["digest_html"]


def test_model_failure_is_explained_not_audited(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    out, _ = _run(tmp_path, monkeypatch, [SPIKE], llm=FakeLLM(fail=True))
    assert out["digest_md"] == "" and out["run_log"][-1]["icon"] == "❌"
    assert "Digest non rédigé" in out["digest_html"]


def test_inventory_and_rankings_reach_the_prompt(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    monkeypatch.setattr(td, "_local_inventory", lambda settings: "INVENTORY-BLOCK ")
    monkeypatch.setattr(td._rankings, "load_rankings_context", lambda db: "RANKINGS-BLOCK ")
    monkeypatch.setattr(td._rankings, "extract_and_save_rankings", lambda *a: [1, 2])
    out, llm = _run(tmp_path, monkeypatch, [SPIKE],
                    features=("machine_inventory", "model_rankings"))
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert "INVENTORY-BLOCK" in synth and "RANKINGS-BLOCK" in synth
    assert out["run_log"][-1]["node"] == "rankings"


def test_select_articles_one_per_source_first_then_older():
    rows = {f"r{k}": {"id": f"r{k}", "source": "SAME" if k < 4 else f"S{k}",
                      "published": "2026-11-30", "full_text": BODY} for k in range(8)}
    rows["old1"] = {"id": "old1", "source": "O", "published": "2026-09-01", "full_text": BODY}
    rows["short"] = {"id": "short", "source": "Z", "published": "2026-11-30", "full_text": "x"}
    signal = {"article_ids": [f"r{k}" for k in range(8)] + ["short", "old1"]}
    picked = td.select_articles(signal, rows, 1500, 7)
    ids = [r["id"] for r in picked]
    assert len(ids) == td.ARTICLES_PER_SIGNAL and "short" not in ids and ids[-1] == "old1"
    assert sum(1 for r in picked if r["source"] == "SAME") == 1


def test_the_synthesis_prompt_is_built_from_the_reader_brief(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    monkeypatch.setattr(td, "_local_inventory", lambda settings: "INVENTORY-BLOCK")
    out, llm = _run(tmp_path, monkeypatch, [SPIKE], real_template=True,
                    features=("machine_inventory",))
    synth = [p for p in llm.prompts if p.startswith("You write a newsletter")][0]
    assert "for this reader:\na test reader who decides what to try next" in synth
    assert "write everything in French" in synth and "fewer than 3 INDEPENDENT" in synth
    assert "INVENTORY-BLOCK" in synth and "COUNTED SIGNALS OF THE WEEK" in synth
    assert "concrete implication for this reader: does it change" in synth
    assert "NEVER write \"already reported\"" in synth or "No previous digest" in synth
    assert "{" not in synth.split("COUNTED SIGNALS")[0]      # every placeholder filled


def test_graph_always_uses_trend_digest(tmp_path):
    import yaml
    from trendsonar.config import load_profile
    from trendsonar.graph import build_graph
    paths = Paths(tmp_path / "config", tmp_path / "data", "test")
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    paths.settings_file.write_text(yaml.safe_dump({
        "ollama": {"base_url": "http://x", "model_filter": "f", "model_synthesize": "s"},
        "pipeline": {"max_articles_per_source": 8, "max_articles_for_synthesis": 50},
        "delivery": {"method": "file"}}))
    (folder / "profile.yaml").write_text(yaml.safe_dump({"features": []}))
    (folder / "reader.yaml").write_text(yaml.safe_dump(LOCAL_AI, allow_unicode=True))
    (folder / "sources.yaml").write_text(yaml.safe_dump(
        {"feeds": [{"name": "F", "url": "https://e/rss"}]}))
    edges = {(e.source, e.target)
             for e in build_graph(load_profile("p", paths)).get_graph().edges}
    assert {("filter", "trends"), ("trends", "trend_digest"),
            ("trend_digest", "grounding")} <= edges
    assert not any("brief" in e or "synthesize" in e for e in edges)


# ── review fixes (2026-12-01) ───────────────────────────────────────────────

class FlakySummaries(FakeLLM):
    def invoke(self, messages):
        if messages[0].content.startswith("Summarise this article") and "Title b" in messages[0].content:
            self.prompts.append(messages[0].content)
            raise TimeoutError("ollama timeout")
        return super().invoke(messages)


def test_one_failed_summary_does_not_cost_the_digest(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("b", "S2", "2026-11-30")])
    out, _ = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["b", "a"]}],
                  llm=FlakySummaries())
    assert out["digest_md"] and "## La thèse" in out["digest_md"]
    assert any("summary of 'Title b' failed" in e for e in out["errors"])


def test_signal_without_readable_article_is_not_to_be_developed(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["missing"]}])
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert "NO ARTICLE READABLE — do not develop it" in synth


def test_overflow_after_trimming_is_reported(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    out, _ = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}], num_ctx=12_050)
    assert any("expect a degraded digest" in e for e in out["errors"])


def test_failed_week_is_not_archived_as_markdown(tmp_path, monkeypatch):
    """The next digests read archived headings as « already covered »."""
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    _run(tmp_path, monkeypatch, [SPIKE], llm=FakeLLM(fail=True))
    reports = tmp_path / "d" / "reports" / "p"
    assert not list(reports.glob("*.md")) and list(reports.glob("*.html"))


def test_previous_digest_headings_are_not_prompt_context(tmp_path, monkeypatch):
    """Grounding accepts figures from prompt_context: past headings must not be in it."""
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    monkeypatch.setattr(td, "_continuity_block", lambda previous: "\nPAST: Qwen 72B on 24 GB\n")
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}])
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert "PAST: Qwen 72B" in synth                    # the model sees it
    assert "72B" not in out["prompt_context"]           # grounding does not accept it
    assert "PAST: Qwen 72B" in out["synthesis_instructions"]


# --- Summary v2 (2026-12-03): targeted rules, verbatim passages, figures checked ---------

ARTICLE = ("The DaisyRose-27B model reached 79 tok/s on one RTX 3090 at Q4_K_M. "
           "Raon-1 mini reached 122 tok/s on the same card. "
           "The new GPU cache keeps host-memory MoE experts in an LRU cache when pooling "
           "is enabled. " + "filler sentence about nothing. " * 60)


class ScriptedLLM(FakeLLM):
    """Answers the summary prompts from a list, in order; the synthesis as FakeLLM."""
    def __init__(self, summaries):
        super().__init__()
        self.summaries = list(summaries)

    def invoke(self, messages):
        prompt = messages[0].content
        if prompt.startswith("Summarise this article"):
            self.prompts.append(prompt)
            return type("R", (), {"content": self.summaries.pop(0)})()
        return super().invoke(messages)


def _one_article(tmp_path):
    db = _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE articles_corpus SET full_text = ?", (ARTICLE,))
    return db


PROSE = ("DaisyRose-27B reached 79 tok/s on one RTX 3090 at Q4_K_M, and Raon-1 mini 122 "
         "tok/s on the same card, in an independent measurement by a hobbyist. " + "p" * 150)


def test_split_summary_reads_both_labels_even_in_markdown():
    prose, passages = td.split_summary("**SUMMARY:** The prose.\n\n**Passages:**\nOne.\nTwo.")
    assert prose == "The prose." and passages == "One.\nTwo."
    assert td.split_summary("No label at all.") == ("No label at all.", "")
    # "SUMMARY OF ..." is prose, not a label
    assert td.split_summary("SUMMARY OF a thing.")[0] == "SUMMARY OF a thing."


def test_only_verbatim_passages_are_kept(tmp_path, monkeypatch):
    db = _one_article(tmp_path)
    answer = (f"SUMMARY: {PROSE}\nPASSAGES:\n"
              "The new GPU cache keeps host-memory MoE experts in an LRU cache when pooling "
              "is enabled.\n"
              "Experts are kept in host memory by the new cache.\n")          # paraphrase
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                    llm=ScriptedLLM([answer]))
    brief = out["corpus"][0]["brief"]
    assert brief.startswith("DaisyRose-27B reached 79 tok/s")
    assert td.PASSAGES_HEADER in brief and "when pooling is enabled." in brief
    assert "Experts are kept in host memory" not in brief
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT digest_summary FROM articles_corpus").fetchone()[0] \
            == td.SUMMARY_TAG + brief


def test_a_figure_not_in_the_article_is_asked_again(tmp_path, monkeypatch):
    _one_article(tmp_path)
    merged = f"SUMMARY: The 27B models ran at 78-122 tok/s on a 3090. {'p' * 200}\nPASSAGES:\n"
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                    llm=ScriptedLLM([merged, f"SUMMARY: {PROSE}\nPASSAGES:\n"]))
    summary_prompts = [p for p in llm.prompts if p.startswith("Summarise this article")]
    assert len(summary_prompts) == 2 and "NOT in the article: 78" in summary_prompts[1]
    assert out["corpus"][0]["brief"].startswith("DaisyRose-27B reached 79 tok/s")
    assert any("1 asked again for a figure" in e["summary"] for e in out["run_log"])


def test_twice_an_unknown_figure_keeps_only_the_passages(tmp_path, monkeypatch):
    _one_article(tmp_path)
    passage = ("The DaisyRose-27B model reached 79 tok/s on one RTX 3090 at Q4_K_M.\n"
               "Raon-1 mini reached 122 tok/s on the same card.\n"
               "The new GPU cache keeps host-memory MoE experts in an LRU cache when pooling "
               "is enabled.")
    # one sentence, holding the unknown figure: nothing of the prose survives
    bad = f"SUMMARY: The 27B models ran at 78-122 tok/s {'p' * 200}\nPASSAGES:\n{passage}"
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                    llm=ScriptedLLM([bad, bad]))
    brief = out["corpus"][0]["brief"]
    assert brief.startswith(td.PASSAGES_HEADER) and "78-122" not in brief
    assert any("1 reduced to verbatim passages" in e["summary"] for e in out["run_log"])


def test_a_v1_summary_in_the_cache_is_written_again(tmp_path, monkeypatch):
    db = _one_article(tmp_path)
    td.init_summary_column(db)
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE articles_corpus SET digest_summary = 'OLD V1 SUMMARY ' || ?",
                     ("x" * 300,))
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                    llm=ScriptedLLM([f"SUMMARY: {PROSE}\nPASSAGES:\n"]))
    assert "OLD V1" not in out["corpus"][0]["brief"]
    assert any(p.startswith("Summarise this article") for p in llm.prompts)



# --- Summary focus (2026-12-03): what the profile's reader looks for ----------------------

def test_summary_tag_depends_on_the_focus():
    assert td.summary_tag("") == td.SUMMARY_TAG
    a, b = td.summary_tag("VRAM and tok/s"), td.summary_tag("licences")
    assert a != b and a != td.SUMMARY_TAG and a == td.summary_tag("VRAM and tok/s")


def test_the_focus_reaches_the_summariser_as_a_priority_not_a_filter(tmp_path, monkeypatch):
    db = _one_article(tmp_path)
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                    llm=ScriptedLLM([f"SUMMARY: {PROSE}\nPASSAGES:\n"]),
                    focus="runtimes, formats, VRAM")
    prompt = [p for p in llm.prompts if p.startswith("Summarise this article")][0]
    assert "What this reader looks for: runtimes, formats, VRAM" in prompt
    assert "whatever its subject" in prompt              # the article's main point first
    with sqlite3.connect(db) as conn:
        cached = conn.execute("SELECT digest_summary FROM articles_corpus").fetchone()[0]
    assert cached.startswith(td.summary_tag("runtimes, formats, VRAM"))


def test_no_focus_leaves_the_prompt_without_the_block(tmp_path, monkeypatch):
    _one_article(tmp_path)
    _, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                  llm=ScriptedLLM([f"SUMMARY: {PROSE}\nPASSAGES:\n"]))
    prompt = [p for p in llm.prompts if p.startswith("Summarise this article")][0]
    assert "What this reader looks for" not in prompt and "{focus}" not in prompt
    # exactly the v2 prompt: the rules run straight into the passages
    assert "- Use only figures that appear in the article.\n\nPASSAGES: 3 to 6" in prompt


def test_changing_the_focus_writes_the_summaries_again(tmp_path, monkeypatch):
    db = _one_article(tmp_path)
    td.init_summary_column(db)
    with sqlite3.connect(db) as conn:      # a summary cached without focus
        conn.execute("UPDATE articles_corpus SET digest_summary = ?",
                     (td.SUMMARY_TAG + "UNFOCUSED " + "x" * 300,))
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                    llm=ScriptedLLM([f"SUMMARY: {PROSE}\nPASSAGES:\n"]), focus="VRAM")
    assert "UNFOCUSED" not in out["corpus"][0]["brief"]
    assert any(p.startswith("Summarise this article") for p in llm.prompts)


def test_removing_the_focus_writes_the_summaries_again(tmp_path, monkeypatch):
    db = _one_article(tmp_path)
    td.init_summary_column(db)
    with sqlite3.connect(db) as conn:      # a summary cached with a focus
        conn.execute("UPDATE articles_corpus SET digest_summary = ?",
                     (td.summary_tag("VRAM") + "FOCUSED " + "x" * 300,))
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                    llm=ScriptedLLM([f"SUMMARY: {PROSE}\nPASSAGES:\n"]))
    assert "FOCUSED" not in out["corpus"][0]["brief"]
    assert any(p.startswith("Summarise this article") for p in llm.prompts)


def test_a_failed_retry_falls_back_without_caching(tmp_path, monkeypatch):
    db = _one_article(tmp_path)

    class FailingRetry(ScriptedLLM):
        def invoke(self, messages):
            if "NOT in the article" in messages[0].content:
                raise ConnectionError("down")
            return super().invoke(messages)

    bad = f"SUMMARY: The 27B models ran at 78-125 tok/s. {'p' * 200}\nPASSAGES:\n"
    out, _ = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                  llm=FailingRetry([bad]))
    assert out["corpus"][0]["brief"] == ARTICLE[:1_200] and out["digest_md"]
    assert any("summary of 'Title a' failed" in e for e in out["errors"])
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT digest_summary FROM articles_corpus").fetchone()[0] is None


def test_too_short_passages_fall_back_without_caching(tmp_path, monkeypatch):
    db = _one_article(tmp_path)
    bad = (f"SUMMARY: The models ran at 78-125 tok/s {'p' * 200}\nPASSAGES:\n"
           "Raon-1 mini reached 122 tok/s on the same card.")
    out, _ = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                  llm=ScriptedLLM([bad, bad]))
    assert out["corpus"][0]["brief"] == ARTICLE[:1_200]
    assert not any("reduced to verbatim" in e["summary"] and "1 reduced" in e["summary"]
                   for e in out["run_log"])
    with sqlite3.connect(db) as conn:
        assert conn.execute("SELECT digest_summary FROM articles_corpus").fetchone()[0] is None


# ── the letter and its dossier (2026-12-03) ──────────────────────────────────

def test_split_letter_finds_the_marker_and_demotes_dossier_headings():
    letter, dossier = td.split_letter("## Fact\n\nText [1].\n\n**=== DOSSIER ===**\n\n"
                                      "## Fact\n- claim → [1], certain")
    assert letter == "## Fact\n\nText [1]."
    assert dossier == "### Fact\n- claim → [1], certain"      # not a subject for the memory
    assert td.split_letter("## Only a letter") == ("## Only a letter", "")


def test_a_letter_without_dossier_is_sent_with_a_warning(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    out, _ = _run(tmp_path, monkeypatch, [SPIKE])
    assert any("gave no dossier" in e for e in out["errors"])
    assert out["dossier_md"] == "" and "LES COULISSES" in out["digest_html"]


def test_the_dossier_is_kept_out_of_the_checked_letter(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    reply = "## La thèse\n\nAnalyse [1].\n\n=== DOSSIER ===\n\n### La thèse\n- tendance → [1]"
    out, _ = _run(tmp_path, monkeypatch, [SPIKE], llm=FakeLLM(reply=reply))
    assert out["digest_md"] == "## La thèse\n\nAnalyse [1]."
    assert out["dossier_md"] == "### La thèse\n- tendance → [1]"
    assert "tendance → [1]" in out["digest_html"]
    assert not any("dossier" in e for e in out["errors"])
    # the archive keeps both, and only the letter's "## " headings feed the digest memory
    md = (tmp_path / "d" / "reports" / "p").glob("*.md")
    text = next(md).read_text()
    assert "=== DOSSIER ===" in text and "### La thèse" in text


def test_split_letter_tolerates_a_bare_heading_and_a_leading_marker():
    assert td.split_letter("## A\n\nx [1].\n\n### Dossier\n\n- y") == ("## A\n\nx [1].", "- y")
    assert td.split_letter("=== DOSSIER ===\n## A\n\nx [1].") == ("## A\n\nx [1].", "")
    # a line merely mentioning the word is not the marker
    assert td.split_letter("## A\n\nThe dossier of the case [1].")[1] == ""


def test_the_digest_memory_reads_only_the_letter_headings(tmp_path, monkeypatch):
    from trendsonar.nodes.synthesize import _previous_trends
    _corpus(tmp_path, [("a", "S1", "2026-11-29")])
    reply = "## La thèse\n\nAnalyse [1].\n\n=== DOSSIER ===\n\n## Mis de côté\n- rien"
    _run(tmp_path, monkeypatch, [SPIKE], llm=FakeLLM(reply=reply))
    trends = _previous_trends("p", "2026-12-09", reports_dir=tmp_path / "d" / "reports" / "p")
    assert trends == [("2026-12-01", "La thèse")]


def test_background_documents_follow_the_articles(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("b", "S2", "2026-11-30"),
                       ("c", "S3", "2026-11-30")])
    doc = {"title": "Qwen - Wikipedia", "url": "https://en.wikipedia.org/wiki/Qwen",
           "source": "wikipedia.org", "published": "", "full_text": "Qwen is made by Alibaba.",
           "brief": "Qwen is a model family made by Alibaba.", "background": True,
           "subject": "Agent identity", "id": "bg-1"}
    seen = {}

    def fake(settings, db_path, today, subjects, urls, min_chars, llm):
        seen["subjects"] = [s for s, _ in subjects]
        return [doc], {"subjects": 1, "docs": 1, "cached": 0, "queries": 2}, []
    monkeypatch.setattr(td._context, "gather_background", fake)
    out, llm = _run(tmp_path, monkeypatch, [SPIKE])
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert "BACKGROUND DOCUMENTS" in synth
    assert "[4] Qwen - Wikipedia\nSource: wikipedia.org | BACKGROUND" in synth
    assert out["corpus"][-1]["background"] and len(out["corpus"]) == 4
    assert "3 articles analysés" in out["digest_html"]       # background pages not counted
    assert any(e["node"] == "context" for e in out["run_log"])
    assert "contexte" in out["digest_html"]                   # labelled in the sources list
    assert seen["subjects"][0] == "Agent identity"


def test_background_is_trimmed_before_the_articles(tmp_path, monkeypatch):
    """A tight context must never leave a letter written from background pages alone."""
    rows = [(f"r{k}", f"S{k}", "2026-11-30") for k in range(6)]
    _corpus(tmp_path, rows)
    docs = [{"title": f"Wiki {k}", "url": f"https://w.example/{k}", "source": "w.example",
             "published": "", "full_text": "x", "brief": "B" * 3_000, "background": True,
             "subject": "s", "id": f"bg-{k}"} for k in range(6)]
    monkeypatch.setattr(td._context, "gather_background",
                        lambda *a: (list(docs), {"subjects": 1, "docs": 6, "cached": 0,
                                                 "queries": 1}, []))
    out, _ = _run(tmp_path, monkeypatch, [], num_ctx=12_000 + 4_000)
    kinds = [bool(a.get("background")) for a in out["corpus"]]
    assert kinds and not kinds[0] and kinds.count(False) >= 1
    assert kinds.count(True) < 6


def test_a_weak_week_names_the_fact_of_the_week(tmp_path, monkeypatch):
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("other", "S9", "2026-11-25")])
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"], "observed": 2}])
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert "FACT OF THE WEEK" in synth and "] Title other" in synth.split("FACT OF THE WEEK")[1]


def test_a_signal_counted_under_the_threshold_still_gets_a_fact_of_the_week(tmp_path, monkeypatch):
    # three outlets among its articles, but counted at 2 independent sources this week
    _corpus(tmp_path, [("a", "S1", "2026-11-29"), ("b", "S2", "2026-11-30"),
                       ("c", "S3", "2026-11-30"), ("other", "S9", "2026-11-25")])
    out, llm = _run(tmp_path, monkeypatch, [{**SPIKE, "observed": 2}])
    synth = [p for p in llm.prompts if p.startswith("You write")][0]
    assert "FACT OF THE WEEK" in synth
    out, llm = _run(tmp_path, monkeypatch, [SPIKE])               # observed 3: strong
    assert "FACT OF THE WEEK" not in [p for p in llm.prompts if p.startswith("You write")][0]


def test_only_the_sentences_with_an_unknown_figure_are_dropped():
    from trendsonar.nodes.trend_digest import keep_checked_sentences
    source = "Inkling 2 Mini runs at 52 tokens per second on an RTX 3090 with a 4-bit quant."
    prose = ("Inkling 2 Mini, an open-weight model, was tested on an RTX 3090 by an independent "
             "reviewer who measured 52 tokens per second. It reportedly reaches 300 tokens per "
             "second with custom builds. The test used a 4-bit quantisation.")
    kept = keep_checked_sentences(prose, source)
    assert "Inkling 2 Mini" in kept and "52 tokens" in kept and "300" not in kept
    assert keep_checked_sentences("It reaches 300 tokens per second.", source) == ""


def test_a_cached_summary_reduced_to_passages_is_written_again(tmp_path, monkeypatch):
    db = _one_article(tmp_path)
    td.init_summary_column(db)
    tag = td.summary_tag("")
    with sqlite3.connect(db) as conn:
        conn.execute("UPDATE articles_corpus SET digest_summary = ?",
                     (tag + td.PASSAGES_HEADER + '\n"79 tok/s"' + " x" * 150,))
    out, _ = _run(tmp_path, monkeypatch, [{**SPIKE, "article_ids": ["a"]}],
                  llm=ScriptedLLM([f"SUMMARY: {PROSE}\nPASSAGES:\n"]))
    assert not out["corpus"][0]["brief"].startswith(td.PASSAGES_HEADER)
