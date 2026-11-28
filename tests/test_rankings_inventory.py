"""
Tests for the weighted ranking and the local inventory.

Two defects observed on 2026-09-10 in the local-ai digest, which still talked about
qwen3.6:27b four days after the switch to qwen3.8:27b:

  1. The ranking added up all mentions since the beginning. qwen3.6:27b totalled 24 over
     three months, qwen3.8:27b zero. A recent model could therefore never climb, and the
     digest claimed that "no source challenges qwen3.6:27b at the top".
  2. Nothing told the model what actually runs on the machine. Hence "if you run
     qwen3.6:27b..." addressed to a setup that had changed — written by qwen3.8:27b
     itself.

No network: the inventory is tested with a fake HTTP client.
"""

import sqlite3
from datetime import date, timedelta


from trendsonar.nodes.rankings import (
    RANKING_HALF_LIFE_DAYS,
    init_rankings_db,
    load_rankings_context,
)
from trendsonar.nodes.synthesize import _local_inventory


def _mention(db, model, use_case, days_ago, provenance="corpus"):
    """
    Inserts a mention. `provenance` is 'corpus' by default: only mentions extracted from
    the articles feed the ranking, those inherited from the old extraction from the digest
    are kept but never counted.
    """
    when = (date.today() - timedelta(days=days_ago)).isoformat()
    with sqlite3.connect(db) as conn:
        conn.execute(
            "INSERT INTO model_rankings (date, model, use_case, source, note, provenance) "
            "VALUES (?,?,?,?,?,?)",
            (when, model, use_case, "test", "", provenance),
        )


class TestFreshnessWeighting:
    def test_recent_beats_old_in_volume(self, tmp_path):
        """
        THE case that motivated the change: a recently released model must be able to move
        ahead of an old one accumulating many more mentions, if those are old.
        """
        db = tmp_path / "t.db"
        init_rankings_db(db)
        for _ in range(20):
            _mention(db, "qwen3.6:27b", "general", 90)   # 20 mentions, 3 months ago
        for _ in range(3):
            _mention(db, "qwen3.8:27b", "general", 1)    # 3 mentions, yesterday

        ctx = load_rankings_context(db)
        line = [l for l in ctx.splitlines() if "General analysis" in l][0]
        assert line.index("qwen3.8:27b") < line.index("qwen3.6:27b")

    def test_at_equal_freshness_volume_breaks_the_tie(self, tmp_path):
        db = tmp_path / "t.db"
        init_rankings_db(db)
        for _ in range(5):
            _mention(db, "many", "coding", 2)
        _mention(db, "few", "coding", 2)
        line = [l for l in load_rankings_context(db).splitlines() if "Coding" in l][0]
        assert line.index("many") < line.index("few")

    def test_half_life_is_reasonable(self):
        # Too short: the ranking forgets everything. Too long: back to the raw cumulative count.
        assert 7 <= RANKING_HALF_LIFE_DAYS <= 60

    def test_latest_mention_date_is_displayed(self, tmp_path):
        """
        We show the latest mention rather than a weighted score: a decimal number with no
        unit would teach the model nothing, a date tells it whether the signal is fresh.
        """
        db = tmp_path / "t.db"
        init_rankings_db(db)
        _mention(db, "a-model", "general", 3)
        expected = (date.today() - timedelta(days=3)).isoformat()
        assert expected in load_rankings_context(db)

    def test_block_says_it_is_not_a_quality_judgment(self, tmp_path):
        """
        A frequent mention is not proof of quality: the prompt must say so, so that the
        digest does not present notoriety as a ranking.
        """
        db = tmp_path / "t.db"
        init_rankings_db(db)
        _mention(db, "a-model", "general", 1)
        ctx = load_rankings_context(db)
        assert "NOT a quality judgment" in ctx and "better" in ctx

    def test_mentions_inherited_from_digest_do_not_count(self, tmp_path):
        """
        The 121 entries prior to 2026-09-10 came from the digest, not from the sources.
        Counting them would make the block's label lie, as it announces "what the sources
        are talking about". They are kept as archive, never counted.
        """
        db = tmp_path / "t.db"
        init_rankings_db(db)
        for _ in range(30):
            _mention(db, "old-model", "general", 1, provenance="digest")
        assert load_rankings_context(db) == ""

        _mention(db, "real-signal", "general", 1, provenance="corpus")
        ctx = load_rankings_context(db)
        assert "real-signal" in ctx and "old-model" not in ctx

    def test_empty_or_missing_database(self, tmp_path):
        assert load_rankings_context(tmp_path / "nothing.db") == ""
        db = tmp_path / "empty.db"
        init_rankings_db(db)
        assert load_rankings_context(db) == ""


class TestLocalInventory:
    def _settings(self, base_url="http://ollama.invalid"):
        return {"ollama": {"base_url": base_url, "model_synthesize": "qwen3.8:27b",
                           "model_filter": "qwen3.5:9b"}}

    def _fake_httpx(self, monkeypatch, models=None, exc=None):
        import trendsonar.nodes.synthesize as syn

        class _Resp:
            def raise_for_status(self): pass
            def json(self): return {"models": [{"name": m} for m in (models or [])]}

        class _Client:
            def __init__(self, **kw): pass
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def get(self, url):
                if exc: raise exc
                return _Resp()

        monkeypatch.setattr(syn.httpx, "Client", _Client)

    def test_model_in_service_is_designated_unambiguously(self, monkeypatch):
        """
        Listing the installed models was not enough: on 2026-09-10 the digest wrote
        "today's qwen3.6:27b" while that model was indeed installed, but was no longer the
        one doing the work. The inventory must designate THE model in service.

        The assertions are language-neutral (model names and their order): the wording of
        the inventory lives in synthesize.py.
        """
        self._fake_httpx(monkeypatch, ["qwen3.8:27b", "qwen3.5:9b", "gemma4:26b"])
        txt = _local_inventory(self._settings())
        assert "qwen3.8:27b" in txt and "gemma4:26b" in txt
        # the model in service is announced before the ones merely installed
        assert txt.index("qwen3.8:27b") < txt.index("gemma4:26b")

    def test_example_cites_the_most_confusable_model(self, monkeypatch):
        """
        The misreading example must be credible. Citing an embedding model teaches nothing;
        citing the previous version of the same model targets the error actually made.
        """
        self._fake_httpx(monkeypatch, ["qwen3.8:27b", "qwen3.6:27b", "bge-m3:latest"])
        txt = _local_inventory(self._settings())
        # qwen3.6:27b appears in the installed list AND in the example; bge-m3 only in the list
        assert txt.count("qwen3.6:27b") >= 2
        assert txt.count("bge-m3") == 1

    def test_without_other_installed_model(self, monkeypatch):
        self._fake_httpx(monkeypatch, ["qwen3.8:27b", "qwen3.5:9b"])
        txt = _local_inventory(self._settings())
        assert "qwen3.8:27b" in txt

    def test_unreachable_ollama_returns_nothing(self, monkeypatch, capsys):
        """Better no inventory than an invented one — but say so out loud."""
        self._fake_httpx(monkeypatch, exc=RuntimeError("connection refused"))
        assert _local_inventory(self._settings()) == ""
        assert "⚠️" in capsys.readouterr().out

    def test_no_installed_model(self, monkeypatch, capsys):
        self._fake_httpx(monkeypatch, [])
        assert _local_inventory(self._settings()) == ""
        assert "⚠️" in capsys.readouterr().out

    def test_list_is_sorted(self, monkeypatch):
        # Stable order: two identical runs must produce the same prompt, otherwise
        # Ollama's context cache is invalidated for no reason.
        self._fake_httpx(monkeypatch, ["zeta:1b", "alpha:1b"])
        txt = _local_inventory(self._settings())
        assert txt.index("alpha:1b") < txt.index("zeta:1b")


class TestExtractionFromArticles:
    """
    The extraction reads the ARTICLES, never the digest.

    Until 2026-09-10 it read the digest the pipeline had just written, which had been
    written with the ranking coming from the previous extractions. The loop closed on
    itself: the ranking said qwen3.6:27b, the digest talked about it, the extraction
    recorded new mentions of qwen3.6:27b, the ranking confirmed itself. Three fresh
    mentions were created this way that day, four days after the switch to qwen3.8:27b.
    """

    CORPUS = [
        {"title": "Promising newcomer", "source": "Hugging Face Blog",
         "summary": "Tests show that new-model outperforms its competitors."},
        {"title": "Runtimes comparison", "source": "vLLM Blog",
         "summary": "A benchmark of local inference engines."},
    ]

    class _FakeLLM:
        def __init__(self):
            self.received = None

        def invoke(self, messages):
            from types import SimpleNamespace
            self.received = messages[0].content
            return SimpleNamespace(content='[]')

    def test_prompt_contains_the_articles(self, tmp_path):
        from trendsonar.nodes.rankings import extract_and_save_rankings, init_rankings_db
        db = tmp_path / "t.db"; init_rankings_db(db)
        llm = self._FakeLLM()
        extract_and_save_rankings(self.CORPUS, db, "2026-09-10", llm)
        assert "Promising newcomer" in llm.received
        assert "Hugging Face Blog" in llm.received

    def test_prompt_contains_no_digest(self, tmp_path):
        """Safeguard against a regression: no pipeline prose in the input."""
        from trendsonar.nodes.rankings import extract_and_save_rankings, init_rankings_db
        db = tmp_path / "t.db"; init_rankings_db(db)
        llm = self._FakeLLM()
        extract_and_save_rankings(self.CORPUS, db, "2026-09-10", llm)
        assert "Digest:" not in llm.received
        assert "Articles:" in llm.received

    def test_empty_corpus_does_not_call_the_llm(self, tmp_path):
        from trendsonar.nodes.rankings import extract_and_save_rankings, init_rankings_db
        db = tmp_path / "t.db"; init_rankings_db(db)
        llm = self._FakeLLM()
        assert extract_and_save_rankings([], db, "2026-09-10", llm) == []
        assert llm.received is None
