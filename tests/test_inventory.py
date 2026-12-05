"""
Tests for the machine inventory the writer reads (nodes/synthesize.py `_local_inventory`).

Origin, 2026-09-10: the local-ai digest still talked about qwen3.6:27b four days after the
switch to qwen3.8:27b, because nothing told the model what actually runs on the machine.

No network: the inventory is tested with a fake HTTP client.
"""

from trendsonar.nodes.synthesize import _local_inventory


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

