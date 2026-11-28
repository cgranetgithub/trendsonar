"""
Delivery (src/trendsonar/nodes/send.py) beyond the email retries tested in test_main_alert.py:
the `file` method, the TLS modes, and the configuration check of main.py.
"""

import smtplib
import sqlite3
import ssl

import pytest
import yaml

import trendsonar.main as main
from trendsonar.nodes import send as send_mod
from trendsonar.nodes.send import _deliver, make_send_node
from trendsonar.paths import Paths

ARTICLE = {"id": "a1", "title": "T", "url": "https://example.org/a", "source": "S",
           "published": "2026-11-20", "summary": "", "score": 7.0}


def _seen(paths: Paths, name: str) -> list:
    db = paths.db(name)
    if not db.exists():
        return []
    with sqlite3.connect(db) as conn:
        return conn.execute("SELECT id FROM seen_articles").fetchall()


def _file_profile(tmp_path) -> dict:
    paths = Paths(tmp_path / "config", tmp_path / "data")
    return {"name": "p", "display_name": "P", "paths": paths, "email": {},
            "settings": {"delivery": {"method": "file"}}}


def _state(**extra) -> dict:
    return {"digest_html": "<p>digest</p>", "run_date": "2026-11-28",
            "articles_scored": [ARTICLE], "errors": [], "run_log": [], **extra}


class TestFileDelivery:
    def test_writes_the_digest_and_marks_seen(self, tmp_path):
        profile = _file_profile(tmp_path)
        out = make_send_node(profile)(_state())
        target = profile["paths"].reports("p") / "2026-11-28.html"
        assert target.read_text() == "<p>digest</p>"
        assert not out["errors"]
        assert _seen(profile["paths"], "p") == [("a1",)]
        assert "written to" in out["run_log"][-1]["summary"]

    def test_rewrites_the_archive_synthesize_made(self, tmp_path):
        profile = _file_profile(tmp_path)
        target = tmp_path / "elsewhere" / "2026-11-28-force-0700.html"
        target.parent.mkdir()
        make_send_node(profile)(_state(report_path=str(target)))
        assert target.read_text() == "<p>digest</p>"
        assert not profile["paths"].reports("p").exists()

    def test_failed_write_marks_nothing_and_fails_the_run(self, tmp_path):
        """Same contract as a failed email: articles come back, the service exits in error."""
        profile = _file_profile(tmp_path)
        blocker = tmp_path / "data"
        blocker.write_text("a file where the data folder should be")
        out = make_send_node(profile)(_state())
        assert out["errors"] and out["errors"][0].startswith("send: delivery to")
        assert "no article marked seen" in out["run_log"][-1]["summary"]

    def test_dry_run_writes_nothing_and_marks_nothing(self, tmp_path):
        profile = {**_file_profile(tmp_path), "dry_run": True, "force": True}
        out = make_send_node(profile)(_state())
        assert not profile["paths"].reports("p").exists()
        assert _seen(profile["paths"], "p") == []
        assert "dry-run" in out["run_log"][-1]["summary"]


class _FakeConn:
    instances: list = []

    def __init__(self, host, port, timeout=None, context=None):
        self.args, self.context, self.tls = (host, port), context, None
        _FakeConn.instances.append(self)

    def __enter__(self): return self
    def __exit__(self, *a): return False
    def starttls(self, context=None): self.tls = context
    def login(self, *a): pass
    def send_message(self, msg): pass


class TestTls:
    def setup_method(self):
        _FakeConn.instances = []

    def test_starttls_verifies_the_certificate(self, monkeypatch):
        monkeypatch.setattr(smtplib, "SMTP", _FakeConn)
        _deliver({"host": "h", "port": 587}, "a", "b", object(), "p")
        conn = _FakeConn.instances[0]
        assert conn.tls is not None and conn.tls.verify_mode == ssl.CERT_REQUIRED
        assert conn.tls.check_hostname

    def test_ssl_mode_uses_implicit_tls(self, monkeypatch):
        monkeypatch.setattr(smtplib, "SMTP_SSL", _FakeConn)
        monkeypatch.setattr(smtplib, "SMTP", lambda *a, **k: pytest.fail("plain SMTP used"))
        _deliver({"host": "h", "port": 465, "security": "ssl"}, "a", "b", object(), "p")
        conn = _FakeConn.instances[0]
        assert conn.args == ("h", 465) and conn.context.verify_mode == ssl.CERT_REQUIRED
        assert conn.tls is None  # no STARTTLS on an already encrypted connection

    def test_missing_setting_is_not_retried(self, monkeypatch):
        """A KeyError inside the retry loop used to cost eight minutes of sleeps."""
        monkeypatch.setattr(send_mod.time, "sleep", lambda s: pytest.fail("retried"))
        with pytest.raises(KeyError):
            _deliver({"port": 587}, "a", "b", object(), "p")


class TestCheck:
    def _home(self, tmp_path, method="file") -> Paths:
        paths = Paths(tmp_path / "config", tmp_path / "data", "test")
        folder = paths.profile_dir("p")
        folder.mkdir(parents=True)
        delivery = {"method": method}
        if method == "smtp":
            delivery["smtp"] = {"host": "h", "port": 587}
        paths.settings_file.write_text(yaml.safe_dump({
            "ollama": {"base_url": "http://localhost:11434", "model_filter": "f",
                       "model_synthesize": "s"},
            "pipeline": {"max_articles_per_source": 8, "max_articles_for_synthesis": 50},
            "delivery": delivery}))
        (folder / "profile.yaml").write_text(yaml.safe_dump(
            {"features": ["accounts"], "email": {"recipient": "r@x.y"}}))
        (folder / "prompts.yaml").write_text(yaml.safe_dump(
            {"filter": {"prompt": "x"}, "synthesize": {"prompt": "y"}}))
        (folder / "sources.yaml").write_text(yaml.safe_dump(
            {"feeds": [{"name": "F", "url": "https://example.org/rss"}]}))
        return paths

    def test_reports_ollama_missing_file_and_credentials(self, tmp_path, monkeypatch, capsys):
        monkeypatch.delenv("EMAIL_SENDER", raising=False)
        monkeypatch.delenv("EMAIL_PASSWORD", raising=False)
        code = main.check([], self._home(tmp_path, "smtp"))
        out = capsys.readouterr().out
        assert code == 1
        assert "accounts.yaml: missing" in out          # feature file: a warning
        assert "EMAIL_SENDER, EMAIL_PASSWORD" in out    # smtp credentials
        assert "ollama: unreachable" in out             # the test suite cuts the network

    def test_ready_configuration(self, tmp_path, monkeypatch, capsys):
        class Resp:
            def raise_for_status(self): pass
            def json(self): return {"models": [{"name": "f:latest"}, {"name": "s"}]}
        monkeypatch.setattr(main.httpx, "get", lambda *a, **k: Resp())
        paths = self._home(tmp_path)
        (paths.profile_dir("p") / "accounts.yaml").write_text("accounts: []\n")
        assert main.check([], paths) == 0
        assert "configuration ready" in capsys.readouterr().out

    def test_invalid_profile_fails(self, tmp_path, capsys):
        paths = self._home(tmp_path)
        (paths.profile_dir("p") / "prompts.yaml").write_text("filter: {}\n")
        assert main.check(["p"], paths) == 1
        assert "`filter.prompt` is required" in capsys.readouterr().out
