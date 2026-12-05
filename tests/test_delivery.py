"""
Delivery (src/trendsonar/nodes/send.py) beyond the email retries tested in test_main_alert.py:
the `file` method, the report attachment, `last_sent`, the TLS modes, and the configuration
check of main.py.
"""

import smtplib
import ssl

import pytest
import yaml

import trendsonar.main as main
from trendsonar import store
from trendsonar.nodes import send as send_mod
from trendsonar.nodes.send import _deliver, make_send_node
from trendsonar.paths import Paths

from tests.briefs import READER


def _last_sent(paths: Paths, name: str):
    db = paths.db(name)
    if not db.exists():
        return None
    return store.get_meta(db, "last_sent")


def _file_profile(tmp_path, **extra) -> dict:
    paths = Paths(tmp_path / "config", tmp_path / "data")
    return {"name": "p", "display_name": "P", "paths": paths, "email": {},
            "settings": {"delivery": {"method": "file"}}, **extra}


def _smtp_profile(tmp_path, **extra) -> dict:
    paths = Paths(tmp_path / "config", tmp_path / "data")
    return {"name": "p", "display_name": "P", "paths": paths,
            "email": {"subject": "S {date}", "recipient": "r@x.y"},
            "settings": {"delivery": {"method": "smtp", "smtp": {"host": "h", "port": 587}}},
            **extra}


def _state(**extra) -> dict:
    return {"email_html": "<p>email</p>", "report_html": "<html>report</html>",
            "run_date": "2026-11-28", "errors": [], "run_log": [], **extra}


class TestFileDelivery:
    def test_writes_email_and_report_and_records_last_sent(self, tmp_path):
        profile = _file_profile(tmp_path)
        out = make_send_node(profile)(_state())
        folder = profile["paths"].reports("p")
        assert (folder / "2026-11-28.html").read_text() == "<p>email</p>"
        assert (folder / "2026-11-28-report.html").read_text() == "<html>report</html>"
        assert not out["errors"]
        assert _last_sent(profile["paths"], "p") == "2026-11-28"
        assert "written to" in out["run_log"][-1]["summary"]
        assert "last delivery date set to 2026-11-28" in out["run_log"][-1]["summary"]

    def test_no_collect_run_delivers_but_keeps_last_sent(self, tmp_path):
        """--no-collect read no feed: moving last_sent would shrink the next window."""
        profile = _file_profile(tmp_path, no_collect=True)
        store.init_db(profile["paths"].db("p"))
        store.set_meta(profile["paths"].db("p"), "last_sent", "2026-11-21")
        out = make_send_node(profile)(_state())
        assert (profile["paths"].reports("p") / "2026-11-28.html").exists()
        assert not out["errors"]
        assert _last_sent(profile["paths"], "p") == "2026-11-21"
        assert "--no-collect" in out["run_log"][-1]["summary"]

    def test_digest_markdown_archived_when_present(self, tmp_path):
        profile = _file_profile(tmp_path)
        make_send_node(profile)(_state(digest_md="## A subject"))
        assert (profile["paths"].reports("p") / "2026-11-28.md").read_text() == "## A subject"

    def test_failed_write_keeps_last_sent_and_fails_the_run(self, tmp_path):
        """Same contract as a failed email: the window reaches back, the service fails."""
        profile = _file_profile(tmp_path)
        blocker = tmp_path / "data"
        blocker.write_text("a file where the data folder should be")
        out = make_send_node(profile)(_state())
        assert out["errors"] and out["errors"][-1].startswith("send: delivery to")
        assert "last delivery date unchanged" in out["run_log"][-1]["summary"]

    def test_dry_run_archives_apart_and_keeps_last_sent(self, tmp_path):
        profile = _file_profile(tmp_path, dry_run=True, force=True)
        out = make_send_node(profile)(_state())
        files = sorted(p.name for p in profile["paths"].reports("p").iterdir())
        # Set apart: never the name of a real email
        assert len(files) == 2 and all("-force-" in f for f in files)
        assert any(f.endswith("-report.html") for f in files)
        assert _last_sent(profile["paths"], "p") is None
        assert "dry-run" in out["run_log"][-1]["summary"]

    def test_forced_run_does_not_overwrite_the_email_of_the_day(self, tmp_path):
        profile = _file_profile(tmp_path)
        make_send_node(profile)(_state())
        make_send_node({**profile, "force": True})(_state(email_html="<p>test</p>"))
        folder = profile["paths"].reports("p")
        assert (folder / "2026-11-28.html").read_text() == "<p>email</p>"
        assert len(list(folder.glob("2026-11-28-force-*-report.html"))) == 1

    def test_no_email_sends_nothing(self, tmp_path):
        profile = _file_profile(tmp_path)
        out = make_send_node(profile)(_state(email_html=""))
        assert not profile["paths"].reports("p").exists()
        assert out["run_log"][-1]["icon"] == "📭"


class TestSmtpDelivery:
    def _sent(self, monkeypatch) -> list:
        sent = []
        monkeypatch.setattr(send_mod, "_deliver",
                            lambda cfg, sender, pw, msg, name: sent.append(msg) or 1)
        monkeypatch.setenv("EMAIL_SENDER", "a@b.c")
        monkeypatch.setenv("EMAIL_PASSWORD", "x")
        return sent

    def test_report_attached_as_html(self, tmp_path, monkeypatch):
        sent = self._sent(monkeypatch)
        profile = _smtp_profile(tmp_path)
        out = make_send_node(profile)(_state())
        msg = sent[0]
        assert msg.get_content_type() == "multipart/mixed"
        body, attachment = msg.get_payload()
        assert body.get_content_type() == "text/html"
        assert body.get_payload(decode=True).decode() == "<p>email</p>"
        assert attachment.get_content_type() == "text/html"
        assert attachment.get_filename() == "report-p-2026-11-28.html"
        assert attachment.get_content_charset() == "utf-8"
        assert attachment.get_payload(decode=True).decode() == "<html>report</html>"
        assert msg["Subject"] == "S 2026-11-28" and msg["To"] == "r@x.y"
        # Archived too, and the window's start moves
        folder = profile["paths"].reports("p")
        assert (folder / "2026-11-28-report.html").exists()
        assert _last_sent(profile["paths"], "p") == "2026-11-28"
        assert "report attached" in out["run_log"][-1]["summary"]

    def test_a_claude_run_names_its_model_in_the_subject(self, tmp_path, monkeypatch):
        sent = self._sent(monkeypatch)
        profile = _smtp_profile(tmp_path)
        profile["settings"]["llm"] = {"backend": "claude_code", "claude_model": "sonnet"}
        make_send_node(profile)(_state())
        assert sent[0]["Subject"] == "S 2026-11-28 · sonnet"

    def test_without_report_no_attachment(self, tmp_path, monkeypatch):
        sent = self._sent(monkeypatch)
        make_send_node(_smtp_profile(tmp_path))(_state(report_html=""))
        assert sent[0].get_content_type() == "multipart/alternative"
        assert len(sent[0].get_payload()) == 1

    def test_dry_run_never_calls_smtp(self, tmp_path, monkeypatch):
        sent = self._sent(monkeypatch)
        profile = _smtp_profile(tmp_path, dry_run=True, force=True)
        out = make_send_node(profile)(_state())
        assert sent == [] and out["run_log"][-1]["icon"] == "🧪"
        assert _last_sent(profile["paths"], "p") is None

    def test_alert_does_not_move_last_sent(self, tmp_path, monkeypatch):
        """A model-missing alert covered no week: the next window must not shrink."""
        sent = self._sent(monkeypatch)
        profile = _smtp_profile(tmp_path)
        out = make_send_node(profile)(_state(report_html="", alert=True))
        assert len(sent) == 1 and not out["errors"]
        assert _last_sent(profile["paths"], "p") is None

    def test_failed_delivery_keeps_last_sent(self, tmp_path, monkeypatch):
        monkeypatch.setenv("EMAIL_SENDER", "a@b.c")
        monkeypatch.setenv("EMAIL_PASSWORD", "x")

        def fail(*a, **k):
            raise OSError("DNS")
        monkeypatch.setattr(send_mod, "_deliver", fail)
        profile = _smtp_profile(tmp_path)
        store.init_db(profile["paths"].db("p"))
        store.set_meta(profile["paths"].db("p"), "last_sent", "2026-11-21")
        out = make_send_node(profile)(_state())
        assert out["errors"][-1].startswith("send: delivery to r@x.y failed")
        assert _last_sent(profile["paths"], "p") == "2026-11-21"
        # The email is still archived: it is what explains the failed week
        assert (profile["paths"].reports("p") / "2026-11-28.html").exists()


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
        (folder / "reader.yaml").write_text(yaml.safe_dump(READER))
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
            def json(self): return {"models": [{"name": "f:latest"}, {"name": "s"},
                                               {"name": "bge-m3:latest"}]}
        monkeypatch.setattr(main.httpx, "get", lambda *a, **k: Resp())
        paths = self._home(tmp_path)
        (paths.profile_dir("p") / "accounts.yaml").write_text("accounts: []\n")
        assert main.check([], paths) == 0
        assert "configuration ready" in capsys.readouterr().out

    def test_missing_embedding_model_fails(self, tmp_path, monkeypatch, capsys):
        """v2: thesis vectors need bge-m3 — no longer a warning."""
        class Resp:
            def raise_for_status(self): pass
            def json(self): return {"models": [{"name": "f:latest"}, {"name": "s"}]}
        monkeypatch.setattr(main.httpx, "get", lambda *a, **k: Resp())
        paths = self._home(tmp_path)
        (paths.profile_dir("p") / "accounts.yaml").write_text("accounts: []\n")
        assert main.check([], paths) == 1
        assert "model_embed `bge-m3` is not installed" in capsys.readouterr().out

    def test_invalid_profile_fails(self, tmp_path, capsys):
        paths = self._home(tmp_path)
        (paths.profile_dir("p") / "reader.yaml").write_text("reader: someone\n")
        assert main.check(["p"], paths) == 1
        assert "`signals` is required" in capsys.readouterr().out


def test_the_archived_markdown_lists_the_sources():
    from trendsonar.nodes.send import archived_markdown
    md = archived_markdown({"digest_md": "## H\n\nA fact [1].",
                            "corpus": [{"title": "T", "source": "s", "published": "2026-12-01",
                                        "url": "https://x/a"}]})
    assert md.endswith("[1] T — s · 2026-12-01 · https://x/a\n")
    assert archived_markdown({"digest_md": "No subject.", "corpus": []}) == "No subject."
