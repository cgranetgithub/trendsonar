"""
Test of the "model not found" alert email (src/trendsonar/main.py, send_alert).

Regression found by the review of 2026-10-07: send_alert called _save_report with a
variable `force` that did not exist in its scope. Every alert ended in a NameError —
no email, no archived report — exactly the August 2026 incident this code was meant to make
visible. The test exercises the full path, with network and disk replaced.
"""

import trendsonar.main as main


def test_send_alert_archives_and_sends(monkeypatch):
    saved, sent = [], []
    monkeypatch.setattr(main, "_save_report",
                        lambda html, run_date, name, force=False, **kw: saved.append((name, force)))

    def fake_send_node(profile):
        def send(state):
            sent.append(state["digest_html"])
            return {"errors": [], "run_log": []}
        return send

    monkeypatch.setattr(main, "make_send_node", fake_send_node)
    profile = {"force": True, "email": {"subject": "x", "recipient": "x"}}
    main.send_alert(profile, "local-ai", "2026-10-07", ["qwen3.8:27b"])

    assert saved == [("local-ai", True)]
    assert len(sent) == 1 and "qwen3.8:27b" in sent[0]


def test_send_failure_sends_the_escaped_trace(monkeypatch):
    """Exception outside the nodes: a "run interrupted" email goes out, trace escaped."""
    saved, sent = [], []
    monkeypatch.setattr(main, "_save_report", lambda *a, **k: saved.append(a))

    def fake_send_node(profile):
        return lambda state: sent.append(state["digest_html"]) or {"errors": []}

    monkeypatch.setattr(main, "make_send_node", fake_send_node)
    main.send_failure({}, "business", "2026-10-07", RuntimeError("database <corrupted>"),
                      "Traceback\n  File x\nRuntimeError: database <corrupted>")
    assert len(saved) == 1 and len(sent) == 1
    assert "Run interrupted" in sent[0] and "<corrupted>" not in sent[0]


def test_dry_run_sends_nothing(monkeypatch, tmp_path):
    """--dry-run: send touches neither SMTP nor seen_articles."""
    import smtplib
    from trendsonar.nodes.send import make_send_node

    def no_smtp(*a, **k):
        raise AssertionError("SMTP called in dry-run")

    monkeypatch.setattr(smtplib, "SMTP", no_smtp)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
    profile = {"name": "business", "settings": {}, "dry_run": True, "force": True,
               "email": {"subject": "Business — {date}", "recipient": "x@y.z"}}
    out = make_send_node(profile)({"digest_html": "<p>x</p>", "run_date": "2026-10-07",
                                   "errors": [], "run_log": [],
                                   "articles_scored": [{"id": "a"}]})
    assert out["run_log"][-1]["icon"] == "🧪"
    assert not (tmp_path / "data" / "db" / "business.db").exists()


def test_send_removes_both_audit_slots(monkeypatch, tmp_path):
    """Audit disabled or failed upstream: neither marker may reach the email or the archive."""
    import smtplib
    from trendsonar.nodes.send import make_send_node
    from trendsonar.nodes.synthesize import AUDIT_REPORT_SLOT, AUDIT_SLOT

    monkeypatch.setattr(smtplib, "SMTP", lambda *a, **k: (_ for _ in ()).throw(AssertionError()))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
    profile = {"name": "business", "settings": {}, "dry_run": True, "force": True,
               "email": {"subject": "Business — {date}", "recipient": "x@y.z"}}
    html = f"<p>x</p>{AUDIT_SLOT}<p>y</p>{AUDIT_REPORT_SLOT}<div class='footer'></div>"
    make_send_node(profile)({"digest_html": html, "run_date": "2026-10-07", "errors": [],
                             "run_log": [], "articles_scored": [],
                             "report_path": str(tmp_path / "r.html")})
    archived = (tmp_path / "r.html").read_text()
    assert AUDIT_SLOT not in archived and AUDIT_REPORT_SLOT not in archived


def test_dry_run_archive_always_set_apart(monkeypatch, tmp_path):
    from trendsonar.nodes.synthesize import _report_path
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
    p = _report_path("2026-10-07", "business", ".md", force=True, dry_run=True)
    assert "-force-" in p.name
    assert _report_path("2026-10-07", "business", ".md", force=True).name == "2026-10-07.md"


# ── Send retries (src/trendsonar/nodes/send.py, _deliver) ─────────────────────────────────
# On 2026-10-12, DNS dropped during the security run: digest written then lost, with no
# retry, and the service ended without error.

class _FakeSMTP:
    """Simulated SMTP: fails `fails` times (exception `exc`) then accepts the message."""
    calls = 0

    def __init__(self, fails, exc):
        self.fails, self.exc = fails, exc

    def __call__(self, *a, **k):
        type(self).calls += 1
        if type(self).calls <= self.fails:
            raise self.exc
        return self

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def starttls(self, context=None): self.tls_context = context
    def login(self, *a): pass
    def send_message(self, msg): self.sent = msg


def _send_profile():
    return {"name": "security", "force": True,
            "settings": {"delivery": {"method": "smtp",
                                      "smtp": {"host": "h", "port": 587, "security": "starttls"}}},
            "email": {"subject": "S — {date}", "recipient": "x@y.z"}}


def _state():
    return {"digest_html": "<p>x</p>", "run_date": "2026-10-12", "errors": [], "run_log": []}


def test_send_retries_after_dns_outage(monkeypatch):
    import smtplib, socket
    import trendsonar.nodes.send as send_mod
    _FakeSMTP.calls = 0
    sleeps = []
    monkeypatch.setattr(smtplib, "SMTP", _FakeSMTP(2, socket.gaierror(-3, "Temporary failure")))
    monkeypatch.setattr(send_mod.time, "sleep", sleeps.append)
    monkeypatch.setenv("EMAIL_SENDER", "a@b.c")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")

    out = send_mod.make_send_node(_send_profile())(_state())
    assert not out["errors"]
    assert _FakeSMTP.calls == 3 and sleeps == [30, 60]
    # Wording produced by send.py (translated by another agent): "attempt 3"
    assert "attempt 3" in out["run_log"][-1]["summary"]


def test_send_gives_up_after_all_attempts(monkeypatch):
    import smtplib, socket
    import trendsonar.nodes.send as send_mod
    _FakeSMTP.calls = 0
    monkeypatch.setattr(smtplib, "SMTP", _FakeSMTP(99, socket.gaierror(-3, "DNS")))
    monkeypatch.setattr(send_mod.time, "sleep", lambda s: None)
    monkeypatch.setenv("EMAIL_SENDER", "a@b.c")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")

    out = send_mod.make_send_node(_send_profile())(_state())
    assert _FakeSMTP.calls == len(send_mod.SEND_RETRY_DELAYS_S) + 1
    assert out["errors"][-1].startswith("send: delivery to")


def test_refused_authentication_is_not_retried(monkeypatch):
    import smtplib
    import trendsonar.nodes.send as send_mod
    _FakeSMTP.calls = 0
    monkeypatch.setattr(smtplib, "SMTP",
                        _FakeSMTP(99, smtplib.SMTPAuthenticationError(535, b"bad")))
    monkeypatch.setattr(send_mod.time, "sleep",
                        lambda s: (_ for _ in ()).throw(AssertionError("retried")))
    monkeypatch.setenv("EMAIL_SENDER", "a@b.c")
    monkeypatch.setenv("EMAIL_PASSWORD", "p")

    out = send_mod.make_send_node(_send_profile())(_state())
    assert _FakeSMTP.calls == 1 and out["errors"]


def test_run_exits_with_error_if_send_failed(monkeypatch):
    """A digest that never went out makes the service exit in failure (visible in systemd)."""
    import pytest

    class FakeGraph:
        def invoke(self, initial):
            return {"run_log": [], "corpus": [], "articles_filtered": [],
                    "errors": ["send: delivery to x@y.z failed — DNS"]}

    monkeypatch.setattr(main, "load_profile", lambda name, paths=None: {"name": name, "settings": {}})
    monkeypatch.setattr(main, "check_models", lambda p: [])
    monkeypatch.setattr(main, "build_graph", lambda p: FakeGraph())
    with pytest.raises(SystemExit) as exc:
        main.run("security")
    assert exc.value.code == 1


def test_run_does_not_exit_with_error_if_marking_failed(monkeypatch):
    """Email sent but database not updated: not a failed send."""
    class FakeGraph:
        def invoke(self, initial):
            return {"run_log": [], "corpus": [], "articles_filtered": [],
                    "errors": ["send: email sent but seen_articles marking failed — x"]}

    monkeypatch.setattr(main, "load_profile", lambda name, paths=None: {"name": name, "settings": {}})
    monkeypatch.setattr(main, "check_models", lambda p: [])
    monkeypatch.setattr(main, "build_graph", lambda p: FakeGraph())
    main.run("security")  # does not raise


def test_send_alert_names_claude_when_the_backend_is_claude(monkeypatch):
    """With llm.backend claude_code the missing piece is Claude Code, not an Ollama model."""
    sent = []
    monkeypatch.setattr(main, "_save_report", lambda *a, **k: None)
    monkeypatch.setattr(main, "make_send_node",
                        lambda profile: lambda state: sent.append(state["digest_html"]) or {})
    profile = {"settings": {"llm": {"backend": "claude_code"}},
               "email": {"subject": "x", "recipient": "x"}}
    main.send_alert(profile, "local-ai", "2026-12-02", ["`claude` not found"])
    assert "Claude Code not available" in sent[0]
    assert "ollama pull" not in sent[0]


def test_alert_emails_follow_the_digest_language(monkeypatch):
    """
    A French profile gets its alerts in French (trendsonar/chrome.py, 2026-12-03): the
    "model not found" and "run interrupted" emails are read by the same reader as the
    digest. No model call: the catalog is read with translate=False.
    """
    sent = []
    monkeypatch.setattr(main, "_save_report", lambda *a, **k: None)
    monkeypatch.setattr(main, "make_send_node",
                        lambda profile: lambda state: sent.append(state["digest_html"])
                        or {"errors": []})
    profile = {"language": "fr", "settings": {}}
    main.send_alert(profile, "local-ai", "2026-12-03", ["qwen3.8:27b"])
    main.send_failure(profile, "local-ai", "2026-12-03", RuntimeError("x"), "Traceback")
    alert, failure = sent
    assert "Exécution annulée — Modèle(s) Ollama introuvable(s)" in alert
    assert '<html lang="fr">' in alert and "3 décembre 2026" in alert
    assert "Run cancelled" not in alert and "not found" not in alert
    assert "Exécution interrompue — RuntimeError" in failure
    assert "Aucun article n'a été marqué comme vu" in failure
    assert "Run interrupted" not in failure and "Watch" not in failure
    # the Claude backend's alert too
    sent.clear()
    main.send_alert({"language": "fr", "settings": {"llm": {"backend": "claude_code"}}},
                    "local-ai", "2026-12-03", ["`claude` not found"])
    assert "Claude Code indisponible" in sent[0] and "not available" not in sent[0]
