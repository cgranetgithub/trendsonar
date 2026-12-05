import os
import smtplib
import ssl
import time
from datetime import datetime
from pathlib import Path

from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from trendsonar import store
from trendsonar.chrome import chrome
from trendsonar.llm import backend, model_name
from trendsonar.paths import profile_paths


# SMTP connection timeout, in seconds.
# Without an explicit timeout, smtplib inherits the global socket timeout — that is none:
# an SMTP server that accepts the connection and then stops answering blocks the run forever.
# The systemd service is a oneshot without a duration limit, so nothing would unblock it.
SMTP_TIMEOUT_S = 30

# Delays between sending attempts, in seconds: 4 more attempts, ~8 min in total.
# On 2026-10-12, the machine's DNS dropped around 07:00, during the security run:
# the digest was written then lost on "Temporary failure in name resolution", without a
# new attempt. The observed outages (boot, box restarting) last a few minutes;
# rerunning the whole pipeline would cost five minutes of GPU for an email already ready.
SEND_RETRY_DELAYS_S = (30, 60, 120, 300)


def _deliver(smtp_cfg: dict, sender: str, password: str, msg, profile_name: str,
             delays: tuple = SEND_RETRY_DELAYS_S) -> int:
    """
    Sends the message over SMTP (STARTTLS or implicit TLS, settings.yaml >
    delivery.smtp.security), retrying after a transient failure.
    Returns the number of the attempt that succeeded; raises the last error if all fail.

    The TLS context verifies the server certificate. `smtplib.starttls()` without a
    context does not: it encrypts, but accepts any certificate, so anyone on the path could
    read the app password.

    An authentication refusal is not retried: a revoked app password does not come back in
    five minutes, and insisting would get the account blocked by Gmail.
    Everything else is — DNS, connection refused, "421 Server busy", timeout.
    """
    # Read before the retry loop: a missing setting is not transient, and inside the loop
    # its KeyError would be retried for eight minutes.
    host, port = smtp_cfg["host"], smtp_cfg["port"]
    implicit_tls = smtp_cfg.get("security") == "ssl"
    for attempt in range(1, len(delays) + 2):
        try:
            context = ssl.create_default_context()
            if implicit_tls:
                # Implicit TLS (port 465)
                conn = smtplib.SMTP_SSL(host, port, timeout=SMTP_TIMEOUT_S, context=context)
            else:
                # STARTTLS (port 587 — Gmail's default)
                conn = smtplib.SMTP(host, port, timeout=SMTP_TIMEOUT_S)
            with conn as smtp:
                if not implicit_tls:
                    smtp.starttls(context=context)
                smtp.login(sender, password)
                smtp.send_message(msg)
            return attempt
        except smtplib.SMTPAuthenticationError:
            raise
        except Exception as e:
            if attempt > len(delays):
                raise
            delay = delays[attempt - 1]
            print(f"[{profile_name}] ⚠️ sending failed (attempt {attempt}/{len(delays) + 1}: {e}) "
                  f"— retrying in {delay}s")
            time.sleep(delay)


def archive_paths(run_date: str, reports_dir: Path, force: bool,
                  dry_run: bool) -> tuple[Path, Path]:
    """
    (email archive, report archive) for a run: `<date>.html` and `<date>-report.html` in
    the profile's reports folder.

    Same rule as v1's `_report_path` (nodes/synthesize.py), which a forced test once broke:
    on 2026-09-07, a validation run overwrote the 07:00 digest the user had read. A forced
    run writes alongside, timestamped (`<date>-force-HHMM`), as soon as an email exists for
    the day; a dry-run ALWAYS writes alongside, so it never takes the name of a real email.
    Both files of a run share one stem.
    """
    stem = run_date
    if dry_run or (force and (reports_dir / f"{run_date}.html").exists()):
        stem = f"{run_date}-force-{datetime.now():%H%M}"
    return reports_dir / f"{stem}.html", reports_dir / f"{stem}-report.html"


def archived_markdown(state: dict) -> str:
    """
    The digest as archived in `<date>.md`: its text, then the numbered sources its [N] point
    to — without them the archive's citations lead nowhere (independent review, 2026-12-05).
    "" without a digest.
    """
    digest = state.get("digest_md") or ""
    corpus = state.get("corpus") or []
    if not digest or not corpus:
        return digest
    lines = [f"[{i}] {a.get('title') or ''} — {a.get('source') or ''} · "
             f"{(a.get('published') or '')[:10]} · {a.get('url') or ''}"
             for i, a in enumerate(corpus, start=1)]
    return digest.rstrip() + "\n\n---\nSources:\n" + "\n".join(lines) + "\n"


def _archive(email_html: str, report_html: str, digest_md: str, email_path: Path,
             report_path: Path, profile_name: str) -> list[str]:
    """
    Write the archive (email, report, and the digest's Markdown when there is one).
    Returns the warnings: an impossible archive (disk full) never prevents the send.
    """
    warnings = []
    files = [(email_path, email_html)]
    if report_html:
        files.append((report_path, report_html))
    if digest_md:
        files.append((email_path.with_suffix(".md"), digest_md))
    for path, content in files:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
        except OSError as e:
            warnings.append(f"send: archive not written ({path}): {e}")
            print(f"[{profile_name}] ⚠️ archive not written ({path}): {e}")
    return warnings


def build_message(email_html: str, report_html: str, subject: str, sender: str,
                  recipient: str, profile_name: str, run_date: str):
    """
    The MIME message. With a report: multipart/mixed, the HTML body first, then the report
    attached as `report-<profile>-<date>.html` (text/html, utf-8) — the email stays short
    and the full step-by-step report travels with it. Without one: multipart/alternative
    with the HTML body only (no plain-text version), as in v1.
    """
    if report_html:
        msg = MIMEMultipart("mixed")
        msg.attach(MIMEText(email_html, "html", "utf-8"))
        attachment = MIMEText(report_html, "html", "utf-8")
        attachment.add_header("Content-Disposition", "attachment",
                              filename=f"report-{profile_name}-{run_date}.html")
        msg.attach(attachment)
    else:
        msg = MIMEMultipart("alternative")
        msg.attach(MIMEText(email_html, "html", "utf-8"))
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    return msg


def make_send_node(profile: dict):
    """
    Creates the delivery node for a given profile.

    `settings.yaml > delivery.method`:
    - smtp: an email. SMTP settings from settings.yaml, credentials from the environment
      variables, recipient and subject from the profile's profile.yaml; the full report is
      attached;
    - file: the email is written to its archive path under the data directory (with the
      report next to it), and those files are the delivery.

    The body is `state["email_html"]` and the attachment `state["report_html"]`: both are
    rendered before this node (report.py), nothing is rendered here.
    """
    settings = profile["settings"]
    profile_name = profile["name"]
    delivery = settings.get("delivery") or {}
    method = delivery.get("method", "smtp")
    smtp_cfg = delivery.get("smtp") or {}
    email_cfg = profile.get("email") or {}
    display_name = profile.get("display_name") or profile_name
    # None: the default subject, in the digest language, is built at send time
    subject_template = email_cfg.get("subject") or None
    recipient = email_cfg.get("recipient", "")
    paths = profile_paths(profile)
    db_path = paths.db(profile_name)
    reports_dir = paths.reports(profile_name)
    force = profile.get("force", False)
    dry_run = profile.get("dry_run", False)
    no_collect = bool(profile.get("no_collect"))
    # For init_db only (a database created here must be migrated with the profile's own
    # threshold, like collect does)
    min_chars = int((settings.get("pipeline") or {}).get("min_article_chars", 1_500))

    def send_email(state: dict) -> dict:
        """
        Archives, then delivers the email (or file), then — only after a successful
        non-dry-run delivery — records `meta.last_sent = run_date`, which sets the start of
        the next run's window (store.window_start). A failed delivery therefore widens the
        next window: no week is lost.

        SMTP credentials (EMAIL_SENDER, EMAIL_PASSWORD) are read from the environment
        variables, which main.py loads from a .env file.

        Nothing is marked "seen" any more (v2): an article read once is cached in the
        database by the clean step, and the window decides what a run covers.

        `state["alert"]` (set by main.py's alert and failure emails) delivers the same way
        but never moves last_sent: no week was covered. Same for a `--no-collect` run
        (`profile["no_collect"]`): it delivers, but read no feed.
        """
        t0 = time.monotonic()
        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))
        run_date = state["run_date"]
        email_html = state.get("email_html", "") or ""
        report_html = state.get("report_html", "") or ""

        if not email_html:
            # No content → nothing is sent, and last_sent does not move.
            return {"run_log": run_log + [{
                "node": "send", "icon": "📭",
                "summary": "no email to send · last delivery date unchanged",
                "duration_s": time.monotonic() - t0}]}

        # The archive, before the delivery: it is what is reread weeks later. In file mode
        # (outside a dry-run) it IS the delivery, written below with the failure checked
        email_path, report_path = archive_paths(run_date, reports_dir, force, dry_run)
        if method != "file" or dry_run:
            errors.extend(_archive(email_html, report_html, archived_markdown(state),
                                   email_path, report_path, profile_name))

        if dry_run:
            # --dry-run: the whole pipeline ran and the email is archived alongside
            # ("-force-HHMM"), but nothing is delivered and last_sent does not move. Used
            # to validate a change on all profiles without saturating Gmail ("421 Server
            # busy" after about ten close-together sendings, 2026-09-07).
            return {"errors": errors, "run_log": run_log + [{
                "node": "send", "icon": "🧪",
                "summary": (f"dry-run: email not sent · archive {email_path} · last "
                            f"delivery date unchanged"),
                "duration_s": time.monotonic() - t0}]}

        n_attempts = 1
        destination = recipient
        try:
            if method == "file":
                # The archive IS the delivery: written here, with the failure checked.
                destination = str(email_path)
                email_path.parent.mkdir(parents=True, exist_ok=True)
                email_path.write_text(email_html, encoding="utf-8")
                if report_html:
                    report_path.write_text(report_html, encoding="utf-8")
                digest_md = archived_markdown(state)
                if digest_md:
                    errors.extend(_archive_md(digest_md, email_path, profile_name))
            else:
                sender = os.environ["EMAIL_SENDER"]
                password = os.environ["EMAIL_PASSWORD"]
                # The profile's subject as written; without one, the chrome catalog's in
                # the digest language. translate=False: never a model call at delivery time
                subject = (subject_template.format(date=run_date)
                           if subject_template else
                           chrome(profile, translate=False)["subject"].format(
                               name=display_name, date=run_date))
                # A Claude run names its model in the subject: the maintainer receives the
                # local and the Claude newsletter of the same week side by side and must
                # tell them apart from the inbox
                if backend(settings) == "claude_code":
                    subject += f" · {model_name(settings, 'synthesize')}"
                msg = build_message(email_html, report_html, subject, sender, recipient,
                                    profile_name, run_date)
                n_attempts = _deliver(smtp_cfg, sender, password, msg, profile_name)
        except Exception as e:
            # Delivery failed (after all the attempts, for SMTP): last_sent does not move,
            # so the next run's window reaches back to the last delivery. main.py reads
            # this error to make the service exit in failure — keep the "send: delivery to"
            # prefix.
            msg_err = f"send: delivery to {destination} failed — {e}"
            print(f"[{profile_name}] ❌ {msg_err}")
            errors.append(msg_err)
            return {"errors": errors, "run_log": run_log + [{
                "node": "send", "icon": "❌",
                "summary": f"delivery failed ({e}) · last delivery date unchanged",
                "duration_s": time.monotonic() - t0}]}

        verb = "written to" if method == "file" else "sent to"
        print(f"[{profile_name}] Email {verb} {destination}")

        # Delivery succeeded → the next window starts from here at the latest. Not for an
        # alert email (model missing, run interrupted): no week was covered, and moving
        # last_sent would shrink the next window over the articles this run never read.
        if state.get("alert"):
            return {"errors": errors, "run_log": run_log + [{
                "node": "send", "icon": "📨",
                "summary": f"alert {verb} {destination} · last delivery date unchanged",
                "duration_s": time.monotonic() - t0}]}
        # Nor for a --no-collect run: no feed was read, so moving last_sent would shrink the
        # next window over entries no run has collected yet.
        if no_collect:
            return {"errors": errors, "run_log": run_log + [{
                "node": "send", "icon": "📨",
                "summary": (f"email {verb} {destination} · last delivery date unchanged "
                            f"(--no-collect: no feed read)"),
                "duration_s": time.monotonic() - t0}]}
        sent_note = f"last delivery date set to {run_date}"
        try:
            store.init_db(db_path, min_chars)
            store.set_meta(db_path, "last_sent", run_date)
        except Exception as e:
            # Rare: email sent but the date not recorded. The next window is the default
            # 7 days (or reaches back to the previous delivery): benign, never a failure.
            msg_err = f"send: email sent but last_sent not recorded — {e}"
            print(f"[{profile_name}] ⚠️ {msg_err}")
            errors.append(msg_err)
            sent_note = "last delivery date NOT recorded"

        attached = " · report attached" if report_html and method != "file" else ""
        retry_note = f" · sent on attempt {n_attempts}" if n_attempts > 1 else ""
        return {"errors": errors, "run_log": run_log + [{
            "node": "send", "icon": "📨",
            "summary": f"email {verb} {destination}{attached} · {sent_note}{retry_note}",
            "duration_s": time.monotonic() - t0}]}

    return send_email


def _archive_md(digest_md: str, email_path: Path, profile_name: str) -> list[str]:
    """The digest's Markdown next to the email (file delivery). Never fatal."""
    path = email_path.with_suffix(".md")
    try:
        path.write_text(digest_md, encoding="utf-8")
    except OSError as e:
        print(f"[{profile_name}] ⚠️ archive not written ({path}): {e}")
        return [f"send: archive not written ({path}): {e}"]
    return []
