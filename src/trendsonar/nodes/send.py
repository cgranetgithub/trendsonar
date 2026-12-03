import os
import smtplib
import ssl
import time
from pathlib import Path

from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from trendsonar.chrome import chrome
from trendsonar.state import Article
from trendsonar.nodes.dedup import _init_db, _mark_seen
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


def make_send_node(profile: dict):
    """
    Creates the delivery node for a given profile.

    `settings.yaml > delivery.method`:
    - smtp: an email. SMTP settings from settings.yaml, credentials from the environment
      variables, recipient and subject from the profile's profile.yaml;
    - file: the digest is written to its archive path under the data directory, and that
      file is the delivery.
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
    force = profile.get("force", False)  # in --force, seen_articles is not polluted

    def send_email(state: dict) -> dict:
        """
        Delivers the HTML digest (email or file), then — and only if delivery succeeded —
        marks the scored articles as "seen" in the database.

        SMTP credentials (EMAIL_SENDER, EMAIL_PASSWORD) are read from the environment
        variables, which main.py loads from a .env file.

        It is here, and nowhere else, that `seen_articles` is fed. As long as the digest has
        not gone out, today's articles remain "new" and will be re-collected on the next
        run: an Ollama or Gmail outage costs a run, not the articles.
        """
        t0 = time.monotonic()
        errors = list(state.get("errors", []))

        # Systematic cleanup of the slot reserved for the quality sections.
        # `send` is the only node always executed whatever the path: this is therefore where
        # the marker must disappear, otherwise it would leak into the email as soon as an
        # upstream node is disabled or fails.
        from trendsonar.nodes.synthesize import AUDIT_REPORT_SLOT, AUDIT_SLOT, DOSSIER_SLOT
        digest_html = (state.get("digest_html", "")
                       .replace(AUDIT_SLOT, "").replace(AUDIT_REPORT_SLOT, "")
                       .replace(DOSSIER_SLOT, ""))

        # Re-archiving of the HTML actually sent. `synthesize` already wrote a version, but
        # the nodes that follow it (grounding, audit) add their sections to it: without this
        # step, the report on disk would not match the email received, and the archive is
        # precisely what is reread weeks later to understand a digest.
        # We rewrite the file `synthesize` produced, whose path it put in the state.
        # Recomputing the path here would create a second file in --force mode, where the
        # name carries a timestamp so as not to overwrite the morning digest.
        report_path = state.get("report_path", "")
        if digest_html and report_path:
            try:
                Path(report_path).write_text(digest_html, encoding="utf-8")
            except Exception as e:
                print(f"[{profile_name}] ⚠️ re-archiving impossible: {e}")
        if digest_html and profile.get("dry_run"):
            # --dry-run: the whole pipeline ran and the digest is archived alongside
            # ("-force-HHMM"), but no email goes out and nothing is marked seen. Used to
            # validate a change on all profiles without saturating Gmail ("421 Server
            # busy" after about ten close-together sendings, 2026-09-07).
            log_entry = {
                "node":       "send",
                "icon":       "🧪",
                "summary":    f"dry-run: email not sent · archive {report_path or '—'} · no article marked seen",
                "duration_s": time.monotonic() - t0,
            }
            return {"run_log": list(state.get("run_log", [])) + [log_entry]}
        if not digest_html:
            # No content → nothing is sent, so nothing is marked seen.
            log_entry = {
                "node":       "send",
                "icon":       "📭",
                "summary":    "no digest to send · no article marked seen",
                "duration_s": time.monotonic() - t0,
            }
            return {"run_log": list(state.get("run_log", [])) + [log_entry]}

        n_attempts = 1
        destination = recipient
        try:
            if method == "file":
                # The archive IS the delivery: written again here, with the failure checked,
                # because the re-archiving above only warns. Without an archive path in the
                # state (an alert email, or synthesize could not write), the path is computed.
                from trendsonar.nodes.synthesize import _report_path
                target = (Path(report_path) if report_path else
                          _report_path(state["run_date"], profile_name, ".html", force,
                                       reports_dir=paths.reports(profile_name)))
                destination = str(target)
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(digest_html, encoding="utf-8")
            else:
                sender = os.environ["EMAIL_SENDER"]
                password = os.environ["EMAIL_PASSWORD"]
                # The profile's subject as written; without one, the chrome catalog's in
                # the digest language. translate=False: never a model call at delivery
                # time (the translation, if any, was cached by the writer)
                subject = (subject_template.format(date=state["run_date"])
                           if subject_template else
                           chrome(profile, translate=False)["subject"].format(
                               name=display_name, date=state["run_date"]))

                # Build the MIME multipart/alternative message
                # (only the HTML part is attached — no plain-text version)
                msg = MIMEMultipart("alternative")
                msg["Subject"] = subject
                msg["From"] = sender
                msg["To"] = recipient
                msg.attach(MIMEText(digest_html, "html", "utf-8"))

                n_attempts = _deliver(smtp_cfg, sender, password, msg, profile_name)
        except Exception as e:
            # Delivery failed (after all the attempts, for SMTP): mark NOTHING. The HTML
            # report is already archived on disk by synthesize, and the articles will come
            # back on the next run. main.py reads this error to make the service exit in
            # failure — keep the "send: delivery to" prefix.
            msg_err = f"send: delivery to {destination} failed — {e}"
            print(f"[{profile_name}] ❌ {msg_err}")
            errors.append(msg_err)
            log_entry = {
                "node":       "send",
                "icon":       "❌",
                "summary":    f"delivery failed ({e}) · no article marked seen",
                "duration_s": time.monotonic() - t0,
            }
            return {"errors": errors, "run_log": list(state.get("run_log", [])) + [log_entry]}

        verb = "written to" if method == "file" else "sent to"
        print(f"[{profile_name}] Digest {verb} {destination}")

        # Delivery succeeded → the scored articles must never come back.
        # We mark ALL those with a reliable score, including those under the threshold:
        # rescoring them every week would cost LLM time for a certain rejection.
        # Same for the articles the `read` node turned down for good (text too short,
        # site refusal, nothing extractable): downloading them again every week would
        # give the same verdict. Download failures are in neither list: they are retried.
        scored: list[Article] = list(state.get("articles_scored", []))
        rejected: list[Article] = list(state.get("articles_rejected", []))
        to_mark = scored + rejected
        marked_note = "0 articles marked seen"
        if to_mark and not force:
            try:
                _init_db(db_path)
                _mark_seen(to_mark, db_path)
                marked_note = f"{len(scored)} scored + {len(rejected)} rejected marked seen"
            except Exception as e:
                # Rare case: email sent but database not updated. The articles will be
                # sent again on the next run (duplicates in the digest), which is benign.
                msg_err = f"send: email sent but seen_articles marking failed — {e}"
                print(f"[{profile_name}] ⚠️ {msg_err}")
                errors.append(msg_err)

        force_note = " · --force mode (nothing marked seen)" if force else ""
        retry_note = f" · sent on attempt {n_attempts}" if n_attempts > 1 else ""
        log_entry = {
            "node":       "send",
            "icon":       "📨",
            "summary":    f"digest {verb} {destination} · {marked_note}{force_note}{retry_note}",
            "duration_s": time.monotonic() - t0,
        }
        return {"errors": errors, "run_log": list(state.get("run_log", [])) + [log_entry]}

    return send_email
