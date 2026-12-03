import argparse
import sys
import time
from datetime import date

import httpx
from dotenv import load_dotenv

from trendsonar.chrome import chrome, language_code
from trendsonar.config import ConfigError, feature_warnings, list_profiles, load_profile
from trendsonar.paths import EXAMPLES_HOME, Paths, profile_paths, resolve
from trendsonar.graph import build_graph
from trendsonar.llm import (apply_llm_override, backend as llm_backend, claude_available,
                            llm_settings, use_model_data)
from trendsonar.state import WatchState
from trendsonar.nodes.send import make_send_node
from trendsonar.nodes.synthesize import _render_html, _save_report


# Maximum time to wait for Ollama to answer at the start of the run, in seconds.
#
# Why: the timers are *user* units and `ollama.service` is a *system* unit.
# A user service cannot be ordered after a system service, so the `After=ollama.service` /
# `After=network-online.target` directives of the .service file have no effect.
# With `Persistent=true`, a missed slot (server off) is caught up a few seconds after the
# boot — before Ollama has loaded and before DNS answers.
# Observed on 2026-09-04: local-ai run launched 7 s after the boot, Ollama unreachable,
# the week's digest lost. We therefore wait on the Python side rather than the systemd side.
# (The review of 2026-10-07 showed that these runs at boot mostly came from a `Requires=`
# in the timers, which launched ALL profiles at every startup — removed.
# The wait remains necessary: `Persistent=true` always catches up a missed slot.)
OLLAMA_WAIT_TIMEOUT_S  = 300
OLLAMA_WAIT_INTERVAL_S = 10


def wait_for_ollama(base_url: str) -> set[str] | None:
    """
    Poll GET /api/tags until Ollama answers, within the timeout limit.
    Returns the set of installed models, or None if Ollama never answered.

    Ollama exposes the installed models on /api/tags. A name without an explicit tag
    (e.g. "bge-m3") appears there as "bge-m3:latest".
    """
    deadline = time.monotonic() + OLLAMA_WAIT_TIMEOUT_S
    attempt = 0
    while True:
        attempt += 1
        try:
            resp = httpx.get(f"{base_url}/api/tags", timeout=10)
            resp.raise_for_status()
            models = {m["name"] for m in resp.json().get("models", [])}
            if attempt > 1:
                print(f"[preflight] Ollama available after {attempt} attempts")
            return models
        except Exception as e:
            if time.monotonic() >= deadline:
                print(f"[preflight] Ollama still unreachable after "
                      f"{OLLAMA_WAIT_TIMEOUT_S}s ({attempt} attempts): {e}")
                return None
            if attempt == 1:
                print(f"[preflight] Ollama unreachable ({e}) — "
                      f"waiting up to {OLLAMA_WAIT_TIMEOUT_S}s…")
            time.sleep(OLLAMA_WAIT_INTERVAL_S)


def check_models(profile: dict) -> list[str]:
    """
    Check BEFORE launching the pipeline that the configured models (model_filter,
    model_synthesize) are really installed in Ollama. Returns the list of missing names.

    Why: on 2026-07-25, qwen3.5:9b was deleted from Ollama (model housekeeping) and the
    pipeline ran for 5 weeks producing empty digests, with no visible error.
    A missing model is not an error "of one article": the whole run is invalid, so better
    to know before the pipeline starts.

    Ollama unreachable is treated as a missing model (same consequence), but after a wait:
    when the server starts, Ollama takes a few tens of seconds to answer.
    A model that is really absent will not install itself: no useful wait.
    """
    ollama_cfg = profile["settings"]["ollama"]
    wanted = [ollama_cfg["model_filter"], ollama_cfg["model_synthesize"]]
    # Claude backend (llm.py): the chat models are Claude's, only the binary is checked.
    # Ollama is still used for embeddings (theme shortlist), which degrade on their own
    # with a warning when Ollama is down — not a reason to cancel the run.
    if llm_backend(profile["settings"]) == "claude_code":
        problem = claude_available(profile["settings"])
        if problem:
            return [problem]
        # Still wait for Ollama at boot: without embeddings the theme shortlist falls back
        # to usage for the whole run, and themes created that way are never redone
        if wait_for_ollama(ollama_cfg["base_url"]) is None:
            print("[preflight] ⚠️ Ollama unreachable: themes will be shortlisted by usage "
                  "this run (embeddings unavailable)")
        return []

    installed = wait_for_ollama(ollama_cfg["base_url"])
    if installed is None:
        return [f"Ollama unreachable at {ollama_cfg['base_url']} "
                f"after waiting {OLLAMA_WAIT_TIMEOUT_S}s"]

    def is_installed(name: str) -> bool:
        return name in installed or (":" not in name and f"{name}:latest" in installed)

    return [name for name in wanted if not is_installed(name)]


def select_model_data(profile: dict) -> None:
    """
    With the Claude backend, the run reads and writes that model's own database and archive
    (llm.use_model_data) and the digest header names the model. No-op with Ollama.
    """
    note = use_model_data(profile)
    if note:
        print(f"[{profile['name']}] ⚠️ {note}")
    if llm_backend(profile["settings"]) == "claude_code":
        model = llm_settings(profile["settings"])["claude_model"]
        profile["display_name"] = f"{profile.get('display_name') or profile['name']} · {model}"


def send_alert(profile: dict, profile_name: str, run_date: str, missing: list[str]):
    """
    Send an alert email (in place of the digest) when a model is missing.
    The user reads emails, not the systemd journal: the alert must arrive through the
    same channel as the digest. The report is also archived in data/reports/ like a normal
    digest.

    The retries are those of the send node (SEND_RETRY_DELAYS_S): the first cause of alert
    is a run right after the boot, when DNS is not yet resolving.

    The email is in the digest language (trendsonar/chrome.py) with translate=False: no
    model call here, Ollama is what may be missing — another language than en/fr uses its
    cached translation, or English.
    """
    t = chrome(profile, translate=False)
    items = "\n".join(f"- `{m}`" for m in missing)
    if llm_backend(profile.get("settings") or {}) == "claude_code":
        # The Claude backend's only preflight failure is a missing binary (llm.py)
        title, fix = t["alert_claude_title"], t["alert_claude_fix"]
    else:
        title, fix = t["alert_ollama_title"], t["alert_ollama_fix"]
    note = (
        f"## {t['alert_cancelled'].format(title=title)}\n\n{items}\n\n"
        f"{t['alert_not_launched']} {fix}"
    )
    html = _render_html(note, run_date, 0, profile_name, language_code(profile),
                        display_name=profile.get("display_name"), t=t)
    # `force` comes from the profile (set by run()): the variable does not exist in this
    # scope, and its absence made the alert crash on a NameError — the "model not found"
    # email never went out (review of 2026-10-07, regression of 2026-09-07).
    _save_report(html, run_date, profile_name, profile.get("force", False),
                 reports_dir=profile_paths(profile).reports(profile_name))

    # The send node catches its errors and retries itself: we read its return value to know
    # whether it went out. Best effort: otherwise, the systemd journal and the archived
    # report remain the only traces. The service exits with an error, visible in
    # `systemctl --user`.
    result = make_send_node(profile)({"digest_html": html, "run_date": run_date,
                                      "errors": [], "run_log": []})
    if result.get("errors"):
        print(f"[{profile_name}] Alert email definitively not sent")


def send_failure(profile: dict, profile_name: str, run_date: str, exc: Exception, trace: str):
    """
    "Run interrupted" email when the pipeline raises an uncaught exception.

    Same channel as the digest, for the same reason as send_alert: the user reads
    emails, not journalctl. If the send fails despite the send node's retries, the systemd
    journal keeps the full trace.

    In the digest language (trendsonar/chrome.py), without any model call; the error and
    the trace stay as Python wrote them.
    """
    t = chrome(profile, translate=False)
    # The trace is put in an indented code block: _md_to_html escapes it, nothing is interpreted
    last_lines = "\n".join("    " + line for line in trace.strip().splitlines()[-12:])
    command = f"`journalctl --user -u trendsonar@{profile_name}`"
    note = (
        f"## {t['failure_title'].format(error_type=type(exc).__name__)}\n\n"
        f"{t['failure_error'].format(error=exc)}\n\n"
        f"{t['failure_nothing_seen']}\n\n"
        f"{t['failure_trace'].format(command=command)}\n\n"
        f"{last_lines}"
    )
    html = _render_html(note, run_date, 0, profile_name, language_code(profile),
                        display_name=profile.get("display_name"), t=t)
    _save_report(html, run_date, profile_name, profile.get("force", False),
                 reports_dir=profile_paths(profile).reports(profile_name))
    try:
        make_send_node(profile)({"digest_html": html, "run_date": run_date,
                                 "errors": [], "run_log": []})
    except Exception as send_exc:
        print(f"[{profile_name}] \"Run interrupted\" email not sent: {send_exc}")


def run(profile_name: str, force: bool = False, dry_run: bool = False,
        paths: Paths | None = None, llm: str | None = None, no_collect: bool = False):
    """
    Run the complete pipeline for a given profile.
    - force=True: bypasses the SQLite dedup (useful to test without waiting for the next day)
    - llm: "ollama" | "claude" | "claude:<model>" — overrides settings.yaml > llm for this run
    - no_collect=True: no feed is read; the run works on the stored corpus only
    Exits with an error code (visible in systemd) if an Ollama model is missing.

    An invalid configuration exits before anything else, without an email: the delivery
    settings themselves may be what is wrong. The message names each file and key.
    """
    try:
        profile = load_profile(profile_name, paths)
        if llm:
            apply_llm_override(profile["settings"], llm)
    except (ConfigError, ValueError) as e:
        print(f"[{profile_name}] ❌ {e}", file=sys.stderr)
        sys.exit(2)
    run_date = date.today().isoformat()
    try:
        select_model_data(profile)
    except Exception as e:
        # Seeding the model's data (llm.py) runs before the graph: an error here (disk full,
        # locked database) must still send the "run interrupted" email
        import traceback
        print(f"[{profile_name}] ❌ model data not ready: {e}")
        send_failure(profile, profile_name, run_date, e, traceback.format_exc())
        sys.exit(1)
    profile["no_collect"] = no_collect
    # --dry-run implies --force: a test does not consume the dedup, and marks nothing as seen
    profile["force"] = force or dry_run  # passed to the dedup and send nodes via the profile dict
    profile["dry_run"] = dry_run         # send does not send; archives always "-force-"

    # Preflight check: does Ollama answer, and do the configured models exist?
    missing = check_models(profile)
    if missing:
        print(f"[{profile_name}] ❌ model(s) not available: {missing} — run cancelled")
        send_alert(profile, profile_name, run_date, missing)
        sys.exit(1)

    graph = build_graph(profile)

    # Initial state of the graph — most fields are filled in by the successive nodes
    initial: WatchState = {
        "profile": profile_name,
        "articles_raw": [],
        "articles_read": [],
        "articles_rejected": [],
        "articles_filtered": [],
        "articles_scored": [],
        "digest_html": "",
        "digest_md": "",
        "audit": {},
        "grounding": [],
        "figures": [],
        "report_path": "",
        "corpus": [],
        "run_date": run_date,
        "errors": [],
        "regulatory_context": "",
        "regulatory_prompt": "",
        "trends": [],
        "trends_info": {},
        "run_log": [],
    }

    print(f"[{profile_name}] Starting — {initial['run_date']}")
    try:
        result = graph.invoke(initial)
    except Exception as e:
        # Last safety net. Each node catches its own errors, but an exception outside their
        # try (bug, corrupted database) used to kill the run silently: no email, nothing but
        # the systemd journal, which the user does not read. No article is marked as seen
        # (only `send` does that, after a successful send): they will all come back on the
        # next run.
        import traceback
        trace = traceback.format_exc()
        print(f"[{profile_name}] ❌ Run interrupted: {e}\n{trace}")
        send_failure(profile, profile_name, run_date, e, trace)
        sys.exit(1)

    # Full log in systemd: the digest only shows the nodes executed before it, so `send`
    # never appears there. Here, we see the whole pipeline.
    for entry in result.get("run_log", []):
        print(f"[{profile_name}] {entry['icon']} {entry['node']}: "
              f"{entry['summary']} ({entry['duration_s']:.1f}s)")

    if result["errors"]:
        print(f"[{profile_name}] Errors: {result['errors']}")

    # The digest covers the sliding-window corpus, not only the articles kept today: the
    # old count displayed "0 articles in the digest" for runs that had in fact sent a
    # 50-article digest.
    n_corpus = len(result.get("corpus") or [])
    n_new = len(result.get("articles_filtered") or [])
    print(f"[{profile_name}] Done — digest over {n_corpus} corpus articles "
          f"({n_new} kept today).")

    # A digest written but never sent is a failure of the run, not a detail of the log.
    # On 2026-10-12, the security send failed on DNS and the service ended "Finished":
    # nothing in `systemctl --user --failed` showed it.
    # Exact prefix: "email sent but marking failed" is not a failed send.
    # (Must match the error message built in src/trendsonar/nodes/send.py.)
    if any(e.startswith("send: delivery to") for e in result["errors"]):
        sys.exit(1)


def check(profile_names: list[str], paths: Paths) -> int:
    """
    Validate the configuration without running anything: settings, profile files, feature
    data files, SMTP credentials, and — one attempt, no wait — Ollama and its models.
    Prints one line per problem; returns the process exit code (0 = ready to run).
    """
    import os

    print(f"Configuration: {paths.config_dir} ({paths.origin})")
    print(f"Data:          {paths.data_dir}")
    print(f"Credentials:   {paths.dotenv}" + ("" if paths.dotenv.is_file() else " (absent)"))
    if not paths.settings_file.is_file():
        print(f"❌ {paths.settings_file}: file not found")
        return 1
    names = profile_names or list_profiles(paths)
    if not names:
        print(f"❌ no profile found in {paths.profiles_dir}")
        return 1

    failed = False
    settings = None
    for name in names:
        try:
            profile = load_profile(name, paths)
        except (ConfigError, ValueError) as e:
            failed = True
            print(f"❌ {name}: {e}")
            continue
        settings = profile["settings"]
        warnings = feature_warnings(profile)
        features = ", ".join(profile["features"]) or "none"
        print(f"{'⚠️ ' if warnings else '✅'} {name}: {len(profile['sources'])} feeds, "
              f"features: {features}")
        for w in warnings:
            print(f"   ⚠️ {w}")

    if settings is None:
        return 1
    if settings["delivery"]["method"] == "smtp":
        missing = [v for v in ("EMAIL_SENDER", "EMAIL_PASSWORD") if not os.environ.get(v)]
        if missing:
            failed = True
            print(f"❌ delivery smtp: environment variable(s) not set: {', '.join(missing)} "
                  f"(put them in {paths.dotenv}; `trendsonar init` ships a .env.example)")
    ollama = settings["ollama"]
    claude_backend = llm_backend(settings) == "claude_code"
    if claude_backend:
        problem = claude_available(settings)
        if problem:
            failed = True
            print(f"❌ llm: {problem}")
        else:
            print(f"✅ llm: claude_code ({llm_settings(settings)['claude_model']}) — Ollama "
                  f"is only used for embeddings")
    try:
        resp = httpx.get(f"{ollama['base_url']}/api/tags", timeout=5)
        resp.raise_for_status()
        installed = {m["name"] for m in resp.json().get("models", [])}
        for key in ([] if claude_backend else ["model_filter", "model_synthesize"]):
            name = ollama[key]
            if name not in installed and f"{name}:latest" not in installed:
                failed = True
                print(f"❌ ollama: {key} `{name}` is not installed (ollama pull {name})")
        # The embedding model is a warning, not a failure: without it the filter still
        # tags themes, with a shortlist by usage instead of by similarity (themes.py)
        embed = ollama.get("model_embed", "bge-m3")
        if embed not in installed and f"{embed}:latest" not in installed:
            print(f"⚠️ ollama: model_embed `{embed}` is not installed (ollama pull {embed}) — "
                  f"themes will be shortlisted by usage, not by similarity")
    except Exception as e:
        # With the Claude backend Ollama only serves embeddings: a warning, as for bge-m3
        failed = failed or not claude_backend
        print(f"{'⚠️' if claude_backend else '❌'} ollama: unreachable at "
              f"{ollama['base_url']} — {e}")
    print("❌ configuration not ready" if failed else "✅ configuration ready")
    return 1 if failed else 0


def init(paths: Paths) -> int:
    """
    Create a configuration folder from the examples shipped in the package. Never overwrites:
    a folder that already holds anything is someone's configuration (a settings.yaml, or
    customized profiles waiting for one), so nothing is copied into it.
    """
    import shutil

    target = paths.config_dir
    if target.exists() and any(target.iterdir()):
        print(f"❌ {target} is not empty — nothing copied. "
              f"Edit what is there, or move the folder away to start again.")
        return 1
    source = EXAMPLES_HOME / "config"
    shutil.copytree(source, target, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    # No example profile is shipped since 2026-12-03: a profile is a description of ITS
    # reader (reader.yaml), and an example written for someone else gave digests tuned for
    # someone else
    print(f"✅ Configuration created in {target} ({paths.origin})\n"
          f"   Data:     {paths.data_dir}\n"
          f"Next steps:\n"
          f"   1. ollama pull the models named in {paths.settings_file}\n"
          f"   2. trendsonar configure — an interview writes the profile's reader brief\n"
          f"      (or write {paths.profiles_dir}/<name>/ by hand, see docs/writing-a-profile.md)\n"
          f"   3. trendsonar check, then trendsonar run --profile <name>   (the digest is\n"
          f"      written under {paths.data_dir / 'reports'})\n"
          f"   For email delivery: copy {target / '.env.example'} to {paths.dotenv}, fill it in,\n"
          f"   then set delivery.method: smtp")
    return 0


def daemon(profile_name: str, paths: Paths):
    """
    Troubleshooting mode: an APScheduler loop that runs the profile EVERY DAY at
    digest.schedule_hour. It does NOT reproduce a weekly schedule — the systemd timers of
    deploy/systemd/ are the normal route; this is a fallback for a machine without them.
    """
    from apscheduler.schedulers.blocking import BlockingScheduler

    try:
        profile = load_profile(profile_name, paths)
    except (ConfigError, ValueError) as e:
        print(f"[{profile_name}] ❌ {e}", file=sys.stderr)
        sys.exit(2)
    digest_cfg = profile["settings"].get("digest") or {}
    hour = digest_cfg.get("schedule_hour", 7)

    # No time zone configured → APScheduler uses the machine's local time zone.
    scheduler = BlockingScheduler(timezone=digest_cfg.get("timezone") or None)
    scheduler.add_job(run, "cron", args=[profile_name],
                      kwargs={"paths": paths}, hour=hour, minute=0)
    print(f"[{profile_name}] Scheduler active — DAILY run at {hour}:00 "
          f"(fallback mode: the normal route is a systemd timer)")
    try:
        scheduler.start()
    except KeyboardInterrupt:
        print("\nStopping.")


def themes_command(args, paths: Paths) -> int:
    """`backfill-themes` and `draft-families` (trendsonar/backfill.py). Exit code 1 on error."""
    from trendsonar.backfill import backfill_themes, draft_families
    try:
        profile = load_profile(args.profile, paths)
        if args.llm:
            apply_llm_override(profile["settings"], args.llm)
    except (ValueError, ConfigError) as e:
        print(f"❌ {e}")
        return 1
    select_model_data(profile)
    missing = check_models(profile)
    if missing:
        print(f"❌ model(s) not available: {', '.join(missing)}")
        return 1
    if args.command == "backfill-themes":
        if args.months < 1:
            print("❌ --months must be at least 1")
            return 1
        result = backfill_themes(profile, months=args.months, limit=args.limit)
        return 1 if result.get("aborted") else 0
    return 0 if draft_families(profile) else 1


def build_parser() -> argparse.ArgumentParser:
    home_help = ("Folder holding config/, data/ and .env (default: $TRENDSONAR_HOME, then the "
                 "current directory if it holds config/settings.yaml, then "
                 "~/.config/trendsonar + ~/.local/share/trendsonar)")
    # Accepted before or after the command. The subcommand copy must not have a default:
    # argparse would overwrite `trendsonar --home X run` with the subcommand's None.
    home = argparse.ArgumentParser(add_help=False)
    home.add_argument("--home", default=argparse.SUPPRESS, help=home_help)

    llm_help = ("Model for every LLM call of this run: `ollama` (the local models of "
                "settings.yaml), `claude` or `claude:<model>` (headless Claude Code on your "
                "subscription, e.g. claude:haiku, claude:opus). Default: settings.yaml > llm")

    parser = argparse.ArgumentParser(
        prog="trendsonar",
        description="Detects the underlying trends of a domain from RSS feeds, with open-weight "
                    "LLMs through Ollama.")
    parser.add_argument("--home", default=None, help=home_help)
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    run_p = sub.add_parser("run", parents=[home], help="Run the pipeline once for a profile")
    run_p.add_argument("--profile", required=True, help="Profile name (a folder of <config>/profiles)")
    run_p.add_argument("--force", action="store_true",
                       help="Ignore the « seen » state (re-run without waiting for new articles)")
    run_p.add_argument("--dry-run", action="store_true",
                       help="Whole pipeline, nothing delivered, nothing marked seen "
                            "(implies --force, archive set apart)")
    run_p.add_argument("--llm", default=None, help=llm_help)
    run_p.add_argument("--no-collect", action="store_true",
                       help="Read no feed: work on the stored corpus only (compare models on "
                            "identical articles)")

    check_p = sub.add_parser("check", parents=[home],
                             help="Validate the configuration, credentials and Ollama")
    check_p.add_argument("--profile", help="Only this profile (default: all)")

    configure_p = sub.add_parser(
        "configure", parents=[home],
        help="Interview that writes a profile's reader brief (reader.yaml)")
    configure_p.add_argument("--profile", default=None,
                             help="Refine this profile's brief (default: create a new profile)")
    only = configure_p.add_mutually_exclusive_group()   # one step alone, never both
    only.add_argument("--sources", action="store_true",
                      help="Only propose sources for an existing profile (--profile)")
    only.add_argument("--validate", action="store_true",
                      help="Only check an existing profile's brief on real articles of its "
                           "sources (--profile)")
    configure_p.add_argument("--llm", default=None, help=llm_help)

    sub.add_parser("init", parents=[home],
                   help="Create a configuration folder from the shipped examples")

    daemon_p = sub.add_parser("daemon", parents=[home],
                              help="Troubleshooting: run a profile every day at digest.schedule_hour")
    daemon_p.add_argument("--profile", required=True)

    backfill_p = sub.add_parser(
        "backfill-themes", parents=[home],
        help="Tag the last months of a profile's corpus with themes (theme history)")
    backfill_p.add_argument("--profile", required=True)
    backfill_p.add_argument("--months", type=int, default=3,
                            help="History depth in months (default: 3)")
    backfill_p.add_argument("--limit", type=int, default=None,
                            help="At most this many articles (to try it out)")
    backfill_p.add_argument("--llm", default=None, help=llm_help)

    draft_p = sub.add_parser(
        "draft-families", parents=[home],
        help="Write a draft families.yaml from a profile's themes, to edit")
    draft_p.add_argument("--profile", required=True)
    draft_p.add_argument("--llm", default=None, help=llm_help)

    # Its own options (--last, --details, --json…) are passed through to audit_report.main.
    sub.add_parser("audit-report", parents=[home], add_help=False,
                   help="Audit ratings over time (options: trendsonar audit-report --help)")
    return parser


def main(argv: list[str] | None = None):
    parser = build_parser()
    args, extra = parser.parse_known_args(argv)
    if extra and args.command != "audit-report":
        parser.error(f"unrecognized arguments: {' '.join(extra)}")
    paths = resolve(args.home)
    # Credentials (EMAIL_SENDER, EMAIL_PASSWORD…) from the configuration's own .env — never
    # from a file found by walking up from the code (see paths.py). Variables already set in
    # the environment win.
    if paths.dotenv.is_file():
        load_dotenv(paths.dotenv, override=False)

    if args.command == "check":
        sys.exit(check([args.profile] if args.profile else [], paths))
    if args.command == "init":
        sys.exit(init(paths))
    if args.command == "configure":
        from trendsonar.configure import configure
        sys.exit(configure(paths, profile_name=args.profile, llm_spec=args.llm,
                           sources_only=args.sources, validate_only=args.validate))
    if args.command == "run":
        run(args.profile, force=args.force, dry_run=args.dry_run, paths=paths,
            llm=args.llm, no_collect=args.no_collect)
    elif args.command in ("backfill-themes", "draft-families"):
        sys.exit(themes_command(args, paths))
    elif args.command == "daemon":
        daemon(args.profile, paths)
    elif args.command == "audit-report":
        from trendsonar import audit_report
        home = ["--home", args.home] if args.home else []
        sys.exit(audit_report.main(home + extra))


if __name__ == "__main__":
    main()
