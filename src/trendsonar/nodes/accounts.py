"""
Accounts node — "Signals on your accounts", for profiles that enable the `accounts` feature.

Each profile that enables it brings its own accounts, and may set a neutral-tone title and
additional triggers (product launch, environmental commitment…), all read from its
accounts.yaml.

A business-watch digest looks for deep trends, like the other profiles. This block is the
only assumed exception to the "no news tracking" doctrine: an EVENT on a specific account
(funding round, acquisition, new executive, difficulties) is actionable for the reader — it
is the moment to write. It therefore lives in a separate box, under the digest, and only
appears when there is something to say.

Why this is Python and not an LLM. Same philosophy as the grounding node: deciding whether
an article talks about an account is a name match, not an interpretation. An LLM asked
"does this article concern one of my accounts?" ends up finding one — which is exactly the
flaw of the isolated article built up into a story that the doctrine proscribes. Here,
same articles = same signals.

Matching rules, all required:
1. The account's name or an alias appears in the title or summary, as a whole word,
   ignoring case and accents ("Éole" = "Eole").
2. If the account carries a `context`, the article also contains one of those words. This
   is what keeps an account named after a common word ("Resonance") from producing
   false signals.
3. The article contains a trigger word from one of the event categories below. A mere
   mention of the account is not a signal.
4. The article was published less than `max_age_days` days ago: several feeds carry old
   posts, and an acquisition from a year ago is no longer an opportunity.

The articles examined are those of `articles_raw`, i.e. all NEW articles of the run (after
dedup, before the LLM filter). Two intended consequences:
- since the filter scores "trend" relevance, an isolated funding round may get a low score
  there; the block must not depend on that judgment;
- since an article is only marked "seen" after a successful send, each signal is reported
  once, in the digest following its publication, and comes back if the send failed.
"""

import re
import time
import unicodedata
from datetime import datetime, timedelta, timezone
from html import escape
from pathlib import Path

import yaml

from trendsonar.chrome import CHROME_EN, chrome, html_text
from trendsonar.paths import profile_paths, resolve

# Event categories and their trigger words. The patterns apply to the NORMALIZED text
# (lowercase, no accents): "lève" is therefore written "leve". The patterns themselves are
# French AND English on purpose: they are matched against the articles, which come in both
# languages — only the category labels (displayed) are translated.
#
# Each pattern is deliberately narrow. "levé" alone ("le voile est levé") or "LBO" (which
# appears in a fund name such as LBO Atlantique) would produce false signals; we require wordings that
# really designate the event.
TRIGGERS: list[tuple[str, re.Pattern]] = [
    ("Funding round", re.compile(
        r"\bleve(?:e|nt)?\s+(?:de\s+fonds|\d|un|une|des|pres|plus|pas\s+moins)"
        r"|\blevee\s+de\s+fonds|\btour\s+de\s+table|\bserie\s+[a-d]\b|\bamorcage\b"
        r"|\braise[sd]?\b|\bfunding\s+round|\bfundrais|\bseed\s+(?:round|funding)"
        r"|\bseries\s+[a-d]\b"
    )),
    ("Acquisition / sale", re.compile(
        r"\brachet|\brachat\b|\bacquiert\b|\bacquisition\b|\bacquires?\b|\bacquired\b"
        r"|\bcession\b|\bcede\b|\bfusion(?:ne)?\b|\bmerger\b|\bbuild[\s-]up\b"
        r"|\bentre\s+au\s+capital|\bprend\s+une\s+participation|\bmajority\s+stake"
    )),
    ("Leadership / hiring", re.compile(
        r"\bnomme(?:e|s)?\b|\bnomination\b|\bappoint(?:s|ed)?\b"
        r"|\bnouv(?:eau|elle)\s+(?:ceo|cto|cpo|directeur|directrice|president|presidente)"
        r"|\bnew\s+(?:ceo|cto|cpo|chief)|\bdirect(?:eur|rice)\s+general"
        r"|\bchief\s+(?:executive|technology|product)\s+officer"
        r"|\brecrute\b|\brecrutement\b|\bhiring\b|\bjoins\s+as\b"
    )),
    ("New fund", re.compile(
        r"\bnouveau\s+fonds\b|\bpremier\s+closing\b|\bclosing\s+final\b|\bfinal\s+close\b"
        r"|\bfirst\s+close\b|\blance\s+un\s+fonds\b|\bnew\s+fund\b"
    )),
    ("Difficulties", re.compile(
        r"\bredressement\s+judiciaire|\bliquidation\b|\bplan\s+social\b|\blicenci"
        r"|\blayoffs?\b|\brestructuration\b|\brestructuring\b|\bprocedure\s+de\s+sauvegarde"
    )),
]

# Display order: priority accounts first, as in the CRM. The French keys are the values
# found in the existing accounts.yaml files (exported from the CRM); the English ones are
# accepted too, so the files can be translated without touching the code.
PRIORITY_ORDER = {"Haute": 0, "Moyenne": 1, "Basse": 2, "High": 0, "Medium": 1, "Low": 2}


def normalize(text: str) -> str:
    """
    Brings a text to a comparable form: lowercase, no accents, typographic apostrophes and
    dashes unified, whitespace collapsed.

    Accents are removed by Unicode decomposition (NFKD) then stripping the combining marks:
    "Éole" becomes "eole", which also matches English headlines that write "Eole"
    without the accent.
    """
    if not text:
        return ""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(c for c in decomposed if not unicodedata.combining(c))
    stripped = stripped.replace("’", "'").replace("–", "-").replace("—", "-")
    return re.sub(r"\s+", " ", stripped).strip().lower()


def term_pattern(term: str) -> re.Pattern:
    """
    Pattern that finds `term` as a whole word in a normalized text.

    Boundaries are expressed with lookarounds on [a-z0-9] rather than \\b: \\b does not work
    for a term that starts or ends with a symbol ("Johnson & Johnson"), and this is what
    guarantees that "Acme" does not match "Acmesoft". A space in the term accepts any
    whitespace in the text.
    """
    body = r"\s+".join(re.escape(part) for part in normalize(term).split(" "))
    return re.compile(rf"(?<![a-z0-9]){body}(?![a-z0-9])")


def compile_accounts(raw_accounts: list[dict]) -> list[dict]:
    """
    Prepares the accounts read from accounts.yaml: one pattern per name or alias, one
    pattern per context word. Done once when the node is built, not for each article.
    """
    compiled = []
    for acc in raw_accounts or []:
        name = (acc.get("name") or "").strip()
        if not name:
            continue  # an entry without a name cannot match anything
        names = [name] + [a for a in (acc.get("aliases") or []) if a]
        compiled.append({
            "name":     name,
            "kind":     acc.get("kind", ""),
            "priority": acc.get("priority", "Basse"),
            "names":    [term_pattern(n) for n in names],
            "context":  [term_pattern(c) for c in (acc.get("context") or []) if c],
        })
    return compiled


def compile_extra_triggers(raw: list[dict] | None) -> list[tuple[str, re.Pattern]]:
    """
    Profile-specific triggers, read from accounts.yaml > settings.extra_triggers.

    The common triggers (TRIGGERS) say when to WRITE to an account in a business context:
    funding round, acquisition, appointment. Another profile may have its own moments: for a
    design agency, a client launching a range or announcing an environmental commitment is a
    reason to call back. These triggers are ADDED to the
    common ones, they do not replace them.

    Expected format, one entry per category:
        - label: "Product launch"
          patterns: ["\\blance\\b", "nouvelle gamme"]
    The patterns are regular expressions applied to the NORMALIZED text (lowercase, no
    accents): one therefore writes "reemploi" and not "réemploi". The patterns of one
    category are joined by an "or". An invalid regex raises an error when the node is
    built, which reports it at run time like any file-reading error.
    """
    compiled = []
    for entry in raw or []:
        label = (entry.get("label") or "").strip()
        patterns = [p for p in (entry.get("patterns") or []) if p]
        if not label or not patterns:
            continue  # a category without a name or a pattern cannot trigger anything
        compiled.append((label, re.compile("|".join(f"(?:{p})" for p in patterns))))
    return compiled


def detect_events(text_norm: str,
                  triggers: list[tuple[str, re.Pattern]] | None = None) -> list[str]:
    """
    Event categories present in a normalized text, in the order of `triggers`
    (TRIGGERS by default).
    """
    triggers = TRIGGERS if triggers is None else triggers
    return [label for label, pattern in triggers if pattern.search(text_norm)]


def account_mentioned(account: dict, text_norm: str) -> bool:
    """
    True if the account is named in the text AND, when it carries a context, if one of
    the context words appears there too.
    """
    if not any(p.search(text_norm) for p in account["names"]):
        return False
    if account["context"] and not any(p.search(text_norm) for p in account["context"]):
        return False
    return True


def _published_at(article: dict) -> datetime | None:
    """Publication date of the article, None if missing or unreadable."""
    raw = article.get("published") or ""
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return None
    # A date without a timezone is read as UTC, as the collect node does.
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def match_signals(articles: list[dict], accounts: list[dict], max_age_days: int,
                  now: datetime | None = None,
                  triggers: list[tuple[str, re.Pattern]] | None = None) -> list[dict]:
    """
    Matches articles to accounts. Returns one row per (account, article) pair, sorted by
    account priority, then account name, then descending date.

    One article can produce several rows: "Fund A leads Startup B's round" concerns two
    accounts, and the reader wants to see it under each. The same article received from two
    feeds (same URL) appears only once per account.

    `now` is injectable so that tests do not depend on the clock. `triggers` replaces the
    list of triggers (TRIGGERS by default): the node passes the common triggers followed by
    those of the profile.
    """
    now = now or datetime.now(timezone.utc)
    oldest = now - timedelta(days=max_age_days)
    signals, seen = [], set()

    for art in articles or []:
        published = _published_at(art)
        if published is None or published < oldest:
            continue  # when in doubt about the date, stay silent
        text_norm = normalize(f"{art.get('title', '')} {art.get('summary', '')}")
        events = detect_events(text_norm, triggers)
        if not events:
            continue  # a mention without an event is not a signal
        for acc in accounts:
            if not account_mentioned(acc, text_norm):
                continue
            key = (acc["name"], art.get("url", ""))
            if key in seen:
                continue
            seen.add(key)
            signals.append({
                "account":   acc["name"],
                "kind":      acc["kind"],
                "priority":  acc["priority"],
                "events":    events,
                "title":     art.get("title", ""),
                "url":       art.get("url", ""),
                "source":    art.get("source", ""),
                "published": published,
            })

    # Three successive stable sorts, from the secondary criterion to the primary one.
    signals.sort(key=lambda s: s["published"], reverse=True)
    signals.sort(key=lambda s: s["account"].lower())
    signals.sort(key=lambda s: PRIORITY_ORDER.get(s["priority"], 3))
    return signals


# Default title of the box, in English (the chrome catalog's `acc_title`, translated in the
# digest language at render time). A business-watch profile addresses the reader
# informally; a neutral-tone profile (an agency demo deliverable) replaces it via
# accounts.yaml > settings.title, which is shown as written, in any language.
DEFAULT_TITLE = CHROME_EN["acc_title"]

# The built-in event categories (TRIGGERS labels, which stay English: they are the keys the
# signals carry) → their label in the chrome catalog. The profile's extra_triggers have no
# entry: their label is the profile's own words, shown as written.
EVENT_KEYS = {
    "Funding round": "ev_funding",
    "Acquisition / sale": "ev_acquisition",
    "Leadership / hiring": "ev_leadership",
    "New fund": "ev_fund",
    "Difficulties": "ev_difficulties",
}


def render_signals(signals: list[dict], max_signals: int, title: str | None = None,
                   t: dict | None = None) -> str:
    """
    HTML box of the signals. Empty string if there are none: silence is the normal case,
    and a "no signal" box would bring nothing.
    `title`: the profile's own box title (accounts.yaml > settings.title), else the chrome
    catalog's. `t`: the chrome catalog of the digest language, English by default.
    """
    if not signals:
        return ""
    t = t or CHROME_EN
    title = title or t["acc_title"]

    blue = "#0f3460"
    shown = signals[:max_signals]
    rows = []
    for s in shown:
        # Built-in categories in the digest language, the profile's own labels as written
        events = " · ".join(t[EVENT_KEYS[e]] if e in EVENT_KEYS else e for e in s["events"])
        # `article_title` and not `title`: the latter is the box title, passed as a
        # parameter, and would be overwritten by the last article's title in the loop.
        article_title = escape(s["title"]) or html_text(t, "acc_untitled")
        # Only http(s) becomes a link, as in the sources list: a feed entry linking to
        # javascript:… must not become a clickable href in the email or the HTML archive.
        url = s["url"] or ""
        link = (f"<a href='{escape(url, quote=True)}'>{article_title}</a>"
                if url.startswith(("http://", "https://")) else article_title)
        rows.append(
            f"<tr>"
            f"<td style='padding:6px 8px;vertical-align:top;white-space:nowrap'>"
            f"<strong>{escape(s['account'])}</strong><br>"
            f"<span style='color:#888;font-size:0.8em'>{escape(s['kind'])}</span></td>"
            f"<td style='padding:6px 8px;vertical-align:top'>"
            f"{escape(events)}</td>"
            f"<td style='padding:6px 8px;vertical-align:top'>{link}<br>"
            f"<span style='color:#888;font-size:0.8em'>{escape(s['source'])} · "
            f"{s['published'].strftime('%Y-%m-%d')}</span></td>"
            f"</tr>"
        )

    extra = len(signals) - len(shown)
    more = (f"<p style='margin:8px 0 0;color:#666;font-size:0.85em'>"
            f"{html_text(t, 'acc_more', n=extra)}</p>" if extra > 0 else "")

    return (
        f"<div style='margin:24px 0;border:1px solid {blue}40;border-left:4px solid {blue};"
        f"background:#f3f6fa;padding:14px 18px'>"
        f"<h3 style='color:{blue};font-size:0.9em;font-weight:600;margin:0 0 10px;"
        f"letter-spacing:0.03em'>{escape(title)}</h3>"
        f"<table style='width:100%;border-collapse:collapse;font-size:0.88em'>"
        f"<tr style='color:#666;text-align:left;border-bottom:1px solid #ddd'>"
        f"<th style='padding:4px 8px'>{html_text(t, 'acc_account')}</th>"
        f"<th style='padding:4px 8px'>{html_text(t, 'acc_event')}</th>"
        f"<th style='padding:4px 8px'>{html_text(t, 'acc_article')}</th></tr>"
        f"{''.join(rows)}</table>{more}"
        f"<p style='margin:10px 0 0;color:#888;font-size:0.78em'>"
        f"{html_text(t, 'acc_note')}</p>"
        f"</div>"
    )


def load_accounts_file(profile_name: str, profile_dir: Path | None = None) -> dict:
    """Reads the profile's accounts.yaml. Raises an error if the file is missing."""
    path = (profile_dir or resolve().profile_dir(profile_name)) / "accounts.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


# ═══════════════════════════════════════════════════════════════════════════════
# The node
# ═══════════════════════════════════════════════════════════════════════════════

def make_accounts_node(profile: dict):
    """
    Builds the account-signals node. Placed after grounding: it inserts its box into the
    slot reserved under the digest, like grounding and audit.

    The accounts file is read at construction, but a read error does not prevent building
    the graph: it is reported at run time, in the log and the errors, so that the digest
    still goes out and explains the absence of the block.
    """
    profile_name = profile["name"]
    try:
        raw = load_accounts_file(profile_name, profile_paths(profile).profile_dir(profile_name))
        accounts = compile_accounts(raw.get("accounts"))
        options = raw.get("settings") or {}
        # Common triggers, then the profile's: the order sets the display order.
        triggers = TRIGGERS + compile_extra_triggers(options.get("extra_triggers"))
        load_error = ""
    except Exception as e:
        accounts, options, triggers = [], {}, TRIGGERS
        load_error = f"{type(e).__name__}: {e}"

    # Maximum age of an article to count as a signal, and display cap.
    max_age_days = int(options.get("max_age_days", 21))
    max_signals = int(options.get("max_signals", 15))
    # Box title: the default (chrome catalog, digest language) is informal, a neutral-tone
    # profile replaces it.
    title = options.get("title") or None

    def accounts_node(state: dict) -> dict:
        t0 = time.monotonic()
        from trendsonar.nodes.synthesize import AUDIT_SLOT

        errors = list(state.get("errors", []))
        run_log = list(state.get("run_log", []))

        if load_error:
            # Missing file or broken YAML: visible failure, never silent.
            msg = f"accounts: cannot read accounts.yaml ({load_error})"
            print(f"[accounts] ⚠️ {msg}")
            return {
                "errors": errors + [msg],
                "run_log": run_log + [{
                    "node": "accounts", "icon": "⚠️",
                    "summary": "accounts unreadable · signals block absent",
                    "duration_s": time.monotonic() - t0,
                }],
            }

        articles = state.get("articles_raw") or []
        try:
            signals = match_signals(articles, accounts, max_age_days, triggers=triggers)
            section = render_signals(signals, max_signals, title, chrome(profile))
        except Exception as e:
            # A regex that blows up must not cost the digest.
            print(f"[accounts] ⚠️ matching impossible: {e}")
            return {
                "errors": errors + [f"accounts: {e}"],
                "run_log": run_log + [{
                    "node": "accounts", "icon": "⚠️",
                    "summary": f"matching impossible ({e})",
                    "duration_s": time.monotonic() - t0,
                }],
            }

        html = state.get("digest_html", "")
        if section:
            html = html.replace(AUDIT_SLOT, section + AUDIT_SLOT)

        n_accounts = len({s["account"] for s in signals})
        summary = (f"{len(signals)} signal(s) on {n_accounts} account(s)" if signals
                   else "no signal")
        return {
            "digest_html": html,
            "run_log": run_log + [{
                "node": "accounts", "icon": "📇",
                "summary": (f"{summary} · {len(articles)} new articles examined, "
                            f"{len(accounts)} accounts tracked, < {max_age_days} d"),
                "duration_s": time.monotonic() - t0,
            }],
        }

    return accounts_node
