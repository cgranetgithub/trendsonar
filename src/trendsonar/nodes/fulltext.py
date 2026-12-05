"""
Full-text reading of articles: the `read` node (before the filter), and the word-for-word
check of extracted sentences (`verified_sentences`) that the trend digest's summaries use.

Why this module exists. Until 2026-10-15, no article was ever opened: the filter read the
title and 300 characters of RSS summary, the synthesis 400. Measured that day on 21 days of
corpus, the average summary was 250 characters long, a third of the articles under 150, and
some sources had nothing at all (Nature Machine Learning: 0, Import AI: 35, Gary Marcus:
51). The digest wrote trends from two-sentence blurbs; the invented figures of 2026-10-07
very probably came from there — the model filled in what it had not read.

From 2026-10-15 to 2026-11-30, the articles of the synthesis selection were read just before
the synthesis — but the filter still judged every article on its title and summary, and
titles are written to be clicked. Since 2026-11-30 (decision of the maintainer):

  `read` (make_read_node), between dedup and filter: EVERY new article is downloaded, its
     main text extracted with trafilatura (local Python, no LLM, no external service) and
     cleaned of page chrome (`clean_extracted`). Only a text of at least
     `pipeline.min_article_chars` (1,500) characters goes on: below that it is a brief, a
     micro-post or a release note, not an article of substance. The filter scores the text,
     and stores it in `articles_corpus.full_text`.

  The `brief` node (an extractive excerpt per article of the synthesis selection) was removed
  on 2026-12-03 with the classic synthesis path: the trend digest gives the writer its own
  per-article summaries (nodes/trend_digest.py).

The full text stays in the database: it is what the grounding node rereads to check that
every figure of the digest appears in the cited article.

Only public addresses are fetched (`check_public_url`, on every redirect hop). Everything
is cached per article: an article read once is never read again.
"""

import ipaddress
import re
import socket
import sqlite3
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import trafilatura

from trendsonar.nodes.collect import FEED_HEADERS


# Simultaneous downloads. The articles of a selection come from 15 to 25 different
# domains: 6 connections at a time stay polite toward each site.
FETCH_WORKERS = 6
FETCH_TIMEOUT_S = 20

# Full text kept in the database. Beyond that, it is comments, appendices or an entire
# report: the filter reads 12,000 characters and the summaries 24,000.
MAX_FULL_TEXT_CHARS = 30_000

# Minimum length of an article, in characters of cleaned extracted text (setting
# `pipeline.min_article_chars`). Decided with the maintainer on 2026-11-30, measured on the
# local-ai corpus (164 texts read): median 5,200 characters; 11 texts at exactly 237
# characters were GitHub page chrome, not text; 400 to 1,500 characters were briefs (The
# Decoder ~1,400), micro-posts and Ollama release notes. Across the five profiles then in
# use, 72-81% of the articles tried reach 1,500 characters. Below that, a text is a news
# blurb, not an article of substance, and it does not enter the corpus. Same threshold for
# every source and every profile: release feeds get no exemption.
DEFAULT_MIN_ARTICLE_CHARS = 1_500


def min_article_chars(pipeline: dict) -> int:
    """The `pipeline.min_article_chars` setting, 1,500 when absent. One reader for all nodes."""
    return int(pipeline.get("min_article_chars", DEFAULT_MIN_ARTICLE_CHARS))


# Possible states of `fetch_status`:
#   ok       full text extracted, cleaned, and at least `min_article_chars` long
#   short    page read, but its cleaned text is under `min_article_chars`: a brief, not
#            an article — final, never selected for the synthesis (since 2026-11-30)
#   empty    page read, but nothing useful extracted — final
#   paywall  page read, but it is an explicit teaser (subscription wall, "continue reading
#            with…", see is_teaser) — final. Folded into `empty` until v2 (2026-12-05):
#            the clean report must tell a paywalled source from a broken one
#   blocked  refusal by the site (401, 402, 403, 451) — final, no point retrying
#   refused  URL not fetched: not http(s), or its host resolves to a non-public address
#            (check_public_url). Retried on the next run: the check costs no connection,
#            and a machine whose DNS returns private "fake" addresses (some VPNs and
#            transparent proxies) must not lose its articles for good to a setup issue
#   failed   network failure, timeout, 5xx — retried on the next run
FINAL_STATUSES = ("ok", "short", "paywall", "empty", "blocked")

def _normalize(text: str) -> str:
    """Comparable form of a text: spaces, typographic quotes and apostrophes unified."""
    text = text.replace("’", "'").replace("‘", "'")
    text = re.sub(r"[“”«»]", '"', text)
    return re.sub(r"\s+", " ", text).strip().lower()


def verified_sentences(content: str, source_text: str) -> list[str]:
    """
    Sentences of the model's answer that appear WORD FOR WORD in the source text.
    The others — rephrased, translated, invented — are discarded without appeal.
    Pure function.
    """
    content = re.sub(r"<think>.*?</think>", "", content or "", flags=re.DOTALL)
    haystack = _normalize(source_text)
    kept = []
    for line in content.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", line).strip().strip('"\u00ab\u00bb ')
        # Whole line, otherwise sentence by sentence: the model sometimes glues together two
        # sentences that are separated in the article by a paragraph or a subheading.
        pieces = [line] if _normalize(line) in haystack else re.split(r"(?<=[.!?])\s+", line)
        for piece in pieces:
            # A sentence that is too short ("Mistral AI.") is found everywhere and says nothing
            if len(piece) >= 25 and _normalize(piece) in haystack and piece not in kept:
                kept.append(piece)
    return kept


def init_fulltext_columns(db_path: Path):
    """
    Adds the full-text columns to `articles_corpus` if they are missing.
    In-place migration: existing databases keep their articles, which will be read over the
    runs as they enter a synthesis selection.
    """
    with sqlite3.connect(db_path) as conn:
        existing = {row[1] for row in conn.execute("PRAGMA table_info(articles_corpus)")}
        for column in ("full_text", "brief", "fetch_status", "fetched_at"):
            if column not in existing:
                conn.execute(f"ALTER TABLE articles_corpus ADD COLUMN {column} TEXT")


class UnsafeURL(Exception):
    """An article URL that must not be fetched: not http(s), or not a public address."""


_NAT64 = ipaddress.ip_network("64:ff9b::/96")
_IPV4_COMPATIBLE = ipaddress.ip_network("::/96")


def _resolve(host: str) -> list[str]:
    return [info[4][0] for info in socket.getaddrinfo(host, None)]


def check_public_url(url: str, resolve=None) -> None:
    """
    Raise UnsafeURL unless `url` is http(s) and its host resolves only to public addresses.

    Article URLs come from RSS feeds and search results — content written by third parties.
    Without this check, an entry pointing at http://127.0.0.1:11434/… or a router's admin
    page would make the server query its own network (SSRF) and store the answer in the
    corpus. Every hop of a redirect is checked (httpx calls the request hook for each).
    Best effort: a host that resolves differently between this check and the connection
    (DNS rebinding) is not caught. A resolution failure is not a refusal: it raises the
    usual network error and the article is retried on the next run.
    """
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise UnsafeURL(f"not an http(s) URL: {url}")
    host = parts.hostname
    try:
        addresses = [str(ipaddress.ip_address(host))]
    except ValueError:
        addresses = (resolve or _resolve)(host)
    for address in addresses:
        ip = ipaddress.ip_address(address.split("%")[0])   # drop an IPv6 zone id
        if ip.version == 6:
            # IPv4 carried inside IPv6: mapped (::ffff:a.b.c.d), compatible (::a.b.c.d) and
            # NAT64 (64:ff9b::a.b.c.d) all reach the embedded IPv4 address.
            if ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            elif ip in _NAT64 or (ip in _IPV4_COMPATIBLE and int(ip) > 0xFFFF):
                ip = ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)
        if not ip.is_global or ip.is_multicast:
            raise UnsafeURL(f"{host} resolves to a non-public address ({ip})")


def _check_request(request: httpx.Request) -> None:
    check_public_url(str(request.url))


def fetch_article(url: str, client: httpx.Client, min_chars: int = 0) -> tuple[str, str]:
    """
    Downloads a page and extracts the main text. Returns (status, text).
    Never raises: an unreadable article must not cost the run.

    Second chance before `short` (when `min_chars` is given): if the precise extraction,
    once cleaned, is under `min_chars`, the page is extracted again with `favor_recall` and
    the text whose cleaned form is longer is kept. `short` is final, so a page must not be
    lost for good because the precise mode dropped half of its paragraphs; the gate is then
    applied by the caller on the returned text.
    """
    try:
        resp = client.get(url)
    except UnsafeURL:
        return "refused", ""
    except Exception:
        return "failed", ""
    if resp.status_code in (401, 402, 403, 451):
        return "blocked", ""
    if resp.status_code != 200:
        # 404: the article is gone, final. 5xx and others: transient, we will retry.
        return ("empty" if resp.status_code in (404, 410) else "failed"), ""
    text = extract_text(resp.text)
    if min_chars and len(clean_extracted(text, min_chars)) < min_chars:
        recall = extract_text(resp.text, recall=True)
        if len(clean_extracted(recall, min_chars)) > len(clean_extracted(text, min_chars)):
            text = recall
    return "ok", text


SUPERSCRIPT = re.compile(r"(\d)\s*<sup[^>]*>\s*(-?[\d.,]{1,8})\s*</sup>", re.I)


def extract_text(html_page: str, recall: bool = False) -> str:
    """
    Main text of an HTML page, without menus, comments or footers.
    `favor_precision` by default: better to lose a paragraph than make the model read the
    "related articles" of the right-hand column, which talk about something else.
    `recall=True` (`favor_recall`) is the second chance of `fetch_article`, only tried when
    the precise text is too short to pass the gate.
    """
    mode = {"favor_recall": True} if recall else {"favor_precision": True}
    # trafilatura drops <sup>: "2<sup>10400</sup>" came out as "210400" and a digest wrote
    # "210,400 dimensions" (audit of 2026-12-03). An exponent right after a number becomes
    # "^"; footnote markers after a word are left alone.
    html_page = SUPERSCRIPT.sub(r"\1^\2", html_page or "")
    try:
        text = trafilatura.extract(html_page, include_comments=False, include_tables=False,
                                   **mode) or ""
    except Exception:
        return ""
    return re.sub(r"\n{3,}", "\n\n", text).strip()[:MAX_FULL_TEXT_CHARS]


# ── Cleaning and gate ────────────────────────────────────────────────────────

# Page chrome that trafilatura keeps as if it were text. Each pattern is removed wherever it
# appears; what remains is measured against `min_article_chars`. Several of these strings
# are DATA matched against French pages, not project language: keep them in French.
BOILERPLATE = [
    # GitHub session banners: 11 local-ai "articles" of exactly 237 characters were only
    # these lines (2026-11-30) — release pages whose body trafilatura did not find.
    re.compile(r"You signed in with another tab or window\. Reload to refresh your session\."),
    re.compile(r"You signed out in another tab or window\. Reload to refresh your session\."),
    re.compile(r"You switched accounts on another tab or window\. Reload to refresh your session\."),
    re.compile(r"Dismiss alert"),
    # Nature: the JavaScript error box, which the audit of 2026-11-27 found used as a
    # "brief" and counted as read in full.
    # The lazy span is bounded: the real box is ~200 characters, and an unbounded one could
    # swallow a whole article between two unrelated occurrences of the phrases.
    re.compile(r"A required part of this site couldn[’']t load\..{0,400}?different browser\.",
               re.DOTALL),
    # French cookie banner (data: matched against French pages), up to the end of its line.
    re.compile(r"Afin d[’']améliorer votre expérience sur notre site[^\n]*"),
]

# The Decoder: the subscription box that closes every post. Cut from its first line to the end
# of the text, but ONLY when that line starts in the last TRAILING_BOX_CHARS characters: it is
# a trailing box, and an article quoting the outlet's name mid-text must not be cut there.
DECODER_BOX = re.compile(r"\n(?:THE DECODER\+|AI News Without the Hype)")
TRAILING_BOX_CHARS = 800

# A teaser marker counts only where a teaser puts it: near the end of the text (the
# "continue reading" line), or anywhere in a text too short to be a full article. French
# outlets put a "Réservé aux abonnés" badge on inline "read also" links inside FREE articles:
# matching it anywhere emptied — for good — real articles of several thousand characters.
TEASER_TAIL_CHARS = 300

# Markers of an explicit teaser: the page says itself that the article is elsewhere or behind
# a paywall. What was extracted is then not the article, whatever its length, and the text is
# dropped entirely. French entries are data matched against French pages.
TEASER_MARKERS = (
    "Continue reading with",
    "Le contenu de cet article sera bientôt disponible",
    "Réservé aux abonnés",
)


def is_teaser(text: str, min_chars: int = DEFAULT_MIN_ARTICLE_CHARS) -> bool:
    """
    True if the text carries a teaser marker where a teaser puts it: in its last
    TEASER_TAIL_CHARS characters, or anywhere when the text is short (< 2 × min_chars).
    Pure function.
    """
    short = len(text) < 2 * min_chars
    tail = text[-TEASER_TAIL_CHARS:]
    return any(marker in (text if short else tail) for marker in TEASER_MARKERS)


def clean_extracted(text: str, min_chars: int = DEFAULT_MIN_ARTICLE_CHARS) -> str:
    """
    Remove page chrome from an extracted text; "" for an explicit teaser (see is_teaser —
    `min_chars` only serves to tell a short teaser from a long article).
    Pure function, applied to every text before it is measured or stored.
    """
    if not text:
        return ""
    # A teaser is not the article: nothing of it is kept (not even to be measured)
    if is_teaser(text, min_chars):
        return ""
    for pattern in BOILERPLATE:
        text = pattern.sub("", text)
    # Trailing subscription box: cut only if it starts near the end
    for match in DECODER_BOX.finditer(text):
        if match.start() >= len(text) - TRAILING_BOX_CHARS:
            text = text[:match.start()]
            break
    # Removing a banner leaves blank lines and stray spaces at line ends behind it
    text = re.sub(r"[ \t]+\n", "\n", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def gate_text(status: str, text: str, min_chars: int) -> tuple[str, str]:
    """
    Final verdict on a downloaded page: (status, cleaned text).

    - a download that did not succeed keeps its status (blocked, empty, failed, refused);
    - an explicit teaser → `paywall` (the raw text is returned for its length only: it is
      not the article and must never be stored as one);
    - nothing left after cleaning → `empty`;
    - a cleaned text under `min_chars` → `short` (the text is returned for the log only);
    - otherwise `ok`, with the cleaned text: only these articles go on.
    Pure function.
    """
    if status != "ok":
        return status, ""
    if text and is_teaser(text, min_chars):
        return "paywall", text
    cleaned = clean_extracted(text, min_chars)
    if not cleaned:
        return "empty", ""
    if len(cleaned) < min_chars:
        return "short", cleaned
    return "ok", cleaned


def _http_client() -> httpx.Client:
    """
    The client used for every article download: browser-like headers, HTML accepted, the
    common timeout, redirects followed, and the public-address guard on EVERY hop.
    """
    headers = dict(FEED_HEADERS)
    headers["Accept"] = "text/html,application/xhtml+xml,*/*;q=0.8"
    return httpx.Client(headers=headers, timeout=FETCH_TIMEOUT_S, follow_redirects=True,
                        event_hooks={"request": [_check_request]})


def _download_all(urls: list[str], min_chars: int = 0) -> list[tuple[str, str]]:
    """
    Downloads and extracts the pages, FETCH_WORKERS at a time. One (status, text) per URL.
    `min_chars` turns on fetch_article's second extraction for texts that would be `short`.
    """
    if not urls:
        return []
    with _http_client() as client, ThreadPoolExecutor(FETCH_WORKERS) as pool:
        return list(pool.map(lambda url: fetch_article(url, client, min_chars), urls))


# Statuses that are a final verdict on an article the read step turns down: the article is
# marked seen by `send` after a successful delivery, so it is not downloaded every week.
# `failed` and `refused` are NOT final: the article comes back on the next run.
REJECTED_FINAL = ("short", "paywall", "blocked", "empty")


def read_articles(articles: list, min_chars: int) -> dict:
    """
    Reads every new article in full and keeps only the real ones.

    Returns a dict:
      kept      articles with `full_text` set (cleaned, >= min_chars), in input order
      rejected  articles turned down for good (short, paywall, blocked, empty) — marked seen after
                a successful delivery
      retry     articles whose download failed or was refused — never marked, retried
      details   one (status, length, title, source) per article not kept, for the log
      counts    {status: number}
    The input articles are not modified: the kept ones are copies carrying `full_text`.
    """
    results = _download_all([a["url"] for a in articles], min_chars)
    out = {"kept": [], "rejected": [], "retry": [], "details": [], "counts": {}}
    for article, (status, text) in zip(articles, results):
        status, cleaned = gate_text(status, text, min_chars)
        out["counts"][status] = out["counts"].get(status, 0) + 1
        if status == "ok":
            out["kept"].append({**article, "full_text": cleaned})
            continue
        out["details"].append((status, len(cleaned), article.get("title", ""),
                               article.get("source", "")))
        if status in REJECTED_FINAL:
            out["rejected"].append(article)
        else:
            out["retry"].append(article)
    return out


def _sources_with_nothing_kept(articles: list, kept: list) -> list:
    """
    Returns (source, number of articles) for every source that had articles in this run
    but none kept, most articles first, then by name.
    """
    totals: dict = {}
    for a in articles:
        source = a.get("source") or "?"
        totals[source] = totals.get(source, 0) + 1
    kept_sources = {a.get("source") or "?" for a in kept}
    barren = [(s, n) for s, n in totals.items() if s not in kept_sources]
    return sorted(barren, key=lambda sn: (-sn[1], sn[0]))


def make_read_node(profile: dict):
    """
    Creates the `read` node: between dedup and filter, it downloads and extracts EVERY new
    article, and only those whose cleaned text reaches `pipeline.min_article_chars` go on to
    the filter, which scores them on that text.

    Why (decision of 2026-11-30): the filter used to score on the title and at most 300
    characters of RSS summary — often a single sentence — and titles are written to be
    clicked. The decisive judgment is now made on the full text, and a text too short to be
    an article does not enter the corpus at all.

    It writes `articles_read` (what the filter scores) and `articles_rejected` (final
    rejections, marked seen by `send` after a successful delivery). It leaves `articles_raw`
    untouched: the accounts node examines every new article, a short fundraising notice
    included, and must not depend on this gate.
    """
    min_chars = min_article_chars(profile["settings"]["pipeline"])

    def read(state: dict) -> dict:
        t0 = time.monotonic()
        articles = state.get("articles_raw") or []
        errors = list(state.get("errors", []))
        try:
            result = read_articles(articles, min_chars)
        except Exception as e:
            # Total failure (thread pool, trafilatura breaking…): no article goes to the
            # filter and none is marked seen — they all come back on the next run. Scoring
            # them on their summaries instead would bring back exactly what this node removes.
            msg = f"read: full-text reading impossible — {e}"
            print(f"[read] ❌ {msg}")
            return {"articles_read": [], "articles_rejected": [],
                    "errors": errors + [msg],
                    "run_log": list(state.get("run_log", [])) + [{
                        "node": "read", "icon": "❌",
                        "summary": (f"reading impossible ({e}) · {len(articles)} articles NOT "
                                    f"scored, none marked seen, retried on the next run"),
                        "duration_s": time.monotonic() - t0}]}

        # One line per article turned down, in the service log: it is what lets the
        # maintainer judge whether the threshold cuts in the right place.
        for status, length, title, source in result["details"]:
            print(f"[read] {status:<8} {length:>6,} chars · {source} · {title}")

        counts = result["counts"]
        rejected = [f"{counts[s]} {s}" for s in REJECTED_FINAL if counts.get(s)]
        retry = []
        if counts.get("failed"):
            retry.append(f"{counts['failed']} failed")
        if counts.get("refused"):
            retry.append(f"{counts['refused']} refused (non-public address)")
        summary = (f"{len(articles)} downloaded · {len(result['kept'])} kept "
                   f"(≥{min_chars:,} chars)")
        if rejected:
            summary += f" · rejected: {', '.join(rejected)}"
        if retry:
            summary += f" · {', '.join(retry)} (retried)"
        # Sources that brought articles this run but none that passed: a source that stays
        # here run after run (paywall, teasers, briefs) is a candidate for removal from
        # sources.yaml. The count is the number of its articles turned down.
        barren = _sources_with_nothing_kept(articles, result["kept"])
        if barren:
            summary += " · nothing kept from: " + ", ".join(f"{s} ({n})" for s, n in barren)
        # Every download failed or was refused: no network, a DNS outage, or a proxy/VPN
        # answering with private addresses. The run then scores nothing, and that must be
        # loud — same spirit as the filter's "none of the N articles could be scored".
        icon = "📖"
        if articles and not result["kept"] and not result["rejected"]:
            icon = "❌"
            errors.append(f"read: none of the {len(articles)} articles could be downloaded "
                          f"(failed or refused) — nothing scored, all retried on the next run")
        return {"articles_read": result["kept"],
                "articles_rejected": result["rejected"],
                "errors": errors,
                "run_log": list(state.get("run_log", [])) + [{
                    "node": "read", "icon": icon, "summary": summary,
                    "duration_s": time.monotonic() - t0}]}

    return read
