"""
The sources step of `trendsonar configure`: the model proposes outlets for the reader brief,
the tool finds and verifies each one's feed, and the user accepts or refuses them.

Why (2026-12-03). A profile is only as good as its feeds — `sources.yaml` decides what is
collected, the brief only what is kept. Asking a new user for "the RSS feeds of your watch"
stops most of them: they do not know which outlets cover their subject, still less where
the feed of each one is. The maintainer chose (option B): the tool PROPOSES, the user
QUALIFIES — every source is accepted or refused by a human, which is the quality pass.

How:

1. One model call (`propose`) lists outlets for the brief — varied kinds (press, specialist
   sites, blogs, institutions), independent of each other, publishing several times a
   month — plus 3-5 search queries for SearXNG. The model's memory of URLs is unreliable:
   nothing it says is trusted until verified.
2. Each proposal is VERIFIED (`check_source`): the page is fetched (public addresses only,
   the same guard as article downloads), and its feed found — the URL itself if it is a
   feed, else the `<link rel="alternate">` of the page, else the usual paths (/feed, /rss…).
   A feed must parse and have entries; one whose newest entry is older than
   `SILENT_AFTER_DAYS` is dropped as silent. What fails is never shown.
3. The user sees each verified source with its five latest titles and dates — the honest
   preview of what it would bring — and accepts or refuses it. They can ask for more
   proposals, or paste the URL of a site they already read (verified the same way).
4. The accepted feeds and the queries are written to `sources.yaml` (appended to an
   existing one, never duplicating a feed URL).

Later iterations, decided with the maintainer: daily discovery of new sources on the web,
ranking sources by what they brought, retiring silent ones.
"""

import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import feedparser
import httpx
import yaml

from trendsonar.llm import clean_json
from trendsonar.nodes.collect import FEED_HEADERS, _parse_date
from trendsonar.nodes.fulltext import UnsafeURL, _check_request

SILENT_AFTER_DAYS = 90       # a feed with nothing newer is dead for a weekly watch
PREVIEW_TITLES = 5
CHECK_WORKERS = 8
CHECK_TIMEOUT_S = 15
# Tried on the site root when the page announces no feed. WordPress (/feed), most static
# site generators (/index.xml, /feed.xml, /atom.xml) and many CMS (/rss, /rss.xml).
COMMON_FEED_PATHS = ("/feed", "/rss", "/feed.xml", "/rss.xml", "/atom.xml", "/index.xml",
                     "/feed/atom", "/blog/feed")

PROPOSE_PROMPT = """You help someone choose the sources of a weekly trend digest. The digest
reads the RSS feeds of the chosen outlets and counts which subjects several INDEPENDENT
sources come back to over weeks. The reader is described below.

READER BRIEF
{brief}

List {count} outlets that publish regularly (several times a month) on what this reader
looks for. Mix kinds: specialist press, general press sections, specialist sites and blogs
written by practitioners, institutions and agencies, research groups. Prefer outlets that
do their own reporting or analysis over aggregators; prefer outlets in {language} and in
English. Two sections of one outlet count as one. Do not list these, already considered:
{excluded}

For each outlet give the URL of its home page or of the section that matches the reader (a
feed URL if you know it), and one short reason in {language} saying what it brings to this
reader. Then write 3 to 5 web search queries, in the languages the best sources write in,
that would find articles this reader needs outside these feeds — specific, not just the
domain's name.

Reply with a JSON object:
{{"outlets": [{{"name": "...", "url": "https://...", "why": "..."}}, ...],
 "search_queries": ["...", ...]}}"""


@dataclass
class SourceCheck:
    """A proposed source after verification."""
    name: str
    url: str                     # what was proposed (page or feed)
    why: str = ""
    feed_url: str = ""           # the working feed, when found
    titles: list = field(default_factory=list)   # (date YYYY-MM-DD, title), newest first
    newest: str = ""             # date of the newest entry
    error: str = ""              # why it was dropped

    @property
    def ok(self) -> bool:
        return bool(self.feed_url) and not self.error


# ── proposals ────────────────────────────────────────────────────────────────

def propose(llm, brief: dict, language: str, excluded: list[str], count: int = 15) -> dict:
    """
    The model's outlets and search queries for the brief, normalised:
    {"outlets": [{name, url, why}], "search_queries": [str]}. Entries without a name or an
    http(s) URL are dropped. Raises ValueError when the answer is not a JSON object.
    """
    prompt = PROPOSE_PROMPT.format(
        brief=yaml.safe_dump(brief, allow_unicode=True, sort_keys=False),
        count=count, language=language, excluded=", ".join(excluded) or "none")
    data = json.loads(clean_json(llm.invoke(prompt).content))
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    outlets = []
    for o in data.get("outlets") or []:
        if not isinstance(o, dict):
            continue
        name, url = str(o.get("name") or "").strip(), str(o.get("url") or "").strip()
        if name and urlsplit(url).scheme in ("http", "https"):
            outlets.append({"name": name, "url": url, "why": str(o.get("why") or "").strip()})
    queries = [q.strip() for q in data.get("search_queries") or []
               if isinstance(q, str) and q.strip()]
    return {"outlets": outlets, "search_queries": queries[:5]}


# ── verification ─────────────────────────────────────────────────────────────

_LINK_TAG = re.compile(r"<link\b[^>]*>", re.IGNORECASE)
_ATTR = re.compile(r"""(\w[\w-]*)\s*=\s*(?:"([^"]*)"|'([^']*)'|([^\s>]+))""")


def feed_links(html: str, base_url: str) -> list[str]:
    """
    The feeds a page announces: <link rel="alternate" type="application/rss+xml"> (or
    atom+xml), in page order, made absolute. Regex rather than an HTML parser: link tags
    are simple, and a malformed page must not stop the search.
    """
    found = []
    for tag in _LINK_TAG.findall(html[:200_000]):
        attrs = {m.group(1).lower(): unescape(m.group(2) or m.group(3) or m.group(4) or "")
                 for m in _ATTR.finditer(tag)}
        if ("alternate" in attrs.get("rel", "").lower().split()
                and attrs.get("type", "").lower() in ("application/rss+xml",
                                                      "application/atom+xml")
                and attrs.get("href")):
            url = urljoin(base_url, attrs["href"])
            if url not in found:
                found.append(url)
    return found


def _parse_feed(content: bytes):
    """A feedparser result with entries, or None (an HTML page parses with no entry)."""
    feed = feedparser.parse(content)
    return feed if feed.entries else None


def _preview(feed) -> tuple[list, str]:
    """The newest entries as (date, title), newest first, and the newest date."""
    dated = sorted(((_parse_date(e)[:10], (e.get("title") or "").strip()) for e in feed.entries),
                   reverse=True)
    titles = [(d, t) for d, t in dated if t][:PREVIEW_TITLES]
    return titles, (dated[0][0] if dated else "")


def check_source(client: httpx.Client, name: str, url: str, why: str = "",
                 today: datetime | None = None) -> SourceCheck:
    """
    Finds and verifies the feed of one proposed source. Never raises: a failure is
    recorded in `error` and the source is not shown.
    """
    result = SourceCheck(name=name, url=url, why=why)
    today = today or datetime.now(timezone.utc)
    try:
        response = client.get(url)
        response.raise_for_status()
        feed = _parse_feed(response.content)
        candidates = [] if feed else (
            feed_links(response.text, str(response.url))
            + [urljoin(str(response.url), p) for p in COMMON_FEED_PATHS])
        feed_url = str(response.url) if feed else ""
        for candidate in candidates:
            try:
                r = client.get(candidate)
                if r.status_code == 200:
                    feed = _parse_feed(r.content)
                    if feed:
                        feed_url = str(r.url)
                        break
            except httpx.HTTPError:
                continue
        if not feed:
            result.error = "no feed found"
            return result
        result.feed_url = feed_url
        result.titles, result.newest = _preview(feed)
        if not result.newest or (today - datetime.fromisoformat(result.newest)
                                 .replace(tzinfo=timezone.utc)).days > SILENT_AFTER_DAYS:
            result.error = f"silent since {result.newest or 'ever'}"
    except UnsafeURL as e:
        result.error = f"refused: {e}"
    except (httpx.HTTPError, ValueError) as e:
        result.error = f"unreachable: {type(e).__name__}"
    return result


def http_client() -> httpx.Client:
    """Feed headers, redirects followed, the public-address guard on every hop."""
    return httpx.Client(headers=FEED_HEADERS, timeout=CHECK_TIMEOUT_S, follow_redirects=True,
                        event_hooks={"request": [_check_request]})


def check_all(outlets: list[dict], client: httpx.Client | None = None) -> list[SourceCheck]:
    """Verifies the proposals in parallel, in their order."""
    own = client is None
    client = client or http_client()
    try:
        with ThreadPoolExecutor(CHECK_WORKERS) as pool:
            return list(pool.map(lambda o: check_source(client, o["name"], o["url"],
                                                        o.get("why", "")), outlets))
    finally:
        if own:
            client.close()


# ── sources.yaml ─────────────────────────────────────────────────────────────

def merge_sources(path: Path, feeds: list[dict], queries: list[str]) -> dict:
    """
    The content of sources.yaml after adding `feeds` and `queries`: an existing file keeps
    its feeds and queries, a feed URL already there is not added twice. Pure apart from
    reading `path`.
    """
    current = {}
    if path.is_file():
        current = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    existing = list(current.get("feeds") or [])
    urls = {f.get("url") for f in existing if isinstance(f, dict)}
    for f in feeds:
        if f["url"] not in urls:
            existing.append({"name": f["name"], "url": f["url"]})
            urls.add(f["url"])
    current["feeds"] = existing
    old_queries = list(current.get("search_queries") or [])
    current["search_queries"] = old_queries + [q for q in queries if q not in old_queries]
    if not current["search_queries"]:
        del current["search_queries"]
    return current


def write_sources(path: Path, content: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(content, allow_unicode=True, sort_keys=False, width=100),
                    encoding="utf-8")


# ── the interactive step ─────────────────────────────────────────────────────

def _site_name(url: str) -> str:
    host = urlsplit(url).hostname or url
    return host.removeprefix("www.")


def choose_sources(llm, io, msgs: dict, brief: dict, language: str, profile_dir: Path,
                   min_sources: int = 3, checker=check_all) -> int:
    """
    Runs the sources step and writes sources.yaml. Returns the number of feeds accepted.
    `checker(outlets) -> [SourceCheck]` is injected for tests.
    """
    path = profile_dir / "sources.yaml"
    seen: list[str] = []
    if path.is_file():
        current = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        seen = [f.get("name", "") for f in current.get("feeds") or [] if isinstance(f, dict)]
    accepted: list[dict] = []
    queries: list[str] = []
    yes = msgs["yes"].lower()

    io.say("")
    io.say(msgs["sources_intro"])
    while True:
        io.say(msgs["sources_searching"])
        try:
            proposal = propose(llm, brief, language, seen)
        except Exception as e:
            io.say(msgs["model_error"].format(error=str(e)[:120]))
            proposal = {"outlets": [], "search_queries": []}
        if not queries:
            queries = proposal["search_queries"]
        outlets = [o for o in proposal["outlets"] if o["name"] not in seen]
        seen += [o["name"] for o in outlets]
        checks = checker(outlets) if outlets else []
        good = [c for c in checks if c.ok]
        io.say(msgs["sources_checked"].format(ok=len(good), total=len(checks)))
        for check in good:
            if _offer(io, msgs, check, yes):
                accepted.append({"name": check.name, "url": check.feed_url})
        if not io.ask(msgs["sources_more"]).lower().startswith(yes):
            break

    # sites the user already reads
    while True:
        url = io.ask(msgs["sources_own"]).strip()
        if not url:
            break
        if not urlsplit(url).scheme:
            url = "https://" + url
        check = checker([{"name": _site_name(url), "url": url, "why": ""}])[0]
        if not check.ok:
            io.say(msgs["sources_failed"].format(url=url, error=check.error))
            continue
        if _offer(io, msgs, check, yes):
            accepted.append({"name": check.name, "url": check.feed_url})

    if not accepted and not path.is_file():
        io.say(msgs["sources_none"])
        return 0
    content = merge_sources(path, accepted, queries)
    write_sources(path, content)
    io.say(msgs["saved"].format(path=path))
    if len(content["feeds"]) < min_sources:
        io.say(msgs["sources_few"].format(count=len(content["feeds"]), min=min_sources))
    return len(accepted)


def _offer(io, msgs: dict, check: SourceCheck, yes: str) -> bool:
    """Shows one verified source with its latest titles; True if the user accepts it."""
    io.say("")
    io.say(f"── {check.name} — {check.feed_url}")
    if check.why:
        io.say(f"   {check.why}")
    for date, title in check.titles:
        io.say(f"   {date}  {title[:100]}")
    answer = io.ask(msgs["sources_accept"]).strip().lower()
    return not answer or answer.startswith(yes)
