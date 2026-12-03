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
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from html import unescape
from pathlib import Path
from urllib.parse import urljoin, urlsplit

import feedparser
import httpx
import yaml

from trendsonar.configure import ask_model, is_yes
from trendsonar.llm import clean_json
from trendsonar.nodes.collect import FEED_HEADERS
from trendsonar.nodes.fulltext import UnsafeURL, _check_request
from trendsonar.nodes.search import MULTI_TENANT_HOSTS, fetch_query, host_of, parse_results

SILENT_AFTER_DAYS = 90       # a feed with nothing newer is dead for a weekly watch
PREVIEW_TITLES = 5
CHECK_WORKERS = 8
CHECK_TIMEOUT_S = 15
# Tried on the site root when the page announces no feed. WordPress (/feed), most static
# site generators (/index.xml, /feed.xml, /atom.xml) and many CMS (/rss, /rss.xml).
# Never proposed from search results, whatever the profile excludes: reference works and
# encyclopedias have feeds (Wikipedia's "picture of the day") but are not outlets.
DISCOVERY_SKIP = {"wikipedia.org", "wikimedia.org", "wiktionary.org"}
COMMON_FEED_PATHS = ("/feed", "/rss", "/feed.xml", "/rss.xml", "/atom.xml", "/index.xml",
                     "/feed/atom", "/blog/feed")

PROPOSE_PROMPT = """You help someone choose the sources of a weekly trend digest. The digest
reads the RSS feeds of the chosen outlets and counts which subjects several INDEPENDENT
sources come back to over weeks. The reader is described below.

READER BRIEF
{brief}

List up to {count} outlets that publish regularly (several times a month) on what this reader
looks for. Mix kinds: specialist press, general press sections, specialist sites and blogs
written by practitioners, institutions and agencies, research groups. Prefer outlets that
do their own reporting or analysis over aggregators; prefer outlets in {language} and in
English. Two sections of one outlet count as one. Do not list these, already considered:
{excluded}

Only list outlets whose web address you are sure of: an invented or outdated address is
worse than a shorter list. For each outlet give the URL of its home page or of the section
that matches the reader (a feed URL if you know it), and one short reason in {language}
saying what it brings to this reader.

Then write:
- "search_queries": 3 to 5 web search queries, in the languages the best sources write in,
  that would find articles this reader needs outside these feeds — specific, not just the
  domain's name;
- "discovery_queries": 6 to 8 SHORT queries (2 to 5 words) naming the subject the way news
  headlines do, half in {language} and half in English, to find which outlets write about
  it now (e.g. "industrial heat pump", "chaleur fatale industrie").

Reply with a JSON object:
{{"outlets": [{{"name": "...", "url": "https://...", "why": "..."}}, ...],
 "search_queries": ["...", ...], "discovery_queries": ["...", ...]}}"""


@dataclass
class SourceCheck:
    """A proposed source after verification."""
    name: str
    url: str                     # what was proposed (page or feed)
    why: str = ""
    feed_url: str = ""           # the working feed, when found
    titles: list = field(default_factory=list)   # (date YYYY-MM-DD, title), newest first
    sample: list = field(default_factory=list)   # up to 10 titles, for the relevance judge
    newest: str = ""             # date of the newest entry
    error: str = ""              # why it was dropped
    off_topic: str = ""          # the model's doubt: shown apart, refused by default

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
    data = json.loads(clean_json(ask_model(llm, prompt)))
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    outlets = []
    for o in data.get("outlets") or []:
        if not isinstance(o, dict):
            continue
        name, url = str(o.get("name") or "").strip(), str(o.get("url") or "").strip()
        if name and urlsplit(url).scheme in ("http", "https"):
            outlets.append({"name": name, "url": url, "why": str(o.get("why") or "").strip()})
    def strings(key):
        return [q.strip() for q in data.get(key) or [] if isinstance(q, str) and q.strip()]
    return {"outlets": outlets, "search_queries": strings("search_queries")[:5],
            "discovery_queries": strings("discovery_queries")[:8]}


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


def _entry_date(entry) -> str:
    """
    The entry's own publication (or update) date as YYYY-MM-DD, or "" when it has none.
    Not collect._parse_date: that one falls back to NOW, which made an undated feed dead
    for years look fresh and printed today's date on every title (review, 2026-12-03).
    """
    for key in ("published_parsed", "updated_parsed"):
        parsed = entry.get(key)
        if parsed:
            try:
                return datetime(*parsed[:3]).strftime("%Y-%m-%d")
            except (TypeError, ValueError):
                continue
    return ""


def _preview(feed) -> tuple[list, str]:
    """
    The newest DATED entries as (date, title), newest first, and the newest date ("" when
    no entry is dated). Undated entries are left out: a feed without dates cannot show
    that it is alive, and its articles would be counted on their collection date.
    """
    dated = sorted(((d, (e.get("title") or "").strip()) for e in feed.entries
                    if (d := _entry_date(e))), reverse=True)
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
        if response.status_code >= 400:
            # many sites refuse their home page to scripts (403 on ademe.fr, iea.org on the
            # first real run) but serve their feed: try the usual feed paths anyway
            feed = None
            candidates = [urljoin(str(response.url), p) for p in COMMON_FEED_PATHS]
        else:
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
            except Exception:
                # a feed link to localhost (misconfigured WordPress), a feed:// URL, a dead
                # old feed host: skip that candidate, keep trying the others
                continue
        if not feed:
            result.error = ("no feed found" if response.status_code < 400
                            else f"no feed found (home page: HTTP {response.status_code})")
            return result
        result.feed_url = feed_url
        result.titles, result.newest = _preview(feed)
        result.sample = [(e.get("title") or "").strip() for e in feed.entries[:10]
                         if (e.get("title") or "").strip()]
        if not result.newest or (today - datetime.fromisoformat(result.newest)
                                 .replace(tzinfo=timezone.utc)).days > SILENT_AFTER_DAYS:
            result.error = (f"silent since {result.newest}" if result.newest
                            else "no publication dates in the feed")
    except UnsafeURL as e:
        result.error = f"refused: {e}"
    except (httpx.HTTPError, ValueError) as e:
        result.error = f"unreachable: {type(e).__name__}"
    except Exception as e:
        # the public-address guard resolves the host itself: a domain the model invented
        # raises socket.gaierror there, outside httpx (found on the first real run,
        # 2026-12-03). One bad proposal must never stop the step.
        result.error = f"unreachable: {type(e).__name__}"
    return result


def http_client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    """
    Feed headers, redirects followed, the public-address guard on every hop. Every URL
    here is third-party (model, search result, feed link): never fetch one without the
    guard. `transport` is for tests only.
    """
    return httpx.Client(headers=FEED_HEADERS, timeout=CHECK_TIMEOUT_S, follow_redirects=True,
                        event_hooks={"request": [_check_request]}, transport=transport)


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


# ── outlets found by search ──────────────────────────────────────────────────

def search_outlets(cfg: dict, queries: list[str], excluded: set[str],
                   client: httpx.Client | None = None, sleep=time.sleep,
                   limit: int = 25) -> list[dict]:
    """
    Outlets that publish on the subject NOW: the brief's queries sent to the local SearXNG
    instance (when `search.enabled`), the result domains counted, most frequent first.
    Measured on 2026-12-03: the local model's own list had 1 to 2 working feeds out of 15
    (invented domains, sites that changed hands); search results are real, current sites.
    Excluded: the profile's excluded domains and URL patterns (wires, social networks) and
    the hosts already proposed. A failed query is skipped: search is a bonus here.

    Categories "news,general", not the pipeline's "news": measured the same day on an
    industrial-heat brief, news alone gave 4 working feeds out of 9 outlets, mostly general
    press; news+general gave 14 out of 30, among them the specialist sources the model never
    named (a heat-pump programme of the IEA, the solar-thermal trade body, the food
    industry's technical centre). Outlets are keyed by HOST, not by `source_identity`: that
    one maps enerplan.asso.fr to "asso.fr" and every *.gouv.fr site to one source.
    """
    own = client is None
    client = client or httpx.Client(timeout=float(cfg.get("timeout_s", 20)))
    skip_domains = set(cfg.get("exclude_domains") or []) | excluded
    skip_patterns = [p.lower() for p in cfg.get("exclude_url_patterns") or []]
    found: dict[str, dict] = {}
    try:
        for i, query in enumerate(queries):
            if i:
                sleep(float(cfg.get("pause_s", 2)))
            try:
                # a year, not the pipeline's month: we look for outlets, not this week's news
                payload = fetch_query(client, {**cfg, "time_range": "year",
                                               "categories": "news,general"}, query)
            except Exception:
                continue
            for r in parse_results(payload, query, datetime.now(timezone.utc)):
                domain = host_of(r["url"])
                if (not domain or any(domain == d or domain.endswith("." + d)
                                      for d in skip_domains | DISCOVERY_SKIP)
                        or any(p in r["url"].lower() for p in skip_patterns)):
                    continue
                entry = found.setdefault(domain, {
                    "name": domain, "url": f"{urlsplit(r['url']).scheme}://"
                                          f"{urlsplit(r['url']).hostname}/",
                    "why": f"🔎 « {r['title'][:90]} »", "count": 0})
                entry["count"] += 1
    finally:
        if own:
            client.close()
    ranked = sorted(found.values(), key=lambda e: -e["count"])[:limit]
    return [{k: e[k] for k in ("name", "url", "why")} for e in ranked]


# ── relevance of the verified sources ────────────────────────────────────────

RELEVANCE_PROMPT = """A weekly trend digest is being set up for the reader below. These
sources were found and their feeds verified; here are their latest titles. The reader will
look at every source and decide; your only job is to remove the ones that are plainly about
ANOTHER FIELD altogether — a museum, a sports club, a company or organisation unrelated to
the reader's domain, a domain that changed hands. A general outlet, a sector outlet, or a
site whose recent titles are near the subject without matching it exactly is relevant: a
few titles are a small sample. When in doubt, relevant.

READER BRIEF
{brief}

SOURCES
{sources}

Reply with a JSON object: {{"sources": [{{"n": 1, "relevant": true, "why": "..."}}, ...]}},
one entry per source, "why" in {language}, one short sentence."""


def judge_relevance(llm, brief: dict, checks: list[SourceCheck], language: str) -> None:
    """
    Marks sources about another field altogether (`off_topic` = the model's reason), in
    place; they are offered last, refused by default. The preview of the titles already lets the user refuse them, but a museum's feed
    offered to an energy engineer (first real run, 2026-12-03: the domain had changed hands)
    only wastes their attention. Deliberately lenient: a first wording ("does it publish on
    what this reader looks for?") rejected edie.net, energynews.pro and cdurable.info for an
    industrial-heat reader on five titles each — the user qualifies sources, not the model.
    On any failure nothing is marked.
    """
    if not checks:
        return
    listing = "\n\n".join(
        f"{n}. {c.name} — {c.feed_url}\n" + "\n".join(f"   - {t}" for t in c.sample)
        for n, c in enumerate(checks, 1))
    try:
        data = json.loads(clean_json(ask_model(llm, RELEVANCE_PROMPT.format(
            brief=yaml.safe_dump(brief, allow_unicode=True, sort_keys=False),
            sources=listing, language=language))))
        verdicts = data.get("sources") if isinstance(data, dict) else None
    except Exception:
        return
    for v in verdicts or []:
        if not isinstance(v, dict):
            continue
        try:
            n = int(v.get("n"))
        except (TypeError, ValueError):
            continue
        if not 1 <= n <= len(checks):          # n=0 would silently mark the LAST source
            continue
        check = checks[n - 1]
        relevant = v.get("relevant")
        if relevant is False or (isinstance(relevant, str)
                                 and relevant.strip().lower() in ("false", "no")):
            check.off_topic = str(v.get("why") or "off topic").strip()


# ── sources.yaml ─────────────────────────────────────────────────────────────

def load_sources(path: Path) -> dict:
    """
    The current sources.yaml as a dict ({} when absent). Raises ValueError when the file is
    not readable YAML or not a mapping: the step then changes nothing.
    """
    if not path.is_file():
        return {}
    try:
        current = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (yaml.YAMLError, OSError) as e:
        raise ValueError(str(e).splitlines()[0]) from e
    if not isinstance(current, dict) or not isinstance(current.get("feeds") or [], list):
        raise ValueError("expected a mapping with a `feeds` list")
    return current


def merge_sources(current: dict, feeds: list[dict], queries: list[str]) -> dict:
    """
    The content of sources.yaml after adding `feeds` and `queries` to `current` (pure): its
    feeds and keys are kept, a feed URL already there is not added twice. Queries are added
    only when the file has none — the user's own queries are not diluted by a model's new
    wording on every run (review, 2026-12-03; CLAUDE.md asks for 3 to 5).
    """
    current = dict(current)
    existing = list(current.get("feeds") or [])
    urls = {f.get("url") for f in existing if isinstance(f, dict)}
    for f in feeds:
        if f["url"] not in urls:
            existing.append({"name": f["name"], "url": f["url"]})
            urls.add(f["url"])
    current["feeds"] = existing
    if not current.get("search_queries") and queries:
        current["search_queries"] = list(dict.fromkeys(queries))
    return current


def write_sources(path: Path, content: dict) -> None:
    """
    Writes sources.yaml atomically. An existing file is kept first as sources.yaml.bak:
    the YAML dump drops its comments, which a hand-curated file is full of.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file():
        shutil.copy2(path, path.with_name(path.name + ".bak"))
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(yaml.safe_dump(content, allow_unicode=True, sort_keys=False, width=100),
                   encoding="utf-8")
    tmp.replace(path)


# ── the interactive step ─────────────────────────────────────────────────────

def _site_name(url: str) -> str:
    return host_of(url) or url


def _shared_host(host: str) -> bool:
    """A host many outlets publish on (Substack, Medium…): never a duplicate by host alone."""
    return any(host == t or host.endswith("." + t) for t in MULTI_TENANT_HOSTS)


def _as_url(answer: str) -> str:
    """What the user pasted as a URL: "example.com:8080/feed" gets its https:// too."""
    answer = answer.strip()
    return answer if re.match(r"^https?://", answer, re.I) else "https://" + answer


def choose_sources(llm, io, msgs: dict, brief: dict, language: str, profile_dir: Path,
                   min_sources: int = 3, checker=check_all, search_cfg: dict | None = None,
                   searcher=search_outlets) -> int:
    """
    Runs the sources step and writes sources.yaml. Returns the number of feeds accepted.
    `checker(outlets) -> [SourceCheck]` and `searcher` are injected for tests; search is
    used only when `search_cfg` is given with `enabled: true`.

    Ctrl-D (or Ctrl-C) during the step ends it like an empty answer: the sources already
    kept are written — it is a natural way to finish, and the brief is already saved.
    """
    path = profile_dir / "sources.yaml"
    try:
        current = load_sources(path)
    except ValueError as e:
        io.say(msgs["sources_unreadable"].format(path=path, error=e))
        return 0
    feeds_now = [f for f in current.get("feeds") or [] if isinstance(f, dict)]
    seen: list[str] = [str(f.get("name", "")) for f in feeds_now]
    seen_hosts = {h for f in feeds_now
                  if (h := host_of(str(f.get("url", "")))) and not _shared_host(h)}
    accepted: list[dict] = []
    queries: list[str] = []
    try:
        queries = _choose(llm, io, msgs, brief, language, checker, search_cfg, searcher,
                          seen, seen_hosts, accepted)
    except (EOFError, KeyboardInterrupt):
        io.say("")

    if not accepted and not current:
        io.say(msgs["sources_none"])
        return 0
    content = merge_sources(current, accepted, queries)
    if content != current:
        write_sources(path, content)
        io.say(msgs["saved"].format(path=path))
        if content.get("search_queries") != current.get("search_queries"):
            io.say(msgs["sources_queries"].format(
                queries=" · ".join(content["search_queries"])))
    if len(content["feeds"]) < min_sources:
        io.say(msgs["sources_few"].format(count=len(content["feeds"]), min=min_sources))
    return len(accepted)


def _choose(llm, io, msgs, brief, language, checker, search_cfg, searcher,
            seen: list, seen_hosts: set, accepted: list) -> list[str]:
    """
    The interactive part of choose_sources: fills `accepted` as the user keeps sources (so
    an interruption keeps them) and returns the search queries of the first proposal.
    """
    queries: list[str] = []
    round_no = 0
    io.say("")
    io.say(msgs["sources_intro"])
    while True:
        io.say(msgs["sources_searching"])
        try:
            proposal = propose(llm, brief, language, seen)
        except Exception as e:
            io.say(msgs["model_error"].format(error=str(e)[:120]))
            proposal = {"outlets": [], "search_queries": [], "discovery_queries": []}
        if not queries:
            queries = proposal["search_queries"]
        outlets = proposal["outlets"]
        # the first round also asks the local search engine, when there is one
        # short headline-like queries find outlets; the long pipeline queries found too few
        # news results to name more than two outlets (first real runs, 2026-12-03)
        discovery = proposal.get("discovery_queries") or queries
        if search_cfg and search_cfg.get("enabled") and discovery and round_no == 0:
            hosts = {host_of(o["url"]) for o in outlets} | seen_hosts
            outlets = outlets + searcher(search_cfg, discovery, hosts)
        round_no += 1
        # one entry per outlet: by name and by domain (the model's "ADEME" and the search
        # result ademe.fr are one source)
        fresh = []
        for o in outlets:
            host = host_of(o["url"])
            if o["name"] in seen or (host and host in seen_hosts):
                continue
            seen.append(o["name"])
            if host and not _shared_host(host):
                seen_hosts.add(host)
            fresh.append(o)
        checks = checker(fresh) if fresh else []
        verified = [c for c in checks if c.ok]
        judge_relevance(llm, brief, verified, language)
        io.say(msgs["sources_checked"].format(ok=len(verified), total=len(checks)))
        # the model's doubts come last and default to "no"; the user still sees them —
        # the judge also doubted Le Monde and Carbon Brief for an industrial-heat reader
        for check in sorted(verified, key=lambda c: bool(c.off_topic)):
            if check.off_topic and check is next(c for c in verified if c.off_topic):
                io.say("")
                io.say(msgs["sources_doubtful"])
            if _offer(io, msgs, check):
                accepted.append({"name": check.name, "url": check.feed_url})
        if not is_yes(io.ask(msgs["sources_more"]), msgs):
            break

    # sites the user already reads
    while True:
        answer = io.ask(msgs["sources_own"]).strip()
        if not answer:
            break
        url = _as_url(answer)
        check = checker([{"name": _site_name(url), "url": url, "why": ""}])[0]
        if not check.ok:
            io.say(msgs["sources_failed"].format(url=url, error=check.error))
            continue
        if _offer(io, msgs, check):
            accepted.append({"name": check.name, "url": check.feed_url})
    return queries


def _offer(io, msgs: dict, check: SourceCheck) -> bool:
    """Shows one verified source with its latest titles; True if the user accepts it."""
    io.say("")
    io.say(f"── {check.name} — {check.feed_url}")
    if check.why:
        io.say(f"   {check.why}")
    if check.off_topic:
        io.say(f"   ⚠ {check.off_topic}")
    for date, title in check.titles:
        io.say(f"   {date}  {title[:100]}")
    if check.off_topic:                                  # Enter refuses a doubtful source
        return is_yes(io.ask(msgs["sources_accept_doubtful"]), msgs)
    answer = io.ask(msgs["sources_accept"])
    return not answer.strip() or is_yes(answer, msgs)   # Enter keeps it
