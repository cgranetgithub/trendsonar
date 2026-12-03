"""
The validation step of `trendsonar configure`: the brief checked on real articles.

The latest articles of the profile's own feeds are read in full and scored by the real
filter prompt (filter.ASSESS_PROMPT with the brief's criteria and calibration), exactly as
a weekly run would score them. The user sees up to ten articles the filter would keep and
ten it would reject, and names those it got wrong; the disagreements go back into the
interview as one more turn, which rewrites the brief. The disputed articles are then
scored again with the new brief, so the user sees whether the change took.

Nothing is written to the profile's database: no corpus row, no theme, nothing marked
seen. The first real run downloads and scores these articles again — the price of a
validation that cannot leave a half-configured profile's history behind.

Origin: the maintainer's plan for the configurator (2026-12-03): a brief is a hypothesis
about what the reader wants; only real articles show whether the filter reads it that way.
"""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor

from trendsonar import reader
from trendsonar.nodes.collect import _fetch_feed
from trendsonar.nodes.filter import (ASSESS_PROMPT, CALIBRATION, _invoke, _score,
                                     _score_text, parse_assessment)
from trendsonar.nodes.fulltext import read_articles

SAMPLE_PER_FEED = 6      # newest entries taken from each feed
SAMPLE_TOTAL = 30        # articles downloaded, at most — ~3 s each to score on the 27B
SHOW = 10                # articles shown on each side of the threshold
MIN_ARTICLES = 4         # under this many read and scored, the check says it cannot judge
LOW_SHARE = 0.2          # under this share of articles kept, the sources are said to be off
FEED_WORKERS = 6


# ── the sample ───────────────────────────────────────────────────────────────

def sample_articles(feeds: list[dict], client=None, per_feed: int = SAMPLE_PER_FEED,
                    total: int = SAMPLE_TOTAL) -> tuple[list[dict], list[str]]:
    """
    The newest entries of each feed, interleaved feed by feed (one source must not fill the
    sample), at most `total`. Returns (articles, names of the feeds that failed). Requests go
    through the public-address guard (sources.http_client).
    """
    from trendsonar.sources import http_client
    own = client is None
    client = client or http_client()

    def fetch(feed):
        try:
            return _fetch_feed(client, feed, per_feed)
        except Exception:
            return None
    try:
        with ThreadPoolExecutor(FEED_WORKERS) as pool:
            results = list(pool.map(fetch, feeds))
    finally:
        if own:
            client.close()
    failed = [f.get("name", "") for f, r in zip(feeds, results) if r is None]
    queues = [sorted(r, key=lambda a: a.get("published") or "", reverse=True)
              for r in results if r]
    articles, seen = [], set()
    while queues and len(articles) < total:
        for queue in list(queues):
            if not queue:
                queues.remove(queue)
                continue
            article = queue.pop(0)
            if article["url"] not in seen:
                seen.add(article["url"])
                articles.append(article)
            if len(articles) >= total:
                break
    return articles, failed


# ── scoring ──────────────────────────────────────────────────────────────────

def score_article(llm, brief: dict, article: dict) -> tuple[float | None, str]:
    """
    (score, subject) of one article by the filter's own prompt, with an empty theme
    shortlist (the registry is not touched). Falls back on the plain score prompt like the
    filter does. Raises filter.LLMUnavailableError when the model cannot be reached.
    """
    domain, too_broad = reader.theme_scope(brief)
    prompt = ASSESS_PROMPT.format(
        domain=domain, criteria=reader.filter_criteria(brief), calibration=CALIBRATION,
        too_broad=too_broad, shortlist="(none yet)", title=article["title"],
        source=article["source"], text=_score_text(article))
    content = _invoke(llm, prompt).content or ""
    verdict = parse_assessment(content, [])
    if verdict is None:
        return _score(llm, article, reader.fallback_score_prompt(brief)), ""
    subject = ""
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL)
    match = re.search(r"\{.*\}", content, flags=re.DOTALL)
    try:
        subject = str(json.loads(match.group(0)).get("subject") or "").strip()
    except (AttributeError, ValueError):
        pass
    return verdict["score"], subject


def spread(items: list, n: int) -> list:
    """n items evenly spread over a sorted list (its ends included), all of them if fewer."""
    if len(items) <= n:
        return list(items)
    step = (len(items) - 1) / (n - 1)
    return [items[round(i * step)] for i in range(n)]


def numbers(answer: str, limit: int) -> list[int]:
    """The distinct numbers 1..limit in an answer like "2, 5 et 7", in order."""
    found = []
    for token in re.findall(r"\d+", answer or ""):
        n = int(token)
        if 1 <= n <= limit and n not in found:
            found.append(n)
    return found


def _line(n: int, article: dict) -> str:
    return f"  {n:>2}. [{article['score']:.0f}] {article['title'][:90]} — {article['source']}"


def disagreement_text(unwanted: list[dict], wanted: list[dict], why: str) -> str:
    """The turn given to the interview model: what the filter got wrong, in the reader's eyes."""
    parts = []
    if unwanted:
        parts.append("The filter KEPT these articles, but the reader does NOT want them:")
        parts += [f"- {a['title']} ({a['source']}): {a.get('subject') or ''}".rstrip(": ")
                  for a in unwanted]
    if wanted:
        parts.append("The filter REJECTED these articles, but the reader WANTS them:")
        parts += [f"- {a['title']} ({a['source']}): {a.get('subject') or ''}".rstrip(": ")
                  for a in wanted]
    if why:
        parts.append(f"The reader's reason: {why}")
    parts.append("Change the description (signals, noise, scope, focus) so that the filter "
                 "would decide these the way the reader wants — in general terms that will "
                 "hold for future articles, not by naming these articles.")
    return "\n".join(parts)


# ── the interactive step ─────────────────────────────────────────────────────

def validate_brief(filter_llm, io, msgs: dict, brief: dict, feeds: list[dict],
                   min_chars: int, fetch=sample_articles, read=read_articles) -> dict | None:
    """
    Scores the sample and asks the user where the filter is wrong. Returns
    {"turn": text for the interview, "disputed": [articles]} when they disagree, None when
    they agree or nothing could be scored. `fetch` and `read` are injected for tests.
    Propagates filter.LLMUnavailableError.
    """
    threshold = reader.threshold(brief)
    io.say("")
    io.say(msgs["validate_intro"])
    articles, failed = fetch(feeds)
    if failed:
        io.say(msgs["validate_feeds_failed"].format(names=", ".join(failed)))
    result = read(articles, min_chars)
    texts = result["kept"]
    io.say(msgs["validate_read"].format(read=len(texts), total=len(articles)))
    if len(texts) < MIN_ARTICLES:
        io.say(msgs["validate_too_few"])
        return None
    io.say(msgs["validate_scoring"].format(count=len(texts)))
    scored = []
    for done, article in enumerate(texts, 1):
        score, subject = score_article(filter_llm, brief, article)
        if score is not None:
            scored.append({**article, "score": score, "subject": subject})
        if done % 10 == 0 and done < len(texts):
            io.say(f"  {done}/{len(texts)}")
    if len(scored) < len(texts):
        io.say(msgs["validate_unscored"].format(count=len(texts) - len(scored)))
    if len(scored) < MIN_ARTICLES:
        # a model that refused or garbled every answer must not end on "the description
        # holds": nothing was judged (review, 2026-12-03)
        io.say(msgs["validate_no_scores"])
        return None
    kept = spread(sorted((a for a in scored if a["score"] >= threshold),
                         key=lambda a: -a["score"]), SHOW)
    rejected = spread(sorted((a for a in scored if a["score"] < threshold),
                             key=lambda a: -a["score"]), SHOW)

    io.say("")
    io.say(msgs["validate_kept"].format(count=sum(a["score"] >= threshold for a in scored),
                                        total=len(scored), threshold=f"{threshold:g}"))
    for n, article in enumerate(kept, 1):
        io.say(_line(n, article))
    if sum(a["score"] >= threshold for a in scored) < LOW_SHARE * len(scored):
        # measured on the first real check (2026-12-03): 1 kept out of 21 — the sources,
        # not the brief, were the problem, and the user would not have guessed it
        io.say(msgs["validate_low"])
    unwanted = [kept[n - 1] for n in numbers(io.ask(msgs["validate_unwanted"]), len(kept))] \
        if kept else []
    io.say("")
    io.say(msgs["validate_rejected"].format(threshold=f"{threshold:g}"))
    for n, article in enumerate(rejected, len(kept) + 1):
        io.say(_line(n, article))
    wanted = []
    if rejected:
        picked = numbers(io.ask(msgs["validate_wanted"]), len(kept) + len(rejected))
        wanted = [rejected[n - len(kept) - 1] for n in picked if n > len(kept)]
    if not unwanted and not wanted:
        io.say(msgs["validate_agree"])
        return None
    why = io.ask(msgs["validate_why"]).strip()
    return {"turn": disagreement_text(unwanted, wanted, why),
            "disputed": [(a, False) for a in unwanted] + [(a, True) for a in wanted]}


def recheck(filter_llm, io, msgs: dict, brief: dict, disputed: list) -> int:
    """
    Scores the disputed articles again with the new brief and says, for each, whether the
    filter now decides as the reader wanted. Returns how many are now right.
    """
    threshold = reader.threshold(brief)
    io.say("")
    io.say(msgs["validate_recheck"])
    right = 0
    for article, want in disputed:
        score, _ = score_article(filter_llm, brief, article)
        ok = score is not None and (score >= threshold) == want
        right += ok
        before = f"{article['score']:.0f}"
        after = "?" if score is None else f"{score:.0f}"
        io.say(f"  {'✅' if ok else '❌'} {before} → {after}  {article['title'][:90]}")
    io.say(msgs["validate_result"].format(right=right, total=len(disputed)))
    return right
