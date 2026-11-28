# Local SearXNG for trendsonar

SearXNG is a self-hosted metasearch engine: it queries several public engines (Bing News,
DuckDuckGo, Google…) and aggregates their results, with no API key or subscription. trendsonar
uses it to widen its collection beyond the fixed RSS feeds of each profile — the goal is
the **diversity of independent sources**, not freshness (see "Complementary search" in the
repository's CLAUDE.md).

The instance only listens on `127.0.0.1:8888` and runs in a Docker container, driven by a
user systemd unit, like the trendsonar timers — no `docker compose` needed.

## Contents

| File | Role |
|---|---|
| `settings.yml` | Minimal configuration: JSON API enabled, limiter disabled (a single local client) |
| `searxng-trendsonar.service` | User systemd unit that starts the container, pinned image |
| `.env` | **To be created, not versioned**: the instance's secret key |

## Activation (once)

```bash
cd ~/trendsonar

# 1. Secret key, read by the container — never versioned (.env is ignored by git)
echo "SEARXNG_SECRET=$(openssl rand -hex 32)" > deploy/searxng/.env
chmod 600 deploy/searxng/.env

# 2. User systemd unit. To start it at boot without an open session, enable linger once:
#    loginctl enable-linger "$USER"
ln -s ~/trendsonar/deploy/searxng/searxng-trendsonar.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now searxng-trendsonar.service

# 3. Check that the JSON API answers (first start: ~10 s)
curl -s "http://127.0.0.1:8888/search?q=test&format=json&categories=news" | head -c 300

# 4. Enable search in the pipeline: in your settings.yaml (~/.config/trendsonar/ by default,
#    see src/trendsonar/paths.py), set  search > enabled: true
```

Then a check run, which must not overwrite the day's digest:

```bash
uv run trendsonar run --profile general-ai --force
journalctl --user -u searxng-trendsonar -n 30
```

In the digest's run log, a `🔎 collect: SearXNG search: N articles outside the RSS
feeds…` line says what the search brought in, and the `🎯 filter` line says how many passed
the threshold (the part of the line about articles from search). The exact wording is
defined in `src/trendsonar/nodes/collect.py` and `src/trendsonar/nodes/filter.py`.

## If the instance is stopped

Nothing breaks: the collect node writes a `⚠️ search unavailable` line in the log,
adds the error to the report, and the run continues with the RSS feeds alone.

## Updating the image

The version is pinned in `searxng-trendsonar.service`. Upstream engines change often
and SearXNG follows: a monthly update is reasonable.

```bash
docker pull searxng/searxng:<new-version>     # tags: hub.docker.com/r/searxng/searxng/tags
# edit the ExecStart line of the unit, then:
systemctl --user daemon-reload && systemctl --user restart searxng-trendsonar
uv run pytest tests/test_search.py
```

## Known limits (measured on 2026-10-07)

- **Engines suspend quickly** ("too many requests" from Brave on the very first request,
  Reuters in HTTP error). The log lists the suspended engines; if Bing News is suspended in
  turn, the search brings nothing more and says so.
- **"general" category unusable**: listing pages, LinkedIn posts, no
  date on 29 results. Only "news" is queried.
- **Relative dates**: Bing News does not provide `publishedDate` but "3 hours ago" in
  `metadata`, which is interpreted. Day-level precision.
