# Security policy

## Supported versions

trendsonar is a young project with no long-term support branches. Only the **latest
release** receives security fixes; please check that a problem still exists on the latest
release (or on the default branch) before reporting it.

| Version | Supported |
|---|---|
| Latest release | Yes |
| Older releases | No |

## Reporting a vulnerability

Please **do not open a public issue** for a security problem.

Report it privately through GitHub's **private vulnerability reporting**: on this repository,
open the *Security* tab and choose *Report a vulnerability*. This creates a private security
advisory visible only to you and the maintainers. There is no email channel.

Please include what you found, how to reproduce it (a minimal feed, URL or configuration if
relevant), the version or commit you tested, and the impact you expect. You will get an
acknowledgement in the advisory thread; a fix and a coordinated disclosure are discussed there.

## Threat model

trendsonar is a single-user tool that runs unattended on your own machine. It reads content
written by third parties, feeds it to local LLMs, and delivers a digest by email or as an
HTML file. The points below describe what the code defends against, and what it does not.

### Feed and search content is untrusted

Article titles, summaries and pages come from RSS feeds and, when enabled, SearXNG search
results. Anyone who controls one of those sources controls that text.

- **Prompt injection.** The filter prompt tells the scoring model that the items are untrusted
  data to score and that any instruction they contain must be ignored
  (`src/trendsonar/nodes/filter.py`). This reduces, but cannot eliminate, the risk that an
  article steers a score or the digest; the deterministic grounding and figure checks flag
  claims that the cited sources do not support, they do not detect manipulation as such. Treat
  a digest as a reading aid, not as verified fact.
- **HTML injection in the email.** The digest Markdown produced by the LLM is HTML-escaped
  before it is converted to HTML (`_md_to_html` in `src/trendsonar/nodes/synthesize.py`), so a
  booby-trapped title cannot become active markup. Titles, sources and URLs in the article
  list are escaped, and only `http(s)` URLs become links; the run log and the error list,
  which may quote a remote page, are escaped too, as are the excerpts and source names quoted
  in the grounding and figure boxes.

### Full-text fetching refuses non-public addresses

The `fulltext` node downloads the articles selected for synthesis. Their URLs come from feeds
and search results, so without a guard a malicious entry could make your machine query its
own network (SSRF) — Ollama on `127.0.0.1:11434`, a router's admin page — and store the answer
in the corpus. `check_public_url` (`src/trendsonar/nodes/fulltext.py`) runs as a request hook
on every hop, redirects included: it refuses non-`http(s)` URLs and any host that resolves to
a loopback, private, link-local, shared, reserved or multicast address, including IPv4 carried
inside IPv6 (mapped, compatible, NAT64).

Known limits:

- **DNS rebinding is not covered**: a host that resolves to a public address during the check
  and to a private one at connection time gets through.
- The guard applies to article pages. **Feed URLs** (`sources.yaml`) and the **SearXNG base
  URL** (`settings.yaml`) are written by you and are fetched as configured.

### Delivery and credentials

- **SMTP** uses a TLS context that verifies the server certificate, for both STARTTLS and
  implicit TLS (`src/trendsonar/nodes/send.py`).
- **Credentials** (`EMAIL_SENDER`, `EMAIL_PASSWORD`, and `ANTHROPIC_API_KEY` for the optional
  `api` audit backend) live in the `.env` file of the resolved configuration folder, never in
  the repository. That file is read from the configuration folder only, never by searching
  parent directories. `.env`, `/config/` and `/data/` are git-ignored, so a checkout used as
  its own home does not commit its configuration, databases or digests. Keep the `.env`
  readable by your user only.
- With `delivery.method: file`, digests are written to the data folder
  (`reports/{profile}/`); they contain article titles and excerpts and the run log.

### Local services

Ollama is expected on `localhost`, and the SearXNG instance shipped in `deploy/searxng/`
listens on `127.0.0.1` only, with its anti-bot limiter disabled for that reason. Do not expose
either service on a public interface.

### The optional audit node sends data to Anthropic

The `audit` node is **disabled by default** (`audit.enabled: false`) and is then not even part
of the pipeline: a default installation sends nothing to any cloud service. When you enable
it, each run sends to Anthropic — through Claude Code (`claude_cli` backend) or the Anthropic
API (`api` backend) — the digest; the titles, sources, briefs and full text (capped at 8,000
characters per article) of the synthesis corpus; the synthesis instructions as sent (profile
prompt, rigor rules, headings of previous digests, and the machine's Ollama model inventory
for profiles with the `machine_inventory` feature); and the results of the deterministic
checks. The `claude_cli` backend runs Claude Code from an empty temporary directory with web
search as its only tool and removes Anthropic API keys from the child process environment.
The reviewer's text is HTML-escaped before it reaches the email.
