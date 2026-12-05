# Installation

This guide takes a new Linux machine from nothing to a weekly digest delivered by a systemd
timer. Everything runs locally: the articles are analysed and the digest is written by
open-weight models served by Ollama. The two optional parts that reach outside the machine,
the SearXNG search and the audit, are off in the shipped settings.

For every key mentioned here, see [configuration.md](configuration.md). To adapt or create a
watch theme, see [writing-a-profile.md](writing-a-profile.md).

## Requirements

| Requirement | Notes |
|---|---|
| Linux | Developed and measured on Ubuntu 26.04. |
| Python 3.12+ | `uv` provides it if the system has none (`requires-python = ">=3.12"`). |
| [uv](https://github.com/astral-sh/uv) | Installs the `trendsonar` command and manages its environment. |
| [Ollama](https://ollama.com) | Running and reachable, by default at `http://localhost:11434` (`ollama.base_url`). |
| A GPU | Large enough for the synthesis model **and** its context (see below). |
| Optional: an SMTP account | Only for email delivery. The shipped settings write the digest to a file. |
| Optional: Docker | Only for the SearXNG complementary search. |

### Sizing the GPU

Ollama pre-allocates the model's KV cache for the whole context window when it loads the
model, so what has to fit in video memory is:

```
VRAM needed = model weights + KV cache for num_ctx
```

If it does not fit, Ollama spills part of the model to system RAM and generation slows down
sharply (measured on the reference machine: from about 30 to about 4 tokens per second).

The shipped settings are tuned for the reference machine, an RTX 3090 Ti with 24 GB:

| Setting | Shipped value | Role |
|---|---|---|
| `ollama.model_filter` | `qwen3.8:27b` | Analyses each article of the week alone (summary, theses with quotes, themes, kind: one short call per article, `num_ctx` 16,384, no thinking) and judges the closest thesis pairs. |
| `ollama.model_embed` | `bge-m3` | One vector per thesis, compared by cosine to find what comes back (small embedding model). |
| `ollama.model_synthesize` | `qwen3.8:27b` | Writes the digest (one long call per run, thinking enabled). |
| `ollama.num_ctx_synthesize` | `32768` | Context window of the synthesis model. |

Measured there at a 32K context: `qwen3.8:27b` takes 17 GB, 100% on the GPU. Two models of the
same advertised size can behave very differently (another 27B model took 25 GB at the same
context and spilled 12% onto the CPU), so the estimate only rules out obvious misfits: always
measure.

On a smaller card:

1. Lower `ollama.num_ctx_synthesize` first. It must still hold the prompt (about 3K tokens),
   the model's thinking (about 5K) and the answer (about 1K); validation refuses values under
   2048.
2. If that is not enough, choose smaller open-weight models for `model_synthesize` and/or
   `model_filter`. Keep `weights + KV cache ≤ VRAM − 1 GB`.
3. Check the real placement after the first load:

```bash
ollama ps
```

The `PROCESSOR` column must read `100% GPU` for the synthesis model. Any share on the CPU
means the model overflows: lower the context or pick a smaller model.

## Install

```bash
git clone https://github.com/cgranetgithub/trendsonar ~/trendsonar
uv tool install --editable ~/trendsonar
```

This installs the `trendsonar` command into `~/.local/bin` (make sure it is on your `PATH`;
`uv tool update-shell` adds it).

**Why `--editable`:** the command then runs the checkout's code, so updating is a `git pull`.
Without it, `uv tool install` copies the code, and every update needs:

```bash
uv tool install --reinstall ~/trendsonar
```

To work on the code itself, use the locked environment of the checkout and prefix commands with
`uv run`:

```bash
cd ~/trendsonar && uv sync --extra test && uv run trendsonar check
```

## Create the configuration

```bash
trendsonar init
```

`init` copies the example settings packaged with the code (`src/trendsonar/examples/config/`)
to your configuration folder and creates the data folder:

| What | Default location |
|---|---|
| `settings.yaml`, `.env.example` | `~/.config/trendsonar/` |
| Databases (`db/`) and archived digests (`reports/`) | `~/.local/share/trendsonar/` |
| Credentials | `~/.config/trendsonar/.env` (you create it, see below) |

No example profile is copied: a profile describes its own reader (`reader.yaml`), and one
written for someone else gives digests tuned for someone else. `trendsonar configure` interviews
you and writes it (see [writing-a-profile.md](writing-a-profile.md)). `init` never overwrites: if the configuration
folder is not empty, it copies nothing and exits with code 1.

The locations follow `XDG_CONFIG_HOME` / `XDG_DATA_HOME` when they are set. To keep everything in
one folder instead, pass `--home DIR` (or set `TRENDSONAR_HOME=DIR`): configuration in
`DIR/config`, data in `DIR/data`, credentials in `DIR/.env`. The full resolution order is in
[configuration.md](configuration.md#where-configuration-and-data-live).

## Pull the models

Pull the models named in `settings.yaml` (`ollama.model_filter`, `ollama.model_synthesize`
and `ollama.model_embed`). With the shipped settings the analysis model and the writer are the
same 27B model:

```bash
ollama pull qwen3.8:27b
ollama pull bge-m3
```

The run refuses to start (and `check` fails) when any of the three is missing: since v2 every
thesis gets a bge-m3 vector, so the embedding model is required, also under the Claude
backend.

If you changed the models in `settings.yaml`, pull those instead.

## Check the setup

```bash
trendsonar check                      # every profile
trendsonar check --profile my-watch   # one profile
```

`check` runs the same validation as a real run, plus the SMTP credentials (when
`delivery.method` is `smtp`) and one attempt, without waiting, to reach Ollama and find the
three models. Example output with one profile written and Ollama stopped (on a fresh
configuration with no profile yet, `check` says so and exits 1):

```
Configuration: /home/you/.config/trendsonar (XDG)
Data:          /home/you/.local/share/trendsonar
Credentials:   /home/you/.config/trendsonar/.env (absent)
✅ my-watch: 12 feeds, features: none
❌ ollama: unreachable at http://localhost:11434 — [Errno 111] Connection refused
❌ configuration not ready
```

How to read it:

| Line | Meaning |
|---|---|
| `Configuration: … (XDG)` | Which folder was used, and which rule chose it (`--home`, `TRENDSONAR_HOME`, `current directory`, `XDG`). |
| `Credentials: … (absent)` | No `.env` file. Fine with `delivery.method: file`. |
| `✅ <profile>: N feeds, features: …` | The profile is valid. |
| `⚠️ <profile>` followed by an indented `⚠️ … missing, required by feature …` | A declared feature has no data file. Not fatal: the run reports it and the digest still goes out. |
| `❌ <profile>: invalid configuration:` and a list | Each problem with its file and key. Fix them and re-run. |
| `❌ delivery smtp: environment variable(s) not set` | `EMAIL_SENDER` / `EMAIL_PASSWORD` missing from the environment and from `.env`. |
| `❌ ollama: model_filter \`…\` is not installed` | Pull the model it names. |
| `❌ ollama: unreachable at …` | Ollama is not running, or `ollama.base_url` is wrong. |

The exit code is 0 when the last line is `✅ configuration ready`, 1 otherwise.

## First run

```bash
trendsonar run --profile my-watch
```

The shipped settings use `delivery.method: file`: no email is sent, and the digest is written to

```
~/.local/share/trendsonar/reports/my-watch/<YYYY-MM-DD>.html
```

with a Markdown copy (`<YYYY-MM-DD>.md`) and the full step-by-step report
(`<YYYY-MM-DD>-report.html`) next to it. Open the HTML file in a browser: the digest, then the
newsletter of the week. The report shows what each step collected, kept and decided, with
links; with `smtp` it is attached to the email. The run log is printed on the terminal at the
end of the run.

Expect a thin first digest. A trend is a thesis of the week that articles of other sites
published BEFORE the window already put forward: the first run covers 7 days and has little
earlier material to match against, so a digest of one line ("no trend this week") is a valid
result, not a failure. Every run adds to the base, and `trendsonar backfill --profile
my-watch` analyses articles stored without an analysis (a migrated v1 database) so they can be
matched.

Two flags for testing:

| Command | Effect |
|---|---|
| `trendsonar run --profile my-watch --dry-run` | Whole pipeline, nothing delivered, `last_sent` untouched (so the next run covers the same window); archived as `<date>-force-HHMM.*`. |
| `trendsonar run --profile my-watch --force` | Runs and delivers as usual, but when the day's email is already archived the new one is written next to it (`-force-HHMM`) instead of over it. There is no "seen" state to ignore. |
| `trendsonar run --profile my-watch --no-collect` | Skips feeds and search and works on the week already stored. |

## Receive the digest by email

1. Create the credentials file from the template copied by `init`, and make it private:

   ```bash
   cp ~/.config/trendsonar/.env.example ~/.config/trendsonar/.env
   chmod 600 ~/.config/trendsonar/.env
   ```

   With `--home DIR`, the template is in `DIR/config/.env.example` and the file to create is
   `DIR/.env`.

2. Fill in `EMAIL_SENDER` (the SMTP account) and `EMAIL_PASSWORD`. For Gmail, use an
   [App Password](https://myaccount.google.com/apppasswords) (16 characters, no spaces;
   it requires two-step verification), never the account password. Variables already set in
   the environment take precedence over the file.

3. In `settings.yaml`, switch the delivery method and check the server:

   ```yaml
   delivery:
     method: smtp
     smtp:
       host: "smtp.gmail.com"
       port: 587
       security: starttls   # starttls (usually port 587) | ssl (implicit TLS, usually port 465)
   ```

   The server certificate is verified in both modes.

4. Set the recipient in each profile's `profile.yaml` (`email.recipient`, required with `smtp`).
   Each profile can go to a different address. `email.subject` may contain `{date}`.

5. Run `trendsonar check` again: it now also verifies that the two variables are set.

The email carries the digest, the per-step tallies, the audit summary, the newsletter of the
week (within about 60 KB, then titles only) and the full report as an HTML attachment.

A failed send is retried 4 times over about 8 minutes, except an authentication refusal, which
is not retried. As long as a digest has not been delivered, the date of the last delivery
(`last_sent`) does not move: the next run's window starts there (up to 21 days back), so
nothing is lost.

## Schedule with systemd

`deploy/systemd/` ships a template service and three example weekly timers:

| File | Role |
|---|---|
| `trendsonar@.service` | One instance per profile (`%i`), runs `~/.local/bin/trendsonar run --profile %i`. Never enabled itself: its timer starts it. |
| `trendsonar@security.timer` | Monday 07:00 |
| `trendsonar@general-ai.timer` | Wednesday 07:00 |
| `trendsonar@local-ai.timer` | Friday 07:00 |

Install them as user units, by symbolic link so they follow the repository:

```bash
mkdir -p ~/.config/systemd/user
ln -sf ~/trendsonar/deploy/systemd/trendsonar@.service ~/.config/systemd/user/
ln -sf ~/trendsonar/deploy/systemd/trendsonar@security.timer ~/.config/systemd/user/

systemctl --user daemon-reload
systemctl --user enable --now trendsonar@security.timer

# Run user units even when you are not logged in (once per machine)
loginctl enable-linger "$USER"
```

Repeat the `ln` and `enable` lines for each timer you want. To change the day or hour, edit
`OnCalendar=` (copy the timer instead of linking it if you edit it). A timer for a new profile
is a copy of an existing one renamed `trendsonar@<profile>.timer`; do not add a `Requires=`
line to a timer: it would start the service at every boot and every `enable --now`.

Useful commands:

```bash
systemctl --user list-timers "trendsonar@*"          # next and last runs
systemctl --user start trendsonar@security.service   # run now, without waiting
journalctl --user -u "trendsonar@*.service" -f       # follow the logs
journalctl --user -u trendsonar@security.service -n 50
systemctl --user --failed                            # runs that ended in error
```

Points to know:

- **The command must be installed before the first timer fires.** If `~/.local/bin/trendsonar`
  does not exist, systemd fails at exec with status `203/EXEC` before any trendsonar code runs,
  so no alert email can go out; it shows in `systemctl --user --failed`. If the command lives
  elsewhere, edit `ExecStart=`.
- **Another configuration home:** uncomment the `Environment=TRENDSONAR_HOME=…` line of the
  service.
- **No ordering after Ollama.** These are user units and `ollama.service` is a system unit: a
  user unit cannot be ordered after a system unit (the directive would be silently ignored).
  With `Persistent=true`, a slot missed while the machine was off is caught up a few seconds
  after boot, often before Ollama answers. The program therefore waits itself: before
  starting the pipeline it polls Ollama for up to 5 minutes, then checks that the three models
  are installed. If Ollama never answers or a model is missing, it delivers an alert report
  instead of the digest (through the configured delivery method) and exits with code 1,
  without moving `last_sent`, so no article is lost.
- A run that fails to deliver its digest, or stops on an unexpected error, also exits with
  code 1, so it is listed by `systemctl --user --failed`.

`trendsonar daemon --profile <name>` is a troubleshooting fallback for machines without systemd:
it runs the profile **every day** at `digest.schedule_hour`, not weekly.

## Optional: complementary search (SearXNG)

RSS feeds are a fixed list; a local SearXNG instance lets each profile's `search_queries` bring
in articles from outlets the feeds do not cover. It needs Docker and runs as a user systemd
unit. Setup and activation: [`deploy/searxng/README.md`](../deploy/searxng/README.md). Then set
`search.enabled: true` in `settings.yaml`. If the instance is down, the run continues on the
RSS feeds and the run log says so.

## Optional: audit by a frontier model

The audit has the finished digest reread by a cloud model (Claude) that scores it on six
criteria and explains its findings in the email and in the report. It never writes or changes the digest
and cannot block its delivery. (The other optional cloud use, the Claude backend that runs
every LLM call on Claude, is described in configuration.md under `llm`.)

It is **off** in the shipped settings (`audit.enabled: false`); with `false` the node is not
even part of the pipeline and nothing leaves the machine.

**What it sends off the machine when enabled:** the digest; the titles, sources, analyses and
full text (capped at 8,000 characters per article) of the articles cited by the trends, all
already public; and the writer's instructions as sent (the reader brief, the shared rigor
rules and, with `machine_inventory`, the list of installed Ollama models). With no trend this
week there is nothing to audit and nothing is sent.

Two backends (`audit.backend`):

| Backend | Requires | Billing |
|---|---|---|
| `claude_cli` (default) | Claude Code installed and logged in on the machine. If `claude` is not on the systemd user `PATH`, set its full path in `audit.claude_bin`. | Uses your own Claude subscription: nothing billed per call, counts against the plan's usage limits. The login expires about monthly; the run report warns 10 days before. Subscription login is for your own use: if digests go to third parties, use `api`. |
| `api` | The Anthropic SDK, and `ANTHROPIC_API_KEY` in `.env` (or a profile created by `ant auth login`). | Billed to an Anthropic Console organization. |

The SDK is an optional dependency. With the installed command, add it to the tool environment:

```bash
uv tool install --editable "$HOME/trendsonar[audit]"
```

(In a development checkout: `uv sync --extra audit`.) Re-run this form whenever you reinstall,
or the SDK is dropped. `claude_cli` needs no extra Python package.

Then set `audit.enabled: true`. Audit ratings over time: `trendsonar audit-report`
(`--details` for verdicts and contested passages).

## Upgrade

```bash
git -C ~/trendsonar pull
```

With an editable install that is all, unless `pyproject.toml` changed its dependencies; then
re-run the install with `--reinstall` (add `[audit]` as above if you use the `api` audit
backend):

```bash
uv tool install --reinstall --editable ~/trendsonar
```

Without `--editable`, always run `uv tool install --reinstall ~/trendsonar` after a pull.

Your configuration is never touched by an upgrade, and `init` never overwrites it. To pick up
new settings or prompt changes from the examples, compare by hand:

```bash
diff ~/.config/trendsonar/settings.yaml ~/trendsonar/src/trendsonar/examples/config/settings.yaml
```

Then run `trendsonar check`.

## Uninstall

```bash
# Timers and service
systemctl --user disable --now trendsonar@security.timer   # repeat for each enabled timer
rm ~/.config/systemd/user/trendsonar@*
systemctl --user daemon-reload

# The command
uv tool uninstall trendsonar

# Configuration, credentials, databases and archived digests (irreversible)
rm -rf ~/.config/trendsonar ~/.local/share/trendsonar
```

If you set up SearXNG, see its README for its unit and container.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| Report "⚠️ Run cancelled — Ollama model(s) not found", or `Ollama unreachable at … after waiting 300s`; exit code 1 | Ollama was not answering after 5 minutes, or a configured model is not installed. Check `systemctl status ollama`, `ollama list` and `ollama.base_url`; `ollama pull <name>`. No article was consumed. |
| `❌ ollama: model_filter \`…\` is not installed` in `check` | `ollama pull` the name shown, or change it in `settings.yaml`. |
| `invalid configuration:` followed by a list; exit code 2, no email | `ConfigError`: each line names a file and a key. Fix them and run `trendsonar check`. An unknown profile name also exits with 2 and lists the profiles found. |
| `send` line `delivery failed (…)` with an SMTP authentication error, not retried | The SMTP server refused the credentials. For Gmail, generate a new App Password and put it in `.env`. |
| `❌ delivery smtp: environment variable(s) not set` | `.env` missing, in the wrong folder, or incomplete. The `Credentials:` line of `check` shows where it is expected. |
| The digest is one line ("no trend this week") | No thesis of the week was carried by at least `pipeline.min_sources_per_trend` distinct sites with one published before the window. Normal on the first runs and on most weeks. To see why, read section 5 of the report (each thesis with its candidate matches, cosine and verdicts); if the `clean` line shows few `ok` articles, read the `collect` and `clean` sections: dead feeds, texts under `min_article_chars`, refused downloads. |
| `analyse` line with `failed` articles, or `without vectors` | The analysis model returned invalid JSON twice, or the embedding model did not answer. The articles are retried on the next run (or with `trendsonar backfill`); check `ollama list` for `model_embed`. |
| `invalid configuration:` naming `prompts.yaml` | A profile written before 2026-12-03. Describe its reader in `reader.yaml` (see [writing-a-profile.md](writing-a-profile.md)) and delete `prompts.yaml`. A `model_rankings` feature only gives a warning (retired). |
| Run log `N refused (non-public address)` on the `clean` line | The full-text reader only fetches public addresses. On machines whose DNS returns private addresses for public sites (some VPNs and transparent proxies) or that reach the web only through a proxy, full-text reading does not work; those articles are not analysed and are retried on the next run. Since every article must be read before it is analysed, such a machine collects nothing. |
| `collect` line shows `failed: <source>` or `no entries: <source>` | The feed is dead, moved or blocks the request. Repair or remove it in `sources.yaml` (see [writing-a-profile.md](writing-a-profile.md)). |
| `search unavailable (…)` | SearXNG is not running at `search.base_url`. The run continued on the RSS feeds. |
| systemd status `203/EXEC` | `~/.local/bin/trendsonar` does not exist: install the command, or fix `ExecStart=`. |
| Generation very slow | The synthesis model spills to RAM. `ollama ps`; lower `ollama.num_ctx_synthesize` or use a smaller model. |
