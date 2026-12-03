"""
Loading and validation of the configuration: `settings.yaml` and one folder per profile.

A profile folder holds:
- `profile.yaml` — identity: display name, digest language, optional features, email;
- `sources.yaml` — RSS feeds and complementary search queries;
- `prompts.yaml` — the filter and synthesis prompts, and the audit context;
- the data files of the features it declares (`accounts.yaml`, `regulatory_calendar.yaml`).

Validation is hand-written and runs before anything else: a configuration error must stop
the run with a message that names the file and the key, not surface as a `KeyError` from
the middle of a node twenty minutes into a run. It checks structure (required keys, types,
known values), not taste — thresholds and prompts are the user's business.
"""

import string
from pathlib import Path

import yaml

from trendsonar.llm import BACKENDS
from trendsonar.paths import Paths, resolve

# Optional pipeline stages a profile can switch on in its profile.yaml, and the data file
# each one reads from the profile folder (None: no file).
FEATURES: dict[str, str | None] = {
    "accounts": "accounts.yaml",                 # signals on followed companies
    "regulatory": "regulatory_calendar.yaml",    # verified deadlines, countdown
    "model_rankings": None,                      # model notoriety block (local models)
    "machine_inventory": None,                   # installed Ollama models in the prompt
    "trends": None,                              # digest built on counted signals with the
                                                 # profile's synthesis prompt (trend_digest),
                                                 # instead of brief + synthesize
}

PROFILE_FILES = ("profile.yaml", "sources.yaml", "prompts.yaml")
DELIVERY_METHODS = ("smtp", "file")

# Placeholders each prompt is formatted with (str.format). Anything else — a stray {name}, an
# unbalanced brace — raised a KeyError or ValueError in the middle of a run, outside the
# nodes' safety net, and `check` did not see it. Literal braces are written {{ and }}.
SUBJECT_PLACEHOLDERS = {"date": "2026-01-01"}

# Each placeholder with a value of the type the code passes, so that a trial format exercises
# conversions and format specs exactly as the real call will.
PROMPT_PLACEHOLDERS = {
    "filter.prompt": {"title": "", "source": "", "summary": ""},
    "synthesize.prompt": {"articles": "", "rankings": "", "inventory": "", "calendar": "",
                          "language": "English", "min_sources": 3},
}
SMTP_SECURITY = ("starttls", "ssl")


class ConfigError(Exception):
    """The configuration cannot run. The message lists every problem found."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("invalid configuration:\n" + "\n".join(f"  - {p}" for p in problems))


def _read_yaml(path: Path, problems: list[str]) -> dict:
    """Parsed mapping, or {} with a problem recorded (missing file, bad YAML, not a mapping)."""
    if not path.is_file():
        problems.append(f"{path}: file not found")
        return {}
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        problems.append(f"{path}: invalid YAML — {e}")
        return {}
    if data is None:
        return {}
    if not isinstance(data, dict):
        problems.append(f"{path}: expected a mapping at the top level, got {type(data).__name__}")
        return {}
    return data


def _get(data: dict, dotted: str):
    node = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _require(data: dict, dotted: str, kind: type | tuple, where: Path, problems: list[str]):
    value = _get(data, dotted)
    if value is None:
        problems.append(f"{where}: `{dotted}` is required")
    elif not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
        names = kind.__name__ if isinstance(kind, type) else " or ".join(k.__name__ for k in kind)
        problems.append(f"{where}: `{dotted}` must be {names}, got {value!r}")
    elif isinstance(value, str) and not value.strip():
        problems.append(f"{where}: `{dotted}` must not be empty")


def validate_settings(settings: dict, where: Path) -> list[str]:
    problems: list[str] = []
    for key in ("ollama.base_url", "ollama.model_filter", "ollama.model_synthesize"):
        _require(settings, key, str, where, problems)
    # Optional (bge-m3 when absent): the embedding model that shortlists the existing themes
    # shown to the filter (trendsonar/themes.py)
    embed = _get(settings, "ollama.model_embed")
    if embed is not None and (not isinstance(embed, str) or not embed.strip()):
        problems.append(f"{where}: `ollama.model_embed` must be a non-empty string, got {embed!r}")
    # Optional (`backend: ollama` when absent): which model answers the LLM calls
    # (trendsonar/llm.py). A typo must not silently run another backend.
    llm_block = settings.get("llm")
    if llm_block is not None and not isinstance(llm_block, dict):
        problems.append(f"{where}: `llm` must be a mapping, got {llm_block!r}")
        llm_block = {}
    llm_block = llm_block or {}
    llm_backend = llm_block.get("backend")
    if "backend" in llm_block and llm_backend not in BACKENDS:
        problems.append(f"{where}: `llm.backend` must be one of {', '.join(BACKENDS)}, "
                        f"got {llm_backend!r}")
    # A key present must hold a value: an explicit null would put None in the command line
    for key in ("claude_model", "claude_effort"):
        value = llm_block.get(key)
        if key in llm_block and (not isinstance(value, str) or not value.strip()):
            problems.append(f"{where}: `llm.{key}` must be a non-empty string, got {value!r}")
    if "claude_bin" in llm_block and not isinstance(llm_block["claude_bin"], (str, type(None))):
        problems.append(f"{where}: `llm.claude_bin` must be a string, got "
                        f"{llm_block['claude_bin']!r}")
    timeout = llm_block.get("timeout_s")
    if "timeout_s" in llm_block and (isinstance(timeout, bool)
                                     or not isinstance(timeout, (int, float)) or timeout <= 0):
        problems.append(f"{where}: `llm.timeout_s` must be a positive number, got {timeout!r}")
    num_ctx = _get(settings, "ollama.num_ctx_synthesize")
    if num_ctx is not None and (not isinstance(num_ctx, int) or isinstance(num_ctx, bool)
                                or num_ctx < 2048):
        problems.append(f"{where}: `ollama.num_ctx_synthesize` must be an integer ≥ 2048, "
                        f"got {num_ctx!r}")
    for key in ("pipeline.max_articles_per_source", "pipeline.max_articles_for_synthesis"):
        _require(settings, key, int, where, problems)
    # Optional (1,500 when absent): the minimum length of an article's text, see the `read`
    # node. A string or a negative number would silently let everything through or nothing.
    min_chars = _get(settings, "pipeline.min_article_chars")
    if min_chars is not None and (not isinstance(min_chars, int) or isinstance(min_chars, bool)
                                  or min_chars < 0):
        problems.append(f"{where}: `pipeline.min_article_chars` must be an integer ≥ 0, "
                        f"got {min_chars!r}")

    method = _get(settings, "delivery.method")
    if method not in DELIVERY_METHODS:
        problems.append(f"{where}: `delivery.method` must be one of {', '.join(DELIVERY_METHODS)}, "
                        f"got {method!r}")
    if method == "smtp":
        _require(settings, "delivery.smtp.host", str, where, problems)
        _require(settings, "delivery.smtp.port", int, where, problems)
        security = _get(settings, "delivery.smtp.security") or "starttls"
        if security not in SMTP_SECURITY:
            problems.append(f"{where}: `delivery.smtp.security` must be one of "
                            f"{', '.join(SMTP_SECURITY)}, got {security!r}")
    return problems


def validate_profile_files(profile_yaml: dict, sources: dict, prompts: dict,
                           profile_dir: Path, delivery_method: str | None) -> list[str]:
    problems: list[str] = []
    p_yaml, s_yaml, pr_yaml = (profile_dir / n for n in ("profile.yaml", "sources.yaml", "prompts.yaml"))

    features = profile_yaml.get("features") or []
    if not isinstance(features, list):
        problems.append(f"{p_yaml}: `features` must be a list, got {features!r}")
    else:
        for f in features:
            if not isinstance(f, str) or f not in FEATURES:
                problems.append(f"{p_yaml}: unknown feature {f!r} "
                                f"(known: {', '.join(sorted(FEATURES))})")
    for key in ("display_name", "language"):
        value = profile_yaml.get(key)
        if value is not None and (not isinstance(value, str) or not value.strip()):
            problems.append(f"{p_yaml}: `{key}` must be a non-empty string, got {value!r}")
    if delivery_method == "smtp":
        _require(profile_yaml, "email.recipient", str, p_yaml, problems)
    subject = _get(profile_yaml, "email.subject")
    if subject is not None and not isinstance(subject, str):
        problems.append(f"{p_yaml}: `email.subject` must be a string, got {subject!r}")
    # The subject is a format template too (send.py): a stray {name} failed every delivery,
    # alert emails included, while `check` said the configuration was ready.
    problems += _placeholder_problems(subject, "email.subject", SUBJECT_PLACEHOLDERS, p_yaml)

    feeds = sources.get("feeds")
    if not isinstance(feeds, list) or not feeds:
        problems.append(f"{s_yaml}: `feeds` must be a non-empty list")
    else:
        for i, feed in enumerate(feeds):
            if not isinstance(feed, dict) or not feed.get("name") or not feed.get("url"):
                problems.append(f"{s_yaml}: feed #{i + 1} needs a `name` and a `url`")
    queries = sources.get("search_queries")
    if queries is not None and (not isinstance(queries, list)
                                or not all(isinstance(q, str) for q in queries)):
        problems.append(f"{s_yaml}: `search_queries` must be a list of strings")

    _require(prompts, "filter.prompt", str, pr_yaml, problems)
    _require(prompts, "synthesize.prompt", str, pr_yaml, problems)
    threshold = _get(prompts, "filter.threshold")
    if threshold is not None and (isinstance(threshold, bool)
                                  or not isinstance(threshold, (int, float))
                                  or not 0 <= threshold <= 10):
        problems.append(f"{pr_yaml}: `filter.threshold` must be a number between 0 and 10, "
                        f"got {threshold!r}")
    for key, allowed in PROMPT_PLACEHOLDERS.items():
        problems += _placeholder_problems(_get(prompts, key), key, allowed, pr_yaml)
    # Optional `themes` section: how the filter names themes (trendsonar/themes.py)
    themes = prompts.get("themes")
    if themes is not None:
        if not isinstance(themes, dict):
            problems.append(f"{pr_yaml}: `themes` must be a mapping with `domain` and "
                            f"`too_broad`")
        else:
            for key in ("domain", "too_broad"):
                value = themes.get(key)
                if value is not None and (not isinstance(value, str) or not value.strip()):
                    problems.append(f"{pr_yaml}: `themes.{key}` must be a non-empty string, "
                                    f"got {value!r}")
    # Optional `summary.focus`: what the reader looks for, given to the article summariser
    # of trend_digest as a priority among details (nodes/trend_digest.py)
    summary = prompts.get("summary")
    if summary is not None:
        focus = summary.get("focus") if isinstance(summary, dict) else None
        if not isinstance(summary, dict) or not isinstance(focus, str) or not focus.strip():
            problems.append(f"{pr_yaml}: `summary` must be a mapping with a non-empty "
                            f"`focus` string")
    for legacy in ("email", "language"):
        if legacy in prompts:
            problems.append(f"{pr_yaml}: `{legacy}` now lives in profile.yaml")
    return problems


def _placeholder_problems(template, key: str, allowed: dict, where: Path) -> list[str]:
    """
    Problems a `template.format(**values)` would raise at run time. The unknown names are
    listed first for a readable message; then a trial format with values of the real types
    catches the rest (conversions, format specs, attribute access, nested fields).
    """
    if not isinstance(template, str):
        return []
    names = ", ".join("{" + a + "}" for a in sorted(allowed))
    hint = f"(allowed: {names}; literal braces are written {{{{ and }}}})"
    try:
        fields = {name for _, name, _, _ in string.Formatter().parse(template) if name is not None}
    except ValueError as e:
        return [f"{where}: `{key}` has a malformed brace ({e}) {hint}"]
    unknown = sorted(f for f in fields if f.split(".")[0].split("[")[0] not in allowed)
    if unknown:
        return [f"{where}: `{key}` uses unknown placeholder(s) "
                f"{', '.join('{' + u + '}' for u in unknown)} {hint}"]
    try:
        template.format(**allowed)
    except (KeyError, IndexError, ValueError, AttributeError, TypeError) as e:
        return [f"{where}: `{key}` cannot be formatted ({type(e).__name__}: {e}) {hint}"]
    return []


def feature_warnings(profile: dict) -> list[str]:
    """
    Declared features whose data file is missing. Not an error: the node itself reports
    the missing file at run time and the digest still goes out (see accounts.py) — but
    `--check` should say it before the run does.
    """
    folder = profile["paths"].profile_dir(profile["name"])
    return [f"{folder / FEATURES[f]}: missing, required by feature `{f}`"
            for f in profile["features"] if FEATURES.get(f) and not (folder / FEATURES[f]).is_file()] \
        + [f"{p} — families disabled until fixed" for p in profile.get("families_problems", [])] \
        + ([f"{folder / 'prompts.yaml'}: `summary.focus` is set but has no effect without the "
            "`trends` feature (it steers the trend digest's summaries)"]
           if (profile.get("prompts") or {}).get("summary") and "trends" not in profile["features"]
           else [])


def validate_families(families, where: Path) -> list[str]:
    """
    `families.yaml` (optional): `families: [{label, description}]`, labels unique. The list
    is the maintainer's — the filter model only classifies themes into it (themes.py).
    """
    if not isinstance(families, list) or not families:
        return [f"{where}: `families` must be a non-empty list of {{label, description}}"]
    problems, seen = [], set()
    for i, f in enumerate(families, 1):
        label = f.get("label") if isinstance(f, dict) else None
        if not isinstance(label, str) or not label.strip():
            problems.append(f"{where}: family #{i} needs a non-empty `label`")
            continue
        if label.strip().casefold() in seen:
            problems.append(f"{where}: family `{label}` is listed twice")
        seen.add(label.strip().casefold())
        description = f.get("description", "")
        if not isinstance(description, str):
            problems.append(f"{where}: family `{label}`: `description` must be a string")
    return problems


def list_profiles(paths: Paths) -> list[str]:
    if not paths.profiles_dir.is_dir():
        return []
    # Any of the three files makes a profile folder: a folder missing one of them must be
    # listed, so that validation reports the missing file instead of `--check` skipping it.
    return sorted(p.name for p in paths.profiles_dir.iterdir()
                  if p.is_dir() and any((p / f).is_file() for f in PROFILE_FILES))


def load_profile(profile_name: str, paths: Paths | None = None) -> dict:
    """
    Load and validate a profile. Raises ValueError for an unknown profile and ConfigError
    for a configuration that cannot run.
    """
    paths = paths or resolve()
    profile_dir = paths.profile_dir(profile_name)
    if not profile_dir.is_dir():
        available = ", ".join(list_profiles(paths)) or "none"
        raise ValueError(f"Unknown profile: '{profile_name}' (folder {profile_dir} not found; "
                         f"profiles found: {available}; configuration from {paths.origin})")

    problems: list[str] = []
    settings = _read_yaml(paths.settings_file, problems)
    # Validated whenever it was read, even empty: a truncated settings.yaml must be reported,
    # not crash later on a KeyError outside the nodes' safety net.
    settings_read = not problems
    profile_yaml = _read_yaml(profile_dir / "profile.yaml", problems)
    sources = _read_yaml(profile_dir / "sources.yaml", problems)
    prompts = _read_yaml(profile_dir / "prompts.yaml", problems)
    if settings_read:
        problems += validate_settings(settings, paths.settings_file)
    problems += validate_profile_files(profile_yaml, sources, prompts, profile_dir,
                                       _get(settings, "delivery.method"))
    # families.yaml is optional and does not change the digest by itself: an invalid file
    # disables the families with a warning (`check`, run log) instead of cancelling the run.
    families, families_problems = None, []
    families_file = profile_dir / "families.yaml"
    if families_file.is_file():
        families = _read_yaml(families_file, families_problems).get("families")
        families_problems += validate_families(families, families_file)
        if families_problems:
            families = None
    if problems:
        raise ConfigError(problems)

    return {
        "name": profile_name,
        "display_name": profile_yaml.get("display_name") or profile_name,
        # Digest language override; synthesize falls back to settings > digest.language.
        "language": profile_yaml.get("language"),
        "features": list(profile_yaml.get("features") or []),
        "email": profile_yaml.get("email") or {},
        "sources": sources["feeds"],
        # Complementary search queries (SearXNG), optional: only used if `search.enabled` is
        # true in settings.yaml. See src/trendsonar/nodes/search.py.
        "search_queries": sources.get("search_queries") or [],
        "prompts": prompts,
        # Optional theme families (families.yaml), None without the file
        "families": ([{"label": f["label"].strip(), "description": f.get("description", "")}
                      for f in families] if families else None),
        "families_problems": families_problems,
        "settings": settings,
        "paths": paths,
    }


def has_feature(profile: dict, feature: str) -> bool:
    return feature in (profile.get("features") or [])
