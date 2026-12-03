"""
Fixed-text catalogs in the user's language: the helpers shared by the configurator's
interview (trendsonar/configure.py) and the digest's chrome (trendsonar/chrome.py).

A catalog is a flat dict of messages, English being the reference. English and French are
built in; any other language is translated ONCE by the model and cached as JSON under
`<data>/i18n/`. A translation is accepted only if it keeps every key and every placeholder
and every message still formats (`valid_translation`): a broken message would crash the
code that formats it, an English one only reads oddly — so every failure falls back to
English, and it is the caller that decides how loudly to say so.

Placeholders are plain `{name}` fields, never with a format spec (`{x:.1f}`): numbers are
formatted by the code before they go in, so a model cannot mangle a spec and the check below
stays a simple name comparison.
"""

import hashlib
import json
import re
from pathlib import Path

from langchain_core.messages import HumanMessage

from trendsonar.llm import clean_json

# A placeholder in a message: "{score}", "{name}"
PLACEHOLDER = re.compile(r"\{(\w+)\}")


def formats(message: str, names: set) -> bool:
    """The message formats with its placeholders (a stray brace raises in str.format)."""
    # numbers, as the callers pass them; any exception (a "{n:s}" or "{n.x}" a model wrote)
    # is a message that cannot be used
    try:
        message.format(**{n: 1 for n in names})
        message.format(**{n: "x" for n in names})
        return True
    except Exception:
        return False


def valid_translation(reference: dict, translated) -> bool:
    """
    Same keys, non-empty strings, the same placeholders in every message, and every message
    formats: "Precision: {score}/10 }" keeps its placeholder but crashes str.format
    (independent review, 2026-12-03).
    """
    if not isinstance(translated, dict) or set(translated) != set(reference):
        return False
    for k, v in reference.items():
        t = translated[k]
        names = set(PLACEHOLDER.findall(v))
        if not (isinstance(t, str) and t.strip() and set(PLACEHOLDER.findall(t)) == names
                and formats(t, names)):
            return False
    return True


def cache_name(code: str, prefix: str) -> str:
    """
    A cache file name per catalog and language; a hash keeps non-ASCII names apart
    (Русский, Ελληνικά). `prefix` names the catalog ("configure", "chrome").
    """
    ascii_part = re.sub(r"[^a-z0-9]+", "-", code.lower()).strip("-")
    digest = hashlib.sha1(code.lower().encode("utf-8")).hexdigest()[:8]
    return f"{prefix}-{ascii_part or 'lang'}-{digest}.json"


def load_cached(cache_file: Path | None, reference: dict) -> dict | None:
    """The cached translation if it exists and is still valid against `reference`."""
    if not cache_file or not cache_file.is_file():
        return None
    try:
        cached = json.loads(cache_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    # A catalog that gained a key since the translation was cached no longer validates: it
    # is translated again rather than half-used
    try:
        return cached if valid_translation(reference, cached) else None
    except Exception:
        return None


def save_cache(cache_file: Path | None, catalog: dict) -> None:
    """Writes the cache, best effort: a cache that cannot be written only costs a call."""
    if not cache_file:
        return
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(catalog, ensure_ascii=False, indent=1),
                              encoding="utf-8")
    except OSError:
        pass


def translate(reference: dict, language: str, llm, prompt_template: str) -> dict:
    """
    One model call that translates `reference` into `language` (a name: "German").
    `prompt_template` has `{language}` and `{messages}` fields. Raises on any failure
    (call, JSON, invalid translation): the caller falls back to English.

    The prompt goes as a message LIST: ClaudeCodeChat joins its messages and would split a
    bare string into characters (independent review, 2026-12-03).
    """
    prompt = prompt_template.format(
        language=language, messages=json.dumps(reference, ensure_ascii=False, indent=1))
    answer = llm.invoke([HumanMessage(content=prompt)]).content
    translated = json.loads(clean_json(answer))
    if not valid_translation(reference, translated):
        raise ValueError("the translation lost a key or a placeholder")
    return translated
