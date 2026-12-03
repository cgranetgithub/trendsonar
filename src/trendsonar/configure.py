"""
`trendsonar configure` — an interview that builds a profile's reader brief (`reader.yaml`).

Why (2026-12-03). The digest is only as good as the description of its reader: the filter
sorts for exactly what the brief describes, the summariser keeps what the brief says the
reader looks for, the writer ends each trend on the brief's implication. A vague brief
("AI news") gives a vague digest, and nothing in a hand-written YAML file tells its author
that it is vague. So the tool asks, and challenges the answers until the brief is precise.

How the interview works:

1. The digest language is asked first: everything shown to the user from then on is in
   that language (built-in catalogs for English and French, any other language translated
   once by the model and cached, see `catalog`).
2. The user says what interests them. Each round, ONE model call (`assess`) turns the
   conversation into a draft brief and judges it on a fixed grid of six dimensions
   (`DIMENSIONS`), each scored 0-10 against an anchored rubric. The model only judges each
   dimension; the CODE combines them into the precision shown to the user
   (`precision`) and picks what to ask next — the weakest dimension (`next_dimension`).
   A model asked for an overall grade drifts; six anchored judgments summed by code are
   stable and explainable ("precision 5/10 — what is noise for you is not said yet").
3. The same call says whether the subject is too narrow to ever show a trend (a trend
   needs several independent sources converging over weeks): if so, the next question is
   about widening it, whatever the scores.
4. The interview ends when the brief is precise enough (`is_ready`), or when the user
   stops — saving a brief under the bar needs a confirmation. The draft is shown, the user
   accepts it or says what to change, and `reader.yaml` (plus `profile.yaml` for a new
   profile) is written. A brief that does not validate is never written.

The draft holds only what the user said or confirmed: the model reformulates, it does not
invent the reader's interests. Its questions offer concrete options from the domain ("fund
raisings? new device approvals?") because a precise answer is easier to give to a precise
question — the options are suggestions, the answer is the user's.

Everything here is testable without a model or a terminal: the model and the console are
injected (`Interview(llm, io, ...)`), and the scoring, language and catalog helpers are
pure functions.
"""

import hashlib
import json
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from langchain_core.messages import HumanMessage

from trendsonar.llm import apply_llm_override, chat_model, clean_json
from trendsonar.paths import Paths
from trendsonar.reader import FIELDS, READER_FILE, validate_reader

# ═══════════════════════════════════════════════════════════════════════════════
# The precision grid
# ═══════════════════════════════════════════════════════════════════════════════

# dimension -> (weight, what a precise answer says). The weights favour what decides the
# filter most: what counts as a signal, and who the reader is. The descriptions go into the
# assessment prompt verbatim.
DIMENSIONS = {
    "reader": (1.5, "who reads the digest, and what they DECIDE with it (invest, build, buy, "
                    "advise, write…)"),
    "scope": (1.5, "where the subject starts and stops: what is in, what is out, at what level "
                   "(a sector, a technology, a market, a region)"),
    "signals": (2.0, "the concrete kinds of developments that matter (results, approvals, "
                     "releases, deals, measurements…), not just topics"),
    "noise": (1.0, "what the reader does NOT want even when it is on topic"),
    "focus": (1.0, "what the reader looks for inside an article: which figures, names, "
                   "conditions, stages"),
    "implication": (1.0, "the concrete question every trend must answer for this reader"),
}

READY_PRECISION = 7.0   # weighted mean of the dimensions needed to finish without asking
READY_FLOOR = 5         # and no dimension under this
MAX_ROUNDS = 12         # questions before the tool proposes to stop anyway


def ask_model(llm, prompt: str) -> str:
    """
    One model call, the text of the answer. The prompt goes as a message LIST, like every
    call site of the pipeline: ChatOllama accepts a bare string, but ClaudeCodeChat joins
    its messages and would split a string into characters (independent review,
    2026-12-03 — `--llm claude:haiku` sent "H\n\ni\n\n…").
    """
    return llm.invoke([HumanMessage(content=prompt)]).content


def is_yes(answer: str, msgs: dict) -> bool:
    """
    The answer means yes: a prefix of the catalog's "yes" or the reverse ("j" and "ja",
    "o" and "oui"), or the English y/yes, which every user may type.
    """
    a = (answer or "").strip().lower()
    y = str(msgs.get("yes") or "y").strip().lower()
    return bool(a) and (y.startswith(a) or a.startswith(y) or a in ("y", "yes"))


def precision(scores: dict) -> float:
    """
    Weighted mean of the dimension scores (0-10), one decimal. A missing or unreadable
    score counts as 0: a dimension the model did not judge is not precise.
    """
    total = sum(w for w, _ in DIMENSIONS.values())
    got = sum(w * _score(scores, d) for d, (w, _) in DIMENSIONS.items())
    return round(got / total, 1)


def _score(scores: dict, dim: str) -> int:
    """The 0-10 integer score of one dimension, whatever shape the model gave it."""
    value = scores.get(dim)
    if isinstance(value, dict):
        value = value.get("score")
    try:
        return max(0, min(10, int(round(float(value)))))
    except (TypeError, ValueError):
        return 0


def next_dimension(scores: dict) -> str:
    """
    The dimension to ask about: the largest WEIGHTED gap to 10, then the heaviest one. With
    a plain lowest score, a first vague answer ("I want to follow AI": everything at 0-2)
    was answered by a question about exclusions (measured 2026-12-03); weighting asks first
    about what counts as a signal, which decides the filter most.
    """
    return max(DIMENSIONS, key=lambda d: ((10 - _score(scores, d)) * DIMENSIONS[d][0],
                                          DIMENSIONS[d][0]))


def is_ready(scores: dict, too_narrow: bool) -> bool:
    """Precise enough to save without asking: high mean, no weak dimension, not too narrow."""
    return (not too_narrow and precision(scores) >= READY_PRECISION
            and all(_score(scores, d) >= READY_FLOOR for d in DIMENSIONS))


# ═══════════════════════════════════════════════════════════════════════════════
# Language and the text shown to the user
# ═══════════════════════════════════════════════════════════════════════════════

# What the user may type for a language, mapped to the code written in profile.yaml.
# Anything else is kept as typed: the digest passes it to the model as a language name
# (`digest_language`), so "Catalan" works without a table entry.
LANGUAGE_ALIASES = {
    "en": "en", "english": "en", "anglais": "en",
    "fr": "fr", "french": "fr", "français": "fr", "francais": "fr",
    "de": "de", "german": "de", "deutsch": "de", "allemand": "de",
    "es": "es", "spanish": "es", "español": "es", "espagnol": "es",
    "it": "it", "italian": "it", "italiano": "it", "italien": "it",
    "pt": "pt", "portuguese": "pt", "português": "pt", "portugais": "pt",
    "nl": "nl", "dutch": "nl", "nederlands": "nl", "néerlandais": "nl",
}
LANGUAGE_NAMES = {"en": "English", "fr": "French", "de": "German", "es": "Spanish",
                  "it": "Italian", "pt": "Portuguese", "nl": "Dutch"}


def parse_language(answer: str, default: str) -> str:
    """The language code (or name, for a language without a code here) the user chose."""
    answer = (answer or "").strip()
    if not answer:
        return default
    return LANGUAGE_ALIASES.get(answer.lower(), answer)


def language_name(code: str) -> str:
    return LANGUAGE_NAMES.get(code.lower(), code)


# The fixed text of the interview. English is the reference; French is built in because it
# is the maintainer's language; any other language is translated by the model (`catalog`).
# Placeholders in braces must survive the translation — `_valid_translation` checks it.
MESSAGES_EN = {
    "intro": "Let's describe what you want to follow. I will ask questions until the "
             "description is precise enough to give you a useful digest. Press Enter on an "
             "empty line to stop at any time.",
    "ask_subject": "What subject do you want to follow, and what do you do with what you "
                   "learn (invest, build, advise, buy, write…)?",
    "existing": "Starting from the existing description of profile {name}.",
    "thinking": "…",
    "precision": "Precision: {score}/10",
    "dim_reader": "who you are and what you decide",
    "dim_scope": "where the subject starts and stops",
    "dim_signals": "what counts as news for you",
    "dim_noise": "what you do not want",
    "dim_focus": "what you look for in an article",
    "dim_implication": "the question a trend must answer",
    "q_reader": "Who are you, and what do you decide with what you learn here?",
    "q_scope": "Where does the subject stop? What is in, what is out?",
    "q_signals": "Which kinds of news count for you: results, approvals, product releases, "
                 "deals, measurements, something else?",
    "q_noise": "What do you NOT want to read about, even when it is on topic?",
    "q_focus": "In an article, what do you look for first: which figures, names, stages, "
               "conditions?",
    "q_implication": "What question should every trend answer for you?",
    "too_narrow": "This subject may be too narrow to ever show a trend: {why}",
    "ready": "The description is precise enough. Enter to finish, or add anything you "
             "want to refine.",
    "stop_early": "The precision is only {score}/10: the digest will be vaguer. Save anyway? "
                  "(y/N)",
    "yes": "y",
    "max_rounds": "We have been through many questions. Let's look at the result.",
    "draft": "Here is the description I will save:",
    "accept": "Enter to save it, or tell me what to change.",
    "missing": "Still missing before I can save: {fields}.",
    "profile_name": "Name of the profile folder [{default}]:",
    "profile_exists": "Profile {name} already has a description: it will be replaced (the "
                      "old one is kept as reader.yaml.bak). Continue? (y/N)",
    "recipient": "Email address the digest is sent to:",
    "saved": "Saved: {path}",
    "sources_intro": "Now the sources: I propose outlets, check that each one has a working "
                     "feed, and show you its latest titles. You keep or drop each one.",
    "sources_searching": "Looking for sources…",
    "sources_checked": "{ok} sources with a working feed out of {total} proposed.",
    "sources_accept": "Keep this source? [Y/n]",
    "sources_doubtful": "The model doubts that these feeds cover your subject. Keep one only if "
                        "you know it does.",
    "sources_accept_doubtful": "Keep it anyway? [y/N]",
    "sources_more": "More proposals? (y/N)",
    "sources_own": "A site you already read? Paste its address (Enter to finish).",
    "sources_failed": "No usable feed found at {url} ({error}).",
    "sources_none": "No source kept: sources.yaml was not written.",
    "sources_few": "Only {count} sources: a trend needs at least {min} independent sources, "
                   "add more (`trendsonar configure --profile <name> --sources`).",
    "sources_add": "Add sources to this profile? (y/N)",
    "sources_unreadable": "{path} cannot be read ({error}). Fix it by hand; nothing was "
                          "changed.",
    "sources_queries": "Search queries written (used when search is on): {queries}",
    "validate_offer": "Check the description on real articles of these sources now? It "
                      "takes a few minutes. [Y/n]",
    "validate_intro": "I fetch the latest articles of your sources, read them in full and "
                      "score them with the filter, as a weekly run would. Nothing is "
                      "recorded.",
    "validate_feeds_failed": "Unreachable feeds: {names}.",
    "validate_read": "{read} articles read in full out of {total}.",
    "validate_too_few": "Too few articles read in full to judge the filter; try again once "
                        "the sources have published more.",
    "validate_unscored": "{count} articles got no usable score from the model.",
    "validate_no_scores": "Too few articles were scored to judge the filter: the description "
                          "was not checked.",
    "validate_scoring": "Scoring {count} articles…",
    "validate_kept": "The filter would KEEP {count} of {total} (score ≥ {threshold}). A "
                     "sample:",
    "validate_unwanted": "Numbers of the ones you would NOT want (Enter: all fine):",
    "validate_low": "Few articles pass: most of what these sources publish is outside your "
                    "subject. That costs nothing in the digest, but more specific sources "
                    "would give the trends more material.",
    "validate_rejected": "It would REJECT these (score < {threshold}):",
    "validate_wanted": "Numbers of the ones you WOULD want (Enter: none):",
    "validate_agree": "The filter decides as you would: the description holds.",
    "validate_why": "In one sentence, what makes it wrong for you? (Enter to skip)",
    "validate_recheck": "The disputed articles, scored again with the new description:",
    "validate_result": "{right} of {total} now decided as you wanted.",
    "validate_no_feeds": "This profile has no feed yet: add sources first (--sources).",
    "next_sources": "Next step: the sources. Add the RSS feeds of this watch to {path} "
                    "(see docs/writing-a-profile.md), then run `trendsonar check --profile "
                    "{name}`.",
    "next_check": "Then run `trendsonar check --profile {name}`, and a first digest with "
                  "`trendsonar run --profile {name}`.",
    "cancelled": "Nothing was saved.",
    "model_error": "The model did not answer usably ({error}). Let's try again.",
    "model_gave_up": "The model is not answering any more: here is the last description, "
                     "built from your answers so far.",
}

MESSAGES_FR = {
    "intro": "Décrivons ce que tu veux suivre. Je vais te poser des questions jusqu'à ce que "
             "la description soit assez précise pour te donner un digest utile. Une ligne "
             "vide (Entrée) arrête à tout moment.",
    "ask_subject": "Quel sujet veux-tu suivre, et que fais-tu de ce que tu apprends "
                   "(investir, construire, conseiller, acheter, écrire…) ?",
    "existing": "Je pars de la description existante du profil {name}.",
    "thinking": "…",
    "precision": "Précision : {score}/10",
    "dim_reader": "qui tu es et ce que tu décides",
    "dim_scope": "où le sujet commence et s'arrête",
    "dim_signals": "ce qui compte comme nouvelle pour toi",
    "dim_noise": "ce que tu ne veux pas",
    "dim_focus": "ce que tu cherches dans un article",
    "dim_implication": "la question à laquelle une tendance doit répondre",
    "q_reader": "Qui es-tu, et que décides-tu avec ce que tu apprends ici ?",
    "q_scope": "Où s'arrête le sujet ? Qu'est-ce qui est dedans, qu'est-ce qui est dehors ?",
    "q_signals": "Quels types de nouvelles comptent pour toi : résultats, autorisations, "
                 "sorties de produits, opérations, mesures, autre chose ?",
    "q_noise": "De quoi ne veux-tu PAS entendre parler, même quand c'est dans le sujet ?",
    "q_focus": "Dans un article, que cherches-tu d'abord : quels chiffres, noms, étapes, "
               "conditions ?",
    "q_implication": "À quelle question chaque tendance doit-elle répondre pour toi ?",
    "too_narrow": "Ce sujet est peut-être trop étroit pour faire apparaître une tendance : "
                  "{why}",
    "ready": "La description est assez précise. Entrée pour terminer, ou ajoute ce que tu "
             "veux préciser.",
    "stop_early": "La précision n'est que de {score}/10 : le digest sera plus vague. "
                  "Enregistrer quand même ? (o/N)",
    "yes": "o",
    "max_rounds": "On a fait beaucoup de questions. Regardons le résultat.",
    "draft": "Voici la description que je vais enregistrer :",
    "accept": "Entrée pour l'enregistrer, ou dis-moi ce qu'il faut changer.",
    "missing": "Il manque encore, avant de pouvoir enregistrer : {fields}.",
    "profile_name": "Nom du dossier du profil [{default}] :",
    "profile_exists": "Le profil {name} a déjà une description : elle sera remplacée "
                      "(l'ancienne est gardée dans reader.yaml.bak). Continuer ? (o/N)",
    "recipient": "Adresse email à laquelle envoyer le digest :",
    "saved": "Enregistré : {path}",
    "sources_intro": "Passons aux sources : je te propose des médias, je vérifie que chacun "
                     "a un flux qui marche et je te montre ses derniers titres. Tu gardes ou "
                     "tu écartes chacun.",
    "sources_searching": "Je cherche des sources…",
    "sources_checked": "{ok} sources avec un flux qui marche sur {total} proposées.",
    "sources_accept": "Garder cette source ? [O/n]",
    "sources_doubtful": "Le modèle doute que ces flux couvrent ton sujet. N'en garde un que si "
                        "tu sais qu'il le couvre.",
    "sources_accept_doubtful": "La garder quand même ? [o/N]",
    "sources_more": "D'autres propositions ? (o/N)",
    "sources_own": "Un site que tu lis déjà ? Colle son adresse (Entrée pour finir).",
    "sources_failed": "Pas de flux utilisable trouvé à {url} ({error}).",
    "sources_none": "Aucune source gardée : sources.yaml n'a pas été écrit.",
    "sources_few": "Seulement {count} sources : une tendance demande au moins {min} sources "
                   "indépendantes, ajoutes-en (`trendsonar configure --profile <nom> "
                   "--sources`).",
    "sources_add": "Ajouter des sources à ce profil ? (o/N)",
    "sources_unreadable": "{path} est illisible ({error}). Corrige-le à la main ; rien n'a "
                          "été modifié.",
    "sources_queries": "Requêtes de recherche écrites (utilisées si la recherche est "
                       "active) : {queries}",
    "validate_offer": "Vérifier la description sur de vrais articles de ces sources "
                      "maintenant ? Ça prend quelques minutes. [O/n]",
    "validate_intro": "Je récupère les derniers articles de tes sources, je les lis en entier "
                      "et je les note avec le filtre, comme le ferait une exécution "
                      "hebdomadaire. Rien n'est enregistré.",
    "validate_feeds_failed": "Flux injoignables : {names}.",
    "validate_read": "{read} articles lus en entier sur {total}.",
    "validate_too_few": "Trop peu d'articles lus en entier pour juger le filtre ; réessaie "
                        "quand les sources auront publié davantage.",
    "validate_unscored": "{count} articles n'ont pas reçu de note exploitable du modèle.",
    "validate_no_scores": "Trop peu d'articles notés pour juger le filtre : la description "
                          "n'a pas été vérifiée.",
    "validate_scoring": "Notation de {count} articles…",
    "validate_kept": "Le filtre GARDERAIT {count} articles sur {total} (note ≥ {threshold}). "
                     "Un échantillon :",
    "validate_unwanted": "Numéros de ceux que tu ne voudrais PAS (Entrée : tout va bien) :",
    "validate_low": "Peu d'articles passent : l'essentiel de ce que publient ces sources est "
                    "hors de ton sujet. Le digest n'en souffre pas, mais des sources plus "
                    "spécialisées donneraient plus de matière aux tendances.",
    "validate_rejected": "Il ÉCARTERAIT ceux-ci (note < {threshold}) :",
    "validate_wanted": "Numéros de ceux que tu VOUDRAIS (Entrée : aucun) :",
    "validate_agree": "Le filtre décide comme toi : la description tient.",
    "validate_why": "En une phrase, qu'est-ce qui ne va pas pour toi ? (Entrée pour passer)",
    "validate_recheck": "Les articles contestés, notés à nouveau avec la nouvelle description :",
    "validate_result": "{right} sur {total} désormais décidés comme tu le voulais.",
    "validate_no_feeds": "Ce profil n'a pas encore de flux : ajoute d'abord des sources "
                         "(--sources).",
    "next_sources": "Étape suivante : les sources. Ajoute les flux RSS de cette veille dans "
                    "{path} (voir docs/writing-a-profile.md), puis lance `trendsonar check "
                    "--profile {name}`.",
    "next_check": "Ensuite, lance `trendsonar check --profile {name}`, puis un premier digest "
                  "avec `trendsonar run --profile {name}`.",
    "cancelled": "Rien n'a été enregistré.",
    "model_error": "Le modèle n'a pas répondu de façon exploitable ({error}). On réessaie.",
    "model_gave_up": "Le modèle ne répond plus : voici la dernière description, construite à "
                     "partir de tes réponses jusqu'ici.",
}

BUILTIN_MESSAGES = {"en": MESSAGES_EN, "fr": MESSAGES_FR}

TRANSLATE_PROMPT = """Translate the values of this JSON object into {language}. They are the
fixed messages of a command-line interview tool, addressed to its user informally. Keep every
key unchanged, keep every placeholder in braces (like {{score}} or {{name}}) exactly as it is,
keep commands and file names in backticks unchanged. For the key "yes", give the one-letter
answer meaning "yes" in {language}. Return the JSON object only.

{messages}"""

_PLACEHOLDER = re.compile(r"\{(\w+)\}")


def _formats(message: str, names: set) -> bool:
    """The message formats with its placeholders (a stray brace raises in str.format)."""
    try:
        message.format(**{n: "x" for n in names})
        return True
    except (ValueError, KeyError, IndexError):
        return False


def _valid_translation(reference: dict, translated) -> bool:
    """
    Same keys, non-empty strings, the same placeholders in every message, and every message
    formats: "Precision: {score}/10 }" keeps its placeholder but crashes str.format
    (independent review, 2026-12-03).
    """
    if not isinstance(translated, dict) or set(translated) != set(reference):
        return False
    for k, v in reference.items():
        t = translated[k]
        names = set(_PLACEHOLDER.findall(v))
        if not (isinstance(t, str) and t.strip() and set(_PLACEHOLDER.findall(t)) == names
                and _formats(t, names)):
            return False
    return True


def _cache_name(code: str) -> str:
    """A cache file name per language; a hash keeps non-ASCII names apart (Русский, Ελληνικά)."""
    ascii_part = re.sub(r"[^a-z0-9]+", "-", code.lower()).strip("-")
    digest = hashlib.sha1(code.lower().encode("utf-8")).hexdigest()[:8]
    return f"configure-{ascii_part or 'lang'}-{digest}.json"


def catalog(code: str, llm=None, cache_dir: Path | None = None) -> dict:
    """
    The interview's fixed text in the chosen language. English and French are built in;
    another language is translated once by the model and cached in `cache_dir`. A
    translation that loses a key or a placeholder is refused and English is used: a broken
    message would crash the interview, an English one only reads oddly.
    """
    if code in BUILTIN_MESSAGES:
        return BUILTIN_MESSAGES[code]
    cache = cache_dir / _cache_name(code) if cache_dir else None
    if cache and cache.is_file():
        try:
            cached = json.loads(cache.read_text(encoding="utf-8"))
            if _valid_translation(MESSAGES_EN, cached):
                return cached
        except (OSError, json.JSONDecodeError):
            pass
    if llm is None:
        return MESSAGES_EN
    try:
        prompt = TRANSLATE_PROMPT.format(language=language_name(code),
                                         messages=json.dumps(MESSAGES_EN, ensure_ascii=False,
                                                             indent=1))
        translated = json.loads(clean_json(ask_model(llm, prompt)))
    except Exception:
        return MESSAGES_EN
    if not _valid_translation(MESSAGES_EN, translated):
        return MESSAGES_EN
    if cache:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(translated, ensure_ascii=False, indent=1),
                             encoding="utf-8")
        except OSError:
            pass   # a cache that cannot be written only costs a translation next time
    return translated


# ═══════════════════════════════════════════════════════════════════════════════
# The assessment call
# ═══════════════════════════════════════════════════════════════════════════════

ASSESS_PROMPT = """You help someone describe the reader of a trend digest. The digest is
written every week from RSS feeds: a filter scores each article for this reader, the
underlying trends (subjects that several INDEPENDENT sources come back to over weeks) are
counted, and a short letter explains them. It is not a news feed: a single event is never a
trend.

From the conversation below, do three things.

1. Write the reader brief, in {language}, using ONLY what the person said or explicitly
   accepted. Reformulate clearly, but do not invent interests, examples or exclusions they
   did not give: a field they have not addressed stays empty ("" or []). Keep their own
   role and words ("an energy engineer in a food-processing SME", not "a technical
   manager"): the filter will sort articles for exactly this person. Fields:
   - "reader" (string): who reads and what they decide with the digest, one sentence
   - "domain" (string): what the watch is about, one line
   - "too_broad" (string): themes so broad they would be the whole watch, e.g. "digital
     health in general" — never an exclusion (exclusions go in "noise")
   - "signals" (list of strings): the concrete kinds of developments that count for them
   - "also_relevant" (list of strings): relevant but secondary material
   - "noise" (list of strings): what they do not want even on topic
   - "focus" (string): what they look for inside an article (figures, names, stages,
     conditions), one sentence
   - "implication" (string): the question every trend must answer for them, as a question
   - "title" (string): a short display name for this watch (2-4 words)
   - "slug" (string): a folder name for it, lowercase ascii with hyphens

2. Score how precise the brief is on each dimension, 0-10:
{dimensions}
   Rubric, the same for every dimension:
   0-2 not addressed; 3-4 addressed in generic words that would fit any reader ("AI news",
   "important things"); 5-6 specific to this reader but without concrete examples or
   boundaries; 7-8 specific, with concrete examples; 9-10 specific, with examples AND clear
   boundaries (what is in and what is out). Judge only what the person said, not what you
   wrote for them. Be demanding: a list of topics is not a list of signals (a signal is a
   kind of EVENT: a result, an approval, a price change, a deployment…), two exclusions
   are not clear boundaries, and an implication the person never stated scores at most 4.
   A first answer, however good, rarely deserves more than 6 on every dimension.

3. Judge whether the subject is too narrow to ever show a trend: would at least ten
   distinct outlets (press, specialised sites, blogs, institutions) publish on it in a
   typical month? Too narrow means a single company, a single product, a single person,
   or a niche almost nobody writes about.

Then, for every dimension scored under 7, write ONE question in {language} that would make
it precise. Address the person informally ("tu" in French). A good question is short,
offers 3 to 5 concrete options taken from their domain (for a medical-devices investor:
"fund raisings? regulatory approvals? clinical trial results? hospital deployments?"), and
leaves room for another answer. Never ask about something they already answered. If the
subject is too narrow, also write a question proposing how to widen it.

Reply with a JSON object:
{{"brief": {{...the fields above...}},
 "scores": {{"reader": {{"score": 0, "why": "..."}}, ...one entry per dimension...}},
 "too_narrow": {{"verdict": false, "why": "..."}},
 "questions": {{"<dimension>": "...", ...}},
 "widen_question": "..."}}
The "why" texts are in {language}, one short sentence each.

CONVERSATION
{conversation}"""


def dimensions_text() -> str:
    return "\n".join(f"   - \"{d}\": {what}" for d, (_, what) in DIMENSIONS.items())


def conversation_text(turns: list[tuple[str, str]]) -> str:
    """The interview so far, as the assessment prompt shows it."""
    return "\n\n".join(f"Q: {q}\nA: {a}" for q, a in turns)


def parse_assessment(text: str) -> dict:
    """
    The model's JSON answer, normalised: every key present with the right type, so the rest
    of the interview never has to guard against a missing field. Raises ValueError when the
    answer is not a JSON object at all.
    """
    data = json.loads(clean_json(text))
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    brief = data.get("brief") if isinstance(data.get("brief"), dict) else {}
    narrow = data.get("too_narrow")
    if not isinstance(narrow, dict):          # a bare true/false instead of the object
        narrow = {"verdict": narrow}
    questions = data.get("questions") if isinstance(data.get("questions"), dict) else {}
    scores = data.get("scores") if isinstance(data.get("scores"), dict) else {}
    return {
        "brief": brief,
        "scores": {d: {"score": _score(scores, d),
                       "why": str((scores.get(d) or {}).get("why", "")
                                  if isinstance(scores.get(d), dict) else "")}
                   for d in DIMENSIONS},
        "too_narrow": _true(narrow.get("verdict")),
        "narrow_why": str(narrow.get("why") or ""),
        "questions": {d: str(q) for d, q in questions.items() if isinstance(q, str) and q.strip()},
        "widen_question": str(data.get("widen_question") or ""),
    }


def _true(value) -> bool:
    """A JSON boolean, or its string spelling: bool("false") is True in Python."""
    if isinstance(value, str):
        return value.strip().lower() in ("true", "yes", "1")
    return value is True


# Brief keys the interview never asks about: kept from an existing brief when it is refined,
# or a hand-written threshold, sections and audit context would vanish (review, 2026-12-03)
CARRIED_KEYS = ("threshold", "angles", "coverage", "tone")


def ordered_brief(brief: dict) -> dict:
    """The brief with its keys in FIELDS order, as reader.yaml is written."""
    return {k: brief[k] for k in FIELDS if k in brief}


def brief_of(draft: dict) -> dict:
    """The reader.yaml part of an accepted draft (without the `title` and `slug` helpers)."""
    return ordered_brief({k: v for k, v in draft.items() if k in FIELDS})


def clean_brief(draft: dict) -> dict:
    """
    The draft reduced to the keys reader.yaml accepts, empty values dropped, lists of
    non-empty strings. `title` and `slug` are interview helpers, not brief keys.
    """
    brief = {}
    for key, (kind, _, _) in FIELDS.items():
        value = draft.get(key)
        # a model asked for a sentence sometimes gives a list of its parts (measured on
        # qwen3.8:27b, 2026-12-03: `focus` and `too_broad` as lists): join them
        if kind == "text" and isinstance(value, list):
            value = "; ".join(str(v).strip() for v in value if str(v).strip())
        if kind == "text" and isinstance(value, str) and value.strip():
            brief[key] = value.strip()
        elif kind == "list" and isinstance(value, list):
            items = [str(v).strip() for v in value if isinstance(v, str) and v.strip()]
            if items:
                brief[key] = items
    return brief


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", (text or "").lower()).strip("-")
    return slug[:40].strip("-") or "my-watch"


def render_brief(brief: dict) -> str:
    """The brief as the user reads it before saving: the YAML that will be written."""
    return yaml.safe_dump(brief, allow_unicode=True, sort_keys=False, width=90).rstrip()


# ═══════════════════════════════════════════════════════════════════════════════
# The interview
# ═══════════════════════════════════════════════════════════════════════════════

class ConsoleIO:
    """
    Terminal input/output. End of input (Ctrl-D) raises EOFError, which cancels the
    interview: read as an empty answer it would loop on "save anyway? (y/N)" forever.
    """

    def say(self, text: str = "") -> None:
        print(text)

    def ask(self, prompt: str) -> str:
        return input(f"{prompt}\n> ").strip()


@dataclass
class Interview:
    """
    One interview. `llm` answers `.invoke(prompt)` with a message whose `.content` is text
    (the pipeline's chat models do); `io` has `say(text)` and `ask(prompt) -> str`.
    """
    llm: object
    io: object
    language: str                     # code (or name) chosen by the user
    msgs: dict
    turns: list = field(default_factory=list)      # (question, answer) pairs
    last: dict = field(default_factory=dict)       # last parsed assessment
    carry: dict = field(default_factory=dict)      # CARRIED_KEYS of a refined brief

    # ── model ─────────────────────────────────────────────────────────────────

    def assess(self) -> dict:
        """One assessment of the conversation so far; one retry on an unusable answer."""
        prompt = ASSESS_PROMPT.format(language=language_name(self.language),
                                      dimensions=dimensions_text(),
                                      conversation=conversation_text(self.turns))
        error = None
        for _ in range(2):
            try:
                self.last = parse_assessment(ask_model(self.llm, prompt))
                return self.last
            except Exception as e:   # unusable JSON, a model error: say it, try once more
                error = e
                self.io.say(self.msgs["model_error"].format(error=str(e)[:120]))
        raise RuntimeError(f"no usable assessment after two attempts: {error}")

    def try_assess(self) -> bool:
        """
        assess(), but a model that gives up after answers were given does not lose them:
        False means the previous draft stands (and is still shown for review). Without
        any previous draft, the failure propagates.
        """
        try:
            self.assess()
            return True
        except RuntimeError:
            if not self.last:
                raise
            self.io.say(self.msgs["model_gave_up"])
            return False

    # ── display ───────────────────────────────────────────────────────────────

    def show_precision(self, result: dict) -> None:
        """The precision summed by code, then one line per dimension, weakest first."""
        scores = result["scores"]
        self.io.say("")
        self.io.say(self.msgs["precision"].format(score=round(precision(scores))))
        for dim in sorted(DIMENSIONS, key=lambda d: _score(scores, d)):
            s = _score(scores, dim)
            bar = "█" * s + "·" * (10 - s)
            self.io.say(f"  {bar} {s:>2}  {self.msgs['dim_' + dim]}")
        if result["too_narrow"]:
            self.io.say(self.msgs["too_narrow"].format(why=result["narrow_why"]))

    def next_question(self, result: dict, dim: str | None = None) -> str:
        """
        The question to ask: about `dim` when given (a field the brief still lacks),
        otherwise widening a too-narrow subject first, then the weakest dimension. The
        model's own question is preferred (it offers options from the user's domain); the
        catalog's generic question stands in when it wrote none.
        """
        if dim is None:
            if result["too_narrow"] and result["widen_question"]:
                return result["widen_question"]
            dim = next_dimension(result["scores"])
        return result["questions"].get(dim) or self.msgs["q_" + dim]

    # ── flow ──────────────────────────────────────────────────────────────────

    def run(self, existing: dict | None = None, profile_name: str = "",
            extra_turns: list | None = None) -> dict | None:
        """
        Runs the interview; returns the draft (brief keys plus `title` and `slug`) the user
        accepted, or None when they cancelled. `extra_turns` (question, answer) are added
        after the existing brief — the validation step's disagreements on real articles.
        """
        if not extra_turns:
            self.io.say(self.msgs["intro"])
        if existing:
            self.carry = {k: existing[k] for k in CARRIED_KEYS if k in existing}
            self.io.say(self.msgs["existing"].format(name=profile_name))
            self.turns.append(("Current description of this reader (YAML)",
                               render_brief(existing)))
            self.turns += list(extra_turns or [])
        else:
            answer = self.io.ask(self.msgs["ask_subject"])
            if not answer:
                self.io.say(self.msgs["cancelled"])
                return None
            self.turns.append((self.msgs["ask_subject"], answer))

        rounds = 0
        while True:
            self.io.say(self.msgs["thinking"])
            if not self.try_assess():
                break              # the model gave up: review the last draft
            result = self.last
            self.show_precision(result)
            if is_ready(result["scores"], result["too_narrow"]):
                answer = self.io.ask(self.msgs["ready"])
                if not answer:
                    break
                self.turns.append((self.msgs["ready"], answer))
                continue
            if rounds >= MAX_ROUNDS:
                self.io.say(self.msgs["max_rounds"])
                break
            question = self.next_question(result)
            answer = self.ask_or_stop(question, result)
            if answer is None:
                break
            self.turns.append((question, answer))
            rounds += 1
        return self.review()

    def ask_or_stop(self, question: str, result: dict) -> str | None:
        """
        Asks `question`. An empty answer means "stop": under the precision bar it needs a
        confirmation, and a "no" asks the same question again (no new model call).
        Returns the answer, or None to stop.
        """
        while True:
            answer = self.io.ask(question)
            if answer:
                return answer
            score = round(precision(result["scores"]))
            confirm = self.io.ask(self.msgs["stop_early"].format(score=score))
            if is_yes(confirm, self.msgs):
                return None

    def review(self) -> dict | None:
        """Shows the draft until the user accepts it; asks for what a valid brief lacks."""
        while True:
            draft = self.last.get("brief") or {}
            brief = ordered_brief({**self.carry, **clean_brief(draft)})
            problems = validate_reader(brief, Path(READER_FILE))
            if problems:
                missing = [k for k, (_, required, _) in FIELDS.items()
                           if required and k not in brief]
                names = ", ".join(self.msgs.get("dim_" + _DIM_OF.get(k, k), k)
                                  for k in missing) or "; ".join(problems)
                self.io.say(self.msgs["missing"].format(fields=names))
                question = self.next_question(
                    self.last, _DIM_OF.get(missing[0]) if missing else None)
                answer = self.io.ask(question)
                if not answer:
                    self.io.say(self.msgs["cancelled"])
                    return None
                self.turns.append((question, answer))
                if not self.try_assess():
                    self.io.say(self.msgs["cancelled"])
                    return None    # still invalid and the model is gone: nothing to save
                continue
            self.io.say("")
            self.io.say(self.msgs["draft"])
            self.io.say(render_brief(brief))
            answer = self.io.ask(self.msgs["accept"])
            if not answer:
                return {**brief, "title": str(draft.get("title") or "").strip(),
                        "slug": slugify(str(draft.get("slug") or draft.get("title") or ""))}
            self.turns.append((self.msgs["accept"], answer))
            self.try_assess()      # on failure the same draft is shown again


# required brief key -> the dimension whose label names it to the user
_DIM_OF = {"reader": "reader", "domain": "scope", "signals": "signals", "noise": "noise",
           "focus": "focus", "implication": "implication"}


# ═══════════════════════════════════════════════════════════════════════════════
# The command
# ═══════════════════════════════════════════════════════════════════════════════

def _read_settings(paths: Paths) -> dict:
    if not paths.settings_file.is_file():
        raise FileNotFoundError(f"{paths.settings_file} not found — run `trendsonar init` "
                                f"first")
    settings = yaml.safe_load(paths.settings_file.read_text(encoding="utf-8")) or {}
    if not isinstance(settings, dict):
        raise ValueError(f"{paths.settings_file}: not a YAML mapping")
    return settings


def interview_model(settings: dict):
    """
    The model of the interview: the synthesis model (the better judge), without thinking
    (the user is waiting at a prompt), JSON mode, low temperature for stable scores.
    """
    return chat_model(settings, "synthesize", temperature=0.2, reasoning=False,
                      format="json", num_ctx=16_384)


def write_profile(profile_dir: Path, draft: dict, language: str,
                  recipient: str | None, backup: bool = True) -> list[Path]:
    """
    Writes reader.yaml (validated, the previous one kept as reader.yaml.bak unless `backup`
    is False — a second write in one session keeps the first backup) and, for a new
    profile, profile.yaml. Returns the files written.
    """
    brief = brief_of(draft)
    problems = validate_reader(brief, profile_dir / READER_FILE)
    if problems:   # never write a brief the next run would refuse
        raise ValueError("; ".join(problems))
    profile_dir.mkdir(parents=True, exist_ok=True)
    written = []
    reader_file = profile_dir / READER_FILE
    # the new brief is written beside the old one and renamed over it: a failed write
    # (disk full) leaves the old reader.yaml in place, never a profile without one
    tmp = profile_dir / f".{READER_FILE}.tmp"
    tmp.write_text(render_brief(brief) + "\n", encoding="utf-8")
    if reader_file.is_file() and backup:
        shutil.copy2(reader_file, profile_dir / f"{READER_FILE}.bak")
    tmp.replace(reader_file)
    written.append(reader_file)
    profile_file = profile_dir / "profile.yaml"
    if not profile_file.is_file():
        title = draft.get("title") or profile_dir.name
        # the subject is a format template ({date}): a brace in the title is escaped
        subject = title.replace("{", "{{").replace("}", "}}") + " — {date}"
        profile = {"display_name": title, "language": language, "features": [],
                   "email": {"subject": subject}}
        if recipient:
            profile["email"]["recipient"] = recipient
        profile_file.write_text(yaml.safe_dump(profile, allow_unicode=True, sort_keys=False),
                                encoding="utf-8")
        written.append(profile_file)
    return written


def configure(paths: Paths, profile_name: str | None = None, llm_spec: str | None = None,
              io=None, llm=None, sources_only: bool = False, checker=None,
              validate_only: bool = False, filter_llm=None, hooks: dict | None = None) -> int:
    """
    `trendsonar configure`. Exit code 0 when a profile was saved (with `--sources`: when
    the profile has a sources.yaml; with `--validate`: when the check ran), 1 otherwise.
    `checker`, `filter_llm` and `hooks` (validate.validate_brief's fetch/read) are for tests.
    """
    io = io or ConsoleIO()
    steps = {"checker": checker, "filter_llm": filter_llm, "hooks": hooks or {}}
    try:
        return _configure(paths, profile_name, llm_spec, io, llm, sources_only, steps,
                          validate_only)
    except (EOFError, KeyboardInterrupt):
        io.say("")
        io.say("Cancelled — nothing was saved.")
        return 1


def _configure(paths: Paths, profile_name: str | None, llm_spec: str | None, io, llm,
               sources_only: bool = False, steps: dict | None = None,
               validate_only: bool = False) -> int:
    steps = steps or {}
    checker = steps.get("checker")
    try:
        settings = _read_settings(paths)
        if llm_spec:
            apply_llm_override(settings, llm_spec)
    except (OSError, ValueError, yaml.YAMLError) as e:
        print(f"❌ {e}")
        return 1
    llm = llm or interview_model(settings)

    # 1. The language, asked in both built-in languages: nothing is known about the user
    # yet. A refined profile defaults to its own language, then to the settings'.
    default = str((settings.get("digest") or {}).get("language") or "en")
    profile_file = paths.profile_dir(profile_name) / "profile.yaml" if profile_name else None
    if profile_file and profile_file.is_file():
        try:
            default = str((yaml.safe_load(profile_file.read_text(encoding="utf-8")) or {})
                          .get("language") or default)
        except (OSError, yaml.YAMLError, AttributeError):
            pass
    language = parse_language(
        io.ask(f"Digest language / Langue du digest [{default}]:"), default)
    msgs = catalog(language, llm, paths.data_dir / "i18n")

    # 2. An existing profile is refined from its brief, a new one starts from nothing
    existing = None
    if profile_name:
        reader_file = paths.profile_dir(profile_name) / READER_FILE
        if reader_file.is_file():
            try:
                existing = yaml.safe_load(reader_file.read_text(encoding="utf-8")) or None
            except yaml.YAMLError as e:
                io.say(f"❌ {reader_file}: cannot be read ({e}). Fix it, or move it away to "
                       f"start this profile's brief from scratch.")
                return 1
            if not isinstance(existing, dict):
                existing = None

    # `--sources` and `--validate` work from the saved brief: it must be one the pipeline
    # accepts (a hand-edited reader.yaml without `signals` crashed after the downloads)
    if (sources_only or validate_only) and existing:
        problems = validate_reader(existing, paths.profile_dir(profile_name) / READER_FILE)
        if problems:
            for problem in problems:
                io.say(f"❌ {problem}")
            return 1

    # `--sources`: straight to the sources step of an existing profile
    if sources_only:
        if not existing:
            io.say(f"❌ --sources needs an existing profile with a {READER_FILE} "
                   f"(--profile NAME)")
            return 1
        _sources_step(llm, io, msgs, existing, language, settings,
                      paths.profile_dir(profile_name), checker)
        return _next_steps(io, msgs, paths.profile_dir(profile_name), profile_name)

    # `--validate`: straight to the check on real articles
    if validate_only:
        if not existing:
            io.say(f"❌ --validate needs an existing profile with a {READER_FILE} "
                   f"(--profile NAME)")
            return 1
        code = _validate_step(llm, io, msgs, existing, language, settings,
                              paths.profile_dir(profile_name), steps, first_write=True)
        _next_steps(io, msgs, paths.profile_dir(profile_name), profile_name)
        return code

    interview = Interview(llm=llm, io=io, language=language, msgs=msgs)
    try:
        draft = interview.run(existing=existing, profile_name=profile_name or "")
    except RuntimeError as e:
        io.say(f"❌ {e}")
        io.say(msgs["cancelled"])
        return 1
    if draft is None:
        return 1

    # 3. Where to save it. A name already taken is asked again, never a cancelled
    # interview: the answers are worth more than the name (review, 2026-12-03)
    while not profile_name:
        name = slugify(io.ask(msgs["profile_name"].format(default=draft["slug"]))
                       or draft["slug"])
        if (paths.profile_dir(name) / READER_FILE).is_file() and not is_yes(
                io.ask(msgs["profile_exists"].format(name=name)), msgs):
            continue
        profile_name = name
    profile_dir = paths.profile_dir(profile_name)
    recipient = None
    smtp = (settings.get("delivery") or {}).get("method") == "smtp"
    if smtp and not (profile_dir / "profile.yaml").is_file():
        # required by load_profile with smtp: asked until it looks like an address
        while "@" not in (recipient or ""):
            recipient = io.ask(msgs["recipient"]).strip()

    try:
        written = write_profile(profile_dir, draft, language, recipient)
    except (OSError, ValueError) as e:
        io.say(f"❌ {e}")
        io.say(msgs["cancelled"])
        return 1
    for path in written:
        io.say(msgs["saved"].format(path=path))

    # 4. The sources: proposed for a new profile, offered for one that has some already
    # The brief is saved from here on: an interruption must not say "nothing was saved"
    # 5. Then the check on real articles, when there are feeds to read
    has_sources = (profile_dir / "sources.yaml").is_file()
    try:
        if not has_sources or is_yes(io.ask(msgs["sources_add"]), msgs):
            _sources_step(llm, io, msgs, clean_brief(draft), language, settings, profile_dir,
                          checker)
        if _feeds(profile_dir) and _yes_by_default(io.ask(msgs["validate_offer"]), msgs):
            _validate_step(llm, io, msgs, brief_of(draft), language, settings, profile_dir,
                           steps, first_write=False)
    except (EOFError, KeyboardInterrupt):
        io.say("")
    _next_steps(io, msgs, profile_dir, profile_name)
    return 0


def _yes_by_default(answer: str, msgs: dict) -> bool:
    """An answer to a [Y/n] question: Enter means yes."""
    return not answer.strip() or is_yes(answer, msgs)


def _feeds(profile_dir: Path) -> list:
    """The profile's usable feeds, [] when it has no readable sources.yaml."""
    from trendsonar.sources import load_sources
    try:
        return [f for f in load_sources(profile_dir / "sources.yaml").get("feeds") or []
                if isinstance(f, dict) and f.get("url") and f.get("name")]
    except ValueError:
        return []


def _next_steps(io, msgs, profile_dir: Path, profile_name: str) -> int:
    """What to do next. Returns 0 when the profile has a sources.yaml, 1 otherwise."""
    if (profile_dir / "sources.yaml").is_file():
        io.say(msgs["next_check"].format(name=profile_name))
        return 0
    io.say(msgs["next_sources"].format(path=profile_dir / "sources.yaml", name=profile_name))
    return 1


def _sources_step(llm, io, msgs, brief, language, settings, profile_dir, checker) -> None:
    """Runs choose_sources (trendsonar/sources.py)."""
    from trendsonar.sources import check_all, choose_sources
    min_sources = (settings.get("pipeline") or {}).get("min_sources_per_trend", 3)
    choose_sources(llm, io, msgs, brief, language_name(language), profile_dir,
                   min_sources=min_sources, checker=checker or check_all,
                   search_cfg=settings.get("search") if checker is None else None)


def _validate_step(llm, io, msgs, brief, language, settings, profile_dir: Path,
                   steps: dict, first_write: bool) -> int:
    """
    The brief checked on real articles (trendsonar/validate.py). On disagreement, one more
    interview round rewrites the brief, which is saved, and the disputed articles are scored
    again with it. Returns 1 when the check could not start (no feed, unreadable sources,
    model unreachable), 0 otherwise. `first_write` is False when this session already
    wrote reader.yaml: its .bak must stay the brief from before the session.
    """
    from trendsonar.sources import load_sources
    from trendsonar.nodes.filter import LLMUnavailableError, make_filter_llm
    from trendsonar.nodes.fulltext import min_article_chars
    from trendsonar.validate import recheck, validate_brief
    try:
        load_sources(profile_dir / "sources.yaml")
    except ValueError as e:
        io.say(msgs["sources_unreadable"].format(path=profile_dir / "sources.yaml", error=e))
        return 1
    feeds = _feeds(profile_dir)
    if not feeds:
        io.say(msgs["validate_no_feeds"])
        return 1
    filter_llm = steps.get("filter_llm") or make_filter_llm(settings)
    try:
        outcome = validate_brief(filter_llm, io, msgs, brief, feeds,
                                 min_article_chars(settings.get("pipeline") or {}),
                                 **steps.get("hooks", {}))
    except LLMUnavailableError as e:
        io.say(msgs["model_error"].format(error=str(e)[:120]))
        return 1
    if outcome is None:
        return 0
    interview = Interview(llm=llm, io=io, language=language, msgs=msgs)
    try:
        draft = interview.run(existing=brief, profile_name=profile_dir.name, extra_turns=[
            ("Disagreements of the reader with the filter, on real articles of their "
             "sources", outcome["turn"])])
    except RuntimeError as e:
        io.say(f"❌ {e}")
        return 1
    if draft is None:
        return 0                     # the user kept the brief as it was
    try:
        written = write_profile(profile_dir, draft, language, None, backup=first_write)
    except (OSError, ValueError) as e:
        io.say(f"❌ {e}")
        return 1
    for path in written:
        io.say(msgs["saved"].format(path=path))
    # the brief is saved: an interruption of the recheck (~3 s an article) must not reach
    # configure(), which would say "nothing was saved"
    try:
        recheck(filter_llm, io, msgs, brief_of(draft), outcome["disputed"])
    except LLMUnavailableError as e:
        io.say(msgs["model_error"].format(error=str(e)[:120]))
    except (EOFError, KeyboardInterrupt):
        io.say("")
    return 0
