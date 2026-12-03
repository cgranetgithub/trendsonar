"""
`trendsonar configure` (trendsonar/configure.py): the precision grid summed by code, the
language and its text catalog, and the interview flow with a scripted model and console.
"""

import json
from types import SimpleNamespace

import pytest
import yaml

from trendsonar import configure as cf
from trendsonar.paths import resolve
from trendsonar.reader import validate_reader


# ── helpers ──────────────────────────────────────────────────────────────────

class FakeLLM:
    """
    Answers each invoke with the next scripted text; records the prompts. Like
    ClaudeCodeChat, it takes a LIST of messages: a bare string reached the Claude backend
    split into characters (review, 2026-12-03).
    """

    def __init__(self, *answers):
        self.answers = list(answers)
        self.prompts = []

    def invoke(self, messages):
        assert isinstance(messages, list), "the model must be given a list of messages"
        prompt = messages[0].content
        self.prompts.append(prompt)
        if not self.answers:
            raise AssertionError("the model was called more often than scripted")
        return SimpleNamespace(content=self.answers.pop(0))


class ScriptedIO:
    """Gives the scripted answers in order; running out is end of input, like Ctrl-D."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.asked, self.said = [], []

    def say(self, text=""):
        self.said.append(text)

    def ask(self, prompt):
        self.asked.append(prompt)
        if not self.answers:
            raise EOFError
        return self.answers.pop(0)


FULL_BRIEF = {
    "reader": "an early-stage investor in digital health who decides what to look into",
    "domain": "connected medical devices and diagnostic AI",
    "signals": ["regulatory approvals", "clinical trial results"],
    "noise": ["consumer wellness apps"],
    "focus": "the indication, the regulatory stage, the evidence",
    "implication": "where should I invest next year?",
    "title": "Digital health",
    "slug": "digital-health",
}


def assessment(scores, brief=None, questions=None, narrow=False, widen=""):
    """A model answer: one score for every dimension unless given per dimension."""
    if isinstance(scores, int):
        scores = {d: scores for d in cf.DIMENSIONS}
    return json.dumps({
        "brief": brief if brief is not None else FULL_BRIEF,
        "scores": {d: {"score": s, "why": f"why {d}"} for d, s in scores.items()},
        "too_narrow": {"verdict": narrow, "why": "only one company writes about it"},
        "questions": questions if questions is not None
        else {d: f"question about {d}?" for d in cf.DIMENSIONS},
        "widen_question": widen,
    })


NO_SOURCES = json.dumps({"outlets": [], "search_queries": []})


def _home(tmp_path, settings=None):
    config = tmp_path / "config"
    config.mkdir()
    (config / "settings.yaml").write_text(yaml.safe_dump(settings or {
        "digest": {"language": "en"}, "delivery": {"method": "file"}}))
    return resolve(tmp_path)


# ── the precision grid ───────────────────────────────────────────────────────

def test_precision_is_the_weighted_mean_and_missing_counts_zero():
    assert cf.precision({d: 10 for d in cf.DIMENSIONS}) == 10.0
    assert cf.precision({}) == 0.0
    # signals weighs 2 out of 8: 10 on signals alone gives 2.5
    assert cf.precision({"signals": {"score": 10}}) == 2.5
    # out-of-range and unreadable scores are clamped or zero
    assert cf.precision({d: 15 for d in cf.DIMENSIONS}) == 10.0
    assert cf.precision({d: "n/a" for d in cf.DIMENSIONS}) == 0.0


def test_next_dimension_is_the_largest_weighted_gap():
    scores = {d: 8 for d in cf.DIMENSIONS}
    scores.update(noise=3, focus=5)
    assert cf.next_dimension(scores) == "noise"
    scores = {d: 4 for d in cf.DIMENSIONS}
    assert cf.next_dimension(scores) == "signals"   # equal scores: the heaviest first
    # everything vague: signals (weight 2, score 2) before noise (weight 1, score 0)
    assert cf.next_dimension({"signals": 2, "reader": 2, "scope": 2, "noise": 0,
                              "focus": 0, "implication": 0}) == "signals"


def test_ready_needs_mean_floor_and_breadth():
    good = {d: 8 for d in cf.DIMENSIONS}
    assert cf.is_ready(good, too_narrow=False)
    assert not cf.is_ready(good, too_narrow=True)
    assert not cf.is_ready({**good, "noise": 4}, too_narrow=False)      # under the floor
    assert not cf.is_ready({d: 6 for d in cf.DIMENSIONS}, too_narrow=False)  # mean < 7


# ── language and catalog ─────────────────────────────────────────────────────

def test_parse_language():
    assert cf.parse_language("", "en") == "en"
    assert cf.parse_language("Français", "en") == "fr"
    assert cf.parse_language(" FR ", "en") == "fr"
    assert cf.parse_language("Catalan", "en") == "Catalan"   # passed through as a name
    assert cf.language_name("Catalan") == "Catalan" and cf.language_name("de") == "German"


def test_builtin_catalogs_have_the_same_keys_and_placeholders():
    """A French message that lost a placeholder would crash the interview mid-way."""
    assert cf._valid_translation(cf.MESSAGES_EN, cf.MESSAGES_FR)
    assert cf.catalog("fr") is cf.MESSAGES_FR and cf.catalog("en") is cf.MESSAGES_EN


def test_other_languages_are_translated_once_and_cached(tmp_path):
    translated = {k: f"[de] {v}" for k, v in cf.MESSAGES_EN.items()}
    llm = FakeLLM(json.dumps(translated))
    assert cf.catalog("de", llm, tmp_path) == translated
    # second time from the cache: the model is not called again (no answer scripted)
    assert cf.catalog("de", FakeLLM(), tmp_path) == translated
    assert "German" in llm.prompts[0]


def test_a_broken_translation_falls_back_to_english(tmp_path):
    broken = {k: "ohne Platzhalter" for k in cf.MESSAGES_EN}       # placeholders lost
    assert cf.catalog("de", FakeLLM(json.dumps(broken)), tmp_path) is cf.MESSAGES_EN
    assert cf.catalog("de", FakeLLM("not json"), tmp_path) is cf.MESSAGES_EN
    assert not list(tmp_path.iterdir())                            # nothing cached
    assert cf.catalog("de") is cf.MESSAGES_EN                      # no model at all


# ── parsing the model's answer ───────────────────────────────────────────────

def test_parse_assessment_normalises_a_partial_answer():
    got = cf.parse_assessment('```json\n{"scores": {"reader": 7, "noise": {"score": "4"}}}\n```')
    assert got["scores"]["reader"]["score"] == 7 and got["scores"]["noise"]["score"] == 4
    assert got["scores"]["focus"]["score"] == 0          # missing dimension
    assert got["brief"] == {} and got["questions"] == {} and got["too_narrow"] is False
    with pytest.raises(ValueError):
        cf.parse_assessment('["a list"]')


def test_clean_brief_keeps_only_reader_keys_with_content():
    brief = cf.clean_brief({**FULL_BRIEF, "noise": ["", "ads"], "coverage": "  ",
                            "tone": None, "extra": "x"})
    assert "title" not in brief and "slug" not in brief and "extra" not in brief
    assert brief["noise"] == ["ads"] and "coverage" not in brief
    assert validate_reader(brief, cf.Path("r.yaml")) == []


def test_slugify():
    assert cf.slugify("Santé numérique / IA") == "sant-num-rique-ia"
    assert cf.slugify("") == "my-watch"


# ── the interview ────────────────────────────────────────────────────────────

def _interview(llm, io, msgs=cf.MESSAGES_EN):
    return cf.Interview(llm=llm, io=io, language="en", msgs=msgs)


def test_the_weakest_dimension_is_asked_until_ready_then_the_draft_is_accepted():
    scores = {d: 8 for d in cf.DIMENSIONS}
    scores["noise"] = 2
    llm = FakeLLM(assessment(scores), assessment(8))
    io = ScriptedIO("digital health, I invest", "wellness apps are noise", "", "")
    draft = _interview(llm, io).run()
    assert draft["slug"] == "digital-health" and draft["noise"] == ["consumer wellness apps"]
    assert io.asked[1] == "question about noise?"
    assert io.asked[2] == cf.MESSAGES_EN["ready"] and io.asked[3] == cf.MESSAGES_EN["accept"]
    # the precision is shown, computed by code
    assert any(line.startswith("Precision: ") for line in io.said)
    # the answers reach the next assessment
    assert "wellness apps are noise" in llm.prompts[1]


def test_a_too_narrow_subject_is_widened_first():
    llm = FakeLLM(assessment(3, narrow=True, widen="widen to the whole sector?"),
                  assessment(8))
    io = ScriptedIO("one startup", "yes, the sector", "", "")
    _interview(llm, io).run()
    assert io.asked[1] == "widen to the whole sector?"
    assert any("too narrow" in line for line in io.said)


def test_stopping_early_asks_for_confirmation_and_no_reasks_without_a_model_call():
    llm = FakeLLM(assessment(4), assessment(4))
    io = ScriptedIO("a subject", "", "n", "an answer", "", "y", "")
    draft = _interview(llm, io).run()
    assert draft is not None
    # same question asked twice around the refused stop, one model call for both
    assert io.asked[1] == io.asked[3] == "question about signals?"
    assert len(llm.prompts) == 2


def test_an_incomplete_draft_is_not_accepted_until_completed():
    partial = {k: v for k, v in FULL_BRIEF.items() if k != "noise"}
    llm = FakeLLM(assessment(4, brief=partial), assessment(8))
    io = ScriptedIO("a subject", "", "y", "ads are noise", "")
    draft = _interview(llm, io).run()
    assert draft["noise"] == ["consumer wellness apps"]
    assert any("Still missing" in line and "what you do not want" in line for line in io.said)


def test_change_requests_after_the_draft_go_back_to_the_model():
    llm = FakeLLM(assessment(8), assessment(8, brief={**FULL_BRIEF, "focus": "the amounts"}))
    io = ScriptedIO("a subject", "", "focus on the amounts", "")
    draft = _interview(llm, io).run()
    assert draft["focus"] == "the amounts" and "focus on the amounts" in llm.prompts[1]


def test_an_unusable_model_answer_is_retried_once_then_fails():
    io = ScriptedIO("a subject")
    with pytest.raises(RuntimeError):
        _interview(FakeLLM("garbage", "still garbage"), io).run()
    assert sum("did not answer usably" in line for line in io.said) == 2


# ── the command ──────────────────────────────────────────────────────────────

def test_configure_writes_a_valid_profile(tmp_path):
    paths = _home(tmp_path)
    llm = FakeLLM(assessment(8), NO_SOURCES)
    # language, subject, finish, accept, folder name; sources: no more, no own site
    io = ScriptedIO("fr", "santé numérique, j'investis", "", "", "", "", "")
    assert cf.configure(paths, io=io, llm=llm, checker=lambda outlets: []) == 0
    folder = paths.profile_dir("digital-health")
    brief = yaml.safe_load((folder / "reader.yaml").read_text())
    assert validate_reader(brief, folder / "reader.yaml") == []
    profile = yaml.safe_load((folder / "profile.yaml").read_text())
    assert profile["language"] == "fr" and profile["display_name"] == "Digital health"
    assert profile["email"]["subject"] == "Digital health — {date}"
    # the interview was in French, and the assessment prompt asked for French
    assert cf.MESSAGES_FR["ask_subject"] in io.asked and "in French" in llm.prompts[0]
    # no source kept: the user is told to add the feeds by hand
    assert any("sources.yaml" in line for line in io.said)
    assert not (folder / "sources.yaml").exists()


def test_configure_refines_an_existing_brief_and_keeps_a_backup(tmp_path):
    paths = _home(tmp_path)
    folder = paths.profile_dir("health")
    folder.mkdir(parents=True)
    old = cf.clean_brief(FULL_BRIEF)
    (folder / "reader.yaml").write_text(yaml.safe_dump(old))
    (folder / "profile.yaml").write_text("display_name: Health\n")
    (folder / "sources.yaml").write_text("feeds: [{name: A, url: 'https://a.example/feed'}]\n")
    llm = FakeLLM(assessment(8, brief={**FULL_BRIEF, "focus": "new focus"}))
    io = ScriptedIO("", "", "", "")       # language, finish, accept, no more sources
    assert cf.configure(paths, profile_name="health", io=io, llm=llm) == 0
    assert "consumer wellness apps" in llm.prompts[0]          # the old brief was shown
    assert yaml.safe_load((folder / "reader.yaml").read_text())["focus"] == "new focus"
    assert yaml.safe_load((folder / "reader.yaml.bak").read_text()) == old
    assert (folder / "profile.yaml").read_text() == "display_name: Health\n"   # untouched


def test_configure_asks_the_recipient_with_smtp(tmp_path):
    paths = _home(tmp_path, {"delivery": {"method": "smtp"}})
    io = ScriptedIO("", "subject", "", "", "my-watch", "me@example.org", "", "")
    assert cf.configure(paths, io=io, llm=FakeLLM(assessment(8), NO_SOURCES),
                        checker=lambda outlets: []) == 0
    profile = yaml.safe_load((paths.profile_dir("my-watch") / "profile.yaml").read_text())
    assert profile["email"]["recipient"] == "me@example.org"


def test_end_of_input_cancels_without_writing(tmp_path):
    paths = _home(tmp_path)
    io = ScriptedIO("", "a subject")       # input ends at the first question
    assert cf.configure(paths, io=io, llm=FakeLLM(assessment(4))) == 1
    assert not paths.profiles_dir.exists()


def test_configure_without_settings_fails_cleanly(tmp_path, capsys):
    assert cf.configure(resolve(tmp_path), io=ScriptedIO(), llm=FakeLLM()) == 1
    assert "trendsonar init" in capsys.readouterr().out


def test_the_cli_knows_configure():
    from trendsonar.main import build_parser
    args = build_parser().parse_args(["configure", "--profile", "x", "--llm", "claude:haiku"])
    assert (args.command, args.profile, args.llm) == ("configure", "x", "claude:haiku")


def test_sentences_given_as_lists_are_joined():
    """qwen3.8:27b returned `focus` and `too_broad` as lists on 2026-12-03."""
    brief = cf.clean_brief({**FULL_BRIEF, "focus": ["the indication", "the stage"],
                            "too_broad": ["health in general"]})
    assert brief["focus"] == "the indication; the stage"
    assert brief["too_broad"] == "health in general"


def test_a_missing_field_is_asked_about_with_the_catalog_question():
    partial = {k: v for k, v in FULL_BRIEF.items() if k != "focus"}
    # ready on every score, no model question: the catalog's question about focus is asked
    llm = FakeLLM(assessment(8, brief=partial, questions={}), assessment(8))
    io = ScriptedIO("a subject", "", "the stage", "")
    _interview(llm, io).run()
    assert io.asked[2] == cf.MESSAGES_EN["q_focus"]


def test_every_dimension_has_labels_and_a_fallback_question_in_both_catalogs():
    for msgs in (cf.MESSAGES_EN, cf.MESSAGES_FR):
        for dim in cf.DIMENSIONS:
            assert msgs["dim_" + dim] and msgs["q_" + dim]


# ── review fixes, 2026-12-03 ─────────────────────────────────────────────────

def test_a_string_verdict_is_read_as_a_boolean():
    assert cf.parse_assessment('{"too_narrow": {"verdict": "false"}}')["too_narrow"] is False
    assert cf.parse_assessment('{"too_narrow": {"verdict": "true"}}')["too_narrow"] is True
    assert cf.parse_assessment('{"too_narrow": true}')["too_narrow"] is True
    assert cf.parse_assessment('{"too_narrow": "no"}')["too_narrow"] is False


def test_refining_keeps_the_keys_the_interview_does_not_ask_about(tmp_path):
    paths = _home(tmp_path)
    folder = paths.profile_dir("health")
    folder.mkdir(parents=True)
    old = {**cf.clean_brief(FULL_BRIEF), "threshold": 7, "coverage": "the FDA decisions",
           "tone": "dry", "angles": [{"title": "Regulation", "description": "approvals"}]}
    (folder / "reader.yaml").write_text(yaml.safe_dump(old))
    (folder / "sources.yaml").write_text("feeds: [{name: A, url: 'https://a.example/f'}]\n")
    io = ScriptedIO("", "", "", "")
    assert cf.configure(paths, profile_name="health", io=io, llm=FakeLLM(assessment(8))) == 0
    new = yaml.safe_load((folder / "reader.yaml").read_text())
    for key in ("threshold", "coverage", "tone", "angles"):
        assert new[key] == old[key]
    assert validate_reader(new, folder / "reader.yaml") == []
    assert list(new)[:2] == ["reader", "domain"]       # written in the documented order


def test_a_model_that_gives_up_mid_interview_keeps_the_answers():
    class GivesUp(FakeLLM):
        def invoke(self, messages):
            if not self.answers:
                raise TimeoutError("ollama timed out")
            return super().invoke(messages)
    llm = GivesUp(assessment(4))
    io = ScriptedIO("a subject", "an answer", "")
    draft = _interview(llm, io).run()
    assert draft is not None and draft["reader"] == FULL_BRIEF["reader"]
    assert any("not answering any more" in line for line in io.said)


def test_a_taken_profile_name_is_asked_again(tmp_path):
    paths = _home(tmp_path)
    taken = paths.profile_dir("taken")
    taken.mkdir(parents=True)
    (taken / "reader.yaml").write_text("reader: someone else\n")
    # language, subject, finish, accept, name "taken", refuse to replace, name "free"
    io = ScriptedIO("", "subject", "", "", "taken", "", "free", "", "")
    assert cf.configure(paths, io=io, llm=FakeLLM(assessment(8), NO_SOURCES),
                        checker=lambda outlets: []) == 0
    assert (taken / "reader.yaml").read_text() == "reader: someone else\n"
    assert (paths.profile_dir("free") / "reader.yaml").is_file()


def test_a_translation_with_a_stray_brace_is_refused(tmp_path):
    bad = dict(cf.MESSAGES_EN, precision="Precision: {score}/10 }")
    assert not cf._valid_translation(cf.MESSAGES_EN, bad)
    assert cf.catalog("de", FakeLLM(json.dumps(bad)), tmp_path) is cf.MESSAGES_EN


def test_non_ascii_language_names_get_separate_caches():
    assert cf._cache_name("Русский") != cf._cache_name("Ελληνικά")


def test_yes_accepts_prefixes_both_ways_and_english():
    de = dict(cf.MESSAGES_EN, yes="ja")
    assert cf.is_yes("j", de) and cf.is_yes("JA", de) and cf.is_yes("y", de)
    assert cf.is_yes("oui", cf.MESSAGES_FR) and not cf.is_yes("n", cf.MESSAGES_FR)
    assert not cf.is_yes("", cf.MESSAGES_EN)


def test_smtp_recipient_is_asked_until_it_is_an_address(tmp_path):
    paths = _home(tmp_path, {"delivery": {"method": "smtp"}})
    io = ScriptedIO("", "subject", "", "", "w", "", "nope", "me@example.org", "", "")
    assert cf.configure(paths, io=io, llm=FakeLLM(assessment(8), NO_SOURCES),
                        checker=lambda outlets: []) == 0
    profile = yaml.safe_load((paths.profile_dir("w") / "profile.yaml").read_text())
    assert profile["email"]["recipient"] == "me@example.org"


def test_braces_in_the_title_do_not_break_the_subject_template(tmp_path):
    cf.write_profile(tmp_path / "p", {**FULL_BRIEF, "title": "A {b}"}, "en", None)
    subject = yaml.safe_load((tmp_path / "p" / "profile.yaml").read_text())["email"]["subject"]
    assert subject.format(date="2026-12-03") == "A {b} — 2026-12-03"


def test_a_refined_profile_defaults_to_its_own_language(tmp_path):
    paths = _home(tmp_path)          # settings: English
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    (folder / "profile.yaml").write_text("language: fr\n")
    (folder / "reader.yaml").write_text(yaml.safe_dump(cf.clean_brief(FULL_BRIEF)))
    (folder / "sources.yaml").write_text("feeds: [{name: A, url: 'https://a.example/f'}]\n")
    io = ScriptedIO("", "", "", "")
    assert cf.configure(paths, profile_name="p", io=io, llm=FakeLLM(assessment(8))) == 0
    assert io.asked[0].endswith("[fr]:") and cf.MESSAGES_FR["accept"] in io.asked


def test_an_unreadable_brief_is_reported_not_a_traceback(tmp_path):
    paths = _home(tmp_path)
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    (folder / "reader.yaml").write_text("reader: [unclosed\n")
    io = ScriptedIO("")
    assert cf.configure(paths, profile_name="p", io=io, llm=FakeLLM()) == 1
    assert any("cannot be read" in line for line in io.said)


def test_sources_only_needs_an_existing_brief(tmp_path):
    paths = _home(tmp_path)
    io = ScriptedIO("")
    assert cf.configure(paths, profile_name="nope", io=io, llm=FakeLLM(),
                        sources_only=True) == 1
    assert any("--sources needs an existing profile" in line for line in io.said)


def test_the_cli_knows_configure_sources():
    from trendsonar.main import build_parser
    args = build_parser().parse_args(["configure", "--profile", "x", "--sources"])
    assert args.sources is True


def test_ctrl_d_in_the_sources_step_does_not_claim_nothing_was_saved(tmp_path):
    """The brief is written before the sources step: an interruption there keeps it."""
    paths = _home(tmp_path)
    io = ScriptedIO("", "subject", "", "", "w")      # then Ctrl-D in the sources step
    assert cf.configure(paths, io=io, llm=FakeLLM(assessment(8), NO_SOURCES),
                        checker=lambda outlets: []) == 0
    assert (paths.profile_dir("w") / "reader.yaml").is_file()
    assert not any("nothing was saved" in line for line in io.said)


def test_sources_only_exit_code_says_whether_the_profile_has_sources(tmp_path):
    paths = _home(tmp_path)
    folder = paths.profile_dir("p")
    folder.mkdir(parents=True)
    (folder / "reader.yaml").write_text(yaml.safe_dump(cf.clean_brief(FULL_BRIEF)))
    one = json.dumps({"outlets": [{"name": "A", "url": "https://a.example"}],
                      "search_queries": []})
    feed = __import__("trendsonar.sources", fromlist=["SourceCheck"]).SourceCheck(
        "A", "https://a.example", feed_url="https://a.example/feed",
        titles=[("2026-12-01", "t")], newest="2026-12-01")
    # nothing kept, no file → 1
    assert cf.configure(paths, profile_name="p", io=ScriptedIO("", "n", "", ""),
                        llm=FakeLLM(one), sources_only=True,
                        checker=lambda outlets: [feed]) == 1
    # A kept → sources.yaml written → 0
    assert cf.configure(paths, profile_name="p", io=ScriptedIO("", "", "", ""),
                        llm=FakeLLM(one), sources_only=True,
                        checker=lambda outlets: [feed]) == 0
    assert yaml.safe_load((folder / "sources.yaml").read_text())["feeds"][0]["name"] == "A"
