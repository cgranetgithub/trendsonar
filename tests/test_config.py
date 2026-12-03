"""Configuration loading and validation (src/trendsonar/config.py), and what it drives (graph, language)."""

import shutil
from pathlib import Path

import pytest
import yaml

from trendsonar.config import ConfigError, feature_warnings, list_profiles, load_profile
from trendsonar.paths import EXAMPLES_HOME, Paths, resolve

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"

SETTINGS = {
    "ollama": {"base_url": "http://localhost:11434", "model_filter": "f", "model_synthesize": "s"},
    "pipeline": {"max_articles_per_source": 8, "max_articles_for_synthesis": 50},
    "delivery": {"method": "file"},
}
PROMPTS = {"filter": {"threshold": 6, "prompt": "Rate {title}"},
           "synthesize": {"prompt": "Write {articles}"}}
SOURCES = {"feeds": [{"name": "Feed", "url": "https://example.org/rss"}]}


def _home(tmp_path, settings=None, profile=None, prompts=None, sources=None, name="p") -> Paths:
    paths = Paths(tmp_path / "config", tmp_path / "data", "test")
    folder = paths.profile_dir(name)
    folder.mkdir(parents=True)
    paths.settings_file.write_text(yaml.safe_dump(settings or SETTINGS))
    for file, data in (("profile.yaml", profile if profile is not None else {"display_name": "P"}),
                       ("prompts.yaml", prompts or PROMPTS), ("sources.yaml", sources or SOURCES)):
        (folder / file).write_text(yaml.safe_dump(data, allow_unicode=True))
    return paths


def _problems(paths, name="p") -> list[str]:
    with pytest.raises(ConfigError) as exc:
        load_profile(name, paths)
    return exc.value.problems


class TestRepositoryProfiles:
    """The profiles shipped in the package (trendsonar/examples/config) must load: `trendsonar init` copies them."""

    EXAMPLES = EXAMPLES_HOME

    @pytest.mark.parametrize("name", ["security", "general-ai", "local-ai"])
    def test_loads(self, name):
        profile = load_profile(name, resolve(self.EXAMPLES))
        assert profile["display_name"] and profile["sources"]
        assert feature_warnings(profile) == []

    def test_features_of_each_profile(self):
        paths = resolve(self.EXAMPLES)
        assert load_profile("local-ai", paths)["features"] == ["model_rankings", "machine_inventory"]
        assert load_profile("general-ai", paths)["features"] == []
        assert load_profile("security", paths)["features"] == []

    def test_list_profiles(self):
        assert set(list_profiles(resolve(self.EXAMPLES))) == {"security", "general-ai", "local-ai"}


class TestValid:
    def test_minimal_profile(self, tmp_path):
        profile = load_profile("p", _home(tmp_path))
        assert profile["display_name"] == "P"
        assert profile["features"] == [] and profile["email"] == {}
        assert profile["paths"].db("p") == tmp_path / "data" / "db" / "p.db"

    def test_display_name_defaults_to_folder_name(self, tmp_path):
        assert load_profile("p", _home(tmp_path, profile={}))["display_name"] == "p"

    def test_file_delivery_needs_no_recipient(self, tmp_path):
        load_profile("p", _home(tmp_path, profile={}))


class TestInvalid:
    def test_unknown_profile_lists_the_available_ones(self, tmp_path):
        paths = _home(tmp_path)
        with pytest.raises(ValueError, match="profiles found: p"):
            load_profile("nope", paths)

    def test_missing_profile_yaml(self, tmp_path):
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "profile.yaml").unlink()
        assert any("profile.yaml: file not found" in p for p in _problems(paths))

    def test_unknown_feature(self, tmp_path):
        problems = _problems(_home(tmp_path, profile={"features": ["acounts"]}))
        assert any("unknown feature 'acounts'" in p for p in problems)

    def test_smtp_requires_a_recipient(self, tmp_path):
        settings = {**SETTINGS, "delivery": {"method": "smtp",
                                             "smtp": {"host": "h", "port": 587}}}
        problems = _problems(_home(tmp_path, settings=settings, profile={}))
        assert any("`email.recipient` is required" in p for p in problems)

    def test_bad_delivery_method_and_security(self, tmp_path):
        settings = {**SETTINGS, "delivery": {"method": "pigeon"}}
        assert any("`delivery.method`" in p for p in _problems(_home(tmp_path, settings=settings)))
        settings = {**SETTINGS, "delivery": {"method": "smtp",
                                             "smtp": {"host": "h", "port": 25, "security": "tls"}}}
        problems = _problems(_home(tmp_path / "b", settings=settings,
                                   profile={"email": {"recipient": "r@x.y"}}))
        assert any("`delivery.smtp.security`" in p for p in problems)

    def test_port_must_be_an_integer(self, tmp_path):
        settings = {**SETTINGS, "delivery": {"method": "smtp", "smtp": {"host": "h", "port": "587"}}}
        problems = _problems(_home(tmp_path, settings=settings,
                                   profile={"email": {"recipient": "r@x.y"}}))
        assert any("`delivery.smtp.port` must be int" in p for p in problems)

    def test_num_ctx_too_small(self, tmp_path):
        settings = {**SETTINGS, "ollama": {**SETTINGS["ollama"], "num_ctx_synthesize": 512}}
        assert any("num_ctx_synthesize" in p for p in _problems(_home(tmp_path, settings=settings)))

    @pytest.mark.parametrize("value", ["1500", -1, 1.5, True])
    def test_bad_min_article_chars(self, tmp_path, value):
        settings = {**SETTINGS, "pipeline": {**SETTINGS["pipeline"], "min_article_chars": value}}
        assert any("min_article_chars" in p for p in _problems(_home(tmp_path, settings=settings)))

    def test_feed_without_url_and_bad_threshold(self, tmp_path):
        problems = _problems(_home(tmp_path, sources={"feeds": [{"name": "x"}]},
                                   prompts={**PROMPTS, "filter": {"threshold": 12, "prompt": "x"}}))
        assert any("feed #1 needs a `name` and a `url`" in p for p in problems)
        assert any("`filter.threshold`" in p for p in problems)

    def test_email_left_in_prompts_is_reported(self, tmp_path):
        """The old layout must fail loudly, not send to a recipient read from nowhere."""
        problems = _problems(_home(tmp_path, prompts={**PROMPTS, "email": {"recipient": "x"}}))
        assert any("`email` now lives in profile.yaml" in p for p in problems)

    def test_all_problems_reported_at_once(self, tmp_path):
        settings = {"ollama": {}, "pipeline": {}, "delivery": {"method": "file"}}
        problems = _problems(_home(tmp_path, settings=settings, profile={"features": ["x"]}))
        assert len(problems) >= 6

    def test_invalid_yaml(self, tmp_path):
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "sources.yaml").write_text("feeds: [unclosed\n")
        assert any("invalid YAML" in p for p in _problems(paths))


class TestFeatures:
    def test_missing_feature_file_is_a_warning_not_an_error(self, tmp_path):
        """The accounts node reports a missing file at run time; --check says it earlier."""
        profile = load_profile("p", _home(tmp_path, profile={"features": ["accounts",
                                                                          "model_rankings"]}))
        warnings = feature_warnings(profile)
        assert len(warnings) == 1 and "accounts.yaml" in warnings[0]

    def test_graph_follows_features_not_profile_names(self, tmp_path):
        """A profile named after no built-in profile gets the nodes it declares."""
        from trendsonar.graph import build_graph

        paths = _home(tmp_path, profile={"features": ["regulatory", "accounts"]}, name="mine")
        folder = paths.profile_dir("mine")
        shutil.copy(FIXTURES / "regulatory_calendar.yaml", folder)
        shutil.copy(FIXTURES / "accounts.yaml", folder)
        nodes = set(build_graph(load_profile("mine", paths)).get_graph().nodes)
        assert {"regulatory", "accounts", "grounding", "read", "brief"} <= nodes
        assert "audit" not in nodes  # audit follows settings, absent here

        plain = _home(tmp_path / "plain", name="local-ai")  # a built-in NAME, no features
        nodes = set(build_graph(load_profile("local-ai", plain)).get_graph().nodes)
        assert not {"regulatory", "accounts"} & nodes

    def test_articles_are_read_before_the_filter(self, tmp_path):
        """2026-11-30: dedup → read → filter → trends (2026-12-01) → [regulatory] → brief → synthesize."""
        from trendsonar.graph import build_graph

        def edges(profile):
            return {(e.source, e.target) for e in build_graph(profile).get_graph().edges}

        plain = edges(load_profile("p", _home(tmp_path / "plain")))
        assert {("dedup", "read"), ("read", "filter"), ("filter", "trends"),
                ("trends", "brief"), ("brief", "synthesize")} <= plain
        assert ("dedup", "filter") not in plain

        paths = _home(tmp_path, profile={"features": ["regulatory"]}, name="reg")
        shutil.copy(FIXTURES / "regulatory_calendar.yaml", paths.profile_dir("reg"))
        reg = edges(load_profile("reg", paths))
        assert {("read", "filter"), ("trends", "regulatory"), ("regulatory", "brief")} <= reg


class TestDigestLanguage:
    def test_profile_overrides_settings(self):
        from trendsonar.nodes.synthesize import digest_language
        settings = {"digest": {"language": "fr"}}
        assert digest_language({"language": "en", "settings": settings}) == "English"
        assert digest_language({"language": None, "settings": settings}) == "French"
        assert digest_language({"settings": {}}) == "English"


class TestReviewFindings:
    """Edge cases found by the independent review of 2026-11-28."""

    def test_empty_settings_is_reported_not_crashing_later(self, tmp_path):
        paths = _home(tmp_path)
        paths.settings_file.write_text("")
        problems = _problems(paths)
        assert any("`delivery.method`" in p for p in problems)
        assert any("`ollama.base_url` is required" in p for p in problems)

    def test_non_string_feature_is_a_config_error(self, tmp_path):
        problems = _problems(_home(tmp_path, profile={"features": [{"accounts": True}]}))
        assert any("unknown feature" in p for p in problems)

    def test_profile_folder_missing_prompts_is_listed(self, tmp_path):
        """--check must report the missing file, not skip the folder and say « ready »."""
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "prompts.yaml").unlink()
        assert list_profiles(paths) == ["p"]
        assert any("prompts.yaml: file not found" in p for p in _problems(paths))


class TestDegradedDigest:
    """The « insufficient corpus » digest follows the profile's paths and display name."""

    def test_archived_under_the_profile_home_with_its_display_name(self, tmp_path):
        from trendsonar.nodes.synthesize import make_synthesize_node

        paths = _home(tmp_path, profile={"display_name": "General AI"}, name="general-ai")
        profile = load_profile("general-ai", paths)
        out = make_synthesize_node(profile)({"articles_filtered": [], "run_date": "2026-11-28",
                                             "errors": [], "run_log": []})
        archive = paths.reports("general-ai") / "2026-11-28.html"
        assert archive.is_file()
        assert "<h1>General AI Watch</h1>" in archive.read_text()
        assert "General AI Watch" in out["digest_html"]


class TestRunConfigError:
    def test_invalid_configuration_exits_2_without_email(self, tmp_path, monkeypatch, capsys):
        import trendsonar.main as main

        paths = _home(tmp_path)
        (paths.profile_dir("p") / "prompts.yaml").write_text("filter: {}\n")
        monkeypatch.setattr(main, "make_send_node",
                            lambda p: pytest.fail("no email on a configuration error"))
        with pytest.raises(SystemExit) as exc:
            main.run("p", paths=paths)
        assert exc.value.code == 2
        assert "`filter.prompt` is required" in capsys.readouterr().err


class TestPromptPlaceholders:
    """A stray {name} used to crash the run outside the nodes' safety net."""

    def test_unknown_placeholder_in_synthesis_prompt(self, tmp_path):
        prompts = {**PROMPTS, "synthesize": {"prompt": "Write {articles} for {audience}"}}
        problems = _problems(_home(tmp_path, prompts=prompts))
        assert any("unknown placeholder(s) {audience}" in p for p in problems)

    def test_unbalanced_brace(self, tmp_path):
        prompts = {**PROMPTS, "filter": {"threshold": 6, "prompt": "Rate {title"}}
        assert any("malformed brace" in p for p in _problems(_home(tmp_path, prompts=prompts)))

    def test_literal_braces_and_known_placeholders_accepted(self, tmp_path):
        prompts = {"filter": {"threshold": 6, "prompt": "Rate {title} from {source}: {summary}"},
                   "synthesize": {"prompt": 'Answer as JSON {{"k": 1}} in {language}: {articles} '
                                            "{rankings}{inventory}{calendar} {min_sources}"}}
        load_profile("p", _home(tmp_path, prompts=prompts))


class TestTemplatesRunTimeFailures:
    """Templates that pass a name check but would still raise when formatted (phase 4 review)."""

    @pytest.mark.parametrize("prompt", ["{articles!x}", "{language:d}", "{articles.foo}",
                                        "{articles:{width}}", "{articles[0]}"])
    def test_rejected(self, tmp_path, prompt):
        prompts = {**PROMPTS, "synthesize": {"prompt": prompt}}
        assert any("synthesize.prompt" in p for p in _problems(_home(tmp_path, prompts=prompts)))

    def test_number_format_on_min_sources_accepted(self, tmp_path):
        prompts = {**PROMPTS, "synthesize": {"prompt": "{articles} {min_sources:d} sources"}}
        load_profile("p", _home(tmp_path, prompts=prompts))

    def test_email_subject_placeholders(self, tmp_path):
        problems = _problems(_home(tmp_path, profile={"email": {"subject": "Weekly {profile} — {date}"}}))
        assert any("email.subject" in p and "{profile}" in p for p in problems)
        load_profile("p", _home(tmp_path / "ok", profile={"email": {"subject": "Digest — {date}"}}))


class TestThemeSettings:
    """`themes` in prompts.yaml and `ollama.model_embed` are optional, but typed (2026-12-01)."""

    def test_valid_themes_section_and_embed_model(self, tmp_path):
        settings = {**SETTINGS, "ollama": {**SETTINGS["ollama"], "model_embed": "bge-m3"}}
        prompts = {**PROMPTS, "themes": {"domain": "local AI", "too_broad": "local AI in general"}}
        profile = load_profile("p", _home(tmp_path, settings=settings, prompts=prompts))
        assert profile["prompts"]["themes"]["domain"] == "local AI"

    def test_bad_values_named(self, tmp_path):
        settings = {**SETTINGS, "ollama": {**SETTINGS["ollama"], "model_embed": ""}}
        prompts = {**PROMPTS, "themes": {"domain": 3}}
        problems = " ".join(_problems(_home(tmp_path, settings=settings, prompts=prompts)))
        assert "ollama.model_embed" in problems and "themes.domain" in problems

    def test_themes_must_be_a_mapping(self, tmp_path):
        prompts = {**PROMPTS, "themes": "local AI"}
        assert any("`themes` must be a mapping" in p
                   for p in _problems(_home(tmp_path, prompts=prompts)))


class TestSummaryFocus:
    """`summary.focus` in prompts.yaml is optional, but a non-empty string (2026-12-03)."""

    def test_valid_focus(self, tmp_path):
        prompts = {**PROMPTS, "summary": {"focus": "VRAM, formats, tok/s"}}
        profile = load_profile("p", _home(tmp_path, prompts=prompts))
        assert profile["prompts"]["summary"]["focus"] == "VRAM, formats, tok/s"

    def test_warned_without_the_trends_feature(self, tmp_path):
        prompts = {**PROMPTS, "summary": {"focus": "VRAM"}}
        profile = load_profile("p", _home(tmp_path, prompts=prompts))
        assert any("summary.focus" in w for w in feature_warnings(profile))
        profile["features"] = ["trends"]
        assert not any("summary.focus" in w for w in feature_warnings(profile))

    def test_bad_values_named(self, tmp_path):
        for i, bad in enumerate(["VRAM", {"focus": ""}, {"focus": 3}, {}]):
            prompts = {**PROMPTS, "summary": bad}
            assert any("`summary` must be a mapping" in p
                       for p in _problems(_home(tmp_path / str(i), prompts=prompts))), bad


class TestFamilies:
    """families.yaml is optional; when present it must be a usable list (2026-12-01)."""

    def test_absent_is_none(self, tmp_path):
        assert load_profile("p", _home(tmp_path))["families"] is None

    def test_loaded_and_trimmed(self, tmp_path):
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "families.yaml").write_text(yaml.safe_dump(
            {"families": [{"label": " Agent governance ", "description": "d"},
                          {"label": "EU funding"}]}))
        assert load_profile("p", paths)["families"] == [
            {"label": "Agent governance", "description": "d"},
            {"label": "EU funding", "description": ""}]

    def test_invalid_file_disables_families_without_failing(self, tmp_path):
        """An optional file must never cancel a digest: warning, families off."""
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "families.yaml").write_text(yaml.safe_dump(
            {"families": [{"label": "A"}, {"label": "a"}, {"description": "no label"},
                          {"label": "B", "description": 3}]}))
        profile = load_profile("p", paths)
        assert profile["families"] is None
        warnings = " ".join(feature_warnings(profile))
        assert "listed twice" in warnings and "family #3 needs" in warnings
        assert "`description` must be a string" in warnings and "families disabled" in warnings

    def test_empty_list_disabled(self, tmp_path):
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "families.yaml").write_text("families: []\n")
        profile = load_profile("p", paths)
        assert profile["families"] is None
        assert any("non-empty list" in w for w in feature_warnings(profile))

    def test_broken_yaml_disabled(self, tmp_path):
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "families.yaml").write_text("families: [unclosed\n")
        assert load_profile("p", paths)["families"] is None
