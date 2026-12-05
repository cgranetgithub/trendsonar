"""Configuration loading and validation (src/trendsonar/config.py), and what it drives (graph, language)."""

import shutil
from pathlib import Path

import pytest
import yaml

from trendsonar.config import ConfigError, feature_warnings, list_profiles, load_profile
from trendsonar.paths import Paths

from tests.briefs import READER

REPO = Path(__file__).resolve().parent.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures"

SETTINGS = {
    "ollama": {"base_url": "http://localhost:11434", "model_filter": "f", "model_synthesize": "s"},
    "pipeline": {"max_articles_per_source": 8, "max_articles_for_synthesis": 50},
    "delivery": {"method": "file"},
}
SOURCES = {"feeds": [{"name": "Feed", "url": "https://example.org/rss"}]}


def _home(tmp_path, settings=None, profile=None, reader=None, sources=None, name="p") -> Paths:
    paths = Paths(tmp_path / "config", tmp_path / "data", "test")
    folder = paths.profile_dir(name)
    folder.mkdir(parents=True)
    paths.settings_file.write_text(yaml.safe_dump(settings or SETTINGS))
    for file, data in (("profile.yaml", profile if profile is not None else {"display_name": "P"}),
                       ("reader.yaml", reader or READER), ("sources.yaml", sources or SOURCES)):
        (folder / file).write_text(yaml.safe_dump(data, allow_unicode=True))
    return paths


def _problems(paths, name="p") -> list[str]:
    with pytest.raises(ConfigError) as exc:
        load_profile(name, paths)
    return exc.value.problems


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
                                   reader={**READER, "threshold": 12}))
        assert any("feed #1 needs a `name` and a `url`" in p for p in problems)
        assert any("`threshold` must be a number between 0 and 10" in p for p in problems)

    def test_a_profile_left_with_prompts_yaml_is_refused(self, tmp_path):
        """The old format must fail loudly with the way out (2026-12-03), not half-run."""
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "prompts.yaml").write_text("filter: {}\n")
        assert any("profiles no longer carry prompts" in p and "reader.yaml" in p
                   for p in _problems(paths))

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
        assert {"regulatory", "accounts", "collect", "clean", "analyse", "send"} <= nodes
        # v2 lot 1: the v1 nodes are unplugged, and no audit until the digest exists
        assert not {"dedup", "read", "filter", "trends", "trend_digest", "grounding",
                    "audit"} & nodes

        plain = _home(tmp_path / "plain", name="local-ai")  # a built-in NAME, no features
        nodes = set(build_graph(load_profile("local-ai", plain)).get_graph().nodes)
        assert not {"regulatory", "accounts"} & nodes

    def test_v2_pipeline_order(self, tmp_path):
        """collect → clean → analyse → similar → [regulatory] → digest → check → [accounts]
        → [audit] → render → send (v2)."""
        from trendsonar.graph import build_graph

        def edges(profile):
            return {(e.source, e.target) for e in build_graph(profile).get_graph().edges}

        plain = edges(load_profile("p", _home(tmp_path / "plain")))
        assert {("collect", "clean"), ("clean", "analyse"), ("analyse", "similar"),
                ("similar", "digest"), ("digest", "check"), ("check", "render"),
                ("render", "send")} <= plain

        paths = _home(tmp_path, profile={"features": ["regulatory", "accounts"]}, name="reg")
        shutil.copy(FIXTURES / "regulatory_calendar.yaml", paths.profile_dir("reg"))
        shutil.copy(FIXTURES / "accounts.yaml", paths.profile_dir("reg"))
        reg = edges(load_profile("reg", paths))
        assert {("similar", "regulatory"), ("regulatory", "digest"), ("check", "accounts"),
                ("accounts", "render")} <= reg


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

    def test_profile_folder_missing_reader_is_listed(self, tmp_path):
        """--check must report the missing file, not skip the folder and say « ready »."""
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "reader.yaml").unlink()
        assert list_profiles(paths) == ["p"]
        assert any("reader.yaml: missing" in p for p in _problems(paths))


class TestRunConfigError:
    def test_invalid_configuration_exits_2_without_email(self, tmp_path, monkeypatch, capsys):
        import trendsonar.main as main

        paths = _home(tmp_path)
        (paths.profile_dir("p") / "reader.yaml").write_text("reader: someone\n")
        monkeypatch.setattr(main, "make_send_node",
                            lambda p: pytest.fail("no email on a configuration error"))
        with pytest.raises(SystemExit) as exc:
            main.run("p", paths=paths)
        assert exc.value.code == 2
        assert "`signals` is required" in capsys.readouterr().err


class TestEmailSubject:
    """A stray {name} in the subject used to fail every delivery (phase 4 review)."""

    def test_email_subject_placeholders(self, tmp_path):
        problems = _problems(_home(tmp_path, profile={"email": {"subject": "Weekly {profile} — {date}"}}))
        assert any("email.subject" in p and "{profile}" in p for p in problems)
        load_profile("p", _home(tmp_path / "ok", profile={"email": {"subject": "Digest — {date}"}}))


class TestEmbedModel:
    """`ollama.model_embed` is optional, but typed (2026-12-01)."""

    def test_valid_embed_model(self, tmp_path):
        settings = {**SETTINGS, "ollama": {**SETTINGS["ollama"], "model_embed": "bge-m3"}}
        load_profile("p", _home(tmp_path, settings=settings))

    def test_bad_value_named(self, tmp_path):
        settings = {**SETTINGS, "ollama": {**SETTINGS["ollama"], "model_embed": ""}}
        assert any("ollama.model_embed" in p
                   for p in _problems(_home(tmp_path, settings=settings)))


class TestReaderBrief:
    """reader.yaml is validated with messages that say what each key is for (2026-12-03)."""

    def test_loaded_into_the_profile(self, tmp_path):
        assert load_profile("p", _home(tmp_path))["reader"] == READER

    def test_missing_and_bad_keys_named_with_their_purpose(self, tmp_path):
        brief = {**READER, "signals": [], "tone": 3, "colour": "blue"}
        del brief["focus"]
        problems = " ".join(_problems(_home(tmp_path, reader=brief)))
        assert "`signals` must be a non-empty list" in problems
        assert "`focus` is required — what the reader looks for" in problems
        assert "`tone` must be a non-empty string" in problems
        assert "unknown key(s) colour" in problems

    def test_angles_must_have_titles(self, tmp_path):
        problems = _problems(_home(tmp_path, reader={**READER, "angles": [{"description": "x"}]}))
        assert any("`angles` must be a list of {title, description}" in p for p in problems)

    def test_not_a_mapping(self, tmp_path):
        paths = _home(tmp_path)
        (paths.profile_dir("p") / "reader.yaml").write_text("- a list\n")
        assert any("must be a mapping of the reader brief keys" in p for p in _problems(paths))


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
