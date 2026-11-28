"""The `trendsonar` command line (trendsonar/main.py): subcommands, init, pass-through."""

import pytest
import yaml

import trendsonar.main as main
from trendsonar.config import list_profiles, load_profile
from trendsonar.paths import EXAMPLES_HOME, resolve


class TestParsing:
    def test_home_before_or_after_the_command(self):
        """The subcommand's --home must not overwrite the global one with its default."""
        p = main.build_parser()
        assert p.parse_known_args(["--home", "/x", "run", "--profile", "a"])[0].home == "/x"
        assert p.parse_known_args(["run", "--home", "/y", "--profile", "a"])[0].home == "/y"
        assert p.parse_known_args(["check"])[0].home is None

    def test_run_requires_a_profile(self, capsys):
        with pytest.raises(SystemExit) as exc:
            main.main(["run"])
        assert exc.value.code == 2
        assert "--profile" in capsys.readouterr().err

    def test_unknown_option_is_refused_outside_audit_report(self, capsys):
        with pytest.raises(SystemExit):
            main.main(["check", "--bogus"])
        assert "unrecognized arguments: --bogus" in capsys.readouterr().err

    def test_run_dispatches_with_its_options(self, monkeypatch, tmp_path):
        seen = {}
        monkeypatch.setattr(main, "run", lambda name, **kw: seen.update(name=name, **kw))
        main.main(["run", "--home", str(tmp_path), "--profile", "security", "--dry-run"])
        assert seen["name"] == "security" and seen["dry_run"] and not seen["force"]
        assert seen["paths"].config_dir == tmp_path / "config"

    def test_audit_report_options_pass_through(self, monkeypatch, tmp_path):
        from trendsonar import audit_report
        seen = []
        monkeypatch.setattr(audit_report, "main", lambda argv: seen.append(argv) or 0)
        with pytest.raises(SystemExit) as exc:
            main.main(["--home", str(tmp_path), "audit-report", "--last", "3", "--details"])
        assert exc.value.code == 0
        assert seen == [["--home", str(tmp_path), "--last", "3", "--details"]]


class TestInit:
    def test_creates_a_valid_configuration(self, tmp_path, capsys):
        with pytest.raises(SystemExit) as exc:
            main.main(["init", "--home", str(tmp_path)])
        assert exc.value.code == 0
        paths = resolve(tmp_path)
        assert list_profiles(paths) == ["general-ai", "local-ai", "security"]
        assert paths.data_dir.is_dir()
        for name in list_profiles(paths):
            load_profile(name, paths)          # the copy validates as shipped
        assert not list(paths.config_dir.rglob("__pycache__"))
        assert "trendsonar check" in capsys.readouterr().out

    def test_never_overwrites_an_existing_configuration(self, tmp_path, capsys):
        paths = resolve(tmp_path)
        paths.config_dir.mkdir(parents=True)
        paths.settings_file.write_text("mine: true\n")
        with pytest.raises(SystemExit) as exc:
            main.main(["init", "--home", str(tmp_path)])
        assert exc.value.code == 1
        assert yaml.safe_load(paths.settings_file.read_text()) == {"mine": True}
        assert not paths.profiles_dir.exists()

    def test_examples_are_inside_the_package(self):
        """An installed wheel has no repository checkout: init copies from the package."""
        assert (EXAMPLES_HOME / "config" / "settings.yaml").is_file()
        assert EXAMPLES_HOME.parent.name == "trendsonar"


class TestInitSafety:
    def test_customized_profiles_without_settings_are_not_overwritten(self, tmp_path):
        paths = resolve(tmp_path)
        mine = paths.profile_dir("security") / "prompts.yaml"
        mine.parent.mkdir(parents=True)
        mine.write_text("filter: {prompt: mine}\n")
        with pytest.raises(SystemExit) as exc:
            main.main(["init", "--home", str(tmp_path)])
        assert exc.value.code == 1
        assert mine.read_text() == "filter: {prompt: mine}\n"
        assert not paths.settings_file.exists()

    def test_env_template_is_copied(self, tmp_path):
        with pytest.raises(SystemExit):
            main.main(["init", "--home", str(tmp_path)])
        template = resolve(tmp_path).config_dir / ".env.example"
        assert "EMAIL_SENDER" in template.read_text()
        assert not resolve(tmp_path).dotenv.exists()   # never a live .env
