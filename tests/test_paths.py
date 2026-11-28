"""Where configuration and data are read and written (src/trendsonar/paths.py)."""

from pathlib import Path

from trendsonar.paths import Paths, profile_paths, resolve


def _checkout(root: Path) -> Path:
    (root / "config").mkdir(parents=True)
    (root / "config" / "settings.yaml").write_text("ollama: {}\n")
    return root


class TestResolutionOrder:
    def test_explicit_home_wins_over_everything(self, tmp_path):
        home = tmp_path / "home"
        cwd = _checkout(tmp_path / "checkout")
        p = resolve(home, env={"TRENDSONAR_HOME": str(tmp_path / "env")}, cwd=cwd)
        assert (p.config_dir, p.data_dir, p.origin) == (home / "config", home / "data", "--home")

    def test_env_var_wins_over_current_directory(self, tmp_path):
        cwd = _checkout(tmp_path / "checkout")
        p = resolve(env={"TRENDSONAR_HOME": str(tmp_path / "env")}, cwd=cwd)
        assert p.config_dir == tmp_path / "env" / "config"
        assert p.origin == "TRENDSONAR_HOME"

    def test_checkout_run_in_place(self, tmp_path):
        """A checkout used as its own home (config/ and data/ at its root, git-ignored)."""
        cwd = _checkout(tmp_path / "checkout")
        p = resolve(env={}, cwd=cwd)
        assert (p.config_dir, p.data_dir) == (cwd / "config", cwd / "data")

    def test_xdg_when_nothing_else(self, tmp_path):
        env = {"XDG_CONFIG_HOME": str(tmp_path / "xc"), "XDG_DATA_HOME": str(tmp_path / "xd")}
        p = resolve(env=env, cwd=tmp_path)
        assert (p.config_dir, p.data_dir) == (tmp_path / "xc" / "trendsonar",
                                              tmp_path / "xd" / "trendsonar")
        assert p.origin == "XDG"

    def test_xdg_defaults_under_home(self, tmp_path):
        p = resolve(env={"HOME": str(tmp_path)}, cwd=tmp_path / "elsewhere")
        assert p.config_dir == tmp_path / ".config" / "trendsonar"
        assert p.data_dir == tmp_path / ".local" / "share" / "trendsonar"

    def test_missing_explicit_home_does_not_fall_back(self, tmp_path):
        """A typo in TRENDSONAR_HOME must not silently run the checkout's configuration."""
        cwd = _checkout(tmp_path / "checkout")
        p = resolve(env={"TRENDSONAR_HOME": str(tmp_path / "typo")}, cwd=cwd)
        assert p.config_dir == tmp_path / "typo" / "config"

    def test_tilde_is_expanded(self, monkeypatch, tmp_path):
        monkeypatch.setenv("HOME", str(tmp_path))
        assert resolve("~/ts", env={}).config_dir == tmp_path / "ts" / "config"


class TestLayout:
    def test_files_under_the_two_roots(self, tmp_path):
        p = Paths(tmp_path / "c", tmp_path / "d")
        assert p.settings_file == tmp_path / "c" / "settings.yaml"
        assert p.profile_dir("business") == tmp_path / "c" / "profiles" / "business"
        assert p.db("business") == tmp_path / "d" / "db" / "business.db"
        assert p.reports("business") == tmp_path / "d" / "reports" / "business"

    def test_profile_without_paths_falls_back_to_resolution(self, monkeypatch, tmp_path):
        monkeypatch.setenv("TRENDSONAR_HOME", str(tmp_path))
        assert profile_paths({"name": "x"}).data_dir == tmp_path / "data"
        attached = Paths(tmp_path / "a", tmp_path / "b")
        assert profile_paths({"paths": attached}) is attached


class TestDotenv:
    """The .env belongs to the resolved configuration, never to wherever the code lives."""

    def test_home_and_checkout_keep_it_at_the_root(self, tmp_path):
        assert resolve(tmp_path / "h", env={}).dotenv == tmp_path / "h" / ".env"
        cwd = _checkout(tmp_path / "checkout")
        assert resolve(env={}, cwd=cwd).dotenv == cwd / ".env"

    def test_xdg_keeps_it_in_the_config_folder(self, tmp_path):
        env = {"XDG_CONFIG_HOME": str(tmp_path / "xc"), "XDG_DATA_HOME": str(tmp_path / "xd")}
        assert resolve(env=env, cwd=tmp_path).dotenv == tmp_path / "xc" / "trendsonar" / ".env"

    def test_main_loads_only_the_resolved_file(self, tmp_path, monkeypatch):
        """
        Only <home>/.env is read; a .env in the current directory is ignored; a variable
        already set in the environment wins over the file (override=False).
        """
        import os
        import sys

        import pytest

        import trendsonar.main as main

        home = tmp_path / "home"
        (home / "config").mkdir(parents=True)
        (home / ".env").write_text("TS_TEST_FROM_HOME=home\nTS_TEST_PRESET=from-file\n")
        cwd = tmp_path / "cwd"
        cwd.mkdir()
        (cwd / ".env").write_text("TS_TEST_DECOY=cwd\n")
        monkeypatch.chdir(cwd)
        for var in ("TS_TEST_FROM_HOME", "TS_TEST_DECOY"):
            monkeypatch.setenv(var, "placeholder")   # registers the restore at teardown
            monkeypatch.delenv(var)
        monkeypatch.setenv("TS_TEST_PRESET", "from-shell")

        loaded = []
        real_load = main.load_dotenv
        monkeypatch.setattr(main, "load_dotenv",
                            lambda path, **kw: loaded.append(path) or real_load(path, **kw))
        monkeypatch.setattr(main, "check", lambda names, paths: 0)
        monkeypatch.setattr(sys, "argv", ["trendsonar", "check", "--home", str(home)])
        with pytest.raises(SystemExit):
            main.main()

        assert loaded == [home / ".env"]
        assert os.environ["TS_TEST_FROM_HOME"] == "home"
        assert "TS_TEST_DECOY" not in os.environ
        assert os.environ["TS_TEST_PRESET"] == "from-shell"

    def test_no_dotenv_search_at_import(self):
        """A bare load_dotenv() would walk up from the code and find a checkout's .env."""
        import inspect

        import trendsonar.main as main
        assert "load_dotenv()" not in inspect.getsource(main)
