"""
Where trendsonar reads its configuration and writes its data.

Until 2026-11, every module opened `config/…` and `data/…` relative to the current
directory: the program only worked when launched from the repository root, and the
configuration could not live anywhere but inside the code. That rules out installing the
engine once and keeping one's own profiles elsewhere — the prerequisite for publishing it.

Resolution order, first match wins:

1. an explicit home (`--home` on the CLI), then the `TRENDSONAR_HOME` environment variable:
   `<home>/config` and `<home>/data`. A home is laid out like the repository, so pointing
   it at a checkout works;
2. the current directory, if it contains `config/settings.yaml` — a checkout used as its
   own home (`/config/` and `/data/` are git-ignored), handy when working on the code;
3. the XDG base directories: `$XDG_CONFIG_HOME/trendsonar` (default `~/.config/trendsonar`)
   and `$XDG_DATA_HOME/trendsonar` (default `~/.local/share/trendsonar`).

An explicit home that does not exist is not "corrected" by falling back to the next rule:
a typo in `TRENDSONAR_HOME` must fail loudly, not silently run another configuration.

The `.env` file (SMTP credentials, optional API key) belongs to the same configuration:
`<home>/.env` for rules 1 and 2, `$XDG_CONFIG_HOME/trendsonar/.env` for rule 3. It is never
searched for elsewhere — python-dotenv's default search walks up from the code's folder and
would pick up a checkout's `.env` while the configuration comes from another home.
"""

import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

HOME_ENV_VAR = "TRENDSONAR_HOME"
# The shipped example home (config/ inside): what `trendsonar init` copies, packaged with the
# code so that it exists in an installed wheel as in a checkout.
EXAMPLES_HOME = Path(__file__).resolve().parent / "examples"
APP_DIR_NAME = "trendsonar"


@dataclass(frozen=True)
class Paths:
    config_dir: Path
    data_dir: Path
    origin: str = ""  # which rule chose these paths, for `--check` and error messages
    env_file: Path | None = None  # None: <config_dir>/.env
    # Appended to the profile name in the database and archive names: a run on the Claude
    # backend (llm.py) keeps its own data ("local-ai--claude-opus-5-5.db"), so nothing a
    # cloud model produced ever lands in the local history. "" = the profile's own data.
    data_suffix: str = ""

    @property
    def dotenv(self) -> Path:
        return self.env_file or self.config_dir / ".env"

    @property
    def settings_file(self) -> Path:
        return self.config_dir / "settings.yaml"

    @property
    def profiles_dir(self) -> Path:
        return self.config_dir / "profiles"

    def profile_dir(self, profile_name: str) -> Path:
        return self.profiles_dir / profile_name

    @property
    def db_dir(self) -> Path:
        return self.data_dir / "db"

    def db(self, profile_name: str) -> Path:
        return self.db_dir / f"{profile_name}{self.data_suffix}.db"

    def reports(self, profile_name: str) -> Path:
        return self.data_dir / "reports" / f"{profile_name}{self.data_suffix}"


def resolve(home: str | Path | None = None,
            env: Mapping[str, str] | None = None,
            cwd: Path | None = None) -> Paths:
    """Config and data directories, by the rules of the module docstring."""
    env = os.environ if env is None else env
    explicit = home or env.get(HOME_ENV_VAR)
    if explicit:
        root = Path(explicit).expanduser().resolve()
        origin = "--home" if home else HOME_ENV_VAR
        return Paths(root / "config", root / "data", origin, root / ".env")

    cwd = (cwd or Path.cwd()).resolve()
    if (cwd / "config" / "settings.yaml").is_file():
        return Paths(cwd / "config", cwd / "data", "current directory", cwd / ".env")

    user_home = Path(env.get("HOME") or Path.home())
    config_base = Path(env.get("XDG_CONFIG_HOME") or user_home / ".config")
    data_base = Path(env.get("XDG_DATA_HOME") or user_home / ".local" / "share")
    return Paths(config_base / APP_DIR_NAME, data_base / APP_DIR_NAME, "XDG")


def profile_paths(profile: dict) -> Paths:
    """
    Paths attached to a loaded profile (`load_profile` sets them). Profiles built by hand —
    in tests, mostly — have none and fall back to the default resolution.
    """
    paths = profile.get("paths")
    return paths if isinstance(paths, Paths) else resolve()
