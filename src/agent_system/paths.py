"""Where the project is, where the person stood when they typed the command, and where the data lives.

Plugin configs hold relative paths (``data/notes/notes.db``) that are resolved against the working directory when
they are opened: started from elsewhere, a process would create an empty database there. So the command line moves the
process into the project (`enter_project`) and remembers where the person was, for the paths they type.

That does not let the agent work where the person stands: the terminal and file_ops start in the project, as configured.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: The repository, by this file, not by the working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    """The config an entry point loads when none is named: AGENT_CONFIG_PATH, else the project's
    config/config.yaml -- not the working directory's: a module run from elsewhere must find the
    same file the API loads."""
    return Path(os.environ.get("AGENT_CONFIG_PATH") or PROJECT_ROOT / "config" / "config.yaml")

#: Where the process started, once it has moved away from there. None: it never did (the API, a test, anything
#: embedding this), and the working directory is where the person is.
_launch_dir: Path | None = None


def launch_dir() -> Path:
    """The directory the command was started in: what the person means by "."."""
    return _launch_dir if _launch_dir is not None else Path.cwd()


def user_path(value: str | os.PathLike[str]) -> Path:
    """A path the person typed, resolved against the directory they typed it in; an absolute one and ``~`` mean what
    they say.

    ``os.path.expanduser``, not pathlib's: that raises for a ``~name`` it cannot resolve, and ``~$notes.md``, the lock
    file Word leaves beside a document, is one.
    """
    path = Path(os.path.expanduser(str(value)))
    return path if path.is_absolute() else launch_dir() / path


def use_config(path: str) -> None:
    """``--config``: every load in this process that names no config of its own reads *path* from here on, and so do
    the processes it starts."""
    os.environ["AGENT_CONFIG_PATH"] = path


def python_path(*first: str | os.PathLike[str]) -> str:
    """PYTHONPATH for a Python that starts in a folder agents write: *first*, then this process's own. Python takes an
    empty or relative entry from the folder it starts in, ahead of its own library; here it stays where it led."""
    own = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    return os.pathsep.join([*map(str, first), *(str(launch_dir() / entry) for entry in own if entry)])


def enter_project() -> Path:
    """Run the rest of the process from the repository; return where it began.

    Called again it keeps the remembered directory: a process that stands in the project already does not move.
    """
    global _launch_dir
    if Path.cwd() != PROJECT_ROOT:
        _launch_dir = Path.cwd()
    # A config named relatively is named where the person stands. Rewritten before the move, and inherited by every
    # sub-process.
    env_config = os.environ.get("AGENT_CONFIG_PATH")
    if env_config and not Path(env_config).is_absolute():
        os.environ["AGENT_CONFIG_PATH"] = str(user_path(env_config))
    if not (PROJECT_ROOT / "config").is_dir():
        # Installed, not checked out: parents[2] points into the environment, and data/ would land in site-packages.
        logger.warning("No project at %s -- running from %s, as before",
                       PROJECT_ROOT, launch_dir())
        return launch_dir()
    started_in = launch_dir()
    os.chdir(PROJECT_ROOT)
    return started_in


# The data directory: everything the system keeps lives under one, written as "data/..." in code and configuration.
#   AGENT_DATA_DIR (environment)  >  paths.data_dir (config.yaml, local.yaml)  >  data
# A relative setting is relative to the project. With nothing set, a data path stays the relative "data/...",
# resolved against the working directory (tests that chdir into a temporary directory rely on it).

DATA_DIR_ENV = "AGENT_DATA_DIR"
#: Set by the test suite (conftest.py): os.pathsep-separated real data directories that test runs refuse to use.
FORBID_DATA_DIRS_ENV = "AGENT_TEST_FORBID_DATA_DIRS"

_UNREAD = object()
#: ``paths.data_dir`` of the configuration this process runs with: set by the first load_settings, or read from the
#: config on first use where nothing has loaded yet (a load still overrides that).
_config_data_dir: object = _UNREAD
#: Whether a load_settings has recorded the setting. Only the first one does.
_settled = False


def _refuse_forbidden_data_dir(path: Path) -> Path:
    """In tests (FORBID_DATA_DIRS_ENV set by conftest.py), refuse any configured data directory inside a real one."""
    raw = os.environ.get(FORBID_DATA_DIRS_ENV, "").strip()
    if not raw:
        return path
    resolved = path.resolve()
    for item in raw.split(os.pathsep):
        if not item.strip():
            continue
        forbidden = Path(item).resolve()
        if resolved == forbidden or forbidden in resolved.parents:
            raise RuntimeError(
                f"Refusing to use real data directory {resolved} during tests; "
                f"set {DATA_DIR_ENV} to an isolated temporary directory.")
    return path


def set_config_data_dir(value: str | None) -> None:
    """Record ``paths.data_dir`` of the configuration the process runs with. The first load decides: a later one may
    read another config than the process was started with, and a reload would move only what opens its files anew."""
    global _config_data_dir, _settled
    if _settled:
        return
    text = "" if value is None else str(value).strip()
    _config_data_dir = text or None
    _settled = True


def configured_data_dir() -> Path | None:
    """The data directory if one is configured; None means the default, ``data``. Ask on every use, not at import:
    ``--config`` may not be parsed yet then."""
    global _config_data_dir
    value = os.environ.get(DATA_DIR_ENV, "").strip()
    if not value:
        if _config_data_dir is _UNREAD:
            # imported here: settings imports this module. Not settled: the load that follows may name another config.
            from agent_system.config.settings import master_data_dir
            _config_data_dir = (master_data_dir() or "").strip() or None
        value = _config_data_dir  # type: ignore[assignment]
    if not value:
        return None
    path = Path(os.path.expanduser(str(value)))
    resolved = path if path.is_absolute() else PROJECT_ROOT / path
    return _refuse_forbidden_data_dir(resolved)


def data_path(*parts: str) -> Path:
    """A path in the data directory: ``data_path("notes", "notes.db")``.

    Relative (``data/notes/notes.db``) when nothing is configured. Where the working directory must not matter, join it
    onto PROJECT_ROOT: a configured directory is absolute and wins that join.
    """
    root = configured_data_dir()
    return (root if root is not None else Path("data")).joinpath(*parts)


def _names_data(value: str) -> bool:
    """Is ``value`` a relative path whose first part is ``data``?"""
    if "\n" in value:
        return False
    path = Path(value)
    return not path.is_absolute() and path.parts[:1] == ("data",)


def resolve_data_path(value: str | os.PathLike[str]) -> Path:
    """A path from configuration, the environment or a database row: ``data/...`` lands in the data directory,
    anything else is returned as it is. Applying it twice changes nothing."""
    path = Path(value)
    if _names_data(str(value)):
        return data_path(*path.parts[1:])
    return path


def relocate_data_paths(value: Any) -> Any:
    """``value``, read from YAML, with every relative ``data/...`` string moved into the data directory. A moved path
    keeps forward slashes and a trailing one: an allowlist entry ``data/workspace/`` must not admit ``workspace2``."""
    if configured_data_dir() is None:
        return value
    return _relocate(value)


def _relocate(value: Any) -> Any:
    if isinstance(value, str):
        if not _names_data(value):
            return value
        moved = resolve_data_path(value).as_posix()
        return moved + "/" if value.endswith(("/", "\\")) else moved
    if isinstance(value, dict):
        return {key: _relocate(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_relocate(item) for item in value]
    return value
