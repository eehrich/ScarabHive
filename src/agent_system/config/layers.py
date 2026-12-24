"""The files a configuration is read from and how they stack: the master config, the includes it
names (by path or by glob), and this machine's local layer over both -- which sections each may set,
how a file's sections go over what came before, and where a relative path written in them points.

read_layers gives load_settings the stacked result; ${VAR} expansion, the data directory,
inheritance and validation are its own steps (settings.py). The pieces that read one section or
list the files without a full load (master_section, config_files) serve the processes and panels
that need only that.
"""
from __future__ import annotations

import copy
import glob as glob_module
import os
import time
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Iterator, Optional

import yaml

from agent_system.paths import PROJECT_ROOT
from agent_system.utils import yaml_io

from .environment import text_encoding
from .loader_log import logger
from .merging import overlay_section
from .models import strip_empty_yaml_keys



def master_path(config_path: Optional[str] = None) -> Path:
    """The master config a load reads: *config_path*, else AGENT_CONFIG_PATH, else config/config.yaml
    relative to the working directory."""
    return Path(config_path or os.environ.get("AGENT_CONFIG_PATH") or "config/config.yaml")


def is_default_master(cfg_path: Path) -> bool:
    """Whether *cfg_path* is the config a start takes unnamed -- the only one that may be missing (an installed package
    has no project folder). A named one that is not there is a mistyped path."""
    return cfg_path.absolute() in (Path("config/config.yaml").absolute(), PROJECT_ROOT / "config" / "config.yaml")


def read_master(cfg_path: Path) -> dict:
    """The master config as parsed, {} where it is empty. Raises where it does not read or parse, or is no mapping."""
    master = yaml_io.safe_load(read_config_text(cfg_path)) or {}
    if not isinstance(master, dict):
        raise ValueError(f"{cfg_path} is not a mapping")
    return master


def _include_entries(master: dict) -> list:
    """The master's `includes` (or `files`) as written, without its empty items; a single name is a list of one."""
    includes = master.get("includes") or master.get("files") or []
    return [entry for entry in (includes if isinstance(includes, list) else [includes]) if entry is not None]


def _is_pattern(entry: str) -> bool:
    return any(char in entry for char in "*?[")


def _resolve_relative_paths(data: dict, base_dir: Path) -> dict:
    """Every ``system_template`` in *data* that starts with ``./`` or ``../`` made absolute, in place: such a path is
    relative to *base_dir*, the folder of the file that names it (a plugin's agents beside its prompts)."""
    PATH_KEYS = {"system_template"}

    def _walk(obj: object) -> object:
        if isinstance(obj, dict):
            for key, value in obj.items():
                if key in PATH_KEYS and isinstance(value, str) and (value.startswith("./") or value.startswith("../")):
                    resolved = str((base_dir / value).resolve())
                    obj[key] = resolved
                else:
                    _walk(value)
        elif isinstance(obj, list):
            for item in obj:
                _walk(item)
        return obj

    return _walk(data)  # type: ignore[return-value]


def _expand_includes(master: dict, cfg_path: Path) -> list[str]:
    """The master config's `includes` (or `files`), globs expanded, relative to the config directory; the matches of
    an absolute pattern stay absolute. A pattern that matches nothing stays in the list. ValueError for an entry that
    is no file name."""
    expanded: list[str] = []
    for inc in _include_entries(master):
        if not isinstance(inc, str):
            raise ValueError(f"{cfg_path}: {inc!r} under includes is no file name")
        # root_dir, not joined onto the pattern: a bracket in the folder's own name would be read as a pattern
        matches = sorted(str(Path(m)) for m in glob_module.glob(inc, root_dir=cfg_path.parent)) if _is_pattern(inc) else []
        expanded.extend(matches or [inc])
    return expanded


#: What an include cannot set: the data directory and the signing key are read from the master and the local layer
#: alone (master_data_dir, plugins/setup/status.py), and an include's includes are not followed.
MASTER_ONLY_SECTIONS = ("paths", "auth", "includes", "files")

#: What of auth an include may set after all: the route rules (config/security.yaml). Only an include the master
#: names by its own path, never one a glob matched -- the globs take in every plugin's agents/*.yaml, and a plugin
#: must not open routes by shipping a file. The rest of auth (enabled, the signing key, ...) stays the master's.
AUTH_RULE_SECTIONS = ("endpoint_security", "llm_security", "plugin_security")

#: This machine's own layer beside the master config, never in the repository (.gitignore). Read after every
#: include, so it wins, and -- unlike an include -- it may set auth and paths too: the Setup panel and the install
#: scripts point auth.secret_key at the machine's own key here, never in a tracked file.
LOCAL_CONFIG = "local.yaml"

#: A layer of this process's own, over the local one, for as long as it is set -- never on disk: what an eval
#: suite's runs are measured under (agent_eval's suite ``config:``), in its runner and in each of its runs. Laid
#: as the local layer is, section by section; the includes stay the master's.
process_layer: dict = {}


def local_layer(cfg_path: Path) -> dict:
    """The local layer beside *cfg_path*; {} where there is none. Raises ValueError where it is there and does not
    load: it names this machine's own signing key, and a start without it would sign with the public one."""
    path = cfg_path.parent / LOCAL_CONFIG
    if not path.is_file() and path.resolve() not in _PENDING.get():
        return {}
    try:
        return _sections(yaml_io.safe_load(local_text(path)) or {})
    except (OSError, ValueError, yaml.YAMLError) as error:  # ValueError: no text, or a wrong shape
        raise ValueError(f"Config file {path} does not load: {error}") from error


#: The maps of named entries that several files fill together, per section.
ENTRY_MAPS = {"plugins": ("servers",), "llm_system": ("models", "profiles"), "external_servers": ("remote_servers",)}


def _sections(part: Any) -> dict:
    """What a file under or over others sets. A section, an entry map or a key in hooks with every line commented out
    -- a null -- sets nothing: taken as a value, it deleted what the files before it hold. ValueError for a file or an
    entry map that is no mapping."""
    if not isinstance(part, dict):
        raise ValueError("not a mapping")
    sections = {key: value for key, value in part.items() if value is not None}
    if isinstance(sections.get("hooks"), dict):
        sections["hooks"] = strip_empty_yaml_keys(sections["hooks"])
    for section, maps in ENTRY_MAPS.items():
        block = sections.get(section)
        if not isinstance(block, dict):
            continue
        for name in maps:
            if not isinstance(block.get(name), (dict, type(None))):
                raise ValueError(f"{section}.{name} is no mapping")
        sections[section] = {key: value for key, value in block.items() if value is not None or key not in maps}
    return sections


def read_config_text(path: Path) -> str:
    """A config file as text -- the master, an include, the local layer alike: UTF-8, with a BOM or without, or
    UTF-16 with one -- what PowerShell 5.1's `>` writes, which the install guide has the reader do. Read through
    read_config_bytes. Raises OSError, or UnicodeDecodeError (a ValueError)."""
    data = read_config_bytes(path)
    return data.decode(text_encoding(data))


#: A file of the local layer as text (the name its callers know): read_config_text.
local_text = read_config_text


#: Files read as if they held other bytes, in this context only: what a write would leave, judged before it is made.
_PENDING: ContextVar[dict[Path, bytes]] = ContextVar("pending_config_files", default={})


@contextmanager
def pending(files: dict[Path, bytes]) -> Iterator[None]:
    """Read *files* as holding these bytes (a file not there yet as being there) inside the block, in this thread or
    task only: a dry run loads the configuration a change would leave without touching a file another process
    reads."""
    token = _PENDING.set({**_PENDING.get(), **{path.resolve(): data for path, data in files.items()}})
    try:
        yield
    finally:
        _PENDING.reset(token)


def read_config_bytes(path: Path) -> bytes:
    """A config file's bytes. Windows refuses a read while another process replaces the file (os.replace: the Agent
    Editor saving, the Setup panel writing): tried again for up to a second before it counts as unreadable -- a file
    the master names fails the start then. A denial that lasts (POSIX rights) costs that second."""
    held = _PENDING.get()
    if held and path.resolve() in held:
        return held[path.resolve()]
    for attempt in range(20):
        try:
            return path.read_bytes()
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)
    raise AssertionError("unreachable")


def master_section(cfg_path: Path, name: str, default: Any = None) -> Any:
    """Section *name* (auth, paths) as a start takes it: the master's, the local layer's over it; *default* where
    neither names it. A null in the master stays null, which fails the start as it fails this caller. Raises where
    the master does not load or is no mapping."""
    master = read_master(cfg_path)
    local = local_layer(cfg_path)  # a null section there sets nothing
    if name not in local:
        return master.get(name, default)
    return overlay_section(master.get(name), local[name])


def _named_includes(master: dict) -> set[str]:
    """The includes the master names by their own path, not by a glob."""
    return {inc for inc in _include_entries(master) if isinstance(inc, str) and not _is_pattern(inc)}


def _merge_auth_rules(data: dict, section: dict, source: str, master_name: str) -> None:
    """The route rules of an include the master names, over the master's (AUTH_RULE_SECTIONS); every other key of
    its auth section is refused by name."""
    refused = sorted(str(key) for key in section if key not in AUTH_RULE_SECTIONS)
    if refused:
        logger.warning("%s: auth.%s is read from %s only -- ignored here (an include sets only %s)", source,
                       ", auth.".join(refused), master_name, ", ".join(AUTH_RULE_SECTIONS))
    auth = data.get("auth")
    auth = dict(auth) if isinstance(auth, dict) else {}
    for key in AUTH_RULE_SECTIONS:
        if section.get(key) is None:
            continue  # absent, or every line commented out: sets nothing
        auth[key] = overlay_section(auth.get(key), section[key])
    data["auth"] = auth


def config_files(config_path: Optional[str] = None) -> list[Path]:
    """The files `load_settings` reads, in its order: the master config, every include that exists, the local layer."""
    cfg_path = master_path(config_path)
    if not cfg_path.exists():
        return []
    master = read_master(cfg_path)
    local = cfg_path.parent / LOCAL_CONFIG
    included = (Path(inc) if Path(inc).is_absolute() else cfg_path.parent / inc
                for inc in _expand_includes(master, cfg_path))
    return [cfg_path, *(path for path in included if path.exists() and not _is_local(path, local)),
            *([local] if local.is_file() else [])]


def _is_local(path: Path, local: Path) -> bool:
    return path.resolve() == local.resolve()


def read_layers(cfg_path: Path, skipped: Optional[dict[str, str]] = None) -> dict:
    """The master config at *cfg_path* (which exists), every include over it and the local layer over
    those, each section merged as the files stack: what load_settings goes on to expand and validate.
    Raises where the master, a file it names by path, or the local layer does not load. A file a glob
    matched is left out then, logged, and put into *skipped* with the reason."""
    try:
        master = read_master(cfg_path)
    except yaml.YAMLError as e:
        logger.error(f"YAML syntax error in config file '{cfg_path}': {e}")
        raise ValueError(f"Failed to parse configuration file '{cfg_path}': {e}") from e
    except Exception as e:
        logger.error(f"Failed to read config file '{cfg_path}': {e}")
        raise

    # Its ./ paths are relative to it, as an include's are to the include.
    data = dict(master)
    if "includes" in data:
        data["includes"] = _include_entries(master)
    _resolve_relative_paths(data, cfg_path.parent)

    named = _named_includes(master)
    local_path = cfg_path.parent / LOCAL_CONFIG
    for inc in _expand_includes(master, cfg_path):
        inc_path = cfg_path.parent / inc  # an absolute one stays as it is
        if _is_local(inc_path, local_path):
            continue  # it comes last, below, and may be missing, whether the master names it or not
        if not inc_path.exists():
            if inc in named:
                # The route rules (security.yaml) are such a file: without them every plugin panel is open to any user.
                raise ValueError(f"Included configuration file '{inc_path}' is named in {cfg_path.name} but missing")
            continue
        try:
            part = _sections(yaml_io.safe_load(read_config_text(inc_path)) or {})
            _resolve_relative_paths(part, inc_path.parent)
            data = _with_include(data, part, inc_path.name, inc in named, cfg_path.name)
        except Exception as e:
            kind = "YAML syntax error in" if isinstance(e, yaml.YAMLError) else "Failed to load"
            problem = f"{kind} included config file '{inc_path}': {e}"
            if inc in named:
                raise ValueError(problem) from e
            logger.error("%s -- the file is skipped", problem)
            if skipped is not None:
                skipped[str(inc_path)] = problem

    # This machine's own layer, over everything: every section but another include list.
    local = local_layer(cfg_path)
    _resolve_relative_paths(local, cfg_path.parent)
    for layer, name in ((local, LOCAL_CONFIG), (copy.deepcopy(process_layer), "this process's layer")):
        for key, value in layer.items():
            if key in ("includes", "files"):
                logger.warning("%s: '%s' is read from %s only -- ignored here", name, key, cfg_path.name)
                continue
            if key == "processes" and layer is not local:
                value = _without_sandbox(value, name, cfg_path.name)
            data[key] = overlay_section(data.get(key), value)
    return data


def _without_sandbox(section: Any, source: str, master_name: str) -> Any:
    """*section* (processes) without ``sandbox``: only the master and the local layer set it, as
    process_sandbox.configured_default reads it -- a plugin's file or an eval suite must not turn the
    terminals' confinement off, nor make the loaded config show a value no terminal uses."""
    if not (isinstance(section, dict) and "sandbox" in section):
        return section
    logger.warning("%s: 'processes.sandbox' is read from %s only -- ignored here", source, master_name)
    return {k: v for k, v in section.items() if k != "sandbox"}


def _with_include(data: dict, part: dict, source: str, is_named: bool, master_name: str) -> dict:
    """*data* with one include's sections over it, each merged into what came before. The master's own sections are
    refused by name -- auth's route rules excepted, in a file the master names by its path. Raises on a section of the
    wrong shape; *data* is untouched then."""
    data = dict(data)
    if stray := [key for key in ENTRY_MAPS["llm_system"] if key in part]:
        logger.warning("%s: %s at the top level of the file is read by nothing: it belongs under llm_system:", source,
                       " and ".join(stray))
    for key, value in part.items():
        if key == "auth" and is_named and isinstance(value, dict):
            _merge_auth_rules(data, value, source, master_name)
        elif key in MASTER_ONLY_SECTIONS:
            logger.warning("%s: '%s' is read from %s only -- ignored here", source, key, master_name)
        else:
            if key == "processes":
                value = _without_sandbox(value, source, master_name)
            if isinstance(data.get(key), dict) and not isinstance(value, dict):
                raise ValueError(f"{key} is no mapping")
            data[key] = overlay_section(data.get(key), value)
    return data


def resolve_discovery_dirs(data: dict, cfg_path: Path) -> None:
    """plugins.plugin_dirs and skills.skill_dirs as absolute paths, in place (_resolve_dir_list).
    *cfg_path* exists."""
    base_dir = cfg_path.parent
    # repository root is assumed to be parent of the config dir
    repo_root = cfg_path.parent.parent if cfg_path.parent.parent.exists() else base_dir
    try:
        _resolve_dir_list(data, "plugins", "plugin_dirs", base_dir, repo_root, expand=True)   # plugins.plugin_dirs
        _resolve_dir_list(data, "skills", "skill_dirs", base_dir, repo_root)     # skills.skill_dirs
    except Exception:
        # Conservative: if resolution fails for any reason, keep original values --
        # but say so: an unexpanded "src/plugins*" discovers no plugin at all.
        logger.warning("Resolving plugin_dirs/skill_dirs failed; kept as written", exc_info=True)


def _rooted(entry: str, base_dir: Path, repo_root: Path) -> str:
    """*entry* as an absolute path: below the config folder where it is there, else below the repository (`src/...`).
    A pattern stays one, below the folder it matches in; the folder is resolved, not the pattern -- a relative one
    would move with the working directory."""
    if Path(entry).is_absolute():
        return entry
    if _is_pattern(entry):
        base, repo = (str(root.resolve() / entry) for root in (base_dir, repo_root))
        return base if glob_module.glob(base, recursive=True) else repo
    base_path, repo_path = ((root / entry).resolve() for root in (base_dir, repo_root))
    return str(base_path if base_path.exists() or not repo_path.exists() else repo_path)


def _package_dirs(pattern: str, where: str) -> list[str]:
    """The directories *pattern* matches whose name can be a package's, sorted."""
    matches = [m for m in sorted(glob_module.glob(pattern)) if Path(m).is_dir() and Path(m).name.isidentifier()]
    if not matches:
        logger.warning(f"{where}: {pattern} matches no directory")
    return matches


def _resolve_dir_list(data: dict, block_key: str, list_key: str, base_dir: Path, repo_root: Path,
                      expand: bool = False) -> None:
    """The entries of <block_key>.<list_key> as absolute paths, in place. With ``expand`` a wildcard entry becomes the
    directories it matches: every reader of plugin_dirs takes its entries as package roots, and ``src/plugins*`` then
    names roots a checkout may or may not carry. Without, the pattern stays: skill discovery expands it."""
    block = data.get(block_key)
    entries = block.get(list_key) if isinstance(block, dict) else None
    if not isinstance(entries, list):
        return
    resolved: list = []
    for entry in entries:
        if not (isinstance(entry, str) and entry):
            resolved.append(entry)
        elif expand and _is_pattern(entry):
            resolved.extend(_package_dirs(_rooted(entry, base_dir, repo_root), f"{block_key}.{list_key}"))
        else:
            resolved.append(_rooted(entry, base_dir, repo_root))
    block[list_key] = resolved
