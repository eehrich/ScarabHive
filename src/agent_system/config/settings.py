"""The configuration of a process: the YAML files stacked, ``${VAR}`` filled in from the environment, validated
into an AgentSystemConfig. The environment decides nothing else -- a value written in a file stands.

The entry points are here -- load_settings, preview_settings, get_tool_server_config,
master_data_dir -- and the steps they take are in the modules beside it:

- environment.py  -- the secrets files read into the environment; ${VAR} expansion
- layers.py       -- the master config, its includes and the local layer: which file
                     may set what, and how their sections stack
- merging.py      -- deep_merge for stacking files, _deep_merge_dict and the +/! list
                     syntax for inheritance
- inheritance.py  -- ``extends`` between model entries, ``type`` between server entries
- llm_checks.py   -- the loud but not fatal reports on agents' llm_params and chains
- loader_log.py   -- the one logger of all of them

What other modules and tests import from here stays importable from here (__all__).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Collection, Mapping, Optional, Sequence

import yaml

from agent_system import process_limits
from agent_system.paths import relocate_data_paths, set_config_data_dir

from . import environment
from .environment import (LOCAL_SECRETS, SECRETS_FROM_FILE_ENV, _ENV_PLACEHOLDER, _load_secrets_file,
                          _read_secrets_file, _secrets_file_entries, environment_at_restart, environment_takes,
                          expand_env, secrets_files, set_before_local_env, set_by_the_environment, take_secret,
                          without_file_secrets)
from .fixed_vars import fill_entry
from .inheritance import (CircularInheritanceError, _forget_known_plugin_types, _known_plugin_types, _overlaid,
                          _resolve_model_inheritance, _resolve_server_inheritance)
from .layers import (AUTH_RULE_SECTIONS, LOCAL_CONFIG, MASTER_ONLY_SECTIONS, _expand_includes, config_files,
                     is_default_master, local_text, master_path, master_section, read_layers, read_master,
                     resolve_discovery_dirs)
from .llm_checks import (_report_dropped_llm_params, _report_unknown_llm_profiles, _reported_stale_llm_params,
                         _warn_stale_llm_params)
from .loader_log import flush_deferred_config_errors, logger
from .merging import _deep_merge_dict
from .models import AgentSystemConfig, ToolServerConfig

__all__ = [
    # the loader's own
    "load_settings", "preview_settings", "get_tool_server_config", "default_agent_name", "master_data_dir",
    "AUTH_REQUIRED_ENV", "AUTH_REQUIRED_BY_WAKER",
    # environment.py
    "LOCAL_SECRETS", "SECRETS_FROM_FILE_ENV", "_ENV_PLACEHOLDER", "_load_secrets_file", "_read_secrets_file",
    "_secrets_file_entries", "environment_at_restart", "environment_takes", "secrets_files",
    "set_before_local_env", "set_by_the_environment", "take_secret", "without_file_secrets",
    # layers.py
    "AUTH_RULE_SECTIONS", "LOCAL_CONFIG", "MASTER_ONLY_SECTIONS", "_expand_includes", "config_files", "local_text",
    "master_section",
    # merging.py, inheritance.py, llm_checks.py, loader_log.py
    "_deep_merge_dict", "_known_plugin_types", "_resolve_model_inheritance", "_resolve_server_inheritance",
    "_report_unknown_llm_profiles", "_reported_stale_llm_params", "flush_deferred_config_errors",
    # models
    "AgentSystemConfig",
]


def master_data_dir(config_path: Optional[str] = None) -> Optional[str]:
    """``paths.data_dir`` as a start takes it, for a process that never loads settings.

    Only the master and the local layer can set it: the loader takes this
    section from those alone. Credentials are loaded and ``${VAR}`` expanded
    first, so the value is what load_settings would see. Where the local layer
    does not load, the master's own value stands; None where the master does not
    either: what is broken must not hide the sessions.
    """
    cfg_path = master_path(config_path)
    if not cfg_path.exists():
        return None
    for path in secrets_files(cfg_path):
        _load_secrets_file(path)
    section = None
    for read in (lambda: master_section(cfg_path, "paths"), lambda: read_master(cfg_path).get("paths")):
        try:
            section = read()
            break
        except (OSError, ValueError, yaml.YAMLError) as e:
            logger.warning("Looking for the data directory of %s: %s", cfg_path, e)
    value = section.get("data_dir") if isinstance(section, dict) else None
    return expand_env(str(value)) if value is not None else None


#: In the environment of a run a process that enforces authentication woke (core/session_presence.spawn_wake), and
#: of every run that run wakes in turn. The run loads its config with auth on, whatever the disk says by now: it acts
#: for a user of that API and judges them as the API does -- which enforces what it started with until a restart.
#: Tighten only: whoever sets it makes a process stricter, never looser.
AUTH_REQUIRED_ENV = "HIVE_AUTH_REQUIRED"
#: Whether this process is such a run. Taken out of the environment on import: what the run starts otherwise -- a
#: terminal command, a test run, an API of its own -- loads its config as the disk says; its wakes get it back.
AUTH_REQUIRED_BY_WAKER = os.environ.pop(AUTH_REQUIRED_ENV, None) == "1"


def load_settings(config_path: Optional[str] = None, *, reload: bool = False,
                  skipped_before: Collection[str] = ()) -> AgentSystemConfig:
    """The config at *config_path* (default: AGENT_CONFIG_PATH, else config/config.yaml) as a start takes it, recorded
    as this process's: the credentials of its secrets files go into the environment, its data directory and its user
    database are the process's from now on.

    Raises FileNotFoundError where a named config is not there -- only the default one may be missing -- and what is
    wrong with a file that does not load; one a glob of the includes matched is left out and logged instead.

    With *reload*, for a process that runs: every file has to load, the default config and the secrets files included,
    since what is left out would be gone from under a running server -- all but *skipped_before*, the files the running
    config was loaded without. What the secrets files changed is taken over only once the config has loaded; a key taken
    out of them keeps its value until a restart.
    """
    _forget_known_plugin_types()
    _reported_stale_llm_params.clear()  # what is still wrong is reported again

    cfg_path = _checked_master(config_path, required=reload)
    environ = None
    if reload:
        environ = {**os.environ, **environment_at_restart(str(cfg_path), remember=False, strict=True)}
    else:
        # before the ${VAR} expansion, which takes the credentials from the environment
        for secrets_path in secrets_files(cfg_path):
            _load_secrets_file(secrets_path)

    skipped: dict[str, str] = {}
    data = _expanded(cfg_path, environ, skipped)
    if reload and (lost := [why for file, why in skipped.items() if file not in skipped_before]):
        raise ValueError("; ".join(lost))

    # One data directory for every path the configuration names under data/ (paths.py). Recorded first, since the move
    # in _validated resolves against it.
    section = data.get("paths")
    set_config_data_dir(section.get("data_dir") if isinstance(section, dict) else None)

    cfg = _validated(data, cfg_path, skipped)
    if environ is not None:
        secrets_files(cfg_path, remember=True)
        _take_over_secrets(environ)
    if not reload:  # all wait for the restart; until then the running paths stay the private ones
        environment.user_store = cfg.auth.database_path
        environment.session_archive = str(cfg.session_archive.archive_path or "")
        process_limits.use_loaded(cfg.processes.memory_limit_gb)
    return cfg


def preview_settings(config_path: Optional[str] = None) -> AgentSystemConfig:
    """The config at *config_path* as a start now would load it, without a trace in this process: no credential goes
    into the environment, no path is recorded. For judging an edit, or for looking up one entry."""
    cfg_path = _checked_master(config_path)
    skipped: dict[str, str] = {}
    environ = environment_at_restart(str(cfg_path), remember=False)
    return _validated(_expanded(cfg_path, environ, skipped), cfg_path, skipped)


def _checked_master(config_path: Optional[str], required: bool = False) -> Path:
    cfg_path = master_path(config_path)
    if not cfg_path.exists():
        if required or not is_default_master(cfg_path):
            raise FileNotFoundError(f"Config file {cfg_path.absolute()} does not exist")
        logger.warning("No config file %s: starting on the built-in defaults, without plugins, models or "
                       "authentication", cfg_path)
    return cfg_path


def _expanded(cfg_path: Path, environ: Optional[dict[str, str]], skipped: dict[str, str]) -> dict:
    """The files of the config stacked, ``${VAR}`` filled in from *environ* (None: this process's environment)."""
    missing: set[str] = set()
    data = expand_env(read_layers(cfg_path, skipped) if cfg_path.exists() else {}, missing, environ)
    if missing:
        logger.warning(
            "Config references %d unset variable(s): %s — the values are empty. "
            "Enter them in the Setup panel, or in %s (template: secrets.env.example), "
            "or set them in the environment.",
            len(missing), ", ".join(sorted(missing)), cfg_path.parent / LOCAL_SECRETS)
    return data


def _validated(data: dict, cfg_path: Path, skipped: dict[str, str]) -> AgentSystemConfig:
    """The config object of the expanded *data*: its paths resolved, model inheritance applied, its checks reported."""
    # The paths section itself stays as written: `data_dir: data/x` would otherwise be read as a path inside itself.
    data = {key: value if key == "paths" else relocate_data_paths(value)
            for key, value in data.items()}
    if cfg_path.exists():
        resolve_discovery_dirs(data, cfg_path)
    _resolve_model_inheritance(data)
    try:
        cfg = AgentSystemConfig.model_validate(
            data, context={"drop_stale_llm_params": True})
    except Exception as e:
        logger.error(f"Configuration validation failed: {e}")
        raise
    cfg._source_path = str(cfg_path)
    cfg._skipped_files = skipped
    if AUTH_REQUIRED_BY_WAKER:
        cfg.auth.enabled = True  # a woken run judges its user as the API that woke it does
    _report_dropped_llm_params(data, cfg)
    _report_unknown_llm_profiles(cfg)
    return cfg


def _take_over_secrets(environ: Mapping[str, str]) -> None:
    """Put into this process's environment what the secrets files hold by now and it does not: the names of *environ*
    that are new or have another value."""
    changed = [(name, value) for name, value in environ.items() if os.environ.get(name) != value]
    for name, value in changed:
        take_secret(name, value)
    if changed:
        logger.info("Took %d new or changed credential(s) from the secrets files", len(changed))


_reported_shadowed: set[tuple[str, str]] = set()


def _report_shadowed_template_vars(server_name: str, server_config: ToolServerConfig, fixed: dict) -> None:
    """Warn, once per name, of a template variable the entry itself sets for a name it also fixes: the fixed value
    stands -- a layer that set it before the name was fixed (config/local.yaml) changes nothing any more."""
    own = (server_config.model_dump(exclude_unset=True).get("agent_config") or {}).get("template_vars") or {}
    for name in sorted(set(own) & set(fixed)):
        if own[name] != fixed[name] and (server_name, name) not in _reported_shadowed:
            _reported_shadowed.add((server_name, name))
            logger.warning("%s: template_vars.%s=%r has no effect, the agent fixes it as %r -- set fixed_vars.%s "
                           "instead", server_name, name, own[name], fixed[name], name)


def default_agent_name(config: Any) -> Optional[str]:
    """The agent a run without a name starts on: ``default_agent`` of the config, else the server ``basic_agent`` where
    one is enabled. None: there is none, a name has to be given."""
    if named := getattr(config, "default_agent", None):
        return named
    servers = getattr(getattr(config, "plugins", None), "servers", None) or {}
    return "basic_agent" if getattr(servers.get("basic_agent"), "enabled", False) else None


def get_tool_server_config(server_name: str, config: Optional[AgentSystemConfig] = None, *,
                           overlays: Optional[Mapping[str, Sequence[dict]]] = None) -> Optional[ToolServerConfig]:
    """The merged entry of *server_name*: plugins.default_config, over it the servers its ``type:`` chain names, the
    entry itself last (docs/config_based_agents.md). None where there is no such server.

    Args:
        config: None loads the default one.
        overlays: agent_config overlays per server name, each a layer right over that server's own entry
            (its heirs inherit it, ``key: null`` removes a key) -- an eval arm's change to an agent.
    """
    from .models import ToolServerConfig
    
    if config is None:
        config = load_settings()
    
    if not config.plugins:
        return None
    
    server_config = config.plugins.servers.get(server_name)
    if server_config is None:
        return None
    
    # The base layer, with the model's defaults -- except its metadata: a dumped visibility "private" would read as
    # named on every server and hide the plugin manifest's (ServerDecl.visibility).
    default_config_dict = config.plugins.default_config.model_dump()
    if config.plugins.default_config.metadata is not None:
        default_config_dict["metadata"] = config.plugins.default_config.metadata.model_dump(exclude_unset=True)
    
    def resolve(fixed: Optional[dict]) -> dict:
        base = fill_entry(default_config_dict, fixed)
        try:
            return _resolve_server_inheritance(server_name, config, fixed=fixed, overlays=overlays, base=base)[1]
        except CircularInheritanceError as e:   # any other error -- a fill, a list mixing syntaxes -- is the caller's
            if fixed is None:   # the second pass meets it again
                logger.error("Failed to resolve inheritance for '%s': %s", server_name, e)
            own = fill_entry(server_config.model_dump(exclude_unset=True), fixed)
            return _overlaid(server_name, _deep_merge_dict(base, own, server_name), fixed, overlays)

    merged_config = resolve(None)
    # The fixed_vars the chain ends with, filled into every layer before it is merged: a child's values in the text
    # its parent wrote, and its "!coder_okf/*" meets that text filled (config/fixed_vars.py).
    fixed = (merged_config.get("agent_config") or {}).get("fixed_vars")
    if fixed:
        merged_config = resolve(fixed)
        # A name it fixes is no template variable of it, whatever a parent made it: a session never holds it.
        agent_config = merged_config["agent_config"]
        if isinstance(agent_config.get("template_vars"), dict):
            _report_shadowed_template_vars(server_name, server_config, fixed)
            merged_config["agent_config"] = {**agent_config, "template_vars": {
                name: value for name, value in agent_config["template_vars"].items() if name not in fixed}}

    # As tolerant as the config load: a profile key that is stale only after inheritance (the child sets the chains and
    # inherits the params) is dropped and named, not raised.
    final = ToolServerConfig.model_validate(
        merged_config, context={"drop_stale_llm_params": True})
    _warn_stale_llm_params(
        server_name, (merged_config.get("agent_config") or {}).get("llm_params"),
        getattr(final, "agent_config", None))
    return final
