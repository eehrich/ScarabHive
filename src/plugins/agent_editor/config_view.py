"""What the editor shows of the loaded configuration: placeholders and masked secrets, the plugin catalog,
resolving an entry against its parents, the sub-agent manager's lists, and the `Snapshot` of one load."""
from __future__ import annotations

import hashlib
import logging
import math
import os
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping, Optional

from agent_system.auth.agent_access import agent_allowed, manager_lists
from agent_system.config.environment import ENV_PLACEHOLDER
from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.config.settings import _known_plugin_types, get_tool_server_config, load_settings
from agent_system.plugins.catalog import PluginCatalog

logger = logging.getLogger(__name__)


#: The loader's `${NAME}` expansion.
PLACEHOLDER = ENV_PLACEHOLDER


#: The plugin type of the sub-agent manager.
MANAGER_TYPE = "sub_agent_manager"


#: Values shorter than this are masked only where they are the whole string.
MIN_MASKED_LENGTH = 8


def placeholders(value: Any) -> set[str]:
    """The `${NAME}` names anywhere in `value` (strings, lists, mappings)."""
    if isinstance(value, str):
        return set(PLACEHOLDER.findall(value))
    if isinstance(value, dict):
        return set().union(*(placeholders(item) for item in value.values()))
    if isinstance(value, (list, tuple)):
        return set().union(*(placeholders(item) for item in value))
    return set()


def hide_environment(text: str, names: set[str], environ: Mapping[str, str] = os.environ) -> str:
    """`text` with the values of these variables (`MIN_MASKED_LENGTH` characters or more) shown as `${NAME}`; `environ`
    is what the loader expanded from.

    For error messages: they quote what the loader expanded -- from the variables the files name, and from those an
    entry that was sent names. Other environment values cannot be in them, and stay readable words.
    """
    values = {name: environ[name] for name in names if len(environ.get(name, "")) >= MIN_MASKED_LENGTH}
    for name, value in sorted(values.items(), key=lambda item: len(item[1]), reverse=True):
        text = text.replace(value, f"${{{name}}}")
    return text


def jsonable(value: Any) -> Any:
    """`value` as JSON can carry it, for showing: a date or an infinite number as text, every key as text. An entry
    that needs this is not editable in the form (`Store.form_reason`)."""
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return str(value)


def unplain(value: Any, path: str = "yaml") -> Optional[str]:
    """Why `value` does not come back as the same JSON (a date, a set, bytes, NaN, a non-string key), or None."""
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                return f"{path}: the key {key!r} must be text (quote it)"
            problem = unplain(item, f"{path}.{key}")
            if problem:
                return problem
        return None
    if isinstance(value, list):
        return next((problem for index, item in enumerate(value) if (problem := unplain(item, f"{path}[{index}]"))), None)
    if isinstance(value, float) and not math.isfinite(value):
        return f"{path}: {value} is not a number JSON can carry"
    if value is None or isinstance(value, (str, bool, int, float)):
        return None
    return f"{path}: a {type(value).__name__} is not supported here (quote it)"


class _OtherThreads(logging.Filter):
    """Lets through the records of every thread but the one that made it."""

    def __init__(self) -> None:
        super().__init__()
        self.thread = threading.get_ident()

    def filter(self, record: logging.LogRecord) -> bool:
        return record.thread != self.thread


@contextmanager
def quiet_loader():
    """The editor's own config loads without the loader's report: the app logged that at its start and on reload,
    and a save would repeat every config error of the whole tree."""
    settings_logger = logging.getLogger(load_settings.__module__)
    quiet = _OtherThreads()
    settings_logger.addFilter(quiet)
    try:
        yield
    finally:
        settings_logger.removeFilter(quiet)


def servers_of(data: Any) -> dict:
    """`plugins.servers` of one parsed file, {} when the file has none."""
    plugins = data.get("plugins") if isinstance(data, dict) else None
    servers = plugins.get("servers") if isinstance(plugins, dict) else None
    return servers if isinstance(servers, dict) else {}


@lru_cache(maxsize=4)
def plugin_catalog(dirs: tuple[str, ...]) -> PluginCatalog:
    return PluginCatalog(Path(d) for d in dirs)


def catalog_for(config: AgentSystemConfig) -> PluginCatalog:
    """The plugin types of the config's plugin directories: what the runtime can build."""
    return plugin_catalog(tuple(config.plugins.plugin_dirs))


def resolve_with(config: AgentSystemConfig, name: str, entry: dict) -> Optional[ToolServerConfig]:
    """`name` resolved as if its own entry were `entry`: default_config and the parent chain as in `config`. The
    fixed_vars its entry on disk sets come along unless `entry` sets its own -- they fill what its parent wrote, and
    without them the lists read as the parent's -- and so do the template_vars on disk for names the chain fixes
    (the resolver takes those as fixed values), as fixed_vars: the rest of them stays the entry's own."""
    def resolved(entry: dict) -> Optional[ToolServerConfig]:
        servers = {**config.plugins.servers, name: ToolServerConfig.model_validate(entry)}
        patched = config.model_copy(update={"plugins": config.plugins.model_copy(update={"servers": servers})})
        return get_tool_server_config(name, patched)

    saved = config.plugins.servers.get(name)
    own = (saved.model_dump(exclude_unset=True).get("agent_config") or {}) if saved else {}
    if "fixed_vars" in (entry.get("agent_config") or {}) or not (own.get("fixed_vars") or own.get("template_vars")):
        return resolved(entry)
    fixed = dict(own.get("fixed_vars") or {})
    with_fixed = {**entry, "agent_config": {**(entry.get("agent_config") or {}), "fixed_vars": fixed}}
    first = resolved(with_fixed) if fixed else resolved(entry)
    chain = (first.agent_config.fixed_vars or {}) if first is not None and first.agent_config else {}
    promoted = {key: value for key, value in (own.get("template_vars") or {}).items() if key in chain and key not in fixed}
    if not promoted:
        return first
    return resolved({**entry, "agent_config": {**(entry.get("agent_config") or {}), "fixed_vars": {**promoted, **fixed}}})


def parent_of(config: AgentSystemConfig, name: str) -> Optional[str]:
    """The server `name` inherits from, None when its type is a plugin type (the resolver's own rule)."""
    server = config.plugins.servers.get(name)
    parent = server.type if server is not None and "type" in server.model_fields_set else None
    if parent in (None, name) or parent in _known_plugin_types() or parent not in config.plugins.servers:
        return None
    return parent


def base_of(config: AgentSystemConfig, resolved: Optional[ToolServerConfig], name: str) -> str:
    """The final plugin type; for an entry that does not resolve, the type at the end of its parent chain."""
    if resolved is not None:
        return resolved.type
    seen = {name}
    while (parent := parent_of(config, name)) and parent not in seen:
        seen.add(parent)
        name = parent
    return config.plugins.servers[name].type


def version_of(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manager_rule(resolved: Any) -> tuple[list[str], list[str], Optional[str]]:
    """A manager's `allowed_agents` and `blocked_agents`, and why they cannot be read: it does not load then and starts
    no agent, and the editor must still show it."""
    try:
        return *manager_lists(resolved), None
    except ValueError as error:
        return [], [], str(error)


def spawn_rule(name: str, allowed: list[str], blocked: list[str]) -> str:
    """Which list entry decides the manager's answer, in the manager's order: blocked, `*`, exact, pattern."""
    if not agent_allowed(name, ["*"], blocked):
        return f"blocked_agents: {name}"
    for pattern in sorted(allowed, key=lambda p: (p != "*", p != name)):
        if agent_allowed(name, [pattern], []):
            return f"allowed_agents: {pattern}"
    return "not in allowed_agents"


def _merge_style(items: Optional[list]) -> bool:
    return bool(items) and all(isinstance(item, str) and item.startswith(("+", "!")) for item in items or [])


def _secret_names(config_dir: Path) -> set[str]:
    """The names the secrets files define (the loader puts them into the environment), read as the loader reads them:
    config/local.env and secrets.env."""
    from agent_system.config.settings import _read_secrets_file, secrets_files
    names: set[str] = set()
    for path in secrets_files(config_dir / "config.yaml", remember=False):
        try:
            names |= set(_read_secrets_file(path)) if path.is_file() else set()
        except (OSError, ValueError):  # the loader starts without it then, and says so
            pass
    return names


@dataclass
class Snapshot:
    config: AgentSystemConfig
    files: list[Path]
    data: dict[Path, Any]
    #: The hash of the bytes each file had when `data` was parsed from them.
    versions: dict[Path, str]
    defined: dict[str, list[Path]]
    errors: list[str]
    resolved: dict[str, Optional[ToolServerConfig]]
    resolve_errors: dict[str, str]
    #: Expanded variable value -> its `${NAME}` placeholder.
    secrets: dict[str, str]
    #: The variables the config files name, and those `secrets.env` defines.
    names: set[str]

    def expand(self, value: Any) -> Any:
        """`value` with the placeholders of known variables expanded, as the loader reads them; any other stays as
        it is -- its value would be shown unmasked."""
        if isinstance(value, dict):
            return {key: self.expand(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.expand(item) for item in value]
        if isinstance(value, str):
            return PLACEHOLDER.sub(lambda match: os.environ.get(match[1], "") if match[1] in self.names else match[0],
                                   value)
        return value

    def mask(self, value: Any) -> Any:
        """`value` with every expanded variable shown as its placeholder again."""
        if isinstance(value, dict):
            return {key: self.mask(item) for key, item in value.items()}
        if isinstance(value, list):
            return [self.mask(item) for item in value]
        if isinstance(value, str):
            if value in self.secrets:
                return self.secrets[value]
            # ponytail: a short value is masked only as a whole string -- inside other text it would rewrite
            # unrelated words (and an override would write that into a file); a short secret leaks there.
            for secret in sorted(self.secrets, key=len, reverse=True):
                if len(secret) >= MIN_MASKED_LENGTH:
                    value = value.replace(secret, self.secrets[secret])
        return value
