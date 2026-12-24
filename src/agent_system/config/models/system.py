"""The rest of the master config -- network, logging, context, status, sessions, paths,
skill discovery and the global ``hooks:`` section -- and its root, AgentSystemConfig, which holds
the sections of the modules beside this one as well.
"""
from __future__ import annotations

import math
import re
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, field_validator, model_validator
from typing import Optional, Dict, List, Any, Literal, Union

from agent_system.utils.suggest import suggest_path

from .agent import PluginsConfig
from .auth import AuthConfig
from .external_servers import MCPServersConfig
from .llm import LLMSystemConfig


class NetworkConfig(BaseModel):
    """Where the API listens, and how this system's own clients connect."""
    ssl_verify: bool = True
    host: str = "127.0.0.1"
    port: int = 8000
    # Paths a client other than this machine may reach (auth/remote_paths.py);
    # everything else answers it 404. None: no restriction.
    remote_paths: Optional[List[str]] = None
    disable_cache: bool = True

    cli_request_timeout: float = 5.0  # seconds


class CancellationConfig(BaseModel):
    cleanup_timeout: float = 10.0  # seconds a cancelled run has to clean up before it is ended
    monitor_interval: float = 1.0  # seconds between two looks


class LoggingConfig(BaseModel):
    enabled: bool = True
    level: str = "DEBUG"
    file: str = "logs/agent.log"  # the API and the command line each write their own: agent-api.log, agent-cli.log
    file_cli: Optional[str] = None
    file_api: Optional[str] = None
    cancellation: Optional[CancellationConfig] = None

    rotation_enabled: bool = True
    max_bytes: Union[int, str] = Field(default="10MB")  # per file: bytes, or "100KB", "10MB", "1GB"
    backup_count: int = 5
    # Lines older than this many days are deleted, a day later at most (utils/log_retention.py); 0 keeps
    # them as rotation does. The logs name users and their addresses.
    retention_days: int = Field(default=0, ge=0)

    @field_validator('max_bytes', mode='before')
    @classmethod
    def parse_max_bytes(cls, v: Union[int, str]) -> int:
        """"10MB" as bytes."""
        if isinstance(v, int):
            return v
        
        if isinstance(v, str):
            match = re.match(r'^(\d+(?:\.\d+)?)\s*(KB|MB|GB|K|M|G)?$', v.strip(), re.IGNORECASE)
            if not match:
                raise ValueError(
                    f"Invalid size format: '{v}'. "
                    "Expected format: number with optional unit (KB/MB/GB), e.g., '10MB', '100KB', '1GB'"
                )
            
            number = float(match.group(1))
            unit = (match.group(2) or '').upper()
            
            multipliers = {
                '': 1,
                'K': 1024,
                'KB': 1024,
                'M': 1024 * 1024,
                'MB': 1024 * 1024,
                'G': 1024 * 1024 * 1024,
                'GB': 1024 * 1024 * 1024,
            }
            
            return int(number * multipliers[unit])
        
        raise ValueError(f"max_bytes must be int or string, got {type(v).__name__}")
    
    def model_post_init(self, __context) -> None:
        """The default is a string too, and validators do not see defaults."""
        if isinstance(self.max_bytes, str):
            self.max_bytes = self.parse_max_bytes(self.max_bytes)


class ContextConfig(BaseModel):
    """Date, time and place, as agents are told them."""
    auto_datetime: bool = True
    timezone: str = "Europe/Berlin"
    location: str = "Germany"

    @field_validator("timezone")
    @classmethod
    def _known_timezone(cls, name: str) -> str:
        """Refused here, not replaced later: every prompt would state the time of another place."""
        import pytz
        try:
            return str(pytz.timezone(name))
        except pytz.UnknownTimeZoneError:
            hint = ""
            if re.search(r"[+-]\d", name):  # an offset: the names closest to it are of other offsets
                offset = re.fullmatch(r"(?:Etc/)?(?:UTC|GMT)?\s*([+-])0?(\d{1,2})(?::?00)?", name.strip(), re.IGNORECASE)
                zone = f"Etc/GMT{'-' if offset[1] == '+' else '+'}{offset[2]}" if offset else ""
                if zone in pytz.all_timezones:
                    hint = f" -- did you mean {zone!r}? The sign in these names is the other way round"
            elif near := suggest_path(name, pytz.all_timezones):
                hint = f" -- did you mean {near!r}?"
            raise ValueError(f"{name!r} is no time zone name like 'Europe/Berlin' or 'UTC'{hint}") from None


class StatusConfig(BaseModel):
    """The events of a run (tools/status.py)."""
    queue_maxsize: int = 1000  # events per queue; a full one drops its oldest

    sse_keepalive_interval: float = 15.0  # seconds between comments on a silent event stream
    llm_heartbeat_interval: float = 5.0  # seconds between heartbeat events during an LLM call


class SessionPresenceConfig(BaseModel):
    """Which sessions run right now, and waking idle ones (core/session_presence/)."""
    enabled: bool = False  # keeps a lock file beside each session file
    max_wake_depth: int = 3  # a run woken this deep in a chain wakes nobody; 0: never wake


class SessionArchiveConfig(BaseModel):
    """Old conversations move out of data/sessions into zips (services/session_archive.py): whole trees, a root session
    with its sub-agents' sessions, once every session in it is older than ``retention_days`` and none is running."""
    enabled: bool = True
    retention_days: int = Field(default=30, ge=1)  # below 1 would archive live work
    sweep_interval_hours: float = Field(default=24.0, gt=0)
    first_sweep_delay_seconds: float = Field(default=300.0, ge=0)  # let the app finish starting
    max_trees_per_sweep: int = Field(default=0, ge=0)  # what one pass writes, the rest waits for the next; 0: no cap
    archive_path: Optional[str] = None  # default: <sessions>/../session_archive
    # A session delete keeps a copy (.backup_<id>_<time>.json). 0 keeps it; a number removes it after that
    # many days, so that deleting is for good (CRA Annex I part I (2)(m)). Pruned by the same timer as the
    # archive, also with ``enabled: false``.
    backup_retention_days: int = Field(default=0, ge=0)


class ProcessesConfig(BaseModel):
    """Limits for the processes started for tools (process_limits: Windows and Linux, not macOS)."""
    # Memory each such process may commit, its children each on their own; past it its allocations fail.
    # 0 = no limit. A change needs a restart.
    memory_limit_gb: float = Field(default=20.0, ge=0)
    # What a terminal gets whose sandbox block names no mode (process_sandbox.default_mode): auto confines its commands
    # to its workspace where this host can (Linux with bubblewrap, Windows once set up) and says what is missing
    # elsewhere; off runs them unconfined. Read from the master config and config/local.yaml only.
    sandbox: Literal["auto", "off"] = "auto"

    @field_validator("memory_limit_gb")
    @classmethod
    def _finite(cls, value: float) -> float:
        if not math.isfinite(value):
            raise ValueError("processes.memory_limit_gb must be a number of GB, not infinity; write 0 for no limit")
        return value

    @field_validator("sandbox", mode="before")
    @classmethod
    def _yaml_boolean(cls, value: Any) -> Any:
        # YAML 1.1 reads an unquoted off/on as a boolean (process_sandbox.configured_default does the same).
        return {False: "off", True: "auto"}.get(value, value) if isinstance(value, bool) else value


class PathsConfig(BaseModel):
    """Where the system keeps what it writes (agent_system/paths.py). Only the master config and config/local.yaml
    can set this section."""
    # The data directory: every relative ``data/...`` path, in this configuration, in plugin schema defaults and in the
    # code, lands in it. Relative to the project; the environment variable AGENT_DATA_DIR wins. None: data. Changing it
    # needs a restart.
    data_dir: Optional[str] = None
    # The installation's own secrets file outside the checkout (e.g. /etc/scarabhive/env), read first, before
    # config/local.env: its values never reach the processes that run an agent's code, and confined commands do
    # not see the file. Relative to the config's folder; set it in config/local.yaml. Read at each start.
    secrets_file: Optional[str] = None


class SkillsSystemConfig(BaseModel):
    """Where packaged skills are found; which of them an agent gets is AgentConfig.skills."""

    # Folders whose subdirectories may be skills, relative to the config folder or the repository; the first one with a
    # name wins. Empty: $AGENT_SKILL_DIRS, else skills/ and .claude/skills/ -- a list replaces these.
    skill_dirs: List[str] = Field(default_factory=list)


class HookOrderConfig(BaseModel):
    """Where a hook runs relative to others (names, or the virtual begin/end)."""
    model_config = ConfigDict(extra="forbid")

    before: List[str] = Field(default_factory=list)
    after: List[str] = Field(default_factory=list)


def strip_empty_yaml_keys(section: Dict[str, Any]) -> Dict[str, Any]:
    """*section* without what YAML leaves behind when every line under a key is commented out: a null, and a mapping
    that held nothing else, at any depth. Taken as values they would override an earlier file's settings. Lists are
    left alone: `before: [null]` is a mistake, not a comment."""
    kept: Dict[str, Any] = {}
    for key, value in section.items():
        if value is None:
            continue
        if isinstance(value, dict) and value:
            value = strip_empty_yaml_keys(value)
            if not value:
                continue
        kept[key] = value
    return kept


class HookOverrideConfig(BaseModel):
    """What the config sets for one hook; a field left out keeps the hook's own value."""
    model_config = ConfigDict(extra="forbid")

    enabled: Optional[bool] = None
    timeout: Optional[float] = Field(default=None, gt=0)
    order: Optional[HookOrderConfig] = None


class GlobalHooksConfig(BaseModel):
    """The top-level ``hooks:`` section, for every agent; an agent's own switches are ``agent_config.hooks``."""
    model_config = ConfigDict(extra="forbid")

    enabled: bool = True
    default_timeout: float = Field(default=30.0, gt=0)  # seconds
    # plugin_name.hook_name (wins field by field), or plugin_name for all its hooks
    overrides: Dict[str, HookOverrideConfig] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _drop_empty_keys(cls, data: Any) -> Any:
        if data is None:  # `hooks:` with everything under it commented out
            return {}
        return strip_empty_yaml_keys(data) if isinstance(data, dict) else data


class AgentSystemConfig(BaseModel):
    """The whole configuration, as load_settings puts it together."""
    # An error's text would quote the value it is about: a key filled in from ${VAR}, on its way into the log.
    model_config = ConfigDict(hide_input_in_errors=True)

    name: str = "AgentSystem"
    version: str = "0.0.0"
    description: str = "Scarab Flexible AI Agent System"

    includes: Optional[List[str]] = None  # as written; the loader has merged the files

    paths: PathsConfig = Field(default_factory=PathsConfig)
    context: ContextConfig = Field(default_factory=ContextConfig)
    status: StatusConfig = Field(default_factory=StatusConfig)
    session_presence: SessionPresenceConfig = Field(default_factory=SessionPresenceConfig)
    session_archive: SessionArchiveConfig = Field(default_factory=SessionArchiveConfig)
    network: NetworkConfig = Field(default_factory=NetworkConfig)
    processes: ProcessesConfig = Field(default_factory=ProcessesConfig)
    #: The agent a run without a name starts on. None: agent-cli and agent-run ask for one, the API runs a generic one.
    default_agent: Optional[str] = None
    logging: LoggingConfig = Field(default_factory=LoggingConfig)
    auth: AuthConfig = Field(default_factory=AuthConfig)
    skills: SkillsSystemConfig = Field(default_factory=SkillsSystemConfig)
    llm_system: Optional[LLMSystemConfig] = None
    plugins: Optional[PluginsConfig] = None
    external_servers: Optional[MCPServersConfig] = None
    hooks: GlobalHooksConfig = Field(default_factory=GlobalHooksConfig)

    _source_path: Optional[str] = PrivateAttr(default=None)
    _skipped_files: Dict[str, str] = PrivateAttr(default_factory=dict)

    @property
    def source_path(self) -> Optional[str]:
        """The master file load_settings() read this from; None for a config built in code.
        What reads the config files again (the ${VAR} names in them) reads these, not the default."""
        return self._source_path

    @property
    def skipped_files(self) -> Dict[str, str]:
        """The files a glob of the includes matched and load_settings() left out because they do not load: file -> why."""
        return self._skipped_files
