"""What every ssh_control part shares: the connection manager, the process registry, the local file root and the answer caps."""

from __future__ import annotations

import logging
import os
from collections import deque
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

from agent_system.paths import PROJECT_ROOT, resolve_data_path
from agent_system.plugins.cache import PluginCache
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.params import bool_param
from agent_system.utils.path_sandbox import PathSandbox, PathSandboxDenied

from . import machine_store
from .background import RemoteProcessManager
from .connection_manager import SSHConnectionManager

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


#: What a recorded result may carry per stream -- enough for the tail of a
#: build, not the whole log.
_RECORDED_STREAM_CAP = 30_000


#: What one foreground answer carries of a stream (terminal's 60 KB, half each).
_ANSWER_STREAM_CAP = 30_000


_TRUNCATION_NOTE = ("[OUTPUT TRUNCATED - exceeded size limit, the start is cut off. Use "
                    "filters like 'head', 'tail', 'grep' to limit output] ...\n")


def _capped(text: Any) -> Any:
    """A stream of a foreground answer: its last _ANSWER_STREAM_CAP characters.

    The end, not the start: a failing build or script says why in its last lines.
    """
    if not isinstance(text, str) or len(text) <= _ANSWER_STREAM_CAP:
        return text
    return _TRUNCATION_NOTE + text[-_ANSWER_STREAM_CAP:]


#: Windows device names (CON, NUL, COM1, ...). Windows 11 treats them as plain
#: files inside a folder; older Windows opens the device instead.
_reserved = getattr(os.path, "isreserved",
                    lambda path: os.name == "nt" and PureWindowsPath(path).is_reserved())


async def _flags(params: dict[str, Any], defaults: dict[str, bool]) -> dict[str, Any] | None:
    """Read the yes/no parameters in ``defaults`` into ``params`` as real
    booleans (left out: the default), or the error to answer. Models send them
    as text too, and ``"false"`` is a true value: ``background: "false"``
    started the command in the background, ``force: "false"`` sent SIGKILL."""
    try:
        for key, default in defaults.items():
            value = params.get(key)
            blank = value is None or (isinstance(value, str) and not value.strip())
            params[key] = default if blank else bool_param(params, key)
    except ValueError as exc:
        status = params.get("_status")
        if status:
            await status.error(str(exc))
        return {"status": "error", "success": False, "error": str(exc),
                "error_type": "InvalidArgument"}
    return None


def _short(command: str, limit: int = 60) -> str:
    """One status row has to stay readable; a full pipeline does not fit."""
    one_line = " ".join(command.split())
    return one_line if len(one_line) <= limit else one_line[:limit - 3] + "..."


class SSHControlBase(SchemaBasedToolServer):
    """What every ssh_control part shares: the connection manager, the process registry, the local file root and the answer caps."""

    def __init__(
        self,
        name: str,
        system_config: AgentSystemConfig,
        server_config: ToolServerConfig,
        command_history: deque | None = None
    ):
        """Initialize SSH control tool server.

        Args:
            name: Plugin instance name
            system_config: System-wide configuration
            server_config: Plugin-specific configuration
            command_history: Shared command history deque (for web UI)
        """
        super().__init__(name, system_config, server_config)

        # Shared command history for web UI
        self.command_history = command_history if command_history is not None else deque(maxlen=1000)

        # Initialize connection manager with shared command history
        if isinstance(server_config, dict):
            config_dict = server_config
        elif hasattr(server_config, 'model_dump'):
            # Pydantic v2
            config_dict = server_config.model_dump()
        else:
            # Fallback
            config_dict = dict(server_config)

        # Machines added at runtime are read back HERE, which is the whole
        # point: before this, `persistent: true` wrote a file that no loader
        # included, so every "saved" machine was gone at the next start.
        #
        # A NEW dict, not an assignment into config_dict: in the dict branch
        # above that object is the caller's, and writing the merged list back
        # into it would make the stored machines look configured to the next
        # instance built from the same config -- at which point they could no
        # longer be removed from the store.
        config_dict = {**config_dict,
                       'machines': machine_store.merge_into(
                           name, config_dict.get('machines') or [])}

        self.connection_manager = SSHConnectionManager(config_dict, command_history=self.command_history)
        # upload_file and download_file touch local files only inside
        # local_root; unset, both refuse (fail closed).
        self._local_files: PathSandbox | None = None
        # Blank counts as unset: "  " resolved to the project root on Windows.
        local_root = str(config_dict.get('local_root') or '').strip()
        if local_root:
            root = resolve_data_path(local_root)
            root = (root if root.is_absolute() else PROJECT_ROOT / root).resolve()
            self._local_root = root
            self._local_files = PathSandbox.from_config([str(root)], base=root)
        self.processes = RemoteProcessManager(self.connection_manager)
        # Where a finished command's outcome survives THIS process: a run
        # woken for it is a new one and has none of these in memory.
        self._recorded = PluginCache(name)

        stranded = machine_store.legacy_machine_count()
        if stranded:
            logger.warning(
                "%s still holds %d machine(s) that nothing reads -- ssh_control "
                "wrote them there before the store moved to %s. Re-add them or "
                "move them by hand, then delete the file.",
                machine_store.LEGACY_PATH, stranded, machine_store.store_path(name),
            )

        logger.info(
            f"SSH Control Tool Server '{name}' initialized with "
            f"{len(self.connection_manager.machines)} machines"
        )

    def _local_file(self, local_path: str, *, write: bool) -> str:
        """The file local_path names inside local_root, resolved -- the path that is then opened.

        Symlinks and junctions are followed before the check, so a link out of
        the root is refused like any other path outside it.
        """
        if self._local_files is None:
            raise PermissionError(
                "Local files are disabled: local_root is not set. The operator "
                "must set local_root in the ssh_control configuration.")
        relative = Path(local_path)
        # A drive or share (C:/..., \\host\share) is absolute wherever it is written: on POSIX it read as a file
        # below local_root, and \\host\share was resolved there.
        if PureWindowsPath(local_path).drive and not relative.is_absolute():
            raise PermissionError(f"Path is outside the allowed directories: {local_path}. "
                                  f"Allowed: {self._local_files.describe_roots()}")
        if not relative.is_absolute() and not relative.drive:
            # Joined here: the sandbox sends a relative data/... to the data directory.
            local_path = str(self._local_root / relative)
        try:
            full = self._local_files.resolve(local_path)
        except PathSandboxDenied as exc:
            raise PermissionError(str(exc)) from exc
        if _reserved(full.name):
            raise PermissionError(f"Refusing a Windows device name: {local_path}")
        if full.is_dir():
            raise IsADirectoryError(f"local_path is a directory, not a file: {local_path}")
        if write:
            # ponytail: checked, then opened -- a link planted between the two
            # by another process is not caught; nothing in this plugin makes links.
            full.parent.mkdir(parents=True, exist_ok=True)
        return str(full)

    # MCP Tool Handlers - auto-dispatched by SchemaBasedToolServer

    async def close(self) -> None:
        """Clean up resources."""
        logger.info(f"Closing SSH Control Tool Server '{self.name}'")
        # Background commands first: each holds a connection, and close_all()
        # would pull it out from under a capture task still reading from it.
        await self.processes.cleanup()
        await self.connection_manager.close_all()
