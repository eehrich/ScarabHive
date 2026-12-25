"""What every file_ops part shares: configuration, the path validator and held folders, roots, argument readers, the status end."""

from __future__ import annotations

import difflib
import json
import logging
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from agent_system.config import AgentSystemConfig, ToolServerConfig
from agent_system.paths import launch_dir
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.params import as_bool
from agent_system.utils.path_sandbox import (
    changeable_link,
    data_dir_of,
    is_secret,
    might_be_private,
    opened_folders,
    private_names,
)

from .operations import FileOperations
from .ownership import _NoticeState
from .search import FileSearchEngine
from .search_globs import names_another_place
from .security import PathValidator, SecurityError, from_git_bash

logger = logging.getLogger(__name__)

#: The most a tool's last status line may hold.
_STATUS_CHARS = 140

#: The sandbox of the call running in this context when a run's tool bindings fix ``root`` (call); None: the
#: instance's own. A context variable, not an attribute: one instance serves every run at once.
_HELD: ContextVar[Optional[PathValidator]] = ContextVar("file_ops_held", default=None)


def _whole_number(params: Dict[str, Any], key: str, default: Any) -> Any:
    """A whole-number parameter, or a ValueError that says which and how.

    The framework does not check arguments against the schema, and models send
    numbers as text: `offset: "1480, "` reached `offset > 0` and failed with
    "'>' not supported between 'str' and 'int'" -- an error that names neither
    the parameter nor the fix.
    """
    value = params.get(key)
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        raise ValueError(f"{key}: a whole number, got {value!r}")
    if isinstance(value, int):
        return value
    text = str(value).strip(" ,")
    try:
        return int(text)
    except ValueError:
        pass
    try:
        number = float(text)
    except ValueError:
        number = None
    if number is not None and number.is_integer():
        return int(number)
    raise ValueError(f"{key}: a whole number, got {value!r}")


class MissingArgument(ValueError):
    """A required argument the call left out: said by name, not as a bare KeyError ("'dir_path'")."""


class ValidationError(ValueError):
    """An argument that is there but cannot be meant: the text says what to send instead."""


def _required(params: Dict[str, Any], key: str) -> Any:
    """The argument ``key``; the framework does not check ``required``, so a call without it is answered here."""
    if params.get(key) is None:
        raise MissingArgument(f"Missing required argument '{key}': send it and call again.")
    return params[key]


def _string(params: Dict[str, Any], key: str) -> str:
    """The required argument ``key``, which has to be text: the framework does not check types either."""
    value = _required(params, key)
    if isinstance(value, str):
        return value
    kind = {dict: "a JSON object", list: "a JSON list"}.get(type(value), repr(value)[:40])
    raise ValidationError(f"{key} has to be the text itself, as a string, not {kind}.")


def _writable_string(params: Dict[str, Any], key: str) -> str:
    """``_string``, for text or a name that goes to the disk: half a character (a lone surrogate) cannot."""
    text = _string(params, key)
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValidationError(f"{key} holds half a character (a lone surrogate, U+{ord(text[exc.start]):04X}, at "
                              f"position {exc.start}), which no file can store: send the character whole.") from None
    return text


def _glob(params: Dict[str, Any], key: str, roots: Sequence[Path]) -> Optional[str]:
    """The glob argument ``key``, or None for none. A list of globs, also one sent as JSON text, means any of them:
    ``{a,b}``. One that can match nothing under ``roots`` is refused: "0 matches" would read as "no such file"."""
    value = params.get(key)
    if isinstance(value, str) and value.lstrip().startswith('["'):
        try:
            value = json.loads(value)
        except ValueError:
            pass   # a class: ["ab]*
    globs = value if isinstance(value, list) else [] if value is None else [value]
    if not all(isinstance(one, str) for one in globs):
        raise ValidationError(f"{key} has to be a glob such as '*.py', or a list of globs, not {value!r:.60}.")
    globs = [one.strip() for one in globs if one.strip()]
    if not globs:
        return None
    pattern = globs[0] if len(globs) == 1 else "{" + ",".join(globs) + "}"
    if names_another_place(pattern, roots):
        raise ValidationError(f"{key} {pattern!r:.80} is an absolute path outside the folder searched. Write it "
                              "relative to that folder, such as 'src/**/*.py'.")
    return pattern


def _status_line(text: Any) -> str:
    """``text`` cut to what a status line shows."""
    text = str(text)
    return text if len(text) <= _STATUS_CHARS else text[:_STATUS_CHARS - 3] + "..."


def _log_failure(where: str, exc: Exception) -> None:
    """A wrong or missing argument is the model's mistake, logged without a traceback; anything else is unexpected."""
    if isinstance(exc, (MissingArgument, ValidationError)):
        logger.info("file_ops %s: %s", where, exc)
    else:
        logger.error(f"Unexpected error in {where}: {exc}", exc_info=True)


def _int_param(params: Dict[str, Any], key: str, default: Any,
               low: int | None = None, high: int | None = None) -> Any:
    """``_whole_number``, held within the bounds the schema shows the model.

    Nothing else enforces them: `max_results: -1` made list_directory raise
    IndexError and search_files answer `total_found: -1`, and a maximum the
    model reads is no limit when the server takes any number.
    """
    value = _whole_number(params, key, default)
    if value is None:
        return None
    if low is not None:
        value = max(low, value)
    if high is not None:
        value = min(high, value)
    return value


async def _end_or_error(status, result: Dict[str, Any], message: str,
                        meta: Dict[str, Any]) -> None:
    """Close the status scope according to what `result` actually says.

    The reading tools ended unconditionally, so a failure that operations.py
    or search.py RETURNS (rather than raises) closed the scope with a healthy
    line -- "Read config.yaml: 0/0 lines" for a file that could not be read.
    Only the raising paths were reported truthfully.
    """
    if status is None:
        return
    if isinstance(result, dict) and result.get("status") == "error":
        await status.error(
            _status_line(result.get("error", "Unknown error")),
            meta={**meta, "error_type": result.get("error_type", "UnknownError")},
        )
        return
    await status.end(_status_line(message), meta=meta)


class FileOpsBase(SchemaBasedToolServer):
    """What every file_ops part shares: configuration, the path validator and held folders, roots, argument readers, the status end."""

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig):
        """
        Initialize file operations server.

        Args:
            name: Plugin instance name
            system_config: System-wide configuration
            server_config: Plugin-specific configuration
        """
        super().__init__(name, system_config, server_config)

        # Extract configuration
        # A missing key opens nothing, as an empty list does. It used to open
        # src, docs, tests and tmp read-write: an instance defined without the
        # key let the agent write a plugin under src/plugins/ that the next
        # start loads.
        allowed_dirs = opened_folders(getattr(server_config, "allowed_directories", None), "allowed_directories")
        project_root = Path.cwd()
        # What a relative path in a request counts against. An instance that
        # allows "." works where the person started it: "README.md" is their
        # file there, as it is to the shell that starts in the same place.
        # data/... stays the installation's (prompts and skills name it so).
        request_base = project_root
        started_in: Optional[Path] = None      # the folder "." stands for, where it is allowed
        beside: list[str] = []
        if allowed_dirs is None:
            logger.warning("%s: no allowed_directories configured -- every path is refused; "
                           "list the folders this instance may use", name)
            allowed_dirs = []
        else:
            # Resolve relative paths relative to project root
            resolved_dirs = []
            named_dirs = []
            for dir_path in allowed_dirs:
                # "./" and ".\" are the same "." -- compared as text they
                # quietly meant the project instead.
                if Path(dir_path) == Path("."):
                    # "." is where the PERSON stands, not where the process
                    # runs. Both CLIs enter the project at startup, so the
                    # working directory is the checkout -- allowing "." is
                    # how an agent is let into the directory it was started
                    # in, which is the whole point of typing it. Started from
                    # the project, as everything was until now, the two are
                    # the same directory and nothing changes.
                    resolved_dirs.append(str(launch_dir()))
                    named_dirs.append(launch_dir())
                    request_base = started_in = launch_dir()
                else:
                    # Resolve relative to project root
                    resolved_path = (project_root / dir_path).resolve()
                    resolved_dirs.append(str(resolved_path))
                    named_dirs.append(project_root / dir_path)
            real_dirs = [Path(d).resolve() for d in resolved_dirs]
            # Who may use the whole installation may use its data, wherever
            # `data` leads -- the terminal's sandbox reads it the same way.
            # Beside the list: a search of the project must not start walking
            # another disk.
            data_dir = data_dir_of(real_dirs)
            if data_dir is not None and not any(d == data_dir or d in data_dir.parents for d in real_dirs):
                beside = [str(data_dir)]
            writable = [] if getattr(server_config, "read_only", False) else [*real_dirs, *map(Path, beside)]
            allowed_dirs = []
            for named, real in zip(named_dirs, real_dirs):
                link = (None if data_dir is not None and (real == data_dir or data_dir in real.parents)
                        else changeable_link(named, writable))
                if link is not None:
                    logger.warning("%s: allowed_directories: %s leads over the link %s, which lies in a folder this "
                                   "instance may write -- an agent could turn it; entry ignored. It leads to "
                                   "%s now: if that is the folder you mean, name that path", name, named, link, real)
                    continue
                allowed_dirs.append(str(real))

        # Initialize components
        # Writes into .git are refused unless this instance is let in (PathValidator).
        self._git_writable = as_bool(getattr(server_config, "git_writable", None), name="git_writable", strict=True)
        self._validator = PathValidator(allowed_dirs, base=request_base, data_base=project_root,
                                        git_writable=self._git_writable, beside=beside)
        self._bases = (request_base, project_root)
        self._held_validators: Dict[Path, PathValidator] = {}   # call: the sandbox of each folder a run is held to
        
        # Read-only mode flag
        self.read_only = getattr(server_config, "read_only", False)
        if self.read_only:
            logger.info("FileOperationsServer running in READ-ONLY mode")

        # Every call has to be held to a folder (call). An empty text counts as on: an unset ${VAR} must not open
        # the whole sandbox. (A key with nothing behind it never gets here: the configuration drops it.)
        self.require_root = as_bool(getattr(server_config, "require_root", False), True, name="require_root",
                                    strict=True)
        if self.require_root:
            logger.info("%s: require_root: only calls of a run held to a folder are answered", name)
        
        # Get file reading limits from config
        max_unpaginated_kb = getattr(server_config, "max_unpaginated_file_size_kb", 100)
        default_line_limit = getattr(server_config, "default_line_limit", 500)
        self.operations = FileOperations(
            max_unpaginated_kb=max_unpaginated_kb,
            default_line_limit=default_line_limit
        )

        # Initialize search engine with configuration
        search_config = getattr(server_config, "search", {})

        # Off unless an instance asks for it: it is the only feature that
        # builds an index and persists a vector store.
        if "enable_semantic_search" not in search_config:
            search_config["enable_semantic_search"] = False
            logger.info("Semantic search off by default (search.enable_semantic_search)")

        # One collection per INSTANCE, because two instances are two trees.
        # Sharing the default name meant the second instance's full rebuild
        # cleared the first one's index. Instances that deliberately share a
        # tree (a read-write and a read-only twin) can share the index by
        # setting the same `collection_name` — then only one of them needs to
        # build it.
        search_config.setdefault("collection_name", f"file_ops_{name}")

        self.search_engine = FileSearchEngine(self._validator.allowed_dirs, search_config, started_in)
        #: session id -> what the changed-files notice has told it (on_pre_llm_call),
        #: the most recently used last
        self._notice_state: Dict[str, _NoticeState] = {}
        #: Own writes of sessions no notice has looked after (yet): kept
        #: aside, where only others like them push them out. The hook takes
        #: a session's over on its first call -- tool_preload's writes in that
        #: same call come before it.
        self._unclaimed: Dict[str, _NoticeState] = {}
        # NOT started here. Building the index at construction looks tempting --
        # the instance that owns an index is not always the one that searches
        # it -- but measured on this machine it started four background builds
        # at once, one per instance that has semantic search configured
        # (file_ops, agent_file_ops, coder_fs), for trees nobody had
        # asked a question about yet. The first semantic_search starts it.

        logger.info(f"FileOperationsServer initialized with {len(allowed_dirs)} allowed directories")
        logger.info(f"Search indexing: {search_config.get('enable_indexing', True)}")

    @property
    def validator(self) -> PathValidator:
        """The sandbox a call works in: the folder a run's tool bindings hold it to (call), else the instance's."""
        return _HELD.get() or self._validator

    async def call(self, tool: str, params: Dict[str, Any]) -> Any:
        """A run whose tool bindings fix ``root`` (``bound_only`` in schema.yaml) has every path, search and
        listing of this call held to that folder, which must be one inside this instance's own sandbox.
        Without ``root`` the call has the whole sandbox, or with ``require_root`` is refused.
        Relative paths count against the same base as without it: the tool descriptions stay true, and a
        refusal names the folder as a path in them names it."""
        bound = params.get("_bound")
        if not isinstance(bound, dict) or "root" not in bound:
            if self.require_root:
                return await self._refused(params, "This file tool works only for a run held to a folder, and this "
                                                   "call is held to none. Nothing was read or changed. The run has "
                                                   "to be started with its folder.")
            return await super().call(tool, params)
        root = bound["root"]
        try:
            folder = self._held_folder(root)
        except (SecurityError, FileNotFoundError) as error:
            return await self._refused(params, f"This run is held to the folder {root}, which this file tool cannot "
                                               f"use: {error}. The run that set it has to be started with another "
                                               "folder.")
        token = _HELD.set(self._holding(folder))
        try:
            return await super().call(tool, params)
        finally:
            _HELD.reset(token)

    @staticmethod
    async def _refused(params: Dict[str, Any], message: str) -> Dict[str, Any]:
        """The answer to a call no tool runs for, because of the folder it is held to or not."""
        status = params.get("_status")
        if status:
            await status.error(message[:140])
        return {"status": "error", "error": message, "error_type": "SecurityError"}

    def _holding(self, folder: Path) -> PathValidator:
        """The sandbox of a call held to *folder*."""
        held = self._held_validators.get(folder)
        if held is None:   # one per folder: a new one each call logged its setup every time
            held = self._held_validators[folder] = PathValidator([str(folder)], base=self._bases[0],
                                                                 data_base=self._bases[1],
                                                                 git_writable=self._git_writable)
        return held

    def _held_folder(self, root: Any, must_exist: bool = True) -> Path:
        """*root*, a folder inside this instance's sandbox, resolved; SecurityError or FileNotFoundError if not.
        An empty one is refused: it would resolve to the base and hold the run to nothing (a caller's template
        that rendered empty), as an empty allowed_directories entry is."""
        if root is None or not str(root).strip():
            raise SecurityError("an empty folder name holds nothing")
        folder = self._validator.validate_path(str(root), must_exist=must_exist)
        if not folder.is_dir() and (must_exist or folder.exists()):
            raise SecurityError(f"{root} is no folder")
        return folder

    def held_root(self, tool: str = "read_file", must_exist: bool = True) -> Optional[Path]:
        """The folder the running agent's tool bindings hold this instance's calls to (``root``), outside a call
        too: project_instructions reads a held run's AGENTS.md from there, the changed-files notice names that
        folder's changes. None for a run without; ValueError for one held to a folder this sandbox refuses (or
        bindings that disagree), or to none under ``require_root`` -- every call of it is refused, and it is told
        of no other folder instead. A binding may name single tools: *tool* is the one asked about."""
        from agent_system.core.request_context import current_tool_bindings
        from agent_system.servers.agent.components.tool_bindings import values_for

        values, conflict = values_for(current_tool_bindings.get(), f"{self.name}_{tool}", self.name)
        if conflict:
            raise ValueError(conflict)
        if "root" not in values:
            if self.require_root:
                raise ValueError(f"held to no folder, and {self.name} works only for a run that is (require_root)")
            return None
        try:
            return self._held_folder(values["root"], must_exist)
        except (SecurityError, FileNotFoundError) as error:
            raise ValueError(f"held to {values['root']!r}, which {self.name} cannot use: {error}") from error

    def validator_of_the_run(self, tool: str) -> PathValidator:
        """The sandbox a call of *tool* works in, asked by a hook before the call: file_checkpoints records what lies
        in it. A held folder may be missing -- a command beside the call may make it. ValueError (``held_root``'s)
        where the call is refused."""
        held = self.held_root(tool, must_exist=False)
        return self._validator if held is None else self._holding(held)

    def get_template_vars(self) -> Dict[str, Any]:
        """Provide template variables for schema.yaml rendering."""
        vars = super().get_template_vars()
        vars['read_only'] = self.read_only
        # What read_file promises the model is what it does with THIS instance's limits.
        vars['max_unpaginated_kb'] = self.operations.max_unpaginated_size // 1024
        vars['default_line_limit'] = self.operations.default_line_limit
        # The folders as a relative path names them: "Absolute path" here made models invent one
        # (/workspace/data/..., /home/user/data/...), and no prompt can name the machine's.
        # Escaped for the double-quoted YAML string it goes into: a folder outside the project is
        # absolute, and a Windows one is all backslashes.
        vars['allowed'] = json.dumps(self._validator.describe_roots())[1:-1]
        return vars

    def file_access_roots(self) -> list[Path]:
        """The directories this instance's tools may touch, resolved.

        The question "which files does this agent work on" is asked by name:
        a tool server that answers ``file_access_roots()`` is a file tool --
        project_instructions reads the project's AGENTS.md from here. A name
        of its own, because ``allowed_roots`` already means something else
        elsewhere (a property of media_ops). The answer is the sandbox the
        tools enforce, not a second reading of the config that could drift
        from it.
        """
        return self.validator.allowed_dirs

    def reachable_roots(self) -> list[Path]:
        """``file_access_roots`` plus what is allowed but not searched (the data directory of an installation
        allowed whole): whether a path may be written is judged by these."""
        return self.validator.roots

    def _similar_paths(self, file_path: Any, count: int = 3) -> list[str]:
        """Up to ``count`` entries of a missing file's folder whose names are close to its own -- only in a folder
        the sandbox lets the agent see. Nothing when there is none or the folder is not there."""
        if not isinstance(file_path, str) or not file_path:
            return []
        # The whole path first: the parent of a Git Bash path (/c/Users/...) is no longer one it converts.
        wanted = Path(from_git_bash(file_path))
        try:
            folder = self.validator.validate_path(str(wanted.parent), must_exist=True)
            # A secret is no file to point at, whatever its name; only a name that can be one is resolved.
            private = private_names()
            names = [entry.name for _, entry in zip(range(5000), folder.iterdir())
                     if not (might_be_private(entry.name, private) and is_secret(entry))]
        except (SecurityError, OSError):
            return []
        # In the drive form: "/c/Users" as a parent became "\c\Users", a path no tool resolves.
        return [str(wanted.parent / name)
                for name in difflib.get_close_matches(wanted.name, names, n=count, cutoff=0.6)]

    async def stop_plugin(self) -> None:
        """Release the semantic index: the framework's ONE teardown hook.

        This used to be called `shutdown`, and nothing ever called it.
        `capabilities.stop_plugin` looks up exactly one attribute and has no
        fallback: `getattr(plugin, "stop_plugin", None)`, otherwise it
        returns. So the ordered stop of the semantic index never happened --
        the background indexer kept running and the vector store was never
        released. At process exit the OS takes both back; on a plugin reload
        inside a living process nobody does, which is the shape the FD leak
        had.

        Being unreachable, it had also rotted: it ended on
        `super().shutdown()`, and no class in the MRO has one -- an
        AttributeError that `capabilities.stop_plugin` swallows into a
        warning. Renaming it is the whole fix; there is no base teardown to
        chain to, and a second name for the same thing is what started this.

        It is defined HERE, on what PLUGIN_FACTORY returns, because that is
        what the adapter reaches: `getattr(adapter, "plugin_server", adapter)`.
        """
        await self.search_engine.stop()
