"""Which paths a tool call is about to change -- asked of the tool server itself.

Only tools whose writes can be named before they happen are recorded, and
each is resolved by the server's OWN sandbox (``file_ops``' PathValidator,
``media_ops``' PathSandbox): the path recorded is the path the tool will
write, not a second reading of the arguments that could drift from it. A
path the sandbox refuses is not recorded -- the tool refuses it too.

Keyed by the server's TYPE, since an instance may be named anything
(``coder_fs`` and ``workspace_file_ops`` are file_ops).

Tools that change files in ways nobody can name beforehand -- a shell
command, Claude Code, a Blender script, a state machine whose activities pass
no hook -- are not recorded but COUNTED (``UNTRACKED``): a rewind says which
of them ran, so nobody takes "restored" for "as it was".
"""
from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, FrozenSet, Iterable, List, Mapping, Optional, Tuple

from agent_system.utils.params import flag_param
from agent_system.utils.path_sandbox import holds_secrets, is_link, is_secret, is_way_to_secrets

logger = logging.getLogger(__name__)

#: Tools that change files without naming them, by server type ("*": all its tools). Not here: a tool that
#: writes only its plugin's own store (json_store, memory, todo) or another machine (ssh_control's execute),
#: and a script runner whose calls pass the hooks themselves (tool_script).
UNTRACKED: Dict[str, FrozenSet[str]] = {
    "terminal": frozenset({"execute"}),
    "coding_cli": frozenset({"run_task"}),
    "blender": frozenset({"execute", "screenshot", "export"}),
    # check, run and play execute the project's own scripts; observe writes its screenshots.
    "godot": frozenset({"setup", "import_assets", "check", "run", "script", "export", "scene", "node", "play",
                        "observe", "command"}),
    "audio_ops": frozenset({"cut", "merge", "create", "mix", "volume", "compress_silence"}),
    "image_compose": frozenset({"render"}),
    "image_gen": frozenset({"generate"}),
    "speech_gen": frozenset({"synthesize"}),
    "comfyui": frozenset({"workflow"}),
    "sqlite_query": frozenset({"execute_sql"}),
    "web_scraper": frozenset({"download"}),
    "ssh_control": frozenset({"download_file"}),
    "mail": frozenset({"attachment"}),
    "forge": frozenset({"repo"}),
    "setup": frozenset({"llm_write", "llm_price", "config_write"}),
    "okf": frozenset({"write_concept", "append_log", "reindex"}),
    # A machine's tool: activities are called by the framework and pass no hook.
    "stategraph": frozenset({"save_machine", "run_machine", "run_workflow", "send_event", "control_run"}),
}
#: Why a call is counted, or partly so, whose work goes on after it returned.
IN_BACKGROUND = "it goes on in the background"
STILL_GOING = "it was still going when the call returned"


@dataclass(frozen=True)
class Target:
    """One path a call changes."""

    path: Path
    #: A directory whose entries go with it (recursive delete, the source of a move).
    with_contents: bool = False
    #: Where the entries of ``path`` land (the destination of a directory move).
    contents_to: Optional[Path] = None


@dataclass
class Plan:
    """What a call changes: the paths, and the directories it may create."""

    targets: List[Target] = field(default_factory=list)


def server_instance(agent: Any, server: str) -> Any:
    registry = getattr(agent, "registry", None)
    if registry is None or not server or "." in server:
        return None
    try:
        return registry.get(server)
    except KeyError:
        return None
    except Exception:  # noqa: BLE001 - a registry that cannot answer names no server
        logger.debug("file_checkpoints: no server %s", server, exc_info=True)
        return None


def server_type(agent: Any, server: str, instance: Any) -> Optional[str]:
    """The plugin type of ``server``: from the config it was built with, else
    from the configuration system (as tool_approval reads it)."""
    declared = getattr(getattr(instance, "server_config", None), "type", None)
    if isinstance(declared, str) and declared:
        return declared
    system_config = getattr(agent, "system_config", None)
    if system_config is None or not server:
        return None
    try:
        from agent_system.config.settings import get_tool_server_config
        return getattr(get_tool_server_config(server, system_config), "type", None)
    except Exception:  # noqa: BLE001 - an unknown server has no type
        return None


def tool_of(server: str, name: str) -> str:
    """The tool's own name: ``coder_fs_manage`` -> ``manage``."""
    prefix = f"{server}_"
    return name[len(prefix):] if name.startswith(prefix) else name


def server_roots(instance: Any, reachable: bool = False) -> Tuple[Path, ...]:
    """The directories a file tool server may touch, resolved -- and spelled the
    way their directories are stored, like every recorded path: a root
    configured as "bücher" for a folder stored as "Bücher" (case, NFC/NFD) put
    every path of that server outside it. ``reachable``: those it may write but
    does not search as well -- to judge a path by, not to walk."""
    roots: Any = ()
    for attribute in (*(("reachable_roots",) if reachable else ()), "file_access_roots", "allowed_roots"):
        value = getattr(instance, attribute, None)
        if callable(value):
            value = value()
        if value:
            roots = value
            break
    else:
        roots = getattr(getattr(instance, "sandbox", None), "roots", ()) or ()
    return _spelled(roots)


def _validator_of_the_run(instance: Any, tool: str) -> Any:
    """file_ops's sandbox for a call of ``tool`` in the run under way: only the folder its tool bindings hold it
    to. Beside that lie the files of other runs; recorded as this run's, a rewind would undo their work.
    ValueError where the call is refused."""
    of_the_run = getattr(instance, "validator_of_the_run", None)
    return of_the_run(tool) if callable(of_the_run) else getattr(instance, "validator", None)


def roots_of_the_run(instance: Any) -> Tuple[Path, ...]:
    """``server_roots``, for the run under way (_validator_of_the_run / sandbox_of_the_run)."""
    if callable(getattr(instance, "validator_of_the_run", None)):
        return _spelled(_validator_of_the_run(instance, "manage").allowed_dirs)
    of_the_run = getattr(instance, "sandbox_of_the_run", None)
    if callable(of_the_run):
        return _spelled(of_the_run("save").roots)
    return server_roots(instance)


def _spelled(roots: Iterable[Any]) -> Tuple[Path, ...]:
    from .fs import spelled_on_disk

    listings: dict = {}
    return tuple(spelled_on_disk(Path(root).resolve(), listings) for root in roots)


def _missing_parents(path: Path) -> List[Target]:
    """The directories a write creates on its way to ``path`` (outermost first)."""
    missing: List[Path] = []
    parent = path.parent
    while parent != parent.parent and not parent.exists():
        missing.append(parent)
        parent = parent.parent
    return [Target(p) for p in reversed(missing)]


def _refuse_private(*paths: Path) -> None:
    """PermissionError where a delete, move or rename is refused for the private files it would take along: planned,
    their contents would be recorded before the tool says no."""
    for path in paths:
        if is_secret(path) or is_way_to_secrets(path) or (not is_link(path) and holds_secrets(path)):
            raise PermissionError(path)


def _file_ops_plan(instance: Any, tool: str, arguments: Mapping[str, Any]) -> Optional[Plan]:
    if getattr(instance, "read_only", False):
        return None
    if tool not in ("replace_string_in_file", "manage"):
        return None
    validator = _validator_of_the_run(instance, tool)
    if validator is None:
        return None
    # write=True as the tool's own checks: a read reads past an imagined root (/workspace/...), a change
    # does not -- planned without it, a refused delete behind one recorded the whole tree it pointed at.
    if tool == "replace_string_in_file":
        path = arguments.get("filePath")
        if not isinstance(path, str) or not path:
            return None
        return Plan([Target(validator.validate_path(path, must_exist=True, write=True))])
    operation = arguments.get("operation")
    path = arguments.get("path")
    if not isinstance(path, str) or not path:
        return None
    if operation == "create":
        target = validator.validate_path(path, write=True)
        return Plan(_missing_parents(target) + [Target(target)])
    # A delete, a move and a rename act on a link itself (validate_entry), a create and an edit on its target.
    if operation == "delete":
        source = validator.validate_entry(path)
        _refuse_private(source)
        return Plan([Target(source, with_contents=True)])
    if operation == "move":
        destination = arguments.get("destination")
        if not isinstance(destination, str) or not destination:
            return None
        source = validator.validate_entry(path)
        target = validator.validate_entry(destination, must_exist=False)
        _refuse_private(source, target)
        wanted = Path(destination).name     # as the tool: an entry that is there is given another case of its name
        if wanted.casefold() == target.name.casefold():
            target = target.with_name(wanted)
        return Plan([Target(source, with_contents=True, contents_to=target)]
                    + _missing_parents(target) + [Target(target)])
    if operation == "rename":
        new_name = arguments.get("new_name")
        if not isinstance(new_name, str) or not new_name or "/" in new_name or "\\" in new_name:
            return None
        source = validator.validate_entry(path)
        target = source.parent / new_name
        validator.validate_entry(str(target), must_exist=False)     # raises where the tool will refuse
        _refuse_private(source, target)
        return Plan([Target(source, with_contents=True, contents_to=target), Target(target)])
    return None


def _media_ops_plan(instance: Any, tool: str, arguments: Mapping[str, Any]) -> Optional[Plan]:
    if tool != "save":
        return None
    of_the_run = getattr(instance, "sandbox_of_the_run", None)
    sandbox = of_the_run(tool) if callable(of_the_run) else getattr(instance, "sandbox", None)
    path = arguments.get("path")
    if sandbox is None or getattr(sandbox, "read_only", False) or not isinstance(path, str) or not path:
        return None
    target = sandbox.resolve(path, write=True)
    return Plan(_missing_parents(target) + [Target(target)])


_PLANNERS = {"file_ops": _file_ops_plan, "media_ops": _media_ops_plan}


def recorded_types() -> Iterable[str]:
    return _PLANNERS.keys()


def plan_for(kind: Optional[str], instance: Any, tool: str, arguments: Mapping[str, Any]) -> Optional[Plan]:
    """The paths a call of ``tool`` on a server of type ``kind`` changes, or
    None when it changes none that can be named (or the server will refuse it)."""
    planner = _PLANNERS.get(kind or "")
    if planner is None or instance is None:
        return None
    try:
        return planner(instance, tool, arguments)
    except (FileNotFoundError, NotADirectoryError):
        return None           # the tool refuses a path that is not there
    except Exception as exc:  # noqa: BLE001 - the sandbox refused it: so will the tool
        logger.debug("file_checkpoints: %s/%s not recorded: %s", kind, tool, exc)
        return None


def is_untracked(kind: Optional[str], tool: str, extra: Iterable[str] = ()) -> bool:
    """Whether a call of ``tool`` on a server of type ``kind`` changes files
    without naming them. ``extra``: more ``type/tool`` patterns (fnmatch)."""
    if not kind:
        return False
    listed = UNTRACKED.get(kind)
    if listed is not None and ("*" in listed or tool in listed):
        return True
    return any(fnmatch.fnmatchcase(f"{kind}/{tool}", pattern) for pattern in extra)


def runs_in_background(kind: Optional[str], tool: str, arguments: Mapping[str, Any]) -> bool:
    """Whether the call only starts its work and returns: what it changes comes after any look."""
    return (kind, tool) == ("terminal", "execute") and flag_param(dict(arguments), "background")


def still_going(tool_result: Any) -> bool:
    """Whether a call that returned says its work goes on: a coding CLI's run, a state machine's."""
    result = tool_result.get("result") if isinstance(tool_result, Mapping) else None
    if not isinstance(result, Mapping):
        return False
    return result.get("state") == "running" or result.get("run_status") in ("running", "waiting")
