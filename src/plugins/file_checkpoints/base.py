"""What every file_checkpoints part shares: configuration, the store root, the hook names, per-session locks, call keys, retention."""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Set, Tuple

from agent_system.chat_actions import starts_a_turn
from agent_system.file_rewind import (
    register_file_rewinder,
    unregister_file_rewinder,
)
from agent_system.hooks import HookContext, HookResult, SchemaBasedPluginHook
from agent_system.servers.agent.components.session_tracking import session_chain
from agent_system.servers.agent.components.status_forwarding import run_is_live, run_streams
from agent_system.services.user_data import register_user_data_holder

from .cleanup import clear_lost_caches, clear_stale_scratch
from .fs import ABSENT, DIR, State
from .snapshot import Caches, Limits, Snapshot
from .store import (
    Change,
    Turn,
    journals_older_than,
    older_than,
)
from .turns import TurnRef

logger = logging.getLogger(__name__)


#: Runs whose session and turn are kept for the sub-runs under them.
MAX_RUNS = 10000


#: Calls waiting for their post hook.
MAX_PENDING = 10000


#: Seconds between sweeps of the run map.
SWEEP_SECONDS = 60.0


#: Sessions whose current turn / parent session is kept in memory.
MAX_CACHED_SESSIONS = 256


#: How far up the links to a parent session a sub-session is followed.
MAX_SUB_DEPTH = 8


#: What the framework appends to a run's id for a run it starts under it: a tool
#: call (next_internal_tool_request_id), a script's call (tool_script), a sub-agent.
_SUB_RUN = re.compile(r"^_(\d{3}|ts\d+|sub_|async_)")


#: Files named per checkpoint in a listing.
LISTED_FILES = 5


#: Records whose rows a listing keeps to read on from (_changes_read_on).
MAX_LISTED_RECORDS = 8


_DAY = 86400.0


def _run_live(request_id: str) -> bool:
    """Whether the run a call belongs to is going. A script's calls (tool_script) carry ids derived from
    their run's -- <run>_NNN_tsNN, through the MCP gateway <run>_NNN_<hex>_mcpNNN, NNN past 999 after long
    -- which no status forwarder extends, so run_is_live alone took them for ended: their looks were let go
    mid-call. As in _run_ref: a run the id extends with what the framework appends, and that run ITSELF
    streams (run_streams) -- run_is_live on the cut id let "sub_x" live while any sub-agent ran, and a
    client's ended "job_001" while its "job_002" did."""
    if run_is_live(request_id):
        return True
    run = request_id
    while "_" in run:
        run = run.rsplit("_", 1)[0]
        if _SUB_RUN.match(request_id[len(run):]) and run_streams(run):
            return True
    return False


def _read_source(source: Optional[Path], limit: int) -> Optional[bytes]:
    """The bytes a look kept of a file before a call, when there are no more than ``limit`` of them."""
    if source is None:
        return None
    try:
        if source.stat().st_size > limit:
            return None
        return source.read_bytes()
    except OSError:
        return None


def _pass(context: HookContext) -> HookResult:
    return HookResult(success=True, modified=False, context=context)


def _inferred_operation(arguments: Mapping[str, Any]) -> Optional[str]:
    """manage_sub_agent's operation where the model left it out, read as the
    manager reads it (SubAgentManagerServer._infer_operation)."""
    has_type = bool(arguments.get("agent_type"))
    has_id = bool(arguments.get("instance_id"))
    has_prompt = bool(arguments.get("message") or arguments.get("task"))
    if has_type and not has_id:
        return "create"
    if has_id and has_prompt and not has_type:
        return "continue"
    return None


@dataclass(frozen=True)
class RunRef:
    """Where a run's changes are recorded: whose session, which turn."""

    user_id: str
    session_id: str
    turn: TurnRef
    #: The person deleted the session while the run went on: nothing is recorded for it any more.
    forgotten: bool = False


@dataclass(frozen=True)
class Pending:
    """A path a call is about to change, waiting for the state it leaves."""

    user_id: str
    session_id: str
    change_id: int
    path: str
    created: bool
    #: Of a row this call made: the state it found, as the look at it read it.
    before: Optional[State] = None


def _held_parent(session_id: str) -> str:
    """The session ``session_id`` runs below as this process holds it -- an agent
    called as a tool runs on one of its own below its caller's -- or ""."""
    chain = session_chain(session_id)
    return chain[1] if len(chain) > 1 else ""


class _CachedTurn:
    """A turn read off a conversation, with its head message held."""

    def __init__(self, ref: TurnRef, messages: Sequence[Any]):
        self.ref = ref
        found = [i for i, message in enumerate(messages) if starts_a_turn(message)]
        self.head_position = found[-1]
        self.head = messages[self.head_position]


@dataclass
class _ReadRows:
    """The rows a listing read of one record, and where it read them up to (Journal.tally)."""
    journal_id: str
    top_id: int
    top_seq: int
    rows: Dict[int, Change]


class _Budget:
    """How much one call may still keep. ``kept``: the digests the record holds already, which take no room."""

    def __init__(self, entries: int, content_bytes: int, kept: Set[str]):
        self.entries = entries
        self.bytes = content_bytes
        self.kept = kept


def inside_roots(path: str, roots: Sequence[Path]) -> bool:
    """Whether ``path`` lies inside one of ``roots`` -- judged by its parent,
    resolved: a rewind never follows the last component (fs module), so a link
    there is replaced or removed, never written through."""
    candidate = Path(path)
    try:
        resolved = candidate.parent.resolve() / candidate.name
    except (OSError, ValueError):
        return False
    return any(resolved == root or root in resolved.parents for root in roots)


def _redirected(path: str) -> str:
    """Why ``path`` is reached through a link now, or "".

    Recorded paths are canonical -- the tool servers resolve them before they
    write. A parent that no longer resolves to itself has a link in its chain:
    written through it, a rewind lands on a file it has no record of (a link
    this very rewind put back higher up included), inside the root or out of it.
    """
    parent = Path(path).parent
    try:
        resolved = parent.resolve()
    except (OSError, ValueError):
        return "its directory cannot be resolved"
    if resolved != parent:
        return f"a link now stands in its path ({_display(str(parent))} leads to {_display(str(resolved))})"
    return ""


def _display(path: str) -> str:
    try:
        return str(Path(path).relative_to(Path.cwd()))
    except ValueError:
        return path


def _change_label(before: State, after: Optional[State]) -> str:
    if after is None:
        return "changed (not confirmed)"
    if before.kind == ABSENT:
        return "created" if after.kind != DIR else "created dir"
    if after.kind == ABSENT:
        return "deleted" if before.kind != DIR else "removed dir"
    return "modified"


def _one_row_per_turn(rows: List[Change]) -> List[Change]:
    """A turn holds one row per path -- unless one file was recorded under two
    spellings in one step, before it existed under either. Those rows are one:
    the state before the first, what the last call left."""
    merged: List[Change] = []
    for row in rows:
        # Only a row recorded while its spelling did not exist yet: one that
        # found a file (the person's, put there under another spelling since the
        # first call) is a change the chain check has to see.
        # And only when the first did not exist either: a pair whose first row
        # found a file is chain-consistent when it is the agent's own doing (the
        # first call removed it), and a person's delete in between must show.
        if merged and merged[-1].turn_seq == row.turn_seq and row.before.kind == ABSENT \
                and merged[-1].before.kind == ABSENT:
            first = merged[-1]
            last = row if row.after_seq >= first.after_seq else first
            merged[-1] = Change(id=first.id, turn_seq=first.turn_seq, path=first.path, server=first.server,
                                tool=first.tool, before=first.before, after=last.after,
                                outside=first.outside or row.outside, after_seq=last.after_seq,
                                changed_at=max(first.changed_at, row.changed_at))
            continue
        merged.append(row)
    return merged


def _as_planned(now: State, planned: State) -> bool:
    """Whether a path is still as the plan found it (an unreadable one counts as
    unchanged only while it stays unreadable)."""
    return now.kind == planned.kind and now.digest == planned.digest


def _first_records(turns: Sequence[Turn]) -> Dict[str, int]:
    """Turn key -> the oldest record made in it or in any turn after it on its
    branch (every recorded turn whose key it is, or whose ancestors hold it)."""
    first: Dict[str, int] = {}
    for turn in turns:
        for key in (*turn.ancestors, turn.key):
            if key not in first or turn.seq < first[key]:
                first[key] = turn.seq
    return first


def _order(pos: float, turn: Turn, first: Dict[str, int]) -> Tuple[Any, ...]:
    """Where a recorded turn stands among the others.

    First its position in the conversation. Turns dropped behind the same turn
    share a position; among them the tree decides: a turn comes after every
    turn it grew from (its ancestors' key is a prefix of its own), and sibling
    branches by the oldest record made in each. Depth alone put a grandchild
    of an early branch behind a later sibling, and a rewind to that sibling
    deleted what the grandchild had left -- kept, and on disk when the
    sibling began. A turn's record is made by its first change, so the record
    order alone was wrong too: an async sub-agent of an earlier turn may write
    after a later turn did.
    """
    return (pos, tuple(first[key] for key in (*turn.ancestors, turn.key)), turn.seq)


def _effective(change: Change) -> bool:
    return change.after is None or not change.before.same(change.after)


def _stamp(epoch: float) -> Optional[str]:
    """A moment for the listing: ISO 8601 in UTC, to the second; None for none."""
    return datetime.fromtimestamp(epoch, timezone.utc).isoformat(timespec="seconds") if epoch else None


#: How a call that was recorded except for what the look does not see is named (_record_snapshot_held).
_PARTLY = " (partly not recorded: "


def _untracked_lines(untracked: List[dict]) -> List[str]:
    """What a rewind did not put back, in words: calls that left no record at all, and calls recorded except
    for a part the look does not see. One line for both said of a build "whatever it changed is still as it
    left it", when only its ignored output was."""
    whole = [u for u in untracked if _PARTLY not in u["tool"]]
    partly = [(u["tool"].partition(_PARTLY), u["count"]) for u in untracked if _PARTLY in u["tool"]]
    lines: List[str] = []
    if whole:
        calls = ", ".join(f"{u['tool']} x{u['count']}" for u in whole)
        lines.append(f"  Not tracked: {calls} -- whatever they changed is still as they left it.")
    if partly:
        calls = ", ".join(f"{name} x{count} ({what.removesuffix(')')})" for (name, _, what), count in partly)
        lines.append(f"  Partly tracked: {calls} -- that part is still as they left it.")
    return lines


def _files(changes: Sequence[Change]) -> List[dict]:
    return [{"path": c.path, "change": _change_label(c.before, c.after), "changed_at": _stamp(c.changed_at)}
            for c in changes]


def _listing_text(entries: List[dict]) -> str:
    if not entries:
        return "No file changes are recorded for this session."
    lines = ["File checkpoints -- /rewind <n> puts the files back as they were before checkpoint n:"]
    for entry in entries:
        where = (f"turn {entry['turn']}" if not entry["dropped"]   # else /undo or a compaction took it out
                 else f"no longer in the conversation (after turn {entry['after_turn']})" if entry["after_turn"]
                 else "no longer in the conversation")
        files, count = entry["files"], entry["file_count"]
        shown = ", ".join(f"{f['change']} {_display(f['path'])}" for f in files[:LISTED_FILES])
        more = f", +{count - LISTED_FILES} more" if count > LISTED_FILES else ""
        lines.append(f"  {entry['number']:>2}  {where}: \"{entry['question']}\"")
        if count:
            lines.append(f"      {count} file(s): {shown}{more}")
        lines.extend("    " + line.strip() for line in _untracked_lines(entry["untracked"]))
    return "\n".join(lines)


class CheckpointsBase(SchemaBasedPluginHook):
    """What every file_checkpoints part shares: configuration, the store root, the hook names, per-session locks, call keys, retention."""

    def __init__(self, plugin_dir: Path | str, name: str = "file_checkpoints",
                 server_config: Any = None):
        super().__init__(plugin_dir)
        self.instance_name = name
        config = dict(self.get_config())
        instance_config = getattr(server_config, "config", None) if server_config is not None else None
        if isinstance(instance_config, Mapping):
            config.update(instance_config)
        self.root = self._storage_root(config.get("storage_path"))
        self.max_checkpoints = max(1, int(config.get("max_checkpoints", 50)))
        self.max_file_bytes = max(0, int(config.get("max_file_bytes", 10 * 1024 * 1024)))
        self.max_call_bytes = max(0, int(config.get("max_call_bytes", 256 * 1024 * 1024)))
        self.max_session_bytes = max(0, int(config.get("max_session_bytes", 512 * 1024 * 1024)))
        self.max_entries_per_call = max(1, int(config.get("max_entries_per_call", 2000)))
        # Destructive, so off unless the operator asks for it.
        self.retention_days = float(config.get("retention_days", 0) or 0)
        self.untracked_tools = tuple(str(p) for p in (config.get("untracked_tools") or ()))
        self.snapshot_untracked = bool(config.get("snapshot_untracked", True))
        self.snapshot_limits = Limits(
            file_bytes=self.max_file_bytes,
            files=max(1, int(config.get("snapshot_max_files", 5000))),
            total_bytes=max(0, int(config.get("snapshot_max_bytes", 512 * 1024 * 1024))))
        #: Calls looked at before (snapshot), waiting for the look after: call key -> [(ref, tool, snapshot)]
        #: in call order (two calls without an id and with the same arguments share a key, as in _pending)
        self._snapshots: "OrderedDict[Tuple[Any, ...], List[Tuple[RunRef, str, Snapshot]]]" = OrderedDict()
        self._caches: Dict[str, Caches] = {}
        self._quietly(lambda: clear_stale_scratch(self.root / ".snapshots"))
        self._runs: "OrderedDict[str, Tuple[RunRef, float]]" = OrderedDict()
        self._last_sweep = time.monotonic()
        self._pending: "OrderedDict[Tuple[Any, ...], List[List[Pending]]]" = OrderedDict()
        self._turn_cache: Dict[str, Tuple[int, Any, Optional["_CachedTurn"]]] = {}
        #: record directory -> the rows its last listing read, to read on from (_changes_read_on)
        self._listed: "OrderedDict[str, _ReadRows]" = OrderedDict()
        # (user, session) -> the parent its stored record names; only found links (_stored_parent)
        self._parents: "OrderedDict[Tuple[str, str], str]" = OrderedDict()
        self._journal_runs: Dict[Tuple[str, str], Set[str]] = {}
        self._locks: Dict[str, List[Any]] = {}
        self._locks_guard = threading.Lock()
        self._warned_agents: Set[str] = set()
        self._last_retention = 0.0
        #: (record directory, change id) -> calls whose post hook is still to come
        self._awaiting: Dict[Tuple[str, int], int] = {}
        self._pending_since: Dict[Tuple[Any, ...], float] = {}
        #: Records of sessions the person deleted in this process: never made again.
        self._forgotten: "OrderedDict[str, float]" = OrderedDict()
        self._awaiting_guard = threading.Lock()
        self._apply_retention()
        register_file_rewinder(self)
        # a deleted user's records go with the account (agent_system/services/user_data.py)
        register_user_data_holder(name, self)

    def get_schema_data(self) -> dict:
        """The schema with ``{{ name }}`` filled in: the catalogue reads the panel's endpoint from it, and the
        hook base loads the file as it lies."""
        from agent_system.plugins.schema_loader import load_schema_from_dir
        return load_schema_from_dir(self.plugin_dir, {"name": self.instance_name})

    def get_web_router(self):
        """The Files panel (web.py)."""
        from .web import build_router
        return build_router(self)

    def get_static_assets(self) -> Path:
        return Path(__file__).parent / "static"

    @staticmethod
    def _storage_root(configured: Any) -> Path:
        if configured:
            path = Path(str(configured))
            if not path.is_absolute():
                from agent_system.paths import PROJECT_ROOT
                path = PROJECT_ROOT / path
            return path
        # Beside the sessions, wherever they are (AGENT_SESSION_STORAGE_PATH):
        # an isolated API or a test run keeps its checkpoints with its sessions.
        from agent_system.core.session_presence import sessions_dir
        return sessions_dir().parent / "file_checkpoints"

    @property
    def before_hook_name(self) -> str:
        return f"{self.instance_name}.record_before_change"

    @property
    def after_hook_name(self) -> str:
        return f"{self.instance_name}.record_after_change"

    async def stop_plugin(self) -> None:
        unregister_file_rewinder(self)

    # --- which session and turn -------------------------------------------

    @contextmanager
    def _lock(self, directory: Path) -> Iterator[None]:
        """Hold the lock of one record in this process -- by its directory, which
        is what the retention sweep has in hand too.

        One lock per record, kept only while someone holds or waits for it: a lock
        per record ever touched grew with every session, and a shared stripe made
        one session's recording wait for another session's rewind.
        """
        key = str(directory)
        with self._locks_guard:
            entry = self._locks.setdefault(key, [threading.Lock(), 0])
            entry[1] += 1
        try:
            with entry[0]:
                yield
        finally:
            with self._locks_guard:
                entry[1] -= 1
                if entry[1] == 0 and self._locks.get(key) is entry:
                    del self._locks[key]

    @staticmethod
    def _quietly(work: Any) -> None:
        try:
            work()
        except Exception:  # noqa: BLE001 - housekeeping; the record is written
            logger.warning("file_checkpoints: housekeeping failed", exc_info=True)

    @staticmethod
    def _call_key(context: HookContext) -> Tuple[Any, ...]:
        call = context.tool_call or {}
        if call.get("id"):
            return (context.request_id, call.get("id"))
        try:
            arguments = json.dumps(call.get("arguments"), sort_keys=True, default=str)
        except (TypeError, ValueError):
            arguments = repr(call.get("arguments"))
        return (context.request_id, call.get("name"), arguments)

    # --- recording (worker thread) -----------------------------------------

    def _apply_retention(self) -> None:
        if self.retention_days <= 0:
            return
        for directory in journals_older_than(self.root, self.retention_days * _DAY):
            with self._lock(directory):
                if not older_than(directory, self.retention_days * _DAY):
                    continue              # written while this waited for its lock
                logger.info("file_checkpoints: dropping the record of %s (older than %g days)",
                            directory, self.retention_days)
                shutil.rmtree(directory, ignore_errors=True)

    def _maybe_apply_retention(self) -> None:
        """Once a day, and at a process's first record: old records, and what the looks left behind."""
        if time.time() - self._last_retention < _DAY:
            return
        self._last_retention = time.time()
        self._quietly(lambda: clear_stale_scratch(self.root / ".snapshots"))
        self._quietly(lambda: clear_lost_caches(self.root / ".snapshots"))
        self._apply_retention()

    # --- the rewinder ------------------------------------------------------
