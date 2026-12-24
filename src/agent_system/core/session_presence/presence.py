"""SessionPresence: holding a session, letting it go, and when it is woken.

The lock files under one sessions directory as this process sees them: its own holds, counted and nested; the markers
beside a lock file (<session>.pending, .taken, .woken, .stopped); and notify(), which decides whether input that waits wakes
the session. A stop is answered from memory by the process that holds the session (``_stops``) and by
<session>.stopped once it has let go. presence_for() hands out the one store per directory.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from ...config.models import SessionPresenceConfig
from ...paths import PROJECT_ROOT, data_path
from ..request_context import in_request_tree
from ..session_ids import is_session_id, user_dir_of
from .lockfile import (_BINARY, _drop, _lock, _open_locked, _past_a_refusal, _read, _unlink, _unlock_and_close,
                       _write)
from .process import INPUT_WAITING, _own_start, alive, runs_here, spawn_wake, wake_depth

logger = logging.getLogger(__name__)

# How long a hold waits for a wake that is being started: that has the lock file for the length of a process start,
# and is no reason to turn a run away.
_WAKE_PATIENCE = 0.5
_RETRY_WAIT = 0.02  # waiting costs a thread here, not a core


class SessionBusy(RuntimeError):
    """Another process runs the session, so this one must not write it too."""

    def __init__(self, session_id: str, agent: str = ""):
        self.session_id = session_id
        self.agent = agent
        super().__init__(f"Session {session_id} is running in another process"
                         + (f" (agent {agent})" if agent else ""))


def sessions_dir() -> Path:
    """Where the session files are: AGENT_SESSION_STORAGE_PATH if set (a woken run inherits it from the process that
    woke it), else ``sessions`` in the data directory."""
    return Path(os.getenv("AGENT_SESSION_STORAGE_PATH") or PROJECT_ROOT / data_path("sessions"))


def _stored_session(path: Path) -> Optional[dict[str, Any]]:
    """What the session file says about itself: the agent it was saved on, and whether it is a sub-agent's, which only
    the run that spawned it may start. None where no session is."""
    try:
        content = json.loads(path.read_bytes())   # read first: kept open while parsed, it could not be replaced (Windows)
    except (OSError, ValueError):
        return None
    if not isinstance(content, dict):
        return None
    return {"agent": content.get("agent_name") or "",
            "sub_agent": bool(content.get("parent_session"))}


def _probe(path: Path) -> Optional[dict[str, Any]]:
    """What a lock file says -- running or waking -- or None: no file, or one
    nobody holds any more, which goes."""
    try:
        fd = os.open(path, os.O_RDWR | _BINARY)
    except OSError:
        return None
    locked = _lock(fd)
    try:
        content = _read(fd)
    except OSError:
        content = {}
    if alive(content.get("wake_pid"), content.get("wake_started")):
        # Before the lock on purpose: notify() keeps the file locked while it
        # starts the run, and a session being woken is not one that runs.
        _unlock_and_close(fd) if locked else os.close(fd)
        return {"status": "waking", "agent": ""}
    if not locked:
        os.close(fd)
        return {"status": "running", "agent": content.get("agent", "")}
    _drop(fd, path)
    return None


def remove_session_files(session_file: Path, keep_stop: bool = False) -> None:
    """Remove what presence keeps beside the file of a session that is deleted. ``keep_stop``: of one that may come
    back (the archive), which waits for its user after a stop all the same. A lock file somebody holds stays; its
    holder removes it as it lets go."""
    _probe(session_file.with_suffix(".lock"))
    for suffix in (".pending", ".taken", ".woken") if keep_stop else (".pending", ".taken", ".woken", ".stopped"):
        _unlink(session_file.with_suffix(suffix))


def _take(path: Path, session_id: str) -> Optional[int]:
    """The locked handle for a session nobody holds; None while a wake of it is being started, for the caller to
    wait out. Raises SessionBusy for one another process runs: who holds it is read off the file itself."""
    fd = _open_locked(path)
    if fd is not None:
        return fd
    state = _probe(path)
    # A hold names its agent (hold() writes it under the lock). A locked file that names none is notify()
    # starting a wake -- before its marker, between truncate and write (_write) -- or a woken run that ended at once.
    if not (state and state["status"] == "running" and state["agent"]):
        return None
    # Asked once more before it is reported: the holder may have let go between the attempt above and this
    # answer, and only an attempt at the lock can tell. It narrows the window, nothing closes it.
    try:
        fd = _open_locked(path)
    except OSError:
        fd = None   # the file will not open: what is known is that somebody holds it
    if fd is None:
        raise SessionBusy(session_id, state["agent"])
    return fd


#: Request ids of the runs their user stopped, noted where the stop is made.
#: ponytail: one id per user stop for the life of the process.
_stops: set[str] = set()
_stops_lock = threading.Lock()


#: The reasons a marker keeps, and how long each may be: a ring per finished job of a long turn would grow it.
_REASONS_MAX = 6
_REASON_CHARS = 200


def _line(reason: str) -> str:
    """A reason as the marker keeps it and a woken turn is told it."""
    return " ".join(reason.split())[:_REASON_CHARS].strip()


_ring_lock = threading.Lock()


def _ring(pending: Path, reason: str) -> None:
    """Set the marker, with ``reason`` as a line of it (none for ""). One ring at a time: Windows appends in two
    steps, and of two jobs that end at once one line went over the other."""
    with _ring_lock, _past_a_refusal(lambda: open(pending, "a", encoding="utf-8")) as marker:   # a holder may be taking it
        if _line(reason):
            marker.write(_line(reason) + "\n")


def _reasons(pending: Path) -> list[str]:
    """The reasons in a marker, each once, the latest kept; [] for none or no marker."""
    try:
        lines = pending.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    kept = list(dict.fromkeys(line.strip() for line in lines if line.strip()))
    return kept[-_REASONS_MAX:]


def _belongs(request_id: str, run: str) -> bool:
    """A run's tool calls, sub-agents and agent-as-tool runs carry its id as a prefix."""
    return in_request_tree(request_id, run)


def _note(request_id: str) -> None:
    if request_id:
        with _stops_lock:
            _stops.add(request_id)


def note_stop(request_id: str) -> None:
    """Its user stopped this run -- the web chat's Stop, Ctrl-C in a CLI. Not for a run that fails, nor for a caller
    ending its sub-agent: no user stopped those.

    A session this process holds and whose last run it was is marked on disk at once: a process that ends before it
    lets go must not take the stop with it."""
    if not request_id:
        return
    _note(request_id)
    with _stores_lock:
        stores = list(_stores.values())
    for store in stores:
        store._mark_stopped(request_id)


def forget_stop(request_id: str) -> None:
    """A new run begins under an id a caller chose (a job queue sends a run again under its id): the stops of earlier
    runs in line with it, above or below, are over."""
    with _stops_lock:
        _stops.difference_update([run for run in _stops if _belongs(run, request_id) or _belongs(request_id, run)])


def stop_noted(request_id: str) -> bool:
    """Whether this very run was stopped: what a run asks as it begins, for a stop that came before it could hear one.
    Not the run it belongs to (stopped_by_user): a machine that waited goes on in a later request, under ids below the
    one that was stopped."""
    with _stops_lock:
        return request_id in _stops


def stopped_by_user(request_id: str) -> bool:
    """Whether this run, or the run it belongs to, was stopped by its user."""
    if not request_id:
        return False
    with _stops_lock:
        return any(_belongs(request_id, run) for run in _stops)


@dataclass
class _Hold:
    """This process's hold on a session."""
    fd: int
    stored: bool        # its session had a file as it was taken: with none left at the end, it was deleted meanwhile
    holds: int = 1
    last_run: str = ""  # the run that took it last: how that one ended is the session's
    runs: set[str] = field(default_factory=set)  # the runs that took it while held, not nested ones


class SessionPresence:
    """The lock files under one sessions directory, and the wake rules over them."""

    def __init__(self, root: str | Path, max_wake_depth: int = 3):
        self.root = Path(root)
        self.max_wake_depth = max_wake_depth
        #: What a wake is judged by before it is started (_wake_refusal; presence_for sets it). None: not judged.
        self.system_config: Any = None
        self._held: dict[Path, _Hold] = {}
        self._guard = threading.Lock()

    def _user_dir(self, user_id: str) -> Path:
        return user_dir_of(self.root, user_id)  # the session store's own rule

    def _lock_path(self, session_id: str, user_id: str) -> Optional[Path]:
        if not user_id or not is_session_id(session_id):
            return None
        return self._user_dir(user_id) / f"{session_id}.lock"

    def hold(self, session_id: str, user_id: str, agent_name: str, run: str = "") -> bool:
        """This process has the session in hand. Holds nest. ``run``: the request id of a run (the agent loop). Its hold
        lifts a stop mark, no other hold does, and it is the session's last run unless it runs inside a run that took
        the session in this hold (an agent-as-tool on its caller's session).

        Raises SessionBusy while another process runs the session: both would write the conversation, and the last
        save would win. False means the disk refused: the run goes on unheld rather than not at all.
        """
        path = self._lock_path(session_id, user_id)
        if path is None:
            return False
        deadline = time.monotonic() + _WAKE_PATIENCE
        while True:
            # One attempt under the guard, the wait outside it: the wake being started may be this process's own
            # (notify), whose hold cannot be registered -- for this one to nest in -- while the guard is taken.
            with self._guard:
                entry = self._held.get(path)
                if entry is not None:
                    entry.holds += 1
                    if run and not any(_belongs(run, taken) for taken in entry.runs):
                        entry.last_run = run
                        entry.runs.add(run)
                        _unlink(path.with_suffix(".stopped"))   # a run takes it: whatever stopped is over
                    return True
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    fd = _take(path, session_id)
                except OSError as exc:
                    logger.warning("Session presence: could not hold %s: %s", session_id, exc)
                    return False
                if fd is not None:
                    if run:
                        _unlink(path.with_suffix(".stopped"))   # a run takes it: whatever stopped is over
                    try:
                        _write(fd, {"agent": agent_name, "since": time.time()})
                    except OSError:
                        pass  # the lock is what counts; the content only names the agent
                    self._held[path] = _Hold(fd, stored=path.with_suffix(".json").exists(), last_run=run,
                                             runs={run} if run else set())
                    runs_here(session_id, user_id)
                    return True
            if time.monotonic() >= deadline:
                raise SessionBusy(session_id)
            time.sleep(_RETRY_WAIT)

    def held_here(self, session_id: str, user_id: str) -> bool:
        """Whether this process holds the session. The lock file cannot say: the OS lock conflicts across two handles
        of one process as it does across processes."""
        path = self._lock_path(session_id, user_id)
        with self._guard:
            return path in self._held

    def release(self, session_id: str, user_id: str, stopped: bool = False) -> None:
        """Undo one hold. The last one lets the session go, and input waiting for it wakes it -- unless its last run was
        stopped by its user.

        ``stopped``: the holder saw its user stop where the run cannot hear of it (agent-run: Ctrl-C cancels the task,
        not the run). Notes the stop for the session's last run, and marks the session when no run took it yet."""
        path = self._lock_path(session_id, user_id)
        with self._guard:
            entry = self._held.get(path)
            if entry is None:
                return
            if stopped:
                _note(entry.last_run)
                self._touch_stopped(path, session_id)
            entry.holds -= 1
            if entry.holds:
                return
            del self._held[path]
            if stopped_by_user(entry.last_run):
                # Before the lock goes: a ring in between would find it idle and wake it.
                self._touch_stopped(path, session_id)
            if path.with_suffix(".stopped").exists():
                _unlink(path.with_suffix(".pending"))   # the input waits in its store; its doorbell goes
            try:
                _drop(entry.fd, path)
            except OSError as exc:
                logger.warning("Session presence: releasing %s: %s", session_id, exc)
            if entry.stored and not path.with_suffix(".json").exists():
                remove_session_files(path)   # deleted while it ran: nobody asks for them again
        if self.pending(session_id, user_id):
            logger.info("Session %s let go with input waiting; waking it", session_id)
            try:
                self.notify(session_id, user_id, reason="")   # rung again: the reasons are in the marker
            except OSError as exc:
                # Callers let go in a finally: an error here would mask the exception already in flight.
                logger.warning("Session presence: waking %s: %s", session_id, exc)

    def _wake_refusal(self, user_id: str, stored: Optional[dict[str, Any]],
                      local_operator: Optional[bool] = True) -> str:
        """Why the woken run would be refused by its agent's role gate, or "".

        Judged as the woken run will judge it (Agent._run_denial), on the agent agent-cli picks for the session
        (cli_utils.session_defaults) and as the session's user. ``local_operator``: True as agent-cli does, which
        trusts the local operator; None as this process does, for a turn it runs itself (set_local_waker). Where this
        process's config does not say, the decision is the woken run's.
        """
        config = self.system_config
        if config is None:
            return ""
        from ...auth.agent_access import agent_run_denial
        from ...cli_utils.session_defaults import choose_agent_name, usable_session_defaults
        from ...config.settings import default_agent_name, get_tool_server_config
        # A session file that is missing or unreadable names no agent: the config's default one is run, and judged.
        usable, _ = usable_session_defaults((stored or {}).get("agent") or None, None, config)
        agent_name = choose_agent_name(None, usable, default_agent_name(config))
        if not agent_name:
            return ""
        try:
            merged = get_tool_server_config(agent_name, config)
        except Exception as exc:  # the woken run decides
            logger.debug("Session presence: no gate for %s (%s)", agent_name, exc)
            return ""
        min_role = merged.metadata.min_role if merged is not None and merged.metadata is not None else None
        reason = agent_run_denial(min_role, user_id, getattr(config, "auth", None), local_operator=local_operator)
        return f"its agent '{agent_name}' may not be run by '{user_id}': {reason}" if reason else ""

    @staticmethod
    def _touch_stopped(path: Path, session_id: str) -> None:
        try:
            path.with_suffix(".stopped").touch()
        except OSError as exc:
            logger.warning("Session presence: marking %s stopped: %s", session_id, exc)

    def _mark_stopped(self, request_id: str) -> None:
        """Mark the sessions held here whose last run a stop just covered."""
        with self._guard:
            for path, entry in self._held.items():
                if _belongs(entry.last_run, request_id):
                    self._touch_stopped(path, path.stem)

    def take_pending(self, session_id: str, user_id: str) -> None:
        """A step of the session is about to hand the waiting input over."""
        path = self._lock_path(session_id, user_id)
        if path is not None:
            _unlink(path.with_suffix(".pending"))

    def take_for_wake(self, session_id: str, user_id: str) -> list[str]:
        """A turn starts now because input is waiting: a woken run (agent_cli, api/woken_runs), a chat's woken prompt.

        Takes the mark and returns why it was woken, as the rings said (notify's ``reason``): what the turn is told
        (wake_text). Recorded in <session>.woken, where a ringer finds its reason and stops (woken_for): a held chat
        would make a turn of every further ring.
        """
        path = self._lock_path(session_id, user_id)
        if path is None:
            return []
        # Moved aside before it is read: a ring appending between a read and the unlink would go untold. One name for
        # all is enough: a turn holds its session when it comes here.
        pending = path.with_suffix(".pending")
        taken = path.with_suffix(".taken")
        try:
            _past_a_refusal(lambda: os.replace(pending, taken))   # a ringer may be writing it
        except OSError:
            taken = pending   # none there, or it cannot be moved: read and drop it where it is
        reasons = _reasons(taken)
        _unlink(taken)
        try:
            # Appended, not replaced: two ringers of a held chat would each find the other's reason and wake it by
            # turns, for ever. ponytail: a line per reason told, kept as long as the session.
            with open(path.with_suffix(".woken"), "a", encoding="utf-8") as record:
                record.write("\n" + "\n".join(reasons))
        except OSError as exc:
            logger.warning("Session presence: recording the wake of %s: %s -- its ringers ring on", session_id, exc)
        return reasons

    def wake_stamp(self, session_id: str, user_id: str) -> int:
        """Where the record of what woken turns were told ends now, for woken_for(); 0 without one."""
        path = self._lock_path(session_id, user_id)
        try:
            return path.with_suffix(".woken").stat().st_size if path is not None else 0
        except OSError:
            return 0

    def woken_for(self, session_id: str, user_id: str, reason: str, since: int) -> bool:
        """Whether a turn was told ``reason`` after wake_stamp() answered ``since``."""
        path = self._lock_path(session_id, user_id)
        if path is None:
            return False
        try:
            with open(path.with_suffix(".woken"), "rb") as record:
                # Shorter than it was: the session was deleted meanwhile, and its record began again
                record.seek(since if os.fstat(record.fileno()).st_size >= since else 0)
                return _line(reason) in record.read().decode("utf-8", "replace").splitlines()
        except OSError:
            return False

    def pending(self, session_id: str, user_id: str) -> bool:
        """Whether input is waiting for the session: asked by a woken run before it starts, as whoever held the session
        meanwhile may have taken it. False for a session its user stopped: its input waits for a run somebody
        starts."""
        path = self._lock_path(session_id, user_id)
        return (path is not None and path.with_suffix(".pending").exists()
                and not self._stopped(path))

    def _stopped(self, path: Path) -> bool:
        """Whether the session's last run was stopped by its user: said by this process while a run of it holds the
        session, by <session>.stopped otherwise."""
        with self._guard:
            entry = self._held.get(path)
            last_run = entry.last_run if entry is not None else ""
        if last_run:
            return stopped_by_user(last_run)
        return path.with_suffix(".stopped").exists()

    def get(self, session_id: str, user_id: str) -> Optional[dict[str, Any]]:
        """{"status": running | waking | idle, "agent": ..., "sub_agent": ...}
        for a session of the user; idle is a session file nobody holds. None
        for no session."""
        path = self._lock_path(session_id, user_id)
        if path is None:
            return None
        state = _probe(path)
        stored = _stored_session(path.with_suffix(".json"))
        if state is None and stored is None:
            return None
        state = state or {"status": "idle", "agent": ""}
        return {"status": state["status"],
                "agent": state["agent"] or (stored or {}).get("agent", ""),
                "sub_agent": bool(stored and stored["sub_agent"])}

    def status(self, session_id: str, user_id: str) -> Optional[str]:
        """running or waking while some process has the session in hand or is waking it, else None. For a caller that
        asks often: get() reads the session file too, which is the whole conversation."""
        path = self._lock_path(session_id, user_id)
        state = _probe(path) if path is not None else None
        return state["status"] if state else None

    def list_for_user(self, user_id: str, exclude: str = "") -> list[dict[str, Any]]:
        """The user's sessions that run or are being woken. Sub-agents' sessions
        stay out: they belong to the run that spawned them."""
        user_dir = self._user_dir(user_id)
        try:
            names = [entry.name for entry in os.scandir(user_dir) if entry.name.endswith(".lock")]
        except OSError:
            return []
        sessions = []
        for name in names:
            session_id = name[:-len(".lock")]
            state = None if session_id == exclude else _probe(user_dir / name)
            if not state:
                continue
            stored = _stored_session(user_dir / f"{session_id}.json")
            if stored and stored["sub_agent"]:
                continue
            sessions.append({"session_id": session_id, "status": state["status"],
                             "agent": state["agent"] or (stored or {}).get("agent", "")})
        return sessions

    def _wake_here(self, waker: "Waker", path: Path, fd: int,
                   session_id: str, user_id: str, depth: int, agent: str) -> tuple[str, bool, bool]:
        """Hand the session to a turn this process runs (set_local_waker): the locked handle becomes this
        process's hold, and that turn lets go of it once more when it is over. A hold, not a wake marker: a marker
        names a pid, and this one's lives on -- a turn that never started would leave the session "being woken"
        until the process ends.

        Returns why the waker did not take the turn ("" when it did); whether the handle is still the caller's
        (a hold of this process that nested meanwhile keeps it, or that hold would run without its lock); and
        whether the waker failed rather than refused.
        """
        # Registered before the file names an agent: a hold of this process that comes now nests here, and would
        # take a named file for one another process runs.
        with self._guard:
            self._held[path] = _Hold(fd, stored=path.with_suffix(".json").exists())
        try:
            _write(fd, {"agent": agent, "since": time.time()})
        except OSError:
            pass  # the lock is what counts; the content only names the agent
        try:
            refusal = waker(self, session_id, user_id, depth)
        except Exception as exc:
            return f"could not wake it ({exc}); it reads the input on its next run", self._give_back(path), True
        except BaseException:
            self._give_back(path)
            raise
        return refusal, (self._give_back(path) if refusal else False), False

    def _give_back(self, path: Path) -> bool:
        """Undo the hold _wake_here made; whether the handle is the caller's again (no hold nested meanwhile)."""
        with self._guard:
            entry = self._held.get(path)
            if entry is None:
                return True
            entry.holds -= 1
            if entry.holds:
                return False
            del self._held[path]
            return True

    def notify(self, session_id: str, user_id: str, reason: str = INPUT_WAITING) -> tuple[str, str]:
        """Input is waiting for the session. Returns (status, note), status one
        of delivered_next_step, being_woken, woke_session, queued (the note says
        why), unknown.

        ``reason`` is what the woken turn is told it was woken for, a line in the
        marker (take_for_wake, wake_text): work that ended names itself; ""
        adds none -- a ring repeated for what the marker holds already.

        delivered_next_step and being_woken both mean that a run will read this: one at
        work, or one on its way. Neither says that it was told; a ring repeated to
        either starts nothing, and wake_session repeats it until a turn was
        (woken_for)."""
        path = self._lock_path(session_id, user_id)
        stored_path = path.with_suffix(".json") if path is not None else None
        if path is None or not (path.exists() or stored_path.exists()):
            if path is not None:
                # A session that ran but never reached disk left its marker here.
                _unlink(path.with_suffix(".pending"))
            return "unknown", "no such session"
        pending = path.with_suffix(".pending")
        if self._stopped(path):
            # Its user stopped its last run: nothing starts it again by itself. The
            # input waits in its store for the next run.
            _unlink(pending)
            return "queued", STOPPED
        _ring(pending, reason)  # before the lock: a holder letting go right now still finds it
        keep = False     # the lock file stays: a run of this session is on its way
        handed = False   # the locked handle is this process's hold now, for its woken run
        waiting = True   # the marker stays: that run has not taken the input yet
        try:
            fd = _open_locked(path)
            if fd is None:
                return "delivered_next_step", ""
            try:
                if path.with_suffix(".stopped").exists():
                    # Again under the lock: a stopped run that let go after the
                    # check above marked the session before its lock went.
                    waiting = False
                    return "queued", STOPPED
                content = _read(fd)
                if alive(content.get("wake_pid"), content.get("wake_started")):
                    keep = True
                    # Woken a moment ago; that run reads it.
                    return "being_woken", "a wake run is already on its way"
                if content:
                    _write(fd, {})   # a crash left it, naming an agent: read by hold(), a session that runs
                stored = _stored_session(stored_path)
                if stored and stored["sub_agent"]:
                    waiting = False
                    return "queued", "a sub-agent's session; the run that spawned it hands the input over"
                depth = wake_depth()
                if depth >= self.max_wake_depth:
                    waiting = False
                    return "queued", "wake chain limit reached; it reads the input on its next run"
                refusal = self._wake_refusal(user_id, stored)
                if refusal:
                    # Not started: the run would be refused, and its letting go would ring again. The marker stays:
                    # once the user may run the agent, the next ring wakes it.
                    logger.warning("Session presence: not waking %s: %s", session_id, refusal)
                    return "queued", refusal
                waker = _local_waker
                if (waker is not None and not getattr(waker, "refuses_all", False)
                        and self._wake_refusal(user_id, stored, local_operator=None)):
                    # This process may not run the agent for this user where agent-cli may (it trusts the local
                    # operator: the CLI's own sessions on a gated agent). Woken in a process of its own, as ever.
                    waker = None
                if waker is not None:
                    refusal, ours, failed = self._wake_here(waker, path, fd, session_id, user_id, depth + 1,
                                                            (stored or {}).get("agent", ""))
                    handed = not ours
                    waiting = not failed   # as a process that will not start, below
                    if refusal:
                        # Refused, the marker stays: nobody is on the way, and the next run reads the input.
                        return "queued", refusal
                    return "woke_session", ""
                # Without the marker a run that begins while the process starts would read the locked file as a session
                # that runs, and be turned away.
                _write(fd, {"wake_pid": os.getpid(), "wake_started": _own_start()})
                try:
                    pid, started = spawn_wake(session_id, user_id, depth + 1)
                except Exception as exc:
                    # Not raised: a run that lets the session go notifies from its finally.
                    waiting = False
                    return "queued", f"could not wake it ({exc}); it reads the input on its next run"
                _write(fd, {"wake_pid": pid, "wake_started": started})
                keep = True
                return "woke_session", ""
            finally:
                if handed:
                    pass   # the woken run lets go of it
                elif keep:
                    _unlock_and_close(fd)
                else:
                    _drop(fd, path)
        finally:
            if not waiting:
                # Nobody is on the way for it; the input itself waits in the store that holds it.
                _unlink(pending)


#: Who runs a woken turn inside this process rather than in a process of its own (api/woken_runs.py, while an API
#: serves): called as ``waker(presence, session_id, user_id, depth)`` with this process holding the session for
#: that turn in ``presence``, which the turn lets go of; "" when it took the turn, else why not. None: a wake
#: starts agent-cli (spawn_wake).
Waker = Callable[["SessionPresence", str, str, int], str]
_local_waker: Optional[Waker] = None


def set_local_waker(waker: Optional[Waker]) -> None:
    """Wake sessions inside this process from now on (``None``: in a process of their own again)."""
    global _local_waker
    _local_waker = waker


_stores: dict[Path, SessionPresence] = {}
_stores_lock = threading.Lock()


def presence_for(system_config: Any) -> Optional[SessionPresence]:
    """This process's presence over the session files, or None while session_presence is off. One store per
    directory: the holds of a process are counted in one place."""
    config = getattr(system_config, "session_presence", None)
    if not isinstance(config, SessionPresenceConfig) or not config.enabled:
        return None
    root = sessions_dir()
    with _stores_lock:
        if root not in _stores:
            _stores[root] = SessionPresence(root)
        store = _stores[root]
    store.max_wake_depth = config.max_wake_depth
    store.system_config = system_config
    return store


#: notify()'s note for a session whose user stopped its last run, and wake_session's for work such a run started. The
#: user's choice, so it is not reported as a warning.
STOPPED = "its user stopped its last run; nothing starts it again by itself"
