"""Context usage tracking for the context_usage_tracker plugin."""

import atexit
import concurrent.futures
import contextlib
import json
import logging
import queue
import threading
import time
from pathlib import Path

from agent_system.paths import data_path
from typing import Callable, List, Dict, Any, Optional, Sequence
from dataclasses import dataclass, asdict, fields as dataclass_fields

from . import database
from .database import UsageDatabase

logger = logging.getLogger(__name__)


class _Writer:
    """One thread for every write of the process, in the order they were asked for.

    A write that waits out a locked database (database.LOCKED_ATTEMPTS) waits here, not in the loop's
    executor, whose threads every other off-loop call needs; and not on the loop, where invalidate_session is
    called from the context hooks. In order: an invalidation is never overtaken by a snapshot from before it.

    A job runs even when its future was cancelled: the hook that waits for a snapshot gives up after its timeout,
    and the snapshot is still a call that was made. For the same reason the process waits for the queue at exit
    (drain), for as long as one write may wait out a lock; past that the daemon thread is let go, so a lock that
    never ends does not keep the process from exiting.
    """

    def __init__(self) -> None:
        self._jobs: "queue.SimpleQueue[tuple[concurrent.futures.Future, Callable[..., Any], tuple]]" = queue.SimpleQueue()
        self._thread: Optional[threading.Thread] = None
        self._start_guard = threading.Lock()

    def submit(self, fn: Callable[..., Any], *args: Any) -> concurrent.futures.Future:
        future: concurrent.futures.Future = concurrent.futures.Future()
        self._jobs.put((future, fn, args))
        with self._start_guard:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="usage-writer", daemon=True)
                self._thread.start()
        return future

    def _run(self) -> None:
        while True:
            future, fn, args = self._jobs.get()
            try:
                result = fn(*args)
            except BaseException as exc:  # noqa: BLE001 - handed to whoever waits
                with contextlib.suppress(concurrent.futures.InvalidStateError):
                    future.set_exception(exc)
            else:
                with contextlib.suppress(concurrent.futures.InvalidStateError):
                    future.set_result(result)

    def drain(self) -> None:
        """Wait for every write asked for so far, at most as long as one write may wait out a lock."""
        if self._thread is None:
            return
        with contextlib.suppress(concurrent.futures.TimeoutError):
            self.submit(lambda: None).result(database.LOCKED_ATTEMPTS * database.BUSY_TIMEOUT_S)


_WRITER = _Writer()
# A short-lived process (agent_run, an eval child) often makes its last call just before it exits; without this
# its snapshot, still queued behind a lock, dies with the daemon thread.
atexit.register(_WRITER.drain)


@dataclass
class ContextUsageSnapshot:
    """A snapshot of context usage at a specific time (one per LLM call)."""
    timestamp: float
    agent_id: str
    agent_name: str
    session_id: str
    total_tokens: int
    prompt_tokens: int
    completion_tokens: int
    message_count: int
    context_window: int
    usage_percentage: float
    cached_tokens: int = 0  # cached prompt tokens (cache READ)
    tool_definition_tokens: int = 0  # Estimated tokens for tool schemas/definitions
    cache_write_tokens: int = 0  # tokens written to the provider prompt cache
    cost: Optional[float] = None  # USD cost (billed, or estimated — see flag)
    cost_is_estimate: bool = False  # True = computed from config/llm_pricing.yaml
    model: str = ""  # model identifier of the client that served the call
    request_id: str = ""  # request this call belonged to
    latency_ms: Optional[float] = None  # wall-clock response time of the call


#: Known snapshot fields — used to load persisted data tolerantly (older files
#: lack newer fields, newer files must not crash older code readers).
_SNAPSHOT_FIELDS = {f.name for f in dataclass_fields(ContextUsageSnapshot)}


def _snapshot_from_dict(data: Dict[str, Any]) -> ContextUsageSnapshot:
    """Build a snapshot from a persisted dict, ignoring unknown keys and
    relying on dataclass defaults for missing ones."""
    return ContextUsageSnapshot(**{k: v for k, v in data.items() if k in _SNAPSHOT_FIELDS})


@dataclass
class AgentStats:
    """Statistics for a single agent."""
    agent_id: str
    agent_name: str
    total_calls: int = 0
    total_tokens: int = 0
    peak_tokens: int = 0
    message_count: int = 0
    last_activity: float = 0
    total_cached_tokens: int = 0  # Accumulated cached tokens (cache reads)
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    # Cache-rate numerator and denominator, incremented in LOCKSTEP so the ratio
    # always covers the same calls. The all-time sums above cannot do that: they
    # were introduced at different times and keep accumulating across upgrades,
    # so an agent active before total_prompt_tokens existed carries cache reads
    # with no matching prompt tokens — measured in production at up to 799 %.
    cache_rate_cached_tokens: int = 0
    cache_rate_prompt_tokens: int = 0
    total_cache_write_tokens: int = 0
    total_cost: float = 0.0  # Sum of costs (billed + estimated; no-cost calls contribute 0)
    cost_known_calls: int = 0  # How many calls carried a cost at all
    cost_estimated_calls: int = 0  # ...of which were pricing-table estimates
    total_latency_ms: float = 0.0  # Sum of response times (ms) over calls that reported one
    latency_calls: int = 0  # How many calls carried a latency measurement


class UsageTracker:
    """Tracks context usage over time.

    Backed by SQLite, NOT by process memory. That is the whole point: the
    previous JSON file was read once at construction and rewritten in full on
    every change, so `agent-cli` and `agent-api` each kept a private copy and
    whichever wrote last destroyed the other's runs. Nothing here is cached
    between calls — a read sees what every process has written.

    ``max_history`` is how many calls a history asked for without a count gets
    -- a list to show. The figures add up every call (``get_statistics``), and
    the database keeps them all for its retention window.
    """

    def __init__(self, max_history: int = 1000, storage_path: Optional[Path] = None, name: str = "context_usage_tracker"):
        self.name = name
        self.max_history = max_history

        # Accepts the old .json path so existing config keeps working. The
        # database gets its OWN directory rather than sitting next to it: WAL
        # mode adds a -wal and a -shm file, and three files per store scattered
        # through data/ is what this is moving away from.
        self.storage_path = Path(storage_path) if storage_path else data_path(
            "context_usage_tracker.json")
        self.data_dir = self.storage_path.parent / self.storage_path.stem
        self.db_path = self.data_dir / "usage.db"
        self._db: Optional[UsageDatabase] = None
        self._db_lock = threading.Lock()
        # Session -> invalidations the writer has not landed yet (invalidate_session). A count, not a set: the first
        # of two landing must not take the second, still queued, out of the answer.
        self._pending_invalidations: dict[str, int] = {}
        self._pending_guard = threading.Lock()

    @property
    def db(self) -> UsageDatabase:
        """The store, opened on FIRST USE rather than in the constructor.

        Constructing this plugin must not touch the filesystem: several tests
        boot the real config/config.yaml purely to get an Agent, which builds
        every plugin — and with eager initialisation that created a database in
        the production data directory and migrated the live JSON, from a test
        that never recorded anything.
        """
        db = self._db
        if db is None:
            with self._db_lock:
                db = self._db
                if db is None:
                    self.storage_path.parent.mkdir(parents=True, exist_ok=True)
                    db = UsageDatabase(self.db_path)
                    self._import_legacy_json(db)
                    # Published LAST, on purpose: the fast path above reads
                    # this attribute WITHOUT the lock, so assigning before the
                    # migration lets another thread record a snapshot into a
                    # half-set-up store — and the migration then sees a
                    # non-empty database and skips the legacy file for good.
                    self._db = db
        return db

    def record_usage(self,
                    agent_id: str,
                    agent_name: str,
                    session_id: str,
                    total_tokens: int,
                    prompt_tokens: int = 0,
                    completion_tokens: int = 0,
                    message_count: int = 0,
                    context_window: int = 0,
                    cached_tokens: int = 0,
                    tool_definition_tokens: int = 0,
                    cache_write_tokens: int = 0,
                    cost: Optional[float] = None,
                    cost_is_estimate: bool = False,
                    model: str = "",
                    request_id: str = "",
                    latency_ms: Optional[float] = None,
                    reflects_context: bool = True,
                    wait: bool = True) -> concurrent.futures.Future:
        """Record a context usage snapshot. ``reflects_context`` False: the counts are not the size of the
        conversation the call carried -- a coding CLI's run, summed over the CLI's own model calls. Kept as a call
        without a conversation (context_window 0): it counts in the totals and the cache share, never as how full
        the context is (get_latest, the context series, the percentage).

        Written by the process's writer thread (_Writer). ``wait`` False returns at once with the write's future:
        the hooks await it on the loop, off the executor."""
        if not reflects_context:
            context_window = 0

        usage_percentage = (total_tokens / context_window * 100) if context_window > 0 else 0

        snapshot = ContextUsageSnapshot(
            timestamp=time.time(),
            agent_id=agent_id,
            agent_name=agent_name,
            session_id=session_id,
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            message_count=message_count,
            context_window=context_window,
            usage_percentage=usage_percentage,
            cached_tokens=cached_tokens,
            tool_definition_tokens=tool_definition_tokens,
            cache_write_tokens=cache_write_tokens,
            cost=cost,
            cost_is_estimate=cost_is_estimate,
            model=model,
            request_id=request_id,
            latency_ms=latency_ms,
        )

        # One transaction: the snapshot, the agent's totals and, for a call
        # that carried a conversation, clearing the session's stale flag. Accumulation happens IN SQL, so two processes
        # recording at the same moment add up instead of overwriting each other.
        # self.db inside the job: the first use opens the store and imports a legacy file, which is no work for the loop.
        data = asdict(snapshot)
        future = _WRITER.submit(lambda: self.db.record(data))

        logger.debug(
            f"📊 Context usage recorded: agent={agent_name}, "
            f"tokens={total_tokens} ({usage_percentage:.1f}%), "
            f"messages={message_count}"
        )
        if wait:
            future.result()
        return future

    async def session_tree(self, sessions: Any, user_id: str, session_id: str) -> List[str]:
        """The sessions below ``session_id`` whose calls count with it: what the web's and the terminal's
        "incl. sub-agents" both pass as ``tree``. From the session store (``SessionManager.subtree_ids``),
        so a session that makes no call of its own -- a state machine's run, an agent that only runs a
        machine -- still has the calls of the agents below it. Nothing without a store: the request-id
        rule alone then (UsageDatabase.recent_snapshots)."""
        if sessions is None or not session_id:
            return []
        try:
            return (await sessions.subtree_ids(user_id, session_id))[1:]
        except Exception:  # a figure must not fail over the tree: the calls the ids find stay
            logger.warning("The sessions below %s could not be read", session_id, exc_info=True)
            return []

    def get_history(self, last_n: Optional[int] = None, session_id: Optional[str] = None,
                    agent_id: Optional[str] = None, tree: Sequence[str] = (),
                    agent_name: Optional[str] = None) -> List[Dict[str, Any]]:
        """The newest ``last_n`` calls (``max_history`` without it), oldest first, of a session and its sub-agents'
        calls, of one agent -- filtered in SQL before the limit (UsageDatabase.recent_snapshots). A list to show;
        what the calls add up to is ``get_statistics``, over all of them."""
        limit = self.max_history if last_n is None else max(last_n, 0)
        if not limit:
            return []
        return self.db.recent_snapshots(limit, session_id=session_id, tree=tree, agent_id=agent_id,
                                        agent_name=agent_name)

    def last_call_time(self, session_id: str, model: str, agent_id: str) -> Optional[float]:
        """When ``agent_id`` last called ``model`` in ``session_id`` (see UsageDatabase.last_call_time)."""
        return self.db.last_call_time(session_id, model, agent_id)

    def get_latest(self, session_id: Optional[str] = None,
                   message_count: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """Get the latest usage snapshot.
        
        If the session has been invalidated (after context optimization), the
        returned snapshot will include 'is_stale': True to indicate the data
        may not reflect the current message list.

        ``message_count``: the length of the list the caller is about to send. Fewer messages than that call
        had means the list was cut since (an undo, a rewind, a compaction nobody reported): stale too. The
        list only grows between two calls otherwise, so no path that shortens it has to know the tracker.
        
        Returns:
            Snapshot dict with optional 'is_stale' flag, or None if no data
        """
        if session_id is not None:
            result = self.db.latest_for_session(session_id)
            if result is None:
                return None
            if (session_id in self._pending_invalidations or self.db.is_invalidated(session_id)
                    or (message_count is not None and message_count < (result.get("message_count") or 0))):
                result['is_stale'] = True
                logger.debug(
                    f"Session {session_id} usage data marked as stale - "
                    f"context was optimized since last LLM call"
                )
            return result

        return self.db.latest_snapshot()
    
    def invalidate_session(self, session_id: str, reason: str = "context_optimization") -> concurrent.futures.Future:
        """Mark usage data for a session as stale after context optimization.
        
        This marks the session's snapshots with 'is_stale': True in get_latest(),
        indicating the token counts may not reflect the current message list.
        This prevents over-optimization when multiple context optimization hooks 
        run in sequence (e.g., context_engineer followed by context_summarizer).
        
        The data is preserved for display purposes (Web UI, history), but plugins
        should check the 'is_stale' flag and ignore actual token counts if set.
        
        Args:
            session_id: The session whose usage data should be marked stale
            reason: Reason for invalidation (for logging)
        """
        # In the database, not in a per-process set: the process that renders
        # the panel is usually NOT the one that ran the compaction, and a flag
        # only the writer can see marks nothing.
        # Through the writer, not here: the context hooks call this on the loop, and the write may wait out a lock.
        # Until it has landed, this tracker answers stale from the pending set -- the very next hook asks.
        with self._pending_guard:
            self._pending_invalidations[session_id] = self._pending_invalidations.get(session_id, 0) + 1
        def land() -> None:
            # Counted down in the job, not in a done-callback: a future cancelled while queued is done at once,
            # and its write still lands later (_Writer runs it anyway).
            try:
                self.db.invalidate_session(session_id)
            finally:
                self._invalidation_landed(session_id)

        future = _WRITER.submit(land)
        logger.info(
            f"📊 Marked usage data as stale for session {session_id} (reason: {reason})"
        )
        return future

    def _invalidation_landed(self, session_id: str) -> None:
        with self._pending_guard:
            left = self._pending_invalidations.get(session_id, 0) - 1
            if left > 0:
                self._pending_invalidations[session_id] = left
            else:
                self._pending_invalidations.pop(session_id, None)

    def get_agent_stats(self, session_id: Optional[str] = None,
                        tree: Sequence[str] = ()) -> Dict[str, Dict[str, Any]]:
        """Get statistics for all agents."""
        if session_id is None:
            # All-time totals, held in their own table so retention can prune
            # snapshots without rewriting history.
            return self.db.agent_stats()
        # Per session: every call of it and its sub-agents, added up in SQL.
        return (self.db.summary(session_id, tree) or {}).get("agents", {})

    def get_statistics(self, session_id: Optional[str] = None, tree: Sequence[str] = ()) -> Dict[str, Any]:
        """What every call of the scope adds up to -- a session's including its sub-agents', or all sessions' --
        counted in SQL over all of them (UsageDatabase.summary), not over the newest ``max_history``."""
        summary = self.db.summary(session_id, tree)
        if summary is None:
            return {"error": "The usage data could not be read"}
        return self._statistics(summary)

    def get_usage(self, session_id: Optional[str] = None, tree: Sequence[str] = ()) -> Dict[str, Any]:
        """``statistics`` and ``agents`` from ONE read (UsageDatabase.summary): the panel's figures agree with each
        other while calls are added. All sessions take the all-time agent table, as ``get_agent_stats``."""
        summary = self.db.summary(session_id, tree)
        if summary is None:
            return {"statistics": {"error": "The usage data could not be read"}, "agents": {}}
        return {"statistics": self._statistics(summary),
                "agents": summary["agents"] if session_id is not None else self.db.agent_stats()}

    @staticmethod
    def _statistics(summary: Dict[str, Any]) -> Dict[str, Any]:
        totals, context = summary["totals"], summary["context"]
        if not totals["calls"]:
            return {"error": "No usage data available"}

        # "Context tokens" and "Context used" are one series the panel reads
        # two ways, so they take the same rows: only a call that HAS a window
        # fills one. A call without a conversation -- the decisions client, a
        # synthesis that reports tokens -- is recorded with context_window 0,
        # and its total is a per-call amount, not a context size. Mixing the
        # two halves the figure for how full the window ran, holds `min` at
        # the smallest stray call forever, and puts audio tokens on the same
        # line as a conversation. Those tokens are real SPEND and stay in
        # `totals` below, which is where spend is read.
        def series(name: str) -> Dict[str, Any]:
            if not context["calls"]:
                return {"current": 0, "min": 0, "max": 0, "avg": 0.0}
            return {"current": context[f"{name}_now"], "min": context[f"{name}_min"],
                    "max": context[f"{name}_max"], "avg": context[f"{name}_avg"]}

        prompt = totals["prompt_tokens"]
        return {
            "timespan": {
                "start": totals["start"],
                "end": totals["end"],
                "duration_seconds": totals["end"] - totals["start"],
                "sample_count": totals["calls"],
            },
            "tokens": series("tokens"),
            "usage_percentage": series("share"),
            "totals": {
                "cost": totals["cost"],
                "cost_known_calls": totals["cost_known_calls"],
                "cost_estimated_calls": totals["cost_estimated_calls"],
                "prompt_tokens": prompt,
                "completion_tokens": totals["completion_tokens"],
                "cached_tokens": totals["cached_tokens"],
                "cache_write_tokens": totals["cache_write_tokens"],
                "cache_hit_rate": (totals["cached_tokens"] / prompt * 100) if prompt > 0 else 0.0,
            },
            "models": summary["models"],
            "agent_calls": totals["agent_calls"],
        }

    def remove_sessions(self, session_ids: List[str]) -> int:
        """Delete what was tracked for sessions whose user was deleted, in line with the writes."""
        return _WRITER.submit(lambda: self.db.delete_sessions(session_ids)).result()

    def clear_history(self) -> None:
        """Clear all usage history."""
        # In line with the writes: an invalidation still queued would otherwise land after the clear.
        _WRITER.submit(lambda: self.db.clear()).result()
        logger.info("🗑️  Context usage history cleared")

    # ------------------------------------------------------------------
    # One-time migration off the JSON file
    # ------------------------------------------------------------------
    #: Marker key: set once the legacy file has been imported.
    _LEGACY_MARKER = "legacy_json_imported"

    def _import_legacy_json(self, db: UsageDatabase) -> None:
        """Import a pre-SQLite usage file exactly once, across ALL processes.

        The file is NOT renamed or deleted. A marker row in the database is
        what makes this idempotent — moving the file would be a destructive
        side effect of merely *reading* usage data, and while a rollout is in
        progress an old-code process is still actively writing that very file.

        The marker is CLAIMED atomically before anything is read. A plain
        "check, then import, then mark" spans several transactions, and
        agent-api and a worker process are restarted together: reproduced
        with three simultaneous starts, the history landed twice.
        """
        # is_file, not exists: a storage_path without suffix ("data/usage") IS
        # the database's folder, which would be read as a legacy file on every start.
        if not self.storage_path.is_file():
            return
        if not db.claim_once(self._LEGACY_MARKER):
            return  # another process owns it, or it already ran

        try:
            if db.count() or db.agent_stats():
                # Live data behind a fresh claim: a store from before the marker
                # existed, or one already in use. Importing on top would double
                # the totals, so record the decision and stop.
                db.set_meta(self._LEGACY_MARKER, "skipped-nonempty")
                return

            with open(self.storage_path, 'r', encoding='utf-8') as f:
                data = json.load(f)

            history = [_snapshot_from_dict(s) for s in (data.get("history") or [])]
            agent_fields = {f.name for f in dataclass_fields(AgentStats)}
            agents = {
                agent_id: AgentStats(**{**{k: v for k, v in stats.items()
                                           if k in agent_fields},
                                        "agent_id": stats.get("agent_id") or agent_id})
                for agent_id, stats in (data.get("agents") or {}).items()
            }

            # The all-time totals are taken as they stand and NOT recomputed
            # from the snapshots: the old history was a 1000-entry ring buffer,
            # so recomputation would silently reset every long-running agent to
            # whatever fits in that window.
            self._seed_cache_rate(agents, history)
            db.import_legacy(
                [asdict(s) for s in history],
                {aid: asdict(st) for aid, st in agents.items()},
            )
            db.set_meta(self._LEGACY_MARKER, str(time.time()))
            logger.info(
                f"📂 Migrated usage data to SQLite: {len(agents)} agents, "
                f"{len(history)} snapshots from {self.storage_path}. The file "
                f"is left in place and can be deleted once every process runs "
                f"this version."
            )
        except Exception as e:
            # A failed migration must not stop the plugin from working; it only
            # costs the old numbers. Give the claim back so a later start
            # retries instead of leaving the data stranded behind a marker.
            db.release_claim(self._LEGACY_MARKER)
            logger.warning(f"Failed to migrate usage data: {e}")

    @staticmethod
    def _seed_cache_rate(agents: Dict[str, AgentStats],
                         history: List[ContextUsageSnapshot]) -> None:
        """Fill an empty cache-rate pair from the retained snapshots.

        Files written before the pair existed carry all-time sums that cannot
        be divided (see :class:`AgentStats`), which would leave every agent
        without a rate until it next runs. The history holds per-call prompt
        and cached counts that ARE matched, so seeding from those states a
        measured window instead of an empty one.

        Only for agents whose pair is still empty: a file written after the
        pair existed already counted those very snapshots at record time, and
        seeding again would count them twice.
        """
        seeded: Dict[str, List[int]] = {}
        for snap in history:
            stats = agents.get(snap.agent_id)
            if stats is None or stats.cache_rate_prompt_tokens:
                continue
            acc = seeded.setdefault(snap.agent_id, [0, 0])
            acc[0] += snap.prompt_tokens
            acc[1] += snap.cached_tokens
        for agent_id, (prompt, cached) in seeded.items():
            stats = agents[agent_id]
            stats.cache_rate_prompt_tokens = prompt
            stats.cache_rate_cached_tokens = cached
        if seeded:
            logger.info("Seeded cache-rate window for %d agent(s) from history",
                        len(seeded))
