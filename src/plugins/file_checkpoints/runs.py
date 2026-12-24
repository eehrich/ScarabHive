"""Which run a call belongs to: turns, parents, sub-agents and continued agents, and which runs are still live."""

from __future__ import annotations

import logging
import time
from dataclasses import replace
from typing import Any, List, Mapping, Optional, Tuple

from agent_system.hooks import HookContext
from agent_system.hooks.registry import get_hook_registry
from agent_system.servers.agent.components.hook_integration import hook_runs_for
from agent_system.servers.agent.components.status_forwarding import run_streams
from agent_system.services.session_service import is_ephemeral_session

from .base import (
    _SUB_RUN,
    MAX_CACHED_SESSIONS,
    MAX_RUNS,
    MAX_SUB_DEPTH,
    SWEEP_SECONDS,
    CheckpointsBase,
    RunRef,
    _CachedTurn,
    _held_parent,
    _inferred_operation,
    _run_live,
)
from .store import (
    is_session_id,
)
from .targets import (
    server_instance,
)
from .turns import TurnRef, current_turn

logger = logging.getLogger(__name__)


class RunTracking(CheckpointsBase):
    """Which run a call belongs to: turns, parents, sub-agents and continued agents, and which runs are still live."""

    def _turn_of(self, agent: Any, session_id: str) -> Optional[TurnRef]:
        tracker = getattr(agent, "_session_tracker", None)
        if tracker is None or not session_id:
            return None
        try:
            messages = tracker.get_session_messages(session_id) or []
        except Exception:  # noqa: BLE001 - no conversation, no turn to file under
            logger.debug("file_checkpoints: no messages for %s", session_id, exc_info=True)
            return None
        # Read again only when the conversation moved. Compared by identity with
        # the objects held HERE: an id() alone is reused once its object is
        # gone, and a list cut by /undo and grown back to the same length then
        # passed for the old one -- its changes went under the dropped turn.
        last = messages[-1] if messages else None
        cached = self._turn_cache.get(session_id)
        if cached is not None:
            length, last_seen, turn = cached
            if length == len(messages) and last_seen is last and (
                    turn is None or messages[turn.head_position] is turn.head):
                return turn.ref if turn is not None else None
        ref = current_turn(messages)
        head = _CachedTurn(ref, messages) if ref is not None else None
        self._turn_cache.pop(session_id, None)
        self._turn_cache[session_id] = (len(messages), last, head)
        while len(self._turn_cache) > MAX_CACHED_SESSIONS:
            self._turn_cache.pop(next(iter(self._turn_cache)))
        return ref

    async def _inherited(self, context: HookContext, request_id: str, user_id: str) -> Optional[RunRef]:
        """The session and turn of the nearest run above ``request_id`` -- a run
        this one was started under, not merely one whose id it happens to extend.

        Two checks, because a client may choose its own request ids and a
        finished run stays remembered for a while: the rest of the id must be one
        the framework appends for a run it starts (``_NNN`` for a tool call,
        ``_tsNN`` for a script's call, ``_sub_``/``_async_`` for a sub-agent),
        and the session must be that run's own or one of its sub-sessions. A
        client's "chat_2" after "chat" in another session inherited that
        session's turn, and its changes were undone with it.
        """
        candidate = request_id
        while "_" in candidate:
            candidate = candidate.rsplit("_", 1)[0]
            entry = self._runs.get(candidate)
            if entry is None or entry[0].user_id != user_id:
                continue
            if not _SUB_RUN.match(request_id[len(candidate):]):
                continue
            ref = entry[0]
            if ref.session_id == context.session_id:
                # A script's call and an agent called as a tool run while their
                # run does; a finished run's id extended in the same session is
                # the client's next turn ("job", then "job_002").
                if run_streams(candidate):
                    return ref
                continue
            if await self._descends_from(context.agent, user_id, context.session_id, ref.session_id):
                return ref
        return None

    async def _descends_from(self, agent: Any, user_id: str, session_id: str, ancestor: str) -> bool:
        """Whether ``session_id`` is a sub-session (at any depth) of ``ancestor``.

        Each step asks this process first: an agent called as a tool runs on a
        session of its own below its caller's, and the agents' trackers name the
        caller's as its parent (session_chain) -- before its record is filed, and
        when it is never stored (below a throwaway caller). Asked of the stored
        record alone, such a session was nobody's, and a helper's changes were
        left out of the calling turn: a rewind did not take them back. Then the
        ``parent_session`` link of the stored record -- the one the sub-agent
        manager writes -- for what this process does not hold."""
        sessions = getattr(getattr(agent, "_session_service", None), "session_manager", None)
        current = session_id
        for _ in range(MAX_SUB_DEPTH):
            parent = _held_parent(current) or await self._stored_parent(sessions, user_id, current)
            if not parent:
                return False
            if parent == ancestor:
                return True
            current = parent
        return False

    async def _stored_parent(self, sessions: Any, user_id: str, session_id: str) -> str:
        """The parent the stored record names (_parent_of), kept once found. A miss
        is not kept: a session its caller's tool call opened is filed a moment
        later, and a miss kept from before stood for the life of the process."""
        key = (user_id, session_id)
        cached = self._parents.get(key)
        if cached:
            return cached
        parent = await self._parent_of(sessions, user_id, session_id)
        if parent:
            self._parents[key] = parent
            while len(self._parents) > MAX_CACHED_SESSIONS:
                self._parents.pop(next(iter(self._parents)))
        return parent

    @staticmethod
    async def _parent_of(sessions: Any, user_id: str, session_id: str) -> str:
        if sessions is None or not is_session_id(session_id):
            return ""
        try:
            reader = getattr(sessions, "peek_session", None) or sessions.load_session
            record = await reader(user_id, session_id)
        except Exception:  # noqa: BLE001 - no record, no lineage: the call records in its own session
            return ""
        parent = (record or {}).get("parent_session") if isinstance(record, Mapping) else None
        return str((parent or {}).get("session_id") or "") if isinstance(parent, Mapping) else ""

    def _remember(self, request_id: str, ref: RunRef) -> None:
        now = time.monotonic()
        self._runs.pop(request_id, None)
        self._runs[request_id] = (ref, now)
        self._journal_runs.setdefault((ref.user_id, ref.session_id), set()).add(request_id)
        if now - self._last_sweep >= SWEEP_SECONDS or len(self._runs) > MAX_RUNS:
            self._last_sweep = now
            for ended in [rid for rid, (_, at) in self._runs.items()
                          if now - at >= SWEEP_SECONDS and not _run_live(rid)]:
                self._forget_run(ended)
        while len(self._runs) > MAX_RUNS:
            self._forget_run(next(iter(self._runs)))

    def _forget_run(self, request_id: str) -> None:
        entry = self._runs.pop(request_id, None)
        if entry is None:
            return
        ident = (entry[0].user_id, entry[0].session_id)
        runs = self._journal_runs.get(ident)
        if runs is not None:
            runs.discard(request_id)
            if not runs:
                del self._journal_runs[ident]

    async def _run_ref(self, context: HookContext) -> Optional[RunRef]:
        """Where this call's changes go: the session and turn of a run above
        it (a sub-agent's), else its own session's current turn."""
        user_id = context.user_id
        if not user_id:
            return None      # nobody's run: nobody could rewind it
        if not is_session_id(context.session_id or ""):
            return None      # no session a chat could name
        request_id = context.request_id or ""
        ref = await self._inherited(context, request_id, user_id) if request_id else None
        if ref is None:
            turn = self._turn_of(context.agent, context.session_id)
            if turn is None:
                return None
            ref = RunRef(user_id=user_id, session_id=context.session_id, turn=turn)
            known = self._runs.get(request_id)
            if known is not None and known[0] == replace(ref, forgotten=True):
                ref = known[0]
        if request_id:
            self._remember(request_id, ref)
        if ref.forgotten or is_ephemeral_session(ref.session_id):
            # A stateless run promises to leave nothing behind, a deleted session's
            # has nothing to leave it to -- nor do the runs they start, which
            # inherit this ref (hence remembered first).
            return None
        return ref

    def _forget_runs(self, user_id: str, session_id: str) -> None:
        """The person deleted the session: the runs that record into it, and those started under them, record
        nothing from here on. A sub-agent in the background goes on, and its next call made the record again."""
        for request_id in self._journal_runs.get((user_id, session_id), ()):
            entry = self._runs.get(request_id)
            if entry is not None and (entry[0].user_id, entry[0].session_id) == (user_id, session_id):
                self._runs[request_id] = (replace(entry[0], forgotten=True), entry[1])

    def _live_runs(self, ident: Tuple[str, str]) -> List[str]:
        return sorted(rid for rid in self._journal_runs.get(ident, ()) if _run_live(rid))

    def _after_hook_runs_for(self, agent: Any) -> bool:
        info = get_hook_registry().get_hook_info(self.after_hook_name)
        if info is None:
            return False
        hooks = getattr(getattr(agent, "agent_config", None), "hooks", None)
        return hook_runs_for(hooks, self.after_hook_name, bool(info.get("enabled", False)))

    # --- the hooks ---------------------------------------------------------

    def _records(self, agent: Any) -> bool:
        """Whether ``agent`` has both hooks on -- its changes are recorded."""
        registry = get_hook_registry()
        hooks = getattr(getattr(agent, "agent_config", None), "hooks", None)
        for hook_name in (self.before_hook_name, self.after_hook_name):
            info = registry.get_hook_info(hook_name)
            if info is None or not hook_runs_for(hooks, hook_name, bool(info.get("enabled", False))):
                return False
        return True

    async def _spawn_without_record(self, context: HookContext, agent: Any, instance: Any,
                                    kind: Optional[str], tool: str, arguments: Mapping[str, Any]) -> str:
        """The agent a call starts that records no checkpoints ("agent 'x'"), or "".

        Its file changes would be missing from a rewind without a word, so the
        call is counted like a shell command. A sub-agent WITH the hooks records
        into this turn (request id inheritance) and is not named.
        """
        from agent_system.servers.agent.server import Agent

        target: Any = None
        if isinstance(instance, Agent):
            if tool == "list_available_tools":
                return ""            # only lists
            target = instance
        elif kind == "sub_agent_manager" and tool == "manage_sub_agent":
            operation = arguments.get("operation") or _inferred_operation(arguments)
            if operation == "create":
                name = arguments.get("agent_type")
                target = server_instance(agent, name) if isinstance(name, str) else None
                if target is None:
                    return ""        # the manager refuses an agent it does not have
            elif operation == "continue":
                name = await self._continued_agent(context, agent, arguments.get("instance_id"))
                if name == "":
                    return ""        # the manager refuses: no such sub-session of this one
                target = server_instance(agent, name) if name else None
                if target is None:
                    return f"sub-agent '{arguments.get('instance_id')}'"
            else:
                return ""
        else:
            return ""
        if not isinstance(target, Agent) or self._records(target):
            return ""
        return f"agent '{getattr(target, 'name', '?')}'"

    @staticmethod
    async def _continued_agent(context: HookContext, agent: Any, instance_id: Any) -> Optional[str]:
        """The agent of the caller's sub-session ``instance_id`` as the manager
        finds it; "" when the manager would refuse, None when it cannot be told."""
        sessions = getattr(getattr(agent, "_session_service", None), "session_manager", None)
        if sessions is None or not isinstance(instance_id, str) or not is_session_id(instance_id):
            return None if sessions is None else ""
        try:
            data = await sessions.load_session(context.user_id, instance_id)
        except Exception as exc:  # noqa: BLE001 - by kind: missing is a refusal, the rest unknown
            if isinstance(exc, FileNotFoundError) or type(exc).__name__ == "SessionNotFoundError":
                return ""
            return None
        if not isinstance(data, Mapping):
            return None
        if (data.get("parent_session") or {}).get("session_id") != context.session_id:
            return ""
        return str(data.get("agent_name") or "") or None
