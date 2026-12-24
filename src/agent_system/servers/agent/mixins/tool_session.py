"""The agent called as a tool: the session of its own it runs on, one per caller session.

tool_session_id names that session, ToolSessionMixin readies it for a call (tool_session): refused
when the agent runs above the call already (RECURSIVE_CALL), read back or filed with the caller's
sub-agent budget, and refused when that cannot be done (TOOL_SESSION_UNAVAILABLE).
See docs/_arch_agent_system_architecture.md.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import TYPE_CHECKING, Any, Optional

from ....core.session_ids import MAX_SESSION_ID, is_ephemeral_session
from ..refusals import FOREIGN_SESSION, RECURSIVE_CALL, TOOL_SESSION_UNAVAILABLE

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


#: The longest id tool_session_id gives. Every level below a caller adds a name and a digest, and the id is part of
#: file names (``.subs.<id>.index.json`` and its lock and temporary files) that the file system limits.
TOOL_SESSION_ID_MAX = MAX_SESSION_ID


class _ToolSessionUnavailable(RuntimeError):
    """The session of an agent called as a tool could not be made ready with its caller's sub-agent budget
    (Agent._file_tool_session); answered as TOOL_SESSION_UNAVAILABLE."""


def tool_session_id(caller_session_id: str, agent_name: str) -> str:
    """The session an agent called as a tool runs on: one of its own per caller session and agent.

    A conversation of its own, not the caller's file: a second call in the same caller session sees the
    first one's turn, and the run saves nothing into the caller's transcript.

    From the framework's injected ``_session_id`` and the agent's own name only, never from what a model
    passes. The same pair gives the same id, in every process. It starts with the caller's id, so a
    throwaway caller (EPHEMERAL_SESSION_PREFIX) gives a throwaway session. The name is cut to what a
    session id may hold (SessionManager._validate_session_id), and the digest of both keeps names apart
    that cut to the same text. Over TOOL_SESSION_ID_MAX the caller's id is cut to its start, and a longer
    digest keeps the id apart.
    """
    import hashlib
    import re

    name = re.sub(r"[^A-Za-z0-9_-]", "-", agent_name)[:40] or "agent"
    digest = hashlib.sha1(f"{caller_session_id}\0{agent_name}".encode("utf-8"), usedforsecurity=False).hexdigest()
    session_id = f"{caller_session_id}--{name}-{digest[:8]}"
    if len(session_id) <= TOOL_SESSION_ID_MAX:
        return session_id
    tail = f"--{name}-{digest[:16]}"
    return caller_session_id[:TOOL_SESSION_ID_MAX - len(tail)] + tail


class ToolSessionMixin:
    """The session an agent called as a tool runs on (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``agent_config``, ``_session_tracker``,
    ``_session_service`` and ``_tool_session_openings``, and asks AccessMixin._foreign_session.
    """

    async def tool_session(self: Agent, params: dict[str, Any], request_id: Optional[str] = None
                           ) -> tuple[Optional[str], Optional[dict[str, str]]]:
        """(the session a tool call of this agent runs on, why it may not run -- or None).

        For every tool that runs this agent (Agent.call, any ``execute_task``): never the caller's session,
        but one of this agent's own below it, opened for the call (_open_tool_session). *request_id*: the id
        the run goes under, when it is not the call's own (_request_for_injected_user). No caller session:
        (None, None) -- the run starts a session of its own.

        The refusal is ``{"error": <what to tell the caller>, "error_type": FOREIGN_SESSION, RECURSIVE_CALL
        or TOOL_SESSION_UNAVAILABLE}``, for the tool's answer as it is: nothing ran. Raises when the session
        cannot be read (SessionService.open_for_run).
        """
        caller_session_id = params.get("_session_id")
        if not caller_session_id:
            return None, None
        session_id = tool_session_id(caller_session_id, self.name)
        if request_id is None:
            request_id = params.get("request_id") or params.get("_request_id")
        task = params.get("task") or params.get("query") or params.get("prompt") or ""
        return session_id, await self._open_tool_session(
            request_id, caller_session_id, session_id, caller_agent=params.get("_agent_name"), title=str(task))

    async def _open_tool_session(self: Agent, request_id: Optional[str], caller_session_id: str, session_id: str, *,
                                 caller_agent: Optional[str] = None, title: str = "") -> Optional[dict[str, str]]:
        """Ready the sub-session this agent runs on when called as a tool; tool_session's refusal, or None.

        Refused first when this agent runs above the call already: every level would open a new session below
        its caller's, and nothing would end the recursion (_runs_above).

        Its user is the call's registered owner. A session this process holds is run on if it is that user's
        (_foreign_session); a stored one is read back; a new one is filed right away with the caller's
        sub-agent budget or not at all (_file_tool_session), because a sub-agent manager this agent calls in
        its first step files its sub-agents in that record. Below a throwaway caller nothing is stored.

        One this process deleted is forgotten and made afresh (_forget_deleted): its id is the same for every
        call in the caller's session, and a tombstoned one is never stored again.

        The metadata names the caller's session and agent as its parent, on every call: a session read back
        has it not, the calls below find the chain above them by it (session_chain), and it leaves this
        agent's tracker with the caller's session (SessionTracker.discard_session).
        """
        above = self._runs_above(caller_session_id)
        if above:
            logger.warning("[%s] call from session %s refused: it runs above it, in session %s",
                           self.name, caller_session_id, above)
            return {"error": f"{self.name} is running above this call already (in session {above}): an agent "
                             f"does not call itself, directly or through other agents called as tools",
                    "error_type": RECURSIVE_CALL}
        # Two parallel calls of the caller's session both find it new: without the lock the second would run on the
        # first's half-opened copy (no parent, not filed), and its save would make the record without the budget.
        async with self._opening_of(session_id):
            return await self._ready_tool_session(request_id, caller_session_id, session_id,
                                                  caller_agent=caller_agent, title=title)

    @contextlib.asynccontextmanager
    async def _opening_of(self: Agent, session_id: str):
        """The lock one opening of a tool session holds (_open_tool_session); kept while anybody holds or waits
        for it, so nothing grows with the sessions of the process."""
        openings = self._tool_session_openings
        entry = openings.setdefault(session_id, [asyncio.Lock(), 0])
        entry[1] += 1
        try:
            async with entry[0]:
                yield
        finally:
            entry[1] -= 1
            if not entry[1]:
                openings.pop(session_id, None)

    async def _ready_tool_session(self: Agent, request_id: Optional[str], caller_session_id: str, session_id: str, *,
                                  caller_agent: Optional[str], title: str) -> Optional[dict[str, str]]:
        """_open_tool_session, one opening of the session at a time."""
        from ....core.request_context import get_request_user
        from ....services.session_store import SessionPermissionError

        tracker = self._session_tracker
        service = getattr(self, "_session_service", None)
        sessions = getattr(service, "session_manager", None) if service is not None else None
        if sessions is not None and sessions.is_deleted(session_id) is True:
            await self._forget_deleted(service, sessions, session_id)
        parent = {"parent_session_id": caller_session_id}
        if caller_agent:
            parent["parent_agent"] = caller_agent
        held = tracker.get_session_metadata(session_id)
        if held:
            foreign = self._foreign_session(request_id, session_id)
            if foreign:
                return {"error": foreign, "error_type": FOREIGN_SESSION}
            tracker.set_session_metadata(session_id, {**held, **parent})
            return None
        owner = (get_request_user(str(request_id), default=None) if request_id else None) or "anonymous"
        profile = self.agent_config.default_llm_profile if self.agent_config else "normal"
        if sessions is not None:
            try:
                exists = await service.open_for_run(self, owner, session_id, profile)
            except SessionPermissionError:
                return {"error": f"Session {session_id} belongs to another user", "error_type": FOREIGN_SESSION}
            if not exists and not is_ephemeral_session(session_id):
                try:
                    await self._file_tool_session(sessions, owner, caller_session_id, session_id, profile, title)
                except BaseException as exc:
                    # Left in the tracker, the next call would run on it, unfiled and without the budget.
                    tracker.discard_session(session_id)
                    if isinstance(exc, SessionPermissionError):
                        return {"error": str(exc), "error_type": FOREIGN_SESSION}
                    if isinstance(exc, _ToolSessionUnavailable):
                        return {"error": str(exc), "error_type": TOOL_SESSION_UNAVAILABLE}
                    raise
        tracker.set_session_metadata(session_id, {
            "user_id": owner, "agent_name": self.name, "llm_profile": profile,
            "parent_session_id": caller_session_id, "parent_agent": caller_agent})
        return None

    async def _forget_deleted(self: Agent, service: Any, sessions: Any, session_id: str) -> None:
        """Forget a tool session this process deleted: the tracker's copy and the delete's tombstone -- unless a run
        has it, then the delete stands and that run is refused its saves.

        Under the session's save lock (SessionService.save_lock), which the saves without a run lock take: one that
        read the history before the delete writes it now, into the tombstone, or finds nothing afterwards."""
        from ..components.session_tracking import a_run_has

        save_lock = getattr(service, "save_lock", None)
        async with (save_lock(session_id) if save_lock is not None else contextlib.nullcontext()):
            if sessions.is_deleted(session_id) is True and not a_run_has(session_id):
                self._session_tracker.discard_session(session_id)
                sessions.lift_tombstone(session_id)

    def _runs_above(self: Agent, caller_session_id: str) -> Optional[str]:
        """The session above a tool call from *caller_session_id* that a run of this agent has right now -- that one
        or one it runs below (session_chain) -- or None.

        Asked of the runs' locks, not of the metadata: that names who called there last (``parent_agent``), which
        need not run now, and nobody for a caller that injects no ``_agent_name``. An append or an opening that
        holds the lock is no run (SessionTracker.run_has)."""
        from ..components.session_tracking import session_chain

        tracker = self._session_tracker
        return next((session_id for session_id in session_chain(caller_session_id)
                     if tracker.run_has(session_id)), None)

    async def _file_tool_session(self: Agent, sessions: Any, owner: str, caller_session_id: str, session_id: str,
                                 profile: str, title: str) -> None:
        """File the record of a new tool session before its run: below the caller's session (hidden from the session
        list, never woken) and at the caller's place in a sub-agent tree.

        Its nesting budget is the caller's own, not one level less, so that a strict manager above bounds the
        whole subtree across the hop (SubAgentManager._create_sub_session); ``depth`` is one more, for display.

        A caller without a budget makes this best effort: the run's first save files the session as well. With
        one, a record made later would have none, and a manager below would count from its own maximum. So a budget
        that cannot be read or written raises _ToolSessionUnavailable, and the call does not run."""
        from ....services.session_store import SessionNotFoundError, SessionPermissionError

        try:
            caller = await sessions.load_session(owner, caller_session_id)
        except SessionNotFoundError:  # no stored caller (a new one): no tree above to count from
            caller = {}
        except SessionPermissionError as exc:  # another user's: _open_tool_session refuses the call as such
            raise SessionPermissionError(f"Session {caller_session_id} belongs to another user") from exc
        except Exception as exc:
            raise _ToolSessionUnavailable(f"the sub-agent budget of session {caller_session_id} could not be "
                                          f"read, and {self.name} does not run without it: {exc}") from exc
        depth, budget = caller.get("depth"), caller.get("depth_budget")
        place: dict[str, int] = {}
        if isinstance(depth, int) or isinstance(budget, int):
            place["depth"] = (depth if isinstance(depth, int) else 1) + 1
            if isinstance(budget, int):
                place["depth_budget"] = budget
        try:
            await sessions.create_session(
                user_id=owner, session_id=session_id, title=(title or self.name)[:50], agent_name=self.name,
                llm_profile=profile, parent_session_id=caller_session_id, **place)
            return
        except ValueError as exc:
            if "already exists" in str(exc):
                # Made meanwhile, by a run of another process, say: without the budget it is not this call's to run on
                # either.
                await self._budget_on_record(sessions, owner, session_id, place)
                return
            failure: Exception = exc
        except Exception as exc:
            failure = exc
        if "depth_budget" in place:
            raise _ToolSessionUnavailable(f"the session of {self.name} below {caller_session_id} could not be "
                                          f"stored with its caller's sub-agent budget, and it does not run "
                                          f"without it: {failure}") from failure
        logger.warning("[%s] tool session %s could not be filed: %s", self.name, session_id, failure)

    async def _budget_on_record(self: Agent, sessions: Any, owner: str, session_id: str, place: dict[str, int]) -> None:
        """Put the caller's budget on a tool session's record that was made meanwhile (_file_tool_session).

        Only the two keys, and in turn with the session's saves (SessionService.save_lock): writing back the whole
        record would undo what a save wrote since it was read. Raises _ToolSessionUnavailable when the record cannot
        be read or written, SessionPermissionError when it is another user's."""
        from ....services.session_store import SessionPermissionError

        if "depth_budget" not in place:
            return
        service = getattr(self, "_session_service", None)
        save_lock = getattr(service, "save_lock", None) if service is not None else None
        async with (save_lock(session_id) if save_lock is not None else contextlib.nullcontext()):
            try:
                record = await sessions.load_session(owner, session_id)
            except SessionPermissionError as exc:
                raise SessionPermissionError(f"Session {session_id} belongs to another user") from exc
            except Exception as exc:
                raise _ToolSessionUnavailable(f"the session of {self.name} ({session_id}) could not be read for "
                                              f"its caller's sub-agent budget, and it does not run without it: "
                                              f"{exc}") from exc
            if all(record.get(key) == value for key, value in place.items()):
                return
            try:
                await sessions.set_session_place(owner, session_id, **place)
            except Exception as exc:
                raise _ToolSessionUnavailable(f"the session of {self.name} ({session_id}) could not be stored with "
                                              f"its caller's sub-agent budget, and it does not run without it: "
                                              f"{exc}") from exc
