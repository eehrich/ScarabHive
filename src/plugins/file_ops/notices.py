"""The changed-files notice: files someone else changed since the agent last saw them, before each LLM call."""

from __future__ import annotations

import asyncio
import logging
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from agent_system.llm.message_roles import DEVELOPER, opens_a_turn
from agent_system.utils.fields import field_of
from agent_system.utils.params import as_bool

from . import ownership
from .base import FileOpsBase
from .ownership import (
    _Before,
    _below,
    _due_turn,
    _files_in,
    _judged,
    _key,
    _last_answer,
    _Look,
    _message_time,
    _NoticeState,
    _Own,
    _own_record,
    _seen_before,
)

if TYPE_CHECKING:
    from .search import FileSearchEngine

logger = logging.getLogger(__name__)

#: Sessions whose notice state one server keeps; the oldest go first.
_NOTICE_SESSIONS = 256
#: Paths whose own writes one session remembers; the oldest go first, but
#: never those of the write just made.
_OWN_LIMIT = 500


class ChangeNotices(FileOpsBase):
    """The changed-files notice: files someone else changed since the agent last saw them, before each LLM call."""

    async def on_pre_llm_call(self, context: Any) -> Any:
        """changed_files_notice: before the first LLM call of a turn, tell the
        agent which files in its workspace were added, changed or removed since
        its previous turn -- by the user, another agent or a command.

        Without it an agent works on from what it read earlier: a file the
        user copied in is unknown to it, one the user edited is quoted from
        memory. The changes come from the semantic index's passes (its journal,
        see index_pass.py), so the hook needs an instance that builds one.

        What counts is when a pass FOUND a change, on the clock that also
        stamps the messages. File times would not do: copying over a file can
        give it an OLDER mtime, and edits made while the agent worked would
        fall before its reply. Each finding is told once per session; the
        boundary below which findings count as told moves only as far as the
        journal is known to be complete (another process's pass reaches it
        only when this one next reads the state). What this session's own
        write tools did is left out while the file still holds what they left
        (by content: an own edit and the user's after it, before the next
        pass, are one finding, and the user's content makes it news; the
        user's before it is noticed as the edit is made, _before_own_write);
        changes the agent made through a shell are listed too.

        Once per turn, appended as a developer note behind what the turn
        already holds (tool_preload's results included): append-only, so the
        cached prefix stays as it was. Told is what stands in the history: a
        note whose model call failed, or whose turn was undone, is told again.
        """
        from agent_system.hooks import HookResult
        from agent_system.llm.models import ChatMessage

        unchanged = HookResult(success=True, modified=False, context=context)
        try:
            messages = list(getattr(context, "messages", None) or [])
            session = getattr(context, "session_id", None) or ""
            # From the first call on, so the session's own writes are kept
            # with the sessions a notice looks after.
            state = self._notice_session(session)
            if state.begun is None:
                first = next((m for m in messages if opens_a_turn(m)), None)
                state.begun = _message_time(first) or time.time()
            turn = _due_turn(messages)
            if turn is None:
                return unchanged
            head, previous = turn
            try:
                held = self.held_root()
            except ValueError:     # held to no folder it can use: told of no other -- and nothing booked as told
                return unchanged
            engine = self._notice_engine()
            if engine is None:
                return unchanged
            state.take_back(_last_answer(messages[:head]))
            if state.since is None:
                # Not known (a new process): from the last notice's look, which
                # it carries as its timestamp -- else from the previous turn's
                # head, before which nothing of this session was looked at.
                since = next((_message_time(m) for m in reversed(messages[:head])
                              if field_of(m, "injected_by") == ownership._NOTICE_BY), None)
                if since is None:
                    since = _message_time(messages[previous])
                if since is None:
                    return unchanged
                state.since = since
            await engine._opened()
            engine._ensure_indexing_started()
            stale = await engine.freshen()
            now = time.time()

            asked_from = state.since
            findings = [entry for entry in engine.findings_after(asked_from)
                        if entry not in state.shown]
            own = dict(state.own)         # a write of the session may land meanwhile
            looked = state.looks[-1].at if state.looks else None

            def judge() -> Tuple[List[Tuple[str, str]], Dict[str, _Own], Dict[str, _Own]]:
                news, told, known = _judged(findings, own, now, looked)
                # A run held to one folder is told of that folder; no run of a path its tools refuse.
                roots = [Path(root).resolve() for root in
                         ([held] if held is not None else self.search_engine.allowed_dirs)]
                return [change for change in news if engine._may_name(change[1], roots)], told, known

            changes, told, known = await asyncio.to_thread(judge)
            look = _Look(now, asked_from, state.shown)
            for key, record in [*told.items(), *known.items()]:
                before = state.own.get(key)
                if before is own.get(key) and (before is None or key in told):  # else written meanwhile: that stands
                    state.own[key] = record
                    look.own[key] = (before, record)
            while len(state.own) > _OWN_LIMIT:
                state.own.pop(next(iter(state.own)))
            state.looks.append(look)

            # Told (or the agent's own): not again. The boundary moves to
            # where the journal is complete; what lies above it stays listed
            # in `shown` until the boundary passes it.
            since = max(asked_from, min(now, engine._journal_synced_at))
            state.shown = {entry for entry in state.shown | set(findings) if entry[0] > since}
            state.since = since

            if not changes:
                return unchanged
            hook_config = getattr(context, "hook_config", None) or {}
            # Against where this look asked from, not where the boundary moved.
            incomplete = stale is not None or engine._journal_trimmed_until > asked_from
            text = self._changed_files_notice(changes, incomplete,
                                              hook_config.get("max_listed", 30))
            context.messages = messages + [ChatMessage(
                role=DEVELOPER, content=text, injected_by=ownership._NOTICE_BY,
                timestamp=datetime.fromtimestamp(now, timezone.utc))]
            return HookResult(success=True, modified=True, context=context,
                              metadata={"changed_files": len(changes)})
        except Exception as e:  # noqa: BLE001 - a notice must never sink the call
            logger.warning("%s: changed-files notice skipped: %s", self.name, e, exc_info=True)
            return unchanged

    def _notice_session(self, session: str) -> _NoticeState:
        """The notice state of *session*, made the most recently used."""
        state = (self._notice_state.pop(session, None) or self._unclaimed.pop(session, None)
                 or _NoticeState())
        self._notice_state[session] = state
        while len(self._notice_state) > _NOTICE_SESSIONS:
            self._notice_state.pop(next(iter(self._notice_state)))
        return state

    def _notice_engine(self) -> Optional["FileSearchEngine"]:
        """The engine whose passes the notice hears from; None where semantic search is off, and no pass runs."""
        engine = self.search_engine._owner() or self.search_engine
        return engine if as_bool(engine.config.get("enable_semantic_search", True)) else None

    def _own_session(self, params: Dict[str, Any]) -> Optional[str]:
        """The session whose writes are to be remembered; None when nobody would ask for them."""
        session = params.get("_session_id")
        return str(session) if session and self._notice_engine() is not None else None

    async def _before_own_write(self, params: Dict[str, Any], path: Path) -> Optional[_Before]:
        """What stands at *path*, or what of a folder there, just before this instance's tools change or move it --
        for _remember_own, which cannot tell afterwards whose the rest of the change was. Never raises."""
        session, engine = self._own_session(params), self._notice_engine()
        if session is None or engine is None:
            return None
        state = self._notice_state.get(session) or self._unclaimed.get(session) or _NoticeState()
        try:
            return await asyncio.to_thread(_seen_before, path, dict(state.own), state.begun, time.time(),
                                           engine.has_booked)
        except Exception as e:  # noqa: BLE001 - the write goes on without it
            logger.debug("%s: state before an own write not read: %s", self.name, e)
            return None

    async def _remember_own(self, params: Dict[str, Any], written=(), moved=(), gone=(),
                            before: Optional[_Before] = None) -> None:
        """What a successful write of this instance's tools left, per session:
        the changed-files notice leaves out a finding the file still matches.
        *written* has new text, *moved* the text it had, in another place.

        Per session, because sessions share an instance: one agent's edit is
        news to another. Kept in memory -- after a restart the agent's last
        edits are listed once as somebody else's. Never raises: the write it
        follows has succeeded."""
        session = self._own_session(params)
        if session is None:
            return
        at = before.at if before is not None else time.time()
        seen, over = (before.since, before.over) if before is not None else ({}, set())

        def records() -> List[Tuple[str, _Own]]:
            out = [(_key(path), _Own(str(path), None, None, at)) for path in gone]
            left = [ownership._DIGEST_TOTAL_BYTES]
            for path in (*written, *moved):
                for file in _files_in(path):
                    name = _below(file, path)
                    record = _own_record(file, seen.get(name, at), left)
                    out.append((_key(file), record._replace(over=path in written or name in over)))
            return out

        try:
            # Read in a thread (a moved folder may hold thousands of files),
            # applied here on the loop, where the hook reads the same dict.
            updates = await asyncio.to_thread(records)
        except Exception as e:  # noqa: BLE001 - a lost record only lists the edit
            logger.debug("%s: own write not remembered: %s", self.name, e)
            return
        if session in self._notice_state:
            own = self._notice_session(session).own
        else:
            aside = self._unclaimed.pop(session, None) or _NoticeState()
            self._unclaimed[session] = aside
            while len(self._unclaimed) > _NOTICE_SESSIONS:
                self._unclaimed.pop(next(iter(self._unclaimed)))
            own = aside.own
        fresh = {key for key, _ in updates}
        for key, record in updates:
            last = own.pop(key, None)
            starts = [last.since] if last is not None else []
            if record.digest is None:
                # Removed: what its own writes left below is gone with it, and
                # what passes found of it since then stays its own.
                below = key + os.sep
                starts += [own.pop(inner).since for inner in [k for k in own if k.startswith(below) and k not in fresh]]
                record = record._replace(since=min([at, *starts]))
            elif record.since == math.inf and before is not None and last is not before.own.get(key):
                # Not somebody else's: another write of this session came between.
                record = record._replace(since=min([at, *starts]))
            own[key] = record
        while len(own) > _OWN_LIMIT:
            oldest = next(iter(own))
            if oldest in fresh:
                break                     # the rest is this write's: all of it holds
            own.pop(oldest)

    def _changed_files_notice(self, changes: List[Tuple[str, str]],
                              incomplete: bool, max_listed: Any) -> str:
        try:
            limit = max(1, int(max_listed))
        except (TypeError, ValueError):
            limit = 30
        # Named as a call of these tools reads them (from the base, or data/...): relative to an
        # allowed folder, "src/a.py" of a folder below the base read the base's src/ instead.
        shown = self._validator.as_named

        lines = []
        listed = 0
        for kind, label in (("added", "added"), ("modified", "changed"), ("removed", "removed")):
            paths = [shown(path) for k, path in changes if k == kind][:max(0, limit - listed)]
            if paths:
                lines.append(f"{label}: {', '.join(paths)}")
                listed += len(paths)
        text = ("Files in the workspace changed since your previous turn, other than "
                "through your own file edits (the user, another agent or a command):\n"
                + "\n".join(lines))
        if len(changes) > listed:
            text += (f"\n...and {len(changes) - listed} more, not listed -- "
                     "search_files or grep_search finds them.")
        if incomplete:
            text += ("\nThe workspace index is still catching up or has forgotten older "
                     "changes, so this list may be incomplete.")
        text += "\nRead a file again before relying on what you saw of it earlier."
        return text.encode("utf-8", "backslashreplace").decode("utf-8")     # a name need not be text (POSIX)
