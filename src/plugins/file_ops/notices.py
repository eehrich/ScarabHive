"""The changed-files notice: files someone else changed since the agent last saw them, before each LLM call."""

from __future__ import annotations

import asyncio
import logging
import os
import time
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any, Dict, List, Tuple

from agent_system.llm.message_roles import DEVELOPER
from agent_system.utils.fields import field_of

from . import ownership
from .base import FileOpsBase
from .ownership import (
    _due_turn,
    _is_own,
    _key,
    _message_time,
    _NoticeState,
    _Own,
    _own_divergence,
    _own_record,
)
from .index_records import latest_per_path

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
        (by content: an own edit and the user's before the next pass are one
        finding, and the user's content makes it news); changes the agent made
        through a shell are listed too.

        Once per turn, appended as a developer note behind what the turn
        already holds (tool_preload's results included): append-only, so the
        cached prefix stays as it was.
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
            turn = _due_turn(messages)
            if turn is None:
                return unchanged
            head, previous = turn
            try:
                held = self.held_root()
            except ValueError:     # held to a folder it cannot use: told of no other -- and nothing booked as told
                return unchanged
            engine = self.search_engine._owner() or self.search_engine
            if not engine.config.get("enable_semantic_search", True):
                return unchanged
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
            if not engine._vector_store_initialized:
                engine._init_vector_store()
            engine._ensure_indexing_started()
            stale = await engine.freshen()
            now = time.time()

            asked_from = state.since
            findings = [entry for entry in engine.findings_after(asked_from)
                        if entry not in state.shown]
            own = dict(state.own)         # a write of the session may land meanwhile

            def judge() -> Tuple[List[Tuple[float, str, str]], Dict[str, _Own], List[Tuple[str, _Own]]]:
                news = [entry for entry in findings if not _is_own(entry, own)]
                listed = {_key(entry[2]) for entry in news}
                news.extend((now, kind, path) for kind, path in _own_divergence(own)
                            if _key(path) not in listed)
                # Someone else moved a path the session wrote on: told now,
                # what it holds now is what the agent knows of it -- a later
                # finding of the same is not news again, a further change is.
                # A folder it removed keeps its record (its own removals in
                # there may still be found late); what it holds now is known
                # from here on.
                told: Dict[str, _Own] = {}
                known: List[Tuple[str, _Own]] = []
                for _, _, path in news:
                    key = _key(path)
                    if key not in own:
                        continue
                    target = Path(own[key][0])
                    if target.is_dir():
                        files = islice((f for f in target.rglob("*") if f.is_file()), ownership._OWN_TREE_FILES)
                        known.extend((_key(f), _own_record(f)) for f in files)
                    else:
                        told[key] = _own_record(target, removed=not os.path.lexists(target))
                return news, told, known

            news, told, known = await asyncio.to_thread(judge)
            for key, record in told.items():
                if state.own.get(key) is own[key]:    # else written again meanwhile: that stands
                    state.own[key] = record
            for key, record in known:
                state.own.setdefault(key, record)
            while len(state.own) > _OWN_LIMIT:
                state.own.pop(next(iter(state.own)))

            # Told (or the agent's own): not again. The boundary moves to
            # where the journal is complete; what lies above it stays listed
            # in `shown` until the boundary passes it.
            since = max(asked_from, min(now, engine._journal_synced_at))
            state.shown = {entry for entry in state.shown | set(findings) if entry[0] > since}
            state.since = since

            changes = latest_per_path(news)
            if held is not None:   # a run held to one folder is told of that folder
                changes = [(kind, path) for kind, path in changes if Path(path).is_relative_to(held)]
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

    async def _remember_own(self, params: Dict[str, Any], written=(), gone=()) -> None:
        """What a successful write of this instance's tools left, per session:
        the changed-files notice leaves out a finding the file still matches.

        Per session, because sessions share an instance: one agent's edit is
        news to another. Kept in memory -- after a restart the agent's last
        edits are listed once as somebody else's. Never raises: the write it
        follows has succeeded."""
        session = params.get("_session_id")
        if not session:
            return

        def digests() -> List[Tuple[str, _Own]]:
            out = [(_key(path), _own_record(path, removed=True)) for path in gone]
            for path in written:
                if path.is_dir():
                    files = list(islice((f for f in path.rglob("*") if f.is_file()),
                                        ownership._OWN_TREE_FILES))
                else:
                    files = [path]
                out.extend((_key(f), _own_record(f)) for f in files)
            return out

        try:
            # Read in a thread (a moved folder may hold thousands of files),
            # applied here on the loop, where the hook reads the same dict.
            updates = await asyncio.to_thread(digests)
        except Exception as e:  # noqa: BLE001 - a lost record only lists the edit
            logger.debug("%s: own write not remembered: %s", self.name, e)
            return
        session = str(session)
        if session in self._notice_state:
            own = self._notice_session(session).own
        else:
            aside = self._unclaimed.pop(session, None) or _NoticeState()
            self._unclaimed[session] = aside
            while len(self._unclaimed) > _NOTICE_SESSIONS:
                self._unclaimed.pop(next(iter(self._unclaimed)))
            own = aside.own
        for key, value in updates:
            if value[1] is None:
                # Removed: what its own writes left below is gone with it.
                below = key + os.sep
                for inner in [k for k in own if k.startswith(below)]:
                    del own[inner]
            own.pop(key, None)
            own[key] = value
        fresh = {key for key, _ in updates}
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
        return text + "\nRead a file again before relying on what you saw of it earlier."
