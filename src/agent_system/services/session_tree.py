"""Reading the session index: a user's sessions, roots and children, subtrees, and resolving a reference to one session."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from .session_store import SessionStore

logger = logging.getLogger(__name__)

#: The shortest start of a session id that resolve_session_ref takes for the id: a shorter one fits
#: some id by chance and joins a stranger's conversation instead of creating the session it names.
MIN_ID_PREFIX = 4


class SessionTree(SessionStore):
    """Reading the session index: a user's sessions, roots and children, subtrees, and resolving a reference to one session."""

    async def list_sessions(self, user_id: str) -> List[Dict[str, Any]]:
        """List all sessions for a user using fast index lookup.
        
        Args:
            user_id: User identifier
        
        Returns:
            List of session metadata dictionaries (without full message history)
        """
        return await self._index.list_all(user_id)

    def _has_children(self, user_id: str, session_id: str) -> bool:
        """Whether a session has sub-sessions -- one stat, no file read (``SessionIndex.has_children``).

        Asked by the sub-agent manager's panel for a node it is about to show.
        """
        return self._index.has_children(user_id, session_id)

    async def list_root_sessions(self, user_id: str) -> List[Dict[str, Any]]:
        """Top-level sessions only, newest first, each flagged ``has_children``.

        This is what the sidebar needs. ``list_sessions`` merges the main index
        with every per-parent sub-index — with tens of thousands of sub-sessions
        that means reading thousands of files and building a payload the caller
        then discards. Roots live exclusively in the main index, so one read is
        enough. Children are fetched on demand via ``list_child_sessions``.
        """
        return await self._index.list_roots(user_id)

    async def list_child_sessions(
        self, user_id: str, parent_session_id: str, annotate_children: bool = True
    ) -> List[Dict[str, Any]]:
        """Direct children of one parent, newest first, each flagged ``has_children``.

        Reads exactly that parent's ``.subs.<parent>.index.json`` — one file.

        ``annotate_children=False`` leaves off ``has_children``, which costs one stat
        per child. The sidebar needs it to draw an expand toggle; a caller that walks
        the whole subtree itself already knows and pays hundreds of stats for nothing.
        """
        return await self._index.list_children(user_id, parent_session_id, annotate_children)

    async def subtree_ids(self, user_id: str, session_id: str) -> List[str]:
        """``session_id`` and every session below it, each after its parent: the tree the
        session list shows, hung together by ``parent_session`` -- a sub-agent's session,
        a state machine run's, the sessions of the run's agents.

        Walked down one parent at a time, in a worker thread (SessionIndex.subtree_ids:
        one sub-index per parent that has children; a stale sub-index naming a session
        further up does not keep the walk going).
        """
        return await asyncio.to_thread(self._index.subtree_ids, user_id, session_id)

    async def resolve_session_ref(self, user_id: str, ref: str, *,
                                  others: Optional[list] = None) -> Optional[str]:
        """The session ``ref`` names: an id, or the TITLE of one.

        A session id is machine-made (``2332j2kj22k``) and cannot be renamed:
        it is the key the usage tracker, the message debugger, the context
        stores, the sub-session indexes and the presence locks all file their
        rows under. The name a person remembers is the title, so the title is
        what they may type -- ``--session "FPGA Quartus"`` and ``/resume
        FPGA Quartus`` find the same session the id would.

        An existing id always wins over a title that looks like one. Then an
        exact title -- where several sessions carry the same one (a pipeline
        writes hundreds of "Score section 3"), the most recently updated is
        meant, because that is the one its person worked in. A prefix counts
        only when it names exactly ONE session: ``--session build`` creates a
        session called "build" unless a single stored title starts that way,
        and joining a stranger's conversation because the first letters
        matched is worse than starting a new one. The start of an ID counts
        the same way, from ``MIN_ID_PREFIX`` characters on -- the listing
        shows ids, and a title prefix and an id prefix are one pool: a ref
        that starts one session's title and another's id names neither.
        None when nothing matches.

        *others*, when given, receives the ids of the other sessions that
        carry the same exact title -- so the caller can say it took the newest
        of several instead of letting the choice pass unseen.

        Titles are looked up among the TOP-LEVEL sessions only, the ones the
        listings show and /title names: a sub-agent's title is the first 100
        characters of its task, repeated pipeline tasks share them by the
        hundred, and a title typed by a person must neither land in one of
        those nor count them as namesakes the listing then cannot show. An id
        still reaches any session, sub-agents' included.
        """
        ref = (ref or "").strip()
        if not ref:
            return None
        if self.belongs_to(user_id, ref):
            return ref
        wanted = ref.casefold()
        rows = await self.list_root_sessions(user_id)

        def newest(matches: list) -> Optional[str]:
            if not matches:
                return None
            best = max(matches, key=lambda r: str(r.get("updated_at") or ""))
            return best.get("session_id")

        titled = [(r, str(r.get("title") or "").strip().casefold()) for r in rows]
        same = [r for r, title in titled if title == wanted]
        exact = newest(same)
        if exact:
            if others is not None:
                others.extend(r.get("session_id") for r in same if r.get("session_id") != exact)
            return exact
        by_id = len(wanted) >= MIN_ID_PREFIX
        starting = {r.get("session_id") for r, title in titled
                    if title.startswith(wanted)
                    or (by_id and str(r.get("session_id") or "").casefold().startswith(wanted))}
        starting.discard(None)
        return starting.pop() if len(starting) == 1 else None
