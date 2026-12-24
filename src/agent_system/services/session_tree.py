"""Reading the session index: roots, children, subtrees, and the session a person's reference names."""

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
    """The part of ``SessionManager`` that reads the index."""

    def _has_children(self, user_id: str, session_id: str) -> bool:
        """Whether a session has sub-sessions: one stat, no file read (``SessionIndex.has_children``)."""
        return self._index.has_children(user_id, session_id)

    async def list_root_sessions(self, user_id: str) -> List[Dict[str, Any]]:
        """Top-level sessions only, newest first, each flagged ``has_children``: one read, of the main index."""
        return await self._index.list_roots(user_id)

    async def list_child_sessions(
        self, user_id: str, parent_session_id: str, annotate_children: bool = True
    ) -> List[Dict[str, Any]]:
        """Direct children of one parent, newest first: one read, of that parent's sub-index.

        Each is flagged ``has_children``, which costs one stat per child; ``annotate_children=False`` leaves it off,
        for a caller that walks the whole subtree anyway.
        """
        return await self._index.list_children(user_id, parent_session_id, annotate_children)

    async def subtree_ids(self, user_id: str, session_id: str) -> List[str]:
        """``session_id`` and every session below it, each after its parent, as the sub-indexes name them: a stale one
        may name a session that hangs elsewhere by now."""
        return await asyncio.to_thread(self._index.subtree_ids, user_id, session_id)

    async def resolve_session_ref(self, user_id: str, ref: str, *,
                                  others: Optional[list] = None) -> Optional[str]:
        """The id of the session a person means with ``ref``: its id, its title or the start of either; None when
        nothing matches.

        An existing id wins over a title that looks like one. Then an exact title: of several sessions with the same
        one, the most recently updated. A start counts only when it names exactly one session, title and id starts
        together (an id's from ``MIN_ID_PREFIX`` characters on): starting a new session is better than joining the
        wrong one.

        Titles are looked up among the top-level sessions, which the listings show: a sub-agent's title is the start
        of its task, and many share it. An id reaches any session.

        *others*, when given, receives the ids of the other sessions with the same exact title, so that the caller
        can say that it took the newest of several.
        """
        ref = (ref or "").strip()
        if not ref:
            return None
        if self.belongs_to(user_id, ref):
            return self._session_file(user_id, ref).resolve().stem   # as it is spelled, where case is ignored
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
