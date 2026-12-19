"""Lessons Learned Server - SQLite CRUD + VectorStore integration, composed of its layers.

base.py: store, schema, vector index; repository.py: the lessons themselves; on top of it
consolidation.py (merging near-duplicates), ops.py (the tool) and hooks.py (prompt injection,
extraction at session end).
"""

from __future__ import annotations

from .consolidation import LessonConsolidation
from .hooks import LessonHooks
from .ops import LessonOps


class LessonsLearnedServer(LessonOps, LessonConsolidation, LessonHooks):
    """Lessons Learned Tool Server with semantic search.

    Implements:
    - tool: lessons_learned with operations (store/search/list/update/confirm/teach)
    - Hooks: inject_lessons (pre_llm_call), extract_lessons (session_end)
    - Storage: SQLite (structured) + VectorStore (semantic search/dedup)
    """
