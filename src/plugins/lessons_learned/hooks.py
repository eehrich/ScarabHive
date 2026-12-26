"""The hooks: lessons into the prompt before an LLM call, lessons read out of a finished session."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List, Optional

from agent_system.hooks.plugin_hook import HookContext, HookResult
from agent_system.utils.params import as_bool

from .base import _BOOKED_APPLICATIONS_KEPT, EXTRACTION_BUDGET, _after
from .prompt_builder import build_lesson_prompt
from .repository import LessonRepository

logger = logging.getLogger(__name__)


class LessonHooks(LessonRepository):
    """The hooks: lessons into the prompt before an LLM call, lessons read out of a finished session."""

    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """Append the active lessons to the history when they changed.

        A `developer` turn at the end, not a block at the head: there a
        provider hoists it into the prompt and a text rebuilt per call
        invalidates the cached prefix behind it. Configuration comes from
        the calling agent's ``hooks.overrides`` (``context.hook_config``);
        the schema `config:` block of this plugin is its SERVER config and
        deliberately not merged in here.
        """
        try:
            agent_name = context.agent_name
            if not agent_name:
                return HookResult(success=True, modified=False)

            # Get hook config from agent overrides
            config = context.hook_config or {}
            max_lessons = config.get("max_lessons", 15)
            max_tokens = config.get("max_tokens", 1500)
            min_confidence = config.get("min_confidence", 0.3)
            include_categories = config.get("include_categories")
            exclude_categories = config.get("exclude_categories", [])

            lessons = await self.get_active_lessons_for_agent(
                agent_name=agent_name,
                min_confidence=min_confidence,
                max_lessons=max_lessons,
                categories=include_categories,
                exclude_categories=exclude_categories,
            )

            if not lessons:
                return HookResult(success=True, modified=False)

            # Build injection text; `lessons` becomes what fits the budget
            shown: List[Dict[str, Any]] = []
            injection = build_lesson_prompt(lessons, max_tokens=max_tokens, shown=shown)
            lessons = shown
            if not injection:
                return HookResult(success=True, modified=False)

            # Append-only: the lessons are a turn in the history, not a block
            # at the head rebuilt on every call. At the head they changed the
            # prompt prefix every step, so the whole history was paid for
            # again; appended at the end, everything before them stays
            # byte-identical. An earlier block keeps its place, and one that
            # compaction took away simply comes back.
            from agent_system.llm.message_roles import DEVELOPER
            from agent_system.llm.models import ChatMessage
            previous = next(
                (msg for msg in reversed(context.messages or [])
                 if getattr(msg, 'injected_by', None) == "lessons_learned"), None)
            written = previous is None or previous.content != injection
            if written and context.messages is not None:
                context.messages.append(ChatMessage(
                    role=DEVELOPER,
                    content=injection,
                    injected_by="lessons_learned",
                ))

            # Record applications. Also when nothing was written: the block
            # from an earlier call still stands in this conversation, so these
            # lessons ARE in front of the model. Counting only the rewrites
            # would turn "applied" into "changed".
            # Once per request: the steps of one request are one application.
            session_id = context.session_id
            request_id = getattr(context, "request_id", None)
            for lesson in lessons:
                key = (session_id, request_id, lesson["lesson_id"])
                if request_id is not None and key in self._booked_applications:
                    continue
                try:
                    await self.record_application(lesson["lesson_id"], session_id, agent_name)
                except Exception as e:
                    logger.warning("lessons_learned: recording the application of %s failed: %s",
                                   lesson["lesson_id"], e)
                    continue
                if request_id is not None:
                    self._booked_applications[key] = None
                    while len(self._booked_applications) > _BOOKED_APPLICATIONS_KEPT:
                        self._booked_applications.popitem(last=False)

            if written:
                logger.info(f"Injected {len(lessons)} lessons for agent '{agent_name}'")
            return HookResult(
                success=True, modified=written, context=context,
                metadata={"injected_lessons": len(lessons)},
            )
        except Exception as e:
            logger.error(f"inject_lessons hook failed: {e}", exc_info=True)
            return HookResult(success=False, modified=False, metadata={"error": str(e)})

    def last_anchor(self, session_id: str, agent_name: str) -> Optional[str]:
        """The fingerprint of the last message an extraction of this session read (None: none yet)."""
        conn = self._get_connection()
        try:
            row = conn.execute("SELECT anchor FROM extraction_log WHERE session_id = ? AND agent_name = ? "
                               "AND anchor IS NOT NULL ORDER BY id DESC LIMIT 1",
                               (session_id, agent_name)).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def log_extraction(self, session_id: str, agent_name: str, extracted: int, anchor: Optional[str],
                       llm_profile: Optional[str]) -> None:
        conn = self._get_connection()
        try:
            conn.execute("INSERT INTO extraction_log (session_id, agent_name, extracted_count, llm_profile, anchor) "
                         "VALUES (?, ?, ?, ?, ?)", (session_id, agent_name, extracted, llm_profile, anchor))
            conn.commit()
        finally:
            conn.close()

    async def on_session_end(self, context: HookContext) -> HookResult:
        """Extract lessons from the part of the conversation no extraction has read yet.

        The session end hooks run at the end of every request, each time with
        the whole conversation so far. Read whole every time, the same first
        messages went to the LLM at every turn and confirmed the same lessons
        again and again. So the log keeps which message an extraction read
        last, and the next one reads the written messages after it -- once
        they are `min_turns`. A mere skip at an unchanged length would not do:
        every request makes the conversation longer. See `unread_part` for why
        it is a fingerprint, not a position.

        One reading takes at most 8000 characters; readings follow each other
        until what is left is less than `min_turns` messages, or
        EXTRACTION_BUDGET is spent. One a request let a talkative session fall
        further behind at every turn, and a compaction then deleted what no
        reading had reached."""
        try:
            agent_name = context.agent_name
            session_id = context.session_id
            if not agent_name or not context.messages:
                return HookResult(success=True, modified=False)

            config = context.hook_config or {}
            min_turns = config.get("min_turns", 5)
            max_lessons = config.get("max_lessons_per_session", 5)
            auto_approve = as_bool(config.get("auto_approve", False))
            extraction_enabled = as_bool(config.get("enabled", True))

            if not extraction_enabled:
                return HookResult(success=True, modified=False)

            key = (session_id, agent_name)
            if key in self._extracting:  # the running one reads on to the end of what is there
                return HookResult(success=True, modified=False, metadata={"skipped_reason": "extraction running"})
            self._extracting.add(key)
            try:
                return await self._extract_readings(context, key, min_turns, max_lessons, auto_approve, config)
            finally:
                self._extracting.discard(key)
        except Exception as e:
            logger.error(f"extract_lessons hook failed: {e}", exc_info=True)
            return HookResult(success=False, modified=False, metadata={"error": str(e)})

    async def _extract_readings(self, context: HookContext, key: tuple[str, str], min_turns: int, max_lessons: int,
                                auto_approve: bool, config: Dict[str, Any]) -> HookResult:
        """The readings of one request, until too little is left or the budget would be passed."""
        from agent_system.servers.agent.components.data_notice import outside_content_in

        from .extraction import extract_lessons_from_conversation, unread_part

        session_id, agent_name = key
        loop = asyncio.get_running_loop()
        deadline = loop.time() + EXTRACTION_BUDGET
        longest = 0.0
        totals = {"extracted": 0, "merged": 0, "confirmed": 0, "skipped": 0, "readings": 0}
        checked = False
        logged = False
        while loop.time() + longest <= deadline:
            # Read afresh every time: another process may have read on.
            previous, unread = unread_part(context.messages, self.last_anchor(session_id, agent_name))
            if logged and previous is None:
                # The anchor just logged is not found in this very list:
                # reading on would read the same messages until the budget
                # is spent.
                logger.warning(f"Extraction for '{agent_name}' stops: its anchor is not found again")
                break

            # Count turns (what a person or the assistant wrote, not yet read)
            if len(unread) < min_turns:
                logger.debug(f"Skipping extraction: {len(unread)} turns < {min_turns} min")
                break
            if not checked:
                # Without the duplicate check nothing is stored and nothing
                # logged: the LLM would be asked about the same messages at
                # every request. Asked once the check works again.
                probe = await self.check_duplicate(agent_name, "lessons learned", "availability probe")
                if probe.error:
                    logger.warning(f"Extraction for '{agent_name}' waits: no duplicate check ({probe.error})")
                    break
                checked = True

            began = loop.time()
            result = await extract_lessons_from_conversation(
                messages=unread,
                agent_name=agent_name,
                session_id=session_id,
                server=self,
                max_lessons=max_lessons,
                auto_approve=auto_approve,
                llm_profile=config.get("extraction_llm_profile", self.llm_profile),
                agent=context.agent,
                previous=previous,
                # The span read, with its tool results (unread holds what was written only).
                outside=bool(outside_content_in(_after(context.messages, previous))),
            )
            longest = max(longest, loop.time() - began)
            totals["readings"] += 1
            totals["extracted"] += result.created_count
            totals["merged"] += result.merged_count
            totals["confirmed"] += result.confirmed_count
            totals["skipped"] += result.skipped_count
            if not result.anchor:  # not logged: the same messages again next request
                break
            logged = True

        logger.info(f"Extraction for '{agent_name}': {totals}")
        return HookResult(success=True, modified=False, metadata=totals)
