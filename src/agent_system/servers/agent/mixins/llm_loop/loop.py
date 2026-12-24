"""Phase 2 of a run: the step loop, _execute_llm_loop, and the order of a step's phases.

_execute_llm_loop sets the run up (its structured output checked, its loop detector and stuck
escalator built, its state in a LoopState) and runs the steps, up to max_steps and one final call.
_run_step is the step, phase by phase; a phase that ends the step early says so on the StepState
(StepEnd).
"""
from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Optional

from .....core import turn_runs
from .....core.request_context import current_run_pauses_for
from .....llm.model_tiers import ADVANCED, OFF, current_llm_tiers
from .....llm.models import LLMClient
from .....llm.structured_output import (
    STRUCTURED_OUTPUT_INVALID, STRUCTURED_OUTPUT_UNAVAILABLE, STRUCTURED_OUTPUT_UNSUPPORTED,
    InvalidResponseFormat, ResponseFormat,
    SchemaCheckerError, instruction_text, prepare_response_format,
    unsupported_message,
)
from .....tools.status import StatusScope
from ..run_phases import ConversationContext
from .answer import AnswerMixin
from .fallback import FallbackMixin
from .llm_call import LLMCallMixin
from .state import LoopState, StepEnd, StepState, takes_format
from .step import StepMixin
from .step_llm import StepLLMMixin
from .tool_step import ToolStepMixin

if TYPE_CHECKING:
    from ...server import Agent

logger = logging.getLogger(__name__)


class LLMLoopMixin(LLMCallMixin, StepLLMMixin, FallbackMixin, StepMixin, AnswerMixin, ToolStepMixin):
    """The step loop and the LLM call of a step (see the package docstring).

    Relies on nearly everything Agent.__init__ sets up (``llm``, ``agent_config``, ``system_config``,
    ``timeouts``, ``llm_profile_info``, ``_reasoning_loop_config``, the session tracker, the hook,
    tool execution and request managers, ``_step_llms``) and on the methods of the other mixins:
    the step's LLM (llm_selection.py), its prompts and notes (prompts.py), the live state
    (live_state.py), the saves (persistence.py) and the presence step (run.py).
    """

    async def _execute_llm_loop(
        self: Agent,
        context: ConversationContext,
        request_id: str,
        session_id: str,
        status_coordinator: StatusScope,
        status_worker: StatusScope,
        llm_override: Optional[LLMClient] = None,
        llm_profile_info_override: Optional[str] = None,
        use_advanced_model: bool = False,
        response_format: Optional[ResponseFormat] = None,
        on_worker: bool = False,
    ):
        """Phase 2 of a run: its steps, up to max_steps and one final call that only asks for the answer.

        Yields the run's events (heartbeat, thinking, status, tool_*, final, error, cancelled); its errors and
        its answer are in them, nothing is returned. *on_worker*: llm_override is the worker tier's, so its
        chain is the first fallback.
        """
        # Phase 1 checked this already; here for a direct caller.
        active_llm = llm_override if llm_override is not None else self.llm
        if active_llm is None:
            raise RuntimeError("No LLM available; agent requires an LLM to run")

        display_profile_info = self.llm_profile_info
        max_block_seconds = float(self.agent_config.fallback_recovery_seconds
                                  if self.agent_config else 3600)
        max_outage_seconds = float(self.agent_config.network_outage_seconds
                                   if self.agent_config else 0)

        max_cut_off_notes = int(getattr(self.agent_config, "output_cap_notes", 0) or 0)

        # The turn as it begins, on disk before the first model call where someone may look for it from elsewhere
        # (another tab, a reload): a coding CLI answering as the model takes minutes to its first answer. Not for
        # a program's runs, which nobody looks for.
        if turn_runs.looked_for(session_id):
            await self._persist_conversation(session_id, context.messages, to_disk=True, note="turn start")

        # A format nobody checked yet (a caller that built it itself; openai_api prepares its own):
        # its schema goes through the worker's subset before anything runs, and the run works with
        # what the worker made of it.
        if response_format is not None and not response_format.checked:
            from .....core.request_context import get_request_user

            try:
                response_format = await prepare_response_format(response_format, owner=get_request_user(request_id))
            except (InvalidResponseFormat, SchemaCheckerError) as bad:
                unavailable = isinstance(bad, SchemaCheckerError)  # busy or broken: no verdict on the format
                error_msg = (f"Structured output: the format could not be checked, the checker is not available: {bad}"
                             if unavailable else f"Structured output: the requested format cannot be used: {bad}")
                logger.warning("[%s] %s", self.name, error_msg)
                yield {"type": "error", "message": error_msg,
                       "error_type": STRUCTURED_OUTPUT_UNAVAILABLE if unavailable else STRUCTURED_OUTPUT_INVALID}
                return

        # The run's own model decides at the start, not at the first step that lands on it: a
        # walk around it while it is blocked would otherwise end the run mid-way, after its tool
        # steps, once the block lifts and the next step goes back to it.
        if not takes_format(response_format, active_llm):
            error_msg = unsupported_message(active_llm, response_format)
            logger.warning("[%s] %s", self.name, error_msg)
            yield {"type": "error", "message": error_msg, "error_type": STRUCTURED_OUTPUT_UNSUPPORTED}
            return
        # The description as it goes into the history: a note that is there under its marker but
        # says something else (a compaction's placeholder) does not count as there.
        format_note_text = instruction_text(response_format) if response_format is not None else None

        # One per run: the agent serves concurrent requests, and the calls of an earlier turn are no loop
        # of this one.
        loop_detector = self._create_loop_detector()

        # Per run as well. Never opens unless it is configured, an advanced profile exists and the run is
        # not on it already.
        advanced_off = (current_llm_tiers.get() or {}).get(ADVANCED) == OFF
        escalator = self._create_stuck_escalator(
            already_advanced=(use_advanced_model or advanced_off or self._switches_model(llm_override)))
        escalate_error_streak = int(
            getattr(self.agent_config, "escalate_error_streak", 2)) if self.agent_config else 2

        # What lives across the steps (state.py); its fields say what each guard counts.
        run = LoopState(
            context=context,
            request_id=request_id,
            session_id=session_id,
            status_coordinator=status_coordinator,
            status_worker=status_worker,
            llm_override=llm_override,
            llm_profile_info_override=llm_profile_info_override,
            use_advanced_model=use_advanced_model,
            on_worker=on_worker,
            advanced_off=advanced_off,
            response_format=response_format,
            format_note_text=format_note_text,
            tools_schema=context.tools_schema,
            tool_name_mapping=context.tool_name_mapping,
            max_steps=context.max_steps,
            main_token=context.main_token,
            max_block_seconds=max_block_seconds,
            loop_detector=loop_detector,
            escalator=escalator,
            escalate_error_streak=escalate_error_streak,
            active_llm=active_llm,
            display_profile_info=display_profile_info,
            max_cut_off_notes=max_cut_off_notes,
            max_outage_seconds=max_outage_seconds,
            pauses_for=current_run_pauses_for.get(),
        )

        # One iteration past the budget: the final call, a step like any other (hooks, fallbacks, streaming),
        # except that none follows it.
        for step in range(run.max_steps + 1):
            st = StepState(step=step, final_call=step == run.max_steps)
            async with contextlib.aclosing(self._run_step(run, st)) as events:
                async for event in events:
                    yield event
            if st.end is StepEnd.RUN:
                return

        # The final call ended without text and without a tool call that ran. Its cancel is reported here: a
        # step's is at the top of the next one, and there is none.
        if self._is_cancelled(request_id):
            async with contextlib.aclosing(self._cancelled_events(run, run.max_steps)) as events:
                async for event in events:
                    yield event
            return
        yield {"type": "error", "message": "LLM planner reached max steps without final answer."}

    async def _run_step(self: Agent, run: LoopState, st: StepState):
        """One step, phase by phase. A phase that ends the step sets ``st.end``, and no phase after it runs."""
        async with contextlib.aclosing(self._begin_step(run, st)) as events:  # step.py
            async for event in events:
                yield event
        if st.ended():
            return
        await self._choose_step_llm(run, st)  # step_llm.py
        async with contextlib.aclosing(self._run_pre_llm_hooks(run, st)) as events:  # step.py
            async for event in events:
                yield event
        if st.ended():
            return
        await self._settle_step_llm(run, st)  # step_llm.py
        async with contextlib.aclosing(self._call_step_llm(run, st)) as events:  # fallback.py
            async for event in events:
                yield event
        if st.ended():
            return

        await self._record_answer(run, st)  # step.py
        async with contextlib.aclosing(self._run_post_llm_hooks(run, st)) as events:
            async for event in events:
                yield event
        async with contextlib.aclosing(self._show_answer(run, st)) as events:
            async for event in events:
                yield event
        self._check_truncation(run, st)
        async with contextlib.aclosing(self._handle_empty_answer(run, st)) as events:
            async for event in events:
                yield event
        if st.ended():
            return

        if st.tool_calls:
            async with contextlib.aclosing(self._tool_step(run, st)) as events:  # tool_step.py
                async for event in events:
                    yield event
            return
        async with contextlib.aclosing(self._text_step(run, st)) as events:  # answer.py
            async for event in events:
                yield event
        if not st.ended():
            self._set_live_messages(run.session_id, run.messages.copy())
