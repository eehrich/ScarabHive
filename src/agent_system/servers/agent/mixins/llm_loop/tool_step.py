"""A step whose answer calls tools: loop detection, the tools, and the history after them.

The calls are checked against the run's tool-call loop detector first (an intervention note, an
escalation window, identical calls answered instead of run); the rest run through the tool execution manager, their events
streamed as they come. A step whose calls all failed counts towards the stuck escalation. The
results then join the history -- or a tool replaced the history (set_compacted_messages) and it is
rebuilt around them -- and the turn is saved. On the final call the tools run once and the run ends
with an error, since no step follows to read their results.
"""
from __future__ import annotations

import contextlib
import functools
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING

from .....llm.message_roles import DEVELOPER
from .....llm.models import ChatMessage
from .....utils.reasoning_artifacts import invalidate_reasoning_artifacts
from ...components.tool_call_contract import blocked_answer
from ...components.tool_execution import tool_message_never_ran
from .state import LoopState, StepEnd, StepState

if TYPE_CHECKING:
    from ...server import Agent

logger = logging.getLogger(__name__)


class ToolStepMixin:
    """A step's tool calls (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``_tool_execution_manager`` and ``_session_tracker``, and
    on the other mixins for the tool user (access.py), the sub-agents' profile and the error check
    (llm_selection.py), the live state (live_state.py) and the saves (persistence.py).
    """

    async def _tool_step(self: Agent, run: LoopState, st: StepState):
        """Phase: an answer with tool calls. Ends the step: on to the next one, which reads the
        results, or -- after the final call -- the end of the run."""
        run.consecutive_no_tool_calls = 0

        async with contextlib.aclosing(self._police_tool_loop(run, st)) as events:
            async for event in events:
                yield event
        if st.ended():
            return

        # Signal tool execution start
        if st.tool_calls:
            await run.status_worker.progress(f"Executing Tools ({len(st.tool_calls)} total)", meta={"step": st.step + 1})

        self._set_live_messages(run.session_id, run.messages.copy())

        async with contextlib.aclosing(self._run_tool_calls(run, st)) as events:
            async for event in events:
                yield event

        # What the status queries were answered: a repeat of one counts towards a loop only with the same answer.
        run.loop_detector.record_results(st.tool_messages,
                                         functools.partial(self._status_query_ignores, run.tool_name_mapping))

        # Not before: a status query's record would take its refusal for the query's new answer.
        for position, answer in st.dropped_calls.items():
            st.tool_messages.insert(position, answer)

        await self._count_all_error_step(run, st)

        self._merge_tool_results(run, st)

        self._set_live_messages(run.session_id, run.messages.copy())

        # At the turn boundary, not after each tool: no orphaned tool call on disk. To disk: no SSE client
        # need be connected.
        await self._persist_conversation(
            run.session_id, run.messages, to_disk=True,
            note=f"after completing turn (step {st.step})")

        for status_event in run.pending_status_events():
            yield status_event

        if st.final_call and st.tool_calls:
            async with contextlib.aclosing(self._end_after_final_tools(run, st)) as events:
                async for event in events:
                    yield event
            return

        st.end = StepEnd.NEXT_STEP

    def _status_query_ignores(self: Agent, tool_name_mapping: dict, called: str):
        """The answer keys to leave out when the tool the model called by *called* declared itself a status query
        (schema_mixin), None for any other tool. The mapping names the tool's server (tool_schema_builder), the
        server's declaration the tool."""
        try:
            from .....tools.schema_mixin import server_declaration
            server, _ = self._resolve_flat_tool_name(tool_name_mapping.get(called) or called)
            declared = server_declaration(server, "status_query_tools")
            return declared.get(called) if isinstance(declared, dict) else None
        except Exception:  # a server whose schema fails to load is no status query; the step goes on
            logger.debug("status_query lookup failed for %s", called, exc_info=True)
            return None

    async def _police_tool_loop(self: Agent, run: LoopState, st: StepState):
        """Check the calls for repeated patterns that say the agent is stuck: an intervention note, an
        escalation window, and calls that are answered instead of run. Ends the step when the final call
        is left with nothing but its text."""
        assistant_msg = st.assistant_msg
        assert assistant_msg is not None
        # Check for repeated tool call patterns that indicate the agent is stuck
        loop_result = run.loop_detector.record_batch_and_check(st.tool_calls, st.step)

        st.pending_intervention_msg = None

        if loop_result.is_loop:
            logger.warning(
                f"[{self.name}] Tool loop detected at step {st.step}: "
                f"type={loop_result.loop_type}, tool={loop_result.tool_name}, "
                f"count={loop_result.repetition_count}"
            )

            st.pending_intervention_msg = ChatMessage(
                role=DEVELOPER,
                content=loop_result.intervention,
                timestamp=datetime.now(timezone.utc),
                injected_by="agent.loop_intervention",
            )

            await run.status_worker.progress(
                f"Loop detected: {loop_result.tool_name} ({loop_result.repetition_count}x)",
                meta={"step": st.step + 1, "loop_type": loop_result.loop_type}
            )

            await self._open_escalation(run, st, f"tool-call loop ({loop_result.tool_name})")

        if loop_result.dropped:
            logger.warning(f"[{self.name}] {len(loop_result.dropped)} of {len(st.tool_calls)} tool calls of step "
                           f"{st.step} not run: identical calls")
            for position, reason in loop_result.dropped.items():
                call = st.tool_calls[position]
                name = (call.get("function") or {}).get("name") or "unknown"
                st.dropped_calls[position], event = blocked_answer(
                    call, run.tool_name_mapping.get(name, name), name, reason)
                yield event
            st.tool_calls = [call for position, call in enumerate(st.tool_calls) if position not in st.dropped_calls]
            if st.final_call and not st.tool_calls and (st.content or "").strip():
                # Nothing runs and no step follows: what is left of the message is a text answer.
                assistant_msg.tool_calls = None
                invalidate_reasoning_artifacts(run.messages, start=run.messages.index(assistant_msg))
                async with contextlib.aclosing(self._deliver_text_answer(run, st, log_unavailable=False)) as events:
                    async for event in events:
                        yield event

    async def _open_escalation(self: Agent, run: LoopState, st: StepState, reason: str) -> None:
        """A sign that the run is stuck: its next few steps run on the advanced model, budget permitting. Not after
        the final call: no step follows it."""
        opened = None if st.final_call else run.escalator.trigger(reason)
        if not opened:
            return
        logger.warning("[%s] auto-escalating to advanced model at step %d: %s (budget used %d/%d)",
                       self.name, st.step + 1, opened, run.escalator.calls_used, run.escalator.max_calls)
        await run.status_worker.progress(f"auto-escalating to advanced model ({opened})", meta={"step": st.step + 1})

    async def _run_tool_calls(self: Agent, run: LoopState, st: StepState):
        """Run the step's tool calls, their events streamed as they come; the tool messages
        land on the step."""
        st.tool_messages = []
        if not st.tool_calls:
            return

        user_id = self.tool_user(run.request_id, run.session_id)

        # The run's own forwarder as an argument, not on the shared manager: a parent and its sub-agent can run on
        # the same agent instance.

        context = run.context
        async with contextlib.aclosing(self._tool_execution_manager.execute_tools_streaming(
                tool_calls=st.tool_calls,
                tool_name_mapping=run.tool_name_mapping,
                step=st.step,
                request_id=run.request_id,
                session_id=run.session_id,
                user_id=user_id,
                status_forwarder=context.status_forwarder,
                assistant_message=st.assistant_msg,
                # What this run was switched to, for the sub-agents its
                # tools start (agent_config.inherit_parent_llm).
                llm_profile=self._profile_to_hand_down(run.llm_override),
                intercept=(functools.partial(context.deferred_tools.intercept,
                                             tools_schema=run.tools_schema)
                           if context.deferred_tools is not None else None),
            )) as items:
            async for item in items:
                if item.get("type") == "status":
                    yield item["event"]
                elif item.get("type") == "tool_events":
                    for event in item["events"]:
                        yield event
                elif item.get("type") == "complete":
                    st.tool_messages = item["messages"]

    async def _count_all_error_step(self: Agent, run: LoopState, st: StepState) -> None:
        """The stuck signal of failing tools: N steps in a row whose calls all failed open an
        escalation window."""
        # Catches the near-loops the exact-match detector misses (the same
        # tool retried with slightly varied wrong args). Only calls that ran count: one a
        # hook blocked (a policy, a person saying no) or a deferred tool called before
        # it was loaded is no sign that a stronger model is needed -- a step of nothing but
        # such calls neither grows the streak nor breaks it.
        tool_messages = st.tool_messages
        ran_messages = [m for m in tool_messages if not tool_message_never_ran(m)]
        if tool_messages and not ran_messages:
            run.prev_step_all_errored = True
        elif ran_messages and all(self._tool_message_is_error(m) for m in ran_messages):
            run.consecutive_tool_error_steps += 1
            run.prev_step_all_errored = True  # keep the streak alive next step
            if run.consecutive_tool_error_steps >= run.escalate_error_streak:
                await self._open_escalation(run, st, f"{run.consecutive_tool_error_steps} all-error tool steps")
        # Any other tool step leaves the flag False, and _begin_step resets the streak.

    def _merge_tool_results(self: Agent, run: LoopState, st: StepState) -> None:
        """The tool results join the history -- or the history a tool replaced, rebuilt around
        them -- followed by the loop intervention, if any."""
        self._take_staged_history(run)
        run.messages.extend(st.tool_messages)
        if st.pending_intervention_msg is not None and not st.final_call:
            run.messages.append(st.pending_intervention_msg)

    async def _end_after_final_tools(self: Agent, run: LoopState, st: StepState):
        """The final call's tools ran: the run ends -- cancelled, or with the error that no step
        read their results."""
        # A step's cancel is reported at the top of the next one; after the final call there is none.
        if self._is_cancelled(run.request_id):
            async with contextlib.aclosing(self._cancelled_events(run, st.step)) as events:
                async for event in events:
                    yield event
            st.end = StepEnd.RUN
            return
        # Tools on the final call run once: an agent that delivers through a tool would otherwise lose the
        # delivery its whole run was for. No call follows to read the results, and the run says so.
        ran = ", ".join(
            f"{m.name} ({'error' if self._tool_message_is_error(m) else 'ok'})"
            for m in st.tool_messages if not tool_message_never_ran(m)) or "none"
        logger.warning(
            f"[{self.name}] Agent returned tool calls after max_steps limit and they "
            f"ran without a further LLM call: {ran}. Increase max_steps or simplify the task."
        )
        # No final event: callers that read only that take it as success, whatever the tools
        # returned. The results stay in the session.
        error_msg = (f"Agent incomplete: max steps ({run.max_steps}) reached; "
                     f"the final call ran tool calls ({ran}) that no step followed.")
        yield {"type": "error", "message": error_msg}
        st.end = StepEnd.RUN
