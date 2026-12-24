"""Phase 1 and Phase 3 of a run: building its conversation, and ending it.

_initialize_request_and_conversation sets up what the step loop works on (ConversationContext);
_finalize_request takes it down in the order that keeps the session whole. Phase 2, the step loop, is
llm_loop/; run.py drives the three.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Dict, Iterator, List, Optional

from ....core.cancellation import get_cancellation_manager, CancellationToken
from ....core.request_context import current_run_agent, current_run_session, current_run_user
from ....core.session_presence import stop_noted
from ....utils.json_utils import history_safe_tool_calls
from ....llm.models import ChatMessage, LLMClient
from ....tools.status import (
    StatusScope,
    current_request_id
)
from ..components.status_forwarding import StatusEventForwarder
from ..deferred_tools import DeferredTools

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


@dataclass
class ConversationContext:
    """What Phase 1 hands to the step loop and to the finalize."""
    messages: List[ChatMessage]
    available_tools: List[str]
    tools_schema: List[Dict[str, Any]]
    tool_name_mapping: Dict[str, str]
    max_steps: int
    main_token: CancellationToken
    status_forwarder: 'StatusEventForwarder'
    session_id: Optional[str] = None
    # Schemas held back until the model loads them (tools.deferred): loading appends to tools_schema in place. None
    # when the agent defers nothing.
    deferred_tools: Optional[DeferredTools] = None


@contextlib.contextmanager
def _save_goes_on(session_id: Optional[str], doing: str) -> Iterator[None]:
    """An error in a step before a run's last save is logged: it costs what the step does, not the conversation."""
    try:
        yield
    except Exception as e:
        logger.warning("Session %s: %s failed before the last save: %s", session_id, doing, e, exc_info=True)


class RunPhasesMixin:
    """Phase 1 and Phase 3 of a run (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``llm``, ``agent_config``, ``_session_tracker``,
    ``_session_service``, ``_request_manager``, ``_hook_manager``, ``_tool_integration_manager`` and
    ``_step_llms``.
    """

    async def _initialize_request_and_conversation(
        self: Agent,
        opening: ChatMessage,
        request_id: str,
        session_id: str,
        status_forwarder: StatusEventForwarder,
        llm_override: Optional[LLMClient] = None,
    ) -> ConversationContext:
        """Phase 1: the cancellation token, the run's context variables, the tools and their schemas, the rendered
        system prompt, the session's history and, behind it, *opening*.

        Raises RuntimeError when the agent has no LLM.
        """
        active_llm = llm_override if llm_override is not None else self.llm

        cancellation_manager = get_cancellation_manager()
        main_token = cancellation_manager.create_token(request_id, session_id=session_id)
        logger.debug("Created main cancellation token for request %s", request_id)
        if stop_noted(request_id):   # stopped before there was a token to cancel
            cancellation_manager.cancel_request(request_id)

        # The run's context (tools/status.py, core/request_context.py): run_events, the one caller, puts back what was
        # there, whatever way the run ends. The request id: a publish_status() without one takes it.
        current_request_id.set(request_id)
        # Whose run this is, for calls in it that reach the hooks without an agent (llm/hook_notify.py), also once
        # the request that started a background sub-agent has let go of its tree.
        metadata = self._session_tracker.get_session_metadata(session_id) if self._session_tracker else None
        run_user = metadata.get("user_id") if isinstance(metadata, dict) else None
        if run_user:
            current_run_user.set(run_user)
        # Whose session: a model call that runs as a run of its own (llm_coding_cli) gives it to its tools.
        if session_id:
            current_run_session.set(session_id)
            current_run_agent.set(self)

        if active_llm is None:
            raise RuntimeError("No LLM available; agent requires an LLM to run")

        await self._tool_integration_manager.setup_tool_integration()
        await self._tool_integration_manager.connect_on_demand_servers()

        # Before the first render: `tools` in the prompt is the expanded list, as in every later render. The
        # session start hooks see this one.
        tools_schema, tool_name_mapping, usable_tools, deferred_tools = await self._schemas_for_a_run()

        max_steps = self._max_steps()

        # Step 0: before the loop starts.
        system_msg, tools_msg = self._render_prompts(usable_tools, max_steps, current_step=0, session_id=session_id)

        session_msgs = self._session_tracker.get_session_messages(session_id)

        messages = [ChatMessage(role="system", content=system_msg)]
        if tools_msg:
            messages.append(ChatMessage(role="system", content=tools_msg))

        # After the system message, so that hooks can add blocks behind it. A session starts once: one taken back to no
        # messages (/undo) is not new again.
        if self._session_tracker.start_session(session_id):
            modified_messages = await self._hook_manager.execute_session_start_hooks(
                session_id, request_id, messages=messages
            )
            if modified_messages is not None:
                messages = modified_messages
                logger.debug(f"Session start hooks modified messages: {len(messages)} total messages")

        if session_msgs:
            # Persisted messages may be dicts, and may predate history_safe_tool_calls: invalid arguments JSON would
            # make every resume of the session fail.
            for msg in session_msgs:
                if isinstance(msg, dict):
                    if msg.get("tool_calls"):
                        msg = {**msg, "tool_calls":
                               history_safe_tool_calls(msg["tool_calls"])}
                    messages.append(ChatMessage(**msg))
                else:
                    if getattr(msg, "tool_calls", None):
                        msg.tool_calls = history_safe_tool_calls(msg.tool_calls)
                    messages.append(msg)

        messages.append(opening)

        messages = await self._session_tracker.drain_appended_messages(request_id, messages)

        self._set_live_messages(session_id, messages.copy())

        if deferred_tools is not None:
            deferred_tools.restore(messages, tools_schema)

        # For the token estimates of hooks. The list the run sends: a tool loaded later is counted too.
        self._set_live_tools_schema(session_id, tools_schema,
                                    held_back=deferred_tools.schemas() if deferred_tools is not None else None)

        return ConversationContext(
            messages=messages,
            available_tools=usable_tools,  # what the prompt's `tools` lists: tool names and server names
            tools_schema=tools_schema,
            tool_name_mapping=tool_name_mapping,
            max_steps=max_steps,
            main_token=main_token,
            status_forwarder=status_forwarder,
            session_id=session_id,
            deferred_tools=deferred_tools,
        )

    async def _finalize_request(
        self: Agent,
        request_id: str,
        session_id: str,
        status_coordinator: StatusScope,
        status_worker: StatusScope,
        context: Optional[ConversationContext],
        opening: ChatMessage,
        results: Dict[str, Any],
        step: int,
        checkpoint_loop: Optional[asyncio.Task] = None,
    ) -> None:
        """Phase 3: the end of a run, in the order that keeps the session whole.

        The checkpoint loop is stopped, late messages are taken in, the request is unregistered, the conversation
        saved and the session's lock let go of (_settle_and_save); then the session end hooks run, and the last
        status lines go out.

        *context* is None when the setup failed. *checkpoint_loop* is the one this run started, None for none.
        """
        # Before anything awaits: a cancel there would leave the finished run's model registered for the session's
        # next /compact.
        self._step_llms.pop(session_id, None)

        sid = self._session_tracker.get_session_for_request(request_id)

        # Before the save: the loop loads, changes and writes the session on its own, and an overlapping checkpoint
        # would write its older state over the final one. Only the loop this run started: one nested in another on the
        # same session must leave that one's. Before anything else awaits: stop_checkpoint_loop cancels it ahead of
        # its own first await, so a cancel that lands later cannot leave it running.
        if checkpoint_loop is not None and self._session_service:
            try:
                await self._session_service.stop_checkpoint_loop(sid or session_id, started=checkpoint_loop)
            except Exception as e:
                logger.debug(f"Failed to stop checkpoint loop for {session_id} before final save: {e}")

        messages, persisted = await self._settle_and_save(request_id, session_id, sid, context, opening, results)

        # After the save, and told whether it happened: a hook that counts what the request carried as delivered
        # would else lose it with a save that fails. And how the run ended: hooks do not see its events.
        try:
            await self._hook_manager.execute_session_end_hooks(
                session_id, request_id, messages=messages, persisted=persisted,
                cancelled=results["cancelled"], errors=list(results.get("errors") or []),
                completed="summary" in results,
            )
        except Exception as e:
            logger.warning(f"Session end hooks failed: {e}", exc_info=True)

        # The tool integration stays up: it is the process's, not the run's, and ends at the process entry point
        # (shutdown_tools).

        await self._report_end(status_coordinator, status_worker, results, step)

    async def _settle_and_save(
        self: Agent, request_id: str, session_id: str, sid: Optional[str], context: Optional[ConversationContext],
        opening: ChatMessage, results: Dict[str, Any],
    ) -> tuple[Optional[List[ChatMessage]], bool]:
        """Take in late messages, unregister the request, save, and let go of the session's lock whatever happened.

        Returns (the conversation as it is saved, whether it reached the disk). *sid*: the session the request is
        registered for, None for none. Notes in *results* whether the run was cancelled."""
        persisted = False
        # Also what the session end hooks read.
        messages: Optional[List[ChatMessage]] = context.messages if context is not None else None
        try:
            with _save_goes_on(sid, "reading the history"):
                # The history a tool put in the run's place if its step was not over; where the setup failed, what the
                # session holds and the question of this run.
                staged = self._session_tracker.get_compacted_messages(sid) if sid else None
                if staged is not None:
                    logger.debug("Session %s: a tool replaced the history, %d messages are saved", sid, len(staged))
                    messages = list(staged)
                elif context is None and sid:
                    messages = [*self._session_tracker.get_session_messages(sid), opening]

            # Messages that came during the very last LLM call: saved with this run, answered by the next one on the
            # session.
            if messages is not None:
                with _save_goes_on(sid, "taking in late messages"):
                    messages = await self._take_in_late_messages(request_id, session_id, messages)

            # Before the token goes: the session end hooks are told whether the run was cancelled. A crashed run has
            # noted it already, for it cancels its token itself.
            if "cancelled" not in results:
                results["cancelled"] = self._is_cancelled(request_id)
            get_cancellation_manager().unregister_request(request_id)
            self._request_manager.unregister_active_request(request_id)
            logger.debug("Cleaned up request tracking for %s", request_id)

            # Under the session lock: a request that got it before this save would read the session without the run's
            # last exchange, and save over it.
            if sid and messages is not None:
                if context is not None:
                    with _save_goes_on(sid, "adding the status lines"):
                        # each step's on the message that is saved for it (ChatMessage.status_lines)
                        context.status_forwarder.stamp(messages)
                with _save_goes_on(sid, "clearing the replaced history"):
                    self._session_tracker.clear_compacted_messages(sid)
                # To disk as well: no SSE client need be connected (a browser gone during a background job).
                persisted = await self._persist_conversation(sid, messages, to_disk=True, note="at end of request")

                # The request -> session mapping stays: an append right after the end still finds the session.
        finally:
            # After the save, so that a free lock means the file is whole; in a finally, or a save cut short would leave
            # the session owned by a run that is gone, refusing every later request.
            if sid:
                await self._session_tracker.release_session_lock(sid, request_id)
                logger.debug("Released session lock for %s (request %s)", sid, request_id)
        return messages, persisted

    @staticmethod
    async def _report_end(status_coordinator: StatusScope, status_worker: StatusScope,
                          results: Dict[str, Any], step: int) -> None:
        """The last status line of both scopes: how the run ended, after how many steps, on which models."""
        if results.get('errors'):
            final_msg = "completed with errors"
        elif "summary" in results:
            final_msg = "completed"
        else:
            # Left by whoever read it, or cut off: neither an answer nor an error.
            final_msg = "cancelled" if results["cancelled"] else "stopped"
        step_display = step if step > 0 else 1  # Ensure at least 1 step shown
        # The models that answered, in order: the configured one may not be among them.
        models = results.get("models") or []
        worker_msg = f"{final_msg} ({', '.join(models)})" if models else final_msg

        if results.get('errors'):
            await status_worker.error(worker_msg, meta={"summary": results.get('summary')})
            await status_coordinator.error(f"{final_msg} ({step_display} steps)", meta={"summary": results.get('summary')})
        else:
            await status_worker.end(worker_msg, meta={"summary": results.get('summary')})
            await status_coordinator.end(f"{final_msg} ({step_display} steps)", meta={"summary": results.get('summary')})
