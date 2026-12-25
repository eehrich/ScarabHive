"""The tool calls of one step of the model, phase after phase (ToolExecutionManager.execute_tools_streaming).

Running a single call on its server is ToolInvoker's (tool_invocation.py). The rules every tool call follows --
runtime params, error and never-ran results, multimodal items -- are in tool_call_contract.py and re-exported here
for the modules that import them from this one. The whole: docs/tool_execution.md.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import aclosing
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Any, Optional, TYPE_CHECKING, AsyncGenerator, Callable, Tuple

if TYPE_CHECKING:
    from ..server import Agent
    from ....tools.base import ToolServerRegistry
    from .hook_integration import HookIntegrationManager
    from .status_forwarding import StatusEventForwarder

from ....core import turn_runs
from ....core.cancellation import get_cancellation_manager, cancellable_operation
from ....core.request_context import current_tool_bindings, current_tool_scope
from ....hooks.plugin_hook import HookType
from ....llm.caller_llm import context_for_tool
from ....llm.models import ChatMessage
from ....llm.text_sanitizer import sanitize_for_llm
from ....utils.json_utils import parse_tool_arguments
from ....utils.params import typed_params
from . import tool_bindings, tool_scope
from .tool_call_contract import (
    ToolDispatchError,
    blocked_answer,
    call_id_or,
    declared_parameters,
    drop_runtime_params,
    execution_failed_message,
    inject_runtime_params,
    pop_multimodal_content,
    tool_error_message,
    tool_message_never_ran,
    tool_result_is_error,
)
from .tool_invocation import CallOutcome, ToolInvoker
from .waiting import events_while

# The agent server, plugins and tests import these from here.
__all__ = [
    "ToolExecutionManager",
    "ToolDispatchError",
    "drop_runtime_params",
    "inject_runtime_params",
    "pop_multimodal_content",
    "tool_message_never_ran",
    "tool_result_is_error",
]

logger = logging.getLogger(__name__)


def _unknown_tool_error(called: Optional[str], tool_name_mapping: Dict[str, str]) -> str:
    """The error for a call of a tool this agent does not have. A name that can only mean one tool of its list --
    an external server's own name for it (browser_navigate for playwright_browser_navigate), the dotted one, the
    name of a server with a single tool -- is answered with that tool; with two or more candidates none is named."""
    near = [name for name, target in tool_name_mapping.items()
            if called and (called == target or name.endswith(f"_{called}"))]
    hint = f"Did you mean '{near[0]}'?" if len(near) == 1 else "Please check available tools and try again."
    return f"Unknown tool: '{called}'. The tool does not exist. {hint}"


@dataclass
class _StepCalls:
    """The model's tool calls of one step and what has become of each so far:
    what execute_tools_streaming hands from phase to phase. One per call of
    it, never manager state -- concurrent requests share the manager."""

    step: int
    request_id: str | None
    session_id: str | None
    user_id: str | None
    status_forwarder: Optional[StatusEventForwarder]
    # (tc, tool_name, openai_tool_name, params) of the calls that passed the checks
    valid_tool_executions: List[Tuple[Dict, str, str, Dict[str, Any]]] = field(default_factory=list)
    positions: List[int] = field(default_factory=list)  # valid call index -> position among tool_calls
    # (position among the model's calls, message), the rejected calls as well: sorted into the order of the calls
    # before they join the history, because Gemini refuses answers in another order (MALFORMED_FUNCTION_CALL).
    indexed_results: List[Tuple[int, ChatMessage]] = field(default_factory=list)
    events_to_yield: List[Dict] = field(default_factory=list)
    tool_messages: List[ChatMessage] = field(default_factory=list)  # the answers, in call order
    # Whether hooks run for this step, and the run's cancellation token they get.
    run_pre_hooks: bool = False
    run_post_hooks: bool = False
    hook_token: Any = None
    hooked_calls: Dict[int, Dict[str, Any]] = field(default_factory=dict)  # position -> the call as the hooks see it
    # position -> when the call itself started / ended (time.time()): the post hooks run once every call of the step
    # is done, so each call's span is handed to them. A call without a start never ran and reaches none.
    call_started: Dict[int, float] = field(default_factory=dict)
    call_finished: Dict[int, float] = field(default_factory=dict)
    blocked: set[int] = field(default_factory=set)  # valid call indices
    task_tool_info: Dict[asyncio.Task, tuple] = field(default_factory=dict)  # task -> (tc, tool_name, openai_tool_name)
    task_indices: Dict[asyncio.Task, int] = field(default_factory=dict)  # task -> position among the model's calls


class ToolExecutionManager:
    """Runs the model's tool calls. One per agent, shared by its concurrent requests: what belongs to a request (its
    session, user, forwarder) goes through the calls and is never kept on the instance."""

    def __init__(self, registry: ToolServerRegistry, agent: Optional[Agent] = None,
                 hook_manager: Optional[HookIntegrationManager] = None):
        self.registry = registry  # the invoker's last fallback
        self._agent = agent
        self._hook_manager = hook_manager  # without one no pre_tool_call / post_tool_call hook is asked
        self._invoker = ToolInvoker(registry, agent)

    async def _invoke_tool(self, tool_name: str, params: Dict[str, Any]):
        """The bare call behind Agent.call_tool (ToolInvoker.invoke_tool)."""
        return await self._invoker.invoke_tool(tool_name, params)

    async def execute_tools_streaming(
        self,
        tool_calls: List[Dict],
        tool_name_mapping: Dict[str, str],
        step: int,
        request_id: str | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
        status_forwarder: Optional[StatusEventForwarder] = None,
        assistant_message: Optional[ChatMessage] = None,
        llm_profile: Optional[str] = None,
        intercept: Optional[Callable[[Optional[str], Any, int], Optional[Dict[str, Any]]]] = None,
    ) -> AsyncGenerator[Dict[str, Any], None]:
        """Run the calls of one step in parallel and stream the status events of the tools and the sub-agents below
        them while they run.

        Args:
            tool_name_mapping: What the model was offered: the name in its tool list -> its server (an
                             external tool: ``<server>.<tool>``). A call of any other name does not run.
            session_id, user_id: Injected into the tools' params (inject_runtime_params)
            status_forwarder: This request's own
            assistant_message: The message whose tool calls these are: it is stamped with the
                             id each tool runs under (ChatMessage.tool_request_ids)
            llm_profile: The profile the run was switched to, None when it runs its own
                             configuration. Each tool call runs in a context holding it, so a
                             sub-agent the tool starts can follow it (llm/caller_llm.py).
            intercept: Answers a call itself instead of a tool server (name, arguments, step) ->
                             result, or None to leave the call alone: the run's deferred tools
                             (deferred_tools.py). An answered call reaches no hook. A call
                             with broken JSON is shown with arguments None: it keeps its
                             parse error, and an unloaded deferred tool is loaded for it.

        Yields:
            Dict with either:
            - {"type": "status", "event": {...}} - Status event to forward
            - {"type": "tool_events", "events": [...]} - Tool execution events
            - {"type": "complete", "messages": [...]} - The tool messages, in call order

        The phases, in this order: _check_calls, _settle_calls_in_call_order
        (before any call starts), _start_calls, _stream_until_done,
        _answer_in_call_order (the post hooks, once all calls are done), then
        the last status events and the messages.
        """
        calls = _StepCalls(step, request_id, session_id, user_id, status_forwarder)

        self._check_calls(calls, tool_calls, tool_name_mapping, intercept)

        # Only for an agent some hook of the type would run for: without one no context is built and nothing copied.
        hooks = self._hook_manager
        calls.run_pre_hooks = (bool(calls.valid_tool_executions) and hooks is not None
                               and hooks.wants_hooks(HookType.PRE_TOOL_CALL))
        calls.run_post_hooks = (bool(calls.valid_tool_executions) and hooks is not None
                                and hooks.wants_hooks(HookType.POST_TOOL_CALL))
        calls.hook_token = (get_cancellation_manager().get_token(request_id)
                            if request_id and (calls.run_pre_hooks or calls.run_post_hooks) else None)
        async with aclosing(self._settle_calls_in_call_order(calls)) as phase:
            async for item in phase:
                yield item

        if calls.valid_tool_executions:
            # the step the turn is on, where its turn is told as a run
            turn_runs.tool_step(calls.session_id, [(server, tool, params) for _call, server, tool, params
                                                   in calls.valid_tool_executions])
            tasks = await self._start_calls(calls, assistant_message, llm_profile)
            async with aclosing(self._stream_until_done(calls, tasks)) as phase:
                async for item in phase:
                    yield item

        async with aclosing(self._answer_in_call_order(calls)) as phase:
            async for item in phase:
                yield item

        # What the calls reported since the last poll: their .end() lines among it
        if calls.valid_tool_executions and status_forwarder:
            for status_event in status_forwarder.get_pending_events():
                yield {"type": "status", "event": status_event}

        if calls.events_to_yield:
            yield {"type": "tool_events", "events": calls.events_to_yield}

        yield {"type": "complete", "messages": calls.tool_messages}

    def _check_calls(
        self,
        calls: _StepCalls,
        tool_calls: List[Dict],
        tool_name_mapping: Dict[str, str],
        intercept: Optional[Callable[[Optional[str], Any, int], Optional[Dict[str, Any]]]],
    ) -> None:
        """Parse each call's arguments and answer at once, in call order, the
        calls that do not run: malformed arguments, a call ``intercept``
        answers, an unknown tool, one outside the run's tool scope. The others
        go on to the hooks and the tool servers (calls.valid_tool_executions),
        their arguments in the types their tool declares."""
        step = calls.step
        request_id = calls.request_id
        schemas = self._agent.get_run_tool_schemas(calls.session_id) if self._agent is not None else []

        for pos, tc in enumerate(tool_calls):
            func = tc.get("function", {})
            openai_tool_name = func.get("name")
            raw_args = func.get("arguments")

            tool_name = tool_name_mapping.get(openai_tool_name, openai_tool_name)

            # Read the way history stores them (utils.json_utils.parse_tool_arguments). Malformed arguments are
            # rejected, not repaired, and the model sends the call again.
            params: Dict[str, Any] = {}
            parse_problem = ""
            if isinstance(raw_args, (str, dict)):
                parsed, parse_problem = parse_tool_arguments(raw_args)
                if parsed is None:
                    logger.warning(
                        "Rejected tool call %s: %s (length %d)",
                        tool_name, parse_problem, len(raw_args),
                    )
                else:
                    params = parsed
            json_parse_failed = bool(parse_problem)

            # SECURITY: they say who calls. A forged _session_id would let the model act as another agent, a forged
            # request_id would put the call out of reach of a cancel and its status under the model's value.
            if not json_parse_failed and isinstance(params, dict):
                params, forged = drop_runtime_params(params, tool_name)
                if forged:
                    logger.warning(
                        "Dropping model-supplied runtime param(s) %s from tool call %s",
                        forged, tool_name,
                    )

            if json_parse_failed:
                if intercept is not None:
                    intercept(openai_tool_name, None, step)  # loads an unloaded deferred tool, in call order
                call_id = call_id_or(tc, "parse-error")
                error_content = json.dumps({
                    "error": (
                        f"Invalid tool arguments for '{tool_name}': {parse_problem}. "
                        "The call was NOT executed. Send it again with the arguments "
                        "as one valid JSON object. Common causes: an unescaped double "
                        "quote inside a string value, or output cut off before the "
                        "JSON ended."
                    ),
                    "type": "JSONParseError",
                })
                calls.events_to_yield.append({
                    "type": "tool_error",
                    "tool": tool_name,
                    "error": f"Invalid JSON arguments for {tool_name}",
                })
                calls.indexed_results.append(
                    (pos, tool_error_message(call_id, openai_tool_name or "unknown", error_content)))
                continue

            answer = intercept(openai_tool_name, params, step) if intercept is not None else None
            if answer is not None:
                calls.indexed_results.append((pos, ChatMessage(
                    role="tool",
                    tool_call_id=call_id_or(tc, f"{openai_tool_name}-call"),
                    name=sanitize_for_llm(openai_tool_name),
                    content=json.dumps(answer, ensure_ascii=False),
                    timestamp=datetime.now(timezone.utc),
                )))
                calls.events_to_yield.extend([
                    {"type": "tool_call", "step": step + 1, "server": tool_name, "action": openai_tool_name,
                     "params": params, "request_id": request_id},
                    {"type": "tool_result", "step": step + 1, "server": tool_name, "action": openai_tool_name,
                     "result": answer, "request_id": request_id},
                ])
                continue

            # The mapping's keys are the names the model was offered, after allowed and blocked. A server's own
            # name is not among them: it reaches the server all the same, past the patterns written for its tools.
            if openai_tool_name not in tool_name_mapping:
                logger.warning("Unknown tool requested: %s", openai_tool_name)
                # tool_error, not error: the web UI ends the run on an error event
                calls.events_to_yield.append({"type": "tool_error", "tool": openai_tool_name,
                                              "error": f"Unknown tool: {openai_tool_name}"})
                call_id = call_id_or(tc, "error-call")
                error_content = json.dumps({
                    "error": _unknown_tool_error(openai_tool_name, tool_name_mapping),
                    "type": "ToolNotFoundError"
                })
                calls.indexed_results.append(
                    (pos, tool_error_message(call_id, openai_tool_name or "unknown", error_content)))
                continue

            # Before the hooks: nobody is asked about a call that cannot run.
            refusal = tool_scope.refusal(current_tool_scope.get(), openai_tool_name, tool_name)
            if refusal is not None:
                self._block(calls, pos, tc, tool_name, openai_tool_name, refusal)
                continue

            # Before the hooks as well: a guard must read the value the tool gets.
            params = typed_params(params, declared_parameters(schemas, openai_tool_name))
            calls.valid_tool_executions.append((tc, tool_name, openai_tool_name, params))
            calls.positions.append(pos)

    @staticmethod
    def _block(calls: _StepCalls, pos: int, tc: Dict, tool_name: str, openai_tool_name: str, reason: str) -> None:
        """Answer the call at *pos* with why it does not run."""
        logger.info("Tool call %s does not run: %s", openai_tool_name, reason)
        message, event = blocked_answer(tc, tool_name, openai_tool_name, reason)
        calls.indexed_results.append((pos, message))
        calls.events_to_yield.append(event)

    async def _settle_calls_in_call_order(self, calls: _StepCalls) -> AsyncGenerator[Dict[str, Any], None]:
        """Settle what each call runs with, or that it does not run: the
        pre_tool_call hooks are asked first, when there are any, then the
        call is held to the run's tool bindings -- after the hooks, so none
        can ask for another value. A call either stops is answered here and
        does not start. calls.hooked_calls gets each call as the hooks see it,
        without the bound values."""
        for i, (tc, tool_name, openai_tool_name, params) in enumerate(calls.valid_tool_executions):
            pos = calls.positions[i]
            call = {"id": tc.get("id"), "name": openai_tool_name, "server": tool_name,
                    "arguments": params, "source": "model"}
            calls.hooked_calls[pos] = call
            # A cancelled run asks nobody: the call is answered as cancelled without having started.
            if calls.hook_token is not None and calls.hook_token.is_cancelled:
                continue
            if calls.run_pre_hooks:
                # One call after the other, before any of them starts: a hook that asks a person asks one question at
                # a time, and blocking one call leaves the calls around it as they are.
                outcome: List[Any] = []
                async with aclosing(self._forwarding_status(
                        self._run_pre_tool_hooks(call, calls.step, calls.request_id, calls.session_id,
                                                 calls.hook_token),
                        calls.status_forwarder, outcome)) as forwarded:
                    async for item in forwarded:
                        yield item
                arguments, block = outcome[0]
                # Cancelled while its hooks were asked: the call is answered as cancelled, not as blocked. A hook that
                # stopped waiting on the cancel (and failed, under on_error: block) checked nothing.
                if calls.hook_token is not None and calls.hook_token.is_cancelled:
                    continue
                if block is not None:
                    calls.blocked.add(i)
                    self._block(calls, pos, tc, tool_name, openai_tool_name, block)
                    continue
                params = arguments
                calls.hooked_calls[pos] = {**call, "arguments": params}
            params, refusal = await self._held_to_bindings(tool_name, openai_tool_name, params, calls.session_id)
            if refusal is not None:
                calls.blocked.add(i)
                self._block(calls, pos, tc, tool_name, openai_tool_name, refusal)
                continue
            calls.valid_tool_executions[i] = (tc, tool_name, openai_tool_name, params)

    async def _held_to_bindings(self, tool_name: str, openai_tool_name: str, params: Dict[str, Any],
                                session_id: str | None) -> Tuple[Dict[str, Any], Optional[str]]:
        """The call's params with the run's bound values in, or why it may not run (tool_bindings.py)."""
        bindings = current_tool_bindings.get()
        if not bindings or self._agent is None:
            return params, None
        if "." in tool_name:
            values, conflict = tool_bindings.values_for(bindings, openai_tool_name, tool_name)
            if not values and conflict is None:
                return params, None
            # Its parameters come from its MCP server at run time: a bound one is not held there.
            return params, (f"{openai_tool_name} is not callable in this run: an external tool cannot be held "
                            "to the run's tool bindings")
        try:
            return await self._agent.held_to_run_bindings(openai_tool_name, tool_name, params, session_id), None
        except ToolDispatchError as exc:
            return params, str(exc)

    async def _start_calls(self, calls: _StepCalls, assistant_message: Optional[ChatMessage],
                           llm_profile: Optional[str]) -> List[asyncio.Task]:
        """Start each call that was not blocked as a task of its own, under a request id of its own; returns the
        tasks."""
        tasks = []
        request_ids: Dict[str, str] = {}  # call id -> the id its tool runs under
        for i, (tc, tool_name, openai_tool_name, params) in enumerate(calls.valid_tool_executions):
            if i in calls.blocked:
                continue
            original_request_id = calls.request_id
            tool_specific_request_id: Optional[str] = None
            if original_request_id:
                if self._agent is not None:
                    try:
                        tool_specific_request_id = await self._agent.next_internal_tool_request_id(original_request_id)
                    except Exception:
                        tool_specific_request_id = f"{original_request_id}_{i+1:03d}"
                else:
                    tool_specific_request_id = f"{original_request_id}_{i+1:03d}"
                if "." not in tool_name:  # an external server gets the model's arguments and nothing else
                    params = {**params, "request_id": tool_specific_request_id,
                              "requestId": tool_specific_request_id}

            task = asyncio.create_task(
                self._execute_single_tool(calls, i, params, tool_specific_request_id),
                # A context copy of its own: the profile set in it cannot leak into the run or a sibling call.
                context=context_for_tool(llm_profile),
            )
            # Stamped when the task ends, not when the poll gets to it: a slow consumer of the stream would lengthen
            # the call.
            task.add_done_callback(
                lambda _task, pos=calls.positions[i]: calls.call_finished.setdefault(pos, time.time()))
            tasks.append(task)
            calls.task_tool_info[task] = (tc, tool_name, openai_tool_name)
            calls.task_indices[task] = calls.positions[i]
            if tc.get("id") and tool_specific_request_id:
                request_ids[tc["id"]] = tool_specific_request_id
        if assistant_message is not None and request_ids:
            # Before any tool answers: the live list holds this same message, so a
            # viewer who joins while a call still waits finds its runs already.
            assistant_message.tool_request_ids = request_ids
        return tasks

    async def _stream_until_done(self, calls: _StepCalls,
                                 tasks: List[asyncio.Task]) -> AsyncGenerator[Dict[str, Any], None]:
        """Pass the run's status events on while the calls run, and collect each
        call's answer -- or an error or cancellation in its place -- as its task
        ends."""
        # No limit on the rounds: a tool may run for hours (a sub-agent). What ends it early is its cancellation token.
        pending = set(tasks)
        try:
            while pending:
                done, pending = await asyncio.wait(pending, timeout=0.05, return_when=asyncio.FIRST_COMPLETED)

                if calls.status_forwarder:
                    status_events = calls.status_forwarder.get_pending_events()
                    for status_event in status_events:
                        yield {"type": "status", "event": status_event}

                # Every call gets an answer, a cancelled or failed one too: the LLM APIs refuse a tool_call without one.
                for task in done:
                    original_index = calls.task_indices.get(task, 999)
                    try:
                        tool_message, events = task.result()
                        calls.indexed_results.append((original_index, tool_message))
                        calls.events_to_yield.extend(events)
                    except asyncio.CancelledError:
                        logger.debug("Tool task was cancelled")
                        if task in calls.task_tool_info:
                            tc, tool_name, openai_tool_name = calls.task_tool_info[task]
                            cancelled_msg, cancel_events = self._create_cancelled_response(
                                tc, tool_name, openai_tool_name, calls.request_id or "")
                            calls.indexed_results.append((original_index, cancelled_msg))
                            calls.events_to_yield.extend(cancel_events)
                    except Exception as e:
                        logger.exception("Error processing tool result: %s", e)
                        if task in calls.task_tool_info:
                            tc, tool_name, openai_tool_name = calls.task_tool_info[task]
                            error_msg = execution_failed_message(tc, tool_name, openai_tool_name, e)
                            calls.indexed_results.append((original_index, error_msg))
                            calls.events_to_yield.append({"type": "tool_error", "tool": tool_name, "error": str(e)})
        finally:
            # Closed or cancelled before every call ended: nobody collects the rest, and a call left running would
            # run on unowned.
            for task in pending:
                task.cancel()

    async def _answer_in_call_order(self, calls: _StepCalls) -> AsyncGenerator[Dict[str, Any], None]:
        """The answers in the order of the calls (calls.tool_messages), each
        handed to the post_tool_call hooks before it joins them."""
        calls.indexed_results.sort(key=lambda x: x[0])
        for pos, msg in calls.indexed_results:
            if calls.run_post_hooks and pos in calls.call_started:
                # Before the result joins the history: nothing already sent changes.
                async with aclosing(self._forwarding_status(
                        self._run_post_tool_hooks(calls.hooked_calls[pos], msg, calls.step, calls.request_id,
                                                  calls.session_id, calls.hook_token,
                                                  started_at=calls.call_started[pos],
                                                  finished_at=calls.call_finished.get(pos)),
                        calls.status_forwarder, [])) as forwarded:
                    async for item in forwarded:
                        yield item
            calls.tool_messages.append(msg)

    async def _execute_single_tool(self, calls: _StepCalls, i: int, params: Dict[str, Any],
                                   request_id: Optional[str]) -> CallOutcome:
        """Execute call *i* of the step with *params*, under its own *request_id*."""
        if request_id:
            return await self._execute_with_cancellation(calls, i, params, request_id)
        # A failure outside the tool (the invoker answers the tool's own) is _stream_until_done's to answer.
        calls.call_started[calls.positions[i]] = time.time()
        tc, tool_name, openai_tool_name, _ = calls.valid_tool_executions[i]
        return await self._invoker.execute_tool(tc, tool_name, openai_tool_name, params, calls.step, None,
                                                calls.session_id, calls.user_id)

    async def _execute_with_cancellation(self, calls: _StepCalls, i: int, params: Dict[str, Any],
                                         request_id: str) -> CallOutcome:
        """Run call *i* as a task under a cancellation token of its own, which the tool gets and whose time to clean
        up is the agent's ``tool_cleanup_timeout``."""
        tc, tool_name, openai_tool_name, _ = calls.valid_tool_executions[i]
        cancellation_manager = get_cancellation_manager()

        # A run cancelled during the LLM call starts no tool. Its token is under the run's id: under `request_id`,
        # the call's own (`<run>_007`), there is none.
        main_request_id = calls.request_id or request_id
        main_token = cancellation_manager.get_token(main_request_id)
        if main_token and main_token.is_cancelled:
            logger.info("Tool %s cancelled before execution (main request %s already cancelled)", tool_name, main_request_id)
            return self._create_cancelled_response(tc, tool_name, openai_tool_name, request_id, forced=main_token.is_forced)
        elif not main_token:
            logger.debug("No main token found for request %s when starting tool %s", main_request_id, tool_name)
        calls.call_started[calls.positions[i]] = time.time()

        tool_request_id = f"{request_id}_{calls.step:03d}"

        cleanup_timeout = 30.0
        if self._agent and self._agent.agent_config and self._agent.agent_config.timeouts:
            cleanup_timeout = self._agent.agent_config.timeouts.tool_cleanup_timeout

        async with cancellable_operation(tool_request_id, cleanup_timeout=cleanup_timeout) as tool_token:
            # cancelled since the check above: this token was not there yet to be cancelled with the run's
            if main_token and main_token.is_cancelled and not tool_token.is_cancelled:
                tool_token.cancel(main_token.reason)  # with the run's reason: a tool reads why (SHUTDOWN)

            params_with_token = params.copy()
            params_with_token["_cancellation_token"] = tool_token

            task = asyncio.create_task(
                self._invoker.execute_tool(tc, tool_name, openai_tool_name, params_with_token, calls.step,
                                           request_id, calls.session_id, calls.user_id)
            )

            cancellation_manager.register_task(tool_request_id, task)  # what cuts it when its cleanup time is up

            try:
                return await task
            except asyncio.CancelledError:
                logger.warning("Tool %s force-cancelled (request_id: %s)", tool_name, request_id)
                return self._create_cancelled_response(tc, tool_name, openai_tool_name, request_id, forced=True)
            except Exception as e:
                logger.exception("Tool %s execution failed (request_id: %s): %s", tool_name, request_id, e)
                message = execution_failed_message(tc, tool_name, openai_tool_name, e)
                return message, [{"type": "tool_error", "tool": tool_name, "error": str(e), "request_id": request_id}]

    def _create_cancelled_response(self, tc: Dict, tool_name: str, openai_tool_name: str,
                                 request_id: str, forced: bool = False) -> CallOutcome:
        """The answer and event of a call that was cancelled; ``forced``: cut off, it did not end by itself."""
        call_id = call_id_or(tc, "cancelled-call")
        cancel_type = "force-cancelled" if forced else "cancelled"
        cancel_content = json.dumps({
            "error": f"Tool '{tool_name}' was {cancel_type}.",
            "cancelled": True,
            "forced": forced
        })

        message = tool_error_message(call_id, openai_tool_name, cancel_content)

        event_type = "tool_force_cancelled" if forced else "tool_cancelled"
        return message, [{"type": event_type, "tool": tool_name, "request_id": request_id}]

    @staticmethod
    async def _forwarding_status(awaitable: Any, status_forwarder: Optional[StatusEventForwarder],
                                 outcome: List[Any]) -> AsyncGenerator[Dict[str, Any], None]:
        """Await ``awaitable`` while passing the run's status events on, the way
        the tool poll loop does: a hook that asks a person over the run's
        stream reaches the viewer while it waits, not once it has its answer.
        The result is appended to ``outcome``."""
        task = asyncio.ensure_future(awaitable)
        pending = status_forwarder.get_pending_events if status_forwarder else tuple
        async with aclosing(events_while(task, pending, tick=0.05)) as events:
            async for status_event in events:
                yield {"type": "status", "event": status_event}
        outcome.append(task.result())

    async def _run_pre_tool_hooks(self, call: Dict[str, Any], step: int, request_id: str | None,
                                  session_id: str | None, token: Any
                                  ) -> Tuple[Dict[str, Any], Optional[str]]:
        """(the arguments to run the call with, why it was blocked or None).

        A failure of the hook machinery itself blocks the call: it could not be
        asked, and a call a policy hook never saw must not run on that account.
        A single hook that fails is the registry's business -- it is skipped.
        """
        assert self._hook_manager is not None
        try:
            return await self._hook_manager.execute_pre_tool_hooks(
                call, step=step, request_id=request_id or "", session_id=session_id or "",
                cancellation_token=token)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if token is not None and getattr(token, "is_cancelled", False) and (task is None or not task.cancelling()):
                return call["arguments"], None
            raise
        except Exception as exc:
            logger.exception("pre_tool_call hooks failed for %s; the call does not run", call.get("name"))
            return call["arguments"], (
                f"The call to '{call.get('name')}' did not run: the checks that run before "
                f"every tool call failed ({type(exc).__name__}). Tell the user; do not retry it.")

    async def _run_post_tool_hooks(self, call: Dict[str, Any], message: ChatMessage, step: int,
                                   request_id: str | None, session_id: str | None, token: Any,
                                   started_at: Optional[float] = None,
                                   finished_at: Optional[float] = None) -> None:
        """Hand the result the model is about to read to the post_tool_call
        hooks and put what they return in its place.

        The hooks get the content decoded (every path here writes JSON) and
        what they return is encoded the way the result was.
        """
        assert self._hook_manager is not None
        content = message.content
        value: Any = content
        was_json = False
        if isinstance(content, str):
            try:
                value, was_json = json.loads(content), True
            except ValueError:
                pass
        try:
            new_value = await self._hook_manager.execute_post_tool_hooks(
                call, value, step=step, request_id=request_id or "", session_id=session_id or "",
                cancellation_token=token, started_at=started_at, finished_at=finished_at)
            if new_value == value:
                return
            if isinstance(new_value, str) and not was_json:
                content = new_value
            else:
                # Inside the try: what a hook returns may not encode (a tuple
                # key, a cycle), and the call it rewrites has already run.
                content = json.dumps(new_value, ensure_ascii=False, default=str)
        except asyncio.CancelledError:
            task = asyncio.current_task()
            if token is not None and getattr(token, "is_cancelled", False) and (task is None or not task.cancelling()):
                logger.info("post_tool_call hooks cancelled for %s; keeping tool result", call.get("name"))
                return
            raise
        except Exception:
            logger.exception("post_tool_call hooks failed for %s; the result stays as the tool returned it",
                             call.get("name"))
            return
        message.content = sanitize_for_llm(content)
