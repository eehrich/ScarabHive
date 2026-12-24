"""The framework's side of a tool call: what it owns in the arguments and how an answer reads.

Which keys of a call's arguments belong to the framework (the runtime params it injects, the request ids it sets) and
how a tool result or tool message reports an error, a call that never ran or multimodal items. The model's own loop
(tool_execution.py, tool_invocation.py), programmatic dispatch (Agent.dispatch_tool_call) and the hook integration all
follow these rules.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ....core.request_context import register_request_user
from ....llm.models import ChatMessage
from ....llm.text_sanitizer import sanitize_for_llm, sanitize_json_content
from ....tools.base import tool_error_of
from ..deferred_tools import NOT_LOADED_TYPE

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)

# The call's own id, which the framework sets for every tool of this process (ToolExecutionManager._start_calls).
FRAMEWORK_REQUEST_ID_KEYS = frozenset({"request_id", "requestId"})

#: "type" of the result the model reads for a call a pre_tool_call hook blocked.
BLOCKED_CALL_TYPE = "ToolCallBlocked"
#: Result types of calls that never ran (tool_message_never_ran).
NEVER_RAN_TYPES = (BLOCKED_CALL_TYPE, NOT_LOADED_TYPE)


class ToolDispatchError(Exception):
    """A programmatic call did not run (unknown tool, not allowed, unsupported tool type, blocked by a pre_tool_call
    hook). The message is written for a model: callers (e.g. the tool_script plugin) hand it on verbatim."""


def drop_runtime_params(params: Dict[str, Any], server: Optional[str] = None) -> Tuple[Dict[str, Any], List[str]]:
    """``params`` without the keys the framework owns, and the keys it dropped.

    Runtime params (``_session_id``, ``_agent``, ... -- see inject_runtime_params) say who calls, and
    request_id/requestId route status and cancellation. Whatever hands in arguments -- the model, a script, a
    pre_tool_call hook -- must not be able to supply them: a forged ``_session_id`` survives injection whenever the
    run has none, and the tool then acts for another agent.

    *server* as the tool name mapping gives it: for an external tool (``<server>.<tool>``) a ``request_id`` is
    the tool's own parameter -- the framework sets none there.
    """
    owned = frozenset() if "." in (server or "") else FRAMEWORK_REQUEST_ID_KEYS
    dropped = [k for k in params if str(k).startswith("_") or k in owned]
    if not dropped:
        return params, []
    return {k: v for k, v in params.items() if k not in dropped}, dropped


def tool_result_is_error(result: Any) -> bool:
    """Whether a tool result reports a failure, in any of the shapes tools use (``tool_error_of``)."""
    return tool_error_of(result) is not None


def tool_message_never_ran(message: Any) -> bool:
    """Whether a tool-result message stands for a call that never ran: one a
    pre_tool_call hook blocked, or a deferred tool called before it was loaded."""
    content = getattr(message, "content", None)
    if not isinstance(content, str) or not any(kind in content for kind in NEVER_RAN_TYPES):
        return False
    try:
        data = json.loads(content)
    except ValueError:
        return False
    return isinstance(data, dict) and data.get("type") in NEVER_RAN_TYPES


def inject_runtime_params(params: Dict[str, Any], *,
                          session_id: Optional[str] = None,
                          user_id: Optional[str] = None,
                          request_id: Optional[str] = None,
                          agent: Optional["Agent"] = None) -> Dict[str, Any]:
    """A copy of ``params`` with the runtime params a tool of this process receives: _session_id, _user_id,
    _request_id, _agent_name, _agent.

    A value that is given overwrites a key of the same name; one that is not leaves what stands there, so whatever a
    caller sent has to go first (drop_runtime_params).
    """
    params = params.copy()

    if session_id:
        params["_session_id"] = session_id

    if user_id:
        params["_user_id"] = user_id
        # A sub-agent the tool starts runs in a session of its own and finds its user by this id.
        if request_id:
            register_request_user(request_id, user_id)

    if request_id:
        params["_request_id"] = request_id

    if agent is not None and hasattr(agent, 'name'):
        params["_agent_name"] = agent.name

    if agent is not None:
        params["_agent"] = agent

    return params


def make_params_serializable(params: Dict[str, Any]) -> Dict[str, Any]:
    """A copy for an event or an external server: without the framework's ``_`` keys and without what JSON cannot
    hold."""
    serializable_params = {}
    for key, value in params.items():
        if key.startswith('_'):
            continue
        try:
            json.dumps(value)
            serializable_params[key] = value
        except (TypeError, ValueError):
            continue
    return serializable_params


def pop_multimodal_content(tool_result: Any, tool_name: str) -> Optional[List[Any]]:
    """Take ``_multimodal_content`` ([{type, path, mime_type, description}]) out of a result.

    The items ride on the tool message as real image/audio parts; left in the result they reach the model as a JSON
    list of paths. External MCP results carry them too (mcp_client persists image blocks).
    """
    if not isinstance(tool_result, dict):
        return None
    raw_multimodal = tool_result.pop("_multimodal_content", None)
    if not raw_multimodal:
        return None
    from pydantic import ValidationError
    from ....llm.models import MultimodalToolContent
    from ....utils.multimodal_media import content_sha256
    # An invalid item is dropped on its own: raising here would answer a job that already ran with an error, and the
    # model would run it again.
    multimodal_content: List[Any] = []
    items = raw_multimodal if isinstance(raw_multimodal, list) else [raw_multimodal]
    for item in items:
        if isinstance(item, dict):
            try:
                multimodal_content.append(MultimodalToolContent(**item))
            except ValidationError as exc:
                logger.warning(
                    "Dropping invalid multimodal item from tool %s: %s",
                    tool_name, exc.errors(include_url=False),
                )
            except TypeError as exc:  # a key that is no string: **item refuses it
                logger.warning("Dropping invalid multimodal item from tool %s: %s", tool_name, exc)
        elif isinstance(item, MultimodalToolContent):
            multimodal_content.append(item)
    for item in multimodal_content:
        if item.sha256 is None:
            item.sha256 = content_sha256(item.path, item.type)
    if multimodal_content:
        logger.debug("Extracted %d multimodal items from tool %s", len(multimodal_content), tool_name)
    return multimodal_content or None


def call_id_or(tc: Dict, fallback: str) -> str:
    """The provider's id of the call ``tc``, or ``<fallback>-<milliseconds>`` for
    a call that came without one: the id its tool message answers under."""
    return tc.get("id") or f"{fallback}-{int(time.time()*1000)}"


def tool_error_message(call_id: str, openai_tool_name: str, error_content: str) -> ChatMessage:
    """The tool message the model reads in place of a result: ``error_content`` (JSON) under the call's id."""
    return ChatMessage(
        role="tool",
        tool_call_id=call_id,
        name=sanitize_for_llm(openai_tool_name),
        content=sanitize_json_content(error_content),
        timestamp=datetime.now(timezone.utc)
    )


def blocked_answer(tc: Dict, tool_name: str, openai_tool_name: str, reason: str) -> Tuple[ChatMessage, Dict[str, Any]]:
    """What a call leaves that may not run -- a pre_tool_call hook, the run's scope or its bindings stopped it: the
    error the model reads in place of the result, in the shape tools report one, and the event."""
    message = tool_error_message(
        call_id_or(tc, "blocked-call"), openai_tool_name,
        json.dumps({"status": "error", "error": reason, "type": BLOCKED_CALL_TYPE}, ensure_ascii=False))
    return message, {"type": "tool_error", "tool": tool_name, "error": reason, "blocked": True}


def declared_parameters(schemas: List[Dict[str, Any]], tool_name: str) -> Optional[Dict[str, Any]]:
    """The parameters schema of *tool_name* among the *schemas* a run sends, None when it is not there."""
    for entry in schemas:
        function = entry.get("function") if isinstance(entry, dict) else None
        if isinstance(function, dict) and function.get("name") == tool_name:
            return function.get("parameters") or {}
    return None


def execution_failed_message(tc: Dict, tool_name: str, openai_tool_name: str,
                             exc: BaseException) -> ChatMessage:
    """The answer to a call that raised outside its tool: ``{"error": "Tool '<tool>' execution failed: ...", "type":
    <exception class>}``."""
    call_id = call_id_or(tc, "error-call")
    error_content = json.dumps({
        "error": f"Tool '{tool_name}' execution failed: {str(exc)}",
        "type": type(exc).__name__
    })
    return tool_error_message(call_id, openai_tool_name, error_content)
