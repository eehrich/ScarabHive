"""What a plugin author needs for a hook: the points (HookType), the context, the result and the base class."""

from __future__ import annotations

from abc import ABC
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, TYPE_CHECKING

from agent_system.utils.params import as_bool

if TYPE_CHECKING:
    from ..llm.models import ChatMessage
    from ..servers.agent.server import Agent


class HookType(str, Enum):
    """The points at which hooks run."""
    PRE_LLM_CALL = "pre_llm_call"
    POST_LLM_CALL = "post_llm_call"
    PRE_TOOL_CALL = "pre_tool_call"
    POST_TOOL_CALL = "post_tool_call"
    SESSION_START = "session_start"
    SESSION_END = "session_end"
    # In the LLM client, with the exact request and answer
    PRE_LLM_REQUEST = "pre_llm_request"
    POST_LLM_RESPONSE = "post_llm_response"
    # During a streaming LLM call, every few KB of thinking. Carries no messages: copying a long conversation at
    # every tick would block the loop that is streaming.
    LLM_PROGRESS = "llm_progress"


@dataclass
class HookContext:
    """What a hook is told about the point it runs at.

    Every hook gets a copy of its own. From the context it returns with ``modified=True`` the registry takes
    ``messages``, ``llm_response``, ``tool_call``, ``tool_result`` and ``metadata``, for the hooks after it and for the
    caller; a change of anything else is lost.

    Attributes:
        hook_type: The point
        request_id: Id of the request, for status messages
        session_id: The conversation
        agent: The running agent, by reference like llm and cancellation_token: not for a hook to change
        agent_name: Its name
        messages: The conversation; None at a point that carries none
        tools_schema: The tools offered with this call, for token estimates; read-only
        llm_response: The answer (post_llm_call)
        tool_call: The call (pre/post_tool_call): {"id", "name", "server",
            "arguments", "source"}; hooks write back "arguments" only
        tool_result: The result (post_tool_call): {"result", "is_error",
            "started_at", "finished_at"} -- the last two when the call itself
            ran (time.time()); hooks write back "result" only
        metadata: Free for the hooks of one chain and their caller
        hook_config: What the agent's hooks.overrides say for this hook; set by the registry
        target_hook_name: Short name of the hook the registry runs; set by the registry
        step: The step of the run, from 0
        max_steps: The run's step budget (pre/post_llm_call); None elsewhere
        final_call: True on the one LLM call after the step budget
            (step == max_steps; pre/post_llm_call). No step follows it, so the
            loop drops a post_llm_call ``continue`` on it
        asked_again: True when the loop drops this answer and asks the same step
            again (post_llm_call; a stream that broke off): a hook that judges
            the answer skips it, one that counts the call still sees it
        llm: The LLM client of the call
        cancellation_token: The run's; None for a call that cannot be cancelled
        llm_request_payload: The request as it goes to the API (pre_llm_request)
        llm_response_data: The answer as it came from the API (post_llm_response)
        llm_provider: Name of the provider plugin, e.g. 'openai_httpx', 'gemini', 'anthropic'
        llm_model: The model asked
        llm_request_url: The endpoint
        llm_duration_ms: How long the request took (post_llm_response, like the next three)
        llm_error: Why it failed; None when it did not
        llm_usage: The token counts of the answer
        llm_finish_reason: Why the model stopped
        llm_is_streaming: Whether the answer is streamed
        reasoning_text: The thinking of the running call so far (llm_progress)
        reasoning_chars: Its length
        previous_reasoning_chars: Its length at the tick before: with both a hook keeps an interval of its own without
            any state per call
        user_id: Whose call this is; None for a call outside any run. A consumer that keeps data per user reads None as
            nobody's (shown to an admin only), never as everybody's
    """
    hook_type: HookType
    request_id: str
    session_id: str
    agent: Optional[Agent] = None
    agent_name: str = ""
    messages: Optional[List[ChatMessage]] = None
    tools_schema: Optional[List[Dict[str, Any]]] = None
    llm_response: Optional[Dict[str, Any]] = None
    tool_call: Optional[Dict[str, Any]] = None
    tool_result: Optional[Dict[str, Any]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    hook_config: Dict[str, Any] = field(default_factory=dict)
    target_hook_name: Optional[str] = None
    step: int = 0
    max_steps: Optional[int] = None
    final_call: bool = False
    asked_again: bool = False
    llm: Optional[Any] = None
    cancellation_token: Optional[Any] = None
    # pre_llm_request / post_llm_response
    llm_request_payload: Optional[Dict[str, Any]] = None
    llm_response_data: Optional[Dict[str, Any]] = None
    llm_provider: Optional[str] = None
    llm_model: Optional[str] = None
    llm_request_url: Optional[str] = None
    llm_duration_ms: Optional[float] = None
    llm_error: Optional[str] = None
    llm_usage: Optional[Dict[str, Any]] = None
    llm_finish_reason: Optional[str] = None
    llm_is_streaming: bool = False
    # llm_progress
    reasoning_text: Optional[str] = None
    reasoning_chars: int = 0
    previous_reasoning_chars: int = 0
    user_id: Optional[str] = None


@dataclass
class HookResult:
    """What a hook returns.

    Attributes:
        success: False counts as a failure of the hook: it is logged and changes nothing
        modified: Whether to take over the changes in ``context``
        context: The changed context; required with ``modified=True``
        error: Why it failed, for the log
        metadata: Merged into the context's metadata, also without ``modified``. Some points read keys from it, see the
            methods of PluginHook and docs/plugin_hooks.md
    """
    success: bool
    modified: bool = False
    context: Optional[HookContext] = None
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class PluginHook(ABC):
    """Base class for hooks: one method for each point, and those a plugin does not override do nothing.

    A plugin with a schema.yaml uses SchemaBasedPluginHook instead, which names its handlers itself.

    - Return quickly: the run waits for every hook, and one that runs past its timeout is ended and counts as failed.
    - A hook that raises or returns ``success=False`` is logged and changes nothing; the run goes on.
    - Pass ``context.request_id`` along with status messages.

    Example:
        from agent_system.llm.message_roles import DEVELOPER

        class MyHook(PluginHook):
            async def on_pre_llm_call(self, context: HookContext) -> HookResult:
                if not context.messages:
                    return HookResult(success=True)
                # A developer turn keeps the place it is given; a `system`
                # message is hoisted into the prompt head by Anthropic and
                # Gemini, where a text rebuilt per call breaks the cache.
                context.messages.append(ChatMessage(
                    role=DEVELOPER, content="Custom prompt", injected_by=self.name))
                return HookResult(success=True, modified=True, context=context)
    """
    
    def __init__(self, name: str, config: Optional[Dict[str, Any]] = None):
        """Args:
            name: Name of this hook instance
            config: Its settings; ``order`` is read by get_order_spec
        """
        self.name = name
        self.config = config or {}
        self.enabled = as_bool(self.config.get("enabled", True))
        
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """Before each LLM call of a run: inject context, shorten or check the messages.

        To change what the model reads, change ``context.messages`` and return ``modified=True``.
        """
        return HookResult(success=True, modified=False, context=context)
    
    async def on_post_llm_call(self, context: HookContext) -> HookResult:
        """After each LLM answer, before its tool calls run: judge or change ``context.llm_response``, count usage.

        ``metadata={"continue": True, ...}`` keeps the run going after an answer that would have ended it
        (docs/plugin_hooks.md lists the keys that go with it).
        """
        return HookResult(success=True, modified=False, context=context)
    
    async def on_pre_tool_call(self, context: HookContext) -> HookResult:
        """Before a tool call of the model (or of a tool_script script) runs: approve, deny, correct or log it.

        To change the arguments, write ``context.tool_call["arguments"]`` (a
        dict) and return ``modified=True``. To block the call, return
        ``metadata={"block": "<what the model should do instead>"}``: the call
        does not run, the model reads the text as an error result, and no
        later hook runs for it.
        """
        return HookResult(success=True, modified=False, context=context)
    
    async def on_post_tool_call(self, context: HookContext) -> HookResult:
        """After a tool call ran, before its result joins the history: trim, redact, annotate or log it.

        To change what the model reads, write ``context.tool_result["result"]``
        and return ``modified=True``. Calls a pre_tool_call hook blocked do
        not reach it. ``context.tool_call`` is the call as it ran.
        """
        return HookResult(success=True, modified=False, context=context)
    
    async def on_session_start(self, context: HookContext) -> HookResult:
        """When a run starts, before its first LLM call. May change ``context.messages`` like on_pre_llm_call."""
        return HookResult(success=True, modified=False, context=context)
    
    async def on_session_end(self, context: HookContext) -> HookResult:
        """When a run ends. ``context.metadata`` says how: ``persisted`` (its messages reached the session file),
        ``cancelled``, ``errors`` (messages, in order) and ``completed`` (None when the caller cannot tell). Changes
        nothing any more.
        """
        return HookResult(success=True, modified=False, context=context)
    
    async def on_llm_progress(self, context: HookContext) -> HookResult:
        """While a streaming LLM call is thinking, every few KB of thinking.

        The streaming loop awaits it, so it must return at once; anything slow
        belongs in a background task. Read-only: modifications are ignored.
        Clients that stream no thinking deltas (Gemini, batch) never fire it.
        """
        return HookResult(success=True, modified=False, context=context)

    async def on_pre_llm_request(self, context: HookContext) -> HookResult:
        """In the LLM client, just before a request goes out: log the exact ``llm_request_payload``. Read-only."""
        return HookResult(success=True, modified=False, context=context)
    
    async def on_post_llm_response(self, context: HookContext) -> HookResult:
        """In the LLM client, right after an answer or an error: log the exact ``llm_response_data``, the duration, the
        usage and ``llm_error``. Read-only.
        """
        return HookResult(success=True, modified=False, context=context)
    
    def get_order_spec(self) -> Dict[str, List[str]]:
        """Where the hook runs among those of its type, when it is registered without an order of its own.

        ``{"before": [...], "after": [...]}`` with full hook names (``<instance>.<hook>``) or categories. Every hook
        runs between the virtual ``begin`` and ``end`` anyway; ``before: ["begin"]`` puts it ahead of all others,
        ``after: ["end"]`` behind them.
        """
        return self.config.get("order", {"before": [], "after": []})
