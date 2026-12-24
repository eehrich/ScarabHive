"""The agent's side of its hooks: builds the context of each hook type, asks the registry, and reads what the hooks
left in it. Which hooks run for the agent is decided here too (``agent_config.hooks``). What a hook may do:
docs/plugin_hooks.md.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

from ....hooks import get_hook_registry, HookContext, HookType
from ....llm.models import ChatMessage
from ....llm.message_roles import is_compaction_system_message  # noqa: F401 - re-exported for plugins
from .tool_call_contract import drop_runtime_params, tool_result_is_error

if TYPE_CHECKING:
    from ..server import Agent

logger = logging.getLogger(__name__)


def _blocks(metadata: Dict[str, Any]) -> bool:
    """Whether a hook blocked the call: it set ``block`` to anything but None or False. An empty text blocks too -- a
    person's "no" may come without a comment."""
    block = metadata.get("block")
    return block is not None and block is not False


def _block_on_error(hook_name: str, metadata: Dict[str, Any], context: HookContext, reason: str) -> None:
    """Block the call when a pre_tool_call hook registered with ``on_error: block`` failed: a policy hook that times
    out or crashes would otherwise let through what it exists to stop."""
    if metadata.get("on_error") == "block" and not _blocks(context.metadata):
        context.metadata["block"] = (
            f"The call did not run: the check '{hook_name}' that must pass first failed "
            f"({reason}). Tell the user; do not send the same call again.")


def _blocked_call_reason(block: Any, tool_name: Optional[str]) -> str:
    """What the model reads for a call a pre_tool_call hook blocked: the hook's
    own text, or a default for a hook that only said ``block: True``."""
    if isinstance(block, str) and block.strip():
        return block.strip()
    return (f"The call to '{tool_name}' was blocked before it ran; it did not "
            "execute. Do not send the same call again.")


def _override_or_default(hooks_config: Any, hook_name: str, default_enabled: bool) -> Any:
    """The agent's own ``overrides[hook_name].enabled`` when it sets one (it wins
    over everything else), else the hook's registered default."""
    overrides = getattr(hooks_config, "overrides", None) if hooks_config else None
    if overrides and hook_name in overrides:
        override = overrides[hook_name]
        if 'enabled' in override:
            return override.get('enabled', True)
    return default_enabled


def hook_runs_for(hooks_config: Any, hook_name: str, default_enabled: bool) -> bool:
    """Whether the hook ``hook_name`` runs for an agent whose ``agent_config.hooks``
    is ``hooks_config`` -- the rule HookIntegrationManager applies to its own
    agent (``is_enabled`` and ``is_hook_enabled``), for an agent one only has
    the config of: a hook deciding about a sub-agent it is about to start
    (tool_approval). ``default_enabled`` is the registry's state of the hook."""
    if hooks_config is not None and not getattr(hooks_config, "enabled", True):
        return False
    return bool(_override_or_default(hooks_config, hook_name, default_enabled))


class HookIntegrationManager:
    """Runs one agent's hooks, a method per point of its lifecycle."""
    
    def __init__(self, agent: Agent):
        self.agent = agent
        self.registry = get_hook_registry()
        self._hooks_config = None  # agent_config.hooks; None: every hook as registered
        
        if hasattr(self.agent, 'agent_config') and hasattr(self.agent.agent_config, 'hooks'):
            self._hooks_config = self.agent.agent_config.hooks
    
    def is_enabled(self) -> bool:
        """Whether this agent runs hooks at all."""
        return self._hooks_config is None or self._hooks_config.enabled
    
    def is_hook_enabled(self, hook_name: str, default_enabled: bool = True) -> bool:
        """Whether the hook ``hook_name`` ('todo_management.inject_todo_tasks') runs for this agent: its own override,
        else ``default_enabled``, the hook's state in the registry (which passes it)."""
        return _override_or_default(self._hooks_config, hook_name, default_enabled)

    def user_of(self, session_id: str, request_id: str) -> Optional[str]:
        """Whose call this is: the rule the run's tools go by (access.run_user,
        Agent.tool_user) -- the request's registered owner first, the session's
        stored user only where none is registered, else None. One rule, so a
        pre_tool_call hook judges the call for the user the tool then runs as."""
        from ..mixins.access import run_user
        return run_user(getattr(self.agent, '_session_tracker', None), session_id=session_id,
                        request_id=request_id)

    def wire_llm_hooks(self, llm_client: Any) -> None:
        """Have ``llm_client`` run the PRE_LLM_REQUEST and POST_LLM_RESPONSE hooks around each request, with the
        payloads as they are sent and received. Wired also while the agent's hooks are off: the client outlives a
        config reload that turns them on or off, so each request asks."""
        if llm_client is None:
            return
        if not hasattr(llm_client, 'set_llm_hooks'):
            logger.debug(f"LLM client {type(llm_client).__name__} does not support hooks")
            return
        
        agent_ref = self.agent
        manager = self
        registry = self.registry
        hook_filter = self.is_hook_enabled

        def _session_of(request_id: str) -> str:
            # The agent already maps every running request to its session.
            tracker = getattr(agent_ref, '_session_tracker', None)
            if tracker is None or not request_id:
                return ''
            return tracker.get_session_for_request(request_id) or ''

        async def _on_pre_request(info: Dict[str, Any]) -> None:
            """Callback invoked by LLM client before API request."""
            if not manager.is_enabled():
                return
            try:
                from ....tools.status import current_request_id
                req_id = current_request_id.get('') or ''
                context = HookContext(
                    hook_type=HookType.PRE_LLM_REQUEST,
                    request_id=req_id,
                    session_id=_session_of(req_id),
                    user_id=manager.user_of(_session_of(req_id), req_id),
                    agent=agent_ref,
                    agent_name=agent_ref.name if agent_ref else '',
                    llm_request_payload=info.get("payload"),
                    llm_provider=info.get("provider"),
                    llm_model=info.get("model"),
                    llm_request_url=info.get("url"),
                    llm_is_streaming=info.get("is_streaming", False),
                    metadata={"timestamp_ms": info.get("timestamp_ms", time.time() * 1000)},
                )
                await registry.execute_hooks(
                    HookType.PRE_LLM_REQUEST, context, hook_filter=hook_filter
                )
            except Exception as e:
                logger.debug(f"pre_llm_request hook error: {e}")
        
        async def _on_post_response(info: Dict[str, Any]) -> None:
            """Callback invoked by LLM client after API response."""
            if not manager.is_enabled():
                return
            try:
                from ....tools.status import current_request_id
                req_id = current_request_id.get('') or ''
                context = HookContext(
                    hook_type=HookType.POST_LLM_RESPONSE,
                    request_id=req_id,
                    session_id=_session_of(req_id),
                    user_id=manager.user_of(_session_of(req_id), req_id),
                    agent=agent_ref,
                    agent_name=agent_ref.name if agent_ref else '',
                    llm_response_data=info.get("response_data"),
                    llm_provider=info.get("provider"),
                    llm_model=info.get("model"),
                    llm_request_url=info.get("url"),
                    llm_duration_ms=info.get("duration_ms"),
                    llm_error=info.get("error"),
                    llm_usage=info.get("usage"),
                    llm_finish_reason=info.get("finish_reason"),
                    llm_is_streaming=info.get("is_streaming", False),
                    metadata={
                        "timestamp_ms": info.get("timestamp_ms", time.time() * 1000),
                        # The backend a gateway routed to, as the client read it: a streamed answer has no
                        # response_data.
                        "served_by": (info.get("routing") or {}).get("selected"),
                        # The agent never gets this answer (a call stopped or failed after it spent): no
                        # post_llm_call books it, so a ledger of spend has to here -- this usage, as the client
                        # counts it (its own notice's usage may be one run of several).
                        "unanswered_usage": info.get("unanswered_usage") or None,
                        "unanswered_model": info.get("unanswered_model") or None,
                    },
                )
                await registry.execute_hooks(
                    HookType.POST_LLM_RESPONSE, context, hook_filter=hook_filter
                )
            except Exception as e:
                logger.debug(f"post_llm_response hook error: {e}")
        
        llm_client.set_llm_hooks(
            on_pre_request=_on_pre_request,
            on_post_response=_on_post_response,
        )
        logger.debug(f"Wired LLM hooks to {type(llm_client).__name__}")
    
    async def execute_pre_llm_hooks(
        self,
        messages: List[ChatMessage],
        step: int,
        request_id: str,
        session_id: str,
        llm: Optional[Any] = None,
        cancellation_token: Optional[Any] = None,
        max_steps: Optional[int] = None,
        final_call: bool = False,
    ) -> List[ChatMessage]:
        """The messages the step calls the LLM with: ``messages``, or the list a hook left."""
        if not self.is_enabled():
            return messages
        
        # This session's schema, for hooks that estimate tokens: the agent's _current_tools_schema is shared by its
        # runs.
        tools_schema = None
        if hasattr(self.agent, "get_live_tools_schema"):
            tools_schema = self.agent.get_live_tools_schema(session_id)

        context = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id=request_id,
            session_id=session_id,
            user_id=self.user_of(session_id, request_id),
            agent=self.agent,
            agent_name=self.agent.name,
            messages=messages,
            tools_schema=tools_schema,
            step=step,
            max_steps=max_steps,
            final_call=final_call,
            llm=llm,
            cancellation_token=cancellation_token,
        )

        modified_context = await self.registry.execute_hooks(
            HookType.PRE_LLM_CALL,
            context,
            hook_filter=self.is_hook_enabled
        )
        
        # The hooks' list goes back to the step loop, which makes it the run's
        # ``messages`` (_select_llm_messages): what the run persists at its end.
        if modified_context.messages is not None:
            result_messages = modified_context.messages
            if result_messages is not messages:
                self._auto_sync_session_messages(session_id, result_messages)
            return result_messages
        return messages

    async def execute_post_llm_hooks(
        self,
        messages: List[ChatMessage],
        llm_response: Dict[str, Any],
        step: int,
        request_id: str,
        session_id: str,
        llm: Optional[Any] = None,
        max_steps: Optional[int] = None,
        final_call: bool = False,
        asked_again: bool = False,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        """The answer as the hooks left it, and their metadata ('content_format' when one changed the format).

        ``asked_again``: the loop drops this answer and asks the step again (HookContext.asked_again).
        """
        if not self.is_enabled():
            return llm_response, {}

        tools_schema = None
        if hasattr(self.agent, "get_live_tools_schema"):
            tools_schema = self.agent.get_live_tools_schema(session_id)

        context = HookContext(
            hook_type=HookType.POST_LLM_CALL,
            request_id=request_id,
            session_id=session_id,
            user_id=self.user_of(session_id, request_id),
            agent=self.agent,
            agent_name=self.agent.name,
            messages=messages,
            llm_response=llm_response,
            tools_schema=tools_schema,
            step=step,
            max_steps=max_steps,
            final_call=final_call,
            asked_again=asked_again,
            llm=llm,
        )
        
        modified_context = await self.registry.execute_hooks(
            HookType.POST_LLM_CALL, 
            context,
            hook_filter=self.is_hook_enabled
        )
        
        if modified_context.llm_response is not None:
            return modified_context.llm_response, modified_context.metadata
        return llm_response, {}
    
    def wants_hooks(self, hook_type: HookType) -> bool:
        """Whether any hook of this type would run for this agent. Asked before building what the hooks would need,
        so an agent without one pays nothing: no thinking collected, no tool call or result copied."""
        if not self.is_enabled():
            return False
        for name, _hook, _order, metadata in self.registry._hooks.get(hook_type, ()):
            if self.is_hook_enabled(name, metadata.get("enabled", True)):
                return True
        return False

    def wants_llm_progress(self) -> bool:
        """Whether any llm_progress hook would run for this agent (checked
        before a streaming call)."""
        return self.wants_hooks(HookType.LLM_PROGRESS)

    async def execute_llm_progress_hooks(
        self,
        reasoning_text: str,
        reasoning_chars: int,
        previous_reasoning_chars: int,
        step: int,
        request_id: str,
        session_id: str,
        llm: Optional[Any] = None
    ) -> None:
        """Tell the llm_progress hooks how far the thinking of a streaming call is. No messages (see
        HookType.LLM_PROGRESS) and no return value: a hook cannot change a call that is already running."""
        if not self.is_enabled():
            return
        context = HookContext(
            hook_type=HookType.LLM_PROGRESS,
            request_id=request_id,
            session_id=session_id,
            user_id=self.user_of(session_id, request_id),
            agent=self.agent,
            agent_name=self.agent.name,
            step=step,
            llm=llm,
            reasoning_text=reasoning_text,
            reasoning_chars=reasoning_chars,
            previous_reasoning_chars=previous_reasoning_chars,
        )
        await self.registry.execute_hooks(
            HookType.LLM_PROGRESS,
            context,
            hook_filter=self.is_hook_enabled
        )

    async def execute_pre_tool_hooks(
        self,
        tool_call: Dict[str, Any],
        step: int,
        request_id: str,
        session_id: str,
        cancellation_token: Optional[Any] = None,
    ) -> Tuple[Any, Optional[str]]:
        """Ask the pre_tool_call hooks about one call, before it runs. Callers ask
        ``wants_hooks(HookType.PRE_TOOL_CALL)`` first.

        Args:
            tool_call: ``{"id", "name", "server", "arguments", "source"}`` -- the provider's call id (None outside
                the model's loop), the tool name the model called, the server that runs it (for an external MCP tool
                ``"<server>.<tool>"``), the arguments in the types the tool declares, and who made the call
                ("model", or the in-process caller acting for it, e.g. "tool_script")
            step: 0 outside the model's loop
            cancellation_token: The run's token -- a hook that waits (for a person, say) stops waiting when the run
                is cancelled

        Returns:
            (arguments, block). ``arguments``: what the call runs with -- a hook changes them by writing
            ``tool_call["arguments"]`` (a dict) and returning ``modified=True``; the name and id are read-only.
            ``block``: the text the model reads in place of a result when a hook blocked the call with
            ``metadata={"block": "<what to do>"}`` (``True`` gets a default text), else None. The first hook that
            blocks ends the chain: a later one neither runs nor lifts it.
        """
        arguments = tool_call.get("arguments")
        name = tool_call.get("name")
        if not self.is_enabled():
            return arguments, None

        tools_schema = None
        if hasattr(self.agent, "get_live_tools_schema"):
            tools_schema = self.agent.get_live_tools_schema(session_id)

        context = HookContext(
            hook_type=HookType.PRE_TOOL_CALL,
            request_id=request_id,
            session_id=session_id,
            user_id=self.user_of(session_id, request_id),
            agent=self.agent,
            agent_name=self.agent.name,
            tool_call=tool_call,
            tools_schema=tools_schema,
            step=step,
            cancellation_token=cancellation_token,
        )

        modified_context = await self.registry.execute_hooks(
            HookType.PRE_TOOL_CALL,
            context,
            hook_filter=self.is_hook_enabled,
            stop_when=lambda ctx: _blocks(ctx.metadata),
            on_failure=_block_on_error,
        )

        if _blocks(modified_context.metadata):
            return arguments, _blocked_call_reason(modified_context.metadata["block"], name)

        changed = (modified_context.tool_call or {}).get("arguments", arguments)
        if changed is arguments:
            return arguments, None
        if not isinstance(changed, dict):
            logger.warning(
                "pre_tool_call hooks left arguments of type %s for %s; "
                "the call runs with the arguments it was sent with",
                type(changed).__name__, name)
            return arguments, None
        # A hook passes values on; the runtime params stay the framework's.
        changed, dropped = drop_runtime_params(changed, tool_call.get("server"))
        if dropped:
            logger.warning("Dropping runtime param(s) %s a pre_tool_call hook put into %s", dropped, name)
        return changed, None

    async def execute_post_tool_hooks(
        self,
        tool_call: Dict[str, Any],
        tool_result: Any,
        step: int,
        request_id: str,
        session_id: str,
        cancellation_token: Optional[Any] = None,
        started_at: Optional[float] = None,
        finished_at: Optional[float] = None,
    ) -> Any:
        """Ask the post_tool_call hooks about one call that ran. Callers ask
        ``wants_hooks(HookType.POST_TOOL_CALL)`` first.

        Args:
            tool_call: The call as it ran (see execute_pre_tool_hooks)
            tool_result: What the caller reads: in the model's loop the content of the result message, decoded --
                the tool's result, or the error the framework put in its place (failed, cancelled); for tool_script
                the tool's return value
            step: 0 outside the model's loop
            started_at, finished_at: When the call itself ran (``time.time()``), None if the caller did not measure
                it. In the model's loop the post hooks run once all calls of the step are done, so a hook's own
                clock says when the step ended.

        Returns:
            The result the caller reads. The hooks see ``context.tool_result = {"result": <value>, "is_error":
            <bool>, "started_at": <float|None>, "finished_at": <float|None>}``; a hook changes the result by writing
            ``tool_result["result"]`` and returning ``modified=True`` -- the other keys are read-only.
        """
        if not self.is_enabled():
            return tool_result

        context = HookContext(
            hook_type=HookType.POST_TOOL_CALL,
            request_id=request_id,
            session_id=session_id,
            user_id=self.user_of(session_id, request_id),
            agent=self.agent,
            agent_name=self.agent.name,
            tool_call=tool_call,
            tool_result={"result": tool_result, "is_error": tool_result_is_error(tool_result),
                         "started_at": started_at, "finished_at": finished_at},
            step=step,
            cancellation_token=cancellation_token,
        )

        modified_context = await self.registry.execute_hooks(
            HookType.POST_TOOL_CALL,
            context,
            hook_filter=self.is_hook_enabled
        )

        if modified_context is context or not isinstance(modified_context.tool_result, dict):
            return tool_result
        return modified_context.tool_result.get("result", tool_result)
    
    async def execute_session_start_hooks(
        self,
        session_id: str,
        request_id: str,
        messages: Optional[List[ChatMessage]] = None
    ) -> Optional[List[ChatMessage]]:
        """The run's first messages as the session_start hooks left them (one may add to the system prompt)."""
        if not self.is_enabled():
            return messages
        
        context = HookContext(
            hook_type=HookType.SESSION_START,
            request_id=request_id,
            session_id=session_id,
            user_id=self.user_of(session_id, request_id),
            agent=self.agent,
            agent_name=self.agent.name,
            messages=messages,
        )
        
        modified_context = await self.registry.execute_hooks(
            HookType.SESSION_START, 
            context,
            hook_filter=self.is_hook_enabled
        )
        
        return modified_context.messages
    
    async def execute_session_end_hooks(
        self,
        session_id: str,
        request_id: str,
        messages: Optional[List[ChatMessage]] = None,
        persisted: bool = False,
        cancelled: bool = False,
        errors: Optional[List[str]] = None,
        completed: Optional[bool] = None,
    ) -> None:
        """Tell the session_end hooks that the run is over.

        Args:
            persisted: Whether this request's conversation reached the session file. A hook that counts what the
                request carried as delivered may only do so when it did -- what an unsaved run was told is gone with
                it. False unless the caller knows better.
            cancelled: Whether the run's cancellation token was cancelled
            errors: The error messages the run reported, in order
            completed: Whether the run reached a final answer; None when the caller cannot tell
        """
        if not self.is_enabled():
            return

        context = HookContext(
            hook_type=HookType.SESSION_END,
            request_id=request_id,
            session_id=session_id,
            user_id=self.user_of(session_id, request_id),
            agent=self.agent,
            agent_name=self.agent.name,
            messages=messages,
            metadata={"persisted": persisted, "cancelled": cancelled,
                      "errors": list(errors or []), "completed": completed},
        )
        
        await self.registry.execute_hooks(
            HookType.SESSION_END, 
            context,
            hook_filter=self.is_hook_enabled
        )

    def _auto_sync_session_messages(
        self, 
        session_id: str, 
        messages: List[ChatMessage]
    ) -> None:
        """Stage the list the pre_llm_call hooks left in the session tracker (set_compacted_messages). The step loop
        takes it over as the run's messages and clears the mark right after the hooks; a run cut off in between saves
        the staged one."""
        if not hasattr(self.agent, '_session_tracker') or not self.agent._session_tracker:
            logger.debug(
                f"[HookIntegration] No session tracker available, skipping auto-sync "
                f"for session {session_id}"
            )
            return

        # The tracker holds conversation only: system messages are prepended anew each turn. Those that are compacted
        # conversation must stay.
        conversation_msgs = [
            msg for msg in messages
            if msg.role != 'system' or is_compaction_system_message(msg)
        ]
        
        self.agent._session_tracker.set_compacted_messages(session_id, conversation_msgs)
        
        logger.debug(
            f"[HookIntegration] Auto-synced {len(conversation_msgs)} messages to session "
            f"{session_id} (hooks modified conversation)"
        )
