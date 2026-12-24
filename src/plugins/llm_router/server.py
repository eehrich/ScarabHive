"""Tool server: one question to the model behind another LLM profile."""
from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, TYPE_CHECKING

from agent_system.llm.models import ChatMessage
from agent_system.llm.text_sanitizer import sanitize_for_llm
from agent_system.llm.tls import network_ssl_verify
from agent_system.tools.schema_based import SchemaBasedToolServer
from plugins.llm_common.agentless import book_as_agentless
from plugins.llm_common.answers import answer_text
from plugins.llm_common.request_end import ending_error

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)

_ROLES = ("system", "user", "assistant")


class LLMRouterServer(SchemaBasedToolServer):
    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        super().__init__(name, system_config, server_config)
        self.llm_config = system_config.llm_system
        self.ssl_verify = network_ssl_verify(system_config)

    def get_template_vars(self) -> dict[str, Any]:
        profiles = self.llm_config.profiles if self.llm_config else None
        return {"name": self.name, "available_profiles": list(profiles or {})}

    async def chat(self, params: dict[str, Any]) -> dict[str, Any]:
        """Send the messages to the profile's model; answers with its text."""
        status = params["_status"]
        token = params.get("_cancellation_token")
        if token and token.is_cancelled:
            return _cancelled(token)
        try:
            messages = _messages(params)
        except ValueError as problem:
            return {"error": str(problem)}
        profile = params.get("profile")
        if not profile:
            return {"error": "Profile parameter is required"}
        try:
            await status.progress(f"Chat request using profile '{profile}'")
            client = self._make_client(profile)
            book_as_agentless(client, params.get("_session_id") or "")
            model = getattr(client, "model", "unknown")
            try:
                result = await client.chat_tools(messages, [], cancellation_token=token)
            finally:
                await _close_client(client)
            content, reason = answer_text(result, model=model), result.get("finish_reason")
            if not content.strip():
                raise ValueError(f"the model answered without text (finish_reason: {reason})")
            cut = reason in ("length", "incomplete_stream")
            # Outcome first: the panel cuts a long line on the right.
            await status.end(f"{len(content)} chars{' (cut off)' if cut else ''} via '{profile}' -- {model}")
            return {"content": content, "profile": profile, "provider": self._entry_of(profile)["provider"],
                    "model": model, **({"finish_reason": reason} if cut else {})}
        except asyncio.CancelledError:
            # Let out, the agent server would tell the model the tool was "force-cancelled". The status
            # scope stays open: the tool base reports the error result, a cancel is no completed call.
            if token and token.is_cancelled:
                return _cancelled(token)
            raise
        except Exception as error:
            return {"error": f"Chat failed with profile '{profile}': {ending_error(error)}", "profile": profile}

    async def list_profiles(self, params: dict[str, Any]) -> dict[str, Any]:
        """The profiles with their model entries."""
        status = params["_status"]
        if not self.llm_config:
            return {"error": "Failed to list profiles: Profile-based routing requires LLM system configuration"}
        await status.progress("Retrieving available LLM profiles")
        profiles = {name: self._entry_of(name) for name in self.llm_config.profiles or {}}
        await status.end(f"Retrieved {len(profiles)} profile(s)")
        return {"profiles": profiles, "total_count": len(profiles)}

    def _entry_of(self, name: str) -> dict[str, Any]:
        """What llm.yaml says about a profile and its model."""
        profile = (self.llm_config.profiles or {}).get(name) if self.llm_config else None
        model_ref = _field(profile, "model_ref")
        model = (self.llm_config.models or {}).get(model_ref) if self.llm_config else None
        return {"description": _field(profile, "description"), "model_ref": model_ref,
                "provider": _field(model, "provider") or "unknown", "model": _field(model, "model") or model_ref}

    def _make_client(self, profile: str) -> Any:
        """A client for one call, built as the core builds an agent's."""
        from agent_system.llm.factory import create_llm_from_profile

        try:
            return create_llm_from_profile(self.system_config, profile, ssl_verify=self.ssl_verify)
        except Exception as error:
            raise ValueError(f"Failed to create LLM client for profile '{profile}': {error}") from error


def _messages(params: dict[str, Any]) -> list[ChatMessage]:
    """The messages to send; ``ValueError`` says what is wrong with the arguments.

    Only role and text are taken over. The other fields of a chat message are the core's: one of them
    makes a client read a file of this machine and send it.
    """
    given = params.get("messages") or [{"role": "user", "content": params.get("message")}]
    if not isinstance(given, list):
        raise ValueError("messages must be a list of {role, content} objects")
    messages = []
    for position, message in enumerate(given):
        role = message.get("role") if isinstance(message, dict) else None
        text = _text(message.get("content")) if isinstance(message, dict) else None
        if role not in _ROLES or (text is None and params.get("messages")):
            raise ValueError(f"messages[{position}] is not a {{role, content}} object "
                             f"with a role of {', '.join(_ROLES)} and text as its content")
        messages.append(ChatMessage(role=role, content=sanitize_for_llm(text)))
    if not all((message.content or "").strip() for message in messages):
        raise ValueError("No message or messages provided" if len(messages) == 1 else "A message is empty")
    return messages


def _text(content: Any) -> str | None:
    """The text of a content: a string, or a list of text parts. None for any other."""
    if isinstance(content, list) and content:
        parts = [part.get("text") if isinstance(part, dict) and part.get("type") == "text" else None
                 for part in content]
        return "\n".join(parts) if all(isinstance(part, str) for part in parts) else None
    return content if isinstance(content, str) else None


def _field(entry: Any, name: str) -> Any:
    return entry.get(name) if isinstance(entry, dict) else getattr(entry, name, None)


def _cancelled(token: Any) -> dict[str, Any]:
    return {"error": "LLM routing request cancelled by user", "cancelled": True, "forced": token.is_forced}


async def _close_client(client: Any) -> None:
    """Close a client built for one call: the SDK clients hold a connection pool."""
    close = getattr(client, "close", None)
    if not callable(close):
        return
    try:
        result = close()
        if inspect.isawaitable(result):
            await result
    except Exception as error:  # closing must not turn an answer into an error
        logger.debug("llm_router: closing the client failed: %s", error)
