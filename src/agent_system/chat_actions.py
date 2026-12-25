"""What a chat command does to a conversation, the same on every surface.

``chat_commands`` owns which commands exist and how a line is read, each surface how it talks to its user. In between
sits this: where the last exchange of a conversation ends, what fills its context window, what it looks like written
out.

A message comes in two shapes and every function reads both: the ``ChatMessage`` an agent holds in memory and the
plain dict of a session file. Nothing here prints, writes or awaits.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from .llm.message_roles import is_injected_note, opens_a_turn
from .utils.fields import field_of
from .utils.text import one_line

logger = logging.getLogger(__name__)

__all__ = [
    "message_role", "message_text", "typed_text", "tool_calls_of", "tool_call_summary",
    "one_line", "note_line", "NOTE_LINE_LIMIT", "last_answer", "starts_a_turn", "split_off_last_exchange",
    "transcript_markdown", "context_breakdown", "measured_context", "live_context_window", "profile_context_window",
]

#: The groups of a context breakdown and the role of each
CONTEXT_KINDS: tuple[tuple[str, str], ...] = (
    ("questions", "user"),
    ("answers", "assistant"),
    ("tool_results", "tool"),
    # What the run told the model
    ("notes", "developer"),
)

#: Groups that a breakdown leaves out when they are empty
_OPTIONAL_KINDS = ("other", "notes")


def message_role(message: Any) -> str:
    """"user", "assistant", "tool" -- or "?" for something unreadable."""
    role = field_of(message, "role")
    return role if isinstance(role, str) else "?"


def message_text(message: Any) -> str:
    """Readable text of a message whose content may be multimodal: a part without text is named by its type
    ("[image_url]"). For showing, never for sending back to a model.
    """
    content = field_of(message, "content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            text = field_of(item, "text")
            parts.append(text or f"[{field_of(item, 'type') or 'part'}]")
        return " ".join(p for p in parts if p)
    return "" if content is None else str(content)


def typed_text(message: Any, text: Optional[str] = None) -> str:
    """What the person typed: the message's text without what hooks wrote in front of it (``prefixed_by``).

    *text*: the message as the caller reads it, where that is not message_text.
    """
    text = message_text(message) if text is None else text
    for prefix in (field_of(message, "prefixed_by") or {}).values():
        text = text.replace(prefix, "", 1)
    return text


def tool_calls_of(message: Any) -> list:
    """The tool calls a message carries, or an empty list."""
    calls = field_of(message, "tool_calls")
    return list(calls) if calls else []


def tool_call_summary(call: Any) -> tuple[str, Any]:
    """(name, arguments) of a tool call in either dict shape."""
    if not isinstance(call, dict):
        return "?", None
    fn = call.get("function") or {}
    # `or`, not a default: the value may be an explicit null
    name = fn.get("name") or call.get("name") or "?"
    return str(name), fn.get("arguments") or call.get("arguments")


def note_line(message: Any) -> str:
    """How a note reads in /history and the restored chat; "" for none.

    A wake (no marker) opens a turn and reads in full. A note the run or a hook
    left (``injected_by``) is kept once the model answered it, and a hook's
    block runs to pages: one line, its writer named.
    """
    text = message_text(message).strip()
    if not text:
        return ""
    marker = field_of(message, "injected_by")
    return f"[note: {marker}] {one_line(text, NOTE_LINE_LIMIT)}" if marker else f"[note] {text}"


#: How much of a marked note /history and the restored chat show.
NOTE_LINE_LIMIT = 100


def last_answer(messages: Sequence[Any]) -> str:
    """``/copy``: the text of the agent's last answer, "" when there is none.

    A turn's last assistant message can be tool calls and nothing else; the
    answer is then the one before it.
    """
    for message in reversed(messages):
        if message_role(message) == "assistant":
            text = message_text(message).strip()
            if text:
                return text
    return ""


def starts_a_turn(message: Any) -> bool:
    """Whether a message opened a turn: something a person sent, or the task that woke a run.

    /undo, /retry and the browser's drop-last-exchange cut here, /history and /last count here. The role alone does
    not tell: a wake is a `developer` message (cli_utils/agent_runner.wake_message), and a message with
    `injected_by`, `user` ones included, stands inside a turn.
    """
    return opens_a_turn(message) and bool(message_text(message).strip())


def split_off_last_exchange(
    messages: Sequence[Any],
) -> tuple[list, Optional[Any]]:
    """(what stays, the question that was asked), or (everything, None).

    The question goes with everything that answered it: a half of the turn left behind would ask the next one to
    continue it. It comes back whole, not as text: a retry has to send its images again.
    """
    for index in range(len(messages) - 1, -1, -1):
        if starts_a_turn(messages[index]):
            return list(messages[:index]), messages[index]
    return list(messages), None


def measured_context(agent: Any, session_id: str) -> dict:
    """What the provider counted on the last call of this session, sub-agents' calls included.

    From the context_usage_tracker plugin; empty without it. ``is_stale``: the context was rewritten since, so the
    number describes a conversation that no longer exists.
    """
    registry = getattr(agent, "registry", None)
    if registry is None:
        return {}
    try:
        tracker = getattr(registry.get("context_usage_tracker"), "tracker", None)
        latest = tracker.get_latest(session_id=session_id) if tracker else None
    except Exception:
        logger.debug("No usage snapshot for %s", session_id, exc_info=True)
        return {}
    if not latest:
        return {}
    return {
        "window": int(latest.get("context_window") or 0),
        "prompt_tokens": int(latest.get("prompt_tokens") or 0),
        "cached": int(latest.get("cached_tokens") or 0),
        "is_stale": bool(latest.get("is_stale")),
    }


def live_context_window(agent: Any, llm_override: Any = None) -> int:
    """The window the next call runs against, or 0 when nobody knows it.

    The client's that this chat is on, not the last call's: a /model switch or a fallback changes the size.
    """
    client = llm_override or getattr(agent, "llm", None)
    window = getattr(client, "context_window", None)
    return window if isinstance(window, int) and window > 0 else 0


def profile_context_window(agent: Any, llm_profile: Optional[str]) -> int:
    """The window of the profile a session runs on, or 0 when nobody knows it.

    Where the model can be switched, the choice is kept on the session; agent.llm answers for a model this session may
    not use.
    """
    config = getattr(agent, "system_config", None)
    if not llm_profile or config is None:
        return 0
    try:
        from .config.models import AgentConfig
        from .llm.factory import params_within_window, resolve_llm_config_for_agent

        resolved = resolve_llm_config_for_agent(
            config,
            AgentConfig(llm_profile=llm_profile,
                        llm_params=params_within_window(
                            config, getattr(agent, "agent_config", None), llm_profile)))
        window = resolved.spec.context_window
    except Exception:
        logger.debug("No window for profile %s", llm_profile, exc_info=True)
        return 0
    return window if isinstance(window, int) and window > 0 else 0


def context_breakdown(
    messages: Sequence[Any],
    *,
    system_prompt: str = "",
    tools: Optional[Sequence[Any]] = None,
) -> dict:
    """What fills the context window, in estimated tokens, by kind.

    A provider counts one number per call; its measurement is shown beside these, never mixed in: "measured minus
    estimated" would look exact and carry the error of both.

    *tools* are the schemas the model is handed. The system prompt is the rendered one, with the tool prompt in it.
    """
    from .llm.token_utils import estimate_token_count

    groups: dict[str, list] = {name: [] for name, _ in CONTEXT_KINDS}
    groups["other"] = []
    for message in messages:
        role = message_role(message)
        name = next((n for n, r in CONTEXT_KINDS if r == role), "other")
        groups[name].append(message)

    parts = {name: {"tokens": estimate_token_count(group), "count": len(group)}
             for name, group in groups.items()}
    parts["system_prompt"] = {
        "tokens": (estimate_token_count([{"role": "system", "content": system_prompt}])
                   if system_prompt else 0),
        "count": 1 if system_prompt else 0,
    }
    tool_list = list(tools or [])
    parts["tools"] = {
        "tokens": estimate_token_count([], tools=tool_list) if tool_list else 0,
        "count": len(tool_list),
    }
    for optional in _OPTIONAL_KINDS:
        if not parts[optional]["count"]:
            del parts[optional]
    return {"parts": parts, "total": sum(p["tokens"] for p in parts.values())}


def transcript_markdown(
    messages: Sequence[Any],
    *,
    agent_name: str,
    session_id: str,
    llm: str = "",
) -> str:
    """The conversation as markdown: what was asked, what came back, what ran.

    Tool traffic is condensed to one line each -- a transcript is for reading,
    and a single file_ops_read result can be longer than the conversation
    around it.
    """
    lines = [f"# Chat with {agent_name}", "",
             f"Session `{session_id}`" + (f" -- LLM: {llm}" if llm else ""), ""]
    for message in messages:
        role = message_role(message)
        text = message_text(message).strip()
        if role == "developer" or is_injected_note(message):
            # Not a turn anybody took: the run or a hook putting something in
            # front of the model. A transcript that hides it reads as if the
            # agent knew things nobody told it.
            lines += ["## Note from the run", "", text, ""]
        elif role == "user":
            lines += ["## You", "", text, ""]
        elif role == "assistant":
            if text:
                lines += ["## Agent", "", text, ""]
            for call in tool_calls_of(message):
                name, arguments = tool_call_summary(call)
                lines.append(f"- tool `{name}` {one_line(arguments, 120)}")
        elif role == "tool":
            lines.append(f"  -> {one_line(text, 120)}")
    return "\n".join(lines) + "\n"
