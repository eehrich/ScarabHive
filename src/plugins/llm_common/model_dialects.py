"""What an endpoint accepts, as its model entry declares it: the values of each key and what they mean.

A client knows no model names. An unknown value raises when the client is built, not at its first request.
"""

from __future__ import annotations

from typing import Any, Callable, Optional, Sequence

from agent_system.llm.cache_key import (
    MARKER_STYLE_ANTHROPIC,
    MARKER_STYLE_NONE,
    MARKER_STYLE_OPENAI,
    cache_life_minutes,
)

from plugins.llm_common.schema_sanitize import sanitize_schema_for_gemini

#: ``tool_schema_dialect`` -> what brings a tool's parameter schema into the shape the endpoint accepts; None sends it
#: as it is. A new dialect is one line here and no branch in any client.
DIALECT_JSON_SCHEMA = "json_schema"
DIALECT_GEMINI_FUNCTION_DECLARATIONS = "gemini_function_declarations"
TOOL_SCHEMA_SANITIZERS: dict[str, Optional[Callable[[dict], dict]]] = {
    DIALECT_JSON_SCHEMA: None,
    DIALECT_GEMINI_FUNCTION_DECLARATIONS: sanitize_schema_for_gemini,
}
TOOL_SCHEMA_DIALECTS = tuple(TOOL_SCHEMA_SANITIZERS)

#: ``reasoning_details_mode``: how many of the stored reasoning blocks go back to the model.
REASONING_DETAILS_MODES = ("keep_last", "keep_all", "strip")

#: ``thinking_request_shape``: how Anthropic's API wants thinking asked for; it refuses the wrong shape with a 400.
THINKING_REQUEST_SHAPES = ("budget", "adaptive")

#: ``assistant_reasoning_field``: where an assistant message carries its thinking besides ``reasoning_details``.
ASSISTANT_REASONING_FIELDS = ("omit", "reasoning_content")

#: ``prompt_cache_marker_style``: which cache marker the endpoint reads.
MARKER_STYLES = (MARKER_STYLE_OPENAI, MARKER_STYLE_ANTHROPIC, MARKER_STYLE_NONE)


def declared_choice(value: Optional[str], *, default: Optional[str],
                    allowed: Sequence[str], field: str, model: str) -> Optional[str]:
    """*value*, or *default* when it is unset; raises for one that is not *allowed*."""
    if value is None:
        return default
    if value not in allowed:
        raise ValueError(
            f"{field}={value!r} is not a declared value for model {model!r} — "
            f"expected one of {list(allowed)}")
    return value


def tool_schema_sanitizer(dialect: str) -> Optional[Callable[[dict], dict]]:
    """What a tool's parameter schema goes through for *dialect*; None when it goes as it is."""
    return TOOL_SCHEMA_SANITIZERS[dialect]


def resolve_tool_schema_dialect(value: Optional[str], *, model: str,
                                default: str = DIALECT_JSON_SCHEMA) -> str:
    """Declared tool-schema dialect, or the plain-endpoint default."""
    return declared_choice(value, default=default, allowed=TOOL_SCHEMA_DIALECTS,
                           field="tool_schema_dialect", model=model)


def resolve_reasoning_details_mode(value: Optional[str], *, model: str,
                                   default: str) -> str:
    """The declared mode, or the route's own *default*: a thought signature on the chat route counts for the current
    turn alone (``keep_last``), a chain of replayed items (Responses, Anthropic) breaks without its older ones."""
    return declared_choice(value, default=default, allowed=REASONING_DETAILS_MODES,
                           field="reasoning_details_mode", model=model)


def resolve_thinking_request_shape(value: Optional[str], *, model: str,
                                   default: str = "adaptive") -> str:
    """The declared shape, else adaptive: current Claude models refuse a budget, an older one declares ``budget``."""
    return declared_choice(value, default=default, allowed=THINKING_REQUEST_SHAPES,
                           field="thinking_request_shape", model=model)


#: The keys of a model entry that only some routes know. A factory names those it wires, and the rest is warned about:
#: a key that a factory forgets is loud.
ROUTE_KEYS = ("tool_schema_dialect", "assistant_reasoning_field", "reasoning_details_mode", "thinking_request_shape",
              "stream_silence_timeout", "provider_affinity_minutes", "provider_routing", "plugins", "service_tier",
              "prompt_cache_options", "enable_prompt_caching", "safety_identifier", "modalities")


def affinity_minutes(config: Any, *, sends_anthropic_markers: bool) -> Optional[float]:
    """The backend pin's window: the entry's own, else as long as its prompt cache lives.

    *sends_anthropic_markers*: whether the client stamps prompt_cache_ttl on its cache markers. None leaves the core's
    default window.
    """
    own = getattr(config, "provider_affinity_minutes", None)
    return own if own is not None else cache_life_minutes(
        config, sends_anthropic_markers=sends_anthropic_markers)


def warn_unwired(config: Any, *, provider: str, wired: Sequence[str], logger: Any) -> None:
    """Say which keys the entry sets for nothing: this route does not know them. An empty value only takes back one the
    entry inherits."""
    for field in ROUTE_KEYS:
        if field in wired:
            continue
        if getattr(config, field, None) not in (None, [], {}):
            logger.warning(
                "%s is not wired for provider=%s and will be ignored (model=%s).",
                field, provider, getattr(config, "model", "?"))


def _role(message: Any) -> Any:
    return message.get("role") if isinstance(message, dict) else getattr(message, "role", None)


def reasoning_replay_flags(messages: Sequence[Any], mode: str) -> list[bool]:
    """Per message, whether its stored reasoning may go back to the model: that of every assistant message
    (``keep_all``), of the last one (``keep_last``) or of none (``strip``)."""
    flags = [_role(m) == "assistant" for m in messages]
    if mode == "keep_all":
        return flags
    if mode == "strip":
        return [False] * len(flags)
    last = max((i for i, is_assistant in enumerate(flags) if is_assistant), default=-1)
    return [i == last for i in range(len(flags))]
