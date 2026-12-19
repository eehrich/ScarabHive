"""What the context_usage_tracker counted for a session, if that plugin runs."""

from __future__ import annotations

import logging
from typing import Any

from agent_system.plugins.tool_adapter import plugin_tool_registry

logger = logging.getLogger(__name__)


def _usage_tracker() -> Any:
    """The context_usage_tracker's tracker, None without one -- through the plugin registry, by instance name
    (``agent.system_config.tool_registry``, asked before, is an attribute no config carries)."""
    return getattr(plugin_tool_registry.get_plugin("context_usage_tracker"), "tracker", None)


def _client_model(llm: Any) -> str:
    """The model string the usage tracker records for a call through ``llm``."""
    model = getattr(llm, "model", None) or getattr(llm, "model_name", "")
    return model if isinstance(model, str) else ""


def _provider_count(latest: dict | None, model: str) -> int:
    """The provider's prompt count of the session's last call, 0 where it does not hold for this one.

    Not when stale (measured before a summary or a compaction), and not when another model counted it -- a
    fallback or an account switch: another tokenizer, its count is not this model's (1.5x apart measured).
    The estimate stands then."""
    if not latest or latest.get("is_stale"):
        return 0
    counted_by = latest.get("model") or ""
    if model and counted_by and counted_by != model:
        return 0
    return latest.get("prompt_tokens", 0) or 0
