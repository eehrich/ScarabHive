"""Registry entrypoint: the factories behind this plugin's ``provides_decisions``.

One client for one wire; the factories differ in the ``Host`` they hand it. No ``PROVIDERS``: nothing
here serves ``chat()``.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from agent_system.config.models import DecisionModelConfig

    from .system_one import Host


def _build(cfg: "DecisionModelConfig", host: "Host", ssl_verify: Optional[bool]):
    """Imported late: a process that only chats never loads this client."""
    from .system_one import DecisionsClient

    return DecisionsClient(
        model=cfg.model,
        api_key=cfg.api_key,
        url=cfg.url,
        request_timeout=cfg.request_timeout,
        max_retries=cfg.max_retries,
        host=host,
        ssl_verify=ssl_verify,
    )


def build_openrouter_decisions(cfg: "DecisionModelConfig", ssl_verify: Optional[bool] = None):
    """OpenRouter's Decisions API (manifest key provides_decisions)."""
    from .system_one import OPENROUTER

    return _build(cfg, OPENROUTER, ssl_verify)


def build_systemone_decisions(cfg: "DecisionModelConfig", ssl_verify: Optional[bool] = None):
    """TypeSafe's own ``/v1/systemone`` -- and a local laya-serve, given its url."""
    from .system_one import SYSTEM_ONE

    return _build(cfg, SYSTEM_ONE, ssl_verify)


def build_ollama_decisions(cfg: "DecisionModelConfig", ssl_verify: Optional[bool] = None):
    """A local Ollama's ``/v1/systemone`` (0.35+: nimble, tev1)."""
    from .system_one import OLLAMA

    return _build(cfg, OLLAMA, ssl_verify)


DECISION_PROVIDERS = {
    "openrouter_decisions": build_openrouter_decisions,
    "systemone_decisions": build_systemone_decisions,
    "ollama_decisions": build_ollama_decisions,
}
