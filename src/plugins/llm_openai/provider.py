"""Provider factory for the official OpenAI SDK client, and its batch backend."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

from plugins.llm_common.api_keys import resolve_api_key
from plugins.llm_common.model_dialects import warn_unwired

from .openai_client import OpenAIAsyncClient

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.batch.base import BatchProviderClient
    from agent_system.llm.models import LLMClient

logger = logging.getLogger(__name__)


def build_openai(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    warn_unwired(cfg, provider="openai", wired=("modalities",), logger=logger)
    # The key follows the endpoint: OpenAI's must not go to a gateway the entry names.
    api_key, base_url = resolve_api_key(
        cfg.api_key, cfg.base_url,
        default_base_url="https://api.openai.com/v1",
        provider="openai")

    default_extra: Dict[str, Any] = {}
    if cfg.temperature is not None:
        default_extra["temperature"] = cfg.temperature
    if cfg.modalities:
        default_extra["modalities"] = cfg.modalities

    if cfg.thinking_level or cfg.thinking_budget or cfg.include_thoughts:
        logger.warning(
            "thinking_level/thinking_budget/include_thoughts are not "
            "wired for provider=openai (SDK client) and will be "
            "ignored (model=%s) — switch the profile to openai_httpx "
            "or openai_responses.",
            cfg.model,
        )

    if cfg.prompt_cache_key or cfg.prompt_cache_mode:
        logger.warning(
            "prompt_cache_key/prompt_cache_mode are not wired for "
            "provider=openai (SDK client) and will be ignored (model=%s) "
            "— switch the profile to openai_httpx or openai_responses.",
            cfg.model,
        )

    return OpenAIAsyncClient(
        model=cfg.model,
        api_key=api_key,
        base_url=base_url,
        timeout=float(cfg.request_timeout) if cfg.request_timeout else None,
        verify=ssl_verify,
        context_window=cfg.context_window,
        capabilities=cfg.capabilities,
        max_tokens=cfg.max_tokens,
        default_extra=default_extra if default_extra else None,
    )


def make_batch_backend(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> Optional["BatchProviderClient"]:
    """The backend of llm_openai_compat, which owns the batch API, where it is installed."""
    from agent_system.llm import registry

    delegate = registry.get_batch_backend("openai_httpx")
    if delegate is None:
        raise ImportError("batch_provider=openai needs the llm_openai_compat plugin, which is not installed")
    return delegate(cfg, ssl_verify=ssl_verify)


PROVIDERS = {"openai": build_openai}
BATCH_BACKENDS = {"openai": make_batch_backend}
