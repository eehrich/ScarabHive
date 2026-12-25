"""The factories of the Anthropic plugin: chat and batch."""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from plugins.llm_common.api_keys import remote_key_var, resolve_api_key
from plugins.llm_common.model_dialects import warn_unwired

from .anthropic_client import ANTHROPIC_URL, AnthropicAsyncClient

#: The ``output_config.effort`` levels the Messages API takes.
ANTHROPIC_EFFORTS = ("low", "medium", "high", "xhigh", "max")

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.batch.base import BatchProviderClient
    from agent_system.llm.models import LLMClient

logger = logging.getLogger(__name__)


def _api_key(cfg: "LLMModelConfig") -> tuple[str, str]:
    """The entry's (key, endpoint); the key from the environment goes to Anthropic only."""
    api_key, endpoint = resolve_api_key(
        cfg.api_key, cfg.base_url, default_base_url=ANTHROPIC_URL, provider="anthropic", local_fallback=False)
    if not api_key:
        raise ValueError(f"provider=anthropic targets {endpoint}: set `api_key:` on the model entry, any text if "
                         "the server asks for none")
    return api_key, endpoint


def build_anthropic(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    api_key, endpoint = _api_key(cfg)

    # A level Anthropic does not know, set for a whole fallback chain, would be refused in every call.
    effort = cfg.thinking_level
    if effort and effort not in ANTHROPIC_EFFORTS:
        logger.warning(
            "thinking_level=%s is no Anthropic effort (%s) and is not sent (model=%s).",
            effort, ", ".join(ANTHROPIC_EFFORTS), cfg.model)
        effort = None

    warn_unwired(cfg, provider="anthropic", logger=logger,
                 wired=("reasoning_details_mode", "thinking_request_shape", "enable_prompt_caching"))

    return AnthropicAsyncClient(
        ssl_verify=ssl_verify,
        model=cfg.model,
        temperature=cfg.temperature,
        api_key=api_key,
        # The entry's own key goes where the client's ANTHROPIC_BASE_URL says; the environment's only to its endpoint.
        base_url=cfg.base_url or (None if cfg.api_key else endpoint),
        # Both fields have defaults of their own, so only what the entry sets counts.
        context_window=(cfg.context_window if "context_window" in cfg.model_fields_set
                        and cfg.context_window else 200000),
        request_timeout=(cfg.request_timeout if "request_timeout" in cfg.model_fields_set
                         and cfg.request_timeout else 180),
        max_retries=3,
        max_tokens=cfg.max_tokens or 8192,
        include_thinking=cfg.include_thoughts or False,
        thinking_budget=cfg.thinking_budget,
        enable_prompt_caching=(cfg.enable_prompt_caching
                               if cfg.enable_prompt_caching is not None else True),
        prompt_cache_mode=cfg.prompt_cache_mode,
        prompt_cache_ttl=cfg.prompt_cache_ttl,
        reasoning_details_mode=cfg.reasoning_details_mode,
        thinking_request_shape=cfg.thinking_request_shape,
        thinking_level=effort,  # output_config.effort
        capabilities=cfg.capabilities,
    )


def make_batch_backend(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> Optional["BatchProviderClient"]:
    """The batch backend of an entry; None when it has no key for Anthropic."""
    if remote_key_var(cfg.base_url or ANTHROPIC_URL) != "ANTHROPIC_API_KEY":
        logger.warning("No Anthropic batch for %s: the batch API is asked at Anthropic, not at the entry's base_url",
                       cfg.model)
        return None
    try:
        api_key, _ = _api_key(cfg)
    except ValueError as error:
        logger.warning("No Anthropic batch for %s: %s", cfg.model, error)
        return None
    from .anthropic_batch import AnthropicBatchClient
    return AnthropicBatchClient(api_key, ssl_verify=ssl_verify)


PROVIDERS = {"anthropic": build_anthropic}
BATCH_BACKENDS = {"anthropic": make_batch_backend}
