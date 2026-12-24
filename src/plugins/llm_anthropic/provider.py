"""The factories of the Anthropic plugin: chat and batch."""
from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

from plugins.llm_common.api_keys import remote_key_var, resolve_api_key
from plugins.llm_common.model_dialects import warn_unwired

from .anthropic_client import AnthropicAsyncClient

#: Anthropic's own endpoint, without the version: the SDK adds it.
ANTHROPIC_URL = "https://api.anthropic.com"
#: The ``output_config.effort`` levels the Messages API takes.
ANTHROPIC_EFFORTS = ("low", "medium", "high", "xhigh", "max")

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.batch.base import BatchProviderClient
    from agent_system.llm.models import LLMClient

logger = logging.getLogger(__name__)


def _api_key(cfg: "LLMModelConfig") -> str:
    """The entry's key; the one from the environment goes to Anthropic only."""
    api_key, endpoint = resolve_api_key(
        cfg.api_key, cfg.base_url, default_base_url=ANTHROPIC_URL, provider="anthropic", local_fallback=False)
    if not api_key:
        raise ValueError(f"provider=anthropic targets {endpoint}: set `api_key:` on the model entry, any text if "
                         "the server asks for none")
    return api_key


def build_anthropic(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    api_key = _api_key(cfg)

    # thinking_level is output_config.effort here. A level Anthropic does not
    # know (an llm_params "*" overlay meant for another provider) is a 400 on
    # every call: dropped, and said so.
    effort = cfg.thinking_level
    if effort and effort not in ANTHROPIC_EFFORTS:
        logger.warning(
            "thinking_level=%s is no Anthropic effort (%s) and is not sent (model=%s).",
            effort, ", ".join(ANTHROPIC_EFFORTS), cfg.model)
        effort = None

    warn_unwired(cfg, provider="anthropic", logger=logger,
                 wired=("reasoning_details_mode", "thinking_request_shape", "enable_prompt_caching"))

    # Only forward temperature when configured: a None would override
    # provider-side defaults.
    temp_kw = {} if cfg.temperature is None else {"temperature": cfg.temperature}
    return AnthropicAsyncClient(
        ssl_verify=ssl_verify,
        model=cfg.model,
        **temp_kw,
        api_key=api_key,
        base_url=cfg.base_url,
        # Set in the entry, not merely present: both fields have model defaults
        # (32768, 120), and truthiness left this route's own unreachable.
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
        api_key = _api_key(cfg)
    except ValueError as error:
        logger.warning("No Anthropic batch for %s: %s", cfg.model, error)
        return None
    from .anthropic_batch import AnthropicBatchClient
    return AnthropicBatchClient(api_key, ssl_verify=ssl_verify)


PROVIDERS = {"anthropic": build_anthropic}
BATCH_BACKENDS = {"anthropic": make_batch_backend}
