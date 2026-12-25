"""The factories of the Gemini plugin: chat over HTTP and over Google's SDK, batch, speech, images."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

from plugins.llm_common.model_dialects import warn_unwired

from .gemini_rest import resolve_gemini_key, targets_google

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.batch.base import BatchProviderClient
    from agent_system.llm.models import LLMClient


logger = logging.getLogger(__name__)


def _common_kwargs(cfg: "LLMModelConfig", ssl_verify: Optional[bool],
                   *, allow_vertex_adc: bool = False) -> Dict[str, Any]:
    api_key, base_url = resolve_gemini_key(cfg.api_key, cfg.base_url, cfg.provider, allow_vertex_adc=allow_vertex_adc)
    kwargs: Dict[str, Any] = dict(
        model=cfg.model,
        api_key=api_key,
        base_url=base_url,
        context_window=cfg.context_window or 200000,
        # The read timeout unless httpx_timeouts names one. The field has a model default (120),
        # so only one the entry sets counts.
        request_timeout=(cfg.request_timeout if "request_timeout" in cfg.model_fields_set
                         and cfg.request_timeout else 180),
        ssl_verify=ssl_verify if ssl_verify is not None else True,
        # exclude_unset: a full dump would carry the model's default read over request_timeout
        httpx_timeouts=(cfg.httpx_timeouts.model_dump(exclude_unset=True)
                        if cfg.httpx_timeouts else None),
        parallel_tool_calls=cfg.parallel_tool_calls,
        include_thoughts=cfg.include_thoughts,
        thinking_budget=cfg.thinking_budget,
        thinking_level=cfg.thinking_level,
        max_tokens=cfg.max_tokens,
        safety_settings=cfg.safety_settings,
        capabilities=cfg.capabilities,
    )
    if cfg.temperature is not None:
        kwargs["temperature"] = cfg.temperature
    return kwargs


def build_gemini(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    warn_unwired(cfg, provider="gemini", wired=(), logger=logger)
    from .gemini_client import GeminiClient
    return GeminiClient(**_common_kwargs(cfg, ssl_verify))


def build_gemini_sdk(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    warn_unwired(cfg, provider="gemini_sdk", wired=(), logger=logger)
    from .gemini_sdk_client import GeminiSDKClient
    return GeminiSDKClient(max_retries=3, **_common_kwargs(cfg, ssl_verify, allow_vertex_adc=True))


def make_batch_backend(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> Optional["BatchProviderClient"]:
    """The batch backend of an entry; None when it has no key for Google."""
    if not targets_google(cfg.base_url):
        logger.warning("No Gemini batch for %s: the batch API is asked at Google, not at the entry's base_url",
                       cfg.model)
        return None
    try:
        api_key, base_url = resolve_gemini_key(cfg.api_key, cfg.base_url, cfg.provider)
    except ValueError as error:
        logger.warning("No Gemini batch for %s: %s", cfg.model, error)
        return None
    from .gemini_batch import GeminiBatchClient
    return GeminiBatchClient(api_key, base_url, ssl_verify=ssl_verify if ssl_verify is not None else True)


def build_gemini_tts(cfg, ssl_verify: Optional[bool] = None):
    """Speech factory (manifest key provides_tts)."""
    from .gemini_tts_client import build_gemini_tts as _build
    return _build(cfg, ssl_verify=ssl_verify)


def build_gemini_image(cfg, ssl_verify: Optional[bool] = None):
    """Image generation factory (manifest key provides_image)."""
    from .gemini_image_client import build_gemini_image as _build
    return _build(cfg, ssl_verify=ssl_verify)


PROVIDERS = {"gemini": build_gemini, "gemini_sdk": build_gemini_sdk}
BATCH_BACKENDS = {"gemini": make_batch_backend}
TTS_PROVIDERS = {"gemini_tts": build_gemini_tts}
IMAGE_PROVIDERS = {"gemini_image": build_gemini_image}
