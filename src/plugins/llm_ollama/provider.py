"""The factory of the Ollama provider: the native client, or llm_openai's on Ollama's ``/v1``."""
from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

from agent_system.config.models import ModelCapabilitiesConfig
from plugins.llm_common.model_dialects import ROUTE_KEYS, warn_unwired

from .ollama_client import OllamaNativeAsyncClient

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig
    from agent_system.llm.models import LLMClient

logger = logging.getLogger(__name__)

# thinking_level -> /api/chat `think`. Ollama knows three levels; "none" is the
# switch-off for hybrid models (qwen3 & co.), the rest clamps to the nearest.
_THINK = {"none": False, "minimal": "low", "low": "low", "medium": "medium",
          "high": "high", "xhigh": "high", "max": "high"}


def _think(cfg: "LLMModelConfig") -> Any:
    if cfg.thinking_level:
        return _THINK[cfg.thinking_level]
    return cfg.include_thoughts  # None leaves it to the model


def _without_developer_role(capabilities: Optional[ModelCapabilitiesConfig]) -> ModelCapabilitiesConfig:
    """Developer notes as system turns unless the entry says otherwise: a chat template drops a role it does not know."""
    capabilities = capabilities or ModelCapabilitiesConfig(image_input=True)   # none declared: images are sent
    return capabilities.model_copy(update={"developer_role": capabilities.developer_role or "system"})


def build_ollama(cfg: "LLMModelConfig", ssl_verify: Optional[bool] = None) -> "LLMClient":
    mode = (cfg.ollama_mode or "openai_compat").lower()
    warn_unwired(cfg, provider="ollama",
                 wired=("reasoning_details_mode",) if mode == "native" else (),
                 logger=logger)

    if mode == "native":
        if cfg.thinking_budget:
            logger.warning(
                "thinking_budget is ignored for provider=ollama (model=%s); "
                "use thinking_level.", cfg.model)
        options: Dict[str, Any] = {}
        if cfg.context_window:
            options["num_ctx"] = cfg.context_window
        if cfg.temperature is not None:
            options["temperature"] = cfg.temperature
        if cfg.max_tokens:
            options["num_predict"] = cfg.max_tokens
        return OllamaNativeAsyncClient(
            model=cfg.model,
            base_url=cfg.base_url,
            options=options or None,
            timeout=float(cfg.request_timeout) if cfg.request_timeout else None,
            verify=ssl_verify,
            context_window=cfg.context_window,
            capabilities=cfg.capabilities,
            think=_think(cfg),
            reasoning_details_mode=cfg.reasoning_details_mode,
        )

    # openai_compat mode: the openai provider on Ollama's /v1. What that endpoint does not take is cleared, so
    # that the openai factory neither wires it nor warns about it.
    if cfg.thinking_level or cfg.thinking_budget or cfg.include_thoughts is not None:
        logger.warning(
            "thinking_level/thinking_budget/include_thoughts are ignored for "
            "provider=ollama in openai_compat mode (model=%s); ollama_mode: "
            "native honours thinking_level.", cfg.model)
    if cfg.prompt_cache_key:
        logger.warning(
            "prompt_cache_key is ignored for provider=ollama (model=%s).",
            cfg.model,
        )
    base = cfg.base_url.rstrip("/") if cfg.base_url else "http://127.0.0.1:11434/v1"
    delegated = cfg.model_copy(update={
        "provider": "openai",
        "api_key": cfg.api_key or "ollama",
        "base_url": base,
        "thinking_level": None,
        "thinking_budget": None,
        "include_thoughts": None,
        "prompt_cache_key": None,
        "prompt_cache_mode": None,
        "capabilities": _without_developer_role(cfg.capabilities),
        **dict.fromkeys(ROUTE_KEYS),  # warned about above, under this provider's name
    })
    # get_provider, not build_client: a test that replaces build_client still gets the real inner client.
    from agent_system.llm.registry import get_provider
    return get_provider("openai")(delegated, ssl_verify=ssl_verify)


PROVIDERS = {"ollama": build_ollama}
