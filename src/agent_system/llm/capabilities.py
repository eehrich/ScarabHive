"""Which inputs a model accepts, and the gate that asks before attaching them.

The capability table is built from the merged configuration; nothing here is
hardcoded per model. Bootstrap (InitializationService) builds it from the
process's LIVE config and a config reload rebuilds it. A process that never
bootstrapped (a test, a tool script) has no table: nothing is refused there
unless it calls ``init_capabilities_registry`` itself.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Optional
from enum import Enum
import logging
from pathlib import Path

from ..config.models import ModelCapabilitiesConfig

if TYPE_CHECKING:
    from ..config.models import AgentSystemConfig

logger = logging.getLogger(__name__)

_capabilities_registry: dict[str, "ModelCapabilities"] = {}

#: What ensure_model_supports reads. Two config entries may share a provider's model string; they are ambiguous only
#: where they differ in one of these.
_INPUT_FLAGS = ("image_input", "audio_input", "video_input")


class ModelCapability(str, Enum):
    """Enum of supported LLM capabilities."""
    TOOLS = "tools"
    FUNCTION_CALLING = "function_calling"
    IMAGE_INPUT = "image_input"
    AUDIO_INPUT = "audio_input"
    VIDEO_INPUT = "video_input"
    STREAMING = "streaming"
    JSON_MODE = "json_mode"
    STRUCTURED_OUTPUT = "structured_output"


class ModelCapabilities(ModelCapabilitiesConfig):
    """The capability set of a model: the config class plus its one query."""

    def has_capability(self, capability: "ModelCapability | str") -> bool:
        if isinstance(capability, str):
            capability = ModelCapability(capability)
        return bool(getattr(self, capability.value, False))


def load_capabilities_from_config(
    config_path: Optional[str | Path] = None, *,
    config: Optional["AgentSystemConfig"] = None,
) -> dict[str, ModelCapabilities]:
    """Build the registry from the merged configuration.

    ``config`` is the configuration the process runs on; nothing is read then. Without it the one at ``config_path``
    (None: the default path) is loaded with its includes, since models and what they inherit are spread over them.
    """
    if config is None:
        try:
            from agent_system.config import load_settings
            config = load_settings(str(config_path)) if config_path else load_settings()
        except Exception as e:
            logger.error("Capabilities registry stays empty: the merged "
                         "configuration could not be loaded (%s)", e)
            return {}

    models = getattr(getattr(config, "llm_system", None), "models", None) or {}
    out: dict[str, ModelCapabilities] = {}
    aliases: list[tuple[str, str, ModelCapabilities]] = []
    for name, model in models.items():
        declared = getattr(model, "capabilities", None)
        caps = (ModelCapabilities.model_validate(declared.model_dump())
                if declared is not None else ModelCapabilities())
        out[name] = caps
        actual = getattr(model, "model", None)
        if actual and actual != name:
            aliases.append((actual, name, caps))

    # A model is also reachable by its provider's model string. In a second pass, because an entry of that name
    # outranks another entry's model string.
    alias_owner: dict[str, str] = {}
    ambiguous: set[str] = set()
    for actual, name, caps in aliases:
        if actual in models:
            continue
        owner = alias_owner.get(actual)
        if owner is None:
            alias_owner[actual] = name
            out[actual] = caps
        elif _inputs_of(out[actual]) != _inputs_of(caps):
            # The order in the config would decide the gate's answer, so there is none.
            ambiguous.add(actual)
            logger.warning("'%s' is claimed by '%s' and '%s' with different "
                           "input capabilities — attachments to it stay "
                           "unchecked", actual, owner, name)
    for actual in ambiguous:
        out.pop(actual, None)
    logger.info("Loaded capabilities for %d models", len(out))
    return out


def _inputs_of(caps: "ModelCapabilities") -> tuple[bool, ...]:
    return tuple(bool(getattr(caps, f, False)) for f in _INPUT_FLAGS)


def init_capabilities_registry(
    config_path: Optional[str | Path] = None, *,
    config: Optional["AgentSystemConfig"] = None,
) -> None:
    """(Re)build the process-wide registry, from the live ``config`` where the process has one: a load by path
    puts config/*.env into the environment and drops the plugin caches.
    """
    global _capabilities_registry
    _capabilities_registry = (load_capabilities_from_config(config=config)
                              if config is not None
                              else load_capabilities_from_config(config_path))


def capability_model_name(llm_override: object, agent: object) -> Optional[str]:
    """The model the attachments will reach, for every entry point: the override of this request, else the agent's."""
    model = getattr(llm_override, "model", None)
    return model or getattr(getattr(agent, "llm", None), "model", None)


def ensure_model_supports(model_name: Optional[str], *, images: int = 0,
                          audio: int = 0, video: int = 0) -> Optional[str]:
    """Check a model against the attachments it is about to receive.

    Returns an error message, or None when the model can take them. Every
    entry point that attaches media asks; without it the refusal comes from the
    provider, late and unspecific.

    An unknown model name yields None: the registry is not complete enough to
    veto a request over a name it has never seen, and empty without a bootstrap.
    """
    if not model_name:
        return None
    caps = _capabilities_registry.get(model_name)
    if caps is None:
        logger.warning("No capabilities known for '%s' — attachments pass "
                       "unchecked", model_name)
        return None
    for count, flag in ((images, ModelCapability.IMAGE_INPUT),
                        (audio, ModelCapability.AUDIO_INPUT),
                        (video, ModelCapability.VIDEO_INPUT)):
        if count and not caps.has_capability(flag):
            return (f"Model '{model_name}' does not support {flag.value} "
                    f"({count} attachment(s) given)")
    return None
