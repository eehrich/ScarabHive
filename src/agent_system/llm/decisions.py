"""Decision models — resolve a configured profile to a ready client.

A decision model answers NAMED QUESTIONS about a piece of content with a typed
value and a probability: no message list, no prose, no tool calls. The clients
live in plugins under ``src/plugins/`` and declare ``provides_decisions``
in their manifest; dispatch goes through ``registry.build_decisions_client``,
the same seam the TTS clients use.

Only the profile lookup lives here; the question types and the answer's shape are
the provider plugin's business.
"""
from __future__ import annotations

from typing import Any, Optional

from agent_system.llm.factory import client_fingerprint, profile_model
from agent_system.llm.tls import network_ssl_verify

__all__ = ["create_decisions_from_profile", "decision_fingerprint"]


def _decision_model(config: Any, decision_profile: Optional[str] = None) -> Any:
    """The decision model config *decision_profile* names (None: the default profile). ValueError when the
    profile or its model is not configured."""
    if decision_profile is None and config.llm_system:
        decision_profile = config.llm_system.default_decision_profile
        if not decision_profile:
            raise ValueError(
                "No decision profile given and llm_system."
                "default_decision_profile is not set. Available: "
                f"{sorted(config.llm_system.decision_profiles)}"
            )
    return profile_model(config, "Decision", decision_profile)


def create_decisions_from_profile(
    config: Any,
    decision_profile: Optional[str] = None,
) -> Any:
    """The decisions client of a profile in ``config.llm_system.decision_profiles``, built by its provider plugin.

    Without a name the configured ``default_decision_profile`` decides; a caller that cares which model judges its
    content names one. ValueError for a profile or model that is not configured.
    """
    # Imported late, so that a test can replace the registry's function.
    from agent_system.llm import registry

    return registry.build_decisions_client(_decision_model(config, decision_profile),
                                           ssl_verify=network_ssl_verify(config))


def decision_fingerprint(config: Any, decision_profile: Optional[str] = None, _params: Any = None) -> str:
    """The ``fingerprint`` of ``llm.factory.ProfileClients`` for decisions clients."""
    return client_fingerprint(config, _decision_model(config, decision_profile))
