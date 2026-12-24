"""Does the chat answer? One short request through the default agent's first LLM profile.

The honest check of a key: what the chat would send, the way an agent builds
its client (create_llm_from_profile). A key that is set can still be refused;
a model whose entry names no key can still find one in its host's variable.
"""
from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional

from agent_system.config.environment import ENV_PLACEHOLDER
from agent_system.config.settings import default_agent_name, get_tool_server_config
from agent_system.llm.factory import close_client, create_llm_from_profile
from agent_system.llm.models import ChatMessage
from agent_system.llm.retry_utils import _status_code
from plugins.llm_common.api_keys import remote_key_var

from . import llm_models
from .status import key_state

#: Long enough for a cold provider, short enough for a panel waiting on it.
PROBE_TIMEOUT = 60.0


def default_chat_profile(config: Any) -> tuple[Optional[str], Optional[str]]:
    """(default agent, its first LLM profile); None where the configuration names none."""
    agent = default_agent_name(config)
    server = get_tool_server_config(agent, config) if agent else None
    agent_config = getattr(server, "agent_config", None) if server else None
    if agent_config is None:
        return agent, None
    return agent, agent_config.default_llm_profile


def chat_key(config: Any, profile: Optional[str]) -> Optional[str]:
    """The key of the model behind *profile* as key_state judges it (``set``, ``missing``, ``placeholder``);
    ``no_model`` where the profile or its model is not configured. A model naming no key is judged by the variable
    its client falls back to for a known remote host (remote_key_var: OPENROUTER_API_KEY for openrouter.ai); None
    where that is not told here -- a local server, or a provider's own default endpoint. Read from *config* as
    loaded: a key saved since counts once the config is reloaded (the Setup panel reloads it)."""
    system = getattr(config, "llm_system", None)
    if system is None or not profile:
        return "no_model"
    entry = system.profiles.get(profile)
    model = system.models.get(entry.model_ref) if entry else None
    if model is None:
        return "no_model"
    api_key = getattr(model, "api_key", None)
    if api_key is not None:
        return key_state(api_key)
    fallback = remote_key_var(getattr(model, "base_url", None))
    return key_state(os.environ.get(fallback)) if fallback else None


def chat_key_name(config: Any, profile: Optional[str]) -> Optional[str]:
    """The variable the chat's key is read from, for the one field the Setup panel's first steps show: the one the
    model's api_key names (through ``extends``, as the files write it), else the one its client falls back to for its
    host (remote_key_var). None where neither is one variable -- no model, a literal key, a local server."""
    system = getattr(config, "llm_system", None)
    if system is None or not profile:
        return None
    entry = system.profiles.get(profile)
    model = system.models.get(entry.model_ref) if entry else None
    if entry is None or model is None:
        return None
    if getattr(model, "api_key", None) is None:
        return remote_key_var(getattr(model, "base_url", None))
    source = getattr(config, "source_path", None)
    if not source:
        return None
    try:
        written = (llm_models.resolved_model(Path(source), entry.model_ref) or {}).get("api_key")
    except Exception:  # a file the loader skips: no field offered, the keys table below still is
        return None
    names = set(ENV_PLACEHOLDER.findall(str(written or "")))
    return names.pop() if len(names) == 1 else None


def runs_as_a_batch(config: Any, profile: str) -> bool:
    system = getattr(config, "llm_system", None)
    if system is None:
        return False
    entry = system.profiles.get(profile)
    model = system.models.get(entry.model_ref) if entry else None
    return getattr(model, "provider", None) == "batch"


async def probe_chat(config: Any, profile: Optional[str] = None,
                     timeout: float = PROBE_TIMEOUT, llm_config: Any = None) -> dict[str, Any]:
    """Send one short request through *profile* (default: the default agent's first) and say how it went.

    The answer text is not returned -- only whether one came, and else the error
    the provider gave, and ``key_refused`` where it answered 401: "User not found." is all some of them say of a
    wrong key. The agent comes from
    *config*; the client is built from *llm_config* where given (the config as the
    API runs now, which a message's own model is built from), else from *config*.
    """
    config, agent_config = (llm_config or config), config
    agent, first = default_chat_profile(agent_config)
    profile = profile or first
    result: dict[str, Any] = {"agent": agent, "profile": profile}
    if not profile:
        return {**result, "ok": False, "error": f"the default agent {agent!r} names no LLM profile"}
    if runs_as_a_batch(config, profile):
        # the batch client queues the request as a real batch job and waits for the batch
        return {**result, "ok": False,
                "error": f"profile {profile!r} runs through the batch queue: a probe would queue a batch job"}
    client = None
    try:
        client = create_llm_from_profile(config, profile)
        result["model"] = getattr(client, "model", None)
        answer = await asyncio.wait_for(
            client.chat([ChatMessage(role="user", content="Answer with the single word OK.")]), timeout)
    except asyncio.TimeoutError:
        return {**result, "ok": False, "error": f"no answer within {timeout:.0f} s"}
    except Exception as error:  # the provider's refusal is the finding, not a crash
        return {**result, "ok": False, "key_refused": _status_code(error) == 401,
                "error": f"{type(error).__name__}: {str(error)[:300]}"}
    finally:
        if client is not None:
            await close_client(client)
    if not (answer or "").strip():
        return {**result, "ok": False, "error": "the model answered with nothing"}
    return {**result, "ok": True}
