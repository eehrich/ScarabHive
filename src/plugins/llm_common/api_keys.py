"""The API key follows the endpoint, not the provider's name.

A model entry may name any host. A key from the environment goes only to a host this module names for it, or to a local
one; every other needs its own ``api_key:``, or a secret would reach a third party.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from typing import Optional
from urllib.parse import urlparse

import httpx

#: Hostname (or parent domain) -> the environment variable that serves it. Compared with the parsed hostname: a path may
#: name another host.
_HOST_KEYS = {
    "openrouter.ai": "OPENROUTER_API_KEY",
    "api.openai.com": "OPENAI_API_KEY",
    "api.anthropic.com": "ANTHROPIC_API_KEY",
    # the variable TypeSafe's own SDKs read (decision models, llm_decisions)
    "api.typesafe.ai": "TYPESAFE_API_KEY",
    "elevenlabs.io": "ELEVENLABS_API_KEY",
}
#: A local server of the OpenAI format (LM Studio, vLLM, llama.cpp) usually ignores the key, and it stays in the network.
_LOCAL_KEY_VAR = "OPENAI_API_KEY"


def _hostname(url: Optional[str]) -> str:
    """The host as the client will connect to it: httpx reads some signs as a dot. "" without one."""
    try:
        return httpx.URL(url or "").host.lower()
    except (httpx.InvalidURL, UnicodeError):  # the second for a name IDNA does not allow
        return ""


#: IPv6 "local" is spelled out: ``is_private`` also covers 6to4 (2002::/16)
#: and Teredo (2001::/32), which embed a PUBLIC v4 address and route there.
_LOCAL_V6 = (ipaddress.ip_network("fc00::/7"), ipaddress.ip_network("fe80::/10"))


def _ip_is_local(address: "ipaddress.IPv4Address | ipaddress.IPv6Address") -> bool:
    if address.version == 6:
        if address.ipv4_mapped is not None:
            return _ip_is_local(address.ipv4_mapped)
        return address.is_loopback or any(address in net for net in _LOCAL_V6)
    return address.is_loopback or address.is_private


def _is_local(hostname: str) -> bool:
    # Before the rule for names without a dot: an IPv6 address has none. 100.64.0.0/10 (a carrier's) is not local.
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        pass
    else:
        return _ip_is_local(address)
    # The resolver also reads "134744072" or "0x08080808" as 8.8.8.8.
    try:
        return _ip_is_local(ipaddress.ip_address(socket.inet_aton(hostname)))
    except (OSError, ValueError):
        pass
    # A name without a dot is no public one: "localhost", a container's service, a machine of the LAN.
    return "." not in hostname or hostname == "host.docker.internal" \
        or hostname.endswith(".local")


def key_var_for(base_url: str) -> Optional[str]:
    """Environment variable that serves this endpoint, or None if none does."""
    hostname = _hostname(base_url)
    if not hostname:
        return None
    return remote_key_var(base_url) or (_LOCAL_KEY_VAR if _is_local(hostname) else None)


def remote_key_var(base_url: Optional[str]) -> Optional[str]:
    """The variable resolve_api_key falls back to for a known remote host (openrouter.ai, ...); None for a local one,
    whose need of a key depends on the client, and for a host no variable serves."""
    hostname = _hostname(base_url)
    for host, var in _HOST_KEYS.items():
        if hostname == host or hostname.endswith("." + host):
            return var
    return None


def targets_openai(base_url: Optional[str]) -> bool:
    """True when ``base_url`` is unset (the OpenAI default) or names api.openai.com or a region of it.

    For the callers that always talk to OpenAI (the Batch API): whether an entry's ``api_key`` may go there.
    """
    if not (base_url or "").strip():
        return True
    return f".{_hostname(base_url)}".endswith(".api.openai.com")


def shown_url(url: str) -> str:
    """The url for an error message: a password in its userinfo is a secret too."""
    parts = urlparse(url)
    if parts.password is None:
        return url
    return parts._replace(netloc=parts.netloc.rpartition("@")[2]).geturl()


def clean_key(key: Optional[str], name: str) -> str:
    """*key* without the space around it. One with a control character or a sign beyond ASCII fails here, by its *name*:
    the HTTP client would quote it whole in its error."""
    key = (key or "").strip()
    if not (key.isascii() and key.isprintable()):
        raise ValueError(f"{name} holds a character that no HTTP header can carry (a line break inside it?)")
    return key


def resolve_api_key(
    api_key: Optional[str], base_url: Optional[str], *,
    default_base_url: str, provider: str, local_fallback: bool = True,
) -> tuple[str, str]:
    """``(api_key, effective_base_url)`` for a client: the entry's own key, else the one the endpoint's variable holds.

    Raises ValueError without one, or for a key no header can carry. ``local_fallback=False`` is for a client of another
    format than OpenAI's: its local endpoint gets ``""``, and the caller sends no Authorization.
    """
    effective_url = base_url or default_base_url
    api_key = clean_key(api_key, f"api_key of the model entry (provider={provider})")
    if api_key:
        return api_key, effective_url
    hostname = _hostname(effective_url)
    # A url without a scheme has no hostname, and "" would pass as local.
    if not local_fallback and hostname and _is_local(hostname):
        return "", effective_url
    wanted = key_var_for(effective_url)
    if wanted is None:
        raise ValueError(
            f"provider={provider} targets {shown_url(effective_url)}, and no environment "
            f"variable is configured for that host — set `api_key:` on the "
            f"model entry (e.g. api_key: ${{YOUR_PROVIDER_API_KEY}}). Falling "
            f"back to {_LOCAL_KEY_VAR} would send that secret there.")
    key = clean_key(os.getenv(wanted), wanted)
    if not key:
        raise ValueError(
            f"{wanted} is required when provider={provider} targets "
            f"{shown_url(effective_url)}")
    return key, effective_url
