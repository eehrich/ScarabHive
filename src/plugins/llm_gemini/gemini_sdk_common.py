"""Google's SDK as the plugin uses it: imported on first use, its connection options, its answers in the REST shape."""
from __future__ import annotations

import importlib
import os
import re
from typing import Any, Optional

from agent_system.llm.tls import httpx_verify

from .gemini_rest import DEFAULT_BASE_URL


class LazyModule:
    """A module imported on first attribute access: ``google.genai`` costs a second and 90 MB, and most
    agents that are built never call Gemini. Annotations are strings and do not trigger it."""

    def __init__(self, name: str) -> None:
        self._name = name
        self._module = None

    def __getattr__(self, attr: str) -> Any:
        if self._module is None:
            self._module = importlib.import_module(self._name)
        return getattr(self._module, attr)


genai = LazyModule("google.genai")
types = LazyModule("google.genai.types")


def sdk_options(base_url: Optional[str], ssl_verify: Any = True, **more: Any) -> Any:
    """The SDK's ``HttpOptions``, *more* of them included, for a model entry's *base_url*, whose last part
    names the API version."""
    endpoint, version = (base_url or DEFAULT_BASE_URL).rstrip("/"), None
    if endpoint == DEFAULT_BASE_URL and os.environ.get("GOOGLE_GENAI_USE_VERTEXAI", "").strip().lower() in ("true", "1"):
        endpoint = None  # Vertex has a host of its own, which the SDK knows
    elif versioned := re.fullmatch(r"(.+)/(v\d\w*)", endpoint):
        endpoint, version = versioned.groups()
    context = httpx_verify(ssl_verify)
    return types.HttpOptions(
        base_url=f"{endpoint}/" if endpoint else None, api_version=version,
        # `ssl` where the SDK runs on aiohttp, `verify` where on httpx; it drops the one it does not know
        client_args={"verify": context}, async_client_args={"ssl": context, "verify": context}, **more)


def rest_shape(response: Any) -> dict[str, Any]:
    """An SDK response as the REST API writes it, signatures in the standard base64 alphabet."""
    data = response.model_dump(mode="json", by_alias=True, exclude_none=True)
    for candidate in data.get("candidates") or ():
        for part in (candidate.get("content") or {}).get("parts") or ():
            if signature := part.get("thoughtSignature"):
                part["thoughtSignature"] = signature.translate(_STANDARD_ALPHABET)
    return data


_STANDARD_ALPHABET = str.maketrans("-_", "+/")
