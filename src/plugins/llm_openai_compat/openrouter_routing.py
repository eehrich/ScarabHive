"""OpenRouter provider routing, slug catalogue, hard backend pinning, and price-wish helpers.

Shared by the HTTPX chat-completions client, the OpenAI Responses client, and the
OpenRouter SDK client.
"""

from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

import httpx

logger = logging.getLogger(__name__)


def openrouter_routing_info(response_data: dict) -> Optional[dict]:
    """Which backend actually answered — from ``openrouter_metadata``.

    The gateway only sends that block when the request carried
    ``X-OpenRouter-Metadata: enabled``; without the header there is nothing
    in the response that names the backend on the Responses route (the chat
    route also has a plain top-level ``provider``, used here as a fallback).

    Deliberately NOT a verdict on whether ``provider_routing.order`` held:
    the config names gateway SLUGS while the metadata reports DISPLAY names,
    and only the gateway's provider list translates between them (see
    routing_pinned_to_last_backend) — a naive comparison would cry wolf on
    exactly the entries that are pinned hardest. Reported, not judged.
    """
    meta = response_data.get("openrouter_metadata")
    if not isinstance(meta, dict):
        fallback = response_data.get("provider")
        return {"selected": fallback} if isinstance(fallback, str) else None
    endpoints = meta.get("endpoints") or {}
    available = [e for e in (endpoints.get("available") or []) if isinstance(e, dict)]
    # Names only: "selected" becomes ChatMessage.served_by, a str field, after
    # the model has answered -- a malformed record must not fail that turn.
    selected = [e.get("provider") for e in available
                if e.get("selected") and isinstance(e.get("provider"), str)]
    fallback = response_data.get("provider")
    info = {
        "selected": (selected[0] if selected
                     else fallback if isinstance(fallback, str) else None),
        "available": [e.get("provider") for e in available],
        "attempt": meta.get("attempt"),
        "strategy": meta.get("strategy"),
        "region": meta.get("region"),
    }
    # `or None`: a metadata block that yields nothing usable must not report
    # an empty dict -- a field that always holds something cannot be told
    # apart from one that works.
    # `!= []` next to `is not None`: an empty provider list is no
    # information. `attempt: 0` would be one -- hence no falsy test.
    return {k: v for k, v in info.items()
            if v is not None and v != []} or None


# Display name -> routing slug, as the gateway publishes it (GET /providers).
# Process-wide on purpose: it is the gateway's catalogue, not run state.
_provider_slugs: dict[str, str] = {}
_provider_slugs_loaded_at = float("-inf")


async def _provider_slug(base_url: str, name: str, verify: Any) -> Optional[str]:
    """Routing slug for a backend display name, from OpenRouter's own list.

    Reloaded when a name is missing (a new backend, or a failed load), at most
    every ten minutes: a gateway without the list must not cost every request
    a timeout. Until it loads, nothing is pinned. ``verify`` is the calling
    client's TLS setting: behind an intercepting proxy the default would fail.
    """
    global _provider_slugs_loaded_at
    if name not in _provider_slugs and time.monotonic() - _provider_slugs_loaded_at > 600:
        try:
            async with httpx.AsyncClient(timeout=10, verify=verify) as client:
                response = await client.get(f"{base_url.rstrip('/')}/providers")
                response.raise_for_status()
                # Entry by entry: one malformed record must not cost the rest.
                _provider_slugs.update(
                    {p["name"]: p["slug"] for p in response.json()["data"]
                     if isinstance(p, dict) and isinstance(p.get("name"), str)
                     and isinstance(p.get("slug"), str)})
        except Exception as exc:
            logger.warning("OpenRouter provider list unavailable, no provider pin: %r", exc)
        # Stamped after the attempt, not before: requests arriving during a
        # load fetch too instead of going out unpinned, and a cancelled load
        # leaves no stamp that would block the retry for ten minutes.
        _provider_slugs_loaded_at = time.monotonic()
    return _provider_slugs.get(name)


async def routing_pinned_to_last_backend(provider_routing: Optional[dict],
                                         messages: list,
                                         base_url: str,
                                         verify: Any,
                                         recent_backend: Optional[str] = None) -> Optional[dict]:
    """The known backend as a HARD pin: ``order: [it]``, ``allow_fallbacks: false``.

    That backend holds the prompt cache, and for a model whose reasoning is
    encrypted (Gemini's thought signatures) it is the only one that can verify
    what a replay carries; plain-text reasoning (DeepSeek) any backend takes,
    there only the cache is at stake. Measured 2026-09-11 with
    two backends configured for one model: the first refused 102 of 102
    histories whose last turn the second had served and accepted 135 of 135
    of its own -- every later turn of such a run paid a 400 and lost the cache.

    A soft order does not hold. ``allow_fallbacks: false`` only keeps out
    backends OUTSIDE the list, so a list of two still rotates on a refusal
    (measured: 34 of 38 backend changes inside a run), and an entry without
    any ``order`` is load-balanced freely by the gateway: one pipeline call
    went to a backend whose cache was cold and cost four times its
    neighbours. Hence one entry and no fallbacks -- a refusal reaches us
    instead of being routed around, and ``release_provider_pin`` then sends
    the retry out as the model entry is configured.

    Which backend: the latest ``served_by`` of this run's own history, else
    ``recent_backend`` -- the one the gateway chose for the agent type lately
    (``LLMClient.recent_backend``), which holds the prompt the type's runs
    share. The run's own turns always win: only they say which backend can
    verify the reasoning they replay.

    Nothing is pinned without a backend to pin to, and a configured ``order``
    that does not list it stays as it is -- the entry decides WHICH backends
    may serve, this only decides which of them does. The metadata names a
    backend by display name, ``order`` takes slugs; the gateway's provider
    list translates. A configured entry matches by its slug before the first
    "/" and keeps its suffix (``<slug>/fp8``).
    """
    routing = provider_routing if isinstance(provider_routing, dict) else None
    order = routing.get("order") if routing else None
    order = order if isinstance(order, list) else None
    served = None
    for msg in reversed(messages):
        role = msg.get("role") if isinstance(msg, dict) else getattr(msg, "role", None)
        if role != "assistant":
            continue
        value = msg.get("served_by") if isinstance(msg, dict) else getattr(msg, "served_by", None)
        if isinstance(value, str) and value:
            served = value
            break
    served = served or recent_backend
    if served is None:
        return provider_routing
    slug = await _provider_slug(base_url, served, verify)
    if not slug:
        return provider_routing
    if order is not None:
        # The configured entries for that backend, suffixes and all. None of
        # them means the configuration does not allow it: leave the entry be.
        pinned = [entry for entry in order
                  if isinstance(entry, str) and entry.split("/")[0] == slug]
        if not pinned:
            return provider_routing
    else:
        pinned = [slug]
    if routing and routing.get("order") == pinned and routing.get("allow_fallbacks") is False:
        return provider_routing
    return {**(routing or {}), "order": pinned, "allow_fallbacks": False}


#: provider_routing key: a price ceiling that is a wish, not a limit. It travels
#: as ``max_price``; when no endpoint is under it, the call is sent again without
#: it instead of failing (the gateway answers 404, which would end the call).
PREFERRED_MAX_PRICE = "preferred_max_price"

_PRICE_CEILING_REFUSAL = re.compile(r"max[ _]price", re.IGNORECASE)


def routing_on_the_wire(provider_routing: Optional[dict],
                        price_wish: bool = True) -> Optional[dict]:
    """*provider_routing* as the gateway takes it.

    ``preferred_max_price`` goes out as ``max_price`` while the wish holds;
    dropped, a ``max_price`` of the entry's own (a hard limit) stays. The wish
    never loosens that limit: per key the lower price travels.
    """
    if not isinstance(provider_routing, dict) or PREFERRED_MAX_PRICE not in provider_routing:
        return provider_routing
    routing = {k: v for k, v in provider_routing.items() if k != PREFERRED_MAX_PRICE}
    wish = provider_routing[PREFERRED_MAX_PRICE]
    if price_wish and isinstance(wish, dict):
        hard = routing.get("max_price")
        routing["max_price"] = ({**wish, **{k: _lower_price(v, wish.get(k)) for k, v in hard.items()}}
                                if isinstance(hard, dict) else wish)
    return routing


def _lower_price(hard: Any, wish: Any) -> Any:
    """The lower of two prices; one that is no number leaves the hard one."""
    try:
        return wish if wish is not None and float(wish) < float(hard) else hard
    except (TypeError, ValueError):
        return hard


def is_price_wish_refusal(provider_routing: Optional[dict], status_code: int, body: str) -> bool:
    """No endpoint under the entry's ``preferred_max_price``: the gateway's 404."""
    return (status_code == 404 and isinstance(provider_routing, dict)
            and provider_routing.get(PREFERRED_MAX_PRICE) is not None
            and bool(_PRICE_CEILING_REFUSAL.search(body or "")))


def release_provider_pin(payload: dict, provider_routing: Optional[dict],
                         price_wish: bool = True) -> None:
    """Take the pin out of *payload*: the pinned backend refused this call.

    The retry then travels as the model entry is configured -- for an entry
    with an ``order`` that is its own list again, for one without any the
    gateway chooses. Only a refusal gets this far: the pin is one backend
    with no fallbacks, so nothing else can have answered.
    """
    routing = routing_on_the_wire(provider_routing, price_wish)
    if routing:
        payload["provider"] = routing
    else:
        payload.pop("provider", None)
