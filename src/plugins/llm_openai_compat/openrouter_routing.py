"""OpenRouter's choice of backend: which one answered, how a request names one, and the price it may cost."""
from __future__ import annotations

import logging
import re
import time
from typing import Any, Optional

import httpx

from agent_system.utils.fields import field_of
from agent_system.utils.reasoning_artifacts import produced_by_another_model

logger = logging.getLogger(__name__)

#: Asks the gateway to say which backend answered; without it no answer does.
METADATA_HEADER = {"X-OpenRouter-Metadata": "enabled"}


def openrouter_routing_info(response_data: dict) -> Optional[dict]:
    """Which backend answered, from the ``openrouter_metadata`` that ``X-OpenRouter-Metadata: enabled`` asks for.

    Chat Completions also names it in a plain ``provider``. Says nothing about whether ``provider_routing.order`` held:
    that names slugs, the metadata display names.
    """
    meta = response_data.get("openrouter_metadata")
    if not isinstance(meta, dict):
        fallback = response_data.get("provider")
        return {"selected": fallback} if isinstance(fallback, str) else None
    endpoints = meta.get("endpoints")
    available = [e for e in (field_of(endpoints, "available") or []) if isinstance(e, dict)]
    # Names only: "selected" becomes ChatMessage.served_by, a str field.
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
    # An empty provider list is no information, `attempt: 0` is.
    return {k: v for k, v in info.items()
            if v is not None and v != []} or None


#: Display name -> routing slug, as the gateway publishes it (GET /providers): its catalogue, not a run's state.
_provider_slugs: dict[str, str] = {}
_provider_slugs_loaded_at = float("-inf")


async def _provider_slug(base_url: str, name: str, verify: Any) -> Optional[str]:
    """The routing slug of a backend's display name, from OpenRouter's own list.

    Loaded again when a name is missing, at most every ten minutes: a gateway without the list must not cost every
    request a timeout. Until it loads, nothing is pinned.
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
        # Stamped after the attempt: requests that come during a load fetch too instead of going out unpinned, and a
        # cancelled load does not block the next for ten minutes.
        _provider_slugs_loaded_at = time.monotonic()
    return _provider_slugs.get(name)


def run_backend(messages: list, model: Optional[str]) -> Optional[str]:
    """The backend that gave this run's latest answer. A turn whose reasoning another model produced names one of that
    model's, which may not serve *model* at all."""
    return next((backend for message in reversed(messages) if field_of(message, "role") == "assistant"
                 and isinstance(backend := field_of(message, "served_by"), str) and backend
                 and not produced_by_another_model(message, model)), None)


async def routing_pinned_to_last_backend(provider_routing: Optional[dict], messages: list, base_url: str, verify: Any,
                                         *, model: Optional[str] = None,
                                         recent_backend: Optional[str] = None) -> Optional[dict]:
    """*provider_routing* with one backend and no fallbacks: the one that holds the prompt cache.

    For a model whose reasoning is encrypted it is also the only one that can verify what a replay carries. A soft
    order does not hold it: the gateway rotates within the list on a refusal and balances freely without one. Here the
    refusal comes back, and ``gateway.GatewayRequest.release_pin`` sends the next attempt out as the entry says.

    It is the backend of the run's own latest answer, else *recent_backend*, the gateway's last choice for the agent
    type, whose runs share their prompt. A configured ``order`` that does not list it is returned as it is, as is any
    routing without a backend to pin to. An entry of the order matches by its slug before the first "/" and keeps its
    suffix (``<slug>/fp8``).
    """
    routing = provider_routing if isinstance(provider_routing, dict) else None
    order = routing.get("order") if routing else None
    order = order if isinstance(order, list) else None
    served = run_backend(messages, model) or recent_backend
    if served is None:
        return provider_routing
    slug = await _provider_slug(base_url, served, verify)
    if not slug:
        return provider_routing
    if order is not None:
        pinned = [entry for entry in order
                  if isinstance(entry, str) and entry.split("/")[0] == slug]
        if not pinned:
            return provider_routing
    else:
        pinned = [slug]
    if routing and routing.get("order") == pinned and routing.get("allow_fallbacks") is False:
        return provider_routing
    return {**(routing or {}), "order": pinned, "allow_fallbacks": False}


#: A price ceiling that is a wish: it travels as ``max_price``, and when no endpoint is under it (a 404), the request
#: goes out again without it.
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
