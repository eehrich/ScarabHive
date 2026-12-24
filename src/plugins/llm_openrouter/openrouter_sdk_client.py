"""OpenRouter's official Python SDK as the transport of the Responses route, to be compared with plain httpx.

``OpenRouterSDKClient`` is ``OpenAIResponsesClient`` with ``_open`` replaced: payload, parsing, retries and heals are
the sibling's, so a comparison measures the transport alone.

The SDK is used for the request only. The answer is read from the raw body: the SDK's typed result loses the whole
``usage`` when ``cost_details`` lacks a field its type requires, and refuses a body that lacks some others.

A typed parameter leaves out what its type does not know, and a whole object that does not validate, without an error.
So the factory refuses an entry whose ``safety_settings``, ``provider_routing`` or ``plugins`` the SDK cannot carry,
and ``_post`` compares the body about to leave with the payload it was given.
"""
from __future__ import annotations

import contextlib
import json
import logging
import ssl
from typing import Any, AsyncIterator, Optional

import httpx
import pydantic

from agent_system.llm.models import LLMServerError
from agent_system.llm.retry_utils import execute_with_cancellation
from plugins.llm_common.transport import http_client, refusal_error
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient
from plugins.llm_openai_compat.openrouter_routing import routing_on_the_wire

logger = logging.getLogger(__name__)

#: Payload keys ``responses.send_async`` takes under the same name; any other is left out with a warning.
_SDK_PARAMS = frozenset({
    "cache_control", "include", "input", "instructions", "max_output_tokens", "metadata", "model",
    "models", "parallel_tool_calls", "plugins", "presence_penalty",
    "previous_response_id", "prompt_cache_key", "prompt_cache_options",
    "provider", "reasoning", "safety_identifier", "service_tier", "session_id",
    "temperature", "text", "tool_choice", "tools", "top_p", "truncation",
    "user",
})

#: Payload keys the SDK sends by itself: it always sends ``store: false``.
_SDK_HANDLES_ITSELF = frozenset({"store"})

#: For the synchronous half of the SDK, which is never used: without one, each ``OpenRouter`` builds its own on the event
#: loop, and loads the certificates for it. This one trusts none.
_NO_SYNC_CLIENT = httpx.Client(verify=ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT), trust_env=False)


def _first_loss(ours: Any, sent: Any, path: str) -> Optional[str]:
    """The first path of ``ours`` the sent body does not carry as given.

    A ``None`` of ours counts as nothing to carry: the SDK leaves nulls out.
    """
    if ours is None:
        return None
    if isinstance(ours, dict):
        if not isinstance(sent, dict):
            return path
        for key, value in ours.items():
            lost = _first_loss(value, sent.get(key), f"{path}.{key}")
            if lost:
                return lost
        return None
    if isinstance(ours, (list, tuple)):
        if not isinstance(sent, list) or len(sent) != len(ours):
            return path
        for i, (mine, theirs) in enumerate(zip(ours, sent)):
            lost = _first_loss(mine, theirs, f"{path}[{i}]")
            if lost:
                return lost
        return None
    return None if ours == sent else path


def _with_image_detail(item: Any) -> Any:
    """``detail: "auto"`` on every ``input_image`` of a message item.

    It is the API's default; the SDK's type requires the field and else refuses the whole ``input``.
    """
    content = item.get("content") if isinstance(item, dict) else None
    if not isinstance(content, list):
        return item
    return {**item, "content": [
        {**part, "detail": "auto"}
        if isinstance(part, dict) and part.get("type") == "input_image"
        and not part.get("detail") else part
        for part in content]}


def _refuse_what_the_sdk_cannot_type(model: str, name: str, value: Any) -> None:
    """Refuse an entry's value that the SDK would drop or refuse on every request."""
    from typing import List

    from openrouter import components, utils
    from openrouter.types import OptionalNullable

    typ = (OptionalNullable[components.ProviderPreferences] if name == "provider_routing"
           else Optional[List[components.ResponsesRequestPlugin]])
    try:
        lost = _first_loss(value, json.loads(
            utils.marshal_json(utils.get_pydantic_model(value, typ), typ)), name)
    except pydantic.ValidationError:
        lost = name
    if lost:
        raise ValueError(
            f"provider 'openrouter_sdk' cannot send {lost!r} as declared "
            f"(model={model!r}): the SDK would drop or refuse it (it types "
            f"max_price values as strings, e.g. \"1\"). Fix the entry or use "
            f"provider: openai_responses.")


class OpenRouterSDKClient(OpenAIResponsesClient):
    """The Responses client whose POST goes through the OpenRouter SDK."""

    _PROVIDER = "openrouter_sdk"

    #: The sibling reads an event stream with httpx, past the SDK: this route never streams.
    _STREAMS_SSE = False

    #: Payload keys already warned about, once per process.
    _unmapped_reported: set = set()

    def _to_sdk_kwargs(self, payload: dict) -> dict:
        """The payload as arguments of ``send_async``. One it has no parameter for is left out and reported."""
        kwargs: dict = {}
        for key, value in payload.items():
            if key in _SDK_PARAMS:
                kwargs[key] = value
            elif key in _SDK_HANDLES_ITSELF:
                continue
            elif key not in OpenRouterSDKClient._unmapped_reported:
                OpenRouterSDKClient._unmapped_reported.add(key)
                logger.warning(
                    "openrouter_sdk: payload field %r has no SDK parameter and "
                    "is NOT being sent (model=%s). The httpx route "
                    "(provider: openai_responses) does send it.", key, self.model)
        if isinstance(kwargs.get("input"), list):
            kwargs["input"] = [_with_image_detail(item) for item in kwargs["input"]]
        return kwargs

    @contextlib.asynccontextmanager
    async def _open(self, body: dict[str, Any], cancellation_token) -> AsyncIterator[httpx.Response]:
        async with http_client(self.base_url, self.timeout_config.for_httpx(), self._verify) as http:
            response = await execute_with_cancellation(self._post(http, body), cancellation_token)
            if response.status_code >= 300:
                raise await refusal_error(response)
            yield response

    async def _post(self, client: httpx.AsyncClient, payload: dict) -> httpx.Response:
        """One request through the SDK, the raw response back."""
        from openrouter import OpenRouter
        from openrouter import errors as or_errors
        from openrouter.utils.retries import BackoffStrategy, RetryConfig

        # The attempts are the inherited loop's, which reports each of them.
        no_retries = RetryConfig("none", BackoffStrategy(1, 1, 1.0, 1), False)

        captured: list[httpx.Response] = []

        async def _capture(response: httpx.Response) -> None:
            captured.append(response)

        kwargs = self._to_sdk_kwargs(payload)

        async def _refuse_a_loss(request: httpx.Request) -> None:
            lost = _first_loss(kwargs, json.loads(await request.aread()), "")
            if lost:
                raise self._refused(f"the SDK would not send {lost.lstrip('.')!r} as given")

        client.event_hooks = {"request": [_refuse_a_loss], "response": [_capture]}
        sdk = OpenRouter(
            api_key=self.api_key,
            client=_NO_SYNC_CLIENT,
            async_client=client,
            server_url=self.base_url,
            retry_config=no_retries,
        )
        try:
            await sdk.responses.send_async(
                # asks which backend answered, as the sibling's headers do
                x_open_router_metadata="enabled" if self._is_openrouter else None,
                **kwargs)
        except pydantic.ValidationError as e:
            # Raised while the SDK types the arguments, before anything is sent.
            first = e.errors()[0] if e.errors() else {}
            raise self._refused(f"the SDK refuses the request as built: {str(first.get('input'))[:200]}") from None
        except or_errors.OpenRouterError as e:
            # Carries the response, also for a 200 the typed model refuses; none when the connection died
            # before the headers.
            raw = getattr(e, "raw_response", None)
            if raw is None:
                raise httpx.TransportError(f"{type(e).__name__}: {e}") from e
            return raw

        if not captured:  # pragma: no cover — SDK always goes through httpx
            raise httpx.TransportError(
                "openrouter_sdk: request produced no httpx response")
        return captured[-1]

    def _refused(self, why: str) -> LLMServerError:
        """For a request that is not sent. Typed: the next profile of the chain can still answer."""
        return LLMServerError(f"openrouter_sdk: {why}, nothing was sent. The httpx route (provider: openai_responses) "
                              f"sends it.", provider=self._PROVIDER, model=self.model)


def build_openrouter_sdk_client(
    *,
    model: str,
    api_key: str,
    base_url: str,
    safety_settings: Optional[dict],
    prompt_cache_marker_style: Optional[str],
    **kwargs: Any,
) -> OpenRouterSDKClient:
    """The client of a model entry; ValueError for a declared value that the SDK cannot carry."""
    if safety_settings:
        raise ValueError(
            f"provider 'openrouter_sdk' cannot send safety_settings "
            f"(model={model!r}): the SDK has no such parameter, so the "
            f"declared thresholds would silently not apply. Use provider: "
            f"openai_responses, or drop the field: OpenRouter ignores it on "
            f"/responses.")
    for name, value in (("provider_routing", kwargs.get("provider_routing")),
                        ("plugins", kwargs.get("plugins"))):
        if not value:
            continue
        # What travels: preferred_max_price goes out as max_price, and after a
        # refusal for it the entry's own max_price alone.
        for sent in ((routing_on_the_wire(value), routing_on_the_wire(value, False))
                     if name == "provider_routing" else (value,)):
            if sent:
                _refuse_what_the_sdk_cannot_type(model, name, sent)
    return OpenRouterSDKClient(
        model=model, api_key=api_key, base_url=base_url,
        safety_settings=None, prompt_cache_marker_style=prompt_cache_marker_style,
        **kwargs)
