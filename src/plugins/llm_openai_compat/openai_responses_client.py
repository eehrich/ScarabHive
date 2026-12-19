"""OpenAI Responses API client (via OpenRouter's /responses beta endpoint).

WHY THIS CLIENT EXISTS
======================
OpenAI reasoning models (GPT-5.x, o-series) natively produce a SEQUENCE OF
ITEMS per turn: ``[reasoning(rs_*, encrypted_content), function_call(fc_*),
..., message]``. The Chat Completions route flattens that sequence into one
assistant message and OpenRouter's bridge must RECONSTRUCT the item sequence
on every follow-up request — a lossy translation that intermittently delivers
defective encrypted blobs (HTTP 400 "encrypted content ... could not be
decrypted or parsed", deterministic per item; see
``HTTPXOpenAIClient._recover_encrypted_reasoning`` for the reactive healing on
that route).

This client removes the translation entirely: it speaks the Responses API's
item format natively and round-trips the model's output items VERBATIM — the
same pattern the openai-python SDK and Codex use. Verified against OpenRouter
2026-07-16: 12/12 multi-turn tool-call chains with encrypted reasoning items
round-tripped without a verification error.

HOW ITEMS ARE PERSISTED
=======================
The session/message model stays ``ChatMessage`` — nothing outside this client
changes. The model's raw output items are stored verbatim in ONE
``reasoning_details`` block on the assistant message:

    {"type": "reasoning.responses_items",
     "format": "openai-responses-items-v1",
     "index": 0,
     "items": [...verbatim response.output...]}

``content`` and ``tool_calls`` are ALSO populated (duplicated from the items)
so the agent loop, session display and tool execution work unchanged. On the
next request the verbatim items are replayed as-is; content/tool_calls of that
message are NOT re-serialized (they would duplicate the items).

Because ``reasoning_details`` remains the carrier, the whole reasoning-artifact
invalidation infrastructure (utils/reasoning_artifacts.py) applies unchanged:
history mutations strip the blocks that carry encrypted content from all but
the latest assistant message and flag the latest with ``rd_orphaned``; blocks
of plain reasoning text (DeepSeek) stay. This client honors the flag: an orphaned
message is NOT replayed verbatim (its chain predecessors are gone — a partial
chain fails verification) but reconstructed from content/tool_calls like
foreign history — a clean chain restart, which the Responses route tolerates
(verified: histories reconstructed WITHOUT old reasoning items are accepted;
only replayed reasoning items themselves must be verbatim).

Foreign reasoning_details formats (``openai-responses-v1`` blocks captured on
the Chat Completions route, ``google-gemini-v1`` thought signatures) are
IGNORED when building input — after a provider/route switch the chain restarts
fresh instead of replaying artifacts that cannot verify here.

STATUS: built 2026-07-16; widely active since 3baf994b -- all openai/gpt-5.x
profiles in config/llm_openrouter.yaml run ``provider: openai_responses``.

Layout: this module holds the client, its model choice and the request loop;
``responses_input`` builds the input items, ``responses_payload`` the request body,
``responses_output`` parses the response and the event stream.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time as _time
from contextlib import aclosing
from typing import Any, Optional

import httpx

from agent_system.llm.models import (
    ChatMessage,
    LLMClient,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
)
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat
from agent_system.llm.tls import httpx_verify
from agent_system.utils.reasoning_artifacts import (
    RESPONSES_ITEMS_FORMAT,
    last_served_by,
    strip_all_reasoning_artifacts,
    strip_reasoning_artifacts_served_by,
)
from plugins.llm_common.http_status import retry_after_seconds
from plugins.llm_common.model_dialects import (
    resolve_reasoning_details_mode,
    resolve_tool_schema_dialect,
)
from plugins.llm_common.network_errors import (
    NETWORK_ERRORS,
    failed_after,
    is_transient_network_error,
)
from plugins.llm_common.quota import quota_exhausted
from plugins.llm_common.request_end import ending_error as _ending_error
from plugins.llm_common.structured_output import responses_text_format

from . import openrouter_routing
from .httpx_config import HTTPXTimeoutConfig
from .openrouter_routing import (
    is_price_wish_refusal,
    openrouter_routing_info,
    release_provider_pin,
    routing_on_the_wire,
)
from .responses_input import ResponsesInputMixin, _get
from .responses_output import ResponsesOutputMixin
from .responses_payload import ResponsesPayloadMixin

logger = logging.getLogger(__name__)


# Canonical slug -> model id, as the gateway publishes them (GET /models); every
# id maps to itself too. The metadata names a model by its canonical slug
# (``...-20260731``), the answers by its id (``...-0731``), and the replay check
# compares a turn's model with the one asked for. Process-wide on purpose: it is
# the gateway's catalogue, not run state.
_model_ids: dict[str, str] = {}

#: (alias, newest model) -> monotonic time until which a run does not go back to the newest model after a
#: walk-down: asked for directly it was refused. Process-wide on purpose -- the refusal is the gateway's state
#: (its endpoints under this routing), not a run's. Measured 24.11.2026: the newest model's cheap endpoints
#: rate-limited, every next call went back to it, got a 404 or 429, and the alias walked down again -- one
#: wasted round trip on every fourth call, and 59 of 60 answers from the older model all the same.
_NEWEST_REFUSED_FOR_S = 600.0
_newest_refused_until: dict[tuple[str, str], float] = {}
_model_ids_loaded_at = float("-inf")


async def _model_id(base_url: str, model: str, verify: Any) -> str:
    """The gateway's id for *model*, which may be a canonical slug.

    Loaded like the provider list: when a name is missing, at most every ten
    minutes. Until it loads the slug is sent as it is -- the gateway takes it
    (measured 05.11.2026: asked for ``...-20260731``, answered as ``...-0731``),
    but for that one call the replay check sees the run's earlier turns as
    foreign (their ``served_model`` is the id) and rebuilds them; the next call
    asks for the id the answer carried, and the replay is whole again.
    """
    global _model_ids_loaded_at
    if model not in _model_ids and _time.monotonic() - _model_ids_loaded_at > 600:
        # Stamped before the request: parallel runs that miss while it is in
        # flight send their slug as it is instead of each asking again.
        _model_ids_loaded_at = _time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=10, verify=verify) as client:
                response = await client.get(f"{base_url.rstrip('/')}/models")
                response.raise_for_status()
                for entry in response.json()["data"]:
                    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                        _model_ids[entry["id"]] = entry["id"]
                        if isinstance(entry.get("canonical_slug"), str):
                            _model_ids[entry["canonical_slug"]] = entry["id"]
        except Exception as exc:
            logger.warning("OpenRouter model list unavailable, slug sent as is: %r", exc)
    return _model_ids.get(model, model)


class OpenAIResponsesClient(
    ResponsesInputMixin,
    ResponsesPayloadMixin,
    ResponsesOutputMixin,
    LLMClient,
):
    """Async client for the OpenAI Responses API via OpenRouter (stateless).

    Streams when the model's ``capabilities.streaming`` allows it, and takes
    the ``chat_tools`` path otherwise — same rule as the sibling clients. Both
    paths share ONE request loop (``_request_events``): the retry, the
    flex-tier drop and the reasoning-artifact healing are the same code, and
    the final result comes from ``_format_response`` in both cases, so the
    verbatim item replay, the backend pin and the truncation guard do not
    depend on which path ran.
    """

    #: Name this client reports to the hook consumers (message debugger, cost
    #: accounting) and puts on its typed errors. A subclass that swaps only
    #: the transport overrides it, so the two routes stay distinguishable in
    #: the debugger and in session_costs — without a second copy of the
    #: retry/healing loop.
    _PROVIDER = "openai_responses"

    #: The Responses API carries both as ``text.format``; the model entry says whether the
    #: model behind the gateway honours it (capabilities.structured_output).
    response_format_kinds = (JSON_SCHEMA, JSON_OBJECT)

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        context_window: int = 200000,
        request_timeout: int = 600,
        max_retries: int = 2,
        retry_backoff: float = 2.0,
        ssl_verify: bool = True,
        timeout_config: Optional[HTTPXTimeoutConfig] = None,
        capabilities: Any = None,
        parallel_tool_calls: Optional[bool] = True,
        tool_schema_dialect: Optional[str] = None,
        reasoning_details_mode: Optional[str] = None,
        thinking_level: Optional[str] = None,
        include_thoughts: bool = False,
        max_tokens: Optional[int] = None,
        service_tier: Optional[str] = None,
        provider_routing: Optional[dict] = None,
        provider_affinity_minutes: Optional[float] = None,
        safety_settings: Optional[dict] = None,
        prompt_cache_key: Optional[str] = None,
        prompt_cache_mode: Optional[str] = None,
        prompt_cache_marker_style: Optional[str] = None,
        temperature: Optional[float] = None,
        plugins: Optional[list] = None,
        prompt_cache_options: Optional[dict] = None,
        safety_identifier: Optional[str] = None,
        stream_silence_timeout: Optional[float] = None,
    ) -> None:
        self.model = model
        self.stream_silence_timeout = stream_silence_timeout
        self.api_key = api_key
        self.plugins = plugins
        if plugins and "openrouter.ai" not in base_url.lower():
            logger.warning(
                "plugins are configured for model=%s but its endpoint is not "
                "OpenRouter (%s) — they are NOT sent.", model, base_url)
        self.prompt_cache_options = prompt_cache_options
        self.safety_identifier = safety_identifier
        self.base_url = base_url.rstrip("/")
        self.context_window = context_window
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        self.ssl_verify = ssl_verify
        self.capabilities = capabilities
        self.parallel_tool_calls = parallel_tool_calls
        self.tool_schema_dialect = resolve_tool_schema_dialect(
            tool_schema_dialect, model=model)
        # keep_all is what this route has always done: it replays the model's
        # output items VERBATIM, and an encrypted chain missing its earlier
        # links is exactly the "could not be verified" 400 this client exists
        # to avoid. The chat route's keep_last default is a Gemini
        # thought-signature rule and does not apply here.
        self.reasoning_details_mode = resolve_reasoning_details_mode(
            reasoning_details_mode, model=model, default="keep_all")
        self.thinking_level = thinking_level
        self.include_thoughts = include_thoughts
        self.max_tokens = max_tokens
        self.service_tier = service_tier
        self.provider_routing = provider_routing
        # How long a new run starts on the backend that answered this agent
        # type last (routing_pinned_to_last_backend); None = the default.
        self.provider_affinity_minutes = provider_affinity_minutes
        self.safety_settings = safety_settings
        self.prompt_cache_key = prompt_cache_key
        self.prompt_cache_mode = prompt_cache_mode
        self.prompt_cache_marker_style = prompt_cache_marker_style
        self.temperature = temperature
        self.timeout_config = timeout_config or HTTPXTimeoutConfig(
            connect=10.0, read=float(request_timeout), write=30.0, pool=5.0
        )
        #: Number of media parts dropped for lack of a model capability —
        #: countable signal for callers/tests (see _drop_media).
        self.dropped_media_parts: int = 0

    # ------------------------------------------------------------------
    # The model a request goes to, and the endpoint
    # ------------------------------------------------------------------

    def _run_model(self, messages: list) -> tuple[str, bool]:
        """The model this run's request goes to, and whether it is a walk-down's newest model.

        A gateway alias (``~google/gemini-flash-latest``) is resolved per
        request, and OpenRouter walks it down to an older model when the newest
        fails (429/5xx; undocumented, OpenRouterTeam/docs#601). Measured on a
        shorts_producer run 2026-09-30: 23 of 69 calls went to 3.7 after a 504
        from 3.8, interleaved -- every switch a cold prompt cache (20 % read on
        those calls, 74 % on the others), and each one had waited ~25 s for the
        504 first. So a run stays on the model that answered its latest turn, as
        it stays on its backend (``routing_pinned_to_last_backend``); a refusal
        sends the retry to the alias again. A run without a history of its own
        starts at the alias; a continued session stays on its model until that
        refuses.

        EXCEPT when the answering model is older than the one the alias stood
        for at that request (a walk-down): staying on it kept whole runs on an
        older and dearer model -- measured 05.11.2026, 6.7 % of one alias's
        calls, judges and critics among them, held on the one backend the pin
        allowed while the newest was rate-limited there. Such a turn records
        the newest model as ``run_model`` and the next call asks for it; a
        refusal releases the pins as usual. That trades the warm cache of the
        walk-down model for the newest model -- quality before cost. Once the
        newest model was refused by name (``_newest_refused_until``), every run
        stays on the model that answered for ``_NEWEST_REFUSED_FOR_S``: the
        refusal means the gateway cannot serve it under this routing right now.
        """
        if not (self._is_openrouter and self.model.startswith("~")):
            return self.model, False
        for msg in reversed(messages):
            for block in reversed(_get(msg, "reasoning_details") or []):
                if (isinstance(block, dict) and block.get("format") == RESPONSES_ITEMS_FORMAT
                        and block.get("model") == self.model):
                    newest = block.get("run_model")
                    if (isinstance(newest, str)
                            and _newest_refused_until.get((self.model, newest), 0.0) > _time.monotonic()):
                        newest = None   # refused lately: stay on the model that answered
                    if newest:
                        return newest, True
                    served = block.get("served_model")
                    return (served if isinstance(served, str) else self.model), False
        return self.model, False

    @property
    def _is_openrouter(self) -> bool:
        return "openrouter.ai" in self.base_url.lower()

    # ------------------------------------------------------------------
    # HTTP request loop
    # ------------------------------------------------------------------

    async def _notify_error(self, url: str, duration_ms: float, error_msg: str,
                            is_streaming: bool = False) -> None:
        """Post-response notification for terminal failures — keeps the
        message debugger seeing failed requests, like the sibling clients."""
        await self._notify_post_response({
            "provider": self._PROVIDER, "model": self.model, "url": url,
            "is_streaming": is_streaming, "duration_ms": duration_ms,
            "error": error_msg, "timestamp_ms": _time.time() * 1000,
        })

    async def _request(self, messages: list, tools: Optional[list],
                       cancellation_token=None, status_scope=None,
                       response_format: Optional[ResponseFormat] = None) -> dict:
        """The non-streaming result: the shared loop, consumed to its end."""
        result: dict = {}
        async for chunk in self._request_events(
                messages, tools, cancellation_token, status_scope, stream=False,
                response_format=response_format):
            if chunk.get("type") == "final":
                result = {key: value for key, value in chunk.items() if key != "type"}
        return result

    async def _post(self, client: httpx.AsyncClient, url: str,
                    payload: dict) -> httpx.Response:
        """The transport seam — one POST, raw response back.

        Everything the loop below does (429 tier drop, reasoning-artifact
        healing, body-level errors, retries, hook notification) reads only
        ``status_code`` and the raw body, so a subclass can swap the way the
        request travels without owning a second copy of that logic.

        Transport failures must keep raising ``httpx.TimeoutException`` /
        ``httpx.TransportError``: the retry branch catches exactly those.
        """
        return await client.post(url, json=payload, headers=self._headers())

    def _stream(self, client: httpx.AsyncClient, url: str, payload: dict):
        """The streaming twin of ``_post`` — an async context manager.

        Its own seam on purpose: without it the streaming path would reach
        past every substitute installed for ``_post``. That is not theory —
        the first version of this client had no such seam, and a unit test
        that swapped the transport went out to the real gateway and came back
        with a 401.
        """
        return client.stream("POST", url, json=payload, headers=self._headers())

    async def _request_events(self, messages: list, tools: Optional[list],
                              cancellation_token=None, status_scope=None,
                              stream: bool = False,
                              response_format: Optional[ResponseFormat] = None):
        """The ONE request loop, as an event generator.

        With ``stream=True`` it yields ``content_delta`` / ``thinking_delta`` /
        ``tool_call_delta`` chunks while the answer arrives; either way it ends
        with exactly one ``final`` chunk carrying what ``_format_response``
        produced. Both paths share the retries, the flex-tier drop and the
        reasoning-artifact healing — a second copy of that logic is how the two
        routes would drift apart.
        """
        # Resolved once: the reasoning-artifact heals below rebuild the
        # payload, and the rebuilt request must keep the pin. OpenRouter only,
        # like the httpx route: another endpoint is never asked for the list.
        provider = (await openrouter_routing.routing_pinned_to_last_backend(
            self.provider_routing, messages, self.base_url,
            httpx_verify(self.ssl_verify), recent_backend=self.recent_backend())
            if self._is_openrouter else self.provider_routing)

        # A pin is one backend with no fallbacks, so a refusal reaches us.
        # Local, never on self: one client serves parallel runs.
        pinned = provider is not self.provider_routing
        model, asks_newest = self._run_model(messages)
        run_choice = model
        if model != self.model:
            model = await _model_id(self.base_url, model, httpx_verify(self.ssl_verify))

        # Refused before the first byte: sending the request without the field would hand back
        # free text as if the provider had constrained it.
        self._require_response_format(response_format)

        # Whether preferred_max_price still travels: dropped once no endpoint is under it.
        price_wish = True

        def build_payload() -> dict:
            payload = self._build_payload(messages, tools, model)
            if provider:
                payload["provider"] = routing_on_the_wire(provider, price_wish)
            # Here, beside the pin, and not in _build_payload: the heals below rebuild the
            # payload, and the format belongs to every rebuild as the pin does.
            if response_format is not None:
                payload["text"] = {"format": responses_text_format(response_format)}
            return payload

        payload = build_payload()

        # The backend a released pin pointed at: what it signed, the retry's
        # backend cannot verify. A heal strips that first, not the whole chain.
        released_backend: Optional[str] = None

        def release_pin_after_refusal() -> bool:
            """A refusal sends the retry out as the model entry is configured."""
            nonlocal pinned, provider, model, released_backend
            released = model != self.model
            if released:
                # The input stays as built: the alias most likely answers with the same model.
                model = payload["model"] = self.model
                # A walk-down's newest model refused when asked for directly: the next calls of every run
                # stay on the model that answered instead of paying this refusal again (_run_model). Only
                # that one: a model the run merely stayed on is asked for again as before.
                if asks_newest:
                    _newest_refused_until[(self.model, run_choice)] = _time.monotonic() + _NEWEST_REFUSED_FOR_S
                logger.info("Model pin released after a refusal (alias=%s)", self.model)
            if not pinned:
                return released
            pinned = False
            provider = self.provider_routing
            released_backend = last_served_by(messages)
            self.forget_backend()
            release_provider_pin(payload, self.provider_routing, price_wish)
            logger.info("Provider pin released after a refusal (model=%s)", self.model)
            return True

        def drop_price_wish_after_refusal(status_code: int, body: str) -> bool:
            """No endpoint under the preferred max price: the retry goes without it."""
            nonlocal price_wish
            if not (price_wish and is_price_wish_refusal(self.provider_routing, status_code, body)):
                return False
            price_wish = False
            routing = routing_on_the_wire(provider, False)
            if routing:
                payload["provider"] = routing
            else:
                payload.pop("provider", None)
            logger.warning("No endpoint under the preferred max price; sent again without it "
                           "(model=%s)", self.model)
            return True

        url = f"{self.base_url}/responses"
        _enc_retried = False
        _enc_scoped = False

        def heal_reasoning() -> int:
            """Strip the session's rejected reasoning; returns messages touched.

            After a released pin, only what the released backend signed first
            (Gemini: Vertex items refused by AI Studio); should the retry be
            refused again, the full reset follows. The heal is spent once that
            ran, and it costs no retry slot.
            """
            nonlocal _enc_retried, _enc_scoped
            if released_backend and not _enc_scoped:
                _enc_scoped = True
                n = strip_reasoning_artifacts_served_by(messages, released_backend)
                if n:
                    return n
            _enc_retried = True
            return strip_all_reasoning_artifacts(messages)
        # Must stand BEFORE the loop: it is only set in the 429 branches but
        # read in the encrypted-reasoning 400 recovery -- a 400 without a
        # prior 429 otherwise ran into an UnboundLocalError (found live
        # 2026-07-25: "cannot access local variable '_tier_dropped'").
        _tier_dropped = False

        # One end report per request, as in the Chat Completions client: set by
        # every terminal report below, read by the guard around the loop.
        ended = False
        _request_start: Optional[float] = None
        # Whether the caller has seen a delta of an attempt that did not finish:
        # a retry starts from scratch, so it is told to drop what it has.
        yielded_delta = False

        async def report_error(url: str, duration_ms: float, error_msg: str,
                               is_streaming: bool = False) -> None:
            nonlocal ended
            ended = True
            await self._notify_error(url, duration_ms, error_msg, is_streaming)

        timeout = httpx.Timeout(
            connect=self.timeout_config.connect,
            read=self.timeout_config.read,
            write=self.timeout_config.write,
            pool=self.timeout_config.pool,
        )
        try:
            async with httpx.AsyncClient(timeout=timeout, verify=httpx_verify(self.ssl_verify)) as client:
                # while-loop with explicit increments: the one-shot
                # encrypted-reasoning heal must NOT consume a retry slot — with a
                # for-loop a heal on the final attempt would strip the session and
                # then never send the healed request.
                attempt = 0
                while attempt <= self.max_retries:
                    if cancellation_token and cancellation_token.is_cancelled:
                        raise asyncio.CancelledError("Request cancelled by user")

                    if yielded_delta:
                        yielded_delta = False
                        yield {"type": "stream_restart"}

                    # What actually travels. The loop mutates ``payload`` (the tier
                    # drop pops a key), so the stream flag is added per attempt
                    # instead of being baked into the payload builder.
                    sent_payload = {**payload, "stream": True} if stream else payload

                    _request_start = _time.time()
                    await self._notify_pre_request({
                        "provider": self._PROVIDER, "model": self.model, "url": url,
                        "is_streaming": stream, "payload": sent_payload,
                        "timestamp_ms": _request_start * 1000,
                    })
                    response_data = None
                    body_text = ""
                    streamed = False
                    partial_text = ""
                    try:
                        if stream:
                            async with self._stream(client, url, sent_payload) as response:
                                if (response.status_code >= 400 or "event-stream"
                                        not in response.headers.get("content-type", "")):
                                    # Nothing to read event by event: either an
                                    # error status, or the gateway answered the
                                    # stream request with a plain JSON body — which
                                    # is how it proxies upstream errors on
                                    # /responses (see the body-error branch below).
                                    # Both are small, so pull the body in before
                                    # leaving the context and let the branches below
                                    # read it exactly as on the non-streaming path.
                                    await response.aread()
                                    body_text = response.text or ""
                                else:
                                    streamed = True
                                    async for kind, item in self._consume_stream(
                                            response, cancellation_token):
                                        if kind == "delta":
                                            if item["type"] == "content_delta":
                                                partial_text = item["accumulated"]
                                            yielded_delta = True
                                            yield item
                                        else:
                                            response_data = item
                        else:
                            response = await self._post(client, url, payload)
                            body_text = response.text or ""
                    except NETWORK_ERRORS as e:
                        if attempt < self.max_retries and is_transient_network_error(e):
                            backoff = self.retry_backoff * (2 ** attempt)
                            logger.warning(
                                f"Responses request transport error ({type(e).__name__}), "
                                f"retry {attempt + 1}/{self.max_retries} in {backoff:.0f}s: {self.model}"
                            )
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                f"transport: {type(e).__name__}", attempt, self.max_retries + 1)
                            await self._cancellable_sleep(backoff, cancellation_token)
                            attempt += 1
                            continue
                        await report_error(
                            url, (_time.time() - _request_start) * 1000,
                            f"transport failed {failed_after(e, attempt + 1)}: {type(e).__name__}: {e}", stream)
                        raise

                    duration_ms = (_time.time() - _request_start) * 1000

                    if response.status_code == 429:
                        # Flex-tier fallback (parity with the httpx route): flex
                        # queues saturate with 429s while the standard tier is
                        # fine. Drop service_tier ONCE and retry immediately —
                        # does not consume a retry slot (the request changes
                        # substantially). Only after that: typed raise so the
                        # agent-level fallback chain takes over.
                        if payload.pop("service_tier", None) is not None:
                            _tier_dropped = True
                            logger.warning(
                                f"HTTP 429 on flex tier — dropping service_tier and "
                                f"retrying at standard tier: {self.model}")
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                "429 flex->standard tier drop", attempt, self.max_retries + 1)
                            continue
                        if release_pin_after_refusal():
                            # Like the tier drop above: the request changes
                            # substantially (another backend may answer), so this
                            # costs no retry slot.
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                "429, pin released", attempt, self.max_retries + 1)
                            continue
                        retry_after = retry_after_seconds(response.headers.get("retry-after"))
                        await report_error(url, duration_ms, f"HTTP 429: {body_text[:200]}", stream)
                        if quota_exhausted(body_text):
                            raise LLMQuotaExhaustedError(
                                f"Quota exhausted: {body_text[:200]}",
                                provider=self._PROVIDER, model=self.model, retry_after=retry_after)
                        raise LLMRateLimitError(
                            f"Rate limit exceeded: {body_text[:200]}",
                            provider=self._PROVIDER, model=self.model, retry_after=retry_after)

                    if response.status_code >= 500:
                        if attempt < self.max_retries:
                            backoff = 0.0 if release_pin_after_refusal() else self.retry_backoff * (2 ** attempt)
                            logger.warning(
                                f"Responses request {response.status_code}, "
                                f"retry {attempt + 1}/{self.max_retries} in {backoff:.0f}s: {self.model}")
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                f"HTTP {response.status_code}", attempt, self.max_retries + 1)
                            await self._cancellable_sleep(backoff, cancellation_token)
                            attempt += 1
                            continue
                        await report_error(
                            url, duration_ms,
                            f"HTTP {response.status_code}: {body_text[:300]}", stream)
                        raise LLMServerError(
                            f"HTTP {response.status_code}: {body_text[:300]}",
                            provider=self._PROVIDER, model=self.model,
                            status_code=response.status_code)

                    if response.status_code >= 400:
                        # A 404 under our own pin: that backend does not serve this
                        # model (endpoint list changed, alias moved on). Not a dead
                        # model until a request without the pin says so. Costs no
                        # retry slot -- the request changes substantially.
                        if response.status_code == 404 and release_pin_after_refusal():
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                "404, pin released", attempt, self.max_retries + 1)
                            continue
                        # Costs no retry slot either: it happens once per request.
                        if drop_price_wish_after_refusal(response.status_code, body_text):
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                "404, price wish dropped", attempt, self.max_retries + 1)
                            continue

                        # Backstop only — the native item round-trip is the fix for
                        # the encrypted-reasoning 400s of the Chat Completions
                        # bridge. Should one still occur (defective item straight
                        # from the provider), heal exactly like the httpx client:
                        # drop the artifacts (session AND next payload) and retry
                        # once with a fresh chain. Does NOT consume a retry slot.
                        # 404 is included because the gateway answers a cross-model
                        # replay with it — but ONLY via the body test, since 404 is
                        # also "no such model", which must keep reaching the chain.
                        if (response.status_code in (400, 404) and not _enc_retried
                                and self._is_reasoning_artifact_rejection(body_text)):
                            n = heal_reasoning()
                            payload = build_payload()
                            if _tier_dropped:
                                payload.pop("service_tier", None)
                            logger.warning(
                                "Responses-%d retry: stripped reasoning artifacts from "
                                "%d message(s) (defective reasoning item). model=%s detail=%r",
                                response.status_code, n, self.model, body_text[:500])
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                f"http-{response.status_code} reasoning-items strip",
                                attempt, self.max_retries + 1)
                            continue
                        error_msg = f"HTTP {response.status_code}: {body_text[:300]}"
                        logger.error(f"Responses request failed: {error_msg}")
                        await report_error(url, duration_ms, error_msg, stream)
                        raise httpx.HTTPStatusError(error_msg, request=response.request, response=response)

                    if response_data is None and streamed:
                        # The stream ended without ``response.completed``. Whatever
                        # deltas arrived are NOT a result: the items, the usage and
                        # the backend all live in that final object, so this is
                        # retried like an unreadable body rather than assembled
                        # from fragments.
                        if attempt < self.max_retries:
                            logger.warning(
                                "Responses stream ended without a completed event, "
                                "retry %d/%d: %s", attempt + 1, self.max_retries, self.model)
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                "stream ended without completed event",
                                attempt, self.max_retries + 1)
                            await self._cancellable_sleep(self.retry_backoff, cancellation_token)
                            attempt += 1
                            continue
                        # Retries spent. Deliberately NOT an error: the agent
                        # server spells out why in its own incomplete_stream
                        # branch — an error here switches the fallback profile
                        # persistently and ends a run that has no fallback chain,
                        # far too heavy a hammer for a dropped connection. The
                        # sibling client hands over what arrived under exactly
                        # this flag; this one does the same, so that decision
                        # stays in one place instead of two.
                        logger.warning(
                            "Responses stream ended without a terminal event, "
                            "handing over %d char(s) as incomplete: %s",
                            len(partial_text), self.model)
                        ended = True
                        await self._notify_post_response({
                            "provider": self._PROVIDER, "model": self.model, "url": url,
                            "is_streaming": True, "duration_ms": duration_ms,
                            "finish_reason": "incomplete_stream",
                            "timestamp_ms": _time.time() * 1000,
                        })
                        yield {"type": "final",
                               "assistant": {"role": "assistant", "content": partial_text},
                               "finish_reason": "incomplete_stream"}
                        return

                    if response_data is None:
                        try:
                            response_data = response.json()
                        except json.JSONDecodeError as decode_error:
                            if attempt < self.max_retries:
                                logger.warning(
                                    f"Responses body JSON decode failed (len={len(body_text)}), "
                                    f"retry {attempt + 1}/{self.max_retries}: {self.model}")
                                await self._notify_retry(
                                    self._PROVIDER, self.model, url, stream,
                                    "JSON decode failed", attempt, self.max_retries + 1)
                                await self._cancellable_sleep(self.retry_backoff, cancellation_token)
                                attempt += 1
                                continue
                            await report_error(
                                url, duration_ms, f"JSON decode failed (len={len(body_text)})", stream)
                            # Typed: the fallback chain knows no JSONDecodeError
                            raise LLMServerError(
                                f"Unreadable answer after {attempt + 1} attempts (len={len(body_text)})",
                                provider=self._PROVIDER, model=self.model,
                            ) from decode_error

                    # Body-level error inside an HTTP 200 (OpenRouter proxies
                    # upstream errors this way on /responses too). Two cases are
                    # handled here instead of surfacing as assistant.error (which
                    # would trigger an unnecessary persistent model fallback):
                    body_err = response_data.get("error")

                    # 1) Transient upstream rate limit (flex-tier overload sends
                    #    "rate_limit_exceeded ... too many requests" as a body
                    #    error). Backoff and retry like the httpx client does for
                    #    body-429s — the condition clears within seconds.
                    if body_err and attempt < self.max_retries:
                        err_code = str(body_err.get("code", "")) if isinstance(body_err, dict) else ""
                        err_msg = str(body_err.get("message", "")) if isinstance(body_err, dict) else str(body_err)
                        if ("rate_limit" in err_code or err_code == "429"
                                or "too many requests" in err_msg.lower()):
                            # First 429: drop the flex tier (saturated flex queue,
                            # standard is usually fine) and retry without consuming
                            # a slot — ported from the httpx route's body-429 heal.
                            if payload.pop("service_tier", None) is not None:
                                _tier_dropped = True
                                logger.warning(
                                    f"Body rate-limit on flex tier — dropping "
                                    f"service_tier, retrying at standard: {self.model}")
                                await self._notify_retry(
                                    self._PROVIDER, self.model, url, stream,
                                    "body-429 flex->standard tier drop",
                                    attempt, self.max_retries + 1)
                                continue
                            backoff = self.retry_backoff * (2 ** attempt)
                            logger.warning(
                                f"Responses body rate-limit, retry {attempt + 1}/"
                                f"{self.max_retries} in {backoff:.0f}s: {self.model}")
                            await self._notify_retry(
                                self._PROVIDER, self.model, url, stream,
                                "body rate-limit", attempt, self.max_retries + 1)
                            await self._cancellable_sleep(backoff, cancellation_token)
                            attempt += 1
                            continue

                    # 2) Defective encrypted reasoning item reported body-level.
                    if body_err and not _enc_retried and \
                            self._is_reasoning_artifact_rejection(json.dumps(body_err, ensure_ascii=False)):
                        n = heal_reasoning()
                        payload = build_payload()
                        if _tier_dropped:
                            payload.pop("service_tier", None)
                        logger.warning(
                            "Responses body-error retry: stripped reasoning artifacts "
                            "from %d message(s) (defective reasoning item). model=%s detail=%r",
                            n, self.model, str(body_err)[:500])
                        await self._notify_retry(
                            self._PROVIDER, self.model, url, stream,
                            "body-error reasoning-items strip", attempt, self.max_retries + 1)
                        continue

                    # 3) Transient upstream failure reported body-level: the 5xx
                    #    class in a 200 envelope. Retried here because the agent
                    #    server's only lever on assistant.error is a model switch.
                    #    Code-gated, not blanket: a deterministic refusal (content
                    #    filter) must keep reaching the fallback chain at once.
                    if (body_err and attempt < self.max_retries
                            and self._is_transient_body_error(body_err)):
                        backoff = 0.0 if release_pin_after_refusal() else self.retry_backoff * (2 ** attempt)
                        logger.warning(
                            "Responses body server-error, retry %d/%d in %.0fs: %s (%s)",
                            attempt + 1, self.max_retries, backoff, self.model,
                            str(body_err)[:200])
                        await self._notify_retry(
                            self._PROVIDER, self.model, url, stream,
                            "body server-error", attempt, self.max_retries + 1)
                        await self._cancellable_sleep(backoff, cancellation_token)
                        attempt += 1
                        continue

                    # A 200 without output items (`{}`, `"output": []`) carries no
                    # answer at all; it used to become content "", which the loop
                    # finally took as the final answer. Not an incomplete one: a
                    # budget spent before any output is the loop's to report.
                    if (not body_err and not response_data.get("output")
                            and response_data.get("status") != "incomplete"):
                        if attempt < self.max_retries:
                            backoff = self.retry_backoff * (2 ** attempt)
                            logger.warning(f"Responses 200 without output, retry {attempt + 1}/"
                                           f"{self.max_retries} in {backoff:.0f}s: {self.model}")
                            await self._notify_retry(self._PROVIDER, self.model, url, stream,
                                                     "200 without output", attempt, self.max_retries + 1)
                            await self._cancellable_sleep(backoff, cancellation_token)
                            attempt += 1
                            continue
                        await report_error(url, duration_ms, "200 without output", stream)
                        raise LLMServerError(
                            f"{self.model} answered 200 without output {attempt + 1} times",
                            provider=self._PROVIDER, model=self.model)

                    routing = openrouter_routing_info(response_data)
                    if routing:
                        logger.debug("Routing %s: %s", self.model, routing)
                    ended = True
                    formatted = self._format_response(response_data)
                    await self._notify_post_response({
                        "provider": self._PROVIDER, "model": self.model, "url": url,
                        "is_streaming": stream, "duration_ms": duration_ms,
                        "response_data": response_data,
                        # Computed from status/incomplete_details only in
                        # _format_response: without it here the hooks logged a
                        # cut answer (max_output_tokens) like a complete one.
                        "finish_reason": formatted.get("finish_reason"),
                        # Own key, not just buried in response_data: the message
                        # debugger and any cost/routing audit read the flat
                        # fields, and "which backend served this call" was not
                        # answerable at all before.
                        "routing": routing,
                        # Whether WE chose the backend (LLMClient remembers only
                        # the gateway's own choices for the agent type).
                        "provider_pinned": pinned,
                        # Chat-shaped usage: session_costs.py & co. read
                        # $.prompt_tokens/$.completion_tokens from the stored
                        # usage_json — the raw Responses shape would yield 0s.
                        "usage": self._map_usage(response_data.get("usage")),
                        "timestamp_ms": _time.time() * 1000,
                    })
                    yield {"type": "final", **formatted}
                    return

            raise LLMServerError(  # pragma: no cover — loop always returns/raises
                "Responses request retries exhausted",
                provider=self._PROVIDER, model=self.model, status_code=599)
        except BaseException as error:
            # Whatever ends the request without a report yet -- a cancel while
            # it is out (what streamed so far is billed) or during a retry wait,
            # a caller abandoning the stream (GeneratorExit; awaiting is allowed
            # while it closes), an unexpected exception -- is reported here,
            # once. Nothing to report before the first request went out.
            if not ended and _request_start is not None:
                await report_error(url, (_time.time() - _request_start) * 1000,
                                   _ending_error(error), stream)
            raise

    # ------------------------------------------------------------------
    # LLMClient interface
    # ------------------------------------------------------------------

    #: Whether this class reads the gateway's event stream itself. A subclass
    #: that swaps the transport seam (``_post``) does NOT inherit a working
    #: reader — the reader speaks to httpx directly, so streaming there would
    #: silently bypass that transport. Such a subclass sets this to False and
    #: keeps the non-streaming path.
    _STREAMS_SSE = True

    def supports_streaming(self) -> bool:
        """Streaming unless the model's capabilities disable it.

        Same rule as every sibling client (httpx, openai, ollama, gemini,
        anthropic): the configuration decides, not the class. Measured
        2026-09-12 against the gateway's ``/responses``: reasoning arrives as
        ``response.reasoning_text.delta`` events long before the first answer
        token — which is what makes watching a run's thinking possible.
        """
        if not self._STREAMS_SSE:
            return False
        if self.capabilities is not None:
            if isinstance(self.capabilities, dict):
                return self.capabilities.get("streaming", True)
            if hasattr(self.capabilities, "streaming"):
                return self.capabilities.streaming
        return True

    async def chat(self, messages: list[ChatMessage], cancellation_token=None, status_scope=None, *,
                   response_format: Optional[ResponseFormat] = None) -> str:
        result = await self._request(messages, None, cancellation_token, status_scope,
                                     response_format=response_format)
        return result.get("assistant", {}).get("content", "") or ""

    async def chat_tools(self, messages: list[ChatMessage], tools: list[dict],
                         cancellation_token=None, status_scope=None, *,
                         response_format: Optional[ResponseFormat] = None) -> dict:
        return await self._request(messages, tools, cancellation_token, status_scope,
                                   response_format=response_format)

    async def chat_tools_streaming(self, messages: list[ChatMessage], tools: list[dict],
                                   cancellation_token=None, status_scope=None, *,
                                   response_format: Optional[ResponseFormat] = None):
        """Token deltas as they arrive — or one ``final`` chunk if this model
        does not stream.

        ``supports_streaming`` decides, so a model configured with
        ``capabilities.streaming: false``, and the SDK subclass whose transport
        the reader would bypass, keep the complete-result behaviour the agent
        server saw before. The final chunk is the same object either way: it
        carries the assistant, the usage and the ``finish_reason`` that the
        server's truncation and content-filter guards read.
        """
        # aclosing: the request loop must close when the caller stops reading
        # (see the Chat Completions client).
        async with aclosing(self._request_events(
                messages, tools, cancellation_token, status_scope,
                stream=self.supports_streaming(), response_format=response_format)) as events:
            async for chunk in events:
                yield chunk

    async def close(self) -> None:  # per-request AsyncClient — nothing to close
        return None
