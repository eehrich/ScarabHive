"""The OpenRouter backend that served last is pinned: order [it], no fallbacks.

Measured 2026-09-11 on Gemini: Vertex refused a history whose last turn AI
Studio had served 102 of 102 times and accepted its own 135 of 135. Every
later turn of such a run paid a 400 before landing on AI Studio anyway, and
each backend switch cost the prompt cache. A soft order does not hold that:
``allow_fallbacks: false`` only keeps out backends OUTSIDE the list, and an
entry without any order is load-balanced freely by the gateway (22.09.2026:
one coder call landed on a cold backend and cost four times its neighbours).
So the pin is hard, and a refusal -- only a refusal -- releases it for that
call. Shared by all three OpenRouter routes (httpx chat, Responses, SDK).

The metadata names a backend by display name, provider.order takes slugs. The
translation is the gateway's own provider list, never a table in code.
"""
from __future__ import annotations

import asyncio
import copy
import json
import sys
import time
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parents[3]))

from agent_system.llm import backend_affinity
from agent_system.llm.models import ChatMessage
from agent_system.llm.tls import httpx_verify
from plugins.llm_openai_compat import openrouter_routing
from plugins.llm_openai_compat.httpx_client import (
    HTTPXOpenAIClient,
    openrouter_routing_info,
)
from plugins.llm_openai_compat.openrouter_routing import routing_pinned_to_last_backend
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient
from plugins.llm_openrouter.openrouter_sdk_client import OpenRouterSDKClient

OPENROUTER = "https://openrouter.ai/api/v1"
VERTEX_FIRST = {"order": ["google-vertex", "google-ai-studio"], "allow_fallbacks": False}
AI_STUDIO_ONLY = ["google-ai-studio"]
VERTEX_ONLY = ["google-vertex"]
# GET /providers, excerpt as measured 2026-09-11. Vertex's display name is plain
# "Google": nothing in code could have derived that from the slug.
PROVIDERS = {"data": [
    {"name": "Google", "slug": "google-vertex"},
    {"name": "Google AI Studio", "slug": "google-ai-studio"},
    {"name": "DeepInfra", "slug": "deepinfra"},
    {"name": "StreamLake", "slug": "streamlake"},
]}


def _meta(backend):
    return {"endpoints": {"available": [{"provider": backend, "selected": True}]}}


def _history(backend):
    return [ChatMessage(role="user", content="hi"),
            ChatMessage(role="assistant", content="ok", served_by=backend),
            ChatMessage(role="user", content="next")]


@pytest.fixture(autouse=True)
def provider_list(monkeypatch):
    """The list is process-wide state: every test starts with none loaded."""
    monkeypatch.setattr(openrouter_routing, "_provider_slugs", {})
    monkeypatch.setattr(openrouter_routing, "_provider_slugs_loaded_at", float("-inf"))


@pytest.fixture(autouse=True)
def model_list(monkeypatch):
    """The model catalogue, as if loaded just now and empty: no test asks the network."""
    from plugins.llm_openai_compat import openai_responses_client
    monkeypatch.setattr(openai_responses_client, "_model_ids", {})
    monkeypatch.setattr(openai_responses_client, "_model_ids_loaded_at", time.monotonic())
    monkeypatch.setattr(openai_responses_client, "_newest_refused_until", {})
    return openai_responses_client._model_ids


@pytest.fixture
def published(provider_list, monkeypatch):
    """The list as if loaded just now -- for tests about the order, not the load."""
    monkeypatch.setattr(openrouter_routing, "_provider_slugs",
                        {p["name"]: p["slug"] for p in PROVIDERS["data"]})
    monkeypatch.setattr(openrouter_routing, "_provider_slugs_loaded_at", time.monotonic())


@pytest.fixture
def lookup(monkeypatch):
    """The routes' call into the provider list, recorded: each must hand over
    its own TLS setting."""
    table = {p["name"]: p["slug"] for p in PROVIDERS["data"]}
    fake = AsyncMock(side_effect=lambda base_url, name, verify: table.get(name))
    monkeypatch.setattr(openrouter_routing, "_provider_slug", fake)
    return fake


@pytest.mark.parametrize("body", [
    {"openrouter_metadata": {"endpoints": {"available": [{"provider": {"id": 7}, "selected": True}]}}},
    {"openrouter_metadata": {"endpoints": {}}, "provider": ["Google"]},
], ids=["selected-entry", "top-level-fallback"])
def test_a_backend_that_is_not_a_name_is_not_recorded(body):
    """served_by is a str field, filled after the model has answered."""
    assert "selected" not in (openrouter_routing_info(body) or {})


@pytest.mark.usefixtures("published")
class TestTheOrder:
    @pytest.mark.parametrize("order, backend, expected", [
        (["google-vertex", "google-ai-studio"], "Google AI Studio", ["google-ai-studio"]),
        (["google-ai-studio", "google-vertex"], "Google", ["google-vertex"]),
        (["deepinfra/fp8", "streamlake/fp8"], "StreamLake", ["streamlake/fp8"]),  # suffix stays
    ])
    async def test_the_last_backend_becomes_the_only_one(self, order, backend, expected):
        routing = {"order": list(order), "allow_fallbacks": False}
        sent = await routing_pinned_to_last_backend(routing, _history(backend), OPENROUTER, True)
        assert sent["order"] == expected
        assert sent["allow_fallbacks"] is False
        assert routing == {"order": order, "allow_fallbacks": False}  # config untouched

    async def test_an_entry_without_an_order_is_pinned_too(self):
        """The gateway load-balances such an entry freely -- the case this was
        built for (kimi-k3, 22.09.2026)."""
        for routing in (None, {}, {"allow_fallbacks": True}):
            sent = await routing_pinned_to_last_backend(
                routing, _history("Google AI Studio"), OPENROUTER, True)
            assert sent["order"] == AI_STUDIO_ONLY
            assert sent["allow_fallbacks"] is False
        assert routing == {"allow_fallbacks": True}  # config untouched

    async def test_the_other_keys_of_the_entry_survive(self):
        routing = {"order": ["deepinfra/fp8", "streamlake/fp8"], "quantizations": ["fp8"],
                   "allow_fallbacks": False}
        sent = await routing_pinned_to_last_backend(routing, _history("DeepInfra"), OPENROUTER, True)
        assert sent == {"order": ["deepinfra/fp8"], "quantizations": ["fp8"],
                        "allow_fallbacks": False}

    async def test_the_latest_backend_wins(self):
        messages = [ChatMessage(role="assistant", content="1", served_by="Google"),
                    ChatMessage(role="assistant", content="2", served_by="Google AI Studio")]
        sent = await routing_pinned_to_last_backend(dict(VERTEX_FIRST), messages, OPENROUTER, True)
        assert sent["order"] == AI_STUDIO_ONLY

    async def test_dict_messages_work_like_objects(self):
        messages = [{"role": "assistant", "content": "", "served_by": "Google AI Studio"}]
        sent = await routing_pinned_to_last_backend(dict(VERTEX_FIRST), messages, OPENROUTER, True)
        assert sent["order"] == AI_STUDIO_ONLY

    @pytest.mark.parametrize("routing, messages", [
        (VERTEX_FIRST, [ChatMessage(role="user", content="first turn")]),   # nothing known
        (None, [ChatMessage(role="user", content="first turn")]),
        ({"order": ["google-ai-studio"], "allow_fallbacks": False},
         _history("Google AI Studio")),                        # already exactly that
        ({"order": ["deepinfra/fp8"]}, _history("StreamLake")),  # not configured: not added
        (VERTEX_FIRST, _history("Some New Host")),             # not in the gateway's list
    ])
    async def test_nothing_to_pin_returns_the_configuration(self, routing, messages):
        assert await routing_pinned_to_last_backend(routing, messages, OPENROUTER, True) is routing


class _Gateway:
    """Stands in for httpx.AsyncClient on the provider-list GET."""

    def __init__(self, answer):
        self.answer, self.urls = answer, []

    def __call__(self, *args, **kwargs):
        self.client_kwargs = kwargs
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        self.urls.append(url)
        if isinstance(self.answer, BaseException):
            raise self.answer
        return httpx.Response(200, json=self.answer, request=httpx.Request("GET", url))


class TestTheProviderList:
    async def test_the_translation_comes_from_the_gateway(self, monkeypatch):
        gateway = _Gateway(PROVIDERS)
        monkeypatch.setattr(httpx, "AsyncClient", gateway)
        sent = await routing_pinned_to_last_backend(
            {"order": ["google-ai-studio", "google-vertex"]}, _history("Google"), OPENROUTER, True)
        assert sent["order"] == VERTEX_ONLY
        assert gateway.urls == [OPENROUTER + "/providers"]

    async def test_a_known_backend_is_not_looked_up_again_a_new_one_is(self, monkeypatch):
        gateway = _Gateway(PROVIDERS)
        monkeypatch.setattr(httpx, "AsyncClient", gateway)
        await routing_pinned_to_last_backend(dict(VERTEX_FIRST), _history("Google AI Studio"), OPENROUTER, True)
        monkeypatch.setattr(openrouter_routing, "_provider_slugs_loaded_at", float("-inf"))
        await routing_pinned_to_last_backend(dict(VERTEX_FIRST), _history("Google AI Studio"), OPENROUTER, True)
        assert len(gateway.urls) == 1
        await routing_pinned_to_last_backend(dict(VERTEX_FIRST), _history("New Host"), OPENROUTER, True)
        assert len(gateway.urls) == 2

    async def test_the_list_is_fetched_with_the_callers_tls_setting(self, monkeypatch):
        gateway = _Gateway(PROVIDERS)
        monkeypatch.setattr(httpx, "AsyncClient", gateway)
        await routing_pinned_to_last_backend(
            dict(VERTEX_FIRST), _history("Google AI Studio"), OPENROUTER, "tls-context")
        assert gateway.client_kwargs["verify"] == "tls-context"

    async def test_a_malformed_entry_does_not_cost_the_others(self, monkeypatch):
        answer = {"data": [{"name": "Broken"}, {"slug": "orphan"}, "not a record",
                           *PROVIDERS["data"]]}
        monkeypatch.setattr(httpx, "AsyncClient", _Gateway(answer))
        sent = await routing_pinned_to_last_backend(
            dict(VERTEX_FIRST), _history("Google AI Studio"), OPENROUTER, True)
        assert sent["order"] == AI_STUDIO_ONLY

    async def test_a_cancelled_load_is_retried_by_the_next_request(self, monkeypatch):
        gateway = _Gateway(asyncio.CancelledError())
        monkeypatch.setattr(httpx, "AsyncClient", gateway)
        with pytest.raises(asyncio.CancelledError):
            await routing_pinned_to_last_backend(
                dict(VERTEX_FIRST), _history("Google AI Studio"), OPENROUTER, True)
        gateway.answer = PROVIDERS
        sent = await routing_pinned_to_last_backend(
            dict(VERTEX_FIRST), _history("Google AI Studio"), OPENROUTER, True)
        assert sent["order"] == AI_STUDIO_ONLY
        assert len(gateway.urls) == 2

    async def test_an_unreachable_list_pins_nothing_and_is_not_asked_at_once_again(self, monkeypatch):
        gateway = _Gateway(httpx.ConnectError("down"))
        monkeypatch.setattr(httpx, "AsyncClient", gateway)
        for _ in range(2):
            sent = await routing_pinned_to_last_backend(
                VERTEX_FIRST, _history("Google AI Studio"), OPENROUTER, True)
            assert sent is VERTEX_FIRST
        assert len(gateway.urls) == 1


def _ok():
    return httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})


@pytest.mark.usefixtures("published")
class TestTheResponsesRoutes:
    def _client(self, cls=OpenAIResponsesClient):
        # Not the default TLS setting: the route asserts must be able to tell
        # the client's own setting from the one a call site would use anyway.
        client = cls(model="~google/gemini-flash-latest", api_key="k",
                     base_url=OPENROUTER, provider_routing=dict(VERTEX_FIRST),
                     ssl_verify=False, max_retries=1, retry_backoff=0.0)
        client._post = AsyncMock(return_value=_ok())
        return client

    def test_format_response_records_the_serving_backend(self):
        c = self._client()
        data = {"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}], "openrouter_metadata": _meta("Google AI Studio")}
        assert c._format_response(data)["assistant"]["served_by"] == "Google AI Studio"
        assert "served_by" not in c._format_response({"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})["assistant"]

    async def test_the_request_is_pinned(self, lookup):
        c = self._client()
        await c.chat_tools(_history("Google AI Studio"), [])
        assert c._post.call_args.args[2]["provider"]["order"] == AI_STUDIO_ONLY
        assert lookup.call_args.args == (OPENROUTER, "Google AI Studio", httpx_verify(c.ssl_verify))

    async def test_the_sdk_route_sends_the_pinned_order(self):
        c = self._client(OpenRouterSDKClient)
        await c.chat_tools(_history("Google AI Studio"), [])
        kwargs = c._to_sdk_kwargs(c._post.call_args.args[2])
        assert kwargs["provider"]["order"] == AI_STUDIO_ONLY

    async def test_off_openrouter_the_list_is_never_asked(self, lookup):
        c = self._client()
        c.base_url = "https://llm-proxy.internal/v1"
        await c.chat_tools(_history("Google AI Studio"), [])
        assert lookup.call_count == 0
        assert c._post.call_args.args[2]["provider"] == VERTEX_FIRST

    @pytest.mark.parametrize("rejection", [
        httpx.Response(400, text="encrypted reasoning produced under a different model"),
        httpx.Response(200, json={"error": {"code": 400, "message": "Thought signature is not valid"}}),
    ], ids=["http-400", "body-error"])
    async def test_a_healed_retry_keeps_the_pin(self, rejection):
        c = self._client()
        c._post = AsyncMock(side_effect=[rejection, _ok()])
        await c.chat_tools(_history("Google AI Studio"), [])
        sent = [call.args[2] for call in c._post.call_args_list]
        assert len(sent) == 2
        assert all(p["provider"]["order"] == AI_STUDIO_ONLY for p in sent)


def _httpx(base_url=OPENROUTER):
    # Not the default TLS setting, for the same reason as in the Responses tests.
    client = HTTPXOpenAIClient(model="~google/gemini-flash-latest", api_key="k",
                               base_url=base_url, verify=False,
                               max_retries=1, retry_backoff=0.01)
    client.provider_routing = dict(VERTEX_FIRST)
    return client


@pytest.mark.usefixtures("published")
class TestTheChatRoute:
    def test_format_response_records_the_serving_backend(self):
        data = {"choices": [{"message": {"role": "assistant", "content": "x"},
                             "finish_reason": "stop"}],
                "openrouter_metadata": _meta("Google AI Studio")}
        assert _httpx()._format_response(data)["assistant"]["served_by"] == "Google AI Studio"

    async def test_the_non_streaming_payload_is_pinned(self, lookup):
        client = _httpx()
        response = httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "x"},
                               "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
            request=httpx.Request("POST", OPENROUTER + "/chat/completions"),
        )
        with patch("httpx.AsyncClient") as mock_async_client:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=response)
            mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
            await client._make_request_non_streaming(_history("Google AI Studio"), tools=[])
        sent = mock_client.post.call_args.kwargs["json"]
        assert sent["provider"]["order"] == AI_STUDIO_ONLY
        assert all("served_by" not in m for m in sent["messages"])
        assert lookup.call_args.args == (OPENROUTER, "Google AI Studio", client._verify)

    async def test_off_openrouter_the_list_is_never_asked(self, lookup):
        proxy = "https://llm-proxy.internal/v1"
        client = _httpx(base_url=proxy)
        response = httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "x"},
                               "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}},
            request=httpx.Request("POST", proxy + "/chat/completions"),
        )
        with patch("httpx.AsyncClient") as mock_async_client:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=response)
            mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
            await client._make_request_non_streaming(_history("Google AI Studio"), tools=[])
        assert "provider" not in mock_client.post.call_args.kwargs["json"]
        assert lookup.call_count == 0

    async def test_off_openrouter_the_stream_does_not_ask_either(self, lookup):
        client = _httpx(base_url="https://llm-proxy.internal/v1")
        chunk = {"id": "c", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "x"},
                                         "finish_reason": "stop"}]}
        body = "data: " + json.dumps(chunk) + "\ndata: [DONE]\n"
        with patch("httpx.AsyncClient") as mock_async_client:
            stream_response = AsyncMock()
            stream_response.status_code = 200
            stream_response.headers = {}

            async def aiter_bytes():
                yield body.encode("utf-8")
            stream_response.aiter_bytes = aiter_bytes
            stream_response.__aenter__.return_value = stream_response
            stream_response.__aexit__.return_value = None
            mock_client = AsyncMock()
            mock_client.__aenter__.return_value = mock_client
            mock_client.__aexit__.return_value = None
            mock_client.stream = Mock(return_value=stream_response)
            mock_async_client.return_value = mock_client

            await client.chat_tools(_history("Google AI Studio"), [])

        assert "provider" not in mock_client.stream.call_args.kwargs["json"]
        assert lookup.call_count == 0

    @pytest.mark.parametrize("ending", ["done", "done-in-tail-buffer", "no-done"])
    async def test_the_stream_is_pinned_and_records_the_backend(self, ending, lookup):
        """Three places assemble the streamed assistant message: [DONE] in the
        chunk loop, [DONE] left in the tail buffer, a stream that just ends."""
        client = _httpx()
        client.set_app_title("scorer_agent")
        chunks = [
            {"id": "c", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "x"},
                                     "finish_reason": None}]},
            {"id": "c", "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
             "openrouter_metadata": _meta("StreamLake")},
        ]
        lines = ["data: " + json.dumps(c) for c in chunks]
        if ending == "done":
            body = "\n".join(lines + ["data: [DONE]"]) + "\n"
        elif ending == "done-in-tail-buffer":
            body = "\n".join(lines + ["data: [DONE]"])
        else:
            body = "\n".join(lines) + "\n"

        with patch("httpx.AsyncClient") as mock_async_client:
            stream_response = AsyncMock()
            stream_response.status_code = 200
            stream_response.headers = {}

            async def aiter_bytes():
                yield body.encode("utf-8")
            stream_response.aiter_bytes = aiter_bytes
            stream_response.__aenter__.return_value = stream_response
            stream_response.__aexit__.return_value = None
            mock_client = AsyncMock()
            mock_client.__aenter__.return_value = mock_client
            mock_client.__aexit__.return_value = None
            mock_client.stream = Mock(return_value=stream_response)
            mock_async_client.return_value = mock_client

            result = await client.chat_tools(_history("Google AI Studio"), [])

        sent = mock_client.stream.call_args.kwargs["json"]
        assert sent["provider"]["order"] == AI_STUDIO_ONLY
        assert result["assistant"]["served_by"] == "StreamLake"
        assert lookup.call_args.args == (OPENROUTER, "Google AI Studio", client._verify)
        # Pinned by its history: the answer is no news about the agent type.
        assert client.recent_backend() is None


class TestTheAgentTypesBackend:
    """A run's first call starts where the agent type was served last.

    Its history names no backend yet, but the prompt it shares with every
    other run of its type is cached there. Measured on one deployment,
    first calls of pipeline runs: 57.8 % read from cache within 5 min of the
    type's previous call on the same backend, 27.8 % on another; 22.5 % vs
    9.0 % within 30 min; past 30 min about 1 % either way.
    """

    FIRST_TURN = [ChatMessage(role="user", content="first turn")]

    @pytest.mark.usefixtures("published")
    async def test_a_run_without_history_starts_on_the_recent_backend(self):
        sent = await routing_pinned_to_last_backend(
            dict(VERTEX_FIRST), self.FIRST_TURN, OPENROUTER, True, recent_backend="Google AI Studio")
        assert sent["order"] == AI_STUDIO_ONLY

    @pytest.mark.usefixtures("published")
    async def test_the_runs_own_history_wins(self):
        # Only the run's own turns say which backend verifies the reasoning they replay.
        sent = await routing_pinned_to_last_backend(
            {"order": ["google-ai-studio", "google-vertex"]}, _history("Google"), OPENROUTER, True,
            recent_backend="Google AI Studio")
        assert sent["order"] == VERTEX_ONLY

    def test_the_backend_is_kept_per_agent_type_and_model(self):
        backend_affinity.remember("plan_coordinator", "m", "StreamLake")
        assert backend_affinity.recent("plan_coordinator", "m", None) == "StreamLake"
        assert backend_affinity.recent("review_panel", "m", None) is None
        assert backend_affinity.recent("plan_coordinator", "other/model", None) is None
        assert backend_affinity.recent(None, "m", None) is None

    @pytest.mark.parametrize("minutes, elapsed, expected", [
        (None, 29 * 60, "StreamLake"),        # the default window: 30 min
        (None, 31 * 60, None),
        (5, 4 * 60, "StreamLake"),
        (5, 6 * 60, None),
        (0, 0, None),                         # 0 turns it off
    ])
    def test_the_window(self, monkeypatch, minutes, elapsed, expected):
        now = [1000.0]
        monkeypatch.setattr(backend_affinity.time, "monotonic", lambda: now[0])
        backend_affinity.remember("agent", "m", "StreamLake")
        now[0] += elapsed
        assert backend_affinity.recent("agent", "m", minutes) == expected

    @pytest.mark.usefixtures("published")
    async def test_the_responses_route_starts_the_next_run_where_the_type_was_served(self):
        def served(backend):
            return httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}], "openrouter_metadata": _meta(backend)})

        first = TestTheResponsesRoutes()._client()
        first.set_app_title("plan_coordinator")
        first._post = AsyncMock(return_value=served("Google AI Studio"))
        await first.chat_tools(list(self.FIRST_TURN), [])
        assert first._post.call_args.args[2]["provider"]["order"] == VERTEX_FIRST["order"]

        # Another run of the same type -- on a client of its own, as parallel
        # sub-agents, escalation and fallback get one.
        second = TestTheResponsesRoutes()._client()
        second.set_app_title("plan_coordinator")
        await second.chat_tools(list(self.FIRST_TURN), [])
        assert second._post.call_args.args[2]["provider"]["order"] == AI_STUDIO_ONLY

        other_type = TestTheResponsesRoutes()._client()
        other_type.set_app_title("review_panel")
        await other_type.chat_tools(list(self.FIRST_TURN), [])
        assert other_type._post.call_args.args[2]["provider"]["order"] == VERTEX_FIRST["order"]

    @pytest.mark.usefixtures("published")
    async def test_the_chat_route_starts_the_next_run_where_the_type_was_served(self):
        def answer(backend):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"role": "assistant", "content": "x"},
                                   "finish_reason": "stop"}],
                      "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                      "openrouter_metadata": _meta(backend)},
                request=httpx.Request("POST", OPENROUTER + "/chat/completions"))

        sent = []
        for backend in ("Google AI Studio", "Google"):
            client = _httpx()
            client.set_app_title("draft_scorer")
            with patch("httpx.AsyncClient") as mock_async_client:
                mock_client = AsyncMock()
                mock_client.post = AsyncMock(return_value=answer(backend))
                mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
                mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
                await client._make_request_non_streaming(list(self.FIRST_TURN), tools=[])
            sent.append(mock_client.post.call_args.kwargs["json"]["provider"]["order"])
        assert sent == [VERTEX_FIRST["order"], AI_STUDIO_ONLY]

    async def test_a_failed_attempt_or_an_unnamed_client_remembers_nothing(self):
        client = _httpx()
        await client._notify_post_response(
            {"model": client.model, "routing": {"selected": "Google AI Studio"}})
        client.set_app_title("draft_scorer")
        await client._notify_retry("openai_httpx", client.model, OPENROUTER, False, "429", 0, 2,
                                   response_data={"openrouter_metadata": _meta("Google AI Studio")})
        await client._notify_post_response(
            {"model": client.model, "error": "boom", "routing": {"selected": "Google AI Studio"}})
        assert client.recent_backend() is None
        await client._notify_post_response(
            {"model": client.model, "routing": {"selected": "Google AI Studio"}})
        assert client.recent_backend() == "Google AI Studio"

    def test_the_model_entry_sets_the_window(self):
        client = _httpx()
        client.set_app_title("agent")
        backend_affinity.remember("agent", client.model, "StreamLake")
        client.provider_affinity_minutes = 0
        assert client.recent_backend() is None


@pytest.mark.usefixtures("published")
class TestARefusalReleasesThePin:
    """One backend and no fallbacks means a refusal reaches the client.

    That is the point: nothing is routed around silently. The retry then goes
    out as the model entry is configured -- for an entry with an order that
    list again, for one without any the gateway chooses -- and the agent type
    stops starting there until a backend answers again.

    Every payload is snapshotted AS SENT: the clients mutate the one payload
    dict, so a mock's recorded call shows its last state, not the state that
    travelled.
    """

    FIRST_TURN = [ChatMessage(role="user", content="first turn")]
    PINNED = {"order": AI_STUDIO_ONLY, "allow_fallbacks": False}

    def _responses(self, routing, answers):
        client = OpenAIResponsesClient(model="~google/gemini-flash-latest", api_key="k",
                                       base_url=OPENROUTER, provider_routing=routing,
                                       ssl_verify=False, max_retries=1, retry_backoff=0.0)
        client.set_app_title("draft_generator")
        backend_affinity.remember("draft_generator", client.model, "Google AI Studio")
        sent = []

        async def post(_client, _url, payload, **_kwargs):
            sent.append(copy.deepcopy(payload.get("provider")))
            return answers[len(sent) - 1]
        client._post = post
        return client, sent

    @pytest.mark.parametrize("refusal", [
        httpx.Response(429, text="rate limited"),
        httpx.Response(503, text="upstream unavailable"),
        httpx.Response(200, json={"error": {"code": "server_error", "message": "upstream"},
                                  "output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]}),
        httpx.Response(200, json={"error": {"code": 429, "message": "rate-limited upstream"}}),
        httpx.Response(200, json={"error": {"code": 429, "message": "You exceeded your current quota"}}),
    ], ids=["http-429", "http-5xx", "body-error", "body-429", "body-quota"])
    async def test_the_responses_route_retries_without_the_pin(self, refusal):
        client, sent = self._responses(
            dict(VERTEX_FIRST), [refusal, httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})])
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [self.PINNED, VERTEX_FIRST]
        # And the type stops starting there until something answers again.
        assert client.recent_backend() is None

    @pytest.mark.parametrize("refusal", [
        httpx.Response(429, text="rate limited"),
        httpx.Response(200, json={"error": {"code": 429, "message": "rate-limited upstream"}}),
    ], ids=["http-429", "body-429"])
    async def test_the_responses_route_leaves_a_limited_backend_without_spending_a_retry(self, refusal):
        """Else a client without retries reports the one backend's limit as the model's, and every agent is
        kept off a model that other backends still answer for."""
        client, sent = self._responses(
            dict(VERTEX_FIRST), [refusal, httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})])
        client.max_retries = 0
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [self.PINNED, VERTEX_FIRST]

    async def test_an_entry_without_an_order_retries_with_no_provider_at_all(self):
        client, sent = self._responses(
            None, [httpx.Response(429, text="rate limited"),
                   httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})])
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [self.PINNED, None]

    async def test_a_healed_retry_is_not_a_refusal(self):
        """An encrypted-reasoning 400 is the backend answering, not refusing:
        the heal stays on it, or the replayed chain breaks again."""
        client, sent = self._responses(dict(VERTEX_FIRST), [
            httpx.Response(400, text="encrypted reasoning produced under a different model"),
            httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})])
        await client.chat_tools(_history("Google AI Studio"), [])
        assert sent == [self.PINNED, self.PINNED]
        assert client.recent_backend() == "Google AI Studio"


    #: What the gateway answers when the pinned backend does not serve the
    #: model -- measured against it on 22.09.2026 with a Gemini backend pinned
    #: on a DeepSeek model.
    NO_ENDPOINTS = {"error": {"message": "No endpoints found for ~google/gemini-flash-latest.",
                              "code": 404,
                              "metadata": {"routing_funnel": [
                                  {"step": "Initial Endpoints", "endpoint_count": 44},
                                  {"step": "Filter by Fallback", "endpoint_count": 0}]}}}

    async def test_a_backend_that_does_not_serve_the_model_releases_the_pin(self):
        """Otherwise the hard pin kills a call every other backend could answer."""
        client, sent = self._responses(dict(VERTEX_FIRST), [
            httpx.Response(404, json=self.NO_ENDPOINTS),
            httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})])
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [self.PINNED, VERTEX_FIRST]
        assert client.recent_backend() is None

    async def test_the_chat_route_releases_on_404_too(self):
        client = _httpx()
        client.set_app_title("draft_generator")
        backend_affinity.remember("draft_generator", client.model, "Google AI Studio")
        answers = [
            httpx.Response(404, json=self.NO_ENDPOINTS,
                           request=httpx.Request("POST", OPENROUTER + "/chat/completions")),
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "x"},
                                                   "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                                "total_tokens": 2}},
                           request=httpx.Request("POST", OPENROUTER + "/chat/completions")),
        ]
        sent = []

        async def post(**kwargs):
            sent.append(copy.deepcopy(kwargs["json"].get("provider")))
            return answers[len(sent) - 1]

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_client = AsyncMock()
            mock_client.post = post
            mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
            await client._make_request_non_streaming(list(self.FIRST_TURN), tools=[])
        assert sent == [self.PINNED, VERTEX_FIRST]

    async def test_an_unpinned_404_still_reaches_the_caller(self):
        """A model nobody serves must not be retried into silence."""
        answer = httpx.Response(404, json=self.NO_ENDPOINTS,
                                request=httpx.Request("POST", OPENROUTER + "/responses"))
        client, sent = self._responses(None, [answer] * 2)
        backend_affinity.clear()   # nothing known: no pin to release
        with pytest.raises(Exception) as caught:
            await client.chat_tools(list(self.FIRST_TURN), [])
        assert "404" in str(caught.value)
        assert sent == [None]

    async def test_a_refused_pin_does_not_wait_out_the_rate_limit_backoff(self, monkeypatch):
        """Another backend can answer at once -- the wait was the price of a
        fallthrough that does not happen any more."""
        slept = []
        monkeypatch.setattr(OpenAIResponsesClient, "_cancellable_sleep",
                            AsyncMock(side_effect=lambda d, t: slept.append(d)))
        client, _ = self._responses(dict(VERTEX_FIRST), [httpx.Response(503, text="down"),
                                                         httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}]})])
        client.retry_backoff = 30.0
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert slept == [0.0]

    @pytest.mark.parametrize("refusal", [
        {"status": 429, "text": "rate limited"},
        {"status": 503, "text": "upstream unavailable"},
        {"status": 200, "json": {"error": {"code": 429, "message": "rate-limited upstream"}}},
        {"status": 200, "json": {"error": {"code": 429, "message": "You exceeded your current quota"}}},
    ], ids=["http-429", "http-5xx", "body-429", "body-quota"])
    async def test_the_chat_route_retries_without_the_pin(self, refusal):
        client = _httpx()
        client.set_app_title("draft_generator")
        backend_affinity.remember("draft_generator", client.model, "Google AI Studio")
        answers = [
            httpx.Response(refusal["status"],
                           request=httpx.Request("POST", OPENROUTER + "/chat/completions"),
                           **{k: v for k, v in refusal.items() if k != "status"}),
            httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "x"},
                                                   "finish_reason": "stop"}],
                                      "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                                "total_tokens": 2}},
                           request=httpx.Request("POST", OPENROUTER + "/chat/completions")),
        ]
        sent = []

        async def post(**kwargs):
            sent.append(copy.deepcopy(kwargs["json"].get("provider")))
            return answers[len(sent) - 1]

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_client = AsyncMock()
            mock_client.post = post
            mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
            await client._make_request_non_streaming(list(self.FIRST_TURN), tools=[])
        assert sent == [self.PINNED, VERTEX_FIRST]
        assert client.recent_backend() is None


def _answer(served, text="ok"):
    """A Responses answer of *served*: a reasoning item and the text, as the alias resolved it."""
    return {"model": served, "output": [
        {"type": "reasoning", "id": f"rs_{served}_{text}", "encrypted_content": "sig", "summary": []},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}]}


class TestARunStaysOnTheModelItsAliasResolvedTo:
    """OpenRouter walks an alias down to an older model when the newest fails (a 504
    from 3.8 -> 3.7). A shorts_producer run on 30.09.2026 flipped between them on
    23 of 69 calls, and every flip found a cold prompt cache."""

    ALIAS = "~google/gemini-flash-latest"

    def _client(self, answers, model=ALIAS, base_url=OPENROUTER):
        client = OpenAIResponsesClient(model=model, api_key="k", base_url=base_url,
                                       ssl_verify=False, max_retries=1, retry_backoff=0.0)
        sent = []

        async def post(_client, _url, payload, **_kwargs):
            sent.append(copy.deepcopy(payload))
            answer = answers[len(sent) - 1]
            return answer if isinstance(answer, httpx.Response) else httpx.Response(200, json=answer)
        client._post = post
        return client, sent

    def _turn(self, client, served, text="ok"):
        assistant = client._format_response(_answer(served, text))["assistant"]
        return ChatMessage(role="assistant", content=assistant["content"],
                           reasoning_details=assistant["reasoning_details"])

    async def test_the_next_call_goes_to_the_model_that_answered(self):
        client, sent = self._client([_answer("google/gemini-3.8-flash"), _answer("google/gemini-3.8-flash")])
        history = [ChatMessage(role="user", content="go")]
        first = await client.chat_tools(history, [])
        history += [ChatMessage(role="assistant", content=first["assistant"]["content"],
                                reasoning_details=first["assistant"]["reasoning_details"]),
                    ChatMessage(role="user", content="next")]
        await client.chat_tools(history, [])
        assert [p["model"] for p in sent] == [self.ALIAS, "google/gemini-3.8-flash"]

    async def test_a_turn_another_model_answered_is_not_replayed_to_it(self):
        """Its encrypted items verify only on the model that wrote them."""
        client, sent = self._client([_answer("google/gemini-3.8-flash")])
        history = [ChatMessage(role="user", content="go"),
                   self._turn(client, "google/gemini-3.7-flash", "old"),
                   ChatMessage(role="user", content="next"),
                   self._turn(client, "google/gemini-3.8-flash", "new"),
                   ChatMessage(role="user", content="again")]
        await client.chat_tools(history, [])
        replayed = [i["id"] for i in sent[0]["input"] if i.get("type") == "reasoning"]
        assert sent[0]["model"] == "google/gemini-3.8-flash"
        assert replayed == ["rs_google/gemini-3.8-flash_new"]

    async def test_plain_reasoning_text_of_a_sibling_model_is_replayed(self):
        """Text without encrypted content verifies nowhere, so it binds to no model: after a 429
        had the alias answer from a sibling, the run's earlier turns lost their reasoning."""
        client, sent = self._client([_answer("google/gemini-3.8-flash")])
        old = self._turn(client, "google/gemini-3.7-flash", "old")
        for item in old.reasoning_details[0]["items"]:
            item.pop("encrypted_content", None)
            if item["type"] == "reasoning":
                item["content"] = [{"type": "reasoning_text", "text": "thinking"}]
        history = [ChatMessage(role="user", content="go"), old, ChatMessage(role="user", content="next"),
                   self._turn(client, "google/gemini-3.8-flash", "new"), ChatMessage(role="user", content="again")]
        await client.chat_tools(history, [])
        replayed = [i["id"] for i in sent[0]["input"] if i.get("type") == "reasoning"]
        assert sent[0]["model"] == "google/gemini-3.8-flash"
        assert replayed == ["rs_google/gemini-3.7-flash_old", "rs_google/gemini-3.8-flash_new"]

    async def test_a_merged_turn_with_a_foreign_half_is_rebuilt_whole(self):
        """The message validator merges consecutive assistant turns, blocks and calls alike. Replayed
        in part, the request lost the 3.7 half's call and kept its output: a 400 on every request."""
        client, sent = self._client([_answer("google/gemini-3.8-flash")])
        old = self._turn(client, "google/gemini-3.7-flash", "old")
        new = self._turn(client, "google/gemini-3.8-flash", "new")
        for turn, call in ((old, "c1"), (new, "c2")):
            turn.reasoning_details[0]["items"].append(
                {"type": "function_call", "call_id": call, "name": "echo", "arguments": "{}"})
        merged = ChatMessage(role="assistant", content="",
                             tool_calls=[{"id": c, "type": "function", "function": {"name": "echo", "arguments": "{}"}}
                                         for c in ("c1", "c2")],
                             reasoning_details=old.reasoning_details + new.reasoning_details)
        history = [ChatMessage(role="user", content="go"), merged,
                   ChatMessage(role="tool", tool_call_id="c1", content="1"),
                   ChatMessage(role="tool", tool_call_id="c2", content="2")]
        await client.chat_tools(history, [])
        calls = [i["call_id"] for i in sent[0]["input"] if i.get("type") == "function_call"]
        assert sent[0]["model"] == "google/gemini-3.8-flash" and calls == ["c1", "c2"]

    async def test_a_merged_turn_whose_other_half_has_no_block_is_rebuilt_whole(self):
        """The other half came from another route (no Responses block): its call was missing."""
        client, sent = self._client([_answer("google/gemini-3.8-flash")])
        own = self._turn(client, "google/gemini-3.8-flash", "own")
        merged = ChatMessage(role="assistant", content="own and other",
                             tool_calls=[{"id": "c2", "type": "function", "function": {"name": "echo", "arguments": "{}"}}],
                             reasoning_details=own.reasoning_details)
        history = [ChatMessage(role="user", content="go"), merged, ChatMessage(role="tool", tool_call_id="c2", content="2")]
        await client.chat_tools(history, [])
        calls = [i["call_id"] for i in sent[0]["input"] if i.get("type") == "function_call"]
        assert calls == ["c2"]

    async def test_the_newest_turn_decides_even_without_a_record(self):
        """A turn that names no served model is the alias's: the run is not pinned to an older one."""
        client, sent = self._client([_answer("google/gemini-3.8-flash")])
        newest = self._turn(client, "google/gemini-3.8-flash", "new")
        del newest.reasoning_details[0]["served_model"]
        history = [ChatMessage(role="user", content="go"), self._turn(client, "google/gemini-3.7-flash", "old"),
                   ChatMessage(role="user", content="next"), newest, ChatMessage(role="user", content="again")]
        await client.chat_tools(history, [])
        assert sent[0]["model"] == self.ALIAS

    async def test_a_refusal_sends_the_retry_to_the_alias(self):
        """The pinned model failing is exactly when the alias's walk-down helps."""
        client, sent = self._client([httpx.Response(503, text="upstream timeout"),
                                     _answer("google/gemini-3.7-flash")])
        history = [ChatMessage(role="user", content="go"),
                   self._turn(client, "google/gemini-3.8-flash"),
                   ChatMessage(role="user", content="next")]
        await client.chat_tools(history, [])
        assert [p["model"] for p in sent] == ["google/gemini-3.8-flash", self.ALIAS]

    @pytest.mark.parametrize("model,base_url", [
        ("google/gemini-3.8-flash", OPENROUTER),                  # no alias: nothing to resolve
        (ALIAS, "https://llm-proxy.internal/v1"),                  # another gateway's names
    ])
    async def test_only_an_openrouter_alias_is_pinned(self, model, base_url):
        client, sent = self._client([_answer("google/gemini-3.8-flash-001")], model, base_url)
        history = [ChatMessage(role="user", content="go"),
                   self._turn(client, "google/gemini-3.8-flash-001"),
                   ChatMessage(role="user", content="next")]
        await client.chat_tools(history, [])
        assert sent[0]["model"] == model


@pytest.mark.usefixtures("published")
class TestOnlyTheGatewaysChoiceIsRemembered:
    """An answer from a backend we pinned says nothing new about the type.

    Measured 03.11.2026: one failover to the second, dearer backend of an
    ordered entry, and every run of that type held there by its own history
    stamped it again -- 608 later runs started on it for 17 h instead of one
    window.
    """

    def _responses(self, answer):
        client = OpenAIResponsesClient(model="~deepseek/deepseek-v4-flash-latest", api_key="k",
                                       base_url=OPENROUTER,
                                       provider_routing={"order": ["deepinfra/fp8", "streamlake/fp8"],
                                                         "allow_fallbacks": False},
                                       ssl_verify=False, max_retries=1, retry_backoff=0.0)
        client.set_app_title("checker_agent")
        client._post = AsyncMock(return_value=httpx.Response(
            200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}], "openrouter_metadata": _meta(answer)}))
        return client

    async def test_a_run_held_on_a_backend_by_its_history_does_not_stamp_it(self):
        client = self._responses("StreamLake")
        await client.chat_tools(_history("StreamLake"), [])
        assert client._post.call_args.args[2]["provider"]["order"] == ["streamlake/fp8"], \
            "fixture: the call must have been pinned by its history"
        assert client.recent_backend() is None

    async def test_a_free_choice_is_still_remembered(self):
        client = self._responses("DeepInfra")
        await client.chat_tools([ChatMessage(role="user", content="first turn")], [])
        assert client._post.call_args.args[2]["provider"]["order"] == ["deepinfra/fp8", "streamlake/fp8"]
        assert client.recent_backend() == "DeepInfra"

    async def test_a_run_started_on_the_types_backend_does_not_stamp_it_again(self, monkeypatch):
        """The affinity pin itself is ours too: the window must run out."""
        now = [1000.0]
        monkeypatch.setattr(backend_affinity.time, "monotonic", lambda: now[0])
        backend_affinity.remember("checker_agent", "~deepseek/deepseek-v4-flash-latest", "StreamLake")
        now[0] += 20 * 60
        client = self._responses("StreamLake")
        await client.chat_tools([ChatMessage(role="user", content="first turn")], [])
        assert client._post.call_args.args[2]["provider"]["order"] == ["streamlake/fp8"]
        now[0] += 15 * 60  # 35 min after the only free choice
        assert client.recent_backend() is None

    async def test_the_chat_route_does_not_stamp_a_pinned_answer_either(self):
        client = _httpx()
        client.set_app_title("scorer_agent")
        answer = httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "x"}, "finish_reason": "stop"}],
                  "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
                  "openrouter_metadata": _meta("Google AI Studio")},
            request=httpx.Request("POST", OPENROUTER + "/chat/completions"))
        with patch("httpx.AsyncClient") as mock_async_client:
            mock_client = AsyncMock()
            mock_client.post = AsyncMock(return_value=answer)
            mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
            await client._make_request_non_streaming(_history("Google AI Studio"), tools=[])
        assert mock_client.post.call_args.kwargs["json"]["provider"]["order"] == AI_STUDIO_ONLY
        assert client.recent_backend() is None


def _walked_down(served="deepseek/deepseek-v4-flash", newest="deepseek/deepseek-v4-flash-20260731",
                 selected="deepseek/deepseek-v4-flash-20260423"):
    """An answer the gateway's metadata marks as walked down, as captured 05.11.2026."""
    return {**_answer(served), "openrouter_metadata": {
        "requested": "~deepseek/deepseek-v4-flash-latest", "attempt": 2,
        "endpoints": {"available": [
            {"provider": "DeepInfra", "model": newest, "selected": selected == newest},
            {"provider": "DeepInfra", "model": selected, "selected": selected != newest}]},
        "attempts": [{"provider": "DeepInfra", "model": newest, "status": 429},
                     {"provider": "DeepInfra", "model": selected, "status": 200}],
        "pipeline": [{"type": "plugin", "name": "latest-router",
                      "data": {"resolved_to": newest, "alias": "~deepseek/deepseek-v4-flash-latest"}}]}}


class TestAWalkDownIsNotWhereTheRunStays:
    """A run answered by an older model after a 429 on the newest goes back to the newest."""

    ALIAS = "~deepseek/deepseek-v4-flash-latest"

    async def test_the_next_call_asks_for_the_newest_model_by_its_id(self, model_list):
        model_list.update({"deepseek/deepseek-v4-flash-20260731": "deepseek/deepseek-v4-flash-0731"})
        client, sent = TestARunStaysOnTheModelItsAliasResolvedTo()._client(
            [_walked_down(), _answer("deepseek/deepseek-v4-flash-0731")], model=self.ALIAS)
        history = [ChatMessage(role="user", content="go")]
        first = await client.chat_tools(history, [])
        assert first["assistant"]["reasoning_details"][0]["served_model"] == "deepseek/deepseek-v4-flash", \
            "the producer of the items stays on record"
        history += [ChatMessage(role="assistant", content=first["assistant"]["content"],
                                reasoning_details=first["assistant"]["reasoning_details"]),
                    ChatMessage(role="user", content="next")]
        await client.chat_tools(history, [])
        assert [p["model"] for p in sent] == [self.ALIAS, "deepseek/deepseek-v4-flash-0731"]

    async def test_without_the_catalogue_the_slug_goes_out_as_it_is(self):
        """The gateway takes a canonical slug too (measured 05.11.2026)."""
        client, sent = TestARunStaysOnTheModelItsAliasResolvedTo()._client(
            [_walked_down(), _answer("deepseek/deepseek-v4-flash-0731")], model=self.ALIAS)
        first = await client.chat_tools([ChatMessage(role="user", content="go")], [])
        history = [ChatMessage(role="user", content="go"),
                   ChatMessage(role="assistant", content=first["assistant"]["content"],
                               reasoning_details=first["assistant"]["reasoning_details"]),
                   ChatMessage(role="user", content="next")]
        await client.chat_tools(history, [])
        assert sent[1]["model"] == "deepseek/deepseek-v4-flash-20260731"

    async def test_a_newest_model_refused_by_name_is_not_asked_for_again(self, monkeypatch):
        """Measured 24.11.2026: the newest model's cheap endpoints were rate-limited, every walk-down sent the next
        call back to it, the gateway refused it by name, the alias walked down again -- one wasted round trip on
        every fourth call. After one refusal every run stays on the model that answered, for a while."""
        from plugins.llm_openai_compat import openai_responses_client
        now = [1000.0]
        monkeypatch.setattr(openai_responses_client._time, "monotonic", lambda: now[0])
        refused = httpx.Response(404, json={"error": {"message": "No endpoints found", "code": 404}})
        client, sent = TestARunStaysOnTheModelItsAliasResolvedTo()._client(
            [_walked_down(), refused, _walked_down(), _walked_down(), _walked_down()], model=self.ALIAS)

        async def turn(history):
            answer = await client.chat_tools(history, [])
            return history + [ChatMessage(role="assistant", content=answer["assistant"]["content"],
                                          reasoning_details=answer["assistant"]["reasoning_details"]),
                              ChatMessage(role="user", content="next")]

        history = await turn([ChatMessage(role="user", content="go")])
        history = await turn(history)          # asks for the newest, refused, goes to the alias
        assert [p["model"] for p in sent] == [
            self.ALIAS, "deepseek/deepseek-v4-flash-20260731", self.ALIAS], "fixture: the refusal must have happened"
        history = await turn(history)          # stays on the model that answered
        assert sent[3]["model"] == "deepseek/deepseek-v4-flash", sent[3]["model"]
        now[0] += openai_responses_client._NEWEST_REFUSED_FOR_S + 1
        await turn(history)                    # the lock ran out: the newest is asked for again
        assert sent[4]["model"] == "deepseek/deepseek-v4-flash-20260731", sent[4]["model"]

    async def test_a_refused_model_the_run_merely_stayed_on_locks_nothing(self):
        """Only a walk-down's newest model is locked: a refusal of the model that answered (a 404 after its
        backend dropped it) leaves every other run free to stay on it."""
        from plugins.llm_openai_compat import openai_responses_client
        refused = httpx.Response(404, json={"error": {"message": "No endpoints found", "code": 404}})
        client, sent = TestARunStaysOnTheModelItsAliasResolvedTo()._client(
            [refused, _answer("deepseek/deepseek-v4-flash-0731")], model=self.ALIAS)
        history = [ChatMessage(role="user", content="go"),
                   TestARunStaysOnTheModelItsAliasResolvedTo()._turn(client, "deepseek/deepseek-v4-flash-0731"),
                   ChatMessage(role="user", content="next")]
        await client.chat_tools(history, [])
        assert [p["model"] for p in sent] == ["deepseek/deepseek-v4-flash-0731", self.ALIAS], \
            "fixture: the run must have stayed on its model and been refused there"
        assert openai_responses_client._newest_refused_until == {}

    def test_only_a_rate_limit_counts(self):
        """After a 5xx the run keeps the model that answered: going back would wait
        for the timeout again on every turn (the 2026-09-30 Gemini case)."""
        client, _sent = TestARunStaysOnTheModelItsAliasResolvedTo()._client([], model=self.ALIAS)
        after_504 = _walked_down()
        after_504["openrouter_metadata"]["attempts"][0]["status"] = 504
        block = client._format_response(after_504)["assistant"]["reasoning_details"][0]
        assert "run_model" not in block
        assert "run_model" in client._format_response(_walked_down())["assistant"]["reasoning_details"][0], \
            "fixture: the 429 case must record it"

    def test_an_answer_from_the_newest_model_records_no_run_model(self):
        client, _sent = TestARunStaysOnTheModelItsAliasResolvedTo()._client([], model=self.ALIAS)
        same = _walked_down(served="deepseek/deepseek-v4-flash-0731",
                            selected="deepseek/deepseek-v4-flash-20260731")
        block = client._format_response(same)["assistant"]["reasoning_details"][0]
        assert "run_model" not in block
        plain = client._format_response(_answer("deepseek/deepseek-v4-flash-0731"))
        assert "run_model" not in plain["assistant"]["reasoning_details"][0]


@pytest.mark.usefixtures("published")
async def test_the_answer_after_a_released_pin_is_remembered():
    """After a failover, that answer is the gateway's own choice: the one event that moves the memory."""
    client = OpenAIResponsesClient(model="~google/gemini-flash-latest", api_key="k", base_url=OPENROUTER,
                                   provider_routing=dict(VERTEX_FIRST), ssl_verify=False,
                                   max_retries=1, retry_backoff=0.0)
    client.set_app_title("retry_agent")
    answers = [httpx.Response(429, text="rate limited"),
               httpx.Response(200, json={"output": [{"type": "message", "content": [{"type": "output_text", "text": "x"}]}], "openrouter_metadata": _meta("Google")})]
    sent = []

    async def post(_client, _url, payload, **_kwargs):
        sent.append(copy.deepcopy(payload.get("provider")))
        return answers[len(sent) - 1]
    client._post = post
    await client.chat_tools(_history("Google AI Studio"), [])
    assert sent == [{"order": AI_STUDIO_ONLY, "allow_fallbacks": False}, VERTEX_FIRST], \
            "fixture: pinned first, released for the retry"
    assert client.recent_backend() == "Google"


async def test_the_model_catalogue_maps_a_canonical_slug_to_its_id(monkeypatch, model_list):
    """The gateway's own list (GET /models) translates; ids map to themselves."""
    from plugins.llm_openai_compat import openai_responses_client as rc
    monkeypatch.setattr(rc, "_model_ids_loaded_at", float("-inf"))
    listing = httpx.Response(200, json={"data": [
        {"id": "deepseek/deepseek-v4-flash-0731", "canonical_slug": "deepseek/deepseek-v4-flash-20260731"},
        {"id": "broken"}, "not a dict"]},
        request=httpx.Request("GET", OPENROUTER + "/models"))
    with patch("httpx.AsyncClient") as mock_async_client:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(return_value=listing)
        mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
        assert await rc._model_id(OPENROUTER, "deepseek/deepseek-v4-flash-20260731", False) \
            == "deepseek/deepseek-v4-flash-0731"
        assert await rc._model_id(OPENROUTER, "deepseek/deepseek-v4-flash-0731", False) \
            == "deepseek/deepseek-v4-flash-0731"
        assert await rc._model_id(OPENROUTER, "unknown/model", False) == "unknown/model"
    assert mock_client.get.call_count == 1, "a missing name must not reload within ten minutes"


async def test_runs_that_miss_while_the_catalogue_loads_do_not_ask_again(monkeypatch, model_list):
    """Parallel runs at a reload: one GET /models, the others send the slug as is."""
    import asyncio
    from plugins.llm_openai_compat import openai_responses_client as rc
    monkeypatch.setattr(rc, "_model_ids_loaded_at", float("-inf"))
    release = asyncio.Event()
    listing = httpx.Response(200, json={"data": []}, request=httpx.Request("GET", OPENROUTER + "/models"))

    async def slow_get(url):
        await release.wait()
        return listing

    with patch("httpx.AsyncClient") as mock_async_client:
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=slow_get)
        mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
        mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
        first = asyncio.create_task(rc._model_id(OPENROUTER, "a/slug-20260731", False))
        await asyncio.sleep(0)
        others = [asyncio.create_task(rc._model_id(OPENROUTER, "a/slug-20260731", False)) for _ in range(3)]
        await asyncio.sleep(0)
        release.set()
        results = await asyncio.gather(first, *others)
    assert results == ["a/slug-20260731"] * 4
    assert mock_client.get.call_count == 1, "each run that missed during the load asked again"


#: What the gateway answers when no endpoint is under the request's max_price
#: (measured on a DeepSeek alias with a ceiling below every price).
OVER_THE_CEILING = {"error": {"message": "No endpoints found that satisfy the max price for this request.",
                              "code": 404}}
WISH = {"prompt": 0.10, "completion": 0.40}
CHEAPEST_FP8 = {"order": None, "sort": "price", "quantizations": ["fp8"],
                "preferred_max_price": WISH, "allow_fallbacks": True}
AS_WISHED = {"order": None, "sort": "price", "quantizations": ["fp8"],
             "allow_fallbacks": True, "max_price": WISH}
WITHOUT_THE_WISH = {"order": None, "sort": "price", "quantizations": ["fp8"], "allow_fallbacks": True}


def _chat_answer():
    return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "x"},
                                                  "finish_reason": "stop"}],
                                     "usage": {"prompt_tokens": 1, "completion_tokens": 1,
                                               "total_tokens": 2}},
                          request=httpx.Request("POST", OPENROUTER + "/chat/completions"))


@pytest.mark.usefixtures("published")
class TestAPriceWish:
    """``preferred_max_price`` is a ceiling the call may pass when nothing is under it.

    ``max_price`` alone fails the call with a 404 once every endpoint costs more
    -- a discount ends, prices move -- and the agent loop takes a 404 for a dead
    model and blocks it for every agent. The wish goes out as max_price; refused
    for it, the call goes again without it.
    """

    FIRST_TURN = [ChatMessage(role="user", content="first turn")]

    def setup_method(self):
        backend_affinity.clear()

    def _responses(self, routing, answers):
        client = OpenAIResponsesClient(model="~deepseek/deepseek-flash-latest", api_key="k",
                                       base_url=OPENROUTER, provider_routing=routing,
                                       ssl_verify=False, max_retries=1, retry_backoff=0.0)
        sent = []

        async def post(_client, _url, payload, **_kwargs):
            sent.append(copy.deepcopy(payload.get("provider")))
            return answers[len(sent) - 1]
        client._post = post
        return client, sent

    async def test_the_wish_travels_as_max_price(self):
        client, sent = self._responses(dict(CHEAPEST_FP8), [_ok()])
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [AS_WISHED]

    async def test_over_the_wish_the_call_goes_again_without_it(self):
        client, sent = self._responses(dict(CHEAPEST_FP8), [
            httpx.Response(404, json=OVER_THE_CEILING), _ok()])
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [AS_WISHED, WITHOUT_THE_WISH]

    async def test_a_hard_max_price_stays_when_the_wish_goes(self):
        hard = {"prompt": 1, "completion": 2}
        client, sent = self._responses({**CHEAPEST_FP8, "max_price": hard}, [
            httpx.Response(404, json=OVER_THE_CEILING), _ok()])
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent[0]["max_price"] == WISH
        assert sent[1]["max_price"] == hard

    async def test_a_hard_max_price_alone_still_fails_the_call(self):
        routing = {**WITHOUT_THE_WISH, "max_price": WISH}
        client, sent = self._responses(routing, [httpx.Response(
            404, json=OVER_THE_CEILING, request=httpx.Request("POST", OPENROUTER + "/responses"))] * 2)
        with pytest.raises(Exception, match="404"):
            await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [routing]

    async def test_another_404_keeps_the_wish(self):
        """'No such model' must keep reaching the fallback chain."""
        client, sent = self._responses(dict(CHEAPEST_FP8), [
            httpx.Response(404, json={"error": {"message": "No endpoints found for x.", "code": 404}},
                           request=httpx.Request("POST", OPENROUTER + "/responses"))] * 2)
        with pytest.raises(Exception, match="404"):
            await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [AS_WISHED]

    async def test_a_pinned_call_releases_the_pin_then_drops_the_wish(self):
        client, sent = self._responses(dict(CHEAPEST_FP8), [
            httpx.Response(404, json=OVER_THE_CEILING), httpx.Response(404, json=OVER_THE_CEILING), _ok()])
        client.set_app_title("coder")
        backend_affinity.remember("coder", client.model, "DeepInfra")
        await client.chat_tools(list(self.FIRST_TURN), [])
        pinned = {**AS_WISHED, "order": ["deepinfra"], "allow_fallbacks": False}
        assert sent == [pinned, AS_WISHED, WITHOUT_THE_WISH]

    def test_the_sdk_route_builds_with_the_wish(self):
        from plugins.llm_openrouter.openrouter_sdk_client import build_openrouter_sdk_client
        routing = {**CHEAPEST_FP8, "preferred_max_price": {"prompt": "0.1", "completion": "0.4"}}
        client = build_openrouter_sdk_client(model="~deepseek/deepseek-flash-latest", api_key="k",
                                             base_url=OPENROUTER, safety_settings=None,
                                             prompt_cache_marker_style=None, provider_routing=routing)
        assert client.provider_routing == routing

    async def test_the_chat_route_drops_the_wish_too(self):
        client = _httpx()
        client.provider_routing = dict(CHEAPEST_FP8)
        answers = [httpx.Response(404, json=OVER_THE_CEILING,
                                  request=httpx.Request("POST", OPENROUTER + "/chat/completions")),
                   _chat_answer()]
        sent = []

        async def post(**kwargs):
            sent.append(copy.deepcopy(kwargs["json"].get("provider")))
            return answers[len(sent) - 1]

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_client = AsyncMock()
            mock_client.post = post
            mock_async_client.return_value.__aenter__ = AsyncMock(return_value=mock_client)
            mock_async_client.return_value.__aexit__ = AsyncMock(return_value=None)
            await client._make_request_non_streaming(list(self.FIRST_TURN), tools=[])
        assert sent == [AS_WISHED, WITHOUT_THE_WISH]

    async def test_the_chat_stream_drops_the_wish_too(self):
        client = _httpx()
        client.provider_routing = dict(CHEAPEST_FP8)
        chunk = {"id": "c", "choices": [{"index": 0, "delta": {"role": "assistant", "content": "x"},
                                         "finish_reason": "stop"}]}
        body = ("data: " + json.dumps(chunk) + "\ndata: [DONE]\n").encode("utf-8")
        sent = []

        def stream(*_args, **kwargs):
            sent.append(copy.deepcopy(kwargs["json"].get("provider")))
            response = AsyncMock()
            response.headers = {}
            if len(sent) == 1:
                response.status_code = 404
                response.aread = AsyncMock(return_value=json.dumps(OVER_THE_CEILING).encode("utf-8"))
            else:
                response.status_code = 200

                async def aiter_bytes():
                    yield body
                response.aiter_bytes = aiter_bytes
            response.__aenter__.return_value = response
            response.__aexit__.return_value = None
            return response

        with patch("httpx.AsyncClient") as mock_async_client:
            mock_client = AsyncMock()
            mock_client.__aenter__.return_value = mock_client
            mock_client.__aexit__.return_value = None
            mock_client.stream = stream
            mock_async_client.return_value = mock_client
            await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [AS_WISHED, WITHOUT_THE_WISH]

    async def test_an_entry_of_nothing_but_the_wish_goes_again_with_no_provider(self):
        client, sent = self._responses({"preferred_max_price": WISH}, [
            httpx.Response(404, json=OVER_THE_CEILING), _ok()])
        await client.chat_tools(list(self.FIRST_TURN), [])
        assert sent == [{"max_price": WISH}, None]

    def test_the_wish_never_loosens_a_hard_max_price(self):
        """Per key the lower price; a hard key the wish does not name stays."""
        from plugins.llm_openai_compat.httpx_client import routing_on_the_wire
        routing = {"max_price": {"prompt": 0.05, "completion": 1.0, "request": 0.01},
                   "preferred_max_price": {"prompt": 0.10, "completion": 0.40}}
        assert routing_on_the_wire(routing) == {
            "max_price": {"prompt": 0.05, "completion": 0.40, "request": 0.01}}
        assert routing_on_the_wire(routing, False) == {"max_price": routing["max_price"]}

    def test_the_sdk_route_refuses_a_hard_max_price_it_could_send_only_later(self):
        from plugins.llm_openrouter.openrouter_sdk_client import build_openrouter_sdk_client
        routing = {**CHEAPEST_FP8, "preferred_max_price": {"prompt": "0.1"},
                   "max_price": {"prompt": 1}}
        with pytest.raises(ValueError, match="provider_routing"):
            build_openrouter_sdk_client(model="~deepseek/deepseek-flash-latest", api_key="k",
                                        base_url=OPENROUTER, safety_settings=None,
                                        prompt_cache_marker_style=None, provider_routing=routing)
