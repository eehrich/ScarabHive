"""Which backend and which model a request to OpenRouter names, and when it stops naming them. Both routes share it."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from agent_system.llm import backend_affinity
from agent_system.llm.models import ChatMessage, LLMQuotaExhaustedError
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.tests.llm_upstream import ask
from plugins.llm_openai_compat import openrouter_routing, responses_request
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient
from plugins.llm_openai_compat.openrouter_routing import (
    openrouter_routing_info,
    routing_on_the_wire,
    routing_pinned_to_last_backend,
)
from plugins.llm_openai_compat.tests.compat_wire import (
    OPENROUTER,
    Route,
    chat_answer,
    message_item,
    refused,
    responses_answer,
)

FIRST_TURN = [ChatMessage(role="user", content="first turn")]
BOTH_BACKENDS = {"order": ["alpha", "beta"], "allow_fallbacks": False}
PINNED = {"order": ["alpha"], "allow_fallbacks": False}

both = pytest.mark.parametrize("streaming", [False, True], ids=["whole", "streamed"])


def _on(backend: str, **fields) -> list[ChatMessage]:
    """A run whose latest answer came from *backend*."""
    return [*FIRST_TURN, ChatMessage(role="assistant", content="a", served_by=backend, **fields),
            ChatMessage(role="user", content="go on")]


def _chose(backend: str) -> dict:
    """What the gateway says about its choice."""
    return {"openrouter_metadata": {"endpoints": {"available": [
        {"provider": "Another", "selected": False}, {"provider": backend, "selected": True}]}}}


def _client(route: Route, **fields):
    return route.client(**{"provider_routing": dict(BOTH_BACKENDS), **fields})


def _routing(wire) -> list:
    return [body.get("provider") for body in wire.bodies]


def _orders(wire) -> list:
    return [(routing or {}).get("order") for routing in _routing(wire)]


@pytest.mark.parametrize("body", [
    {"openrouter_metadata": {"endpoints": {"available": [{"provider": {"id": 7}, "selected": True}]}}},
    {"openrouter_metadata": {"endpoints": {}}, "provider": ["Google"]}, {"provider": {"id": 7}}, {}])
def test_a_backend_that_is_not_a_name_is_not_recorded(body):
    """served_by is a str field."""
    assert "selected" not in (openrouter_routing_info(body) or {})


@pytest.mark.usefixtures("wire")
class TestTheOrder:
    @pytest.mark.parametrize("routing,expected", [
        (BOTH_BACKENDS, PINNED),
        ({"order": ["beta/fp8", "alpha/fp8"], "quantizations": ["fp8"]},
         {"order": ["alpha/fp8"], "quantizations": ["fp8"], "allow_fallbacks": False}),
        (None, PINNED), ({}, PINNED), ({"allow_fallbacks": True}, PINNED)])
    async def test_the_last_backend_becomes_the_only_one(self, routing, expected):
        before = dict(routing or {})
        assert await routing_pinned_to_last_backend(routing, _on("Alpha Cloud"), OPENROUTER, True) == expected
        assert (routing or {}) == before

    @pytest.mark.parametrize("messages", [
        [*_on("Beta Cloud"), *_on("Alpha Cloud")], [{"role": "assistant", "content": "", "served_by": "Alpha Cloud"}],
        [*_on("Alpha Cloud"), ChatMessage(role="assistant", content="names none")]])
    async def test_the_latest_answer_that_names_one_decides(self, messages):
        assert await routing_pinned_to_last_backend(None, messages, OPENROUTER, True) == PINNED

    @pytest.mark.parametrize("routing,messages", [
        (BOTH_BACKENDS, FIRST_TURN), (None, FIRST_TURN), (PINNED, _on("Alpha Cloud")),
        ({"order": ["beta/fp8"]}, _on("Alpha Cloud")), (BOTH_BACKENDS, _on("Not In The List"))])
    async def test_with_nothing_to_pin_the_entry_stays(self, routing, messages):
        assert await routing_pinned_to_last_backend(routing, messages, OPENROUTER, True) is routing

    async def test_the_runs_own_history_goes_before_the_agent_types(self):
        """Only the run's own backend verifies the reasoning it replays."""
        for messages, expected in ((FIRST_TURN, ["beta"]), (_on("Alpha Cloud"), ["alpha"])):
            sent = await routing_pinned_to_last_backend(None, messages, OPENROUTER, True, recent_backend="Beta Cloud")
            assert sent["order"] == expected


class _Catalogue:
    """In the place of httpx.AsyncClient: the gateway's own lists."""

    def __init__(self, answer) -> None:
        self.answer, self.urls, self.verify = answer, [], None
        self.gate = asyncio.Event()
        self.gate.set()

    def __call__(self, *, verify, **_kwargs):
        self.verify = verify
        return self

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def get(self, url):
        self.urls.append(url)
        await self.gate.wait()
        if isinstance(self.answer, BaseException):
            raise self.answer
        return httpx.Response(200, json=self.answer, request=httpx.Request("GET", url))


@pytest.fixture
def catalogue(monkeypatch) -> _Catalogue:
    """The lists as they are before the first request asked for them."""
    for module, table in ((openrouter_routing, "_provider_slugs"), (responses_request, "_model_ids")):
        monkeypatch.setattr(module, table, {})
        monkeypatch.setattr(module, f"{table}_loaded_at", float("-inf"))
    lists = _Catalogue({"data": [{"name": "Broken"}, {"slug": "orphan"}, "not a record", {"id": "alone"},
                                 {"name": "Google", "slug": "google-vertex"},
                                 {"id": "vendor/new-0731", "canonical_slug": "vendor/new-20260731"}]})
    monkeypatch.setattr(httpx, "AsyncClient", lists)
    return lists


class TestTheGatewaysOwnLists:
    async def test_a_backends_slug_comes_from_there(self, catalogue):
        """Nothing in code could derive it from the display name."""
        sent = await routing_pinned_to_last_backend(None, _on("Google"), OPENROUTER, "tls-context")
        assert sent["order"] == ["google-vertex"]
        assert catalogue.urls == [f"{OPENROUTER}/providers"] and catalogue.verify == "tls-context"

    async def test_only_a_missing_name_loads_it_again_and_not_at_once(self, catalogue, monkeypatch):
        for backend, loads in (("Google", 1), ("New Host", 1), ("Google", 1)):
            await routing_pinned_to_last_backend(None, _on(backend), OPENROUTER, True)
            assert len(catalogue.urls) == loads
        monkeypatch.setattr(openrouter_routing, "_provider_slugs_loaded_at", float("-inf"))
        for backend, loads in (("Google", 1), ("New Host", 2)):
            await routing_pinned_to_last_backend(None, _on(backend), OPENROUTER, True)
            assert len(catalogue.urls) == loads

    async def test_an_unreachable_list_pins_nothing_and_is_left_alone(self, catalogue):
        catalogue.answer = httpx.ConnectError("down")
        for _ in range(2):
            assert await routing_pinned_to_last_backend(None, _on("Google"), OPENROUTER, True) is None
        assert len(catalogue.urls) == 1

    async def test_after_a_cancelled_load_the_next_request_loads_it(self, catalogue):
        catalogue.answer, answer = asyncio.CancelledError(), catalogue.answer
        with pytest.raises(asyncio.CancelledError):
            await routing_pinned_to_last_backend(None, _on("Google"), OPENROUTER, True)
        catalogue.answer = answer
        assert (await routing_pinned_to_last_backend(None, _on("Google"), OPENROUTER, True))["order"] == [
            "google-vertex"]

    async def test_a_models_slug_becomes_its_id(self, catalogue):
        for name, known_as in (("vendor/new-20260731", "vendor/new-0731"), ("vendor/new-0731", "vendor/new-0731"),
                               ("unknown/model", "unknown/model")):
            assert await responses_request._model_id(OPENROUTER, name, True) == known_as
        assert catalogue.urls == [f"{OPENROUTER}/models"]

    async def test_parallel_runs_load_the_models_once(self, catalogue):
        """The others send their slug as it is, which the gateway takes."""
        catalogue.gate.clear()
        runs = [asyncio.create_task(responses_request._model_id(OPENROUTER, "vendor/new-20260731", True))
                for _ in range(3)]
        await asyncio.sleep(0.01)
        catalogue.gate.set()
        assert sorted(await asyncio.gather(*runs)) == ["vendor/new-0731"] + ["vendor/new-20260731"] * 2
        assert len(catalogue.urls) == 1


class TestARunStaysOnItsBackend:
    @both
    async def test_the_request_names_it_and_the_answer_says_who_it_was(self, wire, route, streaming, monkeypatch):
        looked_up = []

        async def slug(base_url, name, verify):
            looked_up.append((base_url, name, verify))
            return "alpha"

        monkeypatch.setattr(openrouter_routing, "_provider_slug", slug)
        wire.answers = [route.ok(streaming, **_chose("Beta Cloud"))]
        client = _client(route, **{"verify" if route.chats else "ssl_verify": False})
        result = await ask(client, streaming, _on("Alpha Cloud"))
        assert wire.sent["provider"] == PINNED and result["assistant"]["served_by"] == "Beta Cloud"
        assert "served_by" not in str(wire.sent)
        assert looked_up == [(OPENROUTER, "Alpha Cloud", httpx_verify(False))]

    async def test_another_host_gets_no_routing_and_is_not_asked_for_a_list(self, wire, route, monkeypatch):
        monkeypatch.setattr(openrouter_routing, "_provider_slug", None)
        wire.answers = [route.ok()]
        await _client(route, base_url="https://llm.example/v1").chat(_on("Alpha Cloud"))
        assert "provider" not in wire.sent

    async def test_another_models_backend_is_not_asked(self, wire, route):
        """It may not serve this model at all."""
        wire.answers = [route.ok()]
        await _client(route).chat(_on("Alpha Cloud", reasoning_model="other/model",
                                      reasoning_details=[{"type": "reasoning.text", "text": "t"}]))
        assert _routing(wire) == [BOTH_BACKENDS]


class TestARefusalReleasesThePin:
    @both
    @pytest.mark.parametrize("failure", [
        refused(429), refused(503), refused(404, "No endpoints found"), httpx.ReadTimeout("hangs"),
        httpx.RemoteProtocolError("dropped"), {"error": {"code": 502, "message": "upstream"}},
        {"error": {"code": 429, "message": "slow down"}},
        {"error": {"code": 429, "message": "You exceeded your current quota"}}],
        ids=["429", "503", "404", "timeout", "dropped", "502 in a 200", "429 in a 200", "quota in a 200"])
    @pytest.mark.parametrize("entry", [BOTH_BACKENDS, None], ids=["ordered", "free"])
    async def test_the_next_attempt_goes_out_at_once_as_the_entry_says(self, wire, route, streaming, failure, entry):
        wire.answers = [failure, route.ok(streaming)]
        result = await ask(_client(route, provider_routing=entry), streaming, _on("Alpha Cloud"))
        assert result["assistant"]["content"] == "ok"
        assert _routing(wire) == [PINNED, entry] and wire.slept == []

    @pytest.mark.parametrize("failure", [refused(429), refused(404, "No endpoints found"),
                                         {"error": {"code": 429, "message": "slow down"}}])
    async def test_a_limited_or_missing_backend_costs_no_retry(self, wire, route, failure):
        """Else its limit counts as the model's, and every agent is kept off a model that others still serve."""
        wire.answers = [failure, route.ok()]
        await _client(route, max_retries=0).chat(_on("Alpha Cloud"))
        assert _orders(wire) == [["alpha"], ["alpha", "beta"]]

    @pytest.mark.parametrize("failure", [httpx.ConnectError("no route"), httpx.ConnectTimeout("no answer")])
    async def test_what_never_reached_the_gateway_leaves_it(self, wire, route, failure):
        wire.answers = [failure, route.ok()]
        await _client(route).chat(_on("Alpha Cloud"))
        assert _orders(wire) == [["alpha"], ["alpha"]] and wire.slept == [1.0]

    async def test_a_model_nobody_serves_is_reported(self, wire, route):
        wire.answers = [refused(404, "No endpoints found")]
        with pytest.raises(httpx.HTTPStatusError):
            await _client(route).chat(FIRST_TURN)
        assert len(wire.bodies) == 1

    async def test_a_spent_quota_without_a_pin_is_one(self, wire, route):
        wire.answers = [refused(429, "You exceeded your current quota")]
        with pytest.raises(LLMQuotaExhaustedError):
            await _client(route).chat(FIRST_TURN)
        assert len(wire.bodies) == 1

    async def test_an_answer_broken_off_releases_it(self, wire):
        wire.answers = [chat_answer("half", "error"), chat_answer()]
        assert await _client(Route("chat")).chat(_on("Alpha Cloud")) == "ok"
        assert _orders(wire) == [["alpha"], ["alpha", "beta"]]

    async def test_a_malformed_call_leaves_it(self, wire):
        wire.answers = [chat_answer("", "error", native="MALFORMED_FUNCTION_CALL"), chat_answer()]
        await _client(Route("chat")).chat(_on("Alpha Cloud"))
        assert _orders(wire) == [["alpha"], ["alpha"]]

    async def test_refused_reasoning_leaves_it(self, wire):
        """The backend answered; another one could not verify the rest."""
        client = _client(Route("responses"))
        answer = client.new_answer()
        answer.take({"output": [{"type": "reasoning", "id": "rs_1", "encrypted_content": "BLOB"}, message_item()]})
        for refusal in (refused(400, "The encrypted content could not be verified."),
                        {"error": {"code": 400, "message": "Thought signature is not valid"}}):
            wire.bodies.clear()
            wire.answers = [refusal, responses_answer()]
            await client.chat([*FIRST_TURN, ChatMessage(**answer.result()["assistant"], served_by="Alpha Cloud"),
                               *FIRST_TURN])
            assert _orders(wire) == [["alpha"], ["alpha"]]


class TestTheAgentTypesBackend:
    """A run's first call goes where its agent type was served last: the prompt they share is cached there."""

    async def test_the_next_run_of_the_type_starts_there(self, wire, route):
        wire.answers = [route.ok(**_chose("Alpha Cloud")), route.ok()]
        for agent in ("scorer", "scorer", "another"):
            client = _client(route)  # parallel runs have clients of their own
            client.set_app_title(agent)
            await client.chat(FIRST_TURN)
        assert _orders(wire) == [["alpha", "beta"], ["alpha"], ["alpha", "beta"]]

    async def test_only_the_gateways_own_choice_is_remembered(self, wire, route, monkeypatch):
        """Else each run a failover left on a dearer backend would send the type's next runs there for good."""
        now = [1000.0]
        monkeypatch.setattr(backend_affinity, "time", SimpleNamespace(monotonic=lambda: now[0]))
        client = _client(route)
        client.set_app_title("scorer")
        wire.answers = [route.ok(**_chose("Alpha Cloud"))]
        await client.chat(_on("Alpha Cloud"))
        assert client.recent_backend() is None, "pinned by the run's history"
        await client.chat(FIRST_TURN)
        assert client.recent_backend() == "Alpha Cloud"
        now[0] += 20 * 60
        await client.chat(FIRST_TURN)
        assert _orders(wire) == [["alpha"], ["alpha", "beta"], ["alpha"]]
        now[0] += 15 * 60
        assert client.recent_backend() is None, "the window counts from the free choice"

    async def test_the_answer_after_a_released_pin_is_one(self, wire, route):
        client = _client(route)
        client.set_app_title("scorer")
        wire.answers = [refused(429), route.ok(**_chose("Beta Cloud"))]
        await client.chat(_on("Alpha Cloud"))
        assert client.recent_backend() == "Beta Cloud"

    async def test_one_that_refuses_is_forgotten(self, wire, route):
        client = _client(route)
        client.set_app_title("scorer")
        wire.answers = [route.ok(**_chose("Alpha Cloud")), refused(503), route.ok()]
        await client.chat(FIRST_TURN)
        await client.chat(FIRST_TURN)
        assert _orders(wire) == [["alpha", "beta"], ["alpha"], ["alpha", "beta"]]
        assert client.recent_backend() is None

    async def test_the_refusal_of_another_leaves_it(self, wire, route):
        client = _client(route)
        client.set_app_title("scorer")
        wire.answers = [route.ok(**_chose("Beta Cloud")), refused(503), route.ok()]
        await client.chat(FIRST_TURN)
        await client.chat(_on("Alpha Cloud"))
        assert client.recent_backend() == "Beta Cloud"

    async def test_a_failed_answers_backend_is_not_remembered(self, wire, route):
        client = _client(route, provider_routing=None)
        client.set_app_title("scorer")
        wire.answers = [{"error": {"code": 402, "message": "no"}, **_chose("Alpha Cloud")}]
        assert (await client.chat_tools(FIRST_TURN, []))["assistant"]["error"]
        assert client.recent_backend() is None

    def test_it_is_kept_per_agent_type_and_model(self):
        backend_affinity.remember("planner", "m", "Alpha Cloud")
        assert backend_affinity.recent("planner", "m", None) == "Alpha Cloud"
        for agent, model in (("another", "m"), ("planner", "other/model"), (None, "m")):
            assert backend_affinity.recent(agent, model, None) is None

    @pytest.mark.parametrize("window,elapsed,known", [
        (None, 29, True), (None, 31, False), (5, 4, True), (5, 6, False), (0, 0, False)])
    def test_the_entry_sets_the_window_in_minutes(self, monkeypatch, route, window, elapsed, known):
        now = [1000.0]
        monkeypatch.setattr(backend_affinity, "time", SimpleNamespace(monotonic=lambda: now[0]))
        client = _client(route, provider_affinity_minutes=window)
        client.set_app_title("scorer")
        backend_affinity.remember("scorer", client.model, "Alpha Cloud")
        now[0] += elapsed * 60
        assert (client.recent_backend() is not None) is known


WISH = {"prompt": 0.10, "completion": 0.40}
OVER_THE_CEILING = refused(404, "No endpoints found that satisfy the max price for this request.")


class TestAPriceWish:
    """``max_price`` alone fails the call once everything costs more, and the agent loop takes a 404 for a dead model."""

    ENTRY = {"sort": "price", "preferred_max_price": WISH}

    @both
    async def test_it_travels_as_max_price_and_goes_after_the_pin(self, wire, route, streaming):
        """Another backend may still take the price; without the wish the run would stay on the dear one."""
        wire.answers = [OVER_THE_CEILING, OVER_THE_CEILING, route.ok(streaming)]
        await ask(_client(route, provider_routing=dict(self.ENTRY), max_retries=0), streaming, _on("Alpha Cloud"))
        assert _routing(wire) == [{"sort": "price", "max_price": WISH, **PINNED},
                                  {"sort": "price", "max_price": WISH}, {"sort": "price"}]
        assert wire.slept == []

    @pytest.mark.parametrize("entry,without", [
        ({"preferred_max_price": WISH, "max_price": {"prompt": 1}}, {"max_price": {"prompt": 1}}),
        ({"preferred_max_price": WISH}, None)])
    async def test_without_it_the_rest_of_the_entry_stays(self, wire, route, entry, without):
        wire.answers = [OVER_THE_CEILING, route.ok()]
        await _client(route, provider_routing=entry).chat(FIRST_TURN)
        assert wire.bodies[0]["provider"]["max_price"] == WISH and wire.bodies[1].get("provider") == without

    @pytest.mark.parametrize("entry,refusal", [({"max_price": WISH}, OVER_THE_CEILING),
                                               (ENTRY, refused(404, "No endpoints found for vendor/model."))],
                             ids=["a hard limit", "another 404"])
    async def test_any_other_404_reaches_the_fallback_chain(self, wire, route, entry, refusal):
        wire.answers = [refusal]
        with pytest.raises(httpx.HTTPStatusError):
            await _client(route, provider_routing=entry).chat(FIRST_TURN)
        assert len(wire.bodies) == 1

    def test_it_never_loosens_a_hard_max_price(self):
        routing = {"max_price": {"prompt": 0.05, "completion": 1.0, "request": 0.01}, "preferred_max_price": WISH}
        assert routing_on_the_wire(routing) == {"max_price": {"prompt": 0.05, "completion": 0.40, "request": 0.01}}
        assert routing_on_the_wire(routing, False) == {"max_price": routing["max_price"]}


ALIAS = "~vendor/model-latest"
OLD, NEW, NEW_SLUG = "vendor/model-3", "vendor/model-4", "vendor/model-4-20260731"


def _answer_of(model: str, text: str = "ok", **said) -> dict:
    """An answer the alias took from *model*, with a chain only that one can verify."""
    return responses_answer({"type": "reasoning", "id": f"{model}/{text}", "encrypted_content": "BLOB", "summary": []},
                            message_item(text), model=model, **said)


def _walked_down(status: int = 429) -> dict:
    """The alias's newest model failed with *status*, and the gateway took the answer of the older one."""
    return _answer_of(OLD, openrouter_metadata={
        "endpoints": {"available": [{"provider": "Alpha Cloud", "model": NEW_SLUG, "selected": False},
                                    {"provider": "Alpha Cloud", "model": "vendor/model-3-20260423", "selected": True}]},
        "attempts": [{"model": NEW_SLUG, "status": status}, {"model": "vendor/model-3-20260423", "status": 200}],
        "pipeline": [{"type": "plugin", "name": "latest-router", "data": {"resolved_to": NEW_SLUG}}]})


class TestARunOnAnAlias:
    """The gateway resolves it per request; each switch of the model finds a cold prompt cache."""

    @staticmethod
    def _client(**fields) -> OpenAIResponsesClient:
        return _client(Route("responses"), **{"model": ALIAS, "provider_routing": None, **fields})

    def _turn(self, body: dict) -> list[ChatMessage]:
        """A turn as the client stored it, and the user's next one."""
        answer = self._client().new_answer()
        answer.take(body)
        stored = {name: value for name, value in answer.result()["assistant"].items() if name != "served_by"}
        return [ChatMessage(**stored), ChatMessage(role="user", content="next")]

    @staticmethod
    def _models(wire) -> list:
        return [body["model"] for body in wire.bodies]

    @staticmethod
    def _replayed(body: dict, kind: str = "reasoning", key: str = "id") -> list:
        return [item[key] for item in body["input"] if item.get("type") == kind]

    async def test_the_next_call_goes_to_the_model_that_answered(self, wire):
        wire.answers = [_answer_of(NEW)]
        client = self._client()
        first = await client.chat_tools(FIRST_TURN, [])
        await client.chat([*FIRST_TURN, ChatMessage(**first["assistant"]), *FIRST_TURN])
        assert self._models(wire) == [ALIAS, NEW] and self._replayed(wire.bodies[1]) == [f"{NEW}/ok"]

    async def test_a_chain_another_model_wrote_is_not_replayed(self, wire):
        wire.answers = [_answer_of(NEW)]
        await self._client().chat([*FIRST_TURN, *self._turn(_answer_of(OLD, "old")), *self._turn(_answer_of(NEW, "new"))])
        assert wire.sent["model"] == NEW and self._replayed(wire.sent) == [f"{NEW}/new"]

    async def test_plain_reasoning_of_another_model_is(self, wire):
        """What is not encrypted has nothing to verify."""
        old = self._turn(responses_answer({"type": "reasoning", "id": "plain", "content": [
            {"type": "reasoning_text", "text": "hm"}]}, message_item(), model=OLD))
        wire.answers = [_answer_of(NEW)]
        await self._client().chat([*FIRST_TURN, *old, *self._turn(_answer_of(NEW, "new"))])
        assert self._replayed(wire.sent) == ["plain", f"{NEW}/new"]

    @pytest.mark.parametrize("other_half", [OLD, None], ids=["another model's", "without a block"])
    async def test_a_merged_turn_is_rebuilt_whole(self, wire, other_half):
        """The message validator merges two assistant turns. Replayed in part, a call's output would lack its call."""
        halves = [self._turn(responses_answer(
            {"type": "reasoning", "id": call, "encrypted_content": "BLOB"},
            {"type": "function_call", "call_id": call, "name": "echo", "arguments": "{}"}, model=model))[0]
            for call, model in (("c1", OLD), ("c2", NEW))]
        merged = ChatMessage(role="assistant", content="", tool_calls=[*halves[0].tool_calls, *halves[1].tool_calls],
                             reasoning_details=[block for half in halves[0 if other_half else 1:]
                                                for block in half.reasoning_details])
        wire.answers = [_answer_of(NEW)]
        await self._client().chat([*FIRST_TURN, merged, *(
            ChatMessage(role="tool", tool_call_id=call, content="r") for call in ("c1", "c2"))])
        assert wire.sent["model"] == NEW and self._replayed(wire.sent, "function_call", "call_id") == ["c1", "c2"]

    async def test_the_newest_turn_decides_even_when_it_names_none(self, wire):
        newest = self._turn(_answer_of(NEW, "new"))
        del newest[0].reasoning_details[0]["served_model"]
        wire.answers = [_answer_of(NEW)]
        await self._client().chat([*FIRST_TURN, *self._turn(_answer_of(OLD, "old")), *newest])
        assert wire.sent["model"] == ALIAS

    @pytest.mark.parametrize("refusal", [refused(503), refused(404), refused(400, "vendor/model-4 is not a valid model ID")])
    async def test_a_refusal_goes_back_to_the_alias(self, wire, refusal):
        wire.answers = [refusal, _answer_of(OLD)]
        await self._client().chat([*FIRST_TURN, *self._turn(_answer_of(NEW))])
        assert self._models(wire) == [NEW, ALIAS] and wire.slept == []
        assert responses_request._newest_refused_until == {}, "only the newest of a walk-down is locked"

    async def test_an_entry_without_an_alias_has_no_other_name_to_try(self, wire):
        wire.answers = [refused(400, "vendor/model is not a valid model ID")]
        with pytest.raises(httpx.HTTPStatusError):
            await self._client(model="vendor/model").chat(_on("Alpha Cloud"))
        assert len(wire.bodies) == 1

    @pytest.mark.parametrize("fields", [{"model": NEW}, {"base_url": "https://llm.example/v1"}])
    async def test_only_an_alias_of_the_gateway_is_followed(self, wire, fields):
        client = self._client(**fields)
        wire.answers = [_answer_of(f"{NEW}-001")]
        first = await client.chat_tools(FIRST_TURN, [])
        await client.chat([*FIRST_TURN, ChatMessage(**first["assistant"]), *FIRST_TURN])
        assert self._models(wire) == [client.model] * 2

    @pytest.mark.parametrize("known,asked_for", [({NEW_SLUG: NEW}, NEW), ({}, NEW_SLUG)], ids=["listed", "unlisted"])
    async def test_after_a_walk_down_it_goes_back_to_the_newest(self, wire, known, asked_for):
        """A better model before a warm cache; a rate limit passes within seconds."""
        responses_request._model_ids.update(known)
        wire.answers = [_walked_down(), _answer_of(NEW)]
        client = self._client()
        first = (await client.chat_tools(FIRST_TURN, []))["assistant"]
        assert first["reasoning_details"][0]["served_model"] == OLD, "the author of the items stays on record"
        await client.chat([*FIRST_TURN, ChatMessage(**first), *FIRST_TURN])
        assert self._models(wire) == [ALIAS, asked_for]

    async def test_after_another_failure_it_stays_on_the_older(self, wire):
        """Else each turn would wait for the same timeout again."""
        wire.answers = [_answer_of(OLD)]
        await self._client().chat([*FIRST_TURN, *self._turn(_walked_down(504))])
        assert wire.sent["model"] == OLD

    async def test_a_newest_model_refused_by_name_is_left_alone_for_a_while(self, wire, monkeypatch):
        now = [1000.0]
        monkeypatch.setattr(responses_request, "time", SimpleNamespace(monotonic=lambda: now[0]))
        run = [*FIRST_TURN, *self._turn(_walked_down())]
        wire.answers = [refused(404), _walked_down()]
        for elapsed in (0, 1, responses_request._NEWEST_REFUSED_FOR_S):
            now[0] += elapsed
            await self._client().chat(run)
        assert self._models(wire) == [NEW_SLUG, ALIAS, OLD, NEW_SLUG]
