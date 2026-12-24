"""What only OpenRouter takes: the question for the backend, the sticky session, its plugins. Both routes."""
from __future__ import annotations

import pytest

from agent_system.llm.models import ChatMessage
from plugins.llm_openai_compat.openrouter_routing import openrouter_routing_info

MESSAGES = [ChatMessage(role="user", content="hi")]
ELSEWHERE = {"base_url": "https://api.openai.com/v1"}
PLUGINS = [{"id": "response-healing"}]


def _backends(*backends: tuple[str, bool]) -> dict:
    return {"endpoints": {"available": [{"provider": name, "selected": chosen} for name, chosen in backends]}}


@pytest.mark.parametrize("body,said", [
    ({"openrouter_metadata": {**_backends(("A", True), ("B", False)), "attempt": 0, "strategy": "latest",
                              "region": "FRA", "summary": "not kept"}},
     {"selected": "A", "available": ["A", "B"], "attempt": 0, "strategy": "latest", "region": "FRA"}),
    ({"provider": "A"}, {"selected": "A"}),
    ({"provider": "A", "openrouter_metadata": _backends(("A", False))}, {"selected": "A", "available": ["A"]}),
    ({"openrouter_metadata": {}}, None), ({"openrouter_metadata": {"endpoints": None}}, None), ({"id": "x"}, None)])
def test_what_an_answer_says_about_its_backend(body, said):
    """None and no empty dict: a field that always holds something cannot be told from one that works."""
    assert openrouter_routing_info(body) == said


async def _sent(wire, client) -> dict:
    wire.bodies.clear()
    await client.chat_tools(MESSAGES, [])
    return wire.sent


async def test_the_cache_key_is_the_session_too(wire, route):
    """The prompt cache lies on one backend; a session's requests go to the same one."""
    wire.answers = [route.ok()]
    body = await _sent(wire, route.client(prompt_cache_key="auto"))
    assert body["session_id"] == body["prompt_cache_key"]
    body = await _sent(wire, route.client(prompt_cache_key="auto", **ELSEWHERE))
    assert body["prompt_cache_key"] and "session_id" not in body, "OpenAI refuses what it does not know"


async def test_plugins_go_to_the_gateway_and_cache_options_to_both(wire, route):
    wire.answers = [route.ok()]
    options = {"plugins": PLUGINS, "prompt_cache_options": {"mode": "explicit"}}
    if not route.chats:
        options["safety_identifier"] = "user-42"
    for place, plugins in (({}, PLUGINS), (ELSEWHERE, None)):
        body = await _sent(wire, route.client(**options, **place))
        assert {name: body[name] for name in options if name in body} == {
            name: value for name, value in {**options, "plugins": plugins}.items() if value}


async def test_what_no_entry_sets_is_not_sent(wire, route):
    wire.answers = [route.ok()]
    body = await _sent(wire, route.client())
    assert not {"plugins", "prompt_cache_options", "safety_identifier", "session_id", "prompt_cache_key"} & body.keys()


async def test_only_the_gateway_is_asked_who_answered(wire, route):
    wire.answers = [route.ok()]
    for place in ({}, ELSEWHERE):
        await route.client(**place).chat(MESSAGES)
    assert [request.headers.get("x-openrouter-metadata") for request in wire.requests] == ["enabled", None]
