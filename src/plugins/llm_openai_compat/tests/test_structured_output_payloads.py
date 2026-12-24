"""The field that asks for structured output on the two routes, and when no request may go out."""
from __future__ import annotations

import pytest

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.models import ChatMessage
from agent_system.llm.structured_output import JSON_OBJECT, ResponseFormat, StructuredOutputUnsupported
from plugins.llm_common.tests.llm_upstream import ask
from plugins.llm_openai_compat.tests.compat_wire import Route, refused, responses_answer

SCHEMA = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"],
          "additionalProperties": False}
MESSAGES = [ChatMessage(role="user", content="where to?")]
TOOLS = [{"type": "function", "function": {"name": "lookup", "description": "d",
                                           "parameters": {"type": "object", "properties": {}}}}]

both = pytest.mark.parametrize("streaming", [False, True], ids=["whole", "streamed"])


def _client(route: Route, streaming: bool = False, **can):
    return route.client(capabilities=ModelCapabilitiesConfig(streaming=streaming, **can))


def _asked_for(route: Route, body: dict) -> dict | None:
    return body.get("response_format") if route.chats else body.get("text", {}).get("format")


@both
async def test_the_schema_goes_out_beside_the_tools(wire, route, streaming):
    wire.answers = [route.ok(streaming)]
    wanted = ResponseFormat(schema=SCHEMA, name="place", strict=True, description="where")
    await ask(_client(route, streaming, structured_output=True), streaming, MESSAGES, TOOLS, response_format=wanted)
    fields = {"name": "place", "schema": SCHEMA, "strict": True, "description": "where"}
    assert _asked_for(route, wire.sent) == (
        {"type": "json_schema", "json_schema": fields} if route.chats else {"type": "json_schema", **fields})
    assert wire.sent["tools"]


async def test_json_mode_and_a_call_without_a_format(wire, route):
    wire.answers = [route.ok()]
    client = _client(route, structured_output=True)
    await client.chat(MESSAGES, response_format=ResponseFormat(type=JSON_OBJECT))
    await client.chat(MESSAGES)
    assert [_asked_for(route, body) for body in wire.bodies] == [{"type": "json_object"}, None]


@both
@pytest.mark.parametrize("wanted", [ResponseFormat(type=JSON_OBJECT), ResponseFormat(schema=SCHEMA)])
async def test_what_the_entry_does_not_declare_is_not_asked_for(wire, route, streaming, wanted):
    """``json_mode`` alone is a note in the catalogue nobody checked."""
    client = _client(route, streaming, json_mode=True)
    assert not client.supports_response_format(wanted)
    with pytest.raises(StructuredOutputUnsupported, match="capabilities.structured_output"):
        await ask(client, streaming, MESSAGES, TOOLS, response_format=wanted)
    assert wire.bodies == []


async def test_a_healed_request_still_asks_for_it(wire):
    client = _client(Route("responses"), structured_output=True)
    answer = client.new_answer()
    answer.take(responses_answer({"type": "reasoning", "id": "rs_1", "encrypted_content": "BLOB"}))
    wire.answers = [refused(400, "invalid_encrypted_content"), responses_answer()]
    await client.chat([*MESSAGES, ChatMessage(**answer.result()["assistant"]), *MESSAGES],
                      response_format=ResponseFormat(schema=SCHEMA, name="place"))
    assert len(wire.bodies) == 2, "fixture: nothing was healed"
    assert wire.bodies[0]["text"] == wire.bodies[1]["text"]
