"""What a client gets with its one source of events: the whole answer, the text, the stream."""
import pytest

from agent_system.config.models import ModelCapabilitiesConfig
from agent_system.llm.models import ChatMessage
from agent_system.llm.structured_output import JSON_OBJECT, JSON_SCHEMA, ResponseFormat, StructuredOutputUnsupported
from plugins.llm_common.chat_client import EventChatClient
from plugins.llm_common.tests.llm_upstream import ask

MESSAGES = [ChatMessage(role="user", content="hi")]


class _Client(EventChatClient):
    PROVIDER = "stand-in"
    response_format_kinds = (JSON_SCHEMA,)

    def __init__(self) -> None:
        self.model = "m"
        self.capabilities = ModelCapabilitiesConfig(structured_output=True, json_mode=True)
        self.asked: list[bool] = []
        self.closed = False

    async def _events(self, messages, tools, cancellation_token, status_scope, response_format, streaming):
        self.asked.append(streaming)
        try:
            yield {"type": "content_delta", "delta": "da", "accumulated": "da"}
            yield {"type": "final", "assistant": {"role": "assistant", "content": "da"}, "finish_reason": "stop"}
        finally:
            self.closed = True


async def test_the_three_ways_to_ask_are_one_request():
    client = _Client()
    assert await client.chat(MESSAGES) == "da"
    whole, streamed = await ask(client, False, MESSAGES), await ask(client, True, MESSAGES)
    assert whole == {"assistant": {"role": "assistant", "content": "da"}, "finish_reason": "stop"}
    assert streamed == {"type": "final", **whole}
    assert client.asked == [False, False, True]


async def test_a_caller_that_stops_reading_closes_the_request_with_the_stream():
    client = _Client()
    stream = client.chat_tools_streaming(MESSAGES, [])
    await anext(stream)
    assert not client.closed, "fixture: the request is over before the caller stops"
    await stream.aclose()
    assert client.closed


@pytest.mark.parametrize("streaming", [True, False], ids=["stream", "whole"])
async def test_an_answers_format_the_route_lacks_is_refused_before_anything_is_asked(streaming):
    client = _Client()
    with pytest.raises(StructuredOutputUnsupported):
        await ask(client, streaming, MESSAGES, response_format=ResponseFormat(type=JSON_OBJECT))
    assert client.asked == []
