"""served_by is bookkeeping for the provider pin -- it must never reach a provider,
and neither may request_id, tool_request_ids or step, the run a stored message
opened, the ids its calls' tools ran under and the loop step it came from.

Strict providers reject unknown message keys (see
HTTPXOpenAIClient._sanitize_message_for_api), and a fallback chain can carry an
OpenRouter turn into any client. The paths differ: httpx and the OpenAI batch
writer and the OpenAI SDK client filter by whitelist, the Responses client and
Ollama rebuild messages from named fields. Each path is checked here.
"""
from __future__ import annotations

import json
from unittest.mock import patch

import httpx
import openai
import pytest

from agent_system.llm.models import ChatMessage
from plugins.llm_ollama.ollama_client import OllamaNativeAsyncClient
from plugins.llm_openai.openai_client import OpenAIAsyncClient
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient

TURN = [ChatMessage(role="user", content="hi", request_id="run0000001"),
        ChatMessage(role="assistant", content="ok", served_by="Google AI Studio",
                    tool_request_ids={"call_1": "run0000001_001"}, step=1),
        ChatMessage(role="user", content="next", request_id="run0000002")]
PRIVATE = ("served_by", "request_id", "tool_request_ids", "step")


def _assert_absent(messages):
    assert messages, "nothing was sent -- vacuous test"
    assert all(key not in m for m in messages for key in PRIVATE), messages


def test_httpx_whitelist_drops_it():
    clean = HTTPXOpenAIClient._sanitize_message_for_api(
        {"role": "assistant", "content": "ok", "served_by": "Google AI Studio", "request_id": "run0000001",
         "tool_request_ids": {"call_1": "run0000001_001"}, "step": 1})
    assert not set(PRIVATE) & set(clean)


def test_responses_items_do_not_carry_it():
    client = OpenAIResponsesClient(model="m", api_key="k",
                                   base_url="https://openrouter.ai/api/v1")
    items = client._messages_to_input(list(TURN))
    assert items and not any(key in str(items) for key in PRIVATE)


def test_ollama_drops_it():
    with patch("httpx.AsyncClient"):
        client = OllamaNativeAsyncClient(model="llama2")
        _assert_absent(client._map_messages(list(TURN)))


def test_openai_batch_body_drops_it():
    from agent_system.llm.batch.models import BatchJob, BatchRequest
    from plugins.llm_openai_compat.openai_batch import OpenAIBatchClient

    # batch_client dumps the whole ChatMessage (mode="json", None included).
    request = BatchRequest(model="m", messages=[m.model_dump(mode="json") for m in TURN])
    line = json.loads(OpenAIBatchClient(api_key="k")._lines(BatchJob(requests=[request])))
    _assert_absent(line["body"]["messages"])


@pytest.mark.parametrize("path", ["chat", "chat_tools", "chat_tools_streaming"])
async def test_openai_sdk_drops_it(path):
    bodies = []

    def refuse(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(400, text="the request is all this needs")

    client = OpenAIAsyncClient(model="gpt-4", api_key="k")
    client._client = openai.AsyncOpenAI(
        api_key="k", max_retries=0, http_client=httpx.AsyncClient(transport=httpx.MockTransport(refuse)))
    with pytest.raises(httpx.HTTPStatusError):
        if path == "chat_tools_streaming":
            async for _ in client.chat_tools_streaming(list(TURN), []):
                pass
        else:
            await getattr(client, path)(list(TURN), *([] if path == "chat" else [[]]))

    [body] = bodies
    _assert_absent(body["messages"])
