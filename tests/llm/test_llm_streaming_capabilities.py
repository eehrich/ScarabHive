"""A model entry can switch streaming off for each client that has it."""
import pytest

from agent_system.config.models import ModelCapabilitiesConfig
from plugins.llm_ollama.ollama_client import OllamaNativeAsyncClient
from plugins.llm_openai.openai_client import OpenAIAsyncClient
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient


@pytest.mark.parametrize("client", [HTTPXOpenAIClient, OpenAIResponsesClient, OpenAIAsyncClient,
                                    OllamaNativeAsyncClient])
@pytest.mark.parametrize("capabilities,streams", [
    (None, True), (ModelCapabilitiesConfig(), True), (ModelCapabilitiesConfig(streaming=True), True),
    (ModelCapabilitiesConfig(streaming=False), False)])
def test_a_client_streams_unless_its_entry_says_no(client, capabilities, streams):
    key = {} if client is OllamaNativeAsyncClient else {"api_key": "k"}
    assert client(model="m", capabilities=capabilities, **key).supports_streaming() is streams
