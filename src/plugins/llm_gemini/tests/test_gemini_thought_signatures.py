"""Thought signatures on the native Gemini routes: kept where they came, sent back the way Google documents.

- Only the first functionCall part of a step carries the signature; it used to
  be copied onto every parallel call and replayed on each.
- A text part's signature was never read, so a chat turn lost its reasoning.
- The batch result dropped every signature, and the sync path behind a failed
  batch then sent the open turn's calls unsigned -- a sure 400.

SDK answers are built from the SDK's own types.
"""
import base64
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import types

from agent_system.llm.models import ChatMessage
from plugins.llm_common.tests.llm_upstream import Upstream, ask, sse
from plugins.llm_gemini.gemini_client import GeminiClient
from plugins.llm_gemini.gemini_sdk_client import GeminiSDKClient
from plugins.llm_gemini.gemini_sdk_convert import sdk_request
from plugins.llm_gemini.gemini_signatures import BYPASS, text_signature_details
from plugins.llm_gemini.gemini_utils import convert_openai_messages_to_gemini

TOOLS = [{"type": "function", "function": {"name": name, "parameters": {}}} for name in ("look", "a", "b")]


def _call(call_id, signature=None):
    call = {"id": call_id, "type": "function", "function": {"name": "look", "arguments": "{}"}}
    if signature:
        call["extra_content"] = {"google": {"thought_signature": signature}}
    return call


def _step(*calls, content=None, details=None):
    return [ChatMessage(role="assistant", content=content, tool_calls=list(calls), reasoning_details=details),
            *[ChatMessage(role="tool", tool_call_id=c["id"], name="look", content="ok") for c in calls]]


def _signatures(contents):
    """thoughtSignature per functionCall part, per model turn."""
    return [[p.get("thoughtSignature") for p in c["parts"] if "functionCall" in p]
            for c in contents if c["role"] == "model"]


class TestReplayOnTheDictConverter:
    """convert_openai_messages_to_gemini: the REST route, and the SDK route builds on it."""

    def test_only_the_first_parallel_call_goes_back_signed(self):
        """Older sessions stored the first signature on every parallel call."""
        messages = [ChatMessage(role="user", content="go"), *_step(_call("a", "S"), _call("b", "S"), _call("c"))]
        _, contents = convert_openai_messages_to_gemini(messages)
        assert _signatures(contents) == [["S", None, None]]

    def test_an_unsigned_step_of_the_current_turn_takes_the_dummy_on_its_first_call(self):
        """Another model made it; the sync path behind a failed batch sent it unsigned."""
        messages = [ChatMessage(role="user", content="go"), *_step(_call("a"), _call("b"))]
        _, contents = convert_openai_messages_to_gemini(messages)
        assert _signatures(contents) == [[BYPASS, None]]

    def test_an_unsigned_step_of_an_earlier_turn_stays_unsigned(self):
        messages = [ChatMessage(role="user", content="go"), *_step(_call("a")),
                    ChatMessage(role="user", content="next")]
        _, contents = convert_openai_messages_to_gemini(messages)
        assert _signatures(contents) == [[None]]

    def test_a_text_signature_goes_back_on_the_text(self):
        details = text_signature_details("TXT")
        messages = [ChatMessage(role="user", content="hi"),
                    ChatMessage(role="assistant", content="hello", reasoning_details=details),
                    ChatMessage(role="user", content="more"),
                    *_step(_call("a", "S"), content="let me look", details=details)]
        _, contents = convert_openai_messages_to_gemini(messages)
        model = [c for c in contents if c["role"] == "model"]
        assert model[0]["parts"] == [{"text": "hello", "thoughtSignature": "TXT"}]
        assert model[1]["parts"][0] == {"text": "let me look", "thoughtSignature": "TXT"}

    def test_another_models_signatures_stay_home(self):
        """A switch between two Gemini models: the first one's signatures are a 400 at the second."""
        details = text_signature_details("TXT")
        messages = [ChatMessage(role="user", content="go"),
                    ChatMessage(role="assistant", content="let me look", reasoning_model="gemini-old",
                                reasoning_details=details, tool_calls=[_call("a", "S")]),
                    ChatMessage(role="tool", tool_call_id="a", name="look", content="ok")]
        _, own = convert_openai_messages_to_gemini(messages, model="gemini-old")
        assert _signatures(own) == [["S"]] and own[1]["parts"][0].get("thoughtSignature") == "TXT", \
            "fixture: the model's own signatures did not go back"
        _, other = convert_openai_messages_to_gemini(messages, model="gemini-new")
        assert _signatures(other) == [[BYPASS]]
        assert "thoughtSignature" not in other[1]["parts"][0]

    def test_a_tool_call_signature_block_is_no_text_signature(self):
        """OpenRouter writes its tool-call signatures in the same block, with the call's id."""
        details = [{"type": "reasoning.encrypted", "format": "google-gemini-v1", "data": "CALLSIG", "id": "a"}]
        messages = [ChatMessage(role="user", content="hi"),
                    ChatMessage(role="assistant", content="hello", reasoning_details=details)]
        _, contents = convert_openai_messages_to_gemini(messages)
        assert contents[-1]["parts"] == [{"text": "hello"}]

    def test_list_content_beside_tool_calls_goes_as_its_text(self):
        """A list as the text of a part fails the SDK's validation."""
        messages = [ChatMessage(role="user", content="go"),
                    *_step(_call("a", "S"), content=[{"type": "text", "text": "let me look"}])]
        _, contents = convert_openai_messages_to_gemini(messages)
        assert contents[1]["parts"][0] == {"text": "let me look"}


class TestReplayOnTheSdkConverter:
    @staticmethod
    def _parts(messages):
        client = GeminiSDKClient(model="gemini-x", api_key="k", context_window=1000, request_timeout=10)
        contents, _ = sdk_request(client.request_body(messages, TOOLS))
        return [p for c in contents if c.role == "model" for p in c.parts]

    def test_signatures_become_bytes_and_the_dummy_its_text(self):
        sig = base64.b64encode(b"\x01\x02signed").decode()
        messages = [ChatMessage(role="user", content="go"), *_step(_call("a", sig), _call("b")),
                    *_step(_call("c"), _call("d"))]
        parts = self._parts(messages)
        assert [p.thought_signature for p in parts] == [b"\x01\x02signed", None, BYPASS.encode(), None]

    def test_a_text_signature_goes_back_on_the_text_part(self):
        sig = base64.b64encode(b"text-signed").decode()
        messages = [ChatMessage(role="user", content="hi"),
                    ChatMessage(role="assistant", content="hello", reasoning_details=text_signature_details(sig)),
                    ChatMessage(role="user", content="more")]
        [part] = self._parts(messages)
        assert (part.text, part.thought_signature) == ("hello", b"text-signed")

    def test_the_client_names_its_model_to_the_converter(self):
        sig = base64.b64encode(b"text-signed").decode()
        messages = [ChatMessage(role="user", content="hi"),
                    ChatMessage(role="assistant", content="hello", reasoning_model="gemini-old",
                                reasoning_details=text_signature_details(sig)),
                    ChatMessage(role="user", content="more")]
        [part] = self._parts(messages)
        assert part.thought_signature is None


#: Bytes the SDK's url-safe base64 writes with "-" and "_", where the REST API has "+" and "/".
CALL_SIGNATURE, TEXT_SIGNATURE = b"\xfb\xff\xfe", b"\xff\xfb\xff"


class TestCaptureOnTheSdkClient:
    @pytest.mark.asyncio
    async def test_each_part_keeps_its_own_signature_and_the_text_its_own(self):
        client = GeminiSDKClient(model="gemini-x", api_key="k", context_window=1000, request_timeout=10)
        client._client = MagicMock()
        call = lambda name: types.FunctionCall(name=name, args={})  # noqa: E731
        client._client.aio.models.generate_content = AsyncMock(return_value=types.GenerateContentResponse(
            candidates=[types.Candidate(finish_reason="STOP", content=types.Content(role="model", parts=[
                types.Part(text="let me look", thought_signature=TEXT_SIGNATURE),
                types.Part(function_call=call("a"), thought_signature=CALL_SIGNATURE),
                types.Part(function_call=call("b"))]))]))

        result = await client.chat_tools([ChatMessage(role="user", content="go")],
                                         [{"type": "function", "function": {"name": "a", "parameters": {}}}])

        calls = result["assistant"]["tool_calls"]
        assert calls[0]["extra_content"] == {"google": {"thought_signature": base64.b64encode(CALL_SIGNATURE).decode()}}
        assert "extra_content" not in calls[1]
        assert result["assistant"]["reasoning_details"] == text_signature_details(base64.b64encode(TEXT_SIGNATURE).decode())


@pytest.mark.parametrize("after", [[], [{"text": ""}]], ids=["last", "before an unsigned one"])
async def test_an_empty_text_part_of_a_stream_keeps_its_signature(after):
    """Google: when streaming, the text signature can arrive on an empty part."""
    chunks = [{"candidates": [{"content": {"parts": [
                  {"functionCall": {"name": "a", "args": {}}, "thoughtSignature": "S"},
                  {"functionCall": {"name": "b", "args": {}}}]}}]},
              {"candidates": [{"content": {"parts": [{"text": "", "thoughtSignature": "T"}, *after]}, "finishReason": "STOP"}]}]
    async with Upstream(sse(*(f"data: {json.dumps(chunk)}\n\n".encode() for chunk in chunks))) as upstream:
        client = GeminiClient(model="gemini-x", api_key="k", base_url=f"{upstream.url}/v1beta", request_timeout=10)
        final = (await ask(client, True, [ChatMessage(role="user", content="go")], TOOLS))["assistant"]
    assert [call.get("extra_content") for call in final["tool_calls"]] == [
        {"google": {"thought_signature": "S"}}, None]
    assert final["reasoning_details"] == text_signature_details("T")
