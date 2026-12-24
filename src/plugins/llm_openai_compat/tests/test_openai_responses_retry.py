"""The Responses client from the call to the wire: what an answer is read as, what is asked again, what a refusal changes."""
from __future__ import annotations

import asyncio
import json
import re
import threading

import httpx
import pytest

from agent_system.config.models.llm import ModelCapabilitiesConfig
from agent_system.llm.models import (
    ChatMessage,
    LLMConnectionError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
)
from agent_system.utils.reasoning_artifacts import thinking_text
from plugins.llm_common.tests.llm_upstream import Hooks, Upstream, ask, sse
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient
from plugins.llm_openai_compat.tests.compat_wire import message_item, refused, responses_answer

MODEL = "vendor/model"
MESSAGES = [ChatMessage(role="user", content="hi")]
CALL = {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "read", "arguments": '{"a": 1}'}
THOUGHT = {"type": "reasoning", "id": "rs_1", "encrypted_content": "BLOB",
           "summary": [{"type": "summary_text", "text": "hm"}]}

both = pytest.mark.parametrize("streaming", [False, True], ids=["whole", "streamed"])


def _client(**fields) -> OpenAIResponsesClient:
    return OpenAIResponsesClient(**{"model": MODEL, "api_key": "k", "max_retries": 2, "retry_backoff": 1.0, **fields})


def _as(streaming: bool, answer: dict, kind: str = "completed") -> dict | list:
    """*answer* as this way to ask gets it."""
    return [{"type": f"response.{kind}", "response": answer}, "[DONE]"] if streaming else answer


def _text(delta: str) -> dict:
    return {"type": "response.output_text.delta", "delta": delta}


def _orders(wire) -> list:
    return [body.get("provider", {}).get("order") for body in wire.bodies]


class TestTheAnswer:
    @both
    async def test_items_text_calls_backend_and_usage(self, wire, streaming):
        items = [THOUGHT, message_item("Hallo"), CALL]
        answer = responses_answer(*items, provider="Alpha Cloud", model="vendor/model-0301")
        wire.answers = [_as(streaming, answer)]
        client = _client()
        hooks = Hooks(client)

        result = await ask(client, streaming, MESSAGES)

        assistant = result["assistant"]
        assert assistant["content"] == "Hallo" and assistant["served_by"] == "Alpha Cloud"
        assert assistant["tool_calls"] == [
            {"id": "call_1", "type": "function", "function": {"name": "read", "arguments": '{"a": 1}'}}]
        [block] = assistant["reasoning_details"]
        assert (block["items"], block["model"], block["served_model"]) == (items, MODEL, "vendor/model-0301")
        assert thinking_text(assistant) == "hm" and "reasoning_content" not in assistant
        assert result["usage"] == {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}
        assert not {"finish_reason", "refusal"} & result.keys()
        assert str(wire.requests[0].url).endswith("/responses") and wire.sent.get("stream", False) is streaming
        [post] = hooks.post
        assert len(hooks.pre) == 1 and post["response_data"] == answer and post["usage"] == result["usage"]
        assert post["routing"] == {"selected": "Alpha Cloud"} and not post.get("error")

    async def test_the_deltas_of_a_stream(self, wire):
        wire.answers = [[{"type": "response.reasoning_text.delta", "delta": "h"},
                         {"type": "response.reasoning_summary_text.delta", "delta": "m"}, _text("Hal"), _text("lo"),
                         {"type": "response.function_call_arguments.delta", "output_index": 2, "delta": '{"a"'},
                         {"type": "response.output_item.added", "item": {}}, {"elapsed_ms": 12},
                         {"type": "response.completed", "response": responses_answer(message_item("Hallo"))}]]
        events = [event async for event in _client().chat_tools_streaming(MESSAGES, [])]
        assert events[:-1] == [
            {"type": "thinking_delta", "delta": "h"}, {"type": "thinking_delta", "delta": "m"},
            {"type": "content_delta", "delta": "Hal", "accumulated": "Hal"},
            {"type": "content_delta", "delta": "lo", "accumulated": "Hallo"},
            {"type": "tool_call_delta", "index": 2, "delta": {"function": {"arguments": '{"a"'}}}]
        assert events[-1]["type"] == "final" and events[-1]["assistant"]["content"] == "Hallo"

    async def test_the_details_and_the_cost_of_the_usage(self, wire):
        wire.answers = [responses_answer(usage={
            "input_tokens": 100, "output_tokens": 20, "cost": 0.0123, "is_byok": False,
            "input_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 60},
            "output_tokens_details": {"reasoning_tokens": 3}})]
        assert (await _client().chat_tools(MESSAGES, []))["usage"] == {
            "prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120, "cost": 0.0123, "is_byok": False,
            "prompt_tokens_details": {"cached_tokens": 40, "cache_write_tokens": 60},
            "completion_tokens_details": {"reasoning_tokens": 3}}

    @both
    @pytest.mark.parametrize("details,reason", [
        ({"reason": "max_output_tokens"}, "length"), ({"reason": "content_filter"}, "content_filter"),
        ({"reason": "something_new"}, "something_new"), ({"reason": None}, "length"), (None, "length")])
    async def test_a_cut_answer_says_so_and_stays(self, wire, streaming, details, reason):
        body = responses_answer(CALL, status="incomplete", incomplete_details=details)
        wire.answers = [_as(streaming, body, "incomplete")]
        client = _client()
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)
        assert result["finish_reason"] == hooks.post[0]["finish_reason"] == reason
        assert result["assistant"]["tool_calls"] and len(wire.bodies) == 1

    @pytest.mark.parametrize("status", [{"status": "completed"}, {
        "status": "incomplete", "incomplete_details": {"reason": "content_filter"}}], ids=["completed", "filtered"])
    async def test_a_refusal_is_a_content_filters_end_and_says_why(self, wire, status):
        wire.answers = [responses_answer({"type": "message", "content": [{"type": "refusal", "refusal": "I can't."}]},
                                         **status)]
        result = await _client().chat_tools(MESSAGES, [])
        assert (result["finish_reason"], result["refusal"]) == ("content_filter", "I can't.")

    @pytest.mark.parametrize("answer", [
        responses_answer(status="incomplete", output=[], incomplete_details={"reason": "max_output_tokens"}),
        {"error": {"code": "invalid_prompt", "message": "no"}}], ids=["budget spent", "error"])
    async def test_a_chat_that_brought_no_text_raises(self, wire, answer):
        wire.answers = [answer]
        with pytest.raises(LLMServerError):
            await _client().chat(MESSAGES)

    async def test_an_entry_that_forbids_streams_is_asked_for_the_whole(self, wire):
        wire.answers = [responses_answer()]
        client = _client(capabilities=ModelCapabilitiesConfig(streaming=False))
        assert [event["type"] async for event in client.chat_tools_streaming(MESSAGES, [])] == ["final"]
        assert "stream" not in wire.sent

    def test_a_subclass_whose_transport_has_no_stream_says_so(self):
        class OfAnSDK(OpenAIResponsesClient):
            _STREAMS_SSE = False

        assert _client().supports_streaming() and not OfAnSDK(model="m", api_key="k").supports_streaming()


class TestErrorsInAnAnswer:
    ERROR = {"code": "invalid_request", "message": "bad tool schema"}

    @both
    @pytest.mark.parametrize("body", [{"error": ERROR}, {"status": "failed", "error": ERROR}])
    async def test_one_that_stays_is_handed_on(self, wire, streaming, body):
        wire.answers = [_as(streaming, {**body, "usage": {"input_tokens": 7, "output_tokens": 0}}, "failed")]
        client = _client()
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)
        assert result["assistant"]["error"]["type"] == "upstream_error_invalid_request"
        assert result["usage"]["prompt_tokens"] == 7
        assert [post["error"] for post in hooks.post] == ["bad tool schema"] and len(wire.bodies) == 1

    @pytest.mark.parametrize("event", [{"type": "error", "error": ERROR}, {"type": "error", **ERROR}, {"error": ERROR}])
    async def test_an_error_event_is_read_in_each_of_its_shapes(self, wire, event):
        wire.answers = [[_text("Hal"), event]]
        result = await ask(_client(), True, MESSAGES)
        assert result["assistant"]["error"]["message"] == "bad tool schema"

    async def test_an_error_of_the_content_filter_keeps_that_name(self, wire):
        """The agent loop goes on to the next model at once, by the type's first word."""
        wire.answers = [{"error": {"code": "content_filter", "message": "blocked"}}]
        result = await _client().chat_tools(MESSAGES, [])
        assert result["assistant"]["error"]["type"] == "content_filter" and len(wire.bodies) == 1

    @both
    @pytest.mark.parametrize("error,status", [
        ({"code": "server_error", "message": "aborted"}, 0), ({"code": 502, "message": "bad gateway"}, 502), (None, 0)],
        ids=["name", "number", "a failure without an error"])
    async def test_one_that_may_pass_is_asked_again_and_then_raised(self, wire, streaming, error, status):
        wire.answers = [_as(streaming, {"status": "failed", "error": error}, "failed")]
        with pytest.raises(LLMServerError) as failed:
            await ask(_client(), streaming, MESSAGES)
        assert failed.value.status_code == status
        assert len(wire.bodies) == 3 and wire.slept == [1.0, 2.0]

    async def test_the_text_of_a_failed_answer_is_none(self, wire):
        wire.answers = [responses_answer(message_item("Hal"), status="failed"), responses_answer()]
        assert await _client().chat(MESSAGES) == "ok"

    @both
    @pytest.mark.parametrize("body", [{}, {"status": "completed", "output": []}, {"output": None}, [], None, "<html>",
                                      {"output": [{"type": "message", "content": "text"}], "usage": 3}])
    async def test_what_holds_no_answer_is_asked_again(self, wire, streaming, body):
        wire.answers = [httpx.Response(200, text=body if isinstance(body, str) else json.dumps(body)),
                        _as(streaming, responses_answer())]
        assert (await ask(_client(), streaming, MESSAGES))["assistant"]["content"] == "ok"
        assert len(wire.bodies) == 2

    async def test_a_body_cut_inside_a_character_is_asked_again(self, wire):
        cut = json.dumps(responses_answer(message_item("ü")), ensure_ascii=False).encode()
        wire.answers = [httpx.Response(200, content=cut[:cut.index("ü".encode()) + 1]), responses_answer()]
        assert await _client().chat(MESSAGES) == "ok"

    async def test_nulls_where_the_format_has_values_cost_nothing(self, wire):
        wire.answers = [responses_answer(
            None, {"type": "message", "content": [None, {"type": "output_text", "text": None}]}, message_item("ok"),
            usage={"input_tokens": None, "output_tokens": 2}, error=None, openrouter_metadata=None)]
        result = await _client().chat_tools(MESSAGES, [])
        assert result["assistant"]["content"] == "ok" and result["usage"]["total_tokens"] == 2


class TestAStreamThatEndsEarly:
    async def test_it_is_asked_again(self, wire):
        wire.answers = [[_text("Hal")], _as(True, responses_answer())]
        events = [event async for event in _client().chat_tools_streaming(MESSAGES, [])]
        assert [event["type"] for event in events] == ["content_delta", "stream_restart", "final"]
        assert events[-1]["assistant"]["content"] == "ok"

    async def test_then_what_came_is_handed_on_as_a_part(self, wire):
        """An error would change the run's model over a broken connection."""
        wire.answers = [[_text("Hal")]]
        result = await ask(_client(max_retries=1), True, MESSAGES)
        assert (result["assistant"]["content"], result["finish_reason"]) == ("Hal", "incomplete_stream")
        assert len(wire.bodies) == 2

    @pytest.mark.parametrize("then", ["hang", "drop"])
    async def test_behind_the_last_event_nothing_is_awaited(self, then):
        last = {"type": "response.completed", "response": responses_answer()}
        async with Upstream(sse(f"data: {json.dumps(last)}\n\n".encode(), then=then)) as upstream:
            client = _client(base_url=upstream.url, request_timeout=30, max_retries=0)
            result = await asyncio.wait_for(ask(client, True, MESSAGES), 5)
        assert result["assistant"]["content"] == "ok" and "finish_reason" not in result

    async def test_a_stream_of_keep_alives_ends_at_the_silence_limit(self):
        async with Upstream(sse(*[b": still here\n\n"] * 200, gap=0.02)) as upstream:
            with pytest.raises(LLMConnectionError):
                await ask(_client(base_url=upstream.url, max_retries=0, stream_silence_timeout=0.2), True, MESSAGES)


class TestFailures:
    @both
    @pytest.mark.parametrize("failure,raised", [(refused(503, "down"), LLMServerError),
                                                (httpx.ReadTimeout("slow"), LLMConnectionError),
                                                (httpx.RemoteProtocolError("dropped"), LLMConnectionError)])
    async def test_an_outage_is_waited_out_and_then_raised(self, wire, streaming, failure, raised):
        wire.answers = [failure, _as(streaming, responses_answer())]
        await ask(_client(), streaming, MESSAGES)
        assert len(wire.bodies) == 2 and wire.slept == [1.0]
        wire.answers = [failure]
        with pytest.raises(raised):
            await ask(_client(), streaming, MESSAGES)
        assert len(wire.bodies) == 5 and wire.slept == [1.0, 1.0, 2.0]

    @both
    async def test_a_refusal_is_not_repeated(self, wire, streaming):
        wire.answers = [refused(404, "No endpoints found for this model")]
        with pytest.raises(httpx.HTTPStatusError, match="No endpoints"):
            await ask(_client(), streaming, MESSAGES)
        assert len(wire.bodies) == 1


class TestRateLimits:
    @pytest.mark.parametrize("said,headers,raised,wait", [
        ("too many", {}, LLMRateLimitError, None), ("too many", {"retry_after": "42"}, LLMRateLimitError, 42.0),
        ("too many", {"retry_after": "6m0s"}, LLMRateLimitError, 360.0),
        ("too many", {"retry_after": "inf"}, LLMRateLimitError, None),
        ("quota exceeded for this project", {}, LLMQuotaExhaustedError, None),
        ("You exceeded your current quota", {"retry_after": "20"}, LLMRateLimitError, 20.0),
        ("Resource has been exhausted. quotaId: GenerateRequestsPerMinutePerProject", {}, LLMRateLimitError, None)])
    async def test_one_of_the_gateway_is_the_agent_loops_to_wait_for(self, wire, said, headers, raised, wait):
        wire.answers = [refused(429, said, **headers)]
        with pytest.raises(LLMRateLimitError) as limited:
            await _client().chat_tools(MESSAGES, [])
        assert type(limited.value) is raised and limited.value.retry_after == wait
        assert len(wire.bodies) == 1 and wire.slept == []

    @both
    async def test_one_inside_an_answer_is_waited_for(self, wire, streaming):
        """An upstream's queue: full now, free within seconds."""
        limited = _as(streaming, {"error": {"code": "rate_limit_exceeded", "message": "too many requests"}}, "failed")
        wire.answers = [limited, limited, _as(streaming, responses_answer())]
        assert (await ask(_client(retry_backoff=3.0), streaming, MESSAGES))["assistant"]["content"] == "ok"
        assert wire.slept == [3.0, 6.0]

    @both
    @pytest.mark.parametrize("in_a_200", [False, True])
    async def test_the_service_tier_goes_first_then_the_pin(self, wire, streaming, in_a_200):
        limited = {"error": {"code": 429, "message": "slow down"}} if in_a_200 else refused(429, "slow down")
        wire.answers = [limited, limited, _as(streaming, responses_answer())]
        run = [*MESSAGES, ChatMessage(role="assistant", content="a", served_by="Alpha Cloud"), *MESSAGES]
        await ask(_client(service_tier="flex", max_retries=0), streaming, run)
        assert [body.get("service_tier") for body in wire.bodies] == ["flex", None, None]
        assert _orders(wire) == [["alpha"], ["alpha"], None] and wire.slept == []


def _turn(number: int, client: OpenAIResponsesClient, **fields) -> list[ChatMessage]:
    """A tool turn with an encrypted item, as the client stored it."""
    answer = client.new_answer()
    answer.take({"output": [{**THOUGHT, "id": f"rs_{number}"}, {**CALL, "call_id": f"c{number}"}]})
    return [ChatMessage(**answer.result()["assistant"], **fields),
            ChatMessage(role="tool", tool_call_id=f"c{number}", content="r")]


def _items(wire) -> list:
    return [re.findall(r'"id": "rs_(\d)"', json.dumps(body["input"])) for body in wire.bodies]


REFUSED = "The encrypted content for item rs_1 could not be verified."


class TestRefusedReasoning:
    """The items leave the request and the session, or each later step would be refused as well."""

    @both
    @pytest.mark.parametrize("refusal", [
        refused(400, REFUSED), refused(400, '"code": "invalid_encrypted_content"'),
        refused(404, "Your request contains encrypted reasoning or compaction content that was produced under a "
                     "different model."),
        refused(400, "Corrupted thought signature."),
        refused(400, "Invalid `signature` in `thinking` block. The block is bound to a different conversation."),
        *({"error": {"code": code, "message": "Provider returned error", "metadata": {"raw": REFUSED}}}
          for code in (400, 502, "server_error"))])
    async def test_the_request_goes_out_again_without_it(self, wire, streaming, refusal):
        client = _client(max_retries=0, service_tier="flex")
        hooks = Hooks(client)
        run = [*MESSAGES, *_turn(1, client), *_turn(2, client)]
        wire.answers = [refusal, _as(streaming, responses_answer())]
        assert (await ask(client, streaming, run))["assistant"]["content"] == "ok"
        assert _items(wire) == [["1", "2"], []] and wire.slept == []
        assert [item["call_id"] for item in wire.bodies[1]["input"] if item["type"] == "function_call"] == ["c1", "c2"]
        assert not any(message.reasoning_details for message in run)
        assert hooks.pre[0]["payload"] == wire.bodies[0], "the report shows what went out first"
        rest = [{name: value for name, value in body.items() if name != "input"} for body in wire.bodies]
        assert rest[0] == rest[1]

    async def test_the_healed_history_is_converted_off_the_event_loop_too(self, wire, monkeypatch):
        client = _client()
        convert, threads = client._messages_to_input, []
        monkeypatch.setattr(client, "_messages_to_input", lambda *args: threads.append(threading.get_ident()) or convert(*args))
        wire.answers = [refused(400, REFUSED), responses_answer()]
        await client.chat([*MESSAGES, *_turn(1, client)])
        assert len(threads) == 2 and threading.get_ident() not in threads

    async def test_a_dropped_tier_stays_dropped(self, wire):
        client = _client(service_tier="flex")
        wire.answers = [refused(429), refused(400, REFUSED), responses_answer()]
        await client.chat([*MESSAGES, *_turn(1, client)])
        assert [body.get("service_tier") for body in wire.bodies] == ["flex", None, None]

    @pytest.mark.parametrize("history", [True, False])
    async def test_a_refusal_that_stays_is_raised(self, wire, history):
        client = _client()
        wire.answers = [refused(400, REFUSED)]
        with pytest.raises(httpx.HTTPStatusError):
            await client.chat([*MESSAGES, *(_turn(1, client) if history else [])])
        assert len(wire.bodies) == 1 + history

    async def test_after_a_released_pin_first_what_its_backend_signed(self, wire):
        """The rest still verifies where the request goes now."""
        client = _client()
        run = [*MESSAGES, *_turn(1, client, served_by="Alpha Cloud"), *_turn(2, client, served_by="Beta Cloud")]
        wire.answers = [refused(404, "No endpoints found"), refused(400, REFUSED), refused(400, REFUSED),
                        responses_answer()]
        await client.chat(run)
        assert _orders(wire) == [["beta"], None, None, None]
        assert _items(wire) == [["1", "2"], ["1", "2"], ["1"], []]


class TestACallLeftOut:
    async def test_a_turn_that_lost_a_call_is_rebuilt(self, wire):
        """Its items would bring back the call, to which no result exists."""
        client = _client()
        answer = client.new_answer()
        answer.take({"output": [THOUGHT, CALL, {**CALL, "id": "fc_2", "call_id": "call_2"}]})
        turn = ChatMessage(**answer.result()["assistant"])
        turn.tool_calls = turn.tool_calls[:1]
        wire.answers = [responses_answer()]
        await client.chat([*MESSAGES, turn, ChatMessage(role="tool", tool_call_id="call_1", content="r")])
        assert [(item["type"], item.get("call_id")) for item in wire.sent["input"][1:]] == [
            ("function_call", "call_1"), ("function_call_output", "call_1")]


class TestAnotherHost:
    async def test_it_gets_nothing_of_the_gateways(self, wire, caplog):
        wire.answers = [responses_answer()]
        client = _client(base_url="https://llm.example/v1", provider_routing={"order": ["alpha"]}, plugins=[{"id": "web"}])
        await client.chat([*MESSAGES, ChatMessage(role="assistant", content="a", served_by="Alpha Cloud"), *MESSAGES])
        assert not {"provider", "plugins", "session_id"} & wire.sent.keys()
        assert caplog.text.count("NOT sent") == 2

    @pytest.mark.parametrize("base_url,tool,strict", [
        ("https://api.openai.com/v1", {}, False), ("https://api.openai.com/v1", {"strict": True}, True),
        ("https://openrouter.ai/api/v1", {"strict": True}, True), ("https://openrouter.ai/api/v1", {}, None)])
    async def test_openai_takes_a_schema_as_strict_unless_told(self, wire, base_url, tool, strict):
        wire.answers = [responses_answer()]
        await _client(base_url=base_url).chat_tools(MESSAGES, [{"type": "function", "function": {
            "name": "f", "parameters": {"type": "object", "properties": {}}, **tool}}])
        assert wire.sent["tools"][0].get("strict") is strict
