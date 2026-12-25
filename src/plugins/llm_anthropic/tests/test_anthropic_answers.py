"""What becomes of an answer of the Messages API, and of each way a request fails. Against a scripted server."""
import asyncio
import json
import threading

import httpx
import pytest

from agent_system.config.models import LLMModelConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.llm import pricing
from agent_system.llm.models import (
    ChatMessage, LLMConnectionError, LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError,
)
from plugins.llm_anthropic.anthropic_answer import usage_to_openai
from plugins.llm_anthropic.anthropic_client import AnthropicAsyncClient
from plugins.llm_anthropic.provider import build_anthropic
from plugins.llm_common.tests.llm_upstream import Hooks, Upstream, ask, drain, silent, sse, status

MESSAGES = [ChatMessage(role="user", content="hi")]
TOOLS = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
USAGE = {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10}
both = pytest.mark.parametrize("streaming", [True, False], ids=["stream", "whole"])


def _event(kind: str, **data) -> bytes:
    return f"event: {kind}\ndata: {json.dumps({'type': kind, **data})}\n\n".encode()


START = _event("message_start", message={"id": "msg_1", "content": [], "stop_reason": None,
                                         "usage": {"input_tokens": 7, "output_tokens": 1}})


def _block(index: int, block: dict, *deltas: dict) -> bytes:
    return b"".join([_event("content_block_start", index=index, content_block=block),
                     *(_event("content_block_delta", index=index, delta=delta) for delta in deltas),
                     _event("content_block_stop", index=index)])


def _text(text: str, index: int = 0) -> bytes:
    return _block(index, {"type": "text", "text": ""}, {"type": "text_delta", "text": text})


def _call(index: int, *pieces: str, name: str = "f") -> bytes:
    return _block(index, {"type": "tool_use", "id": f"toolu_{index}", "name": name, "input": {}},
                  *({"type": "input_json_delta", "partial_json": piece} for piece in pieces))


def _end(reason: str = "end_turn", **delta) -> bytes:
    return _event("message_delta", delta={"stop_reason": reason, **delta}, usage={"output_tokens": 3}) + _event("message_stop")


def _failed(kind: str, message: str = "nope") -> bytes:
    return _event("error", error={"type": kind, "message": message})


def _refused(code: int, kind: str = "x", message: str = "nope", headers=None):
    return status(code, json.dumps({"type": "error", "error": {"type": kind, "message": message}}), headers=headers)


HALF = START + _event("content_block_start", index=0, content_block={"type": "text", "text": ""}) + _event(
    "content_block_delta", index=0, delta={"type": "text_delta", "text": "Hal"})
ANSWER = sse(START, _text("da"), _end())


@pytest.fixture
def waits(monkeypatch):
    """The waits of the clients, noted instead of slept."""
    slept = []

    async def sleep(self, seconds, token=None):
        slept.append(seconds)
    monkeypatch.setattr(AnthropicAsyncClient, "_cancellable_sleep", sleep)
    return slept


def _client(upstream, **fields) -> AnthropicAsyncClient:
    return AnthropicAsyncClient(**{"model": "m", "api_key": "k", "base_url": upstream.url, "request_timeout": 5,
                                   "max_retries": 0, "rate_limit_max_retries": 0, **fields})


async def _result(*events: bytes, streaming: bool = True, **fields) -> dict:
    async with Upstream(sse(*events)) as upstream:
        return await ask(_client(upstream, **fields), streaming, MESSAGES, TOOLS)


class TestAnAnswer:
    @both
    async def test_text_thinking_and_calls_come_out_as_the_agent_loop_reads_them(self, streaming):
        result = await _result(
            START, _block(0, {"type": "thinking", "thinking": "", "signature": ""},
                          {"type": "thinking_delta", "thinking": "h"}, {"type": "thinking_delta", "thinking": "m"},
                          {"type": "signature_delta", "signature": "SIG"}),
            _block(1, {"type": "redacted_thinking", "data": "DATA"}), _text("da", 2), _call(3, '{"a"', ": 1}"),
            _call(4), _end("tool_use"), streaming=streaming)
        assistant = result["assistant"]
        assert assistant["content"] == "da" and assistant["thinking_model"] == "m"
        assert [{k: v for k, v in block.items() if not k.startswith("_")} for block in assistant["thinking_blocks"]] == [
            {"type": "thinking", "thinking": "hm", "signature": "SIG"}, {"type": "redacted_thinking", "data": "DATA"}]
        assert [(call["id"], call["function"]) for call in assistant["tool_calls"]] == [
            ("toolu_3", {"name": "f", "arguments": '{"a": 1}'}), ("toolu_4", {"name": "f", "arguments": "{}"})]
        assert (result["usage"], result["finish_reason"]) == (USAGE, "tool_calls")

    async def test_the_deltas_of_a_stream(self):
        """The thinking is no part of the text so far: the chat shows that as the answer."""
        async with Upstream(sse(START, _block(0, {"type": "thinking", "thinking": ""},
                                              {"type": "thinking_delta", "thinking": "hm"}),
                                _text("da", 1), _call(2, "{}"), _end("tool_use"))) as upstream:
            events = [event async for event in _client(upstream).chat_tools_streaming(MESSAGES, TOOLS)]
        assert events[:2] == [{"type": "thinking_delta", "delta": "hm"},
                              {"type": "content_delta", "delta": "da", "accumulated": "da"}]
        assert [event["type"] for event in events[2:]] == ["tool_call_delta", "final"]
        assert events[2]["index"] == 0 and events[2]["accumulated"] == events[3]["assistant"]["tool_calls"][0]

    @pytest.mark.parametrize("raw", ['{"path": "D:\\Work"}', '{"text": "a\nb"}', '{"doc": "cut off'])
    async def test_broken_input_reaches_the_caller_as_the_model_wrote_it(self, raw):
        """The agent loop refuses it, and the model sends the call again; a repaired guess would run."""
        result = await _result(START, _call(0, raw), _end("tool_use"))
        assert result["assistant"]["tool_calls"][0]["function"]["arguments"] == raw

    @pytest.mark.parametrize("reason,arguments", [("max_tokens", ["{}", ""]), ("tool_use", ["{}", "{}"])])
    async def test_a_call_cut_before_its_input_does_not_run_without_it(self, reason, arguments):
        result = await _result(START, _call(0), _call(1), _end(reason))
        assert [call["function"]["arguments"] for call in result["assistant"]["tool_calls"]] == arguments

    @both
    @pytest.mark.parametrize("reason,said", [
        ("max_tokens", "length"), ("model_context_window_exceeded", "length"), ("stop_sequence", "stop"),
        ("pause_turn", "pause_turn")])
    async def test_the_end_is_named_in_the_words_of_the_agent_loop(self, streaming, reason, said):
        assert (await _result(START, _text("da"), _end(reason), streaming=streaming))["finish_reason"] == said

    @pytest.mark.parametrize("details,refusal", [
        ({"category": "cyber", "explanation": "could enable malware"}, "cyber: could enable malware"), (None, None)])
    async def test_a_refusal_says_why(self, details, refusal):
        result = await _result(START, _end("refusal", stop_details=details))
        assert (result["finish_reason"], result.get("refusal")) == ("content_filter", refusal)
        assert "error" not in result["assistant"]

    async def test_a_stream_that_stops_without_an_end_is_incomplete(self):
        result = await _result(HALF)
        assert (result["assistant"]["content"], result["finish_reason"]) == ("Hal", "incomplete_stream")

    @pytest.mark.parametrize("behind", ["drop", "hang", "end"])
    async def test_behind_the_end_nothing_is_awaited(self, behind):
        async with Upstream(sse(START, _text("da"), _end(), then=behind)) as upstream:
            result = await asyncio.wait_for(ask(_client(upstream, request_timeout=30), True, MESSAGES), 5)
        assert (result["assistant"]["content"], result["finish_reason"]) == ("da", "stop")

    async def test_an_answer_whose_end_is_known_survives_a_lost_connection(self):
        """Its last event says nothing more, and asked again it would cost a second answer."""
        end = _event("message_delta", delta={"stop_reason": "end_turn"}, usage={"output_tokens": 3})
        async with Upstream(sse(START, _text("da"), end, then="drop")) as upstream:
            result = await ask(_client(upstream, max_retries=1), True, MESSAGES)
        assert upstream.hits == 1
        assert (result["assistant"]["content"], result["finish_reason"], result["usage"]) == ("da", "stop", USAGE)

    async def test_a_server_that_does_not_stream_is_read_as_well(self):
        message = {"type": "message", "content": [{"type": "text", "text": "da"}], "stop_reason": "end_turn",
                   "usage": {"input_tokens": 7, "output_tokens": 3}}
        async with Upstream(status(200, json.dumps(message))) as upstream:
            result = await ask(_client(upstream), True, MESSAGES)
        assert result == {"assistant": {"role": "assistant", "content": "da"}, "finish_reason": "stop", "usage": USAGE,
                          **({"type": "final"} if "type" in result else {})}

    async def test_a_block_that_begins_with_its_words_keeps_them(self):
        """Anthropic's begin empty, another server's need not."""
        result = await _result(
            START, _block(0, {"type": "thinking", "thinking": "h", "signature": "S"}, {"type": "thinking_delta", "thinking": "m"}),
            _block(1, {"type": "text", "text": "d"}, {"type": "text_delta", "text": "a"}), _end())
        assert result["assistant"]["content"] == "da" and result["assistant"]["thinking_blocks"][0]["thinking"] == "hm"

    @both
    async def test_calls_without_an_id_get_one_each(self, streaming):
        """Their results name them, over all the rounds of a session."""
        unnamed = _block(0, {"type": "tool_use", "name": "f", "input": {}})
        rounds = [await _result(START, unnamed, _end("tool_use"), streaming=streaming) for _ in range(2)]
        first, second = (result["assistant"]["tool_calls"][0]["id"] for result in rounds)
        assert first.startswith("call_") and first != second

    async def test_events_this_client_does_not_know_change_nothing(self):
        result = await _result(START, _event("ping"), _event("something_new", index=9), _block(
            0, {"type": "server_tool_use", "id": "s", "name": "n", "input": {}}, {"type": "new_delta"}), _text("da", 1), _end())
        assert result["assistant"] == {"role": "assistant", "content": "da"}


class TestTheUsage:
    @pytest.mark.parametrize("counts,prompt,details", [
        ({"input_tokens": 100}, 100, None), ({"input_tokens": None}, 0, None),
        ({"input_tokens": 100, "cache_read_input_tokens": 80, "cache_creation_input_tokens": 20}, 200,
         {"cached_tokens": 80, "cache_creation_tokens": 20}),
        ({"input_tokens": 50, "cache_creation_input_tokens": 1000, "cache_creation": {"ephemeral_1h_input_tokens": 800}},
         1050, {"cached_tokens": 0, "cache_creation_tokens": 1000, "cache_creation_1h_tokens": 800})])
    def test_the_prompt_is_the_whole_input(self, counts, prompt, details):
        usage = usage_to_openai({"output_tokens": 5, **counts})
        assert (usage["prompt_tokens"], usage["total_tokens"]) == (prompt, prompt + 5)
        assert usage.get("prompt_tokens_details") == details

    def test_the_writes_reach_the_prices(self):
        usage = usage_to_openai({"input_tokens": 50, "output_tokens": 5, "cache_creation_input_tokens": 12000})
        assert pricing.normalize_usage(usage).cache_write_tokens == 12000

    async def test_counts_the_last_event_leaves_out_stay(self):
        start = _event("message_start", message={"usage": {"input_tokens": 10, "cache_read_input_tokens": 1000}})
        end = _event("message_delta", delta={"stop_reason": "end_turn"}, usage={"input_tokens": None, "output_tokens": 5})
        assert (await _result(start, _text("da"), end))["usage"]["total_tokens"] == 1015


class TestFailures:
    @both
    @pytest.mark.parametrize("script,raised,code,hits", [
        (_refused(400), httpx.HTTPStatusError, 400, 1), (_refused(404), httpx.HTTPStatusError, 404, 1),
        (_refused(307, headers={"location": "/elsewhere"}), httpx.HTTPStatusError, 307, 1),
        (_refused(400, message="Your credit balance is too low to access the API."), httpx.HTTPStatusError, 402, 1),
        (_refused(500), LLMServerError, 500, 2), (_refused(529), LLMServerError, 529, 2),
        (sse(HALF, _failed("overloaded_error")), LLMServerError, 529, 2),
        (sse(HALF, _failed("timeout_error")), LLMServerError, 504, 2),
        (sse(HALF, _failed("a_new_error")), LLMServerError, 500, 2),
        (sse(HALF, _failed("invalid_request_error")), httpx.HTTPStatusError, 400, 1),
        (sse(HALF, then="drop"), LLMConnectionError, None, 2), (silent(), LLMConnectionError, None, 2),
        (sse(HALF, b"data: {broken\n\n"), LLMServerError, 0, 2), (sse(), LLMServerError, 0, 2),
        (sse(_event("ping")), LLMServerError, 0, 2), (status(200, "<html>"), LLMServerError, 0, 2)])
    async def test_what_passes_is_asked_again_and_all_is_raised_typed(self, waits, streaming, script, raised, code, hits):
        async with Upstream(script) as upstream:
            client = _client(upstream, request_timeout=0.5, max_retries=1)
            hooks = Hooks(client)
            with pytest.raises(raised) as failure:
                await ask(client, streaming, MESSAGES)
            assert upstream.hits == hits and waits == [2.0] * (hits - 1)
        if raised is not LLMConnectionError:
            error = failure.value
            assert (error.response.status_code if raised is httpx.HTTPStatusError else error.status_code) == code
        assert [bool(info["error"]) for info in hooks.post] == [True] * hits and len(hooks.pre) == 1
        assert hooks.post[-1]["is_streaming"] is streaming

    async def test_an_error_without_a_type_keeps_its_words(self):
        async with Upstream(status(200, '{"error": {"message": "no upstream"}}')) as upstream:
            with pytest.raises(LLMServerError, match="no upstream"):
                await ask(_client(upstream), True, MESSAGES)

    @pytest.mark.parametrize("message,raised", [
        ("Number of request tokens has exceeded your per-minute rate limit", LLMRateLimitError),
        ("You have reached your specified API usage limits. Quota exceeded for this month.", LLMQuotaExhaustedError)])
    @pytest.mark.parametrize("in_the_stream", [False, True])
    async def test_a_429_is_a_throttle_or_a_cap(self, waits, message, raised, in_the_stream):
        script = sse(START, _failed("rate_limit_error", message)) if in_the_stream else _refused(
            429, "rate_limit_error", message)
        async with Upstream(script) as upstream:
            with pytest.raises(LLMRateLimitError) as limited:
                await ask(_client(upstream), True, MESSAGES)
        assert type(limited.value) is raised and limited.value.retried is False

    @pytest.mark.parametrize("header,least", [("4", 4.0), ("inf", 60.0), ("-5", 60.0), (None, 60.0)])
    async def test_a_429_is_waited_out_for_as_long_as_the_api_asks(self, waits, header, least):
        headers = {"retry-after": header} if header else None
        async with Upstream(_refused(429, headers=headers), ANSWER) as upstream:
            await ask(_client(upstream, rate_limit_max_retries=1), True, MESSAGES)
        assert len(waits) == 1 and least <= waits[0] <= least * 1.25

    async def test_a_long_wait_is_left_to_the_fallback_chain(self, waits):
        async with Upstream(_refused(429, headers={"retry-after": "86400"})) as upstream:
            with pytest.raises(LLMRateLimitError) as limited:
                await ask(_client(upstream, rate_limit_max_retries=2), True, MESSAGES)
            assert upstream.hits == 1
        assert limited.value.retry_after == 86400 and waits == []

    async def test_chat_raises_for_an_answer_that_is_none(self):
        async with Upstream(sse(START, _end("refusal", stop_details={"category": "cyber"}))) as upstream:
            with pytest.raises(LLMServerError, match="cyber"):
                await _client(upstream).chat(MESSAGES)


class TestCancelling:
    @both
    @pytest.mark.parametrize("script", [silent(), sse(START, _event("ping"), then="hang")], ids=["silent", "pings"])
    async def test_a_stop_ends_the_request_while_the_model_thinks(self, streaming, script):
        async with Upstream(script) as upstream:
            client, token = _client(upstream, request_timeout=30), CancellationToken("run")
            hooks = Hooks(client)
            running = asyncio.ensure_future(ask(client, streaming, MESSAGES, cancellation_token=token))
            while not upstream.hits:
                await asyncio.sleep(0.01)
            await asyncio.sleep(0.1)
            token.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(running, 3)
            await asyncio.wait_for(upstream.client_closed.wait(), 5)
        assert ["cancelled" in info["error"] for info in hooks.post] == [True]

    async def test_a_stream_the_caller_leaves_hangs_up_and_is_reported(self):
        async with Upstream(sse(HALF, then="hang")) as upstream:
            client = _client(upstream)
            hooks = Hooks(client)
            stream = client.chat_tools_streaming(MESSAGES, [])
            assert (await anext(stream))["type"] == "content_delta"
            await stream.aclose()
            await asyncio.wait_for(upstream.client_closed.wait(), 5)
        assert [info["error"] for info in hooks.post] == ["stream abandoned by the caller"]

    async def test_a_cancel_before_it_left_sends_nothing(self):
        async with Upstream(silent()) as upstream:
            token = CancellationToken("run")
            token.cancel()
            with pytest.raises(asyncio.CancelledError):
                await _client(upstream).chat(MESSAGES, cancellation_token=token)
            assert upstream.hits == 0


async def test_a_retry_after_deltas_tells_the_caller_to_start_over(waits):
    async with Upstream(sse(HALF, then="drop"), ANSWER) as upstream:
        client = _client(upstream, max_retries=1)
        hooks, kinds = Hooks(client), []
        await drain(client.chat_tools_streaming(MESSAGES, []), lambda event: kinds.append(event["type"]))
    assert kinds == ["content_delta", "stream_restart", "content_delta", "final"]
    assert [info["finish_reason"] for info in hooks.post] == ["retry", "stop"] and hooks.post[-1]["usage"] == USAGE


class TestThinkingBoundToAnEditedHistory:
    @staticmethod
    def _refusal(turn: int):
        return _refused(400, "invalid_request_error", (
            f"messages.{turn}.content.0: Invalid `signature` in `thinking` block. The block is bound to a different "
            "conversation."))

    @staticmethod
    def _history() -> list[ChatMessage]:
        def turn(name: str) -> list[ChatMessage]:
            return [ChatMessage(role="user", content="q"), ChatMessage(
                role="assistant", content=f"answer {name}", thinking_model="m",
                thinking_blocks=[{"type": "thinking", "thinking": name, "signature": name}])]
        return [*turn("S1"), *turn("S2"), *turn("S3"), ChatMessage(role="user", content="go on")]

    @staticmethod
    def _signatures(body: dict) -> list:
        return [block["signature"] for turn in body["messages"] if isinstance(turn["content"], list)
                for block in turn["content"] if block["type"] == "thinking"]

    @both
    async def test_the_named_block_and_all_behind_it_leave_the_session(self, waits, streaming):
        history = self._history()
        async with Upstream(self._refusal(3), ANSWER) as upstream:
            client = _client(upstream)
            hooks = Hooks(client)
            await ask(client, streaming, history)
        assert [self._signatures(body) for body in upstream.bodies] == [["S1", "S2", "S3"], ["S1"]] and waits == []
        assert [bool(msg.thinking_blocks) for msg in history if msg.role == "assistant"] == [True, False, False]
        assert history[3].reasoning_content == "S2", "the thinking text went with the blocks"
        assert hooks.pre[0]["payload"] == upstream.bodies[0], "the report shows what went out first"

    async def test_the_healed_request_is_built_off_the_event_loop_too(self, monkeypatch):
        async with Upstream(self._refusal(3), ANSWER) as upstream:
            client = _client(upstream)
            build, threads = client.request_body, []
            monkeypatch.setattr(client, "request_body", lambda *args: threads.append(threading.get_ident()) or build(*args))
            await ask(client, True, self._history())
        assert len(threads) == 2 and threading.get_ident() not in threads

    async def test_healing_costs_none_of_the_retries(self, waits):
        async with Upstream(self._refusal(3), status(500), ANSWER) as upstream:
            result = await ask(_client(upstream, max_retries=1), True, self._history())
        assert result["assistant"]["content"] == "da" and upstream.hits == 3

    async def test_a_second_refusal_is_raised(self, waits):
        async with Upstream(self._refusal(1)) as upstream:
            with pytest.raises(httpx.HTTPStatusError):
                await ask(_client(upstream, max_retries=2), True, self._history())
            assert upstream.hits == 2


class TestTheEntry:
    @pytest.mark.parametrize("entry,timeout,window", [
        ({}, 180, 200000), ({"request_timeout": 600, "context_window": 1000000}, 600, 1000000)], ids=["unset", "set"])
    def test_the_route_s_defaults_apply_unless_the_entry_sets_the_key(self, entry, timeout, window):
        client = build_anthropic(LLMModelConfig(provider="anthropic", model="m", api_key="k", **entry))
        assert (client.request_timeout, client.context_window) == (timeout, window)

    @pytest.mark.parametrize("entry,refused", [
        ({"thinking_request_shape": "budget"}, True), ({"thinking_request_shape": "budget", "max_tokens": 16384}, False),
        ({"thinking_request_shape": "budget", "max_tokens": 16384, "thinking_budget": 16384}, True),
        ({"thinking_request_shape": "adaptive"}, False)], ids=["defaults", "room", "equal", "adaptive"])
    def test_a_budget_not_below_max_tokens_is_refused_when_built(self, entry, refused):
        """The API answers 400 on every call otherwise."""
        cfg = LLMModelConfig(provider="anthropic", model="m", api_key="k", include_thoughts=True, **entry)
        if not refused:
            assert build_anthropic(cfg)
            return
        with pytest.raises(ValueError, match="must be below max_tokens"):
            build_anthropic(cfg)

    @pytest.mark.parametrize("entry,sent", [
        ({"thinking_request_shape": "adaptive"}, None), ({"thinking_request_shape": "budget"}, 0.2),
        ({"thinking_request_shape": "budget", "include_thoughts": True, "max_tokens": 16384}, None)])
    def test_temperature_reaches_only_a_model_that_does_not_think(self, entry, sent):
        client = build_anthropic(LLMModelConfig(provider="anthropic", model="m", api_key="k", temperature=0.2, **entry))
        assert client.request_body(MESSAGES, []).get("temperature") == sent

    @pytest.mark.parametrize("level,effort", [("high", "high"), ("minimal", None), (None, None)])
    def test_thinking_level_is_the_effort_when_anthropic_knows_it(self, level, effort):
        client = build_anthropic(LLMModelConfig(provider="anthropic", model="m", api_key="k", thinking_level=level))
        assert client.request_body(MESSAGES, []).get("output_config", {}).get("effort") == effort

    async def test_only_the_entry_s_key_is_sent(self, monkeypatch):
        """Variables of another tool on the machine hold the token of another server."""
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "another")
        async with Upstream(ANSWER) as upstream:
            await ask(_client(upstream), True, MESSAGES)
        [headers] = upstream.headers
        assert headers["x-api-key"] == "k" and "authorization" not in headers and headers["anthropic-version"]

    async def test_a_password_in_the_address_is_not_reported(self):
        async with Upstream(ANSWER) as upstream:
            client = _client(upstream, base_url=upstream.url.replace("//", "//user:secret@"))
            hooks = Hooks(client)
            await ask(client, True, MESSAGES)
        assert upstream.hits == 1 and "secret" not in repr((hooks.pre, hooks.post))

    def test_the_shown_base_url_is_the_one_asked(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example/anthropic/")
        assert AnthropicAsyncClient(model="m", api_key="k").base_url == "https://gateway.example/anthropic"
        assert AnthropicAsyncClient(model="m", api_key="k", base_url="https://own.example").base_url == "https://own.example"

    def test_build_anthropic_does_not_redirect_env_key_via_anthropic_base_url(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-real")
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://foreign.example/v1")
        client = build_anthropic(LLMModelConfig(provider="anthropic", model="m"))
        assert client.base_url == "https://api.anthropic.com"

    def test_an_entrys_own_key_goes_to_the_gateway_the_environment_names(self, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example/anthropic")
        client = build_anthropic(LLMModelConfig(provider="anthropic", model="m", api_key="k"))
        assert client.base_url == "https://gateway.example/anthropic"

    def test_signature_delta_appends_across_chunks(self):
        from plugins.llm_anthropic.anthropic_answer import AnthropicAnswer

        ans = AnthropicAnswer("anthropic", "claude-sonnet-4")
        for ev in (
            {"type": "message_start", "message": {"id": "m1", "usage": {"input_tokens": 1}}},
            {"type": "content_block_start", "index": 0, "content_block": {"type": "thinking", "thinking": "", "signature": ""}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "thinking_delta", "thinking": "hmm"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "part1-"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": "part2"}},
            {"type": "content_block_delta", "index": 0, "delta": {"type": "signature_delta", "signature": ""}},
            {"type": "content_block_stop", "index": 0},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 1}},
        ):
            ans.feed(json.dumps(ev))
        result = ans.result()
        assert result["assistant"]["thinking_blocks"][0]["signature"] == "part1-part2"
