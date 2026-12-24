"""The chat client from the call to the wire: what it asks again, what a refusal changes, what its caller gets.

How an answer is read and which failure passes is tested in ``llm_common``; here it is this client's use of it.
"""
from __future__ import annotations

import asyncio
import copy
import json
import socket

import httpx
import pytest

from agent_system.config.models.llm import ModelCapabilitiesConfig
from agent_system.core.cancellation import CancellationToken
from agent_system.llm.models import (
    ChatMessage,
    LLMConnectionError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
)
from plugins.llm_common import transport
from plugins.llm_common.tests.llm_upstream import Hooks, Upstream, ask, silent, sse, status
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient, HTTPXTimeoutConfig
from plugins.llm_openai_compat.tests.compat_wire import OPENROUTER, chat_answer, chat_events, refused

MESSAGES = [ChatMessage(role="user", content="hi")]
SIGNED = {"type": "reasoning.encrypted", "data": "SIG", "format": "google-gemini-v1", "index": 0}

both = pytest.mark.parametrize("streaming", [False, True], ids=["whole", "streamed"])


def _client(**fields) -> HTTPXOpenAIClient:
    return HTTPXOpenAIClient(**{"model": "vendor/model", "api_key": "k", "base_url": OPENROUTER, "max_retries": 2,
                                "retry_backoff": 1.0, "capabilities": ModelCapabilitiesConfig(streaming=False),
                                **fields})


def _ok(streaming: bool, content: str = "ok"):
    return chat_events(content) if streaming else chat_answer(content)


class TestTheRequest:
    @both
    async def test_it_goes_out_once_and_the_answer_comes_back(self, wire, streaming):
        wire.answers = [_ok(streaming)]
        client = _client(base_url="https://llm.example/v1/")
        hooks = Hooks(client)

        result = await ask(client, streaming, MESSAGES)

        assert (result["assistant"]["content"], result["finish_reason"]) == ("ok", "stop")
        [request] = wire.requests
        assert str(request.url) == "https://llm.example/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer k"
        assert wire.sent["stream"] is streaming and ("stream_options" in wire.sent) is streaming
        assert [report["url"] for report in (*hooks.pre, *hooks.post)] == [str(request.url)] * 2
        assert hooks.pre[0]["payload"] == wire.sent
        assert [(post["finish_reason"], post.get("error")) for post in hooks.post] == [("stop", None)]

    @pytest.mark.parametrize("allowed", [True, False])
    async def test_a_call_without_a_stream_is_streamed_where_the_entry_allows_it(self, wire, allowed):
        wire.answers = [_ok(allowed)]
        result = await _client(capabilities=ModelCapabilitiesConfig(streaming=allowed)).chat_tools(MESSAGES, [])
        assert wire.sent["stream"] is allowed
        assert "type" not in result and result["assistant"]["content"] == "ok"

    async def test_the_configured_timeouts_reach_the_request(self, wire):
        wire.answers = [_ok(False)]
        await _client(timeout_config=HTTPXTimeoutConfig(connect=1, read=2, write=3, pool=4)).chat(MESSAGES)
        assert wire.requests[0].extensions["timeout"] == {"connect": 1, "read": 2, "write": 3, "pool": 4}

    @pytest.mark.parametrize("answer", [
        chat_answer(None, "content_filter"), chat_answer("", "length"),
        {"error": {"code": 401, "message": "no such key"}}], ids=["filter", "budget spent", "error"])
    async def test_a_chat_that_brought_no_text_raises(self, wire, answer):
        """An empty text would pass as the answer: a summary of nothing replaces the messages it stands for."""
        wire.answers = [answer]
        with pytest.raises(LLMServerError):
            await _client().chat(MESSAGES)

    async def test_an_answer_of_the_model_carries_its_backend(self, wire):
        wire.answers = [{**chat_answer(), "provider": "Alpha Cloud"}]
        client = _client()
        hooks = Hooks(client)
        result = await client.chat_tools(MESSAGES, [])
        assert result["assistant"]["served_by"] == "Alpha Cloud"
        assert hooks.post[0]["routing"] == {"selected": "Alpha Cloud"}
        assert hooks.post[0]["response_data"]["provider"] == "Alpha Cloud"

    async def test_an_error_in_its_place_pins_the_run_to_none(self, wire):
        wire.answers = [{"error": {"code": 401, "message": "no such key"}, "provider": "Alpha Cloud"}]
        client = _client()
        hooks = Hooks(client)
        assistant = (await client.chat_tools(MESSAGES, []))["assistant"]
        assert assistant["error"] and "served_by" not in assistant
        assert hooks.post[0]["routing"] == {"selected": "Alpha Cloud"}


class TestTheAppNamesItself:
    def test_openrouter_gets_the_app_and_the_question_for_the_backend(self):
        headers = _client()._headers
        assert headers["X-Title"] == "ScarabHive" and headers["HTTP-Referer"]
        assert headers["X-OpenRouter-Metadata"] == "enabled"

    @pytest.mark.parametrize("name,title", [("coding_agent", "coding_agent"), ("Prüfer 1", "Pr?fer 1")])
    async def test_each_agent_has_a_referer_of_its_own(self, wire, name, title):
        wire.answers = [_ok(False)]
        client = _client()
        client.set_app_title(name)
        await client.chat(MESSAGES)
        sent = wire.requests[0].headers
        assert sent["x-title"] == title
        assert sent["http-referer"].rsplit("/", 1)[1] == name.replace("ü", "%C3%BC").replace(" ", "%20")

    async def test_another_host_learns_nothing_of_it(self, wire):
        wire.answers = [_ok(False)]
        client = _client(base_url="https://llm.example/v1")
        client.set_app_title("coding_agent")
        await client.chat(MESSAGES)
        assert not {"x-title", "http-referer", "x-openrouter-metadata"} & set(wire.requests[0].headers)


class TestFailures:
    @both
    async def test_an_outage_is_waited_out(self, wire, streaming):
        wire.answers = [refused(503), httpx.RemoteProtocolError("dropped"), _ok(streaming)]
        client = _client()
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)
        assert result["assistant"]["content"] == "ok"
        assert wire.slept == [1.0, 2.0]
        assert len(hooks.pre) == 1 and [post["finish_reason"] for post in hooks.post] == ["retry", "retry", "stop"]

    @both
    @pytest.mark.parametrize("failure,raised", [
        (refused(503, "busy"), LLMServerError), (httpx.ReadTimeout("slow"), LLMConnectionError),
        ({"error": {"code": 502, "message": "upstream"}}, LLMServerError)], ids=["status", "timeout", "in a 200"])
    async def test_the_last_attempt_raises_what_the_fallback_chain_reads(self, wire, streaming, failure, raised):
        wire.answers = [failure]
        with pytest.raises(raised):
            await ask(_client(), streaming, MESSAGES)
        assert len(wire.bodies) == 3

    @both
    async def test_a_refusal_is_not_repeated_and_quotes_its_body(self, wire, streaming):
        wire.answers = [refused(400, "tools[0].name is too long")]
        with pytest.raises(httpx.HTTPStatusError, match="too long") as refusal:
            await ask(_client(), streaming, MESSAGES)
        assert refusal.value.response.status_code == 400 and len(wire.bodies) == 1

    async def test_a_page_of_a_proxy_is_quoted_in_part(self, wire):
        wire.answers = [httpx.Response(403, text="<html>" + "x" * 100_000)]
        with pytest.raises(httpx.HTTPStatusError) as refusal:
            await _client().chat(MESSAGES)
        assert len(str(refusal.value)) < 10_000

    async def test_a_redirect_is_no_answer(self, wire):
        wire.answers = [httpx.Response(307, headers={"location": "https://login.example"})]
        with pytest.raises(httpx.HTTPStatusError):
            await _client().chat(MESSAGES)

    @both
    async def test_a_finished_error_answer_is_handed_on_as_one(self, wire, streaming):
        """What no attempt changes is the agent loop's to decide on."""
        wire.answers = [{"error": {"code": 402, "message": "Insufficient credits"},
                         "usage": {"prompt_tokens": 3, "completion_tokens": 0, "total_tokens": 3}}]
        client = _client()
        hooks = Hooks(client)
        result = await ask(client, streaming, MESSAGES)
        assert "Insufficient credits" in result["assistant"]["error"]["message"]
        assert result["usage"]["total_tokens"] == 3
        assert "Insufficient credits" in hooks.post[0]["error"] and len(wire.bodies) == 1


class TestRateLimits:
    @both
    async def test_the_entrys_wait_and_its_own_number_of_retries(self, wire, streaming):
        wire.answers = [refused(429, "slow down")]
        with pytest.raises(LLMRateLimitError) as limited:
            await ask(_client(rate_limit_backoff=60.0, rate_limit_max_retries=1, max_retries=5), streaming, MESSAGES)
        assert wire.slept == [60.0] and limited.value.retried

    @pytest.mark.parametrize("asked,waits", [("2", [2.0]), ("0", [1.0]), ("3600", [])])
    async def test_what_the_server_asks_for_decides(self, wire, asked, waits):
        wire.answers = [refused(429, "slow down", retry_after=asked), chat_answer()]
        client = _client()
        if waits:
            assert await client.chat(MESSAGES) == "ok"
        else:  # a run parked for an hour, while another model could answer
            with pytest.raises(LLMRateLimitError) as limited:
                await client.chat(MESSAGES)
            assert limited.value.retry_after == 3600.0
        assert wire.slept == waits

    async def test_a_spent_quota_is_not_waited_for(self, wire):
        wire.answers = [refused(429, "You exceeded your current quota, please check your plan and billing details")]
        with pytest.raises(LLMQuotaExhaustedError):
            await _client().chat(MESSAGES)
        assert wire.slept == []

    @both
    @pytest.mark.parametrize("in_a_200", [False, True])
    async def test_the_service_tier_goes_first_then_the_pin(self, wire, streaming, in_a_200):
        """Each is another queue, so neither attempt waits or costs a retry."""
        limited = {"error": {"code": 429, "message": "slow down"}} if in_a_200 else refused(429, "slow down")
        wire.answers = [limited, limited, _ok(streaming)]
        run = [*MESSAGES, ChatMessage(role="assistant", content="a", served_by="Alpha Cloud"), *MESSAGES]
        result = await ask(_client(service_tier="flex", max_retries=0, rate_limit_max_retries=0), streaming, run)
        assert result["assistant"]["content"] == "ok"
        assert [body.get("service_tier") for body in wire.bodies] == ["flex", None, None]
        assert [body.get("provider", {}).get("order") for body in wire.bodies] == [["alpha"], ["alpha"], None]
        assert wire.slept == []


NAMED = "The encrypted content for item rs_bbb could not be verified."
UNNAMED = ("messages.3.content.0: Invalid `signature` in `thinking` block. The block is bound to a different "
           "conversation.")


def _chain() -> list[dict]:
    """Three turns, each with an encrypted item of its own."""
    def turn(name: str) -> list[dict]:
        return [{"role": "assistant", "content": "", "tool_calls": [
                    {"id": f"c_{name}", "type": "function", "function": {"name": "f", "arguments": "{}"}}],
                 "reasoning_details": [{"type": "reasoning.summary", "summary": "s", "format": "openai-responses-v1"},
                                       {"type": "reasoning.encrypted", "id": f"rs_{name}", "data": name,
                                        "format": "openai-responses-v1"}]},
                {"role": "tool", "tool_call_id": f"c_{name}", "content": "r"}]
    return [{"role": "user", "content": "hi"}, *turn("aaa"), *turn("bbb"), *turn("ccc")]


def _items(rows: list) -> list:
    return [block["id"][3:] for row in rows for block in row.get("reasoning_details") or () if "id" in block]


class TestRefusedReasoning:
    """The request goes out again without it, and the session loses it, too: the next step would send it again."""

    @both
    @pytest.mark.parametrize("wrapped", [
        lambda said: refused(400, said),
        lambda said: refused(400, {"error": {"code": 400, "message": "Provider returned error", "metadata": {"raw": said}}}),
        lambda said: {"error": {"code": 400, "message": "Provider returned error", "metadata": {"raw": said}}},
        lambda said: {"error": {"code": 502, "message": "Provider returned error", "metadata": {"raw": said}}},
        lambda said: refused(404, said)], ids=["400", "400 of the upstream", "in a 200", "in a 200 as a 5xx", "404"])
    async def test_first_the_named_item_then_all(self, wire, streaming, wrapped):
        session = _chain()
        wire.answers = [wrapped(NAMED), wrapped(NAMED), _ok(streaming)]
        client = _client(reasoning_details_mode="keep_all", max_retries=0, service_tier="flex")
        hooks = Hooks(client)
        result = await ask(client, streaming, session)
        assert result["assistant"]["content"] == "ok"
        assert hooks.pre[0]["payload"] == wire.bodies[0], "the report shows what went out first"
        assert [_items(body["messages"]) for body in wire.bodies] == [["aaa", "bbb", "ccc"], ["aaa", "ccc"], []]
        assert _items(session) == [] and wire.slept == []
        assert all(row["tool_calls"] for row in session if row["role"] == "assistant")

    async def test_one_healed_item_leaves_the_rest_of_the_session(self, wire):
        session = _chain()
        wire.answers = [refused(400, NAMED), chat_answer()]
        await _client(reasoning_details_mode="keep_all").chat(session)
        assert _items(session) == ["aaa", "ccc"]

    @pytest.mark.parametrize("said", [UNNAMED, NAMED.replace("bbb", "zzz")], ids=["no item named", "an unknown one"])
    async def test_without_an_item_to_take_out_all_go(self, wire, said):
        session = _chain()
        wire.answers = [refused(400, said), chat_answer()]
        await _client(reasoning_details_mode="keep_all").chat(session)
        assert [_items(body["messages"]) for body in wire.bodies] == [["aaa", "bbb", "ccc"], []]
        assert _items(session) == []

    @both
    async def test_what_the_model_wrote_refuses_nothing(self, wire, streaming):
        session = _chain()
        cut = httpx.Response(200, content=b'data: {"choices": [{"delta": {"content": "' + NAMED.encode() + b'\n\n')
        wire.answers = [cut, _ok(streaming)]
        await ask(_client(reasoning_details_mode="keep_all"), streaming, session)
        assert [_items(body["messages"]) for body in wire.bodies] == [["aaa", "bbb", "ccc"]] * 2
        assert _items(session) == ["aaa", "bbb", "ccc"]

    async def test_it_costs_none_of_the_retries(self, wire):
        wire.answers = [refused(400, NAMED), refused(400, NAMED), refused(503), chat_answer()]
        assert await _client(reasoning_details_mode="keep_all", max_retries=1).chat(_chain()) == "ok"
        assert wire.slept == [1.0]

    async def test_a_refusal_that_stays_is_raised(self, wire):
        wire.answers = [refused(400, NAMED)]
        with pytest.raises(httpx.HTTPStatusError):
            await _client(reasoning_details_mode="keep_all").chat(_chain())
        assert len(wire.bodies) == 3

    async def test_with_nothing_left_out_the_same_request_is_not_repeated(self, wire):
        wire.answers = [refused(400, NAMED)]
        with pytest.raises(httpx.HTTPStatusError):
            await _client().chat(MESSAGES)
        assert len(wire.bodies) == 1

    async def test_the_signatures_of_the_calls_go_with_all_of_it(self, wire):
        session = [*MESSAGES, ChatMessage(role="assistant", content="", reasoning_model="vendor/model", tool_calls=[
            {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"},
             "extra_content": {"google": {"thought_signature": "U0lH"}}}]),
            ChatMessage(role="tool", tool_call_id="c1", content="r")]
        wire.answers = [refused(400, UNNAMED), chat_answer()]
        await _client().chat(session)
        assert ["extra_content" in body["messages"][1]["tool_calls"][0] for body in wire.bodies] == [True, False]


def _signed(*blocks: dict) -> list[dict]:
    return [{"role": "user", "content": "hi"},
            {"role": "assistant", "content": "a", "reasoning_details": list(blocks)},
            {"role": "user", "content": "go on"}]


class TestGooglesSignatures:
    """They verify only at the backend that signed them, and Google has a token that skips the check."""

    @both
    @pytest.mark.parametrize("refusal", [
        refused(400, "Provider returned error"), {"error": {"code": 400, "message": "Provider returned error"}}],
        ids=["400", "in a 200"])
    async def test_any_400_may_be_one(self, wire, streaming, refusal):
        text = {"type": "reasoning.text", "text": "thought", "format": "google-gemini-v1"}
        session = _signed(text, SIGNED, {**SIGNED, "format": None})
        before = copy.deepcopy(session)
        wire.answers = [refusal, _ok(streaming)]
        await ask(_client(max_retries=0), streaming, session)
        first, second = ([block.get("data") for block in body["messages"][1]["reasoning_details"]]
                         for body in wire.bodies)
        assert first == [None, "SIG", "SIG"]
        assert second == [None, *["skip_thought_signature_validator"] * 2]
        assert session == before, "the session keeps the signatures: another backend may take them"

    async def test_it_is_tried_once(self, wire):
        wire.answers = [refused(400, "Provider returned error")]
        with pytest.raises(httpx.HTTPStatusError):
            await _client().chat(_signed(SIGNED))
        assert len(wire.bodies) == 2

    async def test_the_blocks_of_others_stay(self, wire):
        """The same type carries Claude's redacted thinking and OpenAI's chain, which the token would damage."""
        blocks = [{**SIGNED, "format": "anthropic-claude-v1"}, {**SIGNED, "format": "openai-responses-v1"}]
        wire.answers = [refused(400, "Provider returned error")]
        with pytest.raises(httpx.HTTPStatusError):
            await _client().chat(_signed(*blocks))
        assert len(wire.bodies) == 1

    async def test_a_refusal_that_names_the_signature_needs_no_400(self, wire):
        wire.answers = [{"error": {"code": 502, "message": "Provider returned error",
                                   "metadata": {"raw": "Thought signature is not valid."}}}, chat_answer()]
        assert await _client(max_retries=0).chat(_signed(SIGNED)) == "ok"

    async def test_another_status_is_no_reason(self, wire):
        wire.answers = [refused(403, "Provider returned error")]
        with pytest.raises(httpx.HTTPStatusError):
            await _client().chat(_signed(SIGNED))
        assert len(wire.bodies) == 1


class TestGeminisCalls:
    LEAKED = "call:default_api:read_book{section:all}"

    @both
    async def test_a_call_that_leaked_into_the_text_is_asked_for_again(self, wire, streaming):
        wire.answers = [_ok(streaming, self.LEAKED), _ok(streaming)]
        client = _client(tool_schema_dialect="gemini_function_declarations")
        assert (await ask(client, streaming, MESSAGES))["assistant"]["content"] == "ok"

    async def test_one_that_leaks_every_time_is_no_answer(self, wire):
        wire.answers = [chat_answer(self.LEAKED)]
        with pytest.raises(LLMServerError, match="malformed"):
            await _client(tool_schema_dialect="gemini_function_declarations").chat(MESSAGES)

    @both
    @pytest.mark.parametrize("finish_reason", ["stop", None])
    async def test_a_call_its_decoder_dropped_is_asked_for_again(self, wire, streaming, finish_reason):
        lost = chat_answer("", finish_reason, native="MALFORMED_FUNCTION_CALL")
        [choice] = lost["choices"]
        wire.answers = [[{"choices": [{"delta": {}, **{key: choice[key] for key in ("finish_reason",
                         "native_finish_reason")}}]}, "[DONE]"] if streaming else lost, _ok(streaming)]
        assert (await ask(_client(), streaming, MESSAGES))["assistant"]["content"] == "ok"

    async def test_the_good_calls_beside_a_malformed_one_are_an_answer(self, wire):
        call = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
        wire.answers = [chat_answer("", native="MALFORMED_FUNCTION_CALL", tool_calls=[call])]
        assert (await _client().chat_tools(MESSAGES, []))["assistant"]["tool_calls"] == [call]
        assert len(wire.bodies) == 1

    @both
    async def test_what_an_upstream_said_reaches_the_report(self, wire, streaming):
        said = {"error": {"code": 400, "message": "Provider returned error", "metadata": {"raw": "too many tokens"}}}
        wire.answers = [[said] if streaming else said]
        client = _client()
        hooks = Hooks(client)
        error = (await ask(client, streaming, MESSAGES))["assistant"]["error"]
        assert error["message"] == "Provider returned error: too many tokens"
        assert (hooks.post[0]["error"], hooks.post[0]["response_data"]) == (error["message"], said)

    @pytest.mark.parametrize("dialect,text", [(None, LEAKED), ("gemini_function_declarations", f"It said {LEAKED}")],
                             ids=["another dialect", "quoted in a text"])
    async def test_a_text_about_it_is_an_answer(self, wire, dialect, text):
        wire.answers = [chat_answer(text)]
        assert await _client(tool_schema_dialect=dialect).chat(MESSAGES) == text


class TestTheConnection:
    """Against a real socket."""

    @both
    async def test_a_stop_ends_a_silent_server(self, streaming):
        token = CancellationToken("run")
        async with Upstream(silent()) as upstream:
            client = _client(base_url=upstream.url)
            client.set_llm_hooks(on_pre_request=lambda info: _later(token.cancel))
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(ask(client, streaming, MESSAGES, cancellation_token=token), 10)

    async def test_a_stream_of_keep_alives_ends_at_the_silence_limit(self):
        async with Upstream(sse(*[b": still here\n\n"] * 200, gap=0.02)) as upstream:
            with pytest.raises(LLMConnectionError):
                await ask(_client(base_url=upstream.url, max_retries=0, stream_silence_timeout=0.2), True, MESSAGES)

    async def test_a_caller_that_stops_reading_closes_the_connection(self):
        event = f"data: {json.dumps(chat_events()[0])}\n\n".encode()
        async with Upstream(sse(event, then="hang")) as upstream:
            stream = _client(base_url=upstream.url).chat_tools_streaming(MESSAGES, [])
            assert (await anext(stream))["type"] == "content_delta"
            await stream.aclose()
            await asyncio.wait_for(upstream.client_closed.wait(), 5)

    @both
    async def test_a_configured_proxy_is_used(self, monkeypatch, streaming):
        body = json.dumps(chat_answer())
        async with Upstream(status(200, body)) as proxy:
            monkeypatch.setenv("HTTP_PROXY", proxy.url)
            monkeypatch.setenv("NO_PROXY", "")
            await ask(_client(base_url="http://llm.example/v1"), streaming, MESSAGES)
        assert proxy.targets[0].startswith("POST http://llm.example/v1/chat/completions")

    @both
    async def test_a_proxy_no_connection_can_use_moves_on_to_the_next_profile(self, monkeypatch, streaming):
        monkeypatch.setattr(transport, "getproxies", lambda: {"all": "gopher://proxy.test:1"})
        monkeypatch.setenv("ALL_PROXY", "gopher://proxy.test:1")
        client = _client()
        hooks = Hooks(client)
        with pytest.raises(LLMServerError, match="proxy"):
            await ask(client, streaming, MESSAGES)
        assert len(hooks.pre) == len(hooks.post) == 1

    @pytest.mark.parametrize("proxies", [
        {}, {"no": "localhost"}, {"http": "http://proxy.test:1"},
        {"https": "http://proxy.test:1", "no": "llm.example"}])
    def test_without_a_proxy_tcp_keeps_a_silent_connection_alive(self, monkeypatch, proxies):
        built = []
        monkeypatch.setattr(transport, "getproxies", lambda: proxies)
        monkeypatch.setattr(transport, "proxy_bypass", lambda host: host == proxies.get("no"))
        monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **options: built.append(options))
        transport.http_client("https://llm.example/v1", httpx.Timeout(1), verify=False)
        [options] = built
        assert options["verify"] is False
        assert (socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1) in options["socket_options"]


async def _later(cancel) -> None:
    asyncio.get_running_loop().call_later(0.1, cancel)


class TestWhatIsConfiguredWrong:
    async def test_a_password_in_the_url_reaches_no_report(self, wire, caplog):
        wire.answers = [refused(503), refused(403)]
        client = _client(base_url="https://user:hunter2@llm.example/v1", plugins=[{"id": "web"}])
        hooks = Hooks(client)
        with pytest.raises(httpx.HTTPStatusError) as refusal:
            await client.chat(MESSAGES)
        assert len(hooks.post) == 2 and caplog.text
        assert "hunter2" not in f"{hooks.pre} {hooks.post} {caplog.text} {refusal.value}"

    def test_plugins_for_a_host_that_has_none_are_said(self, caplog):
        _client(base_url="https://llm.example/v1", plugins=[{"id": "web"}])
        assert "NOT sent" in caplog.text

    def test_an_api_it_does_not_speak_is_refused(self):
        with pytest.raises(NotImplementedError, match="realtime"):
            _client(capabilities=ModelCapabilitiesConfig(default_api_type="realtime"))
