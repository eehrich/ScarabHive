"""Message batches at Anthropic against a local server: what goes out for a job, and what comes back is read as."""
from __future__ import annotations

import json

import httpx
import pytest

from agent_system.config.models import LLMModelConfig
from agent_system.llm.batch.base import BatchNotFoundError
from agent_system.llm.batch.models import BatchJob, BatchRequest
from agent_system.llm.models import ChatMessage, LLMRateLimitError, LLMServerError
from plugins.llm_anthropic import anthropic_batch
from plugins.llm_anthropic.anthropic_batch import AnthropicBatchClient
from plugins.llm_anthropic.provider import build_anthropic, make_batch_backend
from plugins.llm_common import batch_http
from plugins.llm_common.tests.llm_upstream import Upstream, sse, status

HI = [{"role": "user", "content": "hi"}]
TOOL = {"type": "function", "function": {"name": "f", "description": "d",
                                         "parameters": {"type": "object", "properties": {}}}}
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="
CREATED = status(200, '{"id": "msgbatch_1", "processing_status": "in_progress"}')


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(batch_http, "_WAITS", (0, 0, 0))


def asked(custom_id="r1", messages=None, tools=None, entry=None, **limits) -> BatchRequest:
    """A request; *entry* holds settings of its model entry."""
    model_config = LLMModelConfig(provider="batch", model="claude-x", **entry) if entry is not None else None
    return BatchRequest(custom_id=custom_id, model="claude-x", messages=messages or HI, tools=tools,
                        model_config=model_config, **limits)


async def sent(*requests) -> list[dict]:
    """The ``params`` of a job of *requests*."""
    async with Upstream(CREATED) as upstream:
        client = AnthropicBatchClient("k", upstream.url)
        assert await client.submit_batch(BatchJob(model="claude-x", requests=list(requests)), None) == "msgbatch_1"
        await client.close()
    assert upstream.targets[0].startswith("POST /v1/messages/batches ")
    assert upstream.headers[0]["x-api-key"] == "k" and upstream.headers[0]["anthropic-version"]
    assert [row["custom_id"] for row in upstream.bodies[0]["requests"]] == [r.custom_id for r in requests]
    return [row["params"] for row in upstream.bodies[0]["requests"]]


async def read(**result) -> dict:
    """The result of the one request of a batch that ended with *result* for it."""
    line = json.dumps({"custom_id": "r1", "result": result}, ensure_ascii=False)
    async with Upstream(status(200, f"{line[:-9]}\n{line}\n")) as upstream:  # one line broke
        client = AnthropicBatchClient("k", upstream.url)
        [answer] = await client.get_batch_results(BatchJob(provider_job_id="msgbatch_1", requests=[asked()]))
        await client.close()
    assert upstream.targets[0].startswith("GET /v1/messages/batches/msgbatch_1/results ")
    assert answer["custom_id"] == "r1"
    return answer


def message(*content, stop_reason="end_turn", **more) -> dict:
    return {"type": "succeeded", "message": {"model": "claude-x-20260101", "content": list(content),
                                             "stop_reason": stop_reason, "usage": {"input_tokens": 7,
                                                                                   "output_tokens": 3}, **more}}


async def test_a_request_is_what_the_chat_client_sends():
    entry = {"max_tokens": 5000, "include_thoughts": True, "thinking_request_shape": "budget", "thinking_budget": 2000,
             "enable_prompt_caching": False, "capabilities": {"image_input": True}}
    history = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": [{"type": "text", "text": "look"},
                                     {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}]},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "A", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}]},
        {"role": "tool", "tool_call_id": "A", "name": "f", "content": "ok"},
        {"role": "developer", "content": "note", "injected_by": "a_plugin"}]
    async with Upstream(status(400, "seen enough")) as upstream:
        chat = build_anthropic(LLMModelConfig(provider="anthropic", model="claude-x", api_key="k",
                                              base_url=upstream.url, **entry))
        with pytest.raises(httpx.HTTPStatusError):
            await chat.chat_tools([ChatMessage.model_validate(message) for message in history], [TOOL])
    [batched] = await sent(asked(messages=history, tools=[TOOL], entry=entry))
    assert {**batched, "stream": True} == upstream.bodies[0]
    assert [part["type"] for part in batched["messages"][0]["content"]] == ["text", "image"]


async def test_the_entrys_settings_are_kept_but_for_the_cache_marks():
    [first, second, thinking] = await sent(
        asked("a", [{"role": "system", "content": "rules"}, *HI], [TOOL], {
            "temperature": 0.3, "max_tokens": 50, "thinking_request_shape": "budget", "enable_prompt_caching": True,
            "prompt_cache_mode": "multi_turn"}),
        asked("b", max_tokens=9, thinking_level="high"),
        asked("c", entry={"include_thoughts": True, "thinking_request_shape": "budget", "thinking_budget": 2000}))
    assert (first["model"], first["max_tokens"], first["temperature"]) == ("claude-x", 50, 0.3)
    assert "rules" in json.dumps(first["system"]) and first["tools"][0]["name"] == "f"
    assert first["messages"][0]["role"] == "user" and "hi" in json.dumps(first["messages"][0]["content"])
    assert "cache_control" not in json.dumps(first)
    assert second["max_tokens"] == 9 and second["output_config"] == {"effort": "high"}
    assert not {"system", "tools", "stream", "thinking"} & second.keys()
    assert thinking["thinking"] == {"type": "enabled", "budget_tokens": 2000}


async def test_thinking_is_kept_and_goes_back_in_its_place():
    thought = [{"type": "thinking", "thinking": "", "signature": "S1"},
               {"type": "tool_use", "id": "A", "name": "f", "input": {"x": 1}},
               {"type": "thinking", "thinking": "", "signature": "S2"}]
    turn = (await read(**message(*thought, stop_reason="tool_use")))["response"]["assistant"]
    assert turn["thinking_model"] == "claude-x"
    assert turn["tool_calls"] == [{"id": "A", "type": "function", "function": {"name": "f", "arguments": '{"x": 1}'}}]

    history = [*HI, turn, {"role": "tool", "tool_call_id": "A", "content": "ok"}]
    [again, orphaned] = await sent(asked("a", history),
                                   asked("b", [*HI, {**turn, "rd_orphaned": True}, history[-1]]))
    assert [(b["type"], b.get("signature") or b.get("id")) for b in again["messages"][1]["content"]] == [
        ("thinking", "S1"), ("tool_use", "A"), ("thinking", "S2")]
    assert [b["type"] for b in orphaned["messages"][1]["content"]] == ["tool_use"]


async def test_a_request_that_cannot_be_built_fails_alone():
    job = BatchJob(model="claude-x", requests=[asked("bad", [{"role": 5}]), asked("good")])
    async with Upstream(CREATED, status(200, json.dumps({"custom_id": "good", "result": message()}))) as upstream:
        client = AnthropicBatchClient("k", upstream.url)
        job.provider_job_id = await client.submit_batch(job, None)
        bad, good = await client.get_batch_results(job)
        await client.close()
    assert [row["custom_id"] for row in upstream.bodies[0]["requests"]] == ["good"]
    assert bad["custom_id"] == "bad" and "could not be built" in bad["error"]["message"]
    assert good["custom_id"] == "good" and good["error"] is None


@pytest.mark.parametrize("answer, raised, asked_times", [
    (sse(b"{", then="drop"), httpx.RemoteProtocolError, 1),
    (status(500, "oops"), LLMServerError, 1),
    (status(529, "overloaded"), LLMServerError, 4),
    (status(404, "no such model"), httpx.HTTPStatusError, 1),
    (status(429, "slow down", {"Retry-After": "7"}), LLMRateLimitError, 1),
], ids=["dropped", "500", "529", "404", "429"])
async def test_a_batch_is_created_again_only_when_there_cannot_be_one(answer, raised, asked_times):
    async with Upstream(answer) as upstream:
        client = AnthropicBatchClient("k", upstream.url)
        with pytest.raises(raised):
            await client.submit_batch(BatchJob(model="claude-x", requests=[asked()]), None)
        await client.close()
    assert upstream.hits == asked_times


@pytest.mark.parametrize("batch, expected", [
    ({"processing_status": "in_progress"}, "in_progress"), ({"processing_status": "canceling"}, "cancelling"),
    ({"processing_status": "ended", "request_counts": {"succeeded": 3}}, "completed"),
    ({"processing_status": "ended", "request_counts": {"succeeded": 1, "errored": 2}}, "completed"),
    ({"processing_status": "ended", "request_counts": {"errored": 2}}, "completed"),
    ({"processing_status": "ended", "request_counts": {"succeeded": 1, "expired": 2}}, "expired"),
    ({"processing_status": "ended", "request_counts": {"succeeded": 1, "canceled": 2}}, "cancelled"),
    ({"processing_status": "resting"}, "in_progress"), ({}, "in_progress"),
])
async def test_how_a_batch_ended_is_read_from_its_counts(batch, expected):
    async with Upstream(status(200, json.dumps(batch))) as upstream:
        client = AnthropicBatchClient("k", upstream.url)
        assert (await client.get_batch_status("msgbatch_1"))["status"] == expected
        await client.close()


@pytest.mark.parametrize("stop_reason, finish_reason", [("max_tokens", "length"), ("refusal", "content_filter")])
async def test_an_answer_says_how_it_ended(stop_reason, finish_reason):
    answer = await read(**message({"type": "text", "text": "Hel"}, {"type": "text", "text": "lo\u2028you"},
                                  stop_reason=stop_reason))
    assert answer["error"] is None and answer["response"]["finish_reason"] == finish_reason
    assert answer["response"]["assistant"] == {"role": "assistant", "content": "Hello\u2028you"}
    usage = answer["response"]["usage"]
    assert (usage["prompt_tokens"], usage["completion_tokens"]) == (7, 3)


async def test_a_refusal_hands_on_its_reason():
    answer = await read(**message(stop_reason="refusal", stop_details={
        "type": "refusal", "category": "cyber", "explanation": "Not this."}))
    assert "cyber" in answer["response"]["refusal"] and "Not this." in answer["response"]["refusal"]


@pytest.mark.parametrize("result, said", [
    ({"type": "errored", "error": {"type": "error", "error": {"type": "invalid_request_error", "message": "bad"}}}, "bad"),
    ({"type": "errored", "error": {"type": "api_error", "message": "worse"}}, "worse"),
    ({"type": "succeeded", "message": {"content": 5}}, "could not be read"),
    ({"type": "expired"}, "expired"), ({"type": "canceled"}, "canceled"),
])
async def test_a_request_without_an_answer_says_why(result, said):
    answer = await read(**result)
    assert answer["response"] is None and said in answer["error"]["message"]


async def test_a_cancel_is_sent_for_the_batch():
    async with Upstream(status(200, '{"processing_status": "canceling"}')) as upstream:
        client = AnthropicBatchClient("k", upstream.url)
        await client.cancel_batch("msgbatch_1")
        await client.close()
    assert upstream.targets[0].startswith("POST /v1/messages/batches/msgbatch_1/cancel ")


@pytest.mark.parametrize("code, raised", [(404, BatchNotFoundError), (500, LLMServerError)])
async def test_a_question_that_failed_is_no_answer(code, raised):
    async with Upstream(status(code, "no")) as upstream:
        client = AnthropicBatchClient("k", upstream.url)
        for call in (client.get_batch_status("b"), client.cancel_batch("b"), client.get_batch_results(
                BatchJob(provider_job_id="b", requests=[asked()]))):
            with pytest.raises(raised):
                await call
        await client.close()


@pytest.mark.parametrize("base_url, key, made", [
    (None, None, True), ("https://api.anthropic.com", "own", True), ("https://proxy.test", "own", False),
    ("https://proxy.test", None, False)])
async def test_only_an_entry_for_anthropic_has_a_batch_backend(monkeypatch, base_url, key, made):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "from-env")
    backend = make_batch_backend(LLMModelConfig(provider="batch", model="claude-x", base_url=base_url, api_key=key))
    assert (backend is not None) is made
    if backend is not None:
        assert backend._http.headers["x-api-key"] == (key or "from-env")
        assert backend._url == "https://api.anthropic.com/v1/messages/batches"
        await backend.close()


def test_without_a_key_there_is_no_backend(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", " ")
    assert make_batch_backend(LLMModelConfig(provider="batch", model="claude-x")) is None


@pytest.mark.parametrize("setting", [True, False])
async def test_the_connection_checks_certificates_as_the_app_says(monkeypatch, setting):
    asked_for = []
    monkeypatch.setattr(anthropic_batch, "httpx_verify", lambda value: asked_for.append(value) or True)
    client = make_batch_backend(LLMModelConfig(provider="batch", model="claude-x", api_key="k"), ssl_verify=setting)
    await client.close()
    assert asked_for == [setting] and client._http.is_closed
