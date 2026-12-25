"""Batch jobs at Google against a local server: what goes out for a job, and what comes back is read as."""
from __future__ import annotations

import base64
import json

import httpx
import pytest

pytest.importorskip("google.genai")

from agent_system.config.models import LLMModelConfig
from agent_system.llm.batch.base import BatchNotFoundError
from agent_system.llm.batch.models import BatchJob, BatchRequest
from agent_system.llm.cache_key import CACHE_BP_SENTINEL
from agent_system.llm.models import LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError
from plugins.llm_common import batch_http
from plugins.llm_common.tests.llm_upstream import Upstream, sse, status
from plugins.llm_gemini import gemini_batch
from plugins.llm_gemini.gemini_batch import GeminiBatchClient
from plugins.llm_gemini.provider import make_batch_backend

HI = [{"role": "user", "content": "hi"}]
TOOL = {"type": "function", "function": {"name": "f", "description": "d", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer", "minimum": 1}}}}}
SIGNATURE = base64.b64encode(b"\xff\xfe\xfb").decode()


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(batch_http, "_WAITS", (0, 0, 0))


def asked(custom_id="r1", messages=None, tools=None, entry=None, **limits) -> BatchRequest:
    """A request; *entry* holds settings of its model entry."""
    model_config = LLMModelConfig(provider="batch", model="gemini-x", **entry) if entry is not None else None
    return BatchRequest(custom_id=custom_id, model="gemini-x", messages=messages or HI, tools=tools,
                        model_config=model_config, **limits)


def batch(state="PENDING", *answers, **more) -> str:
    """The batch as Google returns it."""
    return json.dumps({"name": "batches/1", "metadata": {
        **({"state": f"BATCH_STATE_{state}"} if state else {}), "model": "models/gemini-x",
        **({"output": {"inlinedResponses": {"inlinedResponses": list(answers)}}} if answers else {})}, **more})


def answer(*parts, key=None, finish="STOP") -> dict:
    return {**({"metadata": {"key": key}} if key else {}), "response": {
        "candidates": [{"content": {"parts": list(parts), "role": "model"}, "finishReason": finish}],
        "usageMetadata": {"promptTokenCount": 7, "candidatesTokenCount": 3, "thoughtsTokenCount": 40,
                          "totalTokenCount": 50}}}


def error_body(code: int, message: str) -> str:
    return json.dumps({"error": {"code": code, "message": message, "status": "X"}})


async def sent(*requests) -> list[dict]:
    """The requests of a job as they went out."""
    async with Upstream(status(200, batch())) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        job = BatchJob(model="gemini-x", requests=list(requests))
        assert await client.submit_batch(job, None) == "batches/1"
        await client.close()
    assert upstream.targets[0].startswith("POST /v1beta/models/gemini-x:batchGenerateContent ")
    assert upstream.headers[0]["x-goog-api-key"] == "k"
    return upstream.bodies[0]["batch"]["inputConfig"]["requests"]["requests"]


async def read(*answers, requests=None) -> dict[str, dict]:
    """The results, by custom_id, of a batch with *answers*."""
    async with Upstream(status(200, batch("SUCCEEDED", *answers))) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        results = await client.get_batch_results(
            BatchJob(provider_job_id="batches/1", requests=requests or [asked("a"), asked("b")]))
        await client.close()
    return {result["custom_id"]: result for result in results}


async def test_a_request_is_what_the_chat_client_would_send():
    [first, second] = await sent(
        asked("a", [{"role": "system", "content": f"rules{CACHE_BP_SENTINEL}today"}, *HI], [TOOL], {
            "temperature": 0.3, "max_tokens": 50, "include_thoughts": True}, thinking_level="low",
            safety_settings={"HARM_CATEGORY_HARASSMENT": "BLOCK_NONE"}),
        asked("b", max_tokens=9))
    assert [row["metadata"] for row in (first, second)] == [{"key": "a"}, {"key": "b"}]
    text = json.dumps(first)
    assert "rules" in text and CACHE_BP_SENTINEL.strip() not in text
    request = first["request"]
    config = request["generationConfig"]
    assert (config["temperature"], config["maxOutputTokens"]) == (0.3, 50)
    thinking = {name.replace("_", "").lower(): value for name, value in config["thinkingConfig"].items()}
    assert thinking == {"includethoughts": True, "thinkinglevel": "LOW"}
    [function] = request["tools"][0]["functionDeclarations"]
    assert "min: 1" in json.dumps(function["parameters"]), "the limit was not told"
    assert request["safetySettings"] == [{"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"}]
    assert second["request"]["contents"] == [{"parts": [{"text": "hi"}], "role": "user"}]
    assert second["request"]["generationConfig"]["maxOutputTokens"] == 9 and "tools" not in second["request"]


async def test_a_request_that_cannot_be_built_fails_alone():
    job = BatchJob(model="gemini-x", requests=[asked("bad", [{"role": 5}]), asked("good")])
    async with Upstream(status(200, batch()), status(200, batch("SUCCEEDED", answer({"text": "da"})))) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        job.provider_job_id = await client.submit_batch(job, None)
        bad, good = await client.get_batch_results(job)
        await client.close()
    assert bad["custom_id"] == "bad" and "could not be built" in bad["error"]["message"]
    assert good["custom_id"] == "good", "the answer without a key went to the request that was never sent"
    assert good["response"]["assistant"]["content"] == "da"


async def test_a_call_of_a_tool_that_is_not_offered_goes_as_text():
    call = {"id": "c", "type": "function", "function": {"name": "gone", "arguments": "{}"}}
    [request] = await sent(asked(messages=[
        *HI, {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "tool", "tool_call_id": "c", "name": "gone", "content": "ok"}], tools=[TOOL]))
    assert {name for content in request["request"]["contents"] for part in content["parts"] for name in part} == {"text"}


@pytest.mark.parametrize("reason, said", [({"error": {"code": 3, "message": "bad input"}}, "bad input"), ({}, None)])
async def test_a_failed_batch_says_why(reason, said):
    async with Upstream(status(200, batch("FAILED", **reason))) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        info = await client.get_batch_status("batches/1")
        await client.close()
    assert (info["status"], info["error"]) == ("failed", said)
    assert upstream.targets[1].startswith("GET /v1beta/batches/1 ") and upstream.headers[1]["x-goog-api-key"] == "k"


async def test_answers_find_their_requests_by_key_and_else_by_their_place():
    results = await read(answer({"text": "for b"}, key="b"), answer({"text": "for a"}, key="a"))
    assert {name: row["response"]["assistant"]["content"] for name, row in results.items()} == {
        "a": "for a", "b": "for b"}
    results = await read(answer({"text": "first"}), {"error": {"code": 400, "message": "bad schema"}})
    assert results["a"]["response"]["assistant"]["content"] == "first" and results["a"]["error"] is None
    assert results["b"]["response"] is None and "bad schema" in results["b"]["error"]["message"]


async def test_an_answer_reads_as_a_chat_answer_does():
    row = (await read(answer({"text": "hm", "thought": True}, {"text": "da"},
                             {"functionCall": {"name": "f", "args": {"a": 1}}, "thoughtSignature": SIGNATURE}, key="a")))["a"]
    assistant, usage = row["response"]["assistant"], row["response"]["usage"]
    assert (assistant["content"], assistant["reasoning_content"]) == ("da", "hm")
    [call] = assistant["tool_calls"]
    assert call["function"] == {"name": "f", "arguments": '{"a": 1}'} and SIGNATURE in json.dumps(call)
    [again] = await sent(asked("a", [*HI, assistant, {"role": "tool", "tool_call_id": call["id"], "name": "f",
                                                      "content": "ok"}], [TOOL]))
    [back] = [part["thoughtSignature"] for content in again["request"]["contents"] for part in content["parts"]
              if "thoughtSignature" in part]
    assert base64.urlsafe_b64decode(back) == base64.b64decode(SIGNATURE)
    assert usage["completion_tokens"] == 43 and usage["completion_tokens_details"] == {"reasoning_tokens": 40}


async def test_an_answer_without_a_candidate_is_none():
    nothing = {"metadata": {"key": "a"}, "response": {"usageMetadata": {"promptTokenCount": 3}}}
    row = (await read(nothing))["a"]
    assert row["response"] is None and "without a candidate" in row["error"]["message"]


async def test_a_blocked_answer_says_so():
    row = (await read(answer({"text": "Hel"}, key="a", finish="MAX_TOKENS")))["a"]
    assert row["response"]["finish_reason"] == "length"
    row = (await read(answer(key="a", finish="PROHIBITED_CONTENT")))["a"]
    assert row["response"]["finish_reason"] == "content_filter" and "PROHIBITED_CONTENT" in row["response"]["refusal"]


@pytest.mark.parametrize("state, expected", [
    ("PENDING", "submitted"), ("RUNNING", "in_progress"), ("SUCCEEDED", "completed"), ("FAILED", "failed"),
    ("CANCELLED", "cancelled"), ("EXPIRED", "expired"), (None, "in_progress")])
async def test_a_batch_without_a_state_is_taken_as_running(state, expected):
    async with Upstream(status(200, batch(state))) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        info = await client.get_batch_status("batches/1")
        await client.close()
    assert (info["status"], info["model"]) == (expected, "gemini-x")
    assert upstream.targets[0].startswith("GET /v1beta/batches/1 ")


@pytest.mark.parametrize("script, raised, asked_times", [
    (sse(b"{", then="drop"), httpx.RemoteProtocolError, 1),
    (status(500, error_body(500, "oops")), LLMServerError, 1),
    (status(503, error_body(503, "busy")), LLMServerError, 4),
    (status(404, error_body(404, "no such model")), httpx.HTTPStatusError, 1),
    (status(429, error_body(429, "quotaId: GenerateRequestsPerMinutePerProject. Please retry in 7s.")),
     LLMRateLimitError, 1),
    (status(429, error_body(429, "You exceeded your current quota. quotaId: GenerateRequestsPerDayPerProject")),
     LLMQuotaExhaustedError, 1),
], ids=["dropped", "500", "503", "404", "429", "quota"])
async def test_a_job_is_created_again_only_when_there_cannot_be_one(script, raised, asked_times):
    async with Upstream(script) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        with pytest.raises(raised) as caught:
            await client.submit_batch(BatchJob(model="gemini-x", requests=[asked()]), None)
        await client.close()
    assert type(caught.value) is raised and upstream.hits == asked_times
    if not issubclass(raised, httpx.HTTPError):
        assert caught.value.model == "gemini-x"
    if raised is LLMRateLimitError:
        assert caught.value.retry_after == 7


async def test_a_cancel_is_sent_for_the_batch():
    async with Upstream(status(200, "{}")) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        await client.cancel_batch("batches/1")
        await client.close()
    assert upstream.targets[0].startswith("POST /v1beta/batches/1:cancel ")


@pytest.mark.parametrize("code, raised", [(404, BatchNotFoundError), (500, LLMServerError)])
async def test_a_question_that_failed_is_no_answer(code, raised):
    async with Upstream(status(code, error_body(code, "no"))) as upstream:
        client = GeminiBatchClient("k", f"{upstream.url}/v1beta")
        for call in (client.get_batch_status("batches/1"), client.cancel_batch("batches/1"), client.get_batch_results(
                BatchJob(provider_job_id="batches/1", requests=[asked()]))):
            with pytest.raises(raised):
                await call
        await client.close()


@pytest.mark.parametrize("setting", [True, False])
async def test_the_connection_checks_certificates_as_the_app_says(monkeypatch, setting):
    asked_for = []
    monkeypatch.setattr(gemini_batch, "httpx_verify", lambda value: asked_for.append(value) or True)
    client = make_batch_backend(LLMModelConfig(provider="batch", model="gemini-x", api_key="k"), ssl_verify=setting)
    await client.close()
    assert asked_for == [setting] and client._http.is_closed
