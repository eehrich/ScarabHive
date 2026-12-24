"""Batches at OpenAI against a local server: what goes out for a job, and what its files are read as."""
from __future__ import annotations

import base64
import json

import httpx
import pytest

from agent_system.config.models import LLMModelConfig
from agent_system.llm.batch.base import BatchNotFoundError
from agent_system.llm.batch.initialization import _build_batch_client
from agent_system.llm.batch.models import BatchJob, BatchRequest
from agent_system.llm.cache_key import CACHE_BP_SENTINEL
from agent_system.llm.models import LLMRateLimitError, LLMServerError
from agent_system.llm.tls import httpx_verify
from plugins.llm_common import batch_http
from plugins.llm_common.tests.llm_upstream import Upstream, sse, status
from plugins.llm_openai_compat.openai_batch import CHAT_COMPLETIONS, RESPONSES, OpenAIBatchClient
from plugins.llm_openai_compat.provider import make_batch_backend

HI = [{"role": "user", "content": "hi"}]
TOOL = {"type": "function", "function": {"name": "f", "description": "d",
                                         "parameters": {"type": "object", "properties": {}}}}
CALL = {"id": "c1", "type": "function", "function": {"name": "f", "arguments": "{}"}}
UPLOADED, CREATED = status(200, '{"id": "file_1"}'), status(200, '{"id": "batch_1"}')
PNG = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="


@pytest.fixture(autouse=True)
def no_waits(monkeypatch):
    monkeypatch.setattr(batch_http, "_WAITS", (0, 0, 0))


def asked(custom_id="r1", messages=None, tools=None, entry=None, **limits) -> BatchRequest:
    """A request; *entry* holds settings of its model entry."""
    model_config = LLMModelConfig(provider="batch", model="gpt-x", **entry) if entry is not None else None
    return BatchRequest(custom_id=custom_id, model="gpt-x", messages=messages or HI, tools=tools,
                        model_config=model_config, **limits)


def lines_of(upstream) -> list[dict]:
    """The lines of the file that was uploaded."""
    return [json.loads(line) for line in upstream.bodies[0].split(b"\r\n") if line.startswith(b'{"custom_id"')
            for line in line.split(b"\n") if line]


async def sent(*requests, endpoint=CHAT_COMPLETIONS) -> list[dict]:
    """The bodies in the file of a job of *requests*."""
    async with Upstream(UPLOADED, CREATED) as upstream:
        client = OpenAIBatchClient("k", upstream.url, endpoint)
        await client.submit_batch(BatchJob(model="gpt-x", requests=list(requests)), None)
        await client.close()
    return [line["body"] for line in lines_of(upstream)]


async def read(job_requests, output=None, errors=None, endpoint=CHAT_COMPLETIONS, **batch) -> dict[str, dict]:
    """The results, by custom_id, of a batch with these files."""
    files = [status(200, text) for text in (output, errors) if text is not None]
    batch = {"status": "completed", **({"output_file_id": "o"} if output is not None else {}),
             **({"error_file_id": "e"} if errors is not None else {}), **batch}
    async with Upstream(status(200, json.dumps(batch)), *files) as upstream:
        client = OpenAIBatchClient("k", upstream.url, endpoint)
        results = await client.get_batch_results(BatchJob(provider_job_id="batch_1", requests=list(job_requests)))
        await client.close()
    return {result["custom_id"]: result for result in results}


def line(custom_id="r1", body=None, status_code=200, error=None) -> str:
    response = None if body is None else {"status_code": status_code, "body": body}
    return json.dumps({"custom_id": custom_id, "response": response, "error": error}, ensure_ascii=False) + "\n"


def chat_answer(text="da", **message) -> dict:
    return {"model": "gpt-x-2026-01-01", "usage": {"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10},
            "choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text, **message}}]}


# ------------------------------------------------------------------ submitting

@pytest.mark.parametrize("endpoint", [CHAT_COMPLETIONS, RESPONSES])
async def test_a_job_is_one_file_and_one_batch_for_its_endpoint(endpoint):
    async with Upstream(UPLOADED, CREATED) as upstream:
        client = OpenAIBatchClient("k", upstream.url, endpoint)
        job = BatchJob(model="gpt-x", requests=[asked("a"), asked("b")])
        assert await client.submit_batch(job, None) == "batch_1"
        await client.close()

    assert [target.split()[:2] for target in upstream.targets] == [["POST", "/files"], ["POST", "/batches"]]
    assert {headers["authorization"] for headers in upstream.headers} == {"Bearer k"}
    assert b'name="purpose"\r\n\r\nbatch\r\n' in upstream.bodies[0]
    assert [(row["custom_id"], row["method"], row["url"]) for row in lines_of(upstream)] == [
        ("a", "POST", endpoint), ("b", "POST", endpoint)]
    assert upstream.bodies[1] == {"input_file_id": "file_1", "endpoint": endpoint, "completion_window": "24h",
                                  "metadata": {"model": "gpt-x"}}


async def test_a_chat_request_names_its_limits_as_openai_does():
    entry = {"temperature": 0.3, "parallel_tool_calls": False, "service_tier": "flex", "max_tokens": 50}
    [plain, thinking] = await sent(asked("a", tools=[TOOL], entry=entry),
                                   asked("b", max_tokens=9, thinking_level="high", entry=entry))
    assert plain == {"model": "gpt-x", "messages": HI, "temperature": 0.3, "max_completion_tokens": 50,
                     "tools": [TOOL], "tool_choice": "auto", "parallel_tool_calls": False}
    assert thinking == {"model": "gpt-x", "messages": HI, "reasoning_effort": "high", "max_completion_tokens": 9}


async def test_a_responses_request_takes_that_apis_shape_and_the_entrys_settings():
    image = {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}
    [body] = await sent(asked(messages=[{"role": "user", "content": [{"type": "text", "text": "look"}, image]}],
                              tools=[TOOL], max_tokens=100, entry={
                                  "thinking_level": "high", "service_tier": "flex",
                                  "capabilities": {"image_input": True}}), endpoint=RESPONSES)
    assert [part["type"] for part in body["input"][0]["content"]] == ["input_text", "input_image"]
    assert body["tools"][0]["name"] == "f" and body["max_output_tokens"] == 100
    assert body["reasoning"]["effort"] == "high" and body["include"] == ["reasoning.encrypted_content"]
    assert not {"messages", "service_tier"} & body.keys()


@pytest.mark.parametrize("endpoint", [CHAT_COMPLETIONS, RESPONSES])
async def test_openai_gets_the_cache_key_and_nothing_meant_for_a_gateway(endpoint):
    [body] = await sent(asked(entry={"prompt_cache_key": "agent-7", "provider_routing": {"order": ["x"]},
                                     "plugins": [{"id": "web"}], "base_url": "https://openrouter.ai/api/v1",
                                     "api_key": "gateway"}), endpoint=endpoint)
    assert body["prompt_cache_key"] == "agent-7" and not {"provider", "plugins", "session_id"} & body.keys()


@pytest.mark.parametrize("endpoint", [CHAT_COMPLETIONS, RESPONSES])
async def test_the_mark_of_a_cache_breakpoint_is_no_text(endpoint):
    [body] = await sent(asked(messages=[{"role": "system", "content": f"rules{CACHE_BP_SENTINEL}today"}, *HI]),
                        endpoint=endpoint)
    assert CACHE_BP_SENTINEL.strip() not in json.dumps(body)


@pytest.mark.parametrize("producer, kept", [("gpt-x", True), ("gemini-x", False)])
async def test_another_models_signatures_stay_home(producer, kept):
    call = {**CALL, "extra_content": {"google": {"thought_signature": "U0lH"}}}
    [body] = await sent(asked(messages=[
        *HI, {"role": "assistant", "content": None, "tool_calls": [call], "reasoning_model": producer,
              "reasoning_content": "hm"},
        {"role": "tool", "tool_call_id": "c1", "content": "ok"}]))
    assert ("extra_content" in body["messages"][1]["tool_calls"][0]) is kept
    assert not {"reasoning_model", "reasoning_content"} & body["messages"][1].keys()


@pytest.mark.parametrize("sees", [True, False])
async def test_a_tools_images_follow_the_run_of_results_where_the_model_sees(tmp_path, sees):
    shot = tmp_path / "shot.png"
    shot.write_bytes(base64.b64decode(PNG))
    image = {"type": "image", "path": str(shot), "mime_type": "image/png"}
    [body] = await sent(asked(entry={"capabilities": {"image_input": sees}}, messages=[
        *HI, {"role": "assistant", "content": None, "tool_calls": [CALL, {**CALL, "id": "c2"}]},
        {"role": "tool", "tool_call_id": "c1", "name": "f", "content": "ok", "multimodal_content": [image]},
        {"role": "tool", "tool_call_id": "c2", "name": "f", "content": "ok"}]))
    assert [message["role"] for message in body["messages"]][:4] == ["user", "assistant", "tool", "tool"]
    assert ("data:image/png;base64," in json.dumps(body["messages"][4:])) is sees
    assert "multimodal_content" not in json.dumps(body)


async def test_a_broken_chain_is_not_replayed():
    client = OpenAIBatchClient("k", endpoint=RESPONSES)
    answer = client._chat_clients()(asked()).new_answer()
    answer.take({"output": [
        {"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC"},
        {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": "hi"}]}]})
    turn = answer.result()["assistant"]
    await client.close()
    whole, broken = await sent(*(asked(name, messages=[*HI, {**turn, "rd_orphaned": orphaned}, *HI])
                                 for name, orphaned in (("a", False), ("b", True))), endpoint=RESPONSES)
    assert ["reasoning" in [item.get("type") for item in body["input"]] for body in (whole, broken)] == [True, False]


async def test_a_request_without_an_entry_of_its_own_takes_the_one_of_its_model():
    client = _build_batch_client(lambda cfg: OpenAIBatchClient("k", "http://unused"), [
        LLMModelConfig(provider="batch", model="gpt-y", temperature=0.9),
        LLMModelConfig(provider="batch", model="gpt-x", temperature=0.1)])
    [row] = client._lines(BatchJob(requests=[asked()])).splitlines()
    await client.close()
    assert json.loads(row)["body"]["temperature"] == 0.1


async def test_a_request_that_cannot_be_built_fails_alone():
    job = BatchJob(model="gpt-x", requests=[asked("bad", messages=[{"role": 5}]), asked("good")])
    async with Upstream(UPLOADED, CREATED, status(200, '{"status": "completed", "output_file_id": "o"}'),
                        status(200, line("good", chat_answer()))) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        job.provider_job_id = await client.submit_batch(job, None)
        bad, good = await client.get_batch_results(job)
        await client.close()
    assert [row["custom_id"] for row in lines_of(upstream)] == ["good"]
    assert bad["custom_id"] == "bad" and "could not be built" in bad["error"]["message"] and bad["response"] is None
    assert good["response"]["assistant"]["content"] == "da"


async def test_nothing_is_created_for_a_job_nobody_waits_for():
    job = BatchJob(model="gpt-x", requests=[asked()])
    async with Upstream(UPLOADED, CREATED) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        job.cancel_requested = True
        with pytest.raises(RuntimeError, match="cancelled before"):
            await client.submit_batch(job, None)
        await client.close()
    assert upstream.hits == 1


async def test_an_upload_is_repeated_whatever_broke_it_since_a_second_file_costs_nothing():
    async with Upstream(sse(b"{", then="drop"), status(500, "oops"), UPLOADED, CREATED) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        assert await client.submit_batch(BatchJob(model="gpt-x", requests=[asked()]), None) == "batch_1"
        await client.close()
    assert upstream.bodies[0] and upstream.hits == 4


@pytest.mark.parametrize("answer, raised, asked_times", [
    (sse(b"{", then="drop"), httpx.RemoteProtocolError, 1),
    (status(500, "oops"), LLMServerError, 1),
    (status(503, "busy"), LLMServerError, 4),
    (status(404, "no such model"), httpx.HTTPStatusError, 1),
    (status(429, '{"error": {"message": "slow down"}}', {"Retry-After": "7"}), LLMRateLimitError, 1),
], ids=["dropped", "500", "503", "404", "429"])
async def test_a_batch_is_created_again_only_when_there_cannot_be_one(answer, raised, asked_times):
    async with Upstream(UPLOADED, answer) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        with pytest.raises(raised) as caught:
            await client.submit_batch(BatchJob(model="gpt-x", requests=[asked()]), None)
        await client.close()
    assert upstream.hits == 1 + asked_times and type(caught.value) is raised
    if not issubclass(raised, httpx.HTTPError):
        assert caught.value.model == "gpt-x"
    if raised is LLMRateLimitError:
        assert caught.value.retry_after == 7


# ------------------------------------------------------------------ asking

@pytest.mark.parametrize("batch, expected", [
    ({"status": "validating"}, "validating"), ({"status": "in_progress"}, "in_progress"),
    ({"status": "finalizing"}, "finalizing"), ({"status": "completed"}, "completed"),
    ({"status": "expired"}, "expired"), ({"status": "cancelling"}, "cancelling"), ({"status": "cancelled"}, "cancelled"),
    ({"status": "resting"}, "in_progress"), ({}, "in_progress"),
])
async def test_a_state_nobody_knows_is_a_running_batch(batch, expected):
    async with Upstream(status(200, json.dumps({**batch, "metadata": {"model": "gpt-x"}}))) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        assert await client.get_batch_status("batch_1") == {"status": expected, "error": None, "model": "gpt-x"}
        await client.close()
    assert upstream.targets[0].startswith("GET /batches/batch_1 ")


async def test_a_failed_batch_says_why():
    errors = {"object": "list", "data": [{"code": "invalid_json_line", "message": "Line 3 is no JSON", "line": 3},
                                         {"code": "token_limit_exceeded", "message": None}]}
    async with Upstream(status(200, json.dumps({"status": "failed", "errors": errors}))) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        answer = await client.get_batch_status("batch_1")
        await client.close()
    assert (answer["status"], answer["error"]) == ("failed", "Line 3 is no JSON; token_limit_exceeded")


async def test_a_cancel_is_sent_for_the_batch():
    async with Upstream(status(200, '{"status": "cancelling"}')) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        await client.cancel_batch("batch_1")
        await client.close()
    assert upstream.targets[0].startswith("POST /batches/batch_1/cancel ")


@pytest.mark.parametrize("call", ["get_batch_status", "cancel_batch"])
@pytest.mark.parametrize("code, raised", [(404, BatchNotFoundError), (500, LLMServerError)])
async def test_a_question_that_failed_is_no_answer(call, code, raised):
    async with Upstream(status(code, "no")) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        with pytest.raises(raised):
            await getattr(client, call)("batch_1")
        await client.close()


# ------------------------------------------------------------------ results

async def test_answers_and_refused_requests_come_from_their_two_files():
    results = await read(
        [asked("a"), asked("b"), asked("c"), asked("d")],
        line("a", chat_answer("one line\u2028still the same")) + line("d", chat_answer()),
        line("b", {"error": {"message": "Unsupported parameter", "type": "invalid_request_error"}}, 400)
        + line("c", None, error={"code": "batch_expired", "message": "It ran out of time."}))
    assert results["a"]["response"]["assistant"]["content"] == "one line\u2028still the same"
    assert results["a"]["response"]["usage"]["prompt_tokens"] == 7 and results["a"]["error"] is None
    assert results["b"] == {"custom_id": "b", "response": None, "error": {"message": "HTTP 400: Unsupported parameter"}}
    assert results["c"]["error"] == {"message": "It ran out of time."} and results["c"]["response"] is None
    assert len(results) == 4


async def test_a_refused_request_in_the_file_of_answers_is_no_answer():
    results = await read([asked()], line(body={"error": {"message": "bad schema"}}, status_code=400))
    assert results["r1"]["response"] is None and "bad schema" in results["r1"]["error"]["message"]


async def test_a_line_without_an_answer_says_so():
    results = await read([asked()], line())
    assert results["r1"]["response"] is None and "no answer" in results["r1"]["error"]["message"]


@pytest.mark.parametrize("body,endpoint", [({"choices": []}, CHAT_COMPLETIONS), ({"output": []}, RESPONSES)])
async def test_a_body_without_an_answer_is_an_error(body, endpoint):
    result = (await read([asked()], line(body={"id": "x", **body}), endpoint=endpoint))["r1"]
    assert result["response"] is None and "answered 200 without" in result["error"]["message"]


async def test_an_answer_that_cannot_be_read_costs_no_other():
    good = {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "da"}]}]}
    results = await read([asked("a"), asked("b")], line("a", {"output": 5}) + line("b", good), endpoint=RESPONSES)
    assert results["a"]["response"] is None and "could not be read" in results["a"]["error"]["message"]
    assert results["b"]["response"]["assistant"]["content"] == "da"


async def test_a_line_that_cannot_be_read_costs_no_other():
    results = await read([asked("a"), asked("b")], '{"custom_id": "a", "resp\n' + line("b", chat_answer()))
    assert list(results) == ["b"] and results["b"]["response"]["assistant"]["content"] == "da"


async def test_a_batch_in_which_nothing_succeeded_has_only_errors():
    assert await read([asked()], None, line(error={"message": "no"}), status="expired") == {
        "r1": {"custom_id": "r1", "response": None, "error": {"message": "no"}}}


async def test_an_answer_is_tagged_with_the_model_asked_for():
    body = {"model": "gpt-x-2026-01-01", "status": "completed", "usage": {"input_tokens": 10, "output_tokens": 5},
            "output": [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "ENC"},
                       {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "f", "arguments": "{}"}]}
    answer = (await read([asked()], line(body=body), endpoint=RESPONSES))["r1"]["response"]
    assert answer["assistant"]["tool_calls"][0]["function"]["name"] == "f"
    [block] = answer["assistant"]["reasoning_details"]
    assert block["model"] == "gpt-x", "tagged with the snapshot, the next request takes it for another model's"
    assert block["items"][0]["encrypted_content"] == "ENC" and answer["usage"]["prompt_tokens"] == 10


async def test_a_file_that_cannot_be_read_is_no_result():
    async with Upstream(status(200, '{"status": "completed", "output_file_id": "o"}'), status(500, "oops")) as upstream:
        client = OpenAIBatchClient("k", upstream.url)
        with pytest.raises(LLMServerError):
            await client.get_batch_results(BatchJob(provider_job_id="batch_1", requests=[asked()]))
        await client.close()


@pytest.mark.parametrize("setting", [True, False])
async def test_the_connection_checks_certificates_as_the_app_says(monkeypatch, setting):
    used, build = [], httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: used.append(kwargs["verify"]) or build(**kwargs))
    client = make_batch_backend(LLMModelConfig(provider="batch", model="gpt-x", api_key="k"), ssl_verify=setting)
    await client.close()
    assert used == [httpx_verify(setting)] and client._http.is_closed
