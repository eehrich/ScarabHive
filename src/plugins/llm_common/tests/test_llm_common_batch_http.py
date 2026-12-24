"""What the clients of the batch APIs share: one chat client per entry, one failure per request, no second batch."""
from __future__ import annotations

import httpx
import pytest

from agent_system.config.models import LLMModelConfig
from agent_system.llm.batch.base import BatchNotFoundError
from agent_system.llm.batch.models import BatchJob, BatchRequest
from agent_system.llm.models import LLMQuotaExhaustedError, LLMRateLimitError, LLMServerError
from plugins.llm_common import batch_http
from plugins.llm_common.batch_http import (
    answered, ask, batch_error, build_requests, chat_clients, create, read_lines, unsent_results,
)


class Registered:
    """What `chat_clients` asks of a batch client."""

    def __init__(self, *entries):
        self.entries = {entry.model: entry for entry in entries}

    def config_for(self, request):
        return request.model_config or self.entries.get(request.model)


async def asked(code: int, body: str = "no", model: str = "", **headers) -> httpx.Response:
    """What `ask` makes of this answer."""
    answer = httpx.MockTransport(lambda request: httpx.Response(code, text=body, headers=headers))
    async with httpx.AsyncClient(transport=answer) as http:
        return await ask(http, "GET", "http://provider.test/", "Reading batch 7", provider="p", model=model)


def test_requests_of_one_entry_share_a_client_and_other_limits_make_another():
    entry = LLMModelConfig(provider="batch", model="m", max_tokens=50, thinking_level="low", api_key="entry")
    chat = chat_clients(Registered(entry), lambda cfg: cfg, api_key="ours")
    first, second = chat(BatchRequest(model="m")), chat(BatchRequest(model="m"))
    assert first is second and (first.max_tokens, first.thinking_level, first.api_key) == (50, "low", "ours")
    other = chat(BatchRequest(model="m", max_tokens=9))
    assert (other.max_tokens, other.thinking_level) == (9, "low")
    own = LLMModelConfig(provider="batch", model="m", temperature=0.5)
    assert chat(BatchRequest(model="m", model_config=own)).temperature == 0.5
    assert chat(BatchRequest(model="unknown")).model == "unknown"
    assert entry.api_key == "entry"


def test_a_job_is_sent_without_what_cannot_be_built_unless_nothing_is_left():
    def build(request):
        if request.model == "bad":
            raise ValueError("no such file")
        return request.model

    job = BatchJob(requests=[BatchRequest(custom_id="a", model="bad"), BatchRequest(custom_id="b", model="m")])
    assert build_requests(job, build) == {"b": "m"}
    [left_out] = unsent_results(job)
    assert left_out["custom_id"] == "a" and "no such file" in left_out["error"]["message"]

    with pytest.raises(ValueError, match="no such file"):
        build_requests(BatchJob(requests=job.requests[:1]), build)


def test_an_answer_that_cannot_be_read_fails_alone():
    result = answered("a", lambda: {}["choices"])
    assert result["custom_id"] == "a" and result["response"] is None and "choices" in result["error"]["message"]
    assert answered("b", lambda: {"usage": None}) == {"custom_id": "b", "response": {"usage": None}, "error": None}


def test_a_line_that_is_no_object_costs_no_other(caplog):
    content = '{"a": "one\u2028line"}\n\n{"a": \n5\n\xff\n{"a": 2}\r\n'.encode("utf-8")
    assert list(read_lines(content)) == [{"a": "one\u2028line"}, {"a": 2}]
    assert [record.args[0] for record in caplog.records] == [3, 4, 5]


@pytest.mark.parametrize("twice_is_free, error, calls", [
    (False, httpx.ConnectError("x"), 4), (False, httpx.ConnectTimeout("x"), 4), (False, httpx.ReadError("x"), 1),
    (False, httpx.ReadTimeout("x"), 1), (True, httpx.ReadError("x"), 4), (True, httpx.UnsupportedProtocol("x"), 1),
    (False, ValueError("x"), 1), (True, ValueError("x"), 1),
])
async def test_what_cannot_have_arrived_is_sent_again(monkeypatch, twice_is_free, error, calls):
    monkeypatch.setattr(batch_http, "_WAITS", (0, 0, 0))
    made = []

    async def call():
        made.append(1)
        raise error

    with pytest.raises(type(error)):
        await create(call, "x", twice_is_free=twice_is_free)
    assert len(made) == calls


@pytest.mark.parametrize("code, body, raised", [
    (404, "no", httpx.HTTPStatusError), (500, "no", LLMServerError), (400, "no", httpx.HTTPStatusError),
    (401, "no", httpx.HTTPStatusError), (429, "slow down", LLMRateLimitError),
    (429, "insufficient_quota", LLMQuotaExhaustedError)])
async def test_a_refusal_is_raised_in_the_types_the_agent_loop_reads(code, body, raised):
    with pytest.raises(raised) as caught:
        await asked(code, body, "m", **{"Retry-After": "90"})
    assert type(caught.value) is raised and "Reading batch 7" in str(caught.value) and body in str(caught.value)
    if code == 429:
        assert caught.value.retry_after == 90


async def test_only_a_call_that_names_a_batch_can_miss_it():
    with pytest.raises(BatchNotFoundError, match="Reading batch 7"):
        await asked(404)


async def test_any_success_is_an_answer():
    assert (await asked(202, "taken")).text == "taken"


def test_an_error_no_provider_sent_is_raised_as_it_is_and_never_causes_itself():
    bug = KeyError("name")
    assert batch_error(bug, "x", provider="p") is bug and bug.__cause__ is None


@pytest.mark.parametrize("lost, kind", [
    (httpx.ReadError(""), httpx.ReadError), (httpx.ConnectError(""), httpx.ConnectError),
    (httpx.DecodingError(""), httpx.ReadError)])
async def test_a_lost_connection_stays_one_and_says_in_what(lost, kind):
    def lose(request):
        raise lost

    async with httpx.AsyncClient(transport=httpx.MockTransport(lose)) as http:
        with pytest.raises(kind) as caught:
            await ask(http, "GET", "http://provider.test/", "Reading batch 7", provider="p", model="m")
    assert type(caught.value) is kind and caught.value.__cause__ is lost
    assert "Reading batch 7" in str(caught.value) and type(lost).__name__ in str(caught.value)
