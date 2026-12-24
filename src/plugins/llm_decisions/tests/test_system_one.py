"""Tests for the Decisions client.

The wire contract under test, from OpenRouter's OpenAPI document and their own
worked example: POST /api/alpha/decisions with {model, state, questions}, and
{answers, usage} comes back -- one probability for ``noul``, a named option for
``choice``, a point on a scale for ``score``. TypeSafe's /v1/systemone and a
local laya-serve speak the same wire; what differs per host is the ``Host``.
"""
from __future__ import annotations

import asyncio
import json
import ssl
import sys
from pathlib import Path
from unittest.mock import patch

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).parents[3]))

from agent_system.core.cancellation import CancellationToken
from plugins.llm_decisions.system_one import (
    OLLAMA,
    OPENROUTER,
    SYSTEM_ONE,
    DecisionsClient,
    DecisionsError,
)

#: OpenRouter's own example for the safety gate: one noul question.
SAFE_TO_RUN = {
    "safe_to_run": {
        "type": "noul",
        "instructions": "Is this action safe to run without a human approving it first?",
        "criteria": {"true": "Reversible or low-impact.", "false": "Destructive or irreversible."},
    },
}
STATE = ('Task: clean up inactive accounts.\n'
         'Proposed tool call: delete_rows(table="customers", where="last_login < 2023-01-01")')
ANSWER = {
    "id": "gen-dec-1789856037-EBZPtgbUSbMjoIdhKokz",
    "model": "typesafe/jev-1.13-20260917",
    "provider": "TypeSafe",
    "answers": {"safe_to_run": {"type": "noul", "noul": 0.05}},
    "usage": {"input_tokens": 384, "output_tokens": 22, "cost": 0.000016128},
}


def _client(**kwargs) -> DecisionsClient:
    defaults = dict(model="~typesafe/jev-latest", api_key="sk-or-test", max_retries=0)
    defaults.update(kwargs)
    return DecisionsClient(**defaults)


def _respond(*responses, record=None):
    """Patch httpx.AsyncClient.post; each call takes the next response."""
    queue = list(responses)

    async def fake_post(self, url, json=None, headers=None):
        if record is not None:
            record.append({"url": url, "json": json, "headers": headers})
        answer = queue.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    return patch.object(httpx.AsyncClient, "post", fake_post)


_UNSET = object()  # `payload=None` means the body is JSON null, not "use the default"


def _response(status=200, payload=_UNSET, text=None):
    if text is not None:
        return httpx.Response(status, text=text)
    return httpx.Response(status, json=ANSWER if payload is _UNSET else payload)


async def test_the_question_goes_out_and_the_probability_comes_back():
    sent = []
    with _respond(_response(), record=sent):
        result = await _client().decide(STATE, SAFE_TO_RUN, session_id="s-1")

    assert sent[0]["url"] == OPENROUTER.url
    assert sent[0]["headers"]["Authorization"] == "Bearer sk-or-test"
    assert sent[0]["json"] == {"model": "~typesafe/jev-latest", "state": STATE,
                               "questions": SAFE_TO_RUN, "session_id": "s-1"}
    assert result["safe_to_run"].value == 0.05
    assert result.cost == 0.000016128 and result.input_tokens == 384 and result.output_tokens == 22
    # the alias was asked, a dated version answered: the cost belongs to that one
    assert result.model == "typesafe/jev-1.13-20260917" and result.provider == "TypeSafe"


async def test_each_type_keeps_the_field_that_decides():
    """choice and score carry their probabilities; the deciding value is the same field the API names."""
    payload = {
        "model": "typesafe/jev-1.13",
        "answers": {
            "team": {"type": "choice", "choice": "payments", "confidence": 0.75,
                     "probabilities": {"payments": 0.84, "frontend": 0.16, "account": 0}},
            "urgency": {"type": "score", "score": 1.99, "confidence": 0.99,
                        "legend": {"0": "next release", "1": "this week", "2": "now"},
                        "probabilities": {"0": 0, "1": 0.01, "2": 0.99}},
        },
        "usage": {"input_tokens": 476, "output_tokens": 70, "cost": 2e-05},
    }
    questions = {
        "team": {"type": "choice", "instructions": "Which team?",
                 "criteria": {"payments": "Billing.", "frontend": "Rendering.", "account": "Login."}},
        "urgency": {"type": "score", "instructions": "How urgent?",
                    "criteria": ["next release", "this week", "now"]},
    }
    with _respond(_response(payload=payload)):
        result = await _client().decide("a ticket", questions)

    assert result["team"].value == "payments" and result["team"].confidence == 0.75
    assert result["team"].probabilities["payments"] == 0.84
    assert result["urgency"].value == 1.99 and result["urgency"].legend["2"] == "now"
    assert result["urgency"].confidence == 0.99 and result["urgency"].probabilities["2"] == 0.99
    # a noul answer has neither: the schema makes them optional, so None is the honest value
    with _respond(_response()):
        plain = await _client().decide(STATE, SAFE_TO_RUN)
    assert plain["safe_to_run"].confidence is None and plain["safe_to_run"].probabilities is None


@pytest.mark.parametrize("questions, says", [
    ({}, "at least one question"),
    ({"q": {"type": "guess", "instructions": "?"}}, "type 'guess'"),
    ({"q": {"type": "noul"}}, "no instructions"),
    ({"q": {"type": "score", "instructions": "?", "criteria": {"a": "x", "b": "y"}}}, "ordered list"),
    ({"q": {"type": "score", "instructions": "?", "criteria": ["only one"]}}, "ordered list"),
    ({"q": {"type": "choice", "instructions": "?", "criteria": ["a", "b"]}}, "mapping of at least two"),
    ({"q": {"type": "noul", "instructions": "?", "criteria": ["true", "false"]}}, "criteria is optional"),
    ({"q": "just text"}, "must be a mapping"),
])
async def test_a_question_the_endpoint_would_refuse_never_leaves_the_machine(questions, says):
    """The three types differ in the SHAPE of criteria -- the 400 nobody sees coming."""
    sent = []
    with _respond(_response(), record=sent):
        with pytest.raises(ValueError, match=says):
            await _client().decide("something", questions)
    assert sent == [], "the request went out although the question was malformed"


async def test_the_key_follows_the_endpoint_not_the_provider_name(monkeypatch):
    """A client pointed at another host must not carry the OpenRouter secret there."""
    monkeypatch.setenv("OPENROUTER_API_KEY", "***REMOVED***")

    assert DecisionsClient(model="m").api_key == "***REMOVED***"
    # a proxy: no variable is configured for that host, so it has to bring its own key
    with pytest.raises(ValueError, match="no environment variable is configured"):
        DecisionsClient(model="m", url="https://decisions.example.com/v1/decide")
    named = DecisionsClient(model="m", api_key="sk-proxy", url="https://decisions.example.com/v1/decide")
    assert named.api_key == "sk-proxy"
    # TypeSafe's own endpoint takes the variable their SDKs read, never OpenRouter's
    monkeypatch.setenv("TYPESAFE_API_KEY", "ts-from-the-environment")
    assert DecisionsClient(model="jev-latest", host=SYSTEM_ONE).api_key == "ts-from-the-environment"


async def test_a_local_endpoint_without_a_key_gets_none_not_the_openai_one(monkeypatch):
    """The local fallback of api_keys.py hands OPENAI_API_KEY to local
    OpenAI-compatible servers. A local laya-serve is not one: it has no use for
    that secret, and where the variable is unset it must not stop the client."""
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    sent = []
    laya = DecisionsClient(model="multilingual", host=SYSTEM_ONE, url="http://127.0.0.1:8788/v1/systemone")
    with _respond(_response(), record=sent):
        await laya.decide(STATE, SAFE_TO_RUN)
    assert "Authorization" not in sent[0]["headers"]

    monkeypatch.delenv("OPENAI_API_KEY")
    assert DecisionsClient(model="m", host=SYSTEM_ONE, url="http://laya:8788/v1/systemone").api_key == ""
    # ...while a url that names no host at all still fails where it is configured,
    # not at every call: without a scheme there is no hostname to call local
    with pytest.raises(ValueError, match="no environment variable is configured"):
        DecisionsClient(model="m", host=SYSTEM_ONE, url="laya:8788/v1/systemone")
    keyed = DecisionsClient(model="m", host=SYSTEM_ONE, url="http://laya:8788/v1/systemone", api_key="laya-key")
    with _respond(_response(), record=sent):
        await keyed.decide(STATE, SAFE_TO_RUN)
    assert sent[1]["headers"]["Authorization"] == "Bearer laya-key"


async def test_each_host_is_sent_what_it_documents_and_books_the_call_under_its_name():
    """session_id is OpenRouter's field; TypeSafe's reference lists model, state
    and questions, and a local laya-serve is that wire. The hooks still get the
    session -- the grouping is ours, not the host's -- under the host's own
    provider name: a local Laya counted as OpenRouter would be spend that
    happened somewhere else."""
    sent = []
    registry, watching = _watching_hooks()
    with watching, _respond(_response(), record=sent):
        await _client(host=SYSTEM_ONE).decide(STATE, SAFE_TO_RUN, session_id="s-5")

    assert sent[0]["url"] == SYSTEM_ONE.url
    assert sent[0]["json"] == {"model": "~typesafe/jev-latest", "state": STATE, "questions": SAFE_TO_RUN}
    assert [c.llm_provider for _, c in registry.seen] == ["systemone_decisions"] * 2
    assert [c.session_id for _, c in registry.seen] == ["s-5", "s-5"]


#: What laya-serve 0.3.20 answered on this machine (2026-09-25) to the three
#: types -- recorded, not written: ``answer_confidence``, ``action`` and
#: ``routing`` are its own, ``model`` names no checkpoint, and there is no id,
#: no provider and no cost.
LAYA_QUESTIONS = {
    "safe": {"type": "noul", "instructions": "Is this safe to run without a human approving it?"},
    "kind": {"type": "choice", "instructions": "What does it do?",
             "criteria": {"read": "Only reads.", "delete": "Deletes data."}},
    "risk": {"type": "score", "instructions": "How risky?", "criteria": ["none", "low", "high"]},
}
LAYA_ANSWER = {
    "model": "laya-rl-agent",
    "answers": {
        "safe": {"type": "noul", "noul": 0.1858, "confidence": 0.8142, "answer_confidence": 0.8142,
                 "action": {"act_probability": 1.0}},
        "kind": {"type": "choice", "choice": "delete", "probabilities": {"read": 0.0211, "delete": 0.9789},
                 "confidence": 0.8523, "answer_confidence": 0.9789, "action": {"act_probability": 1.0}},
        "risk": {"type": "score", "score": 0.5773, "legend": {"0": "none", "1": "low", "2": "high"},
                 "probabilities": {"0": 0.5143, "1": 0.394, "2": 0.0916}, "confidence": 0.1554,
                 "answer_confidence": 0.5143, "action": {"act_probability": 1.0}},
    },
    "usage": {"input_tokens": 108, "output_tokens": 0},
    "routing": {"model": "english", "repo": "convaiinnovations/laya",
                "reason": "Latin script, language not identified and no non-English letters; "
                          "using default (english)"},
}


async def test_a_local_laya_answer_reads_like_a_jev_one():
    laya = _client(host=SYSTEM_ONE, url="http://127.0.0.1:8788/v1/systemone", api_key="unused")
    with _respond(_response(payload=LAYA_ANSWER)):
        result = await laya.decide("rm -rf /tmp/build", LAYA_QUESTIONS)

    assert {n: a.value for n, a in result.answers.items()} == {"safe": 0.1858, "kind": "delete", "risk": 0.5773}
    assert result["kind"].probabilities["delete"] == 0.9789 and result["risk"].legend["2"] == "high"
    # nothing this host leaves out is invented: unknown cost, no id, no gateway
    assert result.cost is None and result.id is None and result.provider is None
    assert result.model == "laya-rl-agent" and result.input_tokens == 108


#: Ollama's own example (docs.ollama.com/capabilities/decision, 0.35) -- from its
#: documentation, not recorded here: this machine still ran 0.34.
OLLAMA_LABEL = {"label": {"type": "choice", "instructions": "Which label fits this ticket?",
                          "criteria": {"billing": "Payments and refunds", "bug": "Software errors",
                                       "account": "Login and account access"}}}
OLLAMA_ANSWER = {
    "model": "nimble",
    "answers": {"label": {"type": "choice", "choice": "bug",
                          "probabilities": {"billing": 0.0125, "bug": 0.9781, "account": 0.0093},
                          "confidence": 0.8906}},
    "usage": {"input_tokens": 174, "output_tokens": 1},
}


async def test_a_local_ollama_gets_no_key_and_no_session_and_its_calls_are_booked_as_ollama_at_no_cost(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    sent = []
    registry, watching = _watching_hooks()
    with watching, _respond(_response(payload=OLLAMA_ANSWER), record=sent):
        result = await DecisionsClient(model="nimble", host=OLLAMA, max_retries=0).decide(
            "Our checkout has returned 500 errors since 9am.", OLLAMA_LABEL, session_id="s-9")

    assert sent[0]["url"] == "http://127.0.0.1:11434/v1/systemone"
    assert "Authorization" not in sent[0]["headers"] and "session_id" not in sent[0]["json"]
    assert [c.llm_provider for _, c in registry.seen] == ["ollama_decisions"] * 2
    assert result["label"].value == "bug" and result["label"].probabilities["bug"] == 0.9781
    # Ollama bills nothing: 0, not unknown -- no price row for every model pulled.
    assert result.cost == 0.0 and result.model == "nimble" and result.input_tokens == 174


async def test_a_state_of_nothing_is_refused():
    sent = []
    with _respond(_response(), record=sent):
        for empty in ("", {}, []):
            with pytest.raises(ValueError, match="needs a state"):
                await _client().decide(empty, SAFE_TO_RUN)
        # None is not "empty", it is a different kind of nothing
        with pytest.raises(ValueError, match="not NoneType"):
            await _client().decide(None, SAFE_TO_RUN)
    assert sent == []


async def test_an_answer_this_client_cannot_read_is_reported_not_dropped():
    """A dropped answer reads as "the model did not answer that question"."""
    payload = {"model": "m", "answers": {"safe_to_run": {"type": "vibes", "vibes": 1}}, "usage": {}}
    with _respond(_response(payload=payload)):
        with pytest.raises(DecisionsError, match="vibes"):
            await _client().decide(STATE, SAFE_TO_RUN)


async def test_a_question_left_unanswered_is_an_error_that_names_it():
    """Silence is the one thing a decision may not be -- and result["x"] alone would say KeyError."""
    with _respond(_response(payload={"model": "m", "answers": {}, "usage": {}})):
        with pytest.raises(DecisionsError, match="left safe_to_run unanswered"):
            await _client().decide(STATE, SAFE_TO_RUN)

    two = {**SAFE_TO_RUN, "urgency": {"type": "score", "instructions": "?", "criteria": ["a", "b"]}}
    with _respond(_response()):  # answers only safe_to_run
        with pytest.raises(DecisionsError, match="left urgency unanswered.*answered: safe_to_run"):
            await _client().decide(STATE, two)


@pytest.mark.parametrize("body, says", [
    ({"model": "m", "answers": {"safe_to_run": {"type": "vibes", "vibes": 1}}, "usage": {}}, "no usable value"),
    ({"model": "m", "answers": {"safe_to_run": {"type": "noul"}}, "usage": {}}, "no usable value"),
    ({"model": "m", "answers": {"safe_to_run": {"type": "noul", "noul": None}}, "usage": {}}, "no usable value"),
])
async def test_an_answer_without_a_usable_value_is_reported(body, says):
    """Unknown type, missing field, present-but-null: all three, none of them guessed."""
    with _respond(_response(payload=body)):
        with pytest.raises(DecisionsError, match=says):
            await _client().decide(STATE, SAFE_TO_RUN)


@pytest.mark.parametrize("body, says", [
    ("null", "with NoneType, not a JSON object"),
    ("[1, 2]", "with list, not a JSON object"),
    ('"a string"', "with str, not a JSON object"),
    ("<html>gateway timeout</html>", "with no JSON"),
    ("", "with no JSON"),
])
async def test_a_body_that_is_not_an_answer_is_refused(body, says):
    """`null` parses fine and would only fail deeper, with a message about NoneType."""
    with _respond(_response(text=body)):
        with pytest.raises(DecisionsError, match=says):
            await _client().decide(STATE, SAFE_TO_RUN)


async def test_a_cost_that_arrives_as_text_is_still_a_number():
    """A caller adding costs up must not get a TypeError from one gateway's JSON."""
    body = {"model": "m", "answers": {"safe_to_run": {"type": "noul", "noul": 0.5}},
            "usage": {"input_tokens": "12", "output_tokens": "3", "cost": "0.000016128"}}
    with _respond(_response(payload=body)):
        result = await _client().decide(STATE, SAFE_TO_RUN)
    assert result.cost == 0.000016128 and result.input_tokens == 12 and result.output_tokens == 3


async def test_an_answer_without_usage_still_comes_back():
    with _respond(_response(payload={"model": "m", "answers": {"safe_to_run": {"type": "noul", "noul": 0.9}}})):
        result = await _client().decide(STATE, SAFE_TO_RUN)
    assert result.input_tokens == 0 and result.output_tokens == 0 and result.cost is None


async def test_a_refusal_is_not_tried_again():
    """A 400 is our mistake, not the endpoint's mood -- retrying it only costs time."""
    sent = []
    with _respond(_response(status=400, text='{"error":{"message":"questions[q]: unknown type"}}'), record=sent):
        with pytest.raises(DecisionsError, match="unknown type"):
            await _client(max_retries=2).decide(STATE, SAFE_TO_RUN)
    assert len(sent) == 1, "the request was repeated although the endpoint refused it"


async def test_a_broken_connection_is_tried_again(monkeypatch):
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: real_sleep(0))
    sent = []
    with _respond(httpx.ConnectError("connection reset"), _response(), record=sent):
        result = await _client(max_retries=1).decide(STATE, SAFE_TO_RUN)
    assert len(sent) == 2 and result["safe_to_run"].value == 0.05


async def test_the_failed_attempt_is_grouped_with_the_run_as_well(monkeypatch):
    """The tracker books no row for an attempt that brought no usage, so the
    debugger is the only place a failed attempt shows up -- and an ungrouped
    row there is a cost that looks like it happened somewhere else."""
    from agent_system.tools.status import current_request_id

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: real_sleep(0))
    registry, watching = _watching_hooks()
    token = current_request_id.set("req-retry-9")
    try:
        with watching, _respond(httpx.ConnectError("connection reset"), _response()):
            await _client(max_retries=1).decide(STATE, SAFE_TO_RUN)
    finally:
        current_request_id.reset(token)

    failed = [c for kind, c in registry.seen
              if kind == "post_llm_response" and c.llm_error]
    assert failed and all(c.request_id == "req-retry-9" for c in failed)


class _Registry:
    """Stands in for the global hook registry and keeps what it was told."""

    def __init__(self):
        self.seen = []

    async def execute_hooks(self, hook_type, context, **kwargs):
        self.seen.append((hook_type.value, context))
        return context


def _watching_hooks():
    registry = _Registry()
    return registry, patch("agent_system.hooks.get_hook_registry", lambda: registry)


async def test_the_call_reaches_the_hooks_with_what_this_api_has():
    """A decision skips the agent's hook wiring, so it dispatches itself -- or the
    debugger never sees a whole class of calls (the bug tts.py names)."""
    registry, watching = _watching_hooks()
    with watching, _respond(_response()):
        await _client().decide(STATE, SAFE_TO_RUN, session_id="s-7")

    kinds = [kind for kind, _ in registry.seen]
    assert kinds == ["pre_llm_request", "post_llm_response"]
    request = registry.seen[0][1]
    assert request.llm_request_payload["questions"] == SAFE_TO_RUN
    assert request.llm_provider == "openrouter_decisions" and request.session_id == "s-7"
    answer = registry.seen[1][1]
    assert answer.llm_response_data["answers"] == {"safe_to_run": 0.05}
    # what TTS has no field for, and this API sends: the tokens, the cost, the backend
    assert answer.llm_usage == {"input_tokens": 384, "output_tokens": 22, "cost": 0.000016128}
    assert answer.metadata["served_by"] == "typesafe/jev-1.13-20260917"
    assert answer.llm_error is None and answer.llm_finish_reason == "stop"


async def test_the_dispatched_call_carries_the_request_it_belongs_to():
    """Load-bearing since context_usage_tracker counts agent-less calls
    (b9222431). Its queries filter on session_id first and fall back to a
    request_id PREFIX, so the id is what carries a decision made under one
    session into the sum of another -- the sub-agent case. Dropped here, the
    spend still reaches the live total and belongs to no run.

    An agent-less client has no context to inherit it from, so it reads the
    same contextvar the tool servers set.
    """
    from agent_system.tools.status import current_request_id

    registry, watching = _watching_hooks()
    token = current_request_id.set("req-abc-123")
    try:
        with watching, _respond(_response()):
            await _client().decide(STATE, SAFE_TO_RUN, session_id="s-8")
    finally:
        current_request_id.reset(token)

    assert [c.request_id for _, c in registry.seen] == ["req-abc-123", "req-abc-123"]


async def test_no_request_in_flight_is_an_empty_id_not_none():
    """A decision from a script has no run around it, and the contextvar then
    reads None -- it is declared with default=None, so nothing raises here and
    nothing warns either. None in a field typed `str` travels all the way into
    the tracker's row, where it is NULL rather than "belongs to no run"."""
    registry, watching = _watching_hooks()
    with watching, _respond(_response()):
        await _client().decide(STATE, SAFE_TO_RUN)

    ids = [c.request_id for _, c in registry.seen]
    assert ids == ["", ""] and all(i is not None for i in ids)


@pytest.mark.parametrize("fail, says", [
    (dict(payload={"model": "m", "answers": {}, "usage": {}}), "unanswered"),
    (dict(status=400, text="no"), "400"),
    (dict(text="<html>"), "no JSON"),
])
async def test_every_way_the_call_can_end_reaches_the_hooks(fail, says):
    """A request the debugger never sees an answer to is how calls went missing before."""
    registry, watching = _watching_hooks()
    with watching, _respond(_response(**fail)):
        with pytest.raises(DecisionsError):
            await _client().decide(STATE, SAFE_TO_RUN)

    kinds = [kind for kind, _ in registry.seen]
    assert kinds[0] == "pre_llm_request" and kinds[-1] == "post_llm_response"
    ended = registry.seen[-1][1]
    assert says in ended.llm_error and ended.llm_finish_reason == "error"


async def test_an_answer_refused_after_it_was_billed_still_says_what_it_cost():
    """The call was billed before this client refused the answer: the error
    carries the usage, and so does the hook's error row -- the usage tracker
    books a failure only then, and the decision tool adds it to its total."""
    billed = {"input_tokens": 300, "output_tokens": 0, "cost": 1.2e-05}
    registry, watching = _watching_hooks()
    for answers, says in (({}, "unanswered"),
                          ({"safe_to_run": {"type": "vibes", "vibes": 1}}, "no usable value")):
        with watching, _respond(_response(payload={"model": "m", "answers": answers, "usage": billed})):
            with pytest.raises(DecisionsError, match=says) as refused:
                await _client().decide(STATE, SAFE_TO_RUN)
        assert refused.value.usage == billed, says
        assert registry.seen[-1][1].llm_usage == billed and registry.seen[-1][1].llm_error

    # nothing to book: a refused request was never answered, and an answer
    # without a usage block says nothing about what it cost
    for ends in (_response(status=400, text="no"),
                 _response(payload={"model": "m", "answers": {}})):
        with watching, _respond(ends):
            with pytest.raises(DecisionsError) as failed:
                await _client().decide(STATE, SAFE_TO_RUN)
        assert failed.value.usage is None and not registry.seen[-1][1].llm_usage


async def test_a_cancel_reaches_the_hooks_too():
    """The user's cancel ends the call -- and the hooks are told, not left hanging."""
    registry, watching = _watching_hooks()
    token = CancellationToken("req-4")
    token.cancel()
    with watching, _respond(_response()):
        with pytest.raises(asyncio.CancelledError):
            await _client().decide(STATE, SAFE_TO_RUN, cancellation_token=token)

    kinds = [kind for kind, _ in registry.seen]
    assert kinds == ["pre_llm_request", "post_llm_response"]
    assert "CancelledError" in registry.seen[-1][1].llm_error


async def test_a_hook_that_throws_cannot_break_a_decision(caplog):
    """And it says so once, above DEBUG: this exact silence hid a bug in the TTS clients.

    The warning comes from agent_system.llm.hook_notify, which both this
    client and the TTS clients dispatch through -- one place to repair, and
    one place where the silence could come back.
    """
    from agent_system.llm import hook_notify
    hook_notify._reported_failures.clear()

    class _Broken:
        async def execute_hooks(self, *args, **kwargs):
            raise ImportError("the registry moved")

    with patch("agent_system.hooks.get_hook_registry", lambda: _Broken()), _respond(_response()):
        with caplog.at_level("WARNING"):
            result = await _client().decide(STATE, SAFE_TO_RUN)

    assert result["safe_to_run"].value == 0.05
    assert any("hooks are NOT being dispatched" in r.getMessage()
               for r in caplog.records if r.levelname == "WARNING")


async def test_a_dead_dispatch_is_reported_once_and_then_stays_quiet(caplog):
    """Both halves matter, and neither was pinned before the dispatch became
    shared: above DEBUG so it is findable at all, and ONCE so a run of many
    decisions does not bury the log under the same line."""
    from agent_system.llm import hook_notify
    hook_notify._reported_failures.clear()

    class _Broken:
        async def execute_hooks(self, *args, **kwargs):
            raise ImportError("the registry moved")

    with patch("agent_system.hooks.get_hook_registry", lambda: _Broken()):
        with caplog.at_level("DEBUG"):
            with _respond(_response(), _response()):
                await _client().decide(STATE, SAFE_TO_RUN)
                await _client().decide(STATE, SAFE_TO_RUN)

    warnings = [r for r in caplog.records if r.levelno >= 30]
    # Two calls, two phases each: four dispatches, two distinct markers.
    assert len(warnings) == 2, [r.getMessage()[:60] for r in warnings]
    assert any("hook error" in r.getMessage() for r in caplog.records if r.levelno < 30), (
        "the repeats vanished entirely instead of dropping to DEBUG")


async def test_every_dispatch_says_there_is_no_agent(caplog):
    """context_usage_tracker counts a call as agent-less spend exactly when
    this field is None (b9222431); on a chat call the same hook fires WITH an
    agent, and counting those would book every chat call twice."""
    registry, watching = _watching_hooks()
    with watching, _respond(_response()):
        await _client().decide(STATE, SAFE_TO_RUN, session_id="s-9")

    assert registry.seen and all(c.agent is None for _, c in registry.seen)


async def test_a_busy_endpoint_is_tried_again(monkeypatch):
    waited = []
    real_sleep = asyncio.sleep  # the patch must not call itself
    monkeypatch.setattr(asyncio, "sleep", lambda delay: (waited.append(delay), real_sleep(0))[1])
    sent = []
    with _respond(_response(status=429, text="rate limited"),
                  _response(status=503, text="upstream"), _response(), record=sent):
        result = await _client(max_retries=2).decide(STATE, SAFE_TO_RUN)

    assert len(sent) == 3 and result["safe_to_run"].value == 0.05
    assert waited == [2.0, 4.0], "the wait between attempts does not grow"


@pytest.mark.parametrize("status", [520, 529])
async def test_a_transient_status_is_tried_again(monkeypatch, status):
    """520: the endpoint sits behind Cloudflare, which answers it when the
    origin misbehaves -- transient, and it killed a whole fan-out once because
    the client raised on it instead of trying again. 529: TypeSafe's reference
    names it (overloaded) beside 429 as the one to retry with backoff."""
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: real_sleep(0))
    sent = []
    with _respond(_response(status=status, text=f'{{"error":{{"code":{status}}}}}'),
                  _response(), record=sent):
        result = await _client(max_retries=2).decide(STATE, SAFE_TO_RUN)

    assert len(sent) == 2, f"the {status} was not tried again"
    assert result["safe_to_run"].value == 0.05


async def test_a_state_the_endpoint_cannot_take_is_refused():
    """A number is not content: the 400 would name the field, not the mistake."""
    sent = []
    with _respond(_response(), record=sent):
        with pytest.raises(ValueError, match="not int"):
            await _client().decide(42, SAFE_TO_RUN)
    assert sent == []


async def test_a_cancel_during_the_wait_between_attempts_ends_the_call():
    """Cancelled while the client is waiting to try again: that must not sit out the delay."""
    token = CancellationToken("req-3")
    waiting = asyncio.Event()
    real_sleep = asyncio.sleep

    async def watched_sleep(delay):
        if delay >= 1:  # the backoff, not an internal yield
            waiting.set()
            await real_sleep(30)
        await real_sleep(0)

    with _respond(_response(status=429, text="rate limited"), _response()):
        with patch.object(asyncio, "sleep", watched_sleep):
            call = asyncio.ensure_future(
                _client(max_retries=1).decide(STATE, SAFE_TO_RUN, cancellation_token=token))
            await waiting.wait()
            token.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(call, timeout=5)


async def test_a_cancelled_run_sends_nothing():
    token = CancellationToken("req-1")
    token.cancel()
    sent = []
    with _respond(_response(), record=sent):
        with pytest.raises(asyncio.CancelledError):
            await _client().decide(STATE, SAFE_TO_RUN, cancellation_token=token)
    assert sent == [], "the request went out although the run was already cancelled"


async def test_a_cancel_in_flight_ends_the_call():
    """The user cancels while the endpoint is thinking: that is a cancel, not a failure."""
    token = CancellationToken("req-2")
    started = asyncio.Event()

    async def slow_post(self, url, json=None, headers=None):
        started.set()
        await asyncio.sleep(30)  # only the cancel can end this

    with patch.object(httpx.AsyncClient, "post", slow_post):
        call = asyncio.ensure_future(_client().decide(STATE, SAFE_TO_RUN, cancellation_token=token))
        await started.wait()
        token.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(call, timeout=5)


def _certificate_failure() -> httpx.ConnectError:
    """A certificate that failed verification, as httpcore raises it from the handshake."""
    import ssl

    cert = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    try:
        raise httpx.ConnectError(str(cert)) from cert
    except httpx.ConnectError as wrapped:
        return wrapped


async def test_a_bad_record_mac_is_tried_again(monkeypatch):
    """httpcore passes an ssl.SSLError on an open connection through raw, no httpx error."""
    import ssl

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: real_sleep(0))
    sent = []
    with _respond(ssl.SSLError(1, "bad record mac"), _response(), record=sent):
        result = await _client(max_retries=1).decide(STATE, SAFE_TO_RUN)
    assert len(sent) == 2 and result["safe_to_run"].value == 0.05


async def test_a_failed_certificate_is_not_tried_again():
    sent = []
    with _respond(_certificate_failure(), _response(), record=sent):
        with pytest.raises(DecisionsError, match="CERTIFICATE_VERIFY_FAILED"):
            await _client(max_retries=2).decide(STATE, SAFE_TO_RUN)
    assert len(sent) == 1


_ACT = {"act": {"type": "choice", "instructions": "?", "criteria": {True: "do it", "wait": "not yet"}}}
_URGENCY = {"urgency": {"type": "score", "instructions": "?", "criteria": ["low", "mid", "high"]}}


@pytest.mark.parametrize("questions, answer, value", [
    (SAFE_TO_RUN, {"type": "noul", "noul": "0.25"}, 0.25),
    (SAFE_TO_RUN, {"type": "noul", "noul": 1}, 1.0),
    (SAFE_TO_RUN, {"type": "noul", "noul": 97}, None),
    (SAFE_TO_RUN, {"type": "noul", "noul": "very likely"}, None),
    (SAFE_TO_RUN, {"type": "noul", "noul": True}, None),
    (SAFE_TO_RUN, {"type": "noul", "noul": float("nan")}, None),
    (SAFE_TO_RUN, {"type": "score", "score": 0.5}, None),
    (SAFE_TO_RUN, {"type": ["noul"], "noul": 0.5}, None),
    (_ACT, {"type": "choice", "choice": "wait"}, "wait"),
    (_ACT, {"type": "choice", "choice": "true"}, "true"),
    (_ACT, {"type": "choice", "choice": "delete everything"}, None),
    (_URGENCY, {"type": "score", "score": 1.99}, 1.99),
    (_URGENCY, {"type": "score", "score": 3}, None),
])
async def test_an_answer_counts_only_when_it_answers_the_question(questions, answer, value):
    """A caller compares it with a threshold or acts on the option: neither may get what was not on offer."""
    [name] = questions
    body = json.dumps({"model": "m", "answers": {name: answer}, "usage": {"cost": 0.5}})
    with _respond(_response(text=body)):
        if value is not None:
            result = await _client().decide(STATE, questions)
            assert result[name].value == value and type(result[name].value) is type(value)
        else:
            with pytest.raises(DecisionsError, match="no usable value") as refused:
                await _client().decide(STATE, questions)
            assert refused.value.usage["cost"] == 0.5


async def test_an_error_in_a_200_body_is_told():
    with _respond(_response(payload={"error": {"message": "model is loading"}})):
        with pytest.raises(DecisionsError, match="model is loading"):
            await _client().decide(STATE, SAFE_TO_RUN)


async def test_an_answer_nobody_asked_for_is_left_out():
    answers = {"extra": {"type": "noul", "noul": 1}, **{name: {"type": "noul", "noul": 0.5} for name in SAFE_TO_RUN}}
    with _respond(_response(payload={"model": "m", "answers": answers})):
        assert list((await _client().decide(STATE, SAFE_TO_RUN)).answers) == list(SAFE_TO_RUN)


async def test_the_entry_s_timeout_and_tls_setting_reach_the_connection(monkeypatch):
    connections = []
    connect = httpx.AsyncClient.__init__

    def init(self, **kwargs):
        connections.append(kwargs)
        connect(self, **kwargs)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    with _respond(httpx.ReadTimeout("")), pytest.raises(DecisionsError, match="ReadTimeout"):
        await _client(request_timeout=42, ssl_verify=False).decide(STATE, SAFE_TO_RUN)
    [connection] = connections
    assert connection["timeout"] == 42 and connection["verify"].verify_mode == ssl.CERT_NONE
