"""Client for the System One wire -- a questionnaire, not a conversation.

A decision model answers named questions about a piece of content with typed answers and their
probabilities. There is no message list and no prose, so this is no ``LLMClient``; like the speech
clients it has a contract of its own::

    POST <url>
    {"model": ..., "state": <str|dict|list>, "questions": {<name>: {...}}}
    -> {"model", "answers": {<name>: {...}}, "usage": {"input_tokens", "output_tokens"}}

    OpenRouter  /api/alpha/decisions or /api/v1/systemone: also id, provider and usage.cost
    TypeSafe    https://api.typesafe.ai/v1/systemone
    laya-serve  /v1/systemone: also answer_confidence, action and routing, which are left alone;
                model is always "laya-rl-agent"
    Ollama      /v1/systemone from 0.35 on; bodies up to 64 KiB

What differs per host is data (``Host``). A question has a type, instructions and criteria, and the shape
of the criteria differs per type:

    noul    a probability; criteria {"true": ..., "false": ...}, optional
    choice  one named option; criteria {option: what it means}
    score   a point on an ordered scale; criteria [lowest, ..., highest]

An answer without a ``cost`` leaves the cost None -- unknown, not free -- except on a host that never bills.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import partial
from typing import Any, Mapping, Optional, Sequence, Union

import httpx

from agent_system.llm import hook_notify
from plugins.llm_common.agentless import AgentlessRequest, json_object, named, refusal
from plugins.llm_common.api_keys import resolve_api_key
from plugins.llm_common.network_errors import NETWORK_ERRORS

#: What a question's ``type`` may be; the field of the answer that decides has the same name.
_TYPES = ("choice", "noul", "score")

State = Union[str, Mapping[str, Any], Sequence[Any]]


@dataclass(frozen=True)
class Host:
    """What one host of the wire needs that the others do not."""

    #: The name in the manifest's ``provides_decisions``; the hooks and the tracker book a call under it.
    provider: str
    #: The whole default endpoint; nothing is appended to it.
    url: str
    #: Whether its reference documents ``session_id``, OpenRouter's grouping of its own logs.
    takes_session_id: bool
    #: Never bills, so an answer without a cost costs 0.
    free: bool = False


OPENROUTER = Host("openrouter_decisions", "https://openrouter.ai/api/alpha/decisions", True)
#: TypeSafe's own endpoint; a local laya-serve is this host with the url of its machine.
SYSTEM_ONE = Host("systemone_decisions", "https://api.typesafe.ai/v1/systemone", False)
OLLAMA = Host("ollama_decisions", "http://127.0.0.1:11434/v1/systemone", False, free=True)


@dataclass(frozen=True)
class Answer:
    """One question's answer.

    ``value`` is the field that decides: the probability, the chosen option, or the point on the scale.
    ``confidence`` and ``probabilities`` are optional in the schema and may be None.
    """

    name: str
    type: str
    value: Union[float, str]
    confidence: Optional[float] = None
    probabilities: Optional[dict] = None
    legend: Optional[dict] = None


@dataclass(frozen=True)
class DecisionsResult:
    answers: dict[str, Answer]
    model: str
    provider: Optional[str]
    id: Optional[str]
    input_tokens: int
    output_tokens: int
    #: As the API reports it; 0 on a host that never bills, None when the answer said nothing.
    cost: Optional[float]
    duration_ms: float

    def __getitem__(self, name: str) -> Answer:
        return self.answers[name]


class DecisionsError(RuntimeError):
    """The endpoint refused the request, could not be reached, or gave an answer that cannot be used.

    Such an answer was billed all the same: ``usage`` is what it said it cost
    (``{"input_tokens", "output_tokens", "cost"}``), else None.
    """

    def __init__(self, message: str, usage: Optional[dict] = None) -> None:
        super().__init__(message)
        self.usage = usage


def _value(question: Mapping[str, Any], answer: Any) -> Union[float, str, None]:
    """What *answer* decides, or None when it is no answer to *question*."""
    kind = question["type"]
    if not isinstance(answer, Mapping) or answer.get("type") != kind:
        return None
    value = answer.get(kind)
    if kind == "choice":
        # The options as the endpoint read them: YAML makes booleans of an unquoted yes and no.
        offered = {option if isinstance(option, str) else json.dumps(option) for option in question["criteria"]}
        return value if isinstance(value, str) and value in offered else None
    try:
        number = float(value) if not isinstance(value, bool) else math.nan
    except (OverflowError, TypeError, ValueError):
        return None
    highest = 1 if kind == "noul" else len(question["criteria"]) - 1
    return number if 0 <= number <= highest else None


class DecisionsClient:
    def __init__(
        self,
        model: str,
        api_key: Optional[str] = None,
        url: Optional[str] = None,
        request_timeout: int = 60,
        max_retries: int = 2,
        host: Host = OPENROUTER,
        ssl_verify: Optional[bool] = None,
    ) -> None:
        self.host = host
        self.url = url or host.url
        # The key follows the host of the url called. A local endpoint gets none unless the config names one.
        self.api_key, _ = resolve_api_key(api_key, self.url, default_base_url=host.url,
                                          provider=host.provider, local_fallback=False)
        self.model = model
        self.request_timeout = request_timeout
        self.max_retries = max(0, max_retries)
        self._ssl_verify = ssl_verify

    # ------------------------------------------------------------------ checks

    @staticmethod
    def check_questions(questions: Mapping[str, Mapping[str, Any]]) -> None:
        """Refuse a questionnaire before it is sent; ``ValueError`` says what is wrong with it.

        ``type``, ``instructions`` and the shape of the criteria are the endpoint's rules. That a choice or a
        scale has at least two options is this client's: with one it asks nothing.
        """
        if not questions:
            raise ValueError("A decisions request needs at least one question")
        for name, question in questions.items():
            if not isinstance(question, Mapping):
                raise ValueError(f"Question {name!r} must be a mapping, not {type(question).__name__}")
            kind = question.get("type")
            if kind not in _TYPES:
                raise ValueError(
                    f"Question {name!r} has type {kind!r}; the endpoint knows "
                    f"{', '.join(_TYPES)}")
            if not question.get("instructions"):
                raise ValueError(f"Question {name!r} has no instructions -- the model is told nothing to decide")
            criteria = question.get("criteria")
            if kind == "score":
                if not isinstance(criteria, Sequence) or isinstance(criteria, (str, bytes)) or len(criteria) < 2:
                    raise ValueError(
                        f"Question {name!r} is a score: criteria must be an ordered list of at least two "
                        f"levels (lowest first), not {type(criteria).__name__}")
            elif kind == "choice":
                if not isinstance(criteria, Mapping) or len(criteria) < 2:
                    raise ValueError(
                        f"Question {name!r} is a choice: criteria must be a mapping of at least two "
                        f"options to what each one means, not {type(criteria).__name__}")
            elif criteria is not None and not isinstance(criteria, Mapping):
                raise ValueError(
                    f"Question {name!r} is a noul: criteria is optional, but when given it is a "
                    f"mapping (OpenRouter's example names 'true' and 'false'), not "
                    f"{type(criteria).__name__}")

    # ------------------------------------------------------------------- call

    async def decide(
        self,
        state: State,
        questions: Mapping[str, Mapping[str, Any]],
        *,
        cancellation_token: Any = None,
        session_id: Optional[str] = None,
    ) -> DecisionsResult:
        """Answer ``questions`` about ``state``: a text, or a JSON object when the parts have names.

        ``session_id`` groups the call in the hooks, and in OpenRouter's own log; the model never sees it.
        """
        self.check_questions(questions)
        if isinstance(state, (bytes, bytearray)) or not isinstance(state, (str, Mapping, Sequence)):
            raise ValueError(
                f"A decisions state is text, an object or an array -- not {type(state).__name__} "
                f"(the endpoint answers 400, and the number that reaches it is nobody's content)")
        if len(state) == 0:
            raise ValueError("A decisions request needs a state -- the content to judge")

        payload: dict[str, Any] = {"model": self.model, "state": state, "questions": dict(questions)}
        if session_id and self.host.takes_session_id:
            payload["session_id"] = session_id
        headers = {"Content-Type": "application/json"}
        if self.api_key:  # a local endpoint without a configured key gets none
            headers["Authorization"] = f"Bearer {self.api_key}"
        async with AgentlessRequest(self.host.provider, self.model, self.url, payload,
                                    partial(_notify_request, session_id=session_id),
                                    partial(_notify_response, session_id=session_id)) as request:
            try:
                response = await request.post(json=payload, headers=headers, timeout=self.request_timeout,
                                              ssl_verify=self._ssl_verify, retries=self.max_retries,
                                              cancellation_token=cancellation_token)
            except NETWORK_ERRORS as error:
                raise DecisionsError(f"Decisions call failed: {named(error)} -- model={self.model}") from error
            if not response.is_success:
                raise DecisionsError(f"Decisions API error: {refusal(response)} -- model={self.model}")
            result = self._to_result(response, request, questions)
            await request.end(
                served_by=result.model,
                usage={"input_tokens": result.input_tokens, "output_tokens": result.output_tokens,
                       "cost": result.cost},
                data={"answers": {name: answer.value for name, answer in result.answers.items()}})
            return result

    # ----------------------------------------------------------------- answers

    def _to_result(self, response: httpx.Response, request: AgentlessRequest,
                   questions: Mapping[str, Mapping[str, Any]]) -> DecisionsResult:
        try:
            data = json_object(response)
        except ValueError as error:
            raise DecisionsError(f"Decisions API {error} -- model={self.model}") from error
        usage = data.get("usage") or {}
        try:
            input_tokens = int(usage.get("input_tokens") or 0)
            output_tokens = int(usage.get("output_tokens") or 0)
            cost = None if usage.get("cost") is None else float(usage["cost"])
            if cost is None and self.host.free:
                cost = 0.0
        except (AttributeError, TypeError, ValueError) as e:
            raise DecisionsError(f"Decisions API answered a usage this client cannot read "
                                 f"({str(usage)[:200]}) -- model={self.model}") from e
        billed = ({"input_tokens": input_tokens, "output_tokens": output_tokens, "cost": cost}
                  if usage else None)
        received = data.get("answers") or {}
        if data.get("error") and not received:
            raise DecisionsError(f"Decisions API error: {str(data['error'])[:500]} -- model={self.model}", usage=billed)
        if not isinstance(received, Mapping):
            raise DecisionsError(f"Decisions API answered {type(received).__name__} where the answers object "
                                 f"belongs ({str(received)[:200]}) -- model={self.model}", usage=billed)
        answers = {}
        for name, question in questions.items():
            if name not in received:
                continue
            answer = received[name]
            value = _value(question, answer)
            if value is None:
                raise DecisionsError(f"Decisions answer {name!r} has no usable value for a {question['type']} "
                                     f"question ({str(answer)[:200]}) -- model={self.model}", usage=billed)
            answers[name] = Answer(
                name=name, type=question["type"], value=value,
                confidence=answer.get("confidence"),
                probabilities=answer.get("probabilities"),
                legend=answer.get("legend"),
            )
        unanswered = [name for name in questions if name not in answers]
        if unanswered:
            raise DecisionsError(
                f"Decisions API left {', '.join(sorted(unanswered))} unanswered "
                f"(answered: {', '.join(sorted(answers)) or 'nothing'}) -- model={self.model}", usage=billed)
        return DecisionsResult(
            answers=answers,
            # the one served: an alias resolves to a dated version, which the cost belongs to
            model=data.get("model") or self.model,
            provider=data.get("provider"),
            id=data.get("id"),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
            duration_ms=request.elapsed_ms,
        )


# --------------------------------------------------------------------- hooks


async def _notify_request(*, provider: str, model: str, url: str, payload: dict,
                          session_id: Optional[str] = None) -> None:
    await hook_notify.notify_request(
        provider=provider, model=model, url=url, payload=payload,
        session_id=session_id or "")


async def _notify_response(*, provider: str, model: str, url: str, duration_ms: float,
                           data: Optional[dict] = None, usage: Optional[dict] = None,
                           served_by: Optional[str] = None, session_id: Optional[str] = None,
                           error: Optional[str] = None, finish_reason: Optional[str] = None) -> None:
    await hook_notify.notify_response(
        provider=provider, model=model, url=url, duration_ms=duration_ms,
        response_data=data, usage=usage, session_id=session_id or "",
        error=error, finish_reason=finish_reason,
        # where the debugger reads the backend a gateway routed to
        metadata={"served_by": served_by})
