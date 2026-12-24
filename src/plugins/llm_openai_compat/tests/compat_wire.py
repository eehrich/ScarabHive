"""A scripted wire under the clients of this plugin. Everything above the socket is the real path."""
from __future__ import annotations

import json
import random
from contextlib import contextmanager
from typing import Any, Iterator, Union

import httpx
import pytest

from agent_system.config.models.llm import ModelCapabilitiesConfig
from agent_system.llm.models import LLMClient
from plugins.llm_common import transport
from plugins.llm_openai_compat import openrouter_routing, responses_request
from plugins.llm_openai_compat.httpx_client import HTTPXOpenAIClient
from plugins.llm_openai_compat.openai_responses_client import OpenAIResponsesClient

OPENROUTER = "https://openrouter.ai/api/v1"

#: What each answer here cost, as every client reports it.
USAGE = {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6}

#: A dict is a JSON body, a list the events of a stream, an exception what the transport raises.
Answer = Union[dict, list, Exception, httpx.Response]


def refused(status: int, said: Any = "no", **headers: str) -> httpx.Response:
    """A refusal; *said* is its body, or the message of a gateway's error object."""
    body = said if isinstance(said, dict) else {"error": {"code": status, "message": said}}
    return httpx.Response(status, json=body, headers={name.replace("_", "-"): value for name, value in headers.items()})


def chat_answer(content: Any = "ok", finish_reason: Any = "stop", *, native: Any = None, **message: Any) -> dict:
    """A whole answer of Chat Completions."""
    return {"choices": [{"index": 0, "message": {"role": "assistant", "content": content, **message},
                         "finish_reason": finish_reason, **({"native_finish_reason": native} if native else {})}],
            "usage": dict(USAGE)}


def chat_events(content: str = "ok", finish_reason: Any = "stop", **delta: Any) -> list:
    """The same as a stream."""
    return [{"choices": [{"index": 0, "delta": {"content": content, **delta}}]},
            {"choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}], "usage": dict(USAGE)}, "[DONE]"]


def message_item(text: str = "ok") -> dict:
    return {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": text}]}


def responses_answer(*output: dict, **body: Any) -> dict:
    """A whole answer of the Responses API; without *output* it says "ok"."""
    return {"status": "completed", "output": list(output) or [message_item()],
            "usage": {"input_tokens": 5, "output_tokens": 1, "total_tokens": 6}, **body}


class Route:
    """One of the two APIs: its client, and an answer in its format."""

    def __init__(self, name: str) -> None:
        self.chats = name == "chat"

    def client(self, streaming: bool = False, **fields: Any) -> LLMClient:
        """*streaming*: whether its entry allows it. The chat client then streams a whole answer, too."""
        fields = {"model": "vendor/model", "api_key": "k", "base_url": OPENROUTER, "max_retries": 2,
                  "retry_backoff": 1.0, "capabilities": ModelCapabilitiesConfig(streaming=streaming), **fields}
        return HTTPXOpenAIClient(**fields) if self.chats else OpenAIResponsesClient(**fields)

    def ok(self, streaming: bool = False, text: str = "ok", **said: Any) -> Answer:
        """The answer *text*; what the gateway *said* beside it stands in a stream's last event."""
        if self.chats:
            if not streaming:
                return {**chat_answer(text), **said}
            first, last, done = chat_events(text)
            return [first, {**last, **said}, done]
        answer = responses_answer(message_item(text), **said)
        return [self.piece(text), {"type": "response.completed", "response": answer}] if streaming else answer

    def piece(self, text: str) -> dict[str, Any]:
        """The event that brings *text*."""
        return chat_events(text)[0] if self.chats else {"type": "response.output_text.delta", "delta": text}


class Wire:
    """Each request takes the next of the *answers*, the last one repeats."""

    def __init__(self, *answers: Answer) -> None:
        self.answers = list(answers)
        #: The bodies as they were sent: a refusal changes the dict they came from.
        self.bodies: list[dict[str, Any]] = []
        self.requests: list[httpx.Request] = []
        self.slept: list[float] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        self.bodies.append(json.loads(request.content))
        answer = self.answers[min(len(self.bodies), len(self.answers)) - 1]
        if isinstance(answer, Exception):
            raise answer
        if isinstance(answer, httpx.Response):
            return httpx.Response(answer.status_code, headers=answer.headers, content=answer.content)
        if isinstance(answer, list):
            events = [event if isinstance(event, str) else json.dumps(event) for event in answer]
            return httpx.Response(200, headers={"content-type": "text/event-stream"},
                                  content="".join(f"data: {event}\n\n" for event in events).encode())
        return httpx.Response(200, json=answer)

    @property
    def sent(self) -> dict[str, Any]:
        """The body of the only request."""
        [body] = self.bodies
        return body


@contextmanager
def scripted(*answers: Answer) -> Iterator[Wire]:
    """*answers* in the place of the network. No proxy, no catalogue of the gateway, and waits that only count."""
    wire = Wire(*answers)

    async def sleep(client: LLMClient, seconds: float, token: Any = None) -> None:
        wire.slept.append(seconds)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(transport, "getproxies", dict)
        patch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(wire))
        patch.setattr(openrouter_routing, "_provider_slugs", {"Alpha Cloud": "alpha", "Beta Cloud": "beta"})
        patch.setattr(openrouter_routing, "_provider_slugs_loaded_at", float("inf"))
        patch.setattr(responses_request, "_model_ids", {})
        patch.setattr(responses_request, "_model_ids_loaded_at", float("inf"))
        patch.setattr(responses_request, "_newest_refused_until", {})
        patch.setattr(LLMClient, "_cancellable_sleep", sleep)
        patch.setattr(random, "uniform", lambda low, high: low)
        yield wire
