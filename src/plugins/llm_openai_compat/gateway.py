"""A chat request to an OpenAI-compatible endpoint, which may be a gateway: what a refusal changes in it, and its attempts.

A gateway (OpenRouter) stands before several backends. The request names the one that holds the run's prompt cache, and
when that one fails or refuses, the next attempt leaves the choice to the gateway.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Optional

import httpx

from agent_system.utils.reasoning_artifacts import BINDING_REFUSAL
from plugins.llm_common.answers import AnswerFailed
from plugins.llm_common.attempts import Attempts
from plugins.llm_common.errors import status_of
from plugins.llm_common.http_status import error_words

from . import openrouter_routing
from .openrouter_routing import is_price_wish_refusal, routing_on_the_wire, run_backend

__all__ = ["GatewayAttempts", "GatewayRequest", "HTTPXTimeoutConfig", "refuses_reasoning"]

logger = logging.getLogger(__name__)

#: Refusals of a replayed reasoning item that no longer verifies: it was damaged, signed by another backend or model,
#: or the history before it was edited.
_REASONING_REFUSED = re.compile(
    r"invalid_encrypted_content|encrypted reasoning|produced under a different model|" + re.escape(BINDING_REFUSAL)
    + r"|encrypted content.*(?:rs_|reasoning|could not be)|(?:rs_|reasoning).*encrypted content", re.IGNORECASE | re.DOTALL)


@dataclass
class HTTPXTimeoutConfig:
    """How long a request may wait for each step, in seconds."""

    connect: float = 30.0  # the TLS handshake included
    read: float = 180.0  # for the answer, and between two pieces of it
    write: float = 10.0
    pool: float = 5.0

    def for_httpx(self) -> httpx.Timeout:
        return httpx.Timeout(connect=self.connect, read=self.read, write=self.write, pool=self.pool)


def refuses_reasoning(text: str) -> bool:
    """Whether the refusal *text* objects to the reasoning the request replays."""
    return bool(_REASONING_REFUSED.search(text))


class GatewayRequest:
    """The *body* of one request, and what a refusal still changes in it.

    It belongs to the request: the client serves parallel runs. *messages* are the session's own, so that reasoning no
    backend takes back leaves the session, too.
    """

    def __init__(self, client: Any, messages: list, body: dict[str, Any]) -> None:
        self.client = client
        self.messages = messages
        self.body = body
        #: What the current attempt has brought so far.
        self.answer: Any = None
        self.pinned = False
        self._routing: Optional[dict] = None
        self._price_wish = True

    def new_answer(self) -> Any:
        self.answer = self.client.new_answer()
        return self.answer

    async def route(self) -> None:
        """Pin the backend that holds the run's prompt cache. Any other host would refuse the gateway's own field."""
        client = self.client
        if not client._is_openrouter:
            return
        self._routing = await openrouter_routing.routing_pinned_to_last_backend(
            client.provider_routing, self.messages, client.base_url, client._verify, model=client.model,
            recent_backend=client.recent_backend())
        self.pinned = self._routing is not client.provider_routing
        self._put_routing()

    def _put_routing(self) -> None:
        self.body.pop("provider", None)
        if routing := routing_on_the_wire(self._routing, self._price_wish):
            self.body["provider"] = routing

    def release_pin(self) -> bool:
        """Leave the backend to the entry's routing again: the pinned one alone can have failed. Whether one was."""
        if not self.pinned:
            return False
        self.pinned = False
        client = self.client
        if run_backend(self.messages, client.model) in (None, client.recent_backend()):
            client.forget_backend()
        self._routing = client.provider_routing
        self._put_routing()
        logger.info("Provider pin released after a refusal (model=%s)", client.model)
        return True

    async def heal(self, status: Optional[int], text: str) -> str:
        """Change what the refusal *text* objects to. Names the change; "" when there is none left to try.

        Each change is made once, so the attempts it brings need no other limit.
        """
        if status == 429:
            if tier := self.body.pop("service_tier", None):  # its queue may be the full one
                return f"service tier {tier!r} dropped"
            return "provider pin released" if self.release_pin() else ""
        if healed := await self.heal_reasoning(status, text):
            return healed
        if status == 404 and self.release_pin():
            return "provider pin released"
        # After the pin: another backend may take the request at that price.
        if self._price_wish and "provider" in self.body and is_price_wish_refusal(
                self.client.provider_routing, status, text):
            self._price_wish = False
            self._put_routing()
            return "preferred_max_price dropped"
        return ""

    async def heal_reasoning(self, status: Optional[int], text: str) -> str:
        """:meth:`heal` for a refusal of the reasoning the request replays."""
        return ""

    def report_fields(self) -> dict[str, Any]:
        """What each report of this request says besides its end."""
        routing = getattr(self.answer, "routing", None)
        return {"provider_pinned": self.pinned, **({"routing": routing} if routing else {})}


class GatewayAttempts(Attempts):
    """The attempts of *request*. One after a refusal that changed it goes out at once and costs no retry."""

    def __init__(self, request: GatewayRequest, *args: Any, **limits: Any) -> None:
        super().__init__(*args, **limits)
        self.request = request

    async def after_error(self, error: Exception) -> None:
        said_upstream = not isinstance(error, AnswerFailed) or error.upstream  # else it may quote the model
        if not (said_upstream and await self._healed(status_of(error), str(error))):
            await super().after_error(error)

    async def after_answer(self, answer: Any) -> bool:
        """A refusal inside a 200."""
        if not (failure := answer.failure):
            return False
        code, said = _read_failure(failure)
        return await self._healed(code, said)

    async def _healed(self, status: Optional[int], text: str) -> bool:
        if not (change := await self.request.heal(status, text)):
            return False
        await self.again(f"Refused ({status or 'in the answer'}), {change}", 0.0, detail=text, counted=False)
        return True

    def pause(self, error: Exception) -> float:
        # What never reached the gateway or came malformed from the model says nothing about the backend.
        blameless = isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)) or "malformed" in str(error).lower()
        return 0.0 if not blameless and self.request.release_pin() else super().pause(error)

    def reported(self, answer: Any) -> dict[str, Any]:
        return {"response_data": answer.body} if answer.body is not None else {}


def _read_failure(failure: Any) -> tuple[Optional[int], str]:
    """Status and words of the error in a 200."""
    if not isinstance(failure, dict):
        return None, str(failure)
    code = re.search(r"(?<!\d)[45]\d\d(?!\d)", str(failure.get("code") or ""))
    return int(code[0]) if code else None, " ".join(
        str(part) for part in (failure.get("code"), failure.get("type"), error_words(failure)) if part)
