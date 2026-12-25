"""Gemini over plain httpx: ``generateContent`` of the REST API."""
from __future__ import annotations

import json
from contextlib import aclosing
from typing import Any, AsyncIterator, Optional

import httpx

from agent_system.llm.tls import httpx_verify
from plugins.llm_common.answers import AnswerFailed
from plugins.llm_common.api_keys import shown_url
from plugins.llm_common.streams import read_events
from plugins.llm_common.transport import open_answer

from .gemini_chat import GeminiChat
from .gemini_rest import generate_url

#: How much of a body that is no answer an error quotes.
_QUOTED = 5000


class GeminiClient(GeminiChat):
    """Gemini over its REST API."""

    PROVIDER = "gemini"

    def __init__(self, *args: Any, httpx_timeouts: Optional[dict[str, float]] = None, **kwargs: Any) -> None:
        super().__init__(*args, httpx_timeouts=httpx_timeouts, **kwargs)
        self.timeouts = httpx.Timeout(**{"connect": 10.0, "write": 10.0, "pool": 5.0, **(httpx_timeouts or {}),
                                         "read": self.read_timeout})

    def _shown_url(self, streaming: bool) -> str:
        return generate_url(shown_url(self.base_url), self.model, streaming)

    async def _pieces(self, body: dict[str, Any], cancellation_token, streaming: bool) -> AsyncIterator[dict[str, Any]]:
        # The key in a header: httpx logs the URL of every request.
        async with open_answer(
                generate_url(self.base_url, self.model, streaming), cancellation_token, timeout=self.timeouts,
                verify=httpx_verify(self.verify), json=body, params={"alt": "sse"} if streaming else None,
                headers={"x-goog-api-key": self.api_key}) as response:
            async with aclosing(read_events(response, cancellation_token)) as events:
                async for event in events:
                    if event == "[DONE]":  # a gateway's
                        break
                    yield self._piece(event)

    def _piece(self, event: str) -> dict[str, Any]:
        """What *event* holds; raises for an error Google sends in a 200."""
        try:
            data = json.loads(event)
        except ValueError:
            data = None
        names = {"provider": self.PROVIDER, "model": self.model}
        if not isinstance(data, dict):
            raise AnswerFailed(f"unreadable answer: {event[:_QUOTED]}", **names)
        if error := data.get("error"):
            code = error.get("code") if isinstance(error, dict) else None
            raise AnswerFailed(event[:_QUOTED], **names, status_code=code if isinstance(code, int) else 0)
        return data
