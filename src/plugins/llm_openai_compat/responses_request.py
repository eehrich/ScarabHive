"""A Responses request: the model it goes to, and what a refusal changes in it."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING, Any, Optional

import httpx

from agent_system.llm.structured_output import ResponseFormat
from agent_system.utils.fields import field_of
from agent_system.utils.reasoning_artifacts import (
    RESPONSES_ITEMS_FORMAT,
    strip_all_reasoning_artifacts,
    strip_reasoning_artifacts_served_by,
)
from plugins.llm_common.structured_output import responses_text_format

from .gateway import GatewayRequest, refuses_reasoning
from .openrouter_routing import run_backend

if TYPE_CHECKING:
    from .openai_responses_client import OpenAIResponsesClient

__all__ = ["ResponsesRequest"]

logger = logging.getLogger(__name__)

#: Canonical slug -> model id, as the gateway publishes them (GET /models); every id maps to itself. Its metadata names
#: a model by the slug, the answers by the id. The gateway's catalogue, not a run's state.
_model_ids: dict[str, str] = {}
_model_ids_loaded_at = float("-inf")

#: (alias, its newest model) -> until when no run asks for that model by name: it was refused, which is the state of
#: the gateway's endpoints, not a run's. Without the pause every next call would pay the refusal again.
_newest_refused_until: dict[tuple[str, str], float] = {}
_NEWEST_REFUSED_FOR_S = 600.0


async def _model_id(base_url: str, model: str, verify: Any) -> str:
    """The gateway's id for *model*, which may be a canonical slug.

    Loaded when a name is missing, at most every ten minutes. Until then the slug goes out as it is, which the gateway
    takes; the replay check then sees the run's earlier turns as another model's for that one call.
    """
    global _model_ids_loaded_at
    if model not in _model_ids and time.monotonic() - _model_ids_loaded_at > 600:
        # Stamped before the request: parallel runs send their slug as it is instead of each asking again.
        _model_ids_loaded_at = time.monotonic()
        try:
            async with httpx.AsyncClient(timeout=10, verify=verify) as http:
                response = await http.get(f"{base_url}/models")
                response.raise_for_status()
                for entry in response.json()["data"]:
                    if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                        _model_ids[entry["id"]] = entry["id"]
                        if isinstance(entry.get("canonical_slug"), str):
                            _model_ids[entry["canonical_slug"]] = entry["id"]
        except Exception as error:
            logger.warning("OpenRouter model list unavailable, slug sent as is: %r", error)
    return _model_ids.get(model, model)


class ResponsesRequest(GatewayRequest):
    """A Responses request. Its reasoning travels as the verbatim output items of earlier turns (``responses_input``).

    A run on a gateway's alias (``~vendor/name-latest``) stays on the model that gave its latest answer, as it stays on
    its backend: the gateway resolves the alias per request, and each switch is a cold prompt cache.
    """

    def __init__(self, client: "OpenAIResponsesClient", messages: list, tools: Optional[list]) -> None:
        super().__init__(client, messages, {})
        self._tools = tools
        #: The newest model of an alias, when this request asks for it by name after an older one had answered.
        self._newest: Optional[str] = None
        #: The backend of a released pin: what it signed no other can verify.
        self._released_backend: Optional[str] = None

    async def build(self, response_format: Optional[ResponseFormat], streaming: bool) -> None:
        self.body = await self._payload(await self._run_model())
        if response_format is not None:
            self.body["text"] = {"format": responses_text_format(response_format)}
        if streaming:
            self.body["stream"] = True

    async def _payload(self, model: str) -> dict[str, Any]:
        # In a thread: a long history takes a while, and attachments are read and encoded here.
        return await asyncio.to_thread(self.client._build_payload, self.messages, self._tools, model)

    async def _run_model(self) -> str:
        """The model this request goes to: the entry's own, or for an alias the one the run is on.

        When the answering model was an older one (the newest was rate-limited), the next request asks for the newest
        again: a better model before a warm cache.
        """
        alias = self.client.model
        if not (self.client._is_openrouter and alias.startswith("~")):
            return alias
        block = next((block for message in reversed(self.messages)
                      for block in reversed(field_of(message, "reasoning_details") or [])
                      if isinstance(block, dict) and block.get("format") == RESPONSES_ITEMS_FORMAT
                      and block.get("model") == alias), {})
        newest, model = block.get("run_model"), block.get("served_model")
        if isinstance(newest, str) and _newest_refused_until.get((alias, newest), 0.0) <= time.monotonic():
            model = self._newest = newest
        if not isinstance(model, str) or model == alias:
            return alias
        return await _model_id(self.client.base_url, model, self.client._verify)

    def release_pin(self) -> bool:
        """Also back to the alias. The input stays as built: the alias most likely answers with the same model."""
        released = self.body["model"] != self.client.model
        if released:
            self.body["model"] = self.client.model
            if self._newest:
                _newest_refused_until[(self.client.model, self._newest)] = time.monotonic() + _NEWEST_REFUSED_FOR_S
            logger.info("Model pin released after a refusal (alias=%s)", self.client.model)
        if self.pinned:
            self._released_backend = run_backend(self.messages, self.client.model)
        return super().release_pin() or released

    async def heal(self, status: Optional[int], text: str) -> str:
        # A dated model the run was on can be retired while the alias works.
        if status == 400 and "valid model" in text.lower() and self.body["model"] != self.client.model:
            self.release_pin()
            return "model pin released"
        return await super().heal(status, text)

    async def heal_reasoning(self, status: Optional[int], text: str) -> str:
        """Take the refused items out of the session: first those of a released backend, then all."""
        if not (refuses_reasoning(text) or "thought signature" in text.lower()):
            return ""
        released, self._released_backend = self._released_backend, None
        count = strip_reasoning_artifacts_served_by(self.messages, released) if released else 0
        if not (count := count or strip_all_reasoning_artifacts(self.messages)):
            return ""
        self.body["input"] = (await self._payload(self.body["model"]))["input"]
        return f"reasoning of {count} messages left out"
