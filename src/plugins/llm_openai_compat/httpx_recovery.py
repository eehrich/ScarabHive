"""What Chat Completions adds to a gateway's request and answer: the reasoning in the messages, and Gemini's oddities."""
from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any, Optional

from agent_system.utils.reasoning_artifacts import (
    strip_all_reasoning_artifacts,
    strip_reasoning_artifacts_containing,
    unsigned_tool_calls,
)
from plugins.llm_common.answers import AnswerFailed
from plugins.llm_common.chat_completions import ChatCompletionsAnswer
from plugins.llm_common.model_dialects import DIALECT_GEMINI_FUNCTION_DECLARATIONS

from .gateway import GatewayRequest, refuses_reasoning
from .openrouter_routing import openrouter_routing_info

if TYPE_CHECKING:
    from .httpx_client import HTTPXOpenAIClient

__all__ = ["PROVIDER", "ChatRequest", "GatewayAnswer"]

#: The name in the hooks, the debugger and the errors.
PROVIDER = "openai_httpx"

#: Google's own token for "do not check this thought signature".
_SIGNATURE_BYPASS = "skip_thought_signature_validator"

#: A function call that Gemini's decoder wrote into the text instead of ``tool_calls``.
_LEAKED_CALL = re.compile(r"\s*call:default_api:\w+\s*\{")


class GatewayAnswer(ChatCompletionsAnswer):
    """A Chat Completions answer with the backend that gave it."""

    def __init__(self, client: "HTTPXOpenAIClient") -> None:
        super().__init__(PROVIDER, client.model)
        # Only where the endpoint speaks that dialect: any other model may write such a line about it.
        self._may_leak_calls = client.tool_schema_dialect == DIALECT_GEMINI_FUNCTION_DECLARATIONS

    @property
    def routing(self) -> Optional[dict[str, Any]]:
        return openrouter_routing_info(self.envelope)

    def require_answer(self) -> None:
        super().require_answer()
        if self._calls or self.failure:
            return
        if self.native_finish_reason == "MALFORMED_FUNCTION_CALL":  # also beside a finish_reason of "stop"
            raise AnswerFailed("malformed function call", **self._names)
        if self._may_leak_calls and _LEAKED_CALL.match(self.text):
            raise AnswerFailed(f"malformed: a function call as text: {self.text[:120]}", **self._names)

    def result(self, retried: bool = False) -> dict[str, Any]:
        result = super().result(retried)
        served_by = (self.routing or {}).get("selected")
        if served_by and "error" not in result["assistant"]:
            result["assistant"]["served_by"] = served_by  # the run's next request goes back to it
        return result


class ChatRequest(GatewayRequest):
    """A Chat Completions request: its reasoning travels as ``reasoning_details`` of the assistant messages."""

    _named_item_stripped = False

    async def heal_reasoning(self, status: Optional[int], text: str) -> str:
        self.body["messages"] = [dict(row) for row in self.body["messages"]]  # the hooks hold the ones that were sent
        if refuses_reasoning(text):
            return self._strip(text)
        # Google's signatures verify only at the backend that signed them. Any 400 may be one of them: the gateway
        # often says no more than "Provider returned error".
        may_be_one = status == 400 or "thought signature" in text.lower()
        if may_be_one and (count := _bypass_signatures(self.body["messages"])):
            return f"{count} thought signatures bypassed"
        return ""

    def _strip(self, text: str) -> str:
        """Take the refused reasoning out of the request and the session: first the one item the refusal names, for the
        rest of the chain still verifies, then all of it."""
        rows = self.body["messages"]
        named = re.search(r"\brs_[A-Za-z0-9]+", text)
        if named and not self._named_item_stripped:
            self._named_item_stripped = True
            if _strip_details(rows, named[0]) + strip_reasoning_artifacts_containing(self.messages, named[0]):
                return f"reasoning item {named[0]} left out"
        if _strip_details(rows) + strip_all_reasoning_artifacts(self.messages):
            return "all reasoning left out"
        return ""


def _assistant_rows(rows: list) -> list[dict[str, Any]]:
    return [row for row in rows if isinstance(row, dict) and row.get("role") == "assistant"]


def _strip_details(rows: list, item_id: Optional[str] = None) -> int:
    """Take the ``reasoning_details`` out of the messages that hold the item *item_id*, or, with the signatures of
    their tool calls, out of all. Returns how many messages changed."""
    changed = 0
    for row in _assistant_rows(rows):
        blocks = row.get("reasoning_details") or []
        if item_id is not None and not any(isinstance(block, dict) and block.get("id") == item_id for block in blocks):
            continue
        calls = unsigned_tool_calls(row.get("tool_calls")) if item_id is None else None
        if calls is not None:
            row["tool_calls"] = calls
        changed += row.pop("reasoning_details", None) is not None or calls is not None
    return changed


def _bypass_signatures(rows: list) -> int:
    """Put Google's bypass token in the place of its thought signatures; returns how many there were.

    Blocks of another ``format`` are Claude's or OpenAI's own and stay. The rows share their blocks with the session:
    a changed one is a new dict.
    """
    count = 0

    def bypassed(block: Any) -> Any:
        nonlocal count
        if (not isinstance(block, dict) or block.get("type") != "reasoning.encrypted"
                or not str(block.get("format") or "google").startswith("google")
                or block.get("data") == _SIGNATURE_BYPASS):
            return block
        count += 1
        return {**block, "data": _SIGNATURE_BYPASS}

    for row in _assistant_rows(rows):
        if row.get("reasoning_details"):
            row["reasoning_details"] = [bypassed(block) for block in row["reasoning_details"]]
    return count
