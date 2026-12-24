"""One answer of ``/api/chat``, read line by line, or whole when it is not streamed."""
from __future__ import annotations

import json
from typing import Any, Optional

import httpx

from agent_system.llm.models import LLMConnectionError
from agent_system.utils.id import short_id

#: How many lines that are no JSON are kept for the error message.
_KEPT_LINES = 5


class OllamaAnswer:
    def __init__(self, model: str, streamed: bool) -> None:
        self.text = ""
        self.thinking = ""
        self.calls: list[dict[str, Any]] = []
        self.usage: Optional[dict[str, float]] = None
        self.finish_reason: Optional[str] = None
        #: What Ollama says went wrong after its 200 -- the model runner died, say.
        self.error: Optional[str] = None
        #: Whether the answer has its end: the ``done`` line of a stream, the message of a whole one.
        self.complete = False
        self.data: dict[str, Any] = {}
        self._model = model
        self._streamed = streamed
        self._no_json: list[str] = []

    def feed(self, line: str) -> list[dict[str, Any]]:
        """Take a line in; returns the deltas it brings the caller."""
        try:
            data = json.loads(line)
        except ValueError:
            data = None
        if not isinstance(data, dict):
            self._no_json = [*self._no_json, line][:_KEPT_LINES]
            return []
        self.data = data
        if data.get("error"):
            self.error = f"Ollama: {data['error']}"
            return []
        message, deltas = data.get("message") or {}, []
        if thinking := message.get("thinking"):
            self.thinking += thinking
            deltas.append({"type": "thinking_delta", "delta": thinking, "accumulated": self.thinking})
        if content := message.get("content"):
            self.text += content
            deltas.append({"type": "content_delta", "delta": content, "accumulated": self.text})
        for called in message.get("tool_calls") or ():  # whole calls, not pieces of them
            function = called.get("function") or {}
            call = {"id": called.get("id") or f"call_{short_id()}", "type": "function",
                    "function": {"name": function.get("name") or "", "arguments": function.get("arguments") or {}}}
            self.calls.append(call)
            deltas.append({"type": "tool_call_delta", "index": len(self.calls) - 1, "delta": called, "accumulated": call})
        if data.get("done") or (message and not self._streamed):
            self.complete = True
            self.finish_reason, self.usage = data.get("done_reason"), _usage(data)
        return deltas

    def require_end(self, status: int) -> None:
        """Raise when what came is no whole answer; what is not Ollama's at all no other attempt betters."""
        if self.complete or self.error:
            return
        if self._no_json and not self.data:  # a proxy, a captive portal or a web UI answered
            text = "\n".join(self._no_json)
            raise LLMConnectionError(f"Ollama answered {status} with a body that is no JSON: {text[:200]}",
                                     provider="ollama", model=self._model)
        raise httpx.RemoteProtocolError("Ollama's stream ended without its done line" if self._streamed
                                        else "Ollama's answer holds no message")

    def result(self, retried: bool = False) -> dict[str, Any]:
        """The answer as the clients return it. An ``error`` in it makes the agent loop ask once more."""
        if self.error:
            return {"assistant": {"role": "assistant", "content": "", "error": {
                "type": "ollama_api_error", "message": self.error, **({"retried": True} if retried else {})}}}
        assistant: dict[str, Any] = {"role": "assistant", "content": self.text or None}
        if self.thinking:
            assistant["reasoning_content"] = self.thinking
        if self.calls:
            assistant["tool_calls"] = self.calls
        return {"assistant": assistant, **({"usage": self.usage} if self.usage else {}),
                **({"finish_reason": self.finish_reason} if self.finish_reason else {})}


def _usage(data: dict[str, Any]) -> Optional[dict[str, float]]:
    """The token counts, thinking included. Ollama bills nothing: the cost is 0, not unknown."""
    counts = {name: data[key] for name, key in
              (("prompt_tokens", "prompt_eval_count"), ("completion_tokens", "eval_count"))
              if isinstance(data.get(key), int)}
    if not counts:
        return None
    if len(counts) == 2:
        counts["total_tokens"] = sum(counts.values())
    return {"cost": 0.0, **counts}
