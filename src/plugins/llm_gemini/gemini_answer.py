"""What one attempt of a Gemini request answers, read the same way streamed or not."""
from __future__ import annotations

import json
import uuid
from typing import Any, Optional

from plugins.llm_common.answers import AnswerFailed

from .gemini_signatures import signature_b64, signed_call, text_signature_details
from .gemini_stream import ThinkingWatch, content_filter_reason, usage_of


class GeminiAnswer:
    """Fed with an answer, or with each chunk of a streamed one, in the REST shape."""

    def __init__(self, streamed: bool) -> None:
        self.text = ""
        self.thoughts: list[str] = []
        self.calls: list[dict[str, Any]] = []
        self.usage: Optional[dict[str, Any]] = None
        #: The answer as Gemini wrote it, when it came whole.
        self.body: Optional[dict[str, Any]] = None
        #: Whether anything of an answer came: a candidate, or why there is none.
        self.begun = False
        #: Gemini's own word for the end; None while the answer is not complete.
        self.finish_reason: Optional[str] = None
        self._finish_message: Optional[str] = None
        self._filtered: Optional[str] = None
        self._signature: Optional[str] = None
        self._watch = ThinkingWatch() if streamed else None

    def feed(self, data: dict[str, Any]) -> list[dict[str, Any]]:
        """Take *data* in; returns the deltas it brings the caller."""
        if self._watch is None:
            self.body = data
        if data.get("usageMetadata"):  # also on a chunk without candidates, the last one often
            self.usage = usage_of(data["usageMetadata"])
        self._filtered = content_filter_reason(data) or self._filtered
        candidates = data.get("candidates")
        candidate = candidates[0] if isinstance(candidates, list) and candidates else None
        self.begun = self.begun or isinstance(candidate, dict) or bool(self._filtered)
        if not isinstance(candidate, dict):
            return []
        finish_reason = candidate.get("finishReason")
        if finish_reason:
            self.finish_reason, self._finish_message = finish_reason, candidate.get("finishMessage")
        deltas = []
        for part in (candidate.get("content") or {}).get("parts") or ():
            deltas += self._part(part)
        if self._watch is not None:
            self._watch.see(deltas, bool(finish_reason))
        return deltas

    def require_answer(self, provider: str, model: str) -> None:
        if not self.begun:
            raise AnswerFailed("answered 200 without a candidate", provider=provider, model=model)

    def _part(self, part: dict[str, Any]) -> list[dict[str, Any]]:
        if called := part.get("functionCall"):
            call = {"id": f"call_{uuid.uuid4().hex[:16]}", "type": "function",
                    "function": {"name": called.get("name") or "", "arguments": json.dumps(called.get("args") or {})}}
            self.calls.append(signed_call(call, signature_b64(part)))
            return [{"type": "tool_call_delta", "index": len(self.calls) - 1,
                     "delta": {"function": {"name": call["function"]["name"]}}, "accumulated": call}]
        text = part.get("text")
        if part.get("thought"):
            if not text:
                return []
            self.thoughts.append(text)
            return [{"type": "thinking_delta", "delta": text}]
        self._signature = signature_b64(part) or self._signature  # often on an empty last part
        if not text:
            return []
        self.text += text
        return [{"type": "content_delta", "delta": text, "accumulated": self.text}]

    @property
    def malformed(self) -> bool:
        """Gemini wrote a function call it could not read back itself: none came, or one without its arguments."""
        return self.finish_reason == "MALFORMED_FUNCTION_CALL" and (
            not self.calls or any(call["function"]["arguments"] == "{}" for call in self.calls))

    @property
    def only_thought(self) -> bool:
        """The output limit was reached before the answer began."""
        return self.finish_reason == "MAX_TOKENS" and not self.text and not self.calls

    def result(self, retried: bool) -> dict[str, Any]:
        """The answer as the clients return it. One without any use carries an ``error``: the agent loop then
        asks once more, or, after *retried* attempts, moves on to the next profile."""
        assistant: dict[str, Any] = {"role": "assistant", "content": self.text}
        if self.thoughts:
            assistant["reasoning_content"] = "".join(self.thoughts)
        if self.calls:
            assistant["tool_calls"] = self.calls
        if details := text_signature_details(self._signature):
            assistant["reasoning_details"] = details
        answer: dict[str, Any] = {"assistant": assistant}
        if self.usage:
            answer["usage"] = self.usage
        if self._filtered:
            answer.update(finish_reason="content_filter", refusal=self._filtered)
        elif self.finish_reason == "MAX_TOKENS":
            answer["finish_reason"] = "length"
        elif self.finish_reason is None:
            if self._watch is not None:
                answer["finish_reason"] = "incomplete_stream"
        elif not self.calls and (self.malformed or (self.finish_reason != "STOP" and not self.text)):
            said = f": {self._finish_message}" if self._finish_message else ""
            assistant["error"] = {"message": f"Gemini ended the answer with {self.finish_reason}{said}",
                                  "type": f"gemini_{self.finish_reason.lower()}", "retried": retried}
        else:
            answer["finish_reason"] = "tool_calls" if self.calls else "stop"
        return answer
