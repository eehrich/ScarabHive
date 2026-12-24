"""Response parsing for the Responses API: usage, output items and the event stream become the
assistant dict; which error bodies are transient or a rejected reasoning artifact."""

from __future__ import annotations

import logging
import asyncio
import json
import time as _time
from typing import TYPE_CHECKING, Any, AsyncIterator, Optional

import httpx

from agent_system.utils.reasoning_artifacts import (
    BINDING_REFUSAL,
    RESPONSES_ITEMS_FORMAT,
)
from plugins.llm_common.network_errors import (
    NETWORK_ERRORS,
)
from plugins.llm_common.refusal import refusal_reason

from .openrouter_routing import (
    openrouter_routing_info,
)

if TYPE_CHECKING:
    from .openai_responses_client import OpenAIResponsesClient

# one logger for the client, as before the split
logger = logging.getLogger("plugins.llm_openai_compat.openai_responses_client")


#: Body-level error codes that are the 5xx class in an HTTP 200 envelope:
#: retried here instead of escalating to a model switch.
_TRANSIENT_BODY_ERROR_CODES = frozenset({"server_error"})

#: The Responses API names its truncation reasons differently from the
#: chat-completions ``finish_reason`` the agent server's guards key on.
#: An unmapped reason is passed through verbatim rather than dropped — a
#: new upstream reason must stay visible, not vanish into a "complete"
#: looking answer.
_INCOMPLETE_REASON_TO_FINISH = {
    "max_output_tokens": "length",
    "content_filter": "content_filter",
}

#: format tag of the verbatim-items block this client writes/reads: RESPONSES_ITEMS_FORMAT (imported).
RESPONSES_ITEMS_TYPE = "reasoning.responses_items"

def _alias_walked_down_from(response_data: dict) -> Optional[str]:
    """The model the alias resolved to, when a 429 on it let an older one answer.

    The gateway reports all of it in ``openrouter_metadata``: its latest-router
    names what the alias resolved to, the attempts what was tried, the
    selected endpoint what answered. Measured 05.11.2026: ``resolved_to
    ...-20260731``, attempts ``429`` on it and ``200`` on ``...-20260423``.
    Only a rate limit counts: it passes in seconds, while a walk-down after a
    5xx (Gemini, a 504 after ~25 s) would cost that wait again on every turn
    that went back to the newest model. None when nothing of that is there.
    """
    meta = response_data.get("openrouter_metadata")
    if not isinstance(meta, dict):
        return None
    resolved = None
    for step in meta.get("pipeline") or ():
        data = step.get("data") if isinstance(step, dict) else None
        if isinstance(data, dict) and isinstance(data.get("resolved_to"), str):
            resolved = data["resolved_to"]
    available = (meta.get("endpoints") or {}).get("available") or ()
    selected = [e.get("model") for e in available
                if isinstance(e, dict) and e.get("selected") and isinstance(e.get("model"), str)]
    rate_limited = any(isinstance(a, dict) and a.get("model") == resolved and a.get("status") == 429
                       for a in meta.get("attempts") or ())
    if resolved and selected and selected[0] != resolved and rate_limited:
        return resolved
    return None


class ResponsesOutputMixin:
    """Output items and stream events -> the assistant dict."""

    @staticmethod
    def _map_usage(usage: Optional[dict]) -> Optional[dict]:
        """Responses usage -> Chat-Completions-shaped usage (what the cost
        tracking, session_costs.py and the rest of the system understand).

        OpenRouter extras (``cost``, ``cost_details``, ``is_byok``, …) are
        passed through untouched — cost accounting prefers the billed
        OpenRouter cost over recomputing from token counts.
        """
        if not usage:
            return None
        mapped = {
            "prompt_tokens": usage.get("input_tokens", 0),
            "completion_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens",
                                      usage.get("input_tokens", 0) + usage.get("output_tokens", 0)),
        }
        in_details = usage.get("input_tokens_details") or {}
        out_details = usage.get("output_tokens_details") or {}
        # Whole, not field by field: picking cached_tokens alone dropped the
        # gateway's cache_write_tokens, and panel, CLI, OTel and the stored
        # usage showed 0 cache writes.
        if in_details:
            mapped["prompt_tokens_details"] = dict(in_details)
        if out_details:
            mapped["completion_tokens_details"] = dict(out_details)
        # Pass through everything we didn't explicitly map (cost, cost_details,
        # is_byok, ...) — without clobbering the mapped keys.
        for k, v in usage.items():
            if k in ("input_tokens", "output_tokens", "total_tokens",
                     "input_tokens_details", "output_tokens_details"):
                continue
            mapped.setdefault(k, v)
        return mapped

    def _format_response(self: "OpenAIResponsesClient", response_data: dict) -> dict:
        """Build the ``{"assistant": ..., "usage": ...}`` result the agent
        server consumes (same contract as HTTPXOpenAIClient)."""
        err = response_data.get("error")
        if err:
            msg = err.get("message", "Unknown upstream error") if isinstance(err, dict) else str(err)
            code = err.get("code", "unknown") if isinstance(err, dict) else "unknown"
            logger.warning(f"Responses API returned error in body: [{code}] {msg}")
            return {"assistant": {"role": "assistant", "content": "",
                                  "error": {"message": msg, "type": f"upstream_error_{code}"}}}

        output = response_data.get("output") or []
        content_parts: list[str] = []
        refusal_parts: list[str] = []
        tool_calls: list[dict] = []

        for item in output:
            itype = item.get("type")
            if itype == "message":
                for part in item.get("content") or []:
                    if isinstance(part, dict) and part.get("type") == "output_text":
                        content_parts.append(part.get("text", ""))
                    elif isinstance(part, dict) and part.get("type") == "refusal":
                        refusal_parts.append(part.get("refusal", ""))
            elif itype == "function_call":
                tool_calls.append({
                    "id": item.get("call_id") or item.get("id"),
                    "type": "function",
                    "function": {
                        "name": item.get("name", ""),
                        "arguments": item.get("arguments", "{}"),
                    },
                })
            # A reasoning item needs no extraction here: the verbatim block
            # below keeps it whole, and that is where the thinking is read
            # from (reasoning_artifacts.thinking_text). Copying its text onto
            # the message as well stored every thought twice.

        assistant: dict = {"role": "assistant", "content": "".join(content_parts)}
        if tool_calls:
            assistant["tool_calls"] = tool_calls
        if output:
            # Verbatim replay block — the whole point of this client. ALL
            # output items (reasoning + function_call + message) are stored so
            # the next request reproduces the exact item sequence.
            #
            # It is also the ONE home of this turn's thinking: a reasoning item
            # carries it in ``content[]`` (raw) or ``summary[]`` (condensed) —
            # measured over 2.345 stored items, ``summary`` was empty in ALL of
            # them while ``content[].text`` held up to 294.763 characters. The
            # block has to survive verbatim for the replay anyway, so nothing
            # is copied onto the message; readers use
            # ``reasoning_artifacts.thinking_text``, and the strip functions
            # rescue the text before this block is dropped.
            assistant["reasoning_details"] = [{
                "type": RESPONSES_ITEMS_TYPE,
                "format": RESPONSES_ITEMS_FORMAT,
                "index": 0,
                # Who produced these items. The encrypted payload only verifies
                # against this model, so the replay side checks it.
                "model": self.model,
                # What an alias resolved to (the run stays on it: _run_model).
                **({"served_model": response_data["model"]}
                   if isinstance(response_data.get("model"), str) else {}),
                # The newest model the alias stood for, when an older one
                # answered instead: the run goes back to it (_run_model).
                **({"run_model": newest}
                   if (newest := _alias_walked_down_from(response_data)) else {}),
                "items": output,
            }]
        # Which backend answered: the next request of this run goes back to
        # it (routing_pinned_to_last_backend).
        served_by = (openrouter_routing_info(response_data) or {}).get("selected")
        if served_by:
            assistant["served_by"] = served_by

        status = response_data.get("status")
        incomplete = response_data.get("incomplete_details")
        result: dict = {"assistant": assistant}
        # ``status`` alone decides, not incomplete_details: the SDK types the
        # reason as OPTIONAL (``Literal["max_output_tokens", "content_filter"]
        # | None``), and upstream is known to send the object empty. Keying on
        # the details would drop exactly those cases back into silence — the
        # status already says the answer is cut off.
        if status == "incomplete":
            reason = (incomplete or {}).get("reason")
            logger.warning(
                "Responses API returned incomplete response (%s), model=%s",
                reason or "reason absent", self.model,
            )
            # Hand the truncation to the caller, not just to the log. Without
            # this the agent server cannot tell a complete answer from one the
            # provider cut short: its content-filter guard and its truncation
            # guard both key on ``finish_reason``, and this client never set
            # it — so for every Responses model both guards were dead.
            #
            # No reason given -> "length", the conservative reading: it warns
            # and fails fast on an empty answer, but does NOT move the
            # run onto the fallback profile the way "content_filter" does.
            # Guessing the heavier reason would punish the wrong model.
            result["finish_reason"] = _INCOMPLETE_REASON_TO_FINISH.get(
                reason, reason or "length",
            )
            if result["finish_reason"] == "content_filter":
                why = refusal_reason("".join(refusal_parts))
                if why:
                    result["refusal"] = why

        usage = self._map_usage(response_data.get("usage"))
        if usage:
            result["usage"] = usage
        return result

    @staticmethod
    def _is_reasoning_artifact_rejection(body_text: str) -> bool:
        """Reasoning-artifact rejection — OpenAI encrypted items, Gemini
        thought signatures, or a cross-model replay refused by the gateway.
        All heal the same way: drop the artifacts, retry on the SAME model.

        The last two clauses catch the gateway's cross-model wording
        ("encrypted REASONING ... produced under a different model"), which
        the "encrypted content" clause misses.
        """
        lowered = body_text.lower()
        return ("encrypted content" in body_text and "rs_" in body_text) or \
               "invalid_encrypted_content" in body_text or \
               "thought signature" in lowered or \
               "encrypted reasoning" in lowered or \
               "produced under a different model" in lowered or \
               BINDING_REFUSAL in lowered

    @staticmethod
    def _is_transient_body_error(body_err: Any) -> bool:
        """A body-level error that is worth one more call on the SAME model.

        Only the gateway's 5xx-equivalent qualifies. Everything else (content
        filter, malformed request, unknown model) is deterministic: repeating
        it would burn calls and delay the fallback chain that exists for it.
        """
        if not isinstance(body_err, dict):
            return False
        return str(body_err.get("code", "")).lower() in _TRANSIENT_BODY_ERROR_CODES

    async def _consume_stream(self: "OpenAIResponsesClient",
                              response: httpx.Response, cancellation_token):
        """Read one server-sent event stream; yield deltas, end with the body.

        Yields ``("delta", chunk)`` for every token the gateway sends and
        finally ``("body", response_data)`` — the object carried by whichever
        terminal event ended the run. THREE events end one: ``completed``,
        ``incomplete`` (the output cap was reached) and ``failed``. Each
        carries the SAME shape the non-streaming route returns as its body,
        ``openrouter_metadata`` and the output items with their encrypted
        reasoning included, so the caller can hand it to ``_format_response``
        and nothing downstream can tell which path ran.

        Measured against the live gateway 2026-09-12: a run capped at 16
        tokens ends with ``response.incomplete`` carrying ``status:
        "incomplete"``, ``incomplete_details.reason: "max_output_tokens"``,
        output, usage and metadata. Reading only ``completed`` would turn that
        into a missing body — and a deterministic cap would be regenerated
        until the retries ran out, with the truncation guard never seeing it.

        A stream that ends without any terminal event yields ``None`` as the
        body: the caller retries it like an unreadable body rather than
        inventing a result out of the deltas it happens to have seen.

        A stream that sends nothing but the gateway's keep-alive comments for
        longer than ``stream_silence_timeout`` raises ``httpx.ReadTimeout``,
        which the request loop retries. The gateway sends those comments about
        every half second, so the socket's own read timeout never fires: without
        the declared limit, an upstream that stopped answering holds its call
        for as long as the gateway keeps it open. A run whose terminal event
        has arrived is kept, however the stream ends after it.
        """
        accumulated = []
        body = None
        buffer = b""
        silence_limit = self.stream_silence_timeout
        last_event = _time.monotonic()
        # Bytes, not lines. httpx' line decoder splits like ``str.splitlines()``
        # — which also cuts at U+2028, U+2029 and U+0085. SSE ends a line at
        # CR/LF only, and JSON allows those characters RAW inside a string, so
        # one of them in the prose would slice an event in half and cost the
        # whole answer. The sibling client reads bytes for the same reason.
        # Splitting on b"\n" can never cut a multi-byte character in half, so
        # every line decodes on its own.
        async def ending_the_last_line() -> AsyncIterator[bytes]:
            """The last event may come without its line end, an error among them."""
            async for chunk in response.aiter_bytes():
                yield chunk
            yield b"\n"

        try:
            async for raw in ending_the_last_line():
                if cancellation_token and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError("Request cancelled by user")
                buffer += raw
                while b"\n" in buffer:
                    raw_line, buffer = buffer.split(b"\n", 1)
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    # Only ``data:`` lines carry events, and only they count as a
                    # sign of life; the gateway's keep-alive comments (": ") are
                    # dropped here.
                    if not line or not line.startswith("data:"):
                        continue
                    last_event = _time.monotonic()
                    data = line[5:].strip()
                    if data == "[DONE]":
                        yield "body", body
                        return
                    try:
                        event = json.loads(data)
                    except json.JSONDecodeError:
                        logger.debug("Responses stream: unparsable event %r", data[:200])
                        continue
                    kind = event.get("type")
                    if kind == "response.output_text.delta":
                        delta = event.get("delta") or ""
                        accumulated.append(delta)
                        yield "delta", {"type": "content_delta", "delta": delta,
                                        "accumulated": "".join(accumulated)}
                    elif kind in ("response.reasoning_text.delta",
                                  "response.reasoning_summary_text.delta"):
                        # The thinking channel, under both its names: models that
                        # expose raw reasoning use the first (measured: five of
                        # them before the first answer token), while the OpenAI
                        # family only ever emits a SUMMARY of its thinking, under
                        # the second. The agent server forwards either as
                        # ``reasoning_delta`` — the only live view of a run's
                        # reasoning.
                        yield "delta", {"type": "thinking_delta",
                                        "delta": event.get("delta") or ""}
                    elif kind == "response.function_call_arguments.delta":
                        yield "delta", {
                            "type": "tool_call_delta",
                            "index": event.get("output_index", 0),
                            "delta": {"function": {"arguments": event.get("delta") or ""}},
                        }
                    elif kind in ("response.completed", "response.incomplete",
                                  "response.failed"):
                        body = event.get("response")
                    elif kind == "error" or (kind is None and event.get("error")):
                        # Upstream failure mid-stream: hand it over in the body
                        # shape the loop already knows how to read.
                        body = {"error": event.get("error") or event}
                # Again before waiting for the next bytes: a cancel that came
                # while a delta was out would otherwise wait for the upstream
                # to send something -- up to the read timeout.
                if cancellation_token and cancellation_token.is_cancelled:
                    raise asyncio.CancelledError("Request cancelled by user")
                if silence_limit and _time.monotonic() - last_event > silence_limit:
                    raise httpx.ReadTimeout(
                        f"no stream event for {silence_limit:g}s, only keep-alives")
        except NETWORK_ERRORS as error:
            # Keep-alives only, nothing at all, or the connection dropped: a run that has ended is kept.
            if body is None:
                logger.warning("Responses stream: no terminal event (%r): %s", error, self.model)
                raise
            logger.warning("Responses stream: run ended, stream not closed (%r): %s", error, self.model)
        yield "body", body
