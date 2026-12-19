"""The realtime (WebSocket) path of ``OpenAIAsyncClient``."""

from __future__ import annotations

import asyncio
import logging
import time as _time
from typing import TYPE_CHECKING, Any

from agent_system.llm.models import ChatMessage
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.request_end import ending_error as _ending_error

from .openai_api import _handshake_refusal

if TYPE_CHECKING:
    from .openai_client import OpenAIAsyncClient


class OpenAIRealtimeMixin:
    """Chat over a realtime session, collected or streamed."""

    async def _chat_tools_realtime(self: "OpenAIAsyncClient",
                                   messages: list[ChatMessage], tools: list[dict], cancellation_token=None) -> dict:
        """Realtime API, non-streaming: the streaming path, collected."""
        final: dict = {}
        async for event in self._chat_tools_streaming_realtime(messages, tools, cancellation_token, is_streaming=False):
            if event.get("type") == "final":
                final = event
        result: dict[str, Any] = {"assistant": final.get("assistant") or {
            "role": "assistant", "content": "",
            "error": {"error": True, "type": "realtime_api_error",
                      "message": "the Realtime stream ended without a result"}}}
        for key in ("usage", "finish_reason"):
            if final.get(key):
                result[key] = final[key]
        return result

    async def _chat_tools_streaming_realtime(self: "OpenAIAsyncClient",
                                             messages: list[ChatMessage], tools: list[dict],
                                             cancellation_token=None, is_streaming: bool = True):
        """Realtime API (GA): one ``response.create`` over one WebSocket.

        The whole history goes as ``input`` with ``conversation: "none"``, the
        output is text; deltas are streamed, the result comes from
        ``response.done`` (see realtime_adapter).
        """
        # the client's logger name, as before the split
        logger = logging.getLogger("plugins.llm_openai.openai_client")
        from . import realtime_adapter as adapter
        from .realtime_session import RealtimeSession, realtime_url

        def failed(message: str, kind: str = "realtime_api_error") -> dict:
            # The shape the agent server reads (message/type), as the httpx client sends it. A type the server
            # sent is prefixed ``upstream_error_``, as the httpx and Responses clients do: the agent yields it as
            # its run's error_type, and a type of the framework's own -- a refusal before the run
            # (REFUSED_BEFORE_THE_RUN) -- would make a run that did run count as refused.
            return {"type": "final", "assistant": {"role": "assistant", "content": "",
                                                   "error": {"error": True, "type": kind, "message": message}}}

        def check_cancelled() -> None:
            # CancelledError is what the agent server reports as a cancel.
            if cancellation_token and cancellation_token.is_cancelled:
                raise asyncio.CancelledError("Request cancelled by user")

        check_cancelled()
        # Tool attachments are read from disk and encoded: not on the event loop.
        instructions, items = await asyncio.to_thread(
            adapter.to_request_input, messages,
            attachment=lambda msg: self._create_multimodal_injection(msg, supports_audio=False))
        response: dict[str, Any] = {"conversation": "none", "input": items}
        if instructions:
            response["instructions"] = instructions
        realtime_tools = adapter.to_realtime_tools(tools or [])
        if realtime_tools:
            response["tools"] = realtime_tools
            response["tool_choice"] = "auto"
        if self.max_tokens:
            # The ceiling is the model's (gpt-realtime(-mini): 4096, 2.1: 32000).
            response["max_output_tokens"] = self.max_tokens
        if self._default_extra and not getattr(self, "_realtime_extra_reported", False):
            # temperature and modalities are not part of the GA Realtime API.
            self._realtime_extra_reported = True
            logger.warning("Realtime API: %s not sent (model=%s)", sorted(self._default_extra), self.model)
        event_timeout = (self._timeout if isinstance(self._timeout, (int, float))
                         else getattr(self._timeout, "read", None) or 60.0)

        url = realtime_url(self._base_url)
        ssl_context = httpx_verify(self._verify) if self._verify is not None and url.startswith("wss:") else None
        hook = {"provider": "openai", "model": self.model, "url": self._base_url, "is_streaming": is_streaming}
        request_start = _time.time()
        await self._notify_pre_request({**hook, "timestamp_ms": request_start * 1000})

        ended = False

        async def notify_done(**info) -> None:
            nonlocal ended
            ended = True
            await self._notify_post_response({**hook, "duration_ms": (_time.time() - request_start) * 1000,
                                              "timestamp_ms": _time.time() * 1000, **info})

        async def next_event(session: RealtimeSession) -> dict:
            # A silent model must not hold a cancel until the event timeout.
            if not cancellation_token:
                return await session.next_event(event_timeout)
            read = asyncio.ensure_future(session.next_event(event_timeout))
            try:
                while not read.done():
                    check_cancelled()
                    await asyncio.wait({read}, timeout=0.1)
            finally:
                read.cancel()  # no-op once it is done
            return read.result()

        content: list[str] = []
        calls: dict[str, dict] = {}  # call_id -> tool call, in output order

        def tool_delta(call: dict, delta: dict) -> dict:
            return {"type": "tool_call_delta", "index": list(calls).index(call["id"]),
                    "delta": delta, "accumulated": call}

        try:
            async with RealtimeSession(self.model, self.api_key, url, ssl_context) as session:
                check_cancelled()
                # Text output is set on the session: in response.create it makes
                # gpt-realtime-2.1 report input_tokens 0 (measured 2026-09-17).
                await session.send_event({"type": "session.update",
                                          "session": {"type": "realtime", "output_modalities": ["text"]}})
                await session.send_event({"type": "response.create", "response": response})
                while True:
                    event = await next_event(session)
                    kind = event.get("type")
                    if kind == "response.output_text.delta":
                        content.append(event.get("delta", ""))
                        yield {"type": "content_delta", "delta": event.get("delta", ""),
                               "accumulated": "".join(content)}
                    elif kind == "response.output_item.added" and (event.get("item") or {}).get("type") == "function_call":
                        # The name comes only here; the argument deltas carry the call_id.
                        item = event["item"]
                        call = {"id": item.get("call_id"), "type": "function",
                                "function": {"name": item.get("name"), "arguments": ""}}
                        calls[call["id"]] = call
                        yield tool_delta(call, {"id": call["id"], "function": {"name": item.get("name"), "arguments": ""}})
                    elif kind == "response.function_call_arguments.delta":
                        call = calls.get(event.get("call_id"))
                        if call is not None:
                            call["function"]["arguments"] += event.get("delta", "")
                            yield tool_delta(call, {"id": None, "function": {"name": None, "arguments": event.get("delta", "")}})
                    elif kind == "error":
                        error = event.get("error") or {}
                        logger.error("Realtime API error: %s", error)
                        await notify_done(error=error.get("message", "Unknown error"))
                        yield failed(error.get("message", "Unknown error"),
                                     f"upstream_error_{error.get('type', 'unknown')}")
                        return
                    elif kind == "response.done":
                        done = event.get("response") or {}
                        usage = adapter.to_openai_usage(done.get("usage"))
                        finish_reason, error = adapter.outcome(done)
                        if error:
                            await notify_done(usage=usage, finish_reason=done.get("status"), error=error["message"])
                            final = failed(error["message"], f"upstream_error_{error['type']}")
                        else:
                            assistant = adapter.to_assistant_message(done)
                            await notify_done(usage=usage, finish_reason=finish_reason or (
                                "tool_calls" if assistant.get("tool_calls") else "stop"))
                            final = {"type": "final", "assistant": assistant}
                        if finish_reason:
                            final["finish_reason"] = finish_reason
                        if usage:
                            final["usage"] = usage
                        yield final
                        return
        except Exception as e:
            refused = _handshake_refusal(e, url)
            if refused is not None:
                # A refused handshake (401/403/404: dead key or model) is a status
                # error like on the HTTP paths, so the server blocks and falls back.
                final = self._final_error(refused, 1) or refused
                await notify_done(error=str(final))
                raise final from e
            logger.exception("Realtime API call failed: %s", e)
            await notify_done(error=str(e))
            yield failed(str(e))
        except BaseException as error:
            # A cancel, or a caller abandoning the stream (GeneratorExit): the
            # socket was open, what the model generated is billed.
            if not ended:
                await notify_done(error=_ending_error(error))
            raise
