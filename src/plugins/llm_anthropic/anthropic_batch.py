"""Anthropic's Message Batches API: a batch is one POST of Messages requests, its results are one JSONL file.

A request is built by the chat client of its model entry, so both routes send the same.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List

import httpx

from agent_system.llm.batch.base import BatchProviderClient
from agent_system.llm.batch.models import BatchJob, BatchRequest, BatchStatus
from agent_system.llm.models import ChatMessage
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.batch_http import (
    answered, ask, build_requests, chat_clients, create, failed_result, read_lines, unsent_results,
)
from plugins.llm_common.refusal import refusal_reason

from . import anthropic_utils, thinking_layout
from .anthropic_client import AnthropicAsyncClient
from .provider import ANTHROPIC_URL, build_anthropic

logger = logging.getLogger(__name__)

#: The longest silence of the provider within one call.
_TIMEOUT_SECONDS = 60.0


class AnthropicBatchClient(BatchProviderClient):
    """Message batches at Anthropic, with one API key."""

    def __init__(self, api_key: str, base_url: str = ANTHROPIC_URL, ssl_verify: Any = None) -> None:
        self.api_key = api_key
        self._url = f"{base_url.rstrip('/')}/v1/messages/batches"
        self._http = httpx.AsyncClient(timeout=_TIMEOUT_SECONDS, verify=httpx_verify(ssl_verify),
                                       headers={"x-api-key": api_key, "anthropic-version": "2023-06-01"})

    async def close(self) -> None:
        await self._http.aclose()

    async def submit_batch(self, job: BatchJob, storage_path: Path) -> str:
        # In a thread: attachments are read and encoded here.
        body = await asyncio.to_thread(self._body, job)
        batch = await create(
            lambda: self._ask("POST", "", f"Creating batch job {job.job_id}", model=job.model, content=body,
                              headers={"content-type": "application/json"}),
            f"Anthropic batch job {job.job_id}")
        return batch.json()["id"]

    async def get_batch_status(self, provider_job_id: str) -> Dict[str, Any]:
        batch = (await self._ask("GET", f"/{provider_job_id}", f"Reading batch {provider_job_id}")).json()
        return {"status": _status(provider_job_id, batch).value}

    async def get_batch_results(self, job: BatchJob) -> List[Dict[str, Any]]:
        answer = await self._ask("GET", f"/{job.provider_job_id}/results",
                                 f"Reading the results of batch {job.provider_job_id}")
        models = {request.custom_id: request.model for request in job.requests}
        return unsent_results(job) + [_result(line, models) for line in read_lines(answer.content)]

    async def cancel_batch(self, provider_job_id: str) -> None:
        await self._ask("POST", f"/{provider_job_id}/cancel", f"Cancelling batch {provider_job_id}")

    async def _ask(self, method: str, path: str, operation: str, model: str = "", **content: Any) -> httpx.Response:
        return await ask(self._http, method, self._url + path, operation, provider="anthropic_batch", model=model,
                         **content)

    def _body(self, job: BatchJob) -> bytes:
        # No cache markers: a batch often runs longer than the cache lives, and a write costs extra.
        chat = chat_clients(self, build_anthropic, api_key=self.api_key, enable_prompt_caching=False)

        def params(request: BatchRequest) -> Dict[str, Any]:
            return _params(chat(request), [ChatMessage.model_validate(m) for m in request.messages], request.tools or [])

        return json.dumps({"requests": [{"custom_id": custom_id, "params": built}
                                        for custom_id, built in build_requests(job, params).items()]}).encode()


def _params(chat: AnthropicAsyncClient, messages: List[ChatMessage], tools: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The Messages request *chat* would send."""
    system, converted = chat._convert_messages(messages)
    params: Dict[str, Any] = {"model": chat.model, "messages": converted, "max_tokens": chat.max_tokens}
    if system:
        params["system"] = system
    if functions := chat._convert_tools(tools):
        params["tools"] = functions
    chat._add_sampling(params, "stop_sequences")
    if chat.include_thinking:
        params["thinking"] = chat._build_thinking_param()
    chat._add_output_config(params, None)
    return params


def _status(batch_id: str, batch: Dict[str, Any]) -> BatchStatus:
    """The state of a batch object. How an ended one ended only the counts of its requests say."""
    state = batch.get("processing_status")
    if state == "ended":
        counts = batch.get("request_counts") or {}
        # Not completed: the queue manager hands out the answers there are and submits the others again.
        if counts.get("expired"):
            return BatchStatus.EXPIRED
        return BatchStatus.CANCELLED if counts.get("canceled") else BatchStatus.COMPLETED
    if state == "canceling":
        return BatchStatus.CANCELLING
    if state != "in_progress":
        logger.warning("Anthropic batch %s is in a state unknown here, taken as running: %r", batch_id, state)
    return BatchStatus.IN_PROGRESS


def _result(line: Dict[str, Any], models: Dict[str, str]) -> Dict[str, Any]:
    custom_id, result = line.get("custom_id") or "", line.get("result") or {}
    if result.get("type") == "succeeded":
        return answered(custom_id, lambda: _answer(result.get("message") or {}, models.get(custom_id, "")))
    error = result.get("error") or {}
    error = error.get("error") or error  # the API's error object holds the error itself
    return failed_result(custom_id, error.get("message") or f"The request ended as {result.get('type')!r}")


def _answer(message: Dict[str, Any], model: str) -> Dict[str, Any]:
    """A Message as the chat client returns it."""
    blocks = message.get("content") or []
    assistant: Dict[str, Any] = {
        "role": "assistant", "content": "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")}
    if calls := [{"id": b.get("id") or "", "type": "function",
                  "function": {"name": b.get("name") or "", "arguments": json.dumps(b.get("input") or {})}}
                 for b in blocks if b.get("type") == "tool_use"]:
        assistant["tool_calls"] = calls
    if thinking := thinking_layout.capture(blocks):
        assistant.update(thinking_blocks=thinking, thinking_model=model or message.get("model"))
    answer = {"assistant": assistant, "usage": anthropic_utils.usage_to_openai(message.get("usage") or {})}
    if reason := anthropic_utils.finish_reason(message.get("stop_reason")):
        answer["finish_reason"] = reason
    if message.get("stop_reason") == "refusal":
        details = message.get("stop_details") or {}
        if why := refusal_reason(details.get("category"), details.get("explanation")):
            answer["refusal"] = why
    return answer
