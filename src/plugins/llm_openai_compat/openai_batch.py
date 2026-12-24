"""OpenAI's Batch API: a batch is an uploaded JSONL file of requests, its results are JSONL files, too.

A request is built and an answer read by the chat client of its model entry, so both routes send and return the same.
"""
from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

from agent_system.llm.batch.base import BatchProviderClient
from agent_system.llm.batch.models import BatchJob, BatchRequest, BatchStatus
from agent_system.llm.cache_key import derive_prompt_cache_key
from agent_system.llm.models import ChatMessage
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.batch_http import (
    answered, ask, build_requests, chat_clients, create, failed_result, read_lines, unsent_results,
)

from .httpx_client import HTTPXOpenAIClient
from .provider import OPENAI_URL, build_openai_httpx, build_openai_responses

logger = logging.getLogger(__name__)

#: The two endpoints a batch can go to. OpenAI's reasoning models take function calls only on the second.
CHAT_COMPLETIONS = "/v1/chat/completions"
RESPONSES = "/v1/responses"
#: The longest silence of the provider within one call.
_TIMEOUT_SECONDS = 60.0

_STATUS = {
    "validating": BatchStatus.VALIDATING,
    "in_progress": BatchStatus.IN_PROGRESS,
    "finalizing": BatchStatus.FINALIZING,
    "completed": BatchStatus.COMPLETED,
    "failed": BatchStatus.FAILED,
    "expired": BatchStatus.EXPIRED,
    "cancelling": BatchStatus.CANCELLING,
    "cancelled": BatchStatus.CANCELLED,
}


class OpenAIBatchClient(BatchProviderClient):
    """Batches at OpenAI, all on one *endpoint* and with one API key."""

    def __init__(self, api_key: str, base_url: str = OPENAI_URL, endpoint: str = CHAT_COMPLETIONS,
                 ssl_verify: Any = None) -> None:
        self.endpoint = endpoint
        self.api_key = api_key
        self._url = base_url.rstrip("/")
        self._http = httpx.AsyncClient(timeout=_TIMEOUT_SECONDS, verify=httpx_verify(ssl_verify),
                                       headers={"Authorization": f"Bearer {api_key}"})

    async def close(self) -> None:
        await self._http.aclose()

    async def submit_batch(self, job: BatchJob, storage_path: Path) -> str:
        name = f"batch job {job.job_id}"
        # In a thread: attachments are read and encoded here.
        lines = await asyncio.to_thread(self._lines, job)
        uploaded = await create(
            lambda: self._ask("POST", "/files", f"Uploading {name}", model=job.model, data={"purpose": "batch"},
                              files={"file": (f"batch_{job.job_id}.jsonl", lines, "application/jsonl")}),
            f"the file of OpenAI {name}", twice_is_free=True)
        if job.cancel_requested:
            raise RuntimeError(f"OpenAI {name} was cancelled before it was created")
        batch = await create(
            lambda: self._ask("POST", "/batches", f"Creating {name}", model=job.model, json={
                "input_file_id": uploaded.json()["id"], "endpoint": self.endpoint, "completion_window": "24h",
                "metadata": {"model": job.model}}),
            f"OpenAI {name}")
        return batch.json()["id"]

    async def get_batch_status(self, provider_job_id: str) -> Dict[str, Any]:
        batch = await self._batch(provider_job_id)
        status = _STATUS.get(batch.get("status"))
        if status is None:
            logger.warning("OpenAI batch %s is in a state unknown here, taken as running: %r",
                           provider_job_id, batch.get("status"))
            status = BatchStatus.IN_PROGRESS
        return {"status": status.value, "error": _why(batch.get("errors")),
                "model": (batch.get("metadata") or {}).get("model") or batch.get("model")}

    async def get_batch_results(self, job: BatchJob) -> List[Dict[str, Any]]:
        batch = await self._batch(job.provider_job_id)
        requests = {request.custom_id: request for request in job.requests}
        chat = self._chat_clients()
        results = unsent_results(job)
        # Requests that were refused or ran out of time stand in a file of their own.
        for file_id in filter(None, (batch.get("output_file_id"), batch.get("error_file_id"))):
            answer = await self._ask("GET", f"/files/{file_id}/content",
                                     f"Reading the results of batch {job.provider_job_id}")
            results += [_result(line, requests, chat) for line in read_lines(answer.content)]
        return results

    async def cancel_batch(self, provider_job_id: str) -> None:
        await self._ask("POST", f"/batches/{provider_job_id}/cancel", f"Cancelling batch {provider_job_id}")

    async def _batch(self, provider_job_id: str) -> Dict[str, Any]:
        return (await self._ask("GET", f"/batches/{provider_job_id}", f"Reading batch {provider_job_id}")).json()

    async def _ask(self, method: str, path: str, operation: str, model: str = "", **content: Any) -> httpx.Response:
        return await ask(self._http, method, self._url + path, operation, provider="openai_batch", model=model, **content)

    def _chat_clients(self):
        # What only a gateway or an answer at once knows stays out.
        return chat_clients(self, build_openai_responses if self.endpoint == RESPONSES else build_openai_httpx,
                            api_key=self.api_key, base_url=self._url, service_tier=None, provider_routing=None,
                            plugins=None)

    def _lines(self, job: BatchJob) -> bytes:
        """The input file: a request per line."""
        chat = self._chat_clients()

        def line(request: BatchRequest) -> bytes:
            messages = [ChatMessage.model_validate(message) for message in request.messages]
            body = (chat(request)._build_payload(messages, request.tools or None) if self.endpoint == RESPONSES
                    else _chat_body(chat(request), messages, request.tools))
            return json.dumps({"custom_id": request.custom_id, "method": "POST", "url": self.endpoint,
                               "body": body}).encode()

        return b"\n".join(build_requests(job, line).values()) + b"\n"


def _chat_body(chat: HTTPXOpenAIClient, messages: List[ChatMessage],
               tools: Optional[List[Dict[str, Any]]]) -> Dict[str, Any]:
    """The Chat Completions request *chat* would send, with the limits as OpenAI itself names them."""
    rows = chat._serialize_messages(messages)
    chat._postprocess_messages_for_provider(rows)
    cache_key = derive_prompt_cache_key(chat.prompt_cache_key, messages) if chat.prompt_cache_key else None
    chat._apply_cache_breakpoints(rows, cache_key)
    body: Dict[str, Any] = {"model": chat.model, "messages": rows}
    chat._apply_gateway_extras(body, cache_key)
    if chat.thinking_level:
        body["reasoning_effort"] = chat.thinking_level
    elif chat.temperature is not None:  # a reasoning model takes none
        body["temperature"] = chat.temperature
    if chat.max_tokens:
        body["max_completion_tokens"] = chat.max_tokens
    chat._apply_tool_fields(body, tools, rows)
    return body


def _why(errors: Any) -> Optional[str]:
    """What a batch object says about the end of a batch that failed as a whole."""
    rows = errors.get("data") if isinstance(errors, dict) else None
    said = [row.get("message") or row.get("code") for row in rows or () if isinstance(row, dict)]
    return "; ".join(dict.fromkeys(filter(None, said))) or None


def _result(line: Dict[str, Any], requests: Dict[str, BatchRequest], chat) -> Dict[str, Any]:
    custom_id, response = line.get("custom_id") or "", line.get("response") or {}
    body, status = response.get("body") or {}, response.get("status_code") or 200
    if status >= 400 or line.get("error") or not body:
        error = line.get("error") or body.get("error") or {}
        said = error.get("message") or error.get("code") or "the batch holds no answer to this request"
        return failed_result(custom_id, f"HTTP {status}: {said}" if status >= 400 else said)
    # The model asked for tags the reasoning it may be sent back to; the body names a dated snapshot.
    request = requests.get(custom_id) or BatchRequest(custom_id=custom_id, model=body.get("model") or "")
    return answered(custom_id, lambda: chat(request)._format_response(body))
