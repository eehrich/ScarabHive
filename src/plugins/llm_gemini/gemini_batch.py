"""Gemini's Batch API through Google's SDK: the requests of a job go inline, their answers come back inline.

A request is built and an answer read by what the chat client uses, so both routes send and return the same.
"""
from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, TypeVar

import httpx

from agent_system.llm.batch.base import BatchProviderClient
from agent_system.llm.batch.models import BatchJob, BatchRequest, BatchStatus
from agent_system.llm.models import ChatMessage
from agent_system.llm.tls import httpx_verify
from plugins.llm_common.batch_http import (
    answered, batch_error, build_requests, chat_clients, create, failed_result, unsent_results,
)

from .gemini_answer import GeminiAnswer
from .gemini_rest import DEFAULT_BASE_URL
from .gemini_sdk_common import genai, rest_shape, sdk_options, types
from .gemini_sdk_convert import sdk_request
from .provider import build_gemini_sdk

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: The longest wait for the provider in one call.
_TIMEOUT_SECONDS = 120.0

_STATUS = {
    "JOB_STATE_UNSPECIFIED": BatchStatus.SUBMITTED,
    "JOB_STATE_QUEUED": BatchStatus.SUBMITTED,
    "JOB_STATE_PENDING": BatchStatus.SUBMITTED,
    "JOB_STATE_RUNNING": BatchStatus.IN_PROGRESS,
    "JOB_STATE_UPDATING": BatchStatus.IN_PROGRESS,
    "JOB_STATE_PAUSED": BatchStatus.IN_PROGRESS,
    "JOB_STATE_CANCELLING": BatchStatus.CANCELLING,
    "JOB_STATE_SUCCEEDED": BatchStatus.COMPLETED,
    "JOB_STATE_PARTIALLY_SUCCEEDED": BatchStatus.COMPLETED,
    "JOB_STATE_FAILED": BatchStatus.FAILED,
    "JOB_STATE_CANCELLED": BatchStatus.CANCELLED,
    "JOB_STATE_EXPIRED": BatchStatus.EXPIRED,
}


class GeminiBatchClient(BatchProviderClient):
    """Batch jobs at Google, with one API key."""

    def __init__(self, api_key: str, base_url: str = DEFAULT_BASE_URL, ssl_verify: Any = True) -> None:
        self.api_key = api_key
        self._url = base_url.rstrip("/")
        self._http = httpx.Client(verify=httpx_verify(ssl_verify))
        self._sdk_client = genai.Client(api_key=api_key, http_options=sdk_options(
            base_url, ssl_verify, httpx_client=self._http, timeout=int(_TIMEOUT_SECONDS * 1000)))

    async def close(self) -> None:
        self._sdk_client.close()
        self._http.close()

    async def submit_batch(self, job: BatchJob, storage_path: Path) -> str:
        # In a thread: attachments are read and encoded here.
        requests = await asyncio.to_thread(self._inlined, job)
        created = await create(
            lambda: self._ask(f"Creating batch job {job.job_id}", lambda: self._sdk_client.batches.create(
                model=job.model, src=list(requests.values()), config={"display_name": f"batch_{job.job_id}"}), job.model),
            f"Gemini batch job {job.job_id}")
        return created.name

    async def get_batch_status(self, provider_job_id: str) -> Dict[str, Any]:
        batch = await self._get(provider_job_id)
        state = batch.state.name if batch.state else "none"
        status = _STATUS.get(state)
        if status is None:
            logger.warning("Gemini batch %s is in a state unknown here, taken as running: %s", provider_job_id, state)
            status = BatchStatus.IN_PROGRESS
        why = batch.error.message if batch.error else None
        if status is BatchStatus.FAILED and not why:
            why = await asyncio.to_thread(self._why, provider_job_id)
        return {"status": status.value, "model": (batch.model or "").removeprefix("models/") or None, "error": why}

    def _why(self, provider_job_id: str) -> Optional[str]:
        """Why a batch failed. Google's answer says it, the SDK leaves it out of its object."""
        try:
            answer = self._http.get(f"{self._url}/{provider_job_id}", headers={"x-goog-api-key": self.api_key},
                                    timeout=_TIMEOUT_SECONDS)
            return answer.json()["error"]["message"]
        except (httpx.HTTPError, ValueError, LookupError, TypeError) as error:
            logger.warning("Gemini does not say why batch %s failed: %r", provider_job_id, error)
            return None

    async def get_batch_results(self, job: BatchJob) -> List[Dict[str, Any]]:
        batch = await self._get(job.provider_job_id)
        results = unsent_results(job)
        unsent = {result["custom_id"] for result in results}
        sent = [request.custom_id for request in job.requests if request.custom_id not in unsent]
        answers = (batch.dest.inlined_responses if batch.dest else None) or []
        for position, answer in enumerate(answers):
            # Google returns the requests' metadata, and the answers in their order
            custom_id = (answer.metadata or {}).get("key") or (sent[position] if position < len(sent) else "")
            results.append(_result(custom_id, answer))
        return results

    async def cancel_batch(self, provider_job_id: str) -> None:
        await self._ask(f"Cancelling batch {provider_job_id}",
                        lambda: self._sdk_client.batches.cancel(name=provider_job_id))

    async def _get(self, provider_job_id: str) -> "types.BatchJob":
        return await self._ask(f"Reading batch {provider_job_id}",
                               lambda: self._sdk_client.batches.get(name=provider_job_id))

    async def _ask(self, operation: str, call: Callable[[], T], model: str = "") -> T:
        try:
            # In a thread: a job or its answers are megabytes to the SDK's types and to JSON.
            return await asyncio.to_thread(call)
        except Exception as error:
            raise batch_error(error, operation, provider="gemini_batch", model=model)

    def _inlined(self, job: BatchJob) -> Dict[str, "types.InlinedRequest"]:
        """The requests as the chat clients of their model entries would send them."""
        chat = chat_clients(self, build_gemini_sdk, api_key=self.api_key)

        def inlined(request: BatchRequest) -> "types.InlinedRequest":
            contents, config = sdk_request(chat(request).request_body(
                [ChatMessage.model_validate(message) for message in request.messages], request.tools or []))
            return types.InlinedRequest(contents=contents, config=config, metadata={"key": request.custom_id})

        return build_requests(job, inlined)


def _result(custom_id: str, answer: "types.InlinedResponse") -> Dict[str, Any]:
    if answer.error:
        return failed_result(custom_id, answer.error.message or str(answer.error))
    if answer.response is None:
        return failed_result(custom_id, "Gemini returned neither an answer nor an error for this request")
    return answered(custom_id, lambda: _response(answer.response))


def _response(answer: "types.GenerateContentResponse") -> Dict[str, Any]:
    read = GeminiAnswer(streamed=False)
    read.feed(rest_shape(answer))
    read.require_answer("gemini_batch", answer.model_version or "")
    return read.result(retried=False)
