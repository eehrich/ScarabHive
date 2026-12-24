"""What the clients of the providers' batch APIs share: the requests of a job, its creation, the errors."""
from __future__ import annotations

import asyncio
import json
import logging
from typing import TYPE_CHECKING, Any, Awaitable, Callable, Iterator, TypeVar

import httpx

from agent_system.llm.batch.base import BatchNotFoundError, BatchProviderClient
from agent_system.llm.batch.models import BatchJob, BatchRequest

from .errors import asked_wait, status_of, typed_error, with_cause
from .network_errors import NETWORK_ERRORS, NEVER_SENT, is_permanent_network_error

if TYPE_CHECKING:
    from agent_system.config.models import LLMModelConfig

__all__ = ["answered", "ask", "batch_error", "build_requests", "chat_clients", "create", "failed_result",
           "read_lines", "unsent_results"]

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: The waits between the attempts to create something at a provider.
_WAITS = (1.0, 2.0, 4.0)
#: The provider was too busy to take the request.
_NOT_TAKEN = frozenset({503, 529})
#: How much of a refusal's body an error repeats.
_SAID_CHARS = 2000
_UNSENT = "unsent"


def chat_clients(client: BatchProviderClient, build: Callable[["LLMModelConfig"], T],
                 **settings: Any) -> Callable[[BatchRequest], T]:
    """A function that gives what *build* makes of a request's model entry, *settings* in place of its own: the
    client that would answer the request at once. Requests of the same entry share one."""
    from agent_system.config.models import LLMModelConfig

    built: dict[str, T] = {}

    def chat(request: BatchRequest) -> T:
        entry = client.config_for(request) or LLMModelConfig(provider="batch", model=request.model)
        limits = {name: value for name in ("max_tokens", "thinking_budget", "thinking_level", "safety_settings")
                  if (value := getattr(request, name)) is not None}
        entry = entry.model_copy(update={"model": request.model, **limits, **settings})
        key = entry.model_dump_json()
        if key not in built:
            built[key] = build(entry)
        return built[key]

    return chat


def build_requests(job: BatchJob, build: Callable[[BatchRequest], T]) -> dict[str, T]:
    """What *build* makes of each request, by its custom_id.

    A request it fails on is left out and answered by `unsent_results`: the others of the job belong to
    other callers. Raises when nothing is left to send.
    """
    built, unsent = {}, {}
    failure = None
    for request in job.requests:
        try:
            built[request.custom_id] = build(request)
        except Exception as error:
            logger.warning("Request %s stays out of batch job %s", request.custom_id, job.job_id, exc_info=error)
            unsent[request.custom_id] = f"The request could not be built: {type(error).__name__}: {error}"
            failure = error
    job.metadata[_UNSENT] = unsent
    if failure is not None and not built:
        raise failure
    return built


def unsent_results(job: BatchJob) -> list[dict[str, Any]]:
    """The results of the requests `build_requests` left out."""
    return [failed_result(custom_id, why) for custom_id, why in job.metadata.get(_UNSENT, {}).items()]


def answered(custom_id: str, read: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """The result of a request whose response *read* makes of the provider's answer.

    An answer it fails on costs its own request only: the others of the job belong to other callers.
    """
    try:
        return {"custom_id": custom_id, "response": read(), "error": None}
    except Exception as error:
        logger.warning("The batch answer to request %s cannot be read", custom_id, exc_info=error)
        return failed_result(custom_id, f"The answer could not be read: {type(error).__name__}: {error}")


def read_lines(content: bytes) -> Iterator[dict[str, Any]]:
    """The objects of a JSONL file. A line that is none is left out, for the sake of the others."""
    for number, line in enumerate(content.split(b"\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("no JSON object")
        except ValueError as error:
            logger.warning("Line %d of the batch results cannot be read: %s", number, error)
            continue
        yield row


def failed_result(custom_id: str, message: str) -> dict[str, Any]:
    """The result of a request that has no answer."""
    return {"custom_id": custom_id, "response": None, "error": {"message": message}}


async def create(call: Callable[[], Awaitable[T]], what: str, *, twice_is_free: bool = False) -> T:
    """The result of *call*, which creates *what* at the provider.

    Repeated while the provider cannot have taken it: a second batch would run, and be paid, beside the
    first. Where a second one costs nothing (*twice_is_free*), after any broken connection and any 5xx.
    """
    errors = NETWORK_ERRORS if twice_is_free else NEVER_SENT
    for wait in _WAITS:
        try:
            return await call()
        except Exception as error:
            status = status_of(error) or 0
            if is_permanent_network_error(error) or not (
                    isinstance(error, errors) or status in _NOT_TAKEN or (twice_is_free and status >= 500)):
                raise
            logger.warning("Creating %s failed, next attempt in %gs: %s: %s", what, wait, type(error).__name__, error)
        await asyncio.sleep(wait)
    return await call()


async def ask(http: httpx.AsyncClient, method: str, url: str, operation: str, *, provider: str, model: str = "",
              **content: Any) -> httpx.Response:
    """The answer to one call of a batch API. One that failed raises what `batch_error` makes of it."""
    try:
        response = await http.request(method, url, **content)
    except (httpx.TransportError, httpx.DecodingError) as error:
        raise batch_error(error, operation, provider=provider, model=model)
    if response.is_success:
        return response
    said = f"HTTP {response.status_code}: {operation}: {response.text[:_SAID_CHARS]}"
    raise _typed(httpx.HTTPStatusError(said, request=response.request, response=response), said, provider, model)


def batch_error(error: Exception, operation: str, *, provider: str, model: str = "") -> BaseException:
    """What to raise for a failed call of a batch API: its `typed_error`.

    *model*: the one a batch is created for. Without it the call names a batch, and a 404 is a `BatchNotFoundError`.
    A lost connection stays an httpx error: as an `LLMConnectionError` it would cost the model, while the
    synchronous API may still answer.
    """
    return _typed(error, f"{operation}: {error if str(error) else type(error).__name__}", provider, model)


def _typed(error: Exception, said: str, provider: str, model: str) -> BaseException:
    if isinstance(error, httpx.DecodingError):  # a body damaged on its way
        return with_cause(httpx.ReadError(said), error)
    if isinstance(error, httpx.TransportError):
        return with_cause(type(error)(said), error)
    if status_of(error) == 404 and not model:
        return with_cause(BatchNotFoundError(said), error)
    return with_cause(
        typed_error(error, provider=provider, model=model, message=said, retry_after=asked_wait(error)), error)
