"""Gemini through Google's ``google-genai`` SDK."""
from __future__ import annotations

import asyncio
import importlib
import importlib.util
import os
from contextlib import aclosing
from typing import Any, AsyncIterator, Awaitable

from agent_system.llm.retry_utils import execute_with_cancellation
from plugins.llm_common.answers import AnswerFailed
from plugins.llm_common.errors import lost_connection, status_of
from plugins.llm_common.streams import StreamWatch

from .gemini_chat import GeminiChat
from .gemini_sdk_common import genai, rest_shape, sdk_options
from .gemini_sdk_convert import sdk_request

#: How many chunks may have arrived unread when a stream is given up.
_MAX_UNREAD = 1000


class GeminiSDKClient(GeminiChat):
    """Gemini over the official SDK. Its connections are its own: of an entry's timeouts it takes only the read one."""

    PROVIDER = "gemini_sdk"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        # The SDK itself is imported on the first call. What makes that call fail for good is found here,
        # where Agent.__init__ turns it into the warning at start-up: a missing package, a missing key.
        if importlib.util.find_spec("google.genai") is None:
            raise ImportError("google-genai is not installed (provider gemini_sdk needs it)")
        if not self.api_key and not any(os.environ.get(name) for name in
                                        ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_GENAI_USE_VERTEXAI")):
            raise ValueError("gemini_sdk needs an api_key: none configured, and none of "
                             "GOOGLE_API_KEY / GEMINI_API_KEY / GOOGLE_GENAI_USE_VERTEXAI is set")
        self._sdk_client = None

    @property
    def _client(self):
        """The SDK client, built on first use."""
        if self._sdk_client is None:
            self._sdk_client = genai.Client(api_key=self.api_key or None,
                                            http_options=sdk_options(self.base_url, self.verify))
        return self._sdk_client

    @_client.setter
    def _client(self, value) -> None:
        self._sdk_client = value

    async def close(self) -> None:
        """The next request builds a client of its own."""
        client, self._sdk_client = self._sdk_client, None
        if client is not None:
            client.close()
            await client.aio.aclose()

    def _shown_url(self, streaming: bool) -> str:
        return ""  # the SDK's own affair: in Vertex mode it is another host

    async def _pieces(self, body: dict[str, Any], cancellation_token, streaming: bool) -> AsyncIterator[dict[str, Any]]:
        contents, config = await asyncio.to_thread(sdk_request, body)
        request = {"model": self.model, "contents": contents, "config": config}
        models = self._client.aio.models
        try:
            if streaming:
                async with aclosing(self._cancellable_stream(
                        models.generate_content_stream(**request), cancellation_token)) as chunks:
                    async for chunk in chunks:
                        yield rest_shape(chunk)
            else:
                yield rest_shape(await self._cancellable_request(models.generate_content(**request), cancellation_token))
        except Exception as error:
            if status_of(error) is not None or lost_connection(error):
                raise
            # A success whose body is none, or an error event without a status.
            raise AnswerFailed(f"unreadable answer: {type(error).__name__}: {error}", provider=self.PROVIDER,
                               model=self.model) from error

    async def _cancellable_request(self, call: Awaitable[Any], cancellation_token) -> Any:
        """The result of an SDK *call*, for at most the read timeout; a cancel ends the wait at once."""
        try:
            return await asyncio.wait_for(execute_with_cancellation(call, cancellation_token), self.read_timeout)
        except TimeoutError:
            raise TimeoutError(f"No answer within {self.read_timeout:g}s") from None

    async def _cancellable_stream(self, call: Awaitable[Any], cancellation_token) -> AsyncIterator[Any]:
        """The chunks of a streamed SDK *call*, none more than the read timeout after the one before."""
        chunks = await self._cancellable_request(call, cancellation_token)
        try:
            with StreamWatch(cancellation_token) as watch:
                while True:
                    try:
                        chunk = await watch.next(chunks, self.read_timeout)
                    except StopAsyncIteration:
                        return
                    yield chunk
        finally:
            await _hang_up(chunks)


async def _hang_up(chunks: Any) -> None:
    """Close the connection under *chunks*, the SDK's stream, unless it has ended.

    ``aclose()`` ends the outermost of the SDK's nested generators; the one that holds the connection stays
    until the garbage collector comes. A read that is cancelled ends them all.
    """
    for _ in range(_MAX_UNREAD):
        read = asyncio.ensure_future(chunks.__anext__())
        await asyncio.sleep(0)  # it takes a chunk that is there, or waits for the network
        read.cancel()
        await asyncio.wait({read})
        if read.cancelled() or read.exception() is not None:
            return
