"""A scripted HTTP server on 127.0.0.1 for the tests of the LLM clients: the real transport, no mock of a client."""
from __future__ import annotations

import asyncio
import json
from typing import Any, Mapping, Optional


def status(code: int, body: str = "{}", headers: Optional[Mapping[str, str]] = None):
    """Answer with *body* at once."""
    async def script(writer):
        raw = body.encode()
        head = {"Content-Type": "application/json", "Content-Length": len(raw), "Connection": "close", **(headers or {})}
        writer.write(f"HTTP/1.1 {code} X\r\n".encode() + _lines(head) + raw)
        await writer.drain()
    return script


def sse(*events: bytes, then: str = "end", gap: float = 0.0, content_type: str = "text/event-stream"):
    """A chunked event stream, *gap* seconds between events; *then* "end" it, "hang", or "drop" the connection."""
    async def script(writer):
        writer.write(b"HTTP/1.1 200 OK\r\n" + _lines({"Content-Type": content_type, "Transfer-Encoding": "chunked"}))
        for event in events:
            await asyncio.sleep(gap)
            writer.write(f"{len(event):X}\r\n".encode() + event + b"\r\n")
            await writer.drain()
        if then == "hang":
            await asyncio.sleep(3600)
        elif then == "end":
            writer.write(b"0\r\n\r\n")
            await writer.drain()
    return script


def silent():
    """Take the request and never answer."""
    async def script(writer):
        await asyncio.sleep(3600)
    return script


def _lines(headers: Mapping[str, Any]) -> bytes:
    return "".join(f"{name}: {value}\r\n" for name, value in headers.items()).encode() + b"\r\n"


class Upstream:
    """One script per connection, the last one repeated."""

    def __init__(self, *scripts) -> None:
        self.scripts = list(scripts)
        self.hits = 0
        #: The body of each request, JSON read, its first line, and its headers by their lower-case names.
        self.bodies: list = []
        self.targets: list[str] = []
        self.headers: list[dict[str, str]] = []
        #: Set when a client hung up on a connection.
        self.client_closed = asyncio.Event()
        self._tasks: set = set()

    async def __aenter__(self) -> "Upstream":
        self._server = await asyncio.start_server(self._serve, "127.0.0.1", 0)
        self.port = self._server.sockets[0].getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        return self

    async def __aexit__(self, *exc) -> None:
        for task in self._tasks:
            task.cancel()
        self._server.close()

    async def _serve(self, reader, writer) -> None:
        self._tasks.add(asyncio.current_task())
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            first, *lines = head.decode("latin-1").split("\r\n")
            headers = {name.lower(): value.strip() for name, _, value in (line.partition(":") for line in lines if line)}
            body = await reader.readexactly(int(headers.get("content-length", 0)))
        except (asyncio.IncompleteReadError, ConnectionError):
            writer.close()
            return
        self.targets.append(first)
        self.headers.append(headers)
        is_json = "json" in headers.get("content-type", "")
        self.bodies.append((json.loads(body) if is_json else body) if body else None)
        watch = asyncio.create_task(self._watch_close(reader))
        self._tasks.add(watch)
        script = self.scripts[min(self.hits, len(self.scripts) - 1)]
        self.hits += 1
        try:
            await script(writer)
        finally:
            writer.close()

    async def _watch_close(self, reader) -> None:
        try:
            await reader.read()
        except ConnectionError:
            pass
        self.client_closed.set()


class Hooks:
    """What the client reports to pre_llm_request and post_llm_response."""

    def __init__(self, client, on_post=None) -> None:
        self.pre: list = []
        self.post: list = []

        async def pre(info):
            self.pre.append(info)

        async def post(info):
            self.post.append(info)
            if on_post:
                on_post(info)

        client.set_llm_hooks(on_pre_request=pre, on_post_response=post)


async def drain(chunks, on_chunk=None) -> None:
    async for chunk in chunks:
        if on_chunk:
            on_chunk(chunk)


async def ask(client, streaming: bool, messages, tools=(), **kwargs) -> dict[str, Any]:
    """The answer of the client's streamed or whole request path."""
    if not streaming:
        return await client.chat_tools(messages, list(tools), **kwargs)
    final = None
    async for chunk in client.chat_tools_streaming(messages, list(tools), **kwargs):
        if chunk["type"] == "final":
            final = chunk
    assert final is not None, "the stream ended without a final chunk"
    return final
