"""Every chat client reads and encodes attachments in a worker thread.

On the event loop a large image or a recording stops every session of the server for as long as it takes.
"""
from __future__ import annotations

import asyncio
import functools
import importlib
import threading
from pathlib import Path

import pytest
from PIL import Image

from agent_system.config.models import LLMModelConfig
from agent_system.llm.models import ChatMessage, MultimodalToolContent

FACTORIES = {
    "openai": ("plugins.llm_openai.provider.build_openai", {}),
    "openai_httpx": ("plugins.llm_openai_compat.provider.build_openai_httpx", {}),
    "openai_responses": ("plugins.llm_openai_compat.provider.build_openai_responses", {}),
    "anthropic": ("plugins.llm_anthropic.provider.build_anthropic", {"max_tokens": 1000}),
    "gemini": ("plugins.llm_gemini.provider.build_gemini", {}),
    "gemini_sdk": ("plugins.llm_gemini.provider.build_gemini_sdk", {}),
    "ollama": ("plugins.llm_ollama.provider.build_ollama", {"ollama_mode": "native"}),
}
TOOLS = [{"type": "function", "function": {"name": "render", "description": "", "parameters": {
    "type": "object", "properties": {}}}}]


@functools.cache
def _client(route: str):
    factory, keys = FACTORIES[route]
    module, _, build = factory.rpartition(".")
    return getattr(importlib.import_module(module), build)(LLMModelConfig(
        provider=route, model="some/model", api_key="test-key", base_url="https://api.example.com/v1",
        capabilities={"image_input": True, "tools": True}, **keys))


class ReadyToSend(BaseException):
    """The request is built; no retry arm catches it."""


async def _call(client, method: str, messages: list) -> None:
    if method == "chat":
        await client.chat(messages)
    elif method == "chat_tools":
        await client.chat_tools(messages, TOOLS)
    else:
        async for _ in client.chat_tools_streaming(messages, TOOLS):
            pass


@pytest.mark.parametrize("route, method", [
    *((route, method) for route in FACTORIES for method in ("chat_tools", "chat_tools_streaming")), ("anthropic", "chat")])
async def test_the_loop_turns_while_an_attachment_is_read(route, method, tmp_path, monkeypatch):
    messages, in_time = _behind_a_slow_disk(tmp_path, monkeypatch)
    client = _client(route)
    monkeypatch.setattr(client, "_notify_pre_request", _ready)

    with pytest.raises(ReadyToSend):
        await _call(client, method, messages)

    assert in_time == [True]


@pytest.mark.parametrize("goes_on", [False, True], ids=["a fresh run", "a run it resumes"])
async def test_the_loop_turns_while_a_coding_cli_reads_an_attachment(goes_on, tmp_path, monkeypatch):
    """A call that goes on from an earlier run renders its new messages for themselves."""
    from agent_system.core.request_context import current_run_session, current_run_user
    from agent_system.tools.status import current_request_id
    from plugins.llm_coding_cli import client as client_module
    from plugins.llm_coding_cli.conversation import Conversations, known

    messages, in_time = _behind_a_slow_disk(tmp_path, monkeypatch)
    client = client_module.CodingCliClient("claude_code", "cc", context_window=200_000)
    sent = []

    async def ready(payload_info):
        sent.append(payload_info["payload"])
        raise ReadyToSend

    monkeypatch.setattr(client, "_notify_pre_request", ready)
    monkeypatch.setattr(client, "_server", object)
    monkeypatch.setattr(client_module, "CONVERSATIONS", Conversations())
    if goes_on:
        client_module.CONVERSATIONS.remember(("cc", "", "", "{}", "ada", "s1"), known("r1", messages[:1], ""))
    for var, value in ((current_request_id, "req-1"), (current_run_user, "ada"), (current_run_session, "s1")):
        var.set(value)

    with pytest.raises(ReadyToSend):
        await client.chat_tools(messages, [])

    assert in_time == [True]
    assert sent[0].get("resume") == ("r1" if goes_on else None) and len(sent[0]["_media"]) == 1


async def _ready(payload_info):
    raise ReadyToSend


def _behind_a_slow_disk(tmp_path, monkeypatch) -> tuple[list, list[bool]]:
    """A tool's picture in a conversation, and whether each read of it was answered in time: the disk answers only once
    the loop has turned. Read on the loop, that never comes.
    """
    shot = tmp_path / "shot.png"
    Image.new("RGB", (8, 8), "red").save(shot)
    messages = [ChatMessage(role="user", content="render it"),
                ChatMessage(role="assistant", content="", tool_calls=[
                    {"id": "c1", "type": "function", "function": {"name": "render", "arguments": "{}"}}]),
                ChatMessage(role="tool", name="render", tool_call_id="c1", content="{}", multimodal_content=[
                    MultimodalToolContent(type="image", path=str(shot), mime_type="image/png")])]
    loop, turned = asyncio.get_running_loop(), threading.Event()
    in_time: list[bool] = []
    read_bytes = Path.read_bytes

    def slow_disk(path):
        if path == shot:
            turned.clear()
            loop.call_soon_threadsafe(turned.set)
            in_time.append(turned.wait(2))
        return read_bytes(path)

    monkeypatch.setattr(Path, "read_bytes", slow_disk)
    return messages, in_time
