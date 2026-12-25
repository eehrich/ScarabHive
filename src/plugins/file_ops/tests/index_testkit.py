"""A real file_ops server over a small tree, with its semantic index in a store of its own and a cheap stand-in for
the embedding model. For the tests of the index, of its hits and of the changed-files notice."""
from __future__ import annotations

import asyncio
import hashlib
import os
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from agent_system.config import AgentSystemConfig, ToolServerConfig
from agent_system.llm.models import ChatMessage
from plugins.file_ops.server import FileOpsServer


def words(texts):
    """Vectors where shared words mean nearness: what compute_embeddings is replaced with."""
    out = []
    for text in texts:
        vector = [0.01] * 384
        for word in re.findall(r"[^\W_]+", text.lower()):
            vector[int(hashlib.md5(word.encode("utf-8"), usedforsecurity=False).hexdigest(), 16) % 384] += 1.0
        out.append(vector)
    return out


def write(root: Path, files: dict) -> Path:
    """*files* (relative path -> text or bytes) below *root*, all of it out of the racy window."""
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content if isinstance(content, bytes) else content.encode("utf-8"))
    age(root)
    return root


def age(root: Path, seconds: float = 600) -> None:
    past = time.time() - seconds
    for path in [*root.rglob("*"), root]:
        os.utime(path, (past, past))


def make(roots, store: Path, name: str = "idx", require_root: bool = False, **search) -> FileOpsServer:
    config = ToolServerConfig(type="file_ops", enabled=True, require_root=require_root)
    config.allowed_directories = [str(root) for root in (roots if isinstance(roots, (list, tuple)) else [roots])]
    config.search = {"enable_semantic_search": True, "enable_indexing": True, "index_on_startup": False,
                     "chroma_db_path": str(store), **search}
    return FileOpsServer(name, AgentSystemConfig(), config)


async def call(server, action: str, **params):
    return await server.call_with_status(f"{server.name}_{action}", params)


async def hits(server, query: str, **params):
    """The hits of a semantic search, which has to succeed."""
    answer = await call(server, "semantic_search", query=query, **params)
    assert answer["status"] == "success", answer
    return answer["results"]


async def until(condition, seconds: float = 30.0) -> None:
    for _ in range(int(seconds / 0.02)):
        if condition():
            return
        await asyncio.sleep(0.02)
    raise AssertionError("it never came to that")


def turns(earlier=(), minutes_ago: float = 5):
    """An answered turn, *earlier* messages, and the head of the next turn."""
    now = datetime.now(timezone.utc)
    return [ChatMessage(role="user", content="first", timestamp=now - timedelta(minutes=minutes_ago)),
            ChatMessage(role="assistant", content="done", timestamp=now - timedelta(minutes=minutes_ago - 0.1)),
            *earlier, ChatMessage(role="user", content="next", timestamp=now)]


def answered(messages):
    """*messages*, the model's answer to them and the head of the turn after."""
    now = datetime.now(timezone.utc)
    return [*messages, ChatMessage(role="assistant", content="ok", timestamp=now),
            ChatMessage(role="user", content="and now", timestamp=now)]


async def look(server, messages=None, session: str = "s1"):
    """What the notice sends to the model for *messages*, and the lines it adds to them ([] for no note)."""
    context = SimpleNamespace(messages=turns() if messages is None else messages, hook_config={}, session_id=session)
    result = await server.on_pre_llm_call(context)
    if not result.modified:
        return context.messages, []
    return context.messages, [line for line in context.messages[-1].content.splitlines()
                              if line.startswith(("added: ", "changed: ", "removed: "))]
