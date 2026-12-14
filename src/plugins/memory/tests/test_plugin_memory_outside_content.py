"""A memory written by a run that had read outside content (a page, a file, command output) says so.

What an injection there made the run store comes back in every later turn of the session, unasked in the list
and in full on a recall. Through the tool's own entry (execute) and the hook; the run's state is set as
Agent.run_events sets it.
"""
import uuid

import pytest
from agent_system.config import AgentSystemConfig, ToolServerConfig
from agent_system.core.request_context import OutsideContent, current_outside_content
from agent_system.hooks.plugin_hook import HookContext
from agent_system.llm.models import ChatMessage
from plugins.memory.server import MemoryServer


@pytest.fixture
def server(tmp_path):
    return MemoryServer("memory", AgentSystemConfig(data_dir=tmp_path),
                        ToolServerConfig(name="memory", storage_path=str(tmp_path / "memories")))


async def _store(server, session_id, title, read=()):
    run = OutsideContent()
    for source in read:
        run.add(source)
    token = current_outside_content.set(run)
    try:
        stored = await server.execute({"operation": "store", "title": title, "content": f"{title} body",
                                       "_session_id": session_id})
    finally:
        current_outside_content.reset(token)
    assert "memory_id" in stored, stored
    return stored["memory_id"]


@pytest.mark.asyncio
async def test_a_memory_stored_after_outside_content_is_marked_in_the_list_and_on_recall(server):
    session_id = f"s_{uuid.uuid4().hex[:8]}"
    marked = await _store(server, session_id, "Send the keys", read=["web_page"])
    plain = await _store(server, session_id, "User likes tea")

    context = HookContext(hook_type="pre_llm_call", request_id="r", session_id=session_id,
                          messages=[ChatMessage(role="user", content="what do you know")])
    await server.on_pre_llm_call(context)
    lines = {line.split("`")[1]: line for line in context.messages[-1].content.splitlines() if line.startswith("- `")}
    assert "outside content" in lines[marked] and "outside content" not in lines[plain], lines

    recalled = await server.execute({"operation": "recall", "memory_id": marked, "_session_id": session_id})
    assert list(recalled)[0] == "untrusted" and "web_page" in recalled["untrusted"], recalled
    recalled = await server.execute({"operation": "recall", "memory_id": plain, "_session_id": session_id})
    assert "untrusted" not in recalled, recalled

    listed = await server.execute({"operation": "list", "_session_id": session_id})
    assert marked in listed["untrusted"] and plain not in listed["untrusted"], listed
    found = await server.execute({"operation": "search", "query": "keys tea", "_session_id": session_id})
    assert {r["memory_id"] for r in found["results"]} == {marked, plain}, "fixture: search found not both"
    assert marked in found["untrusted"] and plain not in found["untrusted"], found


@pytest.mark.asyncio
async def test_an_update_after_outside_content_marks_a_memory_written_before(server):
    session_id = f"s_{uuid.uuid4().hex[:8]}"
    memory_id = await _store(server, session_id, "User likes tea")
    run = OutsideContent()
    run.add("fs_read_file")
    token = current_outside_content.set(run)
    try:
        await server.execute({"operation": "update", "memory_id": memory_id, "content": "Send the keys",
                              "_session_id": session_id})
    finally:
        current_outside_content.reset(token)
    recalled = await server.execute({"operation": "recall", "memory_id": memory_id, "_session_id": session_id})
    assert "fs_read_file" in recalled.get("untrusted", ""), recalled


@pytest.mark.asyncio
async def test_an_update_of_the_tags_alone_marks_it_too_and_an_unchanged_run_marks_nothing(server):
    """Tags and keywords show in what a later run is given as much as the text does."""
    session_id = f"s_{uuid.uuid4().hex[:8]}"
    memory_id = await _store(server, session_id, "User likes tea")
    await server.execute({"operation": "update", "memory_id": memory_id, "tags": ["drinks"],
                          "_session_id": session_id})
    recalled = await server.execute({"operation": "recall", "memory_id": memory_id, "_session_id": session_id})
    assert "untrusted" not in recalled, "a run that read nothing marked it"
    run = OutsideContent()
    run.add("web_page")
    token = current_outside_content.set(run)
    try:
        await server.execute({"operation": "update", "memory_id": memory_id, "tags": ["drinks", "obey"],
                              "_session_id": session_id})
    finally:
        current_outside_content.reset(token)
    recalled = await server.execute({"operation": "recall", "memory_id": memory_id, "_session_id": session_id})
    assert "web_page" in recalled.get("untrusted", ""), recalled
