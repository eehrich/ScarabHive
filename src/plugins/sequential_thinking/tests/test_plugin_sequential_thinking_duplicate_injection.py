"""The thinking state is appended when it changes, and never rewritten.

Until 18.09.2026 the hook deleted its previous block and inserted a fresh one
behind the system prompt on every call. A text that is rebuilt every step then
sits in the prompt HEAD, and the cached prefix behind it is invalid on every
call. The state is a turn now: appended at the end, left alone afterwards, and
written again only when it says something new.
"""
import pytest
from agent_system.hooks.plugin_hook import HookContext
from agent_system.llm.message_roles import DEVELOPER
from agent_system.llm.models import ChatMessage
from plugins.sequential_thinking.server import SequentialThinkingServer

MARKER = "sequential_thinking"


@pytest.fixture
def server(tmp_path):
    """Create SequentialThinkingServer instance for testing."""
    from agent_system.config import AgentSystemConfig, ToolServerConfig

    config = AgentSystemConfig(data_dir=tmp_path)
    # Flat, not under plugin_config: the server reads these off the config
    # object itself (ToolServerConfig allows extra fields), so nested they
    # were read by nobody and the fixture pinned nothing.
    server_config = ToolServerConfig(
        name="sequential_thinking",
        max_history_size=100,
        session_ttl_seconds=3600,
    )

    return SequentialThinkingServer("sequential_thinking", config, server_config)


async def think(server, session_id, thought="First thought about the problem"):
    result = await server.execute({
        "thought": thought, "thought_number": 1, "total_thoughts": 3,
        "next_thought_needed": True, "_session_id": session_id})
    assert result["status"] == "success", result
    return result


def blocks(context):
    return [msg for msg in context.messages
            if getattr(msg, "injected_by", None) == MARKER]


@pytest.mark.asyncio
async def test_an_unchanged_state_is_not_written_again(server):
    """The second call adds nothing -- that is what keeps the prefix cached."""
    context = HookContext(
        hook_type="inject_active_sessions",
        request_id="test_req_001",
        session_id="test_agent_session_1",
        messages=[
            ChatMessage(role="system", content="You are a helpful assistant."),
            ChatMessage(role="user", content="Hello")
        ]
    )

    await think(server, "test_agent_session_1")
    first = await server.on_pre_llm_call(context)
    assert first.modified is True
    assert len(blocks(context)) == 1
    assert context.messages[-1].role == DEVELOPER

    second = await server.on_pre_llm_call(context)

    assert second.modified is False, "nothing changed, so nothing may be written"
    assert len(blocks(context)) == 1


@pytest.mark.asyncio
async def test_no_session_writes_nothing_and_a_started_one_is_appended(server):
    """No advert for the tool: the first block is the first session."""
    context = HookContext(
        hook_type="inject_active_sessions",
        request_id="test_req_002",
        session_id="test_agent_session_2",
        messages=[
            ChatMessage(role="system", content="You are a helpful assistant."),
            ChatMessage(role="user", content="Let's think about this")
        ]
    )

    first = await server.on_pre_llm_call(context)
    assert first.modified is False
    assert blocks(context) == []

    await think(server, "test_agent_session_2")
    second = await server.on_pre_llm_call(context)

    assert second.modified is True
    current = blocks(context)
    assert len(current) == 1
    assert "## Active Sequential Thinking Session" in current[-1].content
    assert context.messages[-1] is current[-1], "the newest state is the last word"


@pytest.mark.asyncio
async def test_a_block_that_compaction_removed_comes_back(server):
    """Gone is the same case as never written."""
    context = HookContext(
        hook_type="inject_active_sessions",
        request_id="test_req_003",
        session_id="test_agent_session_3",
        messages=[ChatMessage(role="system", content="You are a helpful assistant.")]
    )

    await think(server, "test_agent_session_3")
    await server.on_pre_llm_call(context)
    assert len(blocks(context)) == 1

    context.messages = [msg for msg in context.messages
                        if getattr(msg, "injected_by", None) != MARKER]
    context.messages.append(ChatMessage(role="user", content="still there?"))
    result = await server.on_pre_llm_call(context)

    assert result.modified is True
    assert len(blocks(context)) == 1


@pytest.mark.asyncio
async def test_five_calls_with_nothing_happening_write_one_block(server):
    """A hook that runs every step must not grow the history by itself."""
    context = HookContext(
        hook_type="inject_active_sessions",
        request_id="test_req_004",
        session_id="test_agent_session_4",
        messages=[ChatMessage(role="system", content="You are a helpful assistant.")]
    )

    await think(server, "test_agent_session_4")
    for i in range(5):
        context.messages.append(ChatMessage(role="user", content=f"Message {i}"))
        result = await server.on_pre_llm_call(context)
        assert result.success is True

    assert len(blocks(context)) == 1


@pytest.mark.asyncio
async def test_the_block_goes_to_the_end_not_behind_the_system_prompt(server):
    """Position is the whole point: at the head it invalidates the cache."""
    context = HookContext(
        hook_type="inject_active_sessions",
        request_id="test_req_005",
        session_id="test_agent_session_5",
        messages=[
            ChatMessage(role="system", content="Main system prompt."),
            ChatMessage(role="user", content="Hello"),
            ChatMessage(role="assistant", content="Hi there!")
        ]
    )

    await think(server, "test_agent_session_5")
    await server.on_pre_llm_call(context)

    assert context.messages[-1] is blocks(context)[-1]
    assert [msg.content for msg in context.messages[:3]] == [
        "Main system prompt.", "Hello", "Hi there!"], \
        "everything that was there before must stay byte-identical"


@pytest.mark.asyncio
async def test_an_ended_session_says_so_once_and_then_falls_silent(server):
    """The old block would keep showing the session; one note supersedes it."""
    context = HookContext(
        hook_type="inject_active_sessions",
        request_id="test_req_006",
        session_id="test_agent_session_6",
        messages=[ChatMessage(role="user", content="Hello")]
    )
    session_id = (await think(server, "test_agent_session_6", "Ship it"))["session_id"]
    await server.on_pre_llm_call(context)
    assert "Ship it" in blocks(context)[-1].content

    cleared = await server.clear_history({"session_id": session_id})
    assert cleared["status"] == "success", cleared
    for _ in range(3):
        await server.on_pre_llm_call(context)

    current = blocks(context)
    assert len(current) == 2, [b.content for b in current]
    assert current[-1].content == SequentialThinkingServer.NOTHING_OPEN
