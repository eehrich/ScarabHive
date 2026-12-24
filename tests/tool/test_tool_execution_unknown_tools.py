"""
Tests for handling unknown/hallucinated tool calls.

When an LLM hallucinates a tool name, the agent should return an error message
instead of crashing with a RuntimeError.
"""
import json
import pytest
from unittest.mock import AsyncMock, MagicMock

from agent_system.servers.agent.components.tool_execution import ToolExecutionManager
from tool_execution_test_helpers import execute_tools_collect


@pytest.fixture
def empty_registry():
    """Create an empty registry."""
    registry = MagicMock()
    registry.list = MagicMock(return_value=[])
    registry.get = MagicMock(return_value=None)
    return registry


@pytest.fixture
def mock_agent():
    """Create a mock agent without the hallucinated tool."""
    agent = MagicMock()
    agent.name = "test_agent"
    agent.agent_config = MagicMock()
    agent.agent_config.timeouts = MagicMock()
    agent.agent_config.timeouts.tool_cleanup_timeout = 30.0
    
    # Mock _get_server_from_any_registry to return None (tool not found)
    agent._get_server_from_any_registry = MagicMock(return_value=None)
    
    # Mock tool integration manager
    agent._tool_integration_manager = MagicMock()
    agent._tool_integration_manager.tool_integration = None
    
    # Mock registry (empty)
    agent.registry = MagicMock()
    agent.registry.list = MagicMock(return_value=[])
    agent.registry.get = MagicMock(return_value=None)
    
    return agent


@pytest.fixture
def tool_execution_manager(empty_registry, mock_agent):
    """Create a ToolExecutionManager with empty registry and mock agent."""
    return ToolExecutionManager(registry=empty_registry, agent=mock_agent)


class TestUnknownToolHandling:
    """Test cases for handling unknown/hallucinated tools."""

    @pytest.mark.asyncio
    async def test_unknown_tool_returns_error_not_exception(self, tool_execution_manager):
        """Test that unknown tool returns error message instead of raising exception."""
        # Simulate LLM calling a tool it was offered whose server is gone: "voice_studio"
        tool_calls = [{
            "id": "call_123",
            "function": {
                "name": "voice_studio",
                "arguments": '{"operation": "create"}'
            }
        }]
        
        tool_name_mapping = {"voice_studio": "voice_studio"}
        step = 1
        request_id = "test_request_123"
        
        # Execute tools - should NOT raise exception
        tool_messages, events = await execute_tools_collect(tool_execution_manager,
            tool_calls, tool_name_mapping, step, request_id
        )
        
        # Verify we got an error message instead of an exception
        assert len(tool_messages) == 1
        message = tool_messages[0]
        
        assert message.role == "tool"
        assert message.tool_call_id == "call_123"
        assert message.name == "voice_studio"
        
        # Parse content to check error message
        content = json.loads(message.content)
        assert "error" in content
        assert "Unknown tool" in content["error"]
        assert "voice_studio" in content["error"]
        assert content.get("type") == "ToolNotFoundError"
        
        # Verify event was emitted
        assert len(events) == 1
        assert events[0]["type"] == "tool_error"
        assert events[0]["tool"] == "voice_studio"

    @pytest.mark.asyncio
    async def test_multiple_unknown_tools_all_return_errors(self, tool_execution_manager):
        """Test that multiple unknown tools all return error messages."""
        # Simulate LLM hallucinating multiple tools
        tool_calls = [
            {
                "id": "call_1",
                "function": {
                    "name": "voice_studio",
                    "arguments": '{}'
                }
            },
            {
                "id": "call_2",
                "function": {
                    "name": "fake_tool",
                    "arguments": '{}'
                }
            },
            {
                "id": "call_3",
                "function": {
                    "name": "nonexistent_plugin",
                    "arguments": '{}'
                }
            }
        ]
        
        tool_name_mapping = {
            "voice_studio": "voice_studio",
            "fake_tool": "fake_tool",
            "nonexistent_plugin": "nonexistent_plugin"
        }
        step = 1
        request_id = "test_request_multi"
        
        # Execute tools - should NOT raise exception
        tool_messages, events = await execute_tools_collect(tool_execution_manager,
            tool_calls, tool_name_mapping, step, request_id
        )
        
        # Verify we got error messages for all tools
        assert len(tool_messages) == 3
        
        for i, message in enumerate(tool_messages):
            assert message.role == "tool"
            content = json.loads(message.content)
            assert "error" in content
            assert "Unknown tool" in content["error"]
            assert content.get("type") == "ToolNotFoundError"
        
        # Verify all error events were emitted
        error_events = [e for e in events if e["type"] == "tool_error"]
        assert len(error_events) == 3

    @pytest.mark.asyncio
    async def test_unknown_tool_not_offered(self, tool_execution_manager):
        """Test that a tool the model was not offered is also handled gracefully."""
        # Simulate LLM hallucinating a tool that's not even in its tool list
        tool_calls = [{
            "id": "call_xyz",
            "function": {
                "name": "completely_made_up_tool",
                "arguments": '{}'
            }
        }]
        
        tool_name_mapping = {}
        step = 1
        request_id = "test_request_not_available"
        
        # Execute tools - should NOT raise exception
        tool_messages, events = await execute_tools_collect(tool_execution_manager,
            tool_calls, tool_name_mapping, step, request_id
        )
        
        # Verify we got an error message
        assert len(tool_messages) == 1
        message = tool_messages[0]
        
        assert message.role == "tool"
        content = json.loads(message.content)
        assert "error" in content
        # Error message should indicate the tool doesn't exist
        assert "does not exist" in content["error"] or "Unknown tool" in content["error"]

    @pytest.mark.asyncio
    async def test_mixed_valid_and_invalid_tools(self, tool_execution_manager, mock_agent):
        """Test that when some tools are valid and others are not, all are handled correctly."""
        # Create a mock server for valid_tool
        mock_server = AsyncMock()
        mock_server.call_with_status = AsyncMock(return_value={"result": "success"})
        
        # Update mock_agent to return server for valid_tool
        def get_server(tool_name):
            if tool_name == "valid_tool":
                return mock_server
            return None
        
        mock_agent._get_server_from_any_registry.side_effect = get_server
        
        # Tool calls: one valid, one invalid
        tool_calls = [
            {
                "id": "call_valid",
                "function": {
                    "name": "valid_tool",
                    "arguments": '{}'
                }
            },
            {
                "id": "call_invalid",
                "function": {
                    "name": "invalid_tool",
                    "arguments": '{}'
                }
            }
        ]
        
        tool_name_mapping = {
            "valid_tool": "valid_tool",
            "invalid_tool": "invalid_tool"
        }
        step = 1
        request_id = "test_request_mixed"
        
        # Execute tools
        tool_messages, events = await execute_tools_collect(tool_execution_manager,
            tool_calls, tool_name_mapping, step, request_id
        )
        
        # Verify we got 2 messages: one success, one error
        assert len(tool_messages) == 2
        
        # Check valid tool result
        valid_msg = [m for m in tool_messages if m.tool_call_id == "call_valid"][0]
        valid_content = json.loads(valid_msg.content)
        assert "result" in valid_content
        
        # Check invalid tool error
        invalid_msg = [m for m in tool_messages if m.tool_call_id == "call_invalid"][0]
        invalid_content = json.loads(invalid_msg.content)
        assert "error" in invalid_content
        assert "Unknown tool" in invalid_content["error"]

    @pytest.mark.asyncio
    async def test_streaming_unknown_tool_yields_error(self, tool_execution_manager):
        """Test that streaming execution also handles unknown tools correctly."""
        tool_calls = [{
            "id": "call_stream",
            "function": {
                "name": "unknown_streaming_tool",
                "arguments": '{}'
            }
        }]
        
        tool_name_mapping = {"unknown_streaming_tool": "unknown_streaming_tool"}
        step = 1
        request_id = "test_request_stream"
        
        # Collect all streaming results
        results_list = []
        async for item in tool_execution_manager.execute_tools_streaming(
            tool_calls, tool_name_mapping, step, request_id
        ):
            results_list.append(item)
        
        # Find the complete event
        complete_events = [r for r in results_list if r.get("type") == "complete"]
        assert len(complete_events) == 1
        
        messages = complete_events[0]["messages"]
        assert len(messages) == 1
        
        content = json.loads(messages[0].content)
        assert "error" in content
        assert "Unknown tool" in content["error"]

    @pytest.mark.asyncio
    async def test_error_message_format(self, tool_execution_manager):
        """Test that error message has correct format for LLM recovery."""
        tool_calls = [{
            "id": "call_format",
            "function": {
                "name": "hallucinated_tool",
                "arguments": '{}'
            }
        }]
        
        tool_name_mapping = {"hallucinated_tool": "hallucinated_tool"}
        step = 1
        request_id = "test_request_format"
        
        tool_messages, events = await execute_tools_collect(tool_execution_manager,
            tool_calls, tool_name_mapping, step, request_id
        )
        
        message = tool_messages[0]
        content = json.loads(message.content)
        
        # Verify error message gives helpful guidance to LLM
        assert "error" in content
        assert "hallucinated_tool" in content["error"]
        assert "does not exist" in content["error"]
        assert "check available tools" in content["error"]
        assert content["type"] == "ToolNotFoundError"
        
        # Verify event has error info
        error_event = [e for e in events if e["type"] == "tool_error"][0]
        assert "Unknown tool" in error_event["error"]


class TestUnknownToolNamesTheOneMeant:
    """An external tool called by the server's own name (browser_navigate) gets the name the model's tool list
    carries for it; a name two servers share gets no guess."""

    @staticmethod
    async def _error(manager, mapping, called="browser_navigate"):
        calls = [{"id": "c1", "function": {"name": called, "arguments": '{"url": "https://example.com"}'}}]
        messages, _events = await execute_tools_collect(manager, calls, mapping, 1, "req_near")
        return json.loads(messages[0].content)["error"]

    @pytest.mark.asyncio
    async def test_the_one_tool_it_meant_is_named(self, tool_execution_manager):
        error = await self._error(tool_execution_manager, {
            "playwright_browser_navigate": "playwright.browser_navigate",
            "playwright_browser_snapshot": "playwright.browser_snapshot"})
        assert error.endswith("Did you mean 'playwright_browser_navigate'?"), error

    @pytest.mark.asyncio
    async def test_two_candidates_name_none(self, tool_execution_manager):
        error = await self._error(tool_execution_manager, {
            "playwright_browser_navigate": "playwright.browser_navigate",
            "edge_browser_navigate": "edge.browser_navigate"})
        assert "Did you mean" not in error and "check available tools" in error, error

    @pytest.mark.asyncio
    @pytest.mark.parametrize("called", ["playwright.browser_navigate", "researcher"])
    async def test_a_servers_way_to_name_its_one_tool_is_answered_with_that_tool(self, tool_execution_manager, called):
        """The dotted name, and the bare name of a server that offers one tool (an agent)."""
        mapping = {"playwright_browser_navigate": "playwright.browser_navigate",
                   "playwright_browser_snapshot": "playwright.browser_snapshot",
                   "researcher_execute_task": "researcher"}
        meant = next(name for name, target in mapping.items() if target == called)
        error = await self._error(tool_execution_manager, mapping, called)
        assert error.endswith(f"Did you mean '{meant}'?"), error

    @pytest.mark.asyncio
    async def test_a_server_with_several_tools_names_none(self, tool_execution_manager):
        error = await self._error(tool_execution_manager, {"shell_execute": "shell", "shell_output": "shell"}, "shell")
        assert "Did you mean" not in error and "check available tools" in error, error
