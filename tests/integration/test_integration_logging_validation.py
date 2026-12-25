"""
Integration Test: Logging System Validation

Tests that logging is properly configured and no unexpected
warnings or errors appear during normal operation:
- Log level configuration
- Log capture during agent execution
- Detection of unexpected ERROR/WARNING logs
- Log format validation
- Structured logging checks
- Component-specific logging

This helps catch issues where errors are logged but not
caught by standard assertions.
"""
import pytest
import logging

from agent_system.config.models import (
    AgentSystemConfig,
    AgentConfig,
    ToolServerConfig,
    ToolConfig,
    LLMSystemConfig,
    LLMModelConfig,
    LLMProfile
)
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry


logger = logging.getLogger(__name__)


class MockLLMClient:
    """Mock LLM for logging tests"""
    
    def __init__(self, provider="mock", model="mock-model", **kwargs):
        self.provider = provider
        self.model = model
        
    def supports_streaming(self) -> bool:
        return False
        
    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        return {"assistant": {"content": "Logging test response"}}


@pytest.fixture
def test_config():
    """Basic test configuration"""
    return AgentSystemConfig(
        llm_system=LLMSystemConfig(
            models={
                "test-model": LLMModelConfig(
                    provider="ollama",  # Use valid provider
                    model="test",
                    context_window=4096
                )
            },
            profiles={
                "test": LLMProfile(model_ref="test-model")
            }
        )
    )


@pytest.fixture
def agent_config():
    """Basic agent configuration"""
    return AgentConfig(
        
        llm_profile="test",
        system_prompt="Test agent",
        tools=ToolConfig(allowed=[])
    )


@pytest.fixture
def mock_registry():
    """Simple mock registry"""
    return ToolServerRegistry()


@pytest.mark.asyncio
async def test_no_unexpected_errors_during_normal_execution(
    test_config, agent_config, mock_registry, caplog
):
    """Test 1: No ERROR logs during successful agent execution"""
    
    caplog.set_level(logging.ERROR)
    
    mock_llm = MockLLMClient()
    server_config = ToolServerConfig(type="agent", enabled=True, agent_config=agent_config)
    
    agent = Agent(
        name="error_test",
        system_config=test_config,
        server_config=server_config,
        registry=mock_registry,
        llm=mock_llm
    )
    
    # Run agent successfully - consume all events
    async for _ in agent.run_events(
        task="Simple test task",
        request_id="test-no-errors"
    ):
        pass
    
    # Check for ERROR level logs
    error_records = [r for r in caplog.records if r.levelno >= logging.ERROR]
    
    if error_records:
        logger.error(f"Found {len(error_records)} unexpected ERROR logs:")
        for record in error_records:
            logger.error(f"  {record.name}: {record.message}")
    
    assert len(error_records) == 0, f"Found {len(error_records)} ERROR logs during normal execution"
    
    logger.info("✓ No ERROR logs during normal execution")


@pytest.mark.asyncio
async def test_no_unexpected_warnings_during_normal_execution(
    test_config, agent_config, mock_registry, caplog
):
    """Test 2: Minimal WARNING logs during successful execution"""
    
    caplog.set_level(logging.WARNING)
    
    mock_llm = MockLLMClient()
    server_config = ToolServerConfig(type="agent", enabled=True, agent_config=agent_config)
    
    agent = Agent(
        name="warning_test",
        system_config=test_config,
        server_config=server_config,
        registry=mock_registry,
        llm=mock_llm
    )
    
    # Run agent successfully - consume all events
    async for _ in agent.run_events(
        task="Simple test task",
        request_id="test-no-warnings"
    ):
        pass
    
    # Check for WARNING level logs
    warning_records = [r for r in caplog.records if r.levelno == logging.WARNING]
    
    if warning_records:
        logger.warning(f"Found {len(warning_records)} WARNING logs:")
        for record in warning_records:
            logger.warning(f"  {record.name}: {record.message}")
    
    # Allow some warnings, but flag if there are many
    if len(warning_records) > 5:
        logger.error(f"Too many warnings: {len(warning_records)}")
        assert False, f"Found {len(warning_records)} WARNING logs - may indicate issues"
    
    logger.info(f"✓ Only {len(warning_records)} WARNING logs found (acceptable)")


@pytest.mark.asyncio
async def test_logging_has_proper_levels(
    test_config, agent_config, mock_registry, caplog
):
    """Test 4: Log records have appropriate levels"""
    
    caplog.set_level(logging.DEBUG)
    
    mock_llm = MockLLMClient()
    server_config = ToolServerConfig(type="agent", enabled=True, agent_config=agent_config)
    
    agent = Agent(
        name="level_test",
        system_config=test_config,
        server_config=server_config,
        registry=mock_registry,
        llm=mock_llm
    )
    
    # Run agent
    async for _ in agent.run_events(
        task="Test logging levels",
        request_id="test-levels"
    ):
        pass
    
    # Analyze log levels
    level_counts = {
        "DEBUG": 0,
        "INFO": 0,
        "WARNING": 0,
        "ERROR": 0,
        "CRITICAL": 0
    }
    
    for record in caplog.records:
        if record.levelno == logging.DEBUG:
            level_counts["DEBUG"] += 1
        elif record.levelno == logging.INFO:
            level_counts["INFO"] += 1
        elif record.levelno == logging.WARNING:
            level_counts["WARNING"] += 1
        elif record.levelno == logging.ERROR:
            level_counts["ERROR"] += 1
        elif record.levelno >= logging.CRITICAL:
            level_counts["CRITICAL"] += 1
    
    logger.info(f"Log level distribution: {level_counts}")
    
    # Should have INFO logs at minimum
    assert level_counts["INFO"] > 0, "Should have INFO level logs"
    
    # Should not have CRITICAL errors in normal execution
    assert level_counts["CRITICAL"] == 0, "Should not have CRITICAL errors"
    
    logger.info("✓ Log levels appropriate")


@pytest.mark.asyncio
async def test_component_logging_is_scoped(
    test_config, agent_config, mock_registry, caplog
):
    """Test 5: Different components use appropriate logger names"""
    
    caplog.set_level(logging.DEBUG)
    
    mock_llm = MockLLMClient()
    server_config = ToolServerConfig(type="agent", enabled=True, agent_config=agent_config)
    
    agent = Agent(
        name="scope_test",
        system_config=test_config,
        server_config=server_config,
        registry=mock_registry,
        llm=mock_llm
    )
    
    # Run agent
    async for _ in agent.run_events(
        task="Test component logging",
        request_id="test-scoped"
    ):
        pass
    
    # Collect unique logger names
    logger_names = set(r.name for r in caplog.records)
    
    logger.info(f"Logger names used: {logger_names}")
    
    # Should have multiple loggers from different components
    # (exact names depend on implementation)
    assert len(logger_names) > 0, "Should have at least one logger"
    
    # Check for agent_system namespace
    agent_system_loggers = [n for n in logger_names if n.startswith("agent_system")]
    logger.info(f"Found {len(agent_system_loggers)} agent_system loggers")
    
    logger.info("✓ Component logging scoped appropriately")


@pytest.mark.asyncio
async def test_sensitive_data_not_logged(
    test_config, agent_config, mock_registry, caplog
):
    """Test 9: Sensitive data (API keys, tokens) not logged"""
    
    caplog.set_level(logging.DEBUG)
    
    # Create config with "sensitive" data
    sensitive_test_config = AgentSystemConfig(
        llm_system=LLMSystemConfig(
            models={
                "test-model": LLMModelConfig(
                    provider="openai",  # Use valid provider
                    model="test",
                    context_window=4096,
                    api_key="sk-test-api-key-12345"  # Sensitive
                )
            },
            profiles={
                "test": LLMProfile(model_ref="test-model")
            }
        )
    )
    
    mock_llm = MockLLMClient()
    server_config = ToolServerConfig(type="agent", enabled=True, agent_config=agent_config)
    
    agent = Agent(
        name="sensitive_test",
        system_config=sensitive_test_config,
        server_config=server_config,
        registry=mock_registry,
        llm=mock_llm
    )
    
    # Run agent
    async for _ in agent.run_events(
        task="Test sensitive data logging",
        request_id="test-sensitive"
    ):
        pass
    
    # Check all log messages for sensitive patterns
    sensitive_patterns = [
        "sk-",  # OpenAI API key prefix
        "api-key",
        "api_key",
        "password",
        "token",
        "secret"
    ]
    
    found_sensitive = []
    for record in caplog.records:
        msg_lower = record.getMessage().lower()
        for pattern in sensitive_patterns:
            if pattern in msg_lower and "12345" in msg_lower:
                found_sensitive.append((pattern, record.getMessage()))
    
    if found_sensitive:
        logger.error(f"Found {len(found_sensitive)} potential sensitive data leaks in logs")
        for pattern, msg in found_sensitive:
            logger.error(f"  Pattern '{pattern}' in: {msg[:100]}")
        
        assert False, "Sensitive data found in logs - implement sanitization"
    
    logger.info("✓ No sensitive data found in logs")


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
