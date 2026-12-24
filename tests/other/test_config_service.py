"""
Tests for ConfigService

Comprehensive test suite for configuration loading and management service.
"""
import pytest
from pathlib import Path
from unittest.mock import patch

from agent_system.services.config_service import ConfigService
from agent_system.config.models import AgentSystemConfig


@pytest.fixture
def config_service():
    """Fixture providing a fresh ConfigService instance."""
    return ConfigService()


@pytest.fixture
def mock_config():
    """Fixture providing a mock AgentSystemConfig with new structure."""
    from agent_system.config.models import PluginsConfig, ToolServerConfig
    return AgentSystemConfig(
        plugins=PluginsConfig(
            plugin_dirs=["src/plugins", "external/plugins"],
            servers={
                "test_server": ToolServerConfig(
                    enabled=True,
                    type="basic_agent",
                    command="test_command",
                    args=["arg1", "arg2"]
                ),
                "disabled_server": ToolServerConfig(
                    enabled=False,
                    type="basic_agent",
                    command="disabled_command"
                )
            }
        )
    )


class TestConfigServiceInit:
    """Test ConfigService initialization."""

    def test_init_empty(self, config_service):
        """Test that ConfigService initializes with empty state."""
        assert config_service._config is None
        assert config_service._config_path is None

    def test_get_config_before_load(self, config_service):
        """Test get_config returns None before loading."""
        assert config_service.get_config() is None


class TestConfigServiceLoading:
    """Test configuration loading functionality."""

    def test_load_config_default(self, config_service, mock_config):
        """Test loading config from default location."""
        with patch('agent_system.services.config_service.load_settings', return_value=mock_config):
            config = config_service.load_config()
            
            assert config is not None
            assert config == mock_config
            assert config_service._config == mock_config

    def test_load_config_custom_path(self, config_service, mock_config):
        """Test loading config from custom path."""
        custom_path = "custom/config.yaml"
        
        with patch('agent_system.services.config_service.load_settings', return_value=mock_config) as mock_load:
            config = config_service.load_config(config_path=custom_path)
            
            assert mock_load.call_args.args == (custom_path,)
            assert config == mock_config
            assert config_service._config_path == Path(custom_path)

    def test_load_config_caching(self, config_service, mock_config):
        """Test that config is cached and not reloaded unnecessarily."""
        with patch('agent_system.services.config_service.load_settings', return_value=mock_config) as mock_load:
            # First load
            config1 = config_service.load_config("config.yaml")
            # Second load with same path
            config2 = config_service.load_config("config.yaml")
            
            # load_settings should only be called once
            assert mock_load.call_count == 1
            assert config1 is config2

    def test_load_config_force_reload(self, config_service, mock_config):
        """Test force_reload bypasses cache."""
        with patch('agent_system.services.config_service.load_settings', return_value=mock_config) as mock_load:
            # First load
            config_service.load_config("config.yaml")
            # Force reload
            config_service.load_config("config.yaml", force_reload=True)
            
            # load_settings should be called twice
            assert mock_load.call_count == 2

    def test_load_config_different_path(self, config_service, mock_config):
        """Test loading different config path reloads."""
        with patch('agent_system.services.config_service.load_settings', return_value=mock_config) as mock_load:
            # First load
            config_service.load_config("config1.yaml")
            # Load different path
            config_service.load_config("config2.yaml")
            
            # load_settings should be called twice
            assert mock_load.call_count == 2

    def test_load_config_error_handling(self, config_service):
        """Test error handling during config loading."""
        with patch('agent_system.services.config_service.load_settings', side_effect=ValueError("Invalid config")):
            with pytest.raises(ValueError, match="Invalid config"):
                config_service.load_config()

    def test_get_config_after_load(self, config_service, mock_config):
        """Test get_config returns loaded config."""
        with patch('agent_system.services.config_service.load_settings', return_value=mock_config):
            config_service.load_config()
            
            cached_config = config_service.get_config()
            assert cached_config == mock_config


class TestIntegration:
    """Integration tests with real config loading."""

    def test_full_workflow(self, config_service, tmp_path):
        """Test complete workflow: load, access, reload."""
        # Create a temporary config file
        config_file = tmp_path / "test_config.yaml"
        config_content = """
plugins:
  servers:
    test_server:
      enabled: true
      command: test_cmd
      args: [arg1, arg2]
  plugin_dirs:
    - src/plugins
"""
        config_file.write_text(config_content)
        
        # Load config
        config = config_service.load_config(str(config_file))
        
        # Access various parts
        assert config is not None
        assert config.plugins.servers["test_server"].command == "test_cmd"
        assert config_service.get_config() is config
        
        # Test caching
        config2 = config_service.load_config(str(config_file))
        assert config is config2
        
        # Test force reload
        config3 = config_service.load_config(str(config_file), force_reload=True)
        assert config3 is not config  # Different instance after reload
