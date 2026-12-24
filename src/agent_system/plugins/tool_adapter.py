"""
Plugin to tool-source adapter

Wraps an AgentSystem plugin so that callers can list and call its tools the same
way they use an external server of the mcp_client plugin.
"""

from __future__ import annotations

import logging
import sys
from typing import Any, Dict, List, Optional, TYPE_CHECKING
from pathlib import Path

from ..tools.base import ToolDef, ToolServerCapability, tool_def_from_function, tool_defs_from_openai
from . import capabilities
from .web_adapter import PluginWebInterface, plugin_web_registry
from .schema_loader import load_schema_from_dir

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class PluginToolAdapter:
    """Presents an AgentSystem plugin as a source of tools: list_tools() and call_tool().

    Deliberately no base class. It used to inherit an abstract JSON-RPC server
    that carried resources and prompts nobody ever implemented or called; what
    remained of it were these three attributes.
    """

    def __init__(self, plugin_name: str, plugin_server, plugin_schema: Optional[Dict[str, Any]] = None):
        self.name = plugin_name
        self.description = f"AgentSystem {plugin_name} plugin"
        self.plugin_server = plugin_server
        self.plugin_schema = plugin_schema or {}
        self.capabilities = [ToolServerCapability.TOOLS]  # Most plugins expose tools
        self._tools_cache: Optional[List[ToolDef]] = None

    async def list_tools(self) -> List[ToolDef]:
        """List tools available from the plugin - converts plugin interfaces to ToolDef objects"""
        if self._tools_cache is not None:
            return self._tools_cache

        tools = []

        # If the plugin_server offers list_tools(), delegate to it. Duck-typed
        # on purpose: the old check additionally required ToolServer among the
        # DIRECT bases, which a hybrid wrapper (plain class delegating
        # list_tools to its inner server, e.g. SubAgentManagerHybridPlugin)
        # never satisfies -- the adapter then fell through all fallbacks and
        # FABRICATED a single tool named like the server. TypeError joins the
        # excused set so a sync list_tools() drops through to get_tools()
        # instead of erroring out.
        if hasattr(self.plugin_server, 'list_tools'):
            try:
                tools = await self.plugin_server.list_tools()
                self._tools_cache = tools
                return tools
            except (NotImplementedError, AttributeError, TypeError):
                pass

        # Handle plugins with get_tools() method (OpenAI function format)
        if hasattr(self.plugin_server, 'get_tools'):
            try:
                tools = tool_defs_from_openai(self.plugin_server.get_tools())
            except (NotImplementedError, AttributeError):
                pass

        # Use external schema file if available
        if not tools and self.plugin_schema:
            if 'functions' in self.plugin_schema:
                tools = [tool_def_from_function(func_def)
                         for func_def in self.plugin_schema['functions']]

        if not tools and (hasattr(self.plugin_server, 'call')
                          or hasattr(self.plugin_server, 'call_with_status')):
            # Legacy generic-action plugin: callable, but lists no tools.
            # Only fabricate the catch-all tool when call_tool() can actually
            # dispatch it -- for hook-/web-only plugins (no call path) the
            # fabricated tool existed only to fail on every invocation; they
            # legitimately have zero tools.
            tool = ToolDef(
                name=self.name,
                description=f"Generic action for {self.name}",
                input_schema={
                    "type": "object",
                    "properties": {},
                    "additionalProperties": True
                }
            )
            tools.append(tool)

        self._tools_cache = tools
        return tools

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """Call a tool on the underlying plugin"""
        try:
            # Prefer call_with_status() for automatic status scope management
            if hasattr(self.plugin_server, 'call_with_status'):
                result = await self.plugin_server.call_with_status(name, arguments)
                return result
            elif hasattr(self.plugin_server, 'call'):
                # Fallback to call() for plugins without status support
                result = await self.plugin_server.call(name, arguments)
                return result
            else:
                raise Exception(f"Plugin {self.name} does not support tool calls")
        except Exception as e:
            logger.error(f"Tool call failed on plugin {self.name}: {e}")
            raise


def _plugin_dir(factory: Any) -> Optional[Path]:
    """The directory of the module that defines *factory* (the plugin's folder)."""
    module = sys.modules.get(getattr(factory, "__module__", None) or "")
    module_file = getattr(module, "__file__", None)
    return Path(module_file).resolve().parent if module_file else None


def _load_plugin_schema(name: str, plugin_server: Any, factory: Any = None) -> Optional[Dict[str, Any]]:
    """The schema of a plugin the registry has just built; None if none is found.

    Asked of the server first, then read from ``schema.yaml`` / ``schema.json``
    in the plugin's directory: the folder of the module that defines
    *factory*, else ``src/plugins/<name>`` / ``plugins/<name>`` below the
    working directory. register_existing_plugin_instance asks the instance
    only.
    """
    schema = None
    schema_file = None

    # Try to get schema from plugin server first (handles templates properly)
    if hasattr(plugin_server, 'get_schema_data'):
        try:
            schema = plugin_server.get_schema_data()
            logger.debug(f"Loaded schema for plugin {name} from server (with template support)")
        except Exception as e:
            logger.warning(f"Failed to load schema from plugin server {name}: {e}")
            schema = None

    # Fallback to file-based loading if server doesn't support schema or failed
    if schema is None:
        candidates = []
        factory_dir = _plugin_dir(factory)
        if factory_dir is not None:
            candidates.append(factory_dir)
        candidates.extend(Path(plugin_dir) / name for plugin_dir in ("src/plugins", "plugins"))
        schema_file = next((directory / filename for directory in candidates
                            for filename in ("schema.yaml", "schema.json")
                            if (directory / filename).exists()), None)

        if schema_file:
            try:
                # Use template-aware loader for consistency
                schema_dir = schema_file.parent
                template_vars = {'name': name}
                schema = load_schema_from_dir(schema_dir, template_vars)
                logger.debug(f"Loaded schema for plugin {name} from file with template support")
            except Exception as e:
                logger.warning(f"Failed to load schema for plugin {name}: {e}")
    return schema


def _register_web_capabilities(name: str, plugin_server: Any) -> None:
    """Hand a plugin the registry has just built to the web registry, if it serves web routes."""
    if isinstance(plugin_server, PluginWebInterface):
        plugin_web_registry.register_web_plugin(name, plugin_server)
        logger.debug(f"Registered web capabilities for plugin {name}")
    elif hasattr(plugin_server, 'get_web_router'):
        # Handle hybrid plugins that implement web methods but don't inherit PluginWebInterface
        plugin_web_registry.register_web_plugin(name, plugin_server)
        logger.debug(f"Registered hybrid web capabilities for plugin {name}")


class PluginToolRegistry:
    """Registry for the plugins built as tool servers"""

    def __init__(self):
        self.plugin_servers: Dict[str, PluginToolAdapter] = {}
        #: Plugin type -> factory, for register_plugin. The Runtime that starts puts in what it discovered.
        self.plugin_factories: Dict[str, Any] = {}
        #: Plugins whose start_plugin() hook has run, so it runs exactly once.
        self._started: set[str] = set()

    def discover_plugins(self, plugin_dirs: List[str]) -> None:
        """Discover plugins from directories"""
        # Import here to avoid circular dependency
        from .discovery import _add_plugins, _ModuleNames

        module_names = _ModuleNames()
        for plugin_dir in plugin_dirs:
            path = Path(plugin_dir)
            if path.exists() and path.is_dir():
                factories = module_names.discover(path)
                # The Runtime's rule: the first source of a type wins. With update() here, register_plugin would
                # build the other plugin of the same name.
                _add_plugins(self.plugin_factories, factories, str(path))
                logger.info(f"Discovered {len(factories)} plugins from {plugin_dir}")

    def register_existing_plugin_instance(self, name: str, plugin_instance, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        """Take in the instance a Runtime has built (runtime.materialize, the one build path of the configured
        servers); a name that is taken keeps its instance."""
        if name in self.plugin_servers:
            logger.debug(f"Plugin {name} already registered, skipping duplicate registration")
            return
            
        # Load schema if available
        schema = None
        
        # Try to get schema from plugin server
        if hasattr(plugin_instance, 'get_schema_data'):
            try:
                schema = plugin_instance.get_schema_data()
                logger.debug(f"Loaded schema for plugin {name} from existing instance")
            except Exception as e:
                logger.warning(f"Failed to load schema from plugin instance {name}: {e}")
        
        # Create tool adapter
        tool_adapter = PluginToolAdapter(name, plugin_instance, schema)
        # The instance's hook default travels with it: hook registration looks it up in the calling agent's config,
        # and an agent built on another config (a test's, a CLI's) does not know this server -- without this its
        # hooks would register on schema defaults, i.e. on for every agent, whatever the instance said.
        tool_adapter.instance_hook_config = getattr(server_config, "hook_config", None)
        self.plugin_servers[name] = tool_adapter
        
        # Register web capabilities if supported
        if hasattr(plugin_instance, 'get_web_router'):
            plugin_web_registry.register_web_plugin(name, plugin_instance)
            logger.debug(f"Registered web capabilities for existing plugin {name}")
        
        logger.info(f"Registered existing plugin instance {name} in plugin_tool_registry")
    
    async def register_plugin(self, name: str, config: Optional[Dict[str, Any]] = None, parent_config: Optional[Dict[str, Any]] = None) -> None:
        """Build plugin *name* with *config* and register it as a tool server: a plugin's own way to add one that
        is not configured. What the configuration names, the Runtime builds."""
        if name not in self.plugin_factories:
            raise Exception(f"Unknown plugin: {name}")

        # Check if already registered and log for debugging
        if name in self.plugin_servers:
            logger.warning(f"Plugin {name} already registered in tool registry. Re-registering with new config: {config}")
            # Continue to re-register instead of skipping

        # Create plugin instance with parent config injection
        factory = self.plugin_factories[name]
        plugin_config = dict(config or {})  # copy to avoid mutating original
        # `type` is the server entry's own key, not one of the plugin's settings
        if 'type' in plugin_config:
            plugin_config.pop('type', None)

        # Inject parent_llm configuration if available and not already present
        if parent_config and isinstance(plugin_config, dict) and 'parent_llm' not in plugin_config:
            parent_llm = {}
            # Include LLM system configuration
            if 'llm_system' in parent_config:
                parent_llm['llm_system'] = parent_config['llm_system']
            if 'agent_llm_profiles' in parent_config:
                parent_llm['agent_llm_profiles'] = parent_config['agent_llm_profiles']
            # Include minimal LLM config for backwards compatibility
            parent_llm['llm'] = {}
            if parent_llm:
                plugin_config['parent_llm'] = parent_llm
                logger.debug(f"Injected parent_llm configuration into plugin {name}")

        # Ensure generic Agent plugin factories receive a full AgentConfig via parent_agent_config.
        # bootstrap() already injects this, but the CLI adapter path builds its own instances.
        try:  # pragma: no cover - defensive
            if 'parent_agent_config' not in plugin_config and parent_config is not None:
                try:
                    from agent_system.config.models import AgentConfig  # local import
                    if isinstance(parent_config, AgentConfig):
                        plugin_config['parent_agent_config'] = parent_config
                    elif isinstance(parent_config, dict):
                        # Attempt to reconstruct AgentConfig from dict (expects llm_system key)
                        if 'llm_system' in parent_config:
                            plugin_config['parent_agent_config'] = AgentConfig.model_validate(parent_config)  # type: ignore[arg-type]
                except Exception:
                    logger.debug(f"Could not reconstruct AgentConfig for plugin {name} parent injection")
        except Exception:
            pass

        try:
            logger.info(f"tool registry creating plugin {name} with config: {plugin_config}")
            # Modern factory signature: (name, system_config, server_config)
            # Extract or build the required config objects
            from agent_system.config.models import AgentSystemConfig, ToolServerConfig, AgentConfig
            
            # Build system_config from parent_config if available
            if parent_config and isinstance(parent_config, AgentSystemConfig):
                system_config = parent_config
            elif parent_config and isinstance(parent_config, dict):
                # Try to build AgentSystemConfig from dict
                try:
                    system_config = AgentSystemConfig.model_validate(parent_config)
                except Exception:
                    # Fallback to minimal config
                    system_config = AgentSystemConfig()
            else:
                system_config = AgentSystemConfig()
            
            # Build server_config from plugin_config
            if isinstance(plugin_config, ToolServerConfig):
                server_config = plugin_config
            else:
                # Build ToolServerConfig from dict
                agent_config = plugin_config.get('parent_agent_config') or AgentConfig()
                server_config = ToolServerConfig(
                    type=name,
                    enabled=True,
                    agent_config=agent_config,
                    **{k: v for k, v in plugin_config.items() if k not in ['parent_agent_config', 'parent_llm']}
                )
            
            # Call factory with modern signature
            plugin_server = factory(name, system_config, server_config)
        except Exception as e:
            logger.error(f"Failed to create plugin {name}: {e}")
            raise

        # Load schema if available
        schema = _load_plugin_schema(name, plugin_server, factory)

        # Create tool adapter
        tool_adapter = PluginToolAdapter(name, plugin_server, schema)
        self.plugin_servers[name] = tool_adapter

        # Register web capabilities if plugin supports them
        _register_web_capabilities(name, plugin_server)

        await self.start_plugin(name)

        logger.info(f"Registered plugin {name} as tool server")

    async def start_plugin(self, name: str) -> None:
        """Run a plugin's optional ``start_plugin()`` hook, at most once: register_plugin calls it, and start_all()
        for whatever a Runtime built."""
        if name in self._started:
            return
        adapter = self.plugin_servers.get(name)
        if adapter is None:
            return
        self._started.add(name)
        await capabilities.start_plugin(getattr(adapter, "plugin_server", adapter))

    async def start_all(self) -> None:
        """Start every registered plugin that has not been started yet.

        Called once the servers are built: the build is synchronous and cannot
        await the hook itself.
        """
        for name in list(self.plugin_servers):
            await self.start_plugin(name)

    async def unregister_plugin(self, name: str) -> None:
        """Unregister a plugin tool server"""
        if name in self.plugin_servers:
            adapter = self.plugin_servers[name]
            # Counterpart to start_plugin: give the plugin the chance to close
            # sockets and tasks before its last reference goes away.
            await capabilities.stop_plugin(getattr(adapter, "plugin_server", adapter))
            self._started.discard(name)
            # Also unregister web capabilities
            plugin_web_registry.unregister_web_plugin(name)
            del self.plugin_servers[name]
            logger.info(f"Unregistered plugin {name}")

    async def shutdown_all(self) -> None:
        """Stop every started plugin, keeping them registered.

        Used at application shutdown, where the goal is to release resources,
        not to tear down the registry. Plugins stay startable afterwards.
        """
        for name in list(self._started):
            adapter = self.plugin_servers.get(name)
            if adapter is None:
                continue
            await capabilities.stop_plugin(getattr(adapter, "plugin_server", adapter))
            self._started.discard(name)
            logger.debug("Stopped plugin %s", name)

    def get_server(self, name: str) -> Optional[PluginToolAdapter]:
        """Get a plugin tool server by name"""
        return self.plugin_servers.get(name)

    def get_plugin(self, name: str) -> Any:
        """The running plugin instance registered as *name*, None where it is not loaded.

        How one plugin reaches another without importing it: by instance name, and a missing plugin is
        an answer, not an ImportError.
        """
        return getattr(self.plugin_servers.get(name), "plugin_server", None)

    def list_servers(self) -> List[str]:
        """List all registered plugin tool servers"""
        return list(self.plugin_servers.keys())

    def list_available_plugins(self) -> List[str]:
        """List all available plugins (not necessarily registered)"""
        return list(self.plugin_factories.keys())

    async def get_all_tools(self) -> Dict[str, List[ToolDef]]:
        """Get all tools from all registered plugins"""
        all_tools = {}
        for name, server in self.plugin_servers.items():
            try:
                tools = await server.list_tools()
                all_tools[name] = tools
            except Exception as e:
                logger.error(f"Failed to list tools from plugin {name}: {e}")
                all_tools[name] = []
        return all_tools

    async def call_plugin_tool(self, plugin_name: str, tool_name: str, arguments: Dict[str, Any]) -> Any:
        """Call a tool on a specific plugin"""
        server = self.get_server(plugin_name)
        if not server:
            raise Exception(f"Plugin {plugin_name} not registered")

        return await server.call_tool(tool_name, arguments)


# Global plugin registry instance
plugin_tool_registry = PluginToolRegistry()