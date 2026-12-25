"""The registry of the running plugins, each behind an adapter that lists and calls its tools the way an external
server of the mcp_client plugin does.
"""

from __future__ import annotations

import inspect
import logging
import sys
from typing import Any, Dict, List, Optional, TYPE_CHECKING
from pathlib import Path

from ..tools.base import ToolDef, ToolServerCapability, tool_defs_from_openai
from . import capabilities
from .web_adapter import plugin_web_registry
from .schema_loader import load_schema_from_dir

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class PluginToolAdapter:
    """Presents an AgentSystem plugin as a source of tools: list_tools() and call_tool()."""

    def __init__(self, plugin_name: str, plugin_server, plugin_schema: Optional[Dict[str, Any]] = None):
        self.name = plugin_name
        self.description = f"AgentSystem {plugin_name} plugin"
        self.plugin_server = plugin_server
        self.plugin_schema = plugin_schema or {}
        self.capabilities = [ToolServerCapability.TOOLS]  # Most plugins expose tools
        self._tools_cache: Optional[List[ToolDef]] = None

    async def list_tools(self) -> List[ToolDef]:
        """The plugin's tools: from its ``list_tools()``, sync or async, else its OpenAI ``get_tools()``; cached.

        NotImplementedError from either means "not offered"; any other error is the plugin's own and is raised.
        """
        if self._tools_cache is None:
            self._tools_cache = await self._listed()
        return self._tools_cache

    async def _listed(self) -> List[ToolDef]:
        # Asked by attribute, not by class: a wrapper around its server is no ToolServer.
        if hasattr(self.plugin_server, 'list_tools'):
            try:
                tools = self.plugin_server.list_tools()
                return await tools if inspect.isawaitable(tools) else tools
            except NotImplementedError:
                pass
        if hasattr(self.plugin_server, 'get_tools'):
            try:
                if tools := tool_defs_from_openai(self.plugin_server.get_tools()):
                    return tools
            except NotImplementedError:
                pass
        # One tool of the plugin's name for a plugin that can be called but lists nothing; hooks and web pages only
        # are no tool, every call of it would fail.
        if not (hasattr(self.plugin_server, 'call') or hasattr(self.plugin_server, 'call_with_status')):
            return []
        return [ToolDef(name=self.name, description=f"Generic action for {self.name}",
                        input_schema={"type": "object", "properties": {}, "additionalProperties": True})]

    async def call_tool(self, name: str, arguments: Dict[str, Any]) -> Any:
        """What the plugin answers to the call; its error is logged and raised."""
        from ..servers.agent.components.tool_invocation import call_server  # the agent server imports this module

        try:
            return await call_server(self.plugin_server, name, arguments)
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

    Asked of the server first, then read from ``schema.yaml``
    in the plugin's directory: the folder of the module that defines
    *factory*, else ``src/plugins/<name>`` / ``plugins/<name>`` below the
    working directory. register_existing_plugin_instance asks the instance
    only.
    """
    schema = None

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
        schema_dir = next((folder for folder in candidates if (folder / "schema.yaml").exists()), None)

        if schema_dir:
            try:
                schema = load_schema_from_dir(schema_dir, {'name': name})
                logger.debug(f"Loaded schema for plugin {name} from file with template support")
            except Exception as e:
                logger.warning(f"Failed to load schema for plugin {name}: {e}")
    return schema


def _register_web_capabilities(name: str, plugin_server: Any) -> None:
    """Hand a plugin to the web registry, if it serves web routes (a PluginWebInterface or anything like one)."""
    if hasattr(plugin_server, 'get_web_router'):
        plugin_web_registry.register_web_plugin(name, plugin_server)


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
            
        schema = None
        
        if hasattr(plugin_instance, 'get_schema_data'):
            try:
                schema = plugin_instance.get_schema_data()
                logger.debug(f"Loaded schema for plugin {name} from existing instance")
            except Exception as e:
                logger.warning(f"Failed to load schema from plugin instance {name}: {e}")
        
        tool_adapter = PluginToolAdapter(name, plugin_instance, schema)
        # The instance's hook default travels with it: hook registration looks it up in the calling agent's config,
        # and an agent built on another config (a test's, a CLI's) does not know this server -- without this its
        # hooks would register on schema defaults, i.e. on for every agent, whatever the instance said.
        tool_adapter.instance_hook_config = getattr(server_config, "hook_config", None)
        self.plugin_servers[name] = tool_adapter
        
        _register_web_capabilities(name, plugin_instance)
        logger.info(f"Registered existing plugin instance {name} in plugin_tool_registry")
    
    async def register_plugin(self, name: str, config: Optional[Dict[str, Any]] = None, parent_config: Optional[Dict[str, Any]] = None) -> None:
        """Build plugin *name* with *config* and register it as a tool server: a plugin's own way to add one that
        is not configured. What the configuration names, the Runtime builds."""
        if name not in self.plugin_factories:
            raise Exception(f"Unknown plugin: {name}")

        if name in self.plugin_servers:
            logger.warning(f"Plugin {name} already registered in tool registry. Re-registering with new config: {sorted(config or {})}")

        factory = self.plugin_factories[name]
        plugin_config = dict(config or {})  # copy to avoid mutating original
        # `type` is the server entry's own key, not one of the plugin's settings
        if 'type' in plugin_config:
            plugin_config.pop('type', None)

        if parent_config and isinstance(plugin_config, dict) and 'parent_llm' not in plugin_config:
            parent_llm = {}
            if 'llm_system' in parent_config:
                parent_llm['llm_system'] = parent_config['llm_system']
            if 'agent_llm_profiles' in parent_config:
                parent_llm['agent_llm_profiles'] = parent_config['agent_llm_profiles']
            parent_llm['llm'] = {}
            if parent_llm:
                plugin_config['parent_llm'] = parent_llm
                logger.debug(f"Injected parent_llm configuration into plugin {name}")

        # An agent plugin's factory expects the caller's AgentConfig as parent_agent_config.
        try:  # pragma: no cover - defensive
            if 'parent_agent_config' not in plugin_config and parent_config is not None:
                try:
                    from agent_system.config.models import AgentConfig  # local import
                    if isinstance(parent_config, AgentConfig):
                        plugin_config['parent_agent_config'] = parent_config
                    elif isinstance(parent_config, dict):
                        if 'llm_system' in parent_config:
                            plugin_config['parent_agent_config'] = AgentConfig.model_validate(parent_config)  # type: ignore[arg-type]
                except Exception:
                    logger.debug(f"Could not reconstruct AgentConfig for plugin {name} parent injection")
        except Exception:
            pass

        try:
            # The keys only: the values hold API keys and passwords.
            logger.info(f"tool registry creating plugin {name} with config: {sorted(plugin_config)}")
            from agent_system.config.models import AgentSystemConfig, ToolServerConfig, AgentConfig
            
            if parent_config and isinstance(parent_config, AgentSystemConfig):
                system_config = parent_config
            elif parent_config and isinstance(parent_config, dict):
                try:
                    system_config = AgentSystemConfig.model_validate(parent_config)
                except Exception:
                    system_config = AgentSystemConfig()
            else:
                system_config = AgentSystemConfig()
            
            if isinstance(plugin_config, ToolServerConfig):
                server_config = plugin_config
            else:
                agent_config = plugin_config.get('parent_agent_config') or AgentConfig()
                server_config = ToolServerConfig(
                    type=name,
                    enabled=True,
                    agent_config=agent_config,
                    **{k: v for k, v in plugin_config.items() if k not in ['parent_agent_config', 'parent_llm']}
                )
            
            plugin_server = factory(name, system_config, server_config)
        except Exception as e:
            logger.error(f"Failed to create plugin {name}: {e}")
            raise

        schema = _load_plugin_schema(name, plugin_server, factory)

        tool_adapter = PluginToolAdapter(name, plugin_server, schema)
        self.plugin_servers[name] = tool_adapter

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
        """Stop a plugin and forget it, its web side too."""
        if name in self.plugin_servers:
            adapter = self.plugin_servers[name]
            # Before its last reference goes: it may have sockets and tasks to close.
            await capabilities.stop_plugin(getattr(adapter, "plugin_server", adapter))
            self._started.discard(name)
            plugin_web_registry.unregister_web_plugin(name)
            del self.plugin_servers[name]
            logger.info(f"Unregistered plugin {name}")

    async def shutdown_all(self) -> None:
        """Stop every started plugin at the app's shutdown. They stay registered and can be started again."""
        for name in list(self._started):
            adapter = self.plugin_servers.get(name)
            if adapter is None:
                continue
            await capabilities.stop_plugin(getattr(adapter, "plugin_server", adapter))
            self._started.discard(name)
            logger.debug("Stopped plugin %s", name)

    def get_server(self, name: str) -> Optional[PluginToolAdapter]:
        """The adapter of a running plugin, by instance name."""
        return self.plugin_servers.get(name)

    def get_plugin(self, name: str) -> Any:
        """The running plugin instance registered as *name*, None where it is not loaded.

        How one plugin reaches another without importing it: by instance name, and a missing plugin is
        an answer, not an ImportError.
        """
        return getattr(self.plugin_servers.get(name), "plugin_server", None)

    def list_servers(self) -> List[str]:
        """The instance names of the registered plugins."""
        return list(self.plugin_servers.keys())

    def list_available_plugins(self) -> List[str]:
        """The discovered plugin types, registered or not."""
        return list(self.plugin_factories.keys())

    async def get_all_tools(self) -> Dict[str, List[ToolDef]]:
        """The tools of every registered plugin by its name; [] for one whose listing fails."""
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
        """Call a tool of the running plugin *plugin_name*."""
        server = self.get_server(plugin_name)
        if not server:
            raise Exception(f"Plugin {plugin_name} not registered")

        return await server.call_tool(tool_name, arguments)


#: The process's registry.
plugin_tool_registry = PluginToolRegistry()