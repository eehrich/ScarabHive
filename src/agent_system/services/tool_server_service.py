"""How the tool servers stand: the external (MCP) servers one by one for ``agent-cli mcp``, and everything at once for
the System panel (get_comprehensive_status)."""
from __future__ import annotations

import asyncio
import logging
import socket
from typing import Any, Optional
from urllib.parse import urlparse

from agent_system.tools.integration import ToolServerIntegration
from agent_system.config.models import AgentSystemConfig


logger = logging.getLogger(__name__)


async def external_client_or_none(tool_integration: Any, server_name: str):
    """The live connection to *server_name* in the external client pool, or None. Never raises: its callers report
    a status and degrade to "not connected"."""
    try:
        provider = getattr(tool_integration, "external_provider", None)
        pool = getattr(provider, "pool", None) if provider else None
        if pool is None:
            return None
        client = pool.get(server_name)
        if hasattr(client, '__await__'):
            client = await client
        return client
    except Exception as e:
        logger.debug(f"Exception getting client for {server_name}: {e}")
        return None


class ToolServerService:

    def __init__(self, tool_integration: ToolServerIntegration, config: AgentSystemConfig):
        self._mcp = tool_integration
        self._config = config

    async def list_servers(
        self,
        enabled_only: bool = False,
        include_tools: bool = False
    ) -> list[dict[str, Any]]:
        """The configured external servers: name, enabled, connected, status (disabled, connected, disconnected),
        type, description, url; with *include_tools* the names of a connected one's tools and their number."""
        servers = []

        configured = self._mcp.configured_external_servers or {}

        for name, server_config in configured.items():
            if enabled_only and not server_config.enabled:
                continue

            client = None
            try:
                client = await self._get_client_safe(name)
            except Exception as e:
                logger.debug(f"Could not get client for {name}: {e}")

            is_connected = client is not None

            if not server_config.enabled:
                status = "disabled"
            elif is_connected:
                status = "connected"
            else:
                status = "disconnected"

            server_info = {
                "name": name,
                "enabled": server_config.enabled,
                "connected": is_connected,
                "status": status,
                "type": "external",
                "description": server_config.description or name.replace('_', ' ').title(),
                "url": server_config.url if hasattr(server_config, 'url') else "",
                "address": server_config.url if hasattr(server_config, 'url') else ""
            }

            if include_tools and is_connected and client:
                try:
                    tools = await client.list_tools()
                    tool_list = [tool.name for tool in tools] if tools else []
                    server_info["tools"] = tool_list
                    server_info["tool_count"] = len(tool_list)
                except Exception as e:
                    logger.warning(f"Could not list tools for {name}: {e}")
                    server_info["tools"] = []
                    server_info["tool_count"] = 0

            servers.append(server_info)

        return servers

    async def get_server_status(
        self,
        server_name: str,
        include_tools: bool = True
    ) -> Optional[dict[str, Any]]:
        """One external server as ``list_servers`` shows it, with ``error`` where asking for its connection failed and
        ``tools_error`` where it could not list its tools; None for one that is not configured."""
        if server_name not in self._mcp.configured_external_servers:
            logger.warning(f"Server '{server_name}' not found in configuration")
            return None

        server_config = self._mcp.configured_external_servers[server_name]

        client = None
        error = None
        try:
            client = await self._get_client_safe(server_name)
        except Exception as e:
            error = str(e)
            logger.debug(f"Failed to get client for {server_name}: {e}")

        is_connected = client is not None

        status = {
            "name": server_name,
            "connected": is_connected,
            "enabled": server_config.enabled,
            "type": "external",
            "description": server_config.description or server_name.replace('_', ' ').title(),
            "url": server_config.url if hasattr(server_config, 'url') else ""
        }

        if error:
            status["error"] = error

        if include_tools:
            if is_connected and client:
                try:
                    tools = await client.list_tools()
                    tool_list = [tool.name for tool in tools] if tools else []
                    status["tools"] = tool_list
                    status["tool_count"] = len(tool_list)
                except Exception as e:
                    logger.warning(f"Failed to list tools for {server_name}: {e}")
                    status["tools"] = []
                    status["tool_count"] = 0
                    status["tools_error"] = str(e)
            else:
                status["tools"] = []
                status["tool_count"] = 0

        return status

    async def test_server(self, server_name: str) -> dict[str, Any]:
        """Ask an external server for its tools: ``success``, ``connected``, ``tools_available``, ``response_time_ms``,
        or ``error`` with why not."""
        import time

        if server_name not in self._mcp.configured_external_servers:
            return {
                "success": False,
                "error": f"Server '{server_name}' not found in configuration"
            }

        server_config = self._mcp.configured_external_servers[server_name]

        if not server_config.enabled:
            return {
                "success": False,
                "error": f"Server '{server_name}' is disabled in configuration"
            }

        start_time = time.time()
        try:
            client = await self._get_client_safe(server_name)
            if not client:
                return {
                    "success": False,
                    "connected": False,
                    "error": "Failed to establish connection"
                }

            tools = await client.list_tools()
            response_time = (time.time() - start_time) * 1000  # ms

            return {
                "success": True,
                "connected": True,
                "tools_available": len(tools) if tools else 0,
                "response_time_ms": round(response_time, 2)
            }
        except Exception as e:
            response_time = (time.time() - start_time) * 1000  # ms
            logger.error(f"Server test failed for {server_name}: {e}")
            return {
                "success": False,
                "connected": False,
                "response_time_ms": round(response_time, 2),
                "error": str(e)
            }

    async def list_all_tools(
        self,
        server_name: Optional[str] = None,
        include_blocked: bool = True
    ) -> dict[str, list[dict[str, Any]]]:
        """The tools by server name (of one server with *server_name*), each a dict with name, description,
        input_schema and ``blocked``. {} where they cannot be listed."""
        try:
            all_tools = await self._mcp.list_all_tools()

            if server_name:
                external_tools = all_tools.get("external_servers", {})
                plugin_tools = all_tools.get("plugins", {})

                result = {}
                if server_name in external_tools:
                    tools = external_tools[server_name]
                    if not include_blocked:
                        tools = [t for t in tools if not t.get("blocked", False)]
                    result[server_name] = tools
                elif server_name in plugin_tools:
                    tools = plugin_tools[server_name]
                    if not include_blocked:
                        tools = [t for t in tools if not t.get("blocked", False)]
                    result[server_name] = tools

                return result

            result = {}
            external = all_tools.get("external_servers", {})
            plugins = all_tools.get("plugins", {})

            all_servers = {}
            all_servers.update(external)
            all_servers.update(plugins)

            if not include_blocked:
                for server, tools in all_servers.items():
                    result[server] = [t for t in tools if not t.get("blocked", False)]
            else:
                result = all_servers

            return result
        except Exception as e:
            logger.error(f"Failed to list tools: {e}")
            return {}

    async def _get_client_safe(self, server_name: str):
        """The live connection to *server_name*, or None (external_client_or_none)."""
        return await external_client_or_none(self._mcp, server_name)

    async def _check_external_connectivity(self, server_name: str, url: str) -> bool:
        """Whether something accepts connections at *url*'s host and port. In a thread: a name lookup knows no timeout,
        and on the loop it would hold up every other request."""
        try:
            parsed = urlparse(url)
            address = (parsed.hostname or "127.0.0.1", parsed.port or (443 if parsed.scheme == "https" else 80))

            def probe() -> bool:
                with socket.create_connection(address, timeout=2):
                    return True

            return await asyncio.to_thread(probe)
        except Exception as e:
            logger.debug(f"Connectivity check failed for {server_name}: {e}")
            return False

    async def _plugin_rows(self, registry) -> list[dict[str, Any]]:
        """The status rows of the public plugin servers in *registry*."""
        plugin_registry = getattr(self._mcp, 'plugin_registry', None) if self._mcp else None
        rows = []
        for server_id, server in list(getattr(registry, "_servers", {}).items()):
            # Asked of the server itself: the adapter below does not carry the flag
            if getattr(server, '_tool_public', True) is False:
                continue
            # A plugin that is no ToolServer has no list_tools(); its adapter knows the other ways to name tools
            source = server
            if not hasattr(source, 'list_tools') and plugin_registry is not None:
                source = plugin_registry.get_server(server_id) or server
            try:
                tools = (await source.list_tools() or []) if hasattr(source, 'list_tools') else []
                detailed_tools = [{'name': tool.name, 'description': tool.description, 'parameters': tool.input_schema}
                                  for tool in tools]
            except NotImplementedError:     # it has none: hooks or web pages only
                detailed_tools = []
            except Exception as e:
                logger.warning(f"list_tools() failed for {server_id}: {e}")
                detailed_tools = []
            rows.append({
                "id": server_id,
                "name": server_id.replace('_', ' ').title(),
                "type": "plugin",
                "connected": True,
                "tools": [tool['name'] for tool in detailed_tools],
                "detailed_tools": detailed_tools,
                "tool_count": len(detailed_tools),
            })
        return rows

    async def _external_rows(self) -> list[dict[str, Any]]:
        """The status rows of the external servers, the disabled ones left out. All are probed at once; one that
        answers and has no connection is connected."""
        if not self._mcp or not self._mcp.initialized:
            return []
        configured = {name: server for name, server in (self._mcp.configured_external_servers or {}).items()
                      if server.enabled}
        before = self._mcp.list_external_clients()

        async def probe(name: str, url: str) -> bool:
            if not url:
                return False
            reachable = await self._check_external_connectivity(name, url)
            if reachable and name not in before:
                try:
                    await self._mcp.retry_connect_server(name)
                except Exception as e:
                    logger.warning(f"Failed to reconnect to {name}: {e}")
            return reachable

        urls = {name: getattr(configured.get(name), "url", None) or ""
                for name in [*configured, *(name for name in before if name not in configured)]}
        reachable = dict(zip(urls, await asyncio.gather(*(probe(name, url) for name, url in urls.items()))))
        connected = self._mcp.list_external_clients()
        tools_of = (await self._mcp.list_all_tools()).get("external_servers", {})
        rows = []
        for name, url in urls.items():
            title = getattr(configured.get(name), "description", None) or name.replace('_', ' ').title()
            detailed_tools = [{
                'name': tool["name"],
                'description': tool.get("description", f"Tool from {title}"),
                'parameters': tool.get("input_schema") or tool.get("parameters", {}),
                'blocked': tool.get("blocked", False)
            } for tool in tools_of.get(name, [])]
            has_client = name in connected
            rows.append({
                "id": name,
                "name": title,
                "type": "external",
                # A client outlives its server, and an open port says nothing of the connection: both have to hold.
                # Without a URL (stdio) there is no port to ask.
                "connected": has_client and (reachable[name] or not url),
                "reachable": reachable[name] if url else has_client,
                "tools": [tool['name'] for tool in detailed_tools],
                "detailed_tools": detailed_tools,
                "tool_count": len(detailed_tools),
                "url": url,
            })
        return rows

    async def get_comprehensive_status(self, registry=None) -> dict[str, Any]:
        """The plugin servers of *registry* and the external servers, with their tools and whether they answer now.

        ``servers`` holds every row (id, name, type, connected, tools, detailed_tools, tool_count; an external one also
        reachable and url), ``plugins`` and ``external_servers`` the same by id. Asking connects an external server
        that answers and has no connection.
        """
        servers = await self._plugin_rows(registry)
        try:
            servers += await self._external_rows()
        except Exception as e:
            logger.error(f"Failed to get external servers: {e}")

        def by_id(kind: str) -> dict[str, Any]:
            return {row["id"]: {key: value for key, value in row.items() if key != "type"}
                    for row in servers if row["type"] == kind}

        return {
            "plugins": by_id("plugin"),
            "external_servers": by_id("external"),
            "servers": servers,
            "total_servers": len(servers),
            "total_tools": sum(row["tool_count"] for row in servers)
        }
