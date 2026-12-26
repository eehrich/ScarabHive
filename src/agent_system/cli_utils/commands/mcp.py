"""`agent-cli mcp`: inspect the external MCP servers -- list, status, test, tools.

Read-only. The command starts ``ToolServerIntegration``, runs one action through the services the API uses as well
(``ToolServerService``, ``ToolService.list_tools``) and shuts the integration down again.
"""
from __future__ import annotations

import json
import logging
import sys
from typing import Any

from ...services import ToolServerService, ToolService
from ...tools.integration import ToolServerIntegration
from ...utils.text import shorten
from ..common import colorize, stream_supports_unicode, supports_color
from ..event_loop import run_async
from .table import print_table

logger = logging.getLogger(__name__)

_STATUS_COLOURS = {"connected": "32", "disconnected": "31"}


async def _mcp_list_servers(tool_server_service: ToolServerService, args: Any) -> bool:
    """List configured external MCP servers using ToolServerService."""
    try:
        servers = await tool_server_service.list_servers()

        if args.out_format == "json":
            print(json.dumps(servers, indent=2, ensure_ascii=False))
        else:
            if not servers:
                print("No external MCP servers configured.")
                return True

            rows = []
            for server in servers:
                status = server.get("status", "unknown")
                rows.append((
                    server["name"],
                    server.get("address", ""),
                    colorize(status, _STATUS_COLOURS.get(status, "90")),
                    shorten(server.get("description", "") or "", 80, ellipsis="..."),
                ))

            print_table(rows, ["NAME", "ADDRESS", "STATUS", "DESCRIPTION"])

    except Exception as e:
        logger.exception("Failed to list tool servers: %s", e)
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return False
    return True


# The _mcp_* helpers print their error and answer whether the action succeeded; a failure becomes exit code 1.
async def _mcp_status_servers(tool_server_service: ToolServerService, server_name: str | None, args: Any) -> bool:
    """Show status of external MCP servers using ToolServerService."""
    try:
        if server_name:
            status_info = await tool_server_service.get_server_status(server_name)
            if status_info is None:
                status_info = {"error": f"Server '{server_name}' not found in configuration"}
            print(json.dumps(status_info, indent=2, ensure_ascii=False))
            return "error" not in status_info
        return await _mcp_list_servers(tool_server_service, args)
    except Exception as e:
        logger.exception("Failed to get server status: server=%s, error=%s", server_name, e)
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return False


async def _mcp_test_server(tool_server_service: ToolServerService, server_name: str) -> bool:
    """Test connectivity and basic functionality of an external MCP server using ToolServerService."""
    try:
        result = await tool_server_service.test_server(server_name)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return bool(result.get("success"))
    except Exception as e:
        logger.exception("Failed to test server: server=%s, error=%s", server_name, e)
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return False


async def _list_server_tools_via_service(tool_service: ToolService, server_name: str, args: Any) -> bool:
    """List all available tools for a server using ToolService."""
    try:
        result = await tool_service.list_tools(server_name, include_filtering=True)

        # An error is printed as it is: a table of it would read "No tools available".
        if args.out_format == "table" and "error" not in result:
            rule_char = "─" if (supports_color() and stream_supports_unicode(sample="─")) else "-"
            head_char = "─" if (supports_color() and stream_supports_unicode(sample="─")) else "="
            print(f"\n{colorize(f'Server: {server_name}', '1;36')}")
            print(colorize(head_char * (len(server_name) + 8), "90"))

            available_tools = result.get("available_tools", [])
            if not available_tools:
                print(colorize("No tools available", "90"))
            else:
                # Only `blocked` filters an external server (ToolService.list_tools)
                blocked = set(result.get("filtering", {}).get("blocked_tools") or [])

                print(f"\n{colorize(f'Available Tools ({len(available_tools)}):', '1')}")
                print(colorize(rule_char * 30, "90"))
                for tool in available_tools:
                    tag = f" {colorize('[BLOCKED]', '31')}" if tool in blocked else ""
                    print(f"  {tool}{tag}")

                effective = result.get("effective_tools", available_tools)
                print(f"\n{colorize(f'Effective Tools ({len(effective)}):', '1')}")
                print(colorize(rule_char * 30, "90"))
                for tool in effective:
                    print(f"  {tool}")
        else:
            print(json.dumps(result, indent=2, ensure_ascii=False))
        return "error" not in result

    except Exception as e:
        logger.exception("Failed to list tools: server=%s, error=%s", server_name, e)
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        return False


async def _run_mcp_action(args: Any, config: Any) -> bool:
    """Start the tool integration, run the action, shut the integration down."""
    tool_integration = ToolServerIntegration(config=config)
    try:
        try:
            await tool_integration.initialize(config)
        except Exception as e:
            # Non-fatal: list/status still report the configuration
            logger.warning(f"tool integration initialization failed, continuing without live clients: {e}", exc_info=True)

        tool_server_service = ToolServerService(tool_integration, config)
        if args.action == "list":
            return await _mcp_list_servers(tool_server_service, args)
        if args.action == "status":
            return await _mcp_status_servers(tool_server_service, args.server, args)
        if args.action == "test":
            return await _mcp_test_server(tool_server_service, args.server)
        return await _list_server_tools_via_service(
            ToolService(tool_integration, config), args.server, args)
    finally:
        # Closes the HTTP sessions and stdio children the start opened.
        try:
            await tool_integration.shutdown()
        except Exception as e:
            logger.debug(f"Error shutting down ToolServerIntegration: {e}")


def run_mcp_command(args: Any, config: Any) -> None:
    """Run an `mcp` action (a bare `mcp` prints its help in agent_cli); exit 1 when it failed."""
    try:
        ok = run_async(_run_mcp_action(args, config))
    except Exception as e:
        print(json.dumps({"error": str(e)}, ensure_ascii=False))
        ok = False
    if not ok:
        sys.exit(1)
