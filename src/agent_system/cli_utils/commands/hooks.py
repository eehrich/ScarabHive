"""`agent-cli hooks`: list and inspect.

Hooks register while the plugins load, so ``run_hooks_command`` loads them (``ToolServerIntegration.initialize``, which
connects the enabled external MCP servers too) before the registry is read, and shuts them down after.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from agent_system.cli_utils.commands.table import print_table
from agent_system.cli_utils.common import colorize, stream_supports_unicode
from agent_system.cli_utils.event_loop import run_async
from agent_system.hooks import get_hook_registry, HookType
from agent_system.tools.integration import ToolServerIntegration
from agent_system.utils.text import shorten


def _hooks_list(args: Any) -> None:
    """List all registered hooks."""
    registry = get_hook_registry()
    hook_type_filter = getattr(args, 'hook_type', None)
    hooks = [
        (hook_type, info)
        for hook_type, names in registry.list_hooks(HookType(hook_type_filter) if hook_type_filter else None).items()
        for info in map(registry.get_hook_info, names) if info
    ]
    if args.out_format == "json":
        print(json.dumps([info for _hook_type, info in hooks], indent=2, ensure_ascii=False))
        return
    if not hooks:
        print("No hooks registered")
        return
    unicode_ok = stream_supports_unicode(sample="✓✗")
    yes_mark = colorize("✓" if unicode_ok else "+", "32")
    no_mark = colorize("✗" if unicode_ok else "x", "31")
    print_table([(
        info["name"],
        hook_type,
        yes_mark if info["enabled"] else no_mark,
        f"{info['timeout']}s",
        _order_cell(info["order"]),
        shorten(info["description"] or "", 53, ellipsis="..."),
    ) for hook_type, info in hooks], ["NAME", "TYPE", "ENABLED", "TIMEOUT", "ORDER", "DESCRIPTION"])


def _order_cell(order_spec: dict) -> str:
    """The first two hooks each side of the order names, "-" without any."""
    parts = [f"{side}:{','.join(order_spec[side][:2])}{'...' if len(order_spec[side]) > 2 else ''}"
             for side in ("after", "before") if order_spec.get(side)]
    return " ".join(parts) or "-"


def _hooks_inspect(hook_name: str) -> bool:
    """Show detailed information about a specific hook."""
    info = get_hook_registry().get_hook_info(hook_name)
    if not info:
        print(json.dumps({"error": f"Hook '{hook_name}' not found"}, ensure_ascii=False))
        return False
    print(json.dumps(info, indent=2, ensure_ascii=False))
    return True


def handle_hooks_command(args: Any) -> bool:
    """Handle hooks subcommands. False means failed: the caller exits 1."""
    action = getattr(args, 'action', 'list')
    
    if action == "list":
        _hooks_list(args)
        return True
    if action == "inspect":
        hook_name = getattr(args, 'name', None)
        if not hook_name:
            print(json.dumps({"error": "Hook name required for inspect action"}, ensure_ascii=False))
            return False
        return _hooks_inspect(hook_name)
    print(json.dumps({"error": f"Unknown hooks action: {action}"}, ensure_ascii=False))
    return False


def run_hooks_command(args: Any, config: Any) -> None:
    """Load the plugins, run the hooks action, exit 1 when it failed."""
    async def handle_hooks_with_plugins() -> bool:
        tool_integration = ToolServerIntegration(config=config)
        try:
            try:
                await tool_integration.initialize(config)
            except Exception as e:
                # Not "continue anyway" as in `mcp`: the list would be anything. A single plugin that fails is
                # skipped and logged, as in the server.
                print(f"Error: loading the plugins failed: {e}", file=sys.stderr)
                return False
            return handle_hooks_command(args)
        finally:
            await tool_integration.shutdown()

    if not run_async(handle_hooks_with_plugins()):
        sys.exit(1)
