"""Slash commands that plugins bring along: collecting and running them.

A plugin declares them in its ``schema.yaml``, next to its tools::

    commands:
      - name: compact
        description: "compact this conversation now"
        tool: "{{ name }}_compact"
        argument: query          # optional: rest of the line -> this parameter
        argument_hint: "<text>"  # optional: shown in /help
        params: {operation: list}  # optional: fixed for every call

A command runs one of the plugin's tools through ``Agent.dispatch_tool_call`` and prints the result, without an LLM
turn. So it can do what the agent's allowlist permits and nothing else, and one whose tool the agent may not call is
not listed. Text that becomes a message for the model is a skill's job, not a command's.

The types are in ``agent_system.chat_commands``, which needs no running agent; this module does.
"""
from __future__ import annotations

import logging
from typing import Any, Optional, Sequence

from agent_system.chat_commands import (
    PluginCommand,
    is_builtin_command,
    is_typeable_command_name,
)

logger = logging.getLogger(__name__)

#: Parameters a command must not set, without case and underscores (``requestId`` is ``request_id``); every name
#: with a leading underscore belongs to them. ``dispatch_tool_call`` drops ``request_id`` and the underscore names
#: before it adds the real ones, so the argument would be lost. ``session_id`` and ``agent_name`` arrive, and pick a
#: session or an agent (``Agent.call``, lessons_learned). ``status`` and ``user_id`` are ordinary tool parameters.
_RESERVED_ARGUMENTS = frozenset({"requestid", "sessionid", "agentname"})


def _is_reserved_argument(argument: str) -> bool:
    return (argument.startswith("_")
            or argument.replace("_", "").lower() in _RESERVED_ARGUMENTS)


def collect_plugin_commands(agent: Any) -> list[PluginCommand]:
    """Every plugin command *agent* can run, sorted by name.

    The schemas are the rendered ones, so a plugin mounted twice under two names yields the commands of both. A plugin
    that is broken or has no commands is skipped: the chat must come up without it.
    """
    registry = getattr(agent, "registry", None)
    if registry is None:
        return []
    try:
        server_names = list(registry.list())
    except Exception:  # a broken registry must not end the chat
        logger.debug("Could not list registry servers", exc_info=True)
        return []

    commands: list[PluginCommand] = []
    hidden: list[str] = []
    for server_name in server_names:
        listed: set[str] = set()
        for raw in _declared_commands(registry, server_name):
            command = _build_command(server_name, raw)
            if command is None:
                continue
            if _denial(agent, command.tool) is not None:
                hidden.append(command.qualified)
                continue
            if command.name.lower() in listed:
                # Both have one spelling, which cannot mean the second
                logger.warning("Plugin '%s' declares the command %r twice; the first one counts",
                               server_name, command.name)
                continue
            listed.add(command.name.lower())
            commands.append(command)
    if hidden:  # one line: the list is collected on every help and autocomplete request
        logger.debug("Hiding %d commands this agent may not run: %s", len(hidden), ", ".join(hidden))
    return sorted(commands, key=lambda c: (c.name, c.plugin))


def _declared_commands(registry: Any, server_name: str) -> list[dict]:
    """The raw ``commands:`` entries of one server, or an empty list."""
    try:
        server = registry.get(server_name)
        getter = getattr(server, "get_schema_data", None)
        if getter is None:
            return []
        declared = (getter() or {}).get("commands")
    except Exception:  # one schema that does not load, not all of them
        logger.debug("Could not read schema of '%s'", server_name, exc_info=True)
        return []
    if declared is None:
        return []
    if not isinstance(declared, list):
        logger.warning("Plugin '%s': 'commands' must be a list, got %s",
                       server_name, type(declared).__name__)
        return []
    return [entry for entry in declared if isinstance(entry, dict)]


def _build_command(server_name: str, raw: dict) -> Optional[PluginCommand]:
    """One schema entry as a PluginCommand, or None for an unusable one; the log names it for its author."""
    name = str(raw.get("name") or "").strip()
    tool = str(raw.get("tool") or "").strip()
    if not name or not tool:
        logger.warning("Plugin '%s': command entry needs 'name' and 'tool', got %r",
                       server_name, raw)
        return None
    if not is_typeable_command_name(name):
        logger.warning("Plugin '%s': command name %r cannot be typed as a "
                       "slash command and would only sit in the help",
                       server_name, name)
        return None
    argument = raw.get("argument")
    if argument and _is_reserved_argument(str(argument).strip()):
        logger.warning("Plugin '%s': command %r may not bind its argument to "
                       "the reserved parameter %r", server_name, name, argument)
        return None
    params = _fixed_params(server_name, name, raw.get("params"),
                           str(argument).strip() if argument else None)
    if params is None:
        return None
    return PluginCommand(
        plugin=server_name,
        name=name,
        summary=str(raw.get("description") or "").strip(),
        tool=tool,
        argument=str(argument).strip() if argument else None,
        argument_hint=str(raw.get("argument_hint") or "").strip(),
        params=params,
    )


def _fixed_params(server_name: str, command: str, raw: Any,
                  argument: Optional[str]) -> Optional[dict[str, Any]]:
    """The parameters a command fixes for every call, or None if the command is unusable.

    They are how a tool with several operations gets one command for each. A bad entry drops the whole command: run
    with half its parameters it could call another operation.
    """
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        logger.warning("Plugin '%s': command %r: 'params' must be a mapping, got %s",
                       server_name, command, type(raw).__name__)
        return None
    params: dict[str, Any] = {}
    for key, value in raw.items():
        key = str(key).strip()
        if not key:
            logger.warning("Plugin '%s': command %r has a parameter without a name",
                           server_name, command)
            return None
        if _is_reserved_argument(key):
            logger.warning("Plugin '%s': command %r may not set the reserved "
                           "parameter %r", server_name, command, key)
            return None
        if argument and key == argument:
            logger.warning("Plugin '%s': command %r fixes %r and also binds its "
                           "argument to it", server_name, command, key)
            return None
        params[key] = value
    return params


def _denial(agent: Any, tool: str) -> Optional[str]:
    """Why the agent may not run *tool*, or None.

    Resolves the server that owns the tool as ``dispatch_tool_call`` does and asks the agent's own predicate, so the
    listing never offers what the call would refuse. An agent that cannot answer gets no plugin commands.
    """
    resolve = getattr(agent, "_resolve_flat_tool_name", None)
    predicate = getattr(agent, "tool_dispatch_denial", None)
    if resolve is None or predicate is None:
        return "agent cannot authorize tool dispatch"
    try:
        server, server_name = resolve(tool)
        if server is None:
            logger.warning("No server provides tool '%s' named by a plugin "
                           "command — check the 'tool:' in its schema.yaml", tool)
            return f"no server provides {tool!r}"
        return predicate(tool, server_name)
    except Exception as e:  # in doubt it may not
        logger.debug("Authorization check for %s failed", tool, exc_info=True)
        return f"authorization check failed: {e}"


def format_command_result(result: Any) -> str:
    """A tool result as one readable block: the plugin's own ``message`` where there is one, otherwise the fields."""
    if isinstance(result, str):
        return result
    if not isinstance(result, dict):
        return str(result)
    status = result.get("status")
    if status == "error":
        return f"error: {result.get('error') or result.get('message') or 'failed'}"
    message = result.get("message")
    if isinstance(message, str) and message:
        return message
    fields = {k: v for k, v in result.items()
              if not k.startswith("_") and not (k == "status" and v == "success")}
    if not fields:
        return "done"
    lines: list[str] = []
    for key, value in fields.items():
        if isinstance(value, list) and not value:
            lines.append(f"{key}: (none)")
            continue
        rows = _record_rows(value)
        if rows:
            lines.append(f"{key} ({len(value)}):")
            lines.extend(rows)
        else:
            lines.append(f"{key}: {value}")
    return "\n".join(lines)


#: Rows of a list a command prints; more than that nobody reads at a prompt
_MAX_ROWS = 20


def _record_rows(value: Any) -> list[str]:
    """A list of records as one line each, or [] when *value* is none."""
    from agent_system.chat_actions import one_line

    if not isinstance(value, list) or not value:
        return []
    if not all(isinstance(row, dict) for row in value):
        return []
    lines = []
    for row in value[:_MAX_ROWS]:
        fields = [f"{key}={one_line(item, 40)}" for key, item in row.items()
                  if item not in (None, "", [], {}) and not str(key).startswith("_")]
        lines.append("  " + "  ".join(fields) if fields else "  (empty)")
    if len(value) > _MAX_ROWS:
        lines.append(f"  ... {len(value) - _MAX_ROWS} more")
    return lines


async def run_plugin_command(
    agent: Any,
    command: PluginCommand,
    payload: str = "",
    *,
    session_id: Optional[str] = None,
    user_id: Optional[str] = None,
) -> str:
    """Run *command* and return what to print.

    Never raises: one plugin that fails must not end the chat, so the failure is the answer.
    """
    payload = payload.strip()
    if payload and not command.argument:
        return (f"/{command.name} takes no arguments "
                f"(got {payload!r}).")
    params: dict[str, Any] = dict(command.params)
    if command.argument and payload:
        params[command.argument] = payload
    try:
        result = await agent.dispatch_tool_call(
            command.tool, params, session_id=session_id, user_id=user_id)
        # Inside the try: it formats values the plugin chose
        return format_command_result(result)
    except Exception as e:
        logger.warning("Plugin command /%s failed: %s", command.qualified, e,
                       exc_info=True)
        return f"/{command.name} failed: {e}"


def spellings(commands: Sequence[PluginCommand]) -> list[str]:
    """How each command must be typed, without the slash, in the same order.

    Bare while its name is unique and no built-in has it, ``plugin:name`` otherwise: what the resolution follows, so
    neither help nor a typo suggestion offers a spelling that reaches something else.
    """
    names = [c.name.lower() for c in commands]
    return [c.name if names.count(c.name.lower()) == 1
            and not is_builtin_command(c.name)
            else c.qualified
            for c in commands]


def help_lines(commands: Sequence[PluginCommand]) -> list[str]:
    """Help block for the plugin commands, or an empty list if there are none."""
    if not commands:
        return []
    displays = [
        f"/{spelling}" + (f" {c.argument_hint}" if c.argument_hint else "")
        for spelling, c in zip(spellings(commands), commands)
    ]
    width = max(len(d) for d in displays)
    lines = ["", "Plugin commands:"]
    lines += [f"  {display:<{width}}   {command.summary}".rstrip()
              for display, command in zip(displays, commands)]
    return lines
