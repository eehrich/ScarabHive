"""Which tools an agent's model is offered: the matchers for ``tools.allowed`` / ``tools.blocked``, and the build of
the tool schemas from the servers discovery let through (tool_discovery.py).
"""

from __future__ import annotations

from fnmatch import fnmatchcase
from typing import Any, Dict, Iterable, List, Optional, Tuple, TYPE_CHECKING
import difflib
import logging
import re

from ...tools.base import ToolDef, tool_defs_from_openai

if TYPE_CHECKING:
    from agent_system.servers.agent.components.tool_integration import ToolIntegrationManager

logger = logging.getLogger(__name__)

# What was reported already; the schemas are built for every run.
# Allowed patterns that match nothing: (agent, pattern).
_REPORTED_UNMATCHED: set[tuple[str, str]] = set()
# What is wrong with a server's tools or with a pattern: (server or place of the pattern, what).
_REPORTED_SERVERS: set[tuple[str, str]] = set()


def _warn_once(where: str, what: str, message: str, *args: Any) -> None:
    if (where, what) not in _REPORTED_SERVERS:
        _REPORTED_SERVERS.add((where, what))
        logger.warning(message, *args)


def _is_glob(pattern: str) -> bool:
    return any(character in pattern for character in "*?[")


def _fits(name: str, pattern: str) -> bool:
    """The name itself or a glob that matches it, with case on every platform."""
    return name == pattern or (_is_glob(pattern) and fnmatchcase(name, pattern))


def tool_matches_patterns(tool_name: str, server_name: str, patterns: List[str]) -> bool:
    """Whether one of *patterns* names this tool. A pattern means the same in an allowed and in a blocked list:

    - ``server/tool``: that tool; ``tool`` alone too, the name the model calls and the chat shows
    - ``server``: every tool of that server
    - a glob (``server/*``, ``*tool*``): what it matches of ``server/tool`` or of the bare tool name

    What the model is offered and what a call may reach (``Agent.dispatch_tool_call``) are both decided here: with two
    rules a tool hidden from the model could still be called.
    """
    path = f"{server_name}/{tool_name}" if server_name else tool_name
    return any(pattern in (server_name, tool_name) or _fits(path, pattern)
               or (_is_glob(pattern) and fnmatchcase(tool_name, pattern)) for pattern in patterns)


def _but_for_capitals(pattern: str, tools: Iterable[Tuple[str, str]]) -> Optional[str]:
    """The first of *tools*, (server, tool name) pairs, that *pattern* would name if capitals did not count."""
    return next((f"{server}/{tool}" for server, tool in tools
                 if tool_matches_patterns(tool.lower(), server.lower(), [pattern.lower()])), None)


def warn_about_capitals(where: str, patterns: Iterable[str], tools: List[Tuple[str, str]]) -> None:
    """Name, once, every pattern of *where* that names none of *tools* but would if capitals did not count: a block, a
    rule or a binding spelt that way does nothing."""
    for pattern in patterns:
        if any(tool_matches_patterns(tool, server, [pattern]) for server, tool in tools):
            continue
        meant = _but_for_capitals(pattern, tools)
        if meant:
            _warn_once(where, pattern, "%s: the pattern '%s' does not match '%s' -- capitals count", where, pattern, meant)


def server_matches_patterns(name: str, patterns: Optional[List[str]]) -> bool:
    """Whether discovery lets *name* through: a server, or an external tool (``weather.get_forecast``).

    A server passes when a pattern can name one of its tools; which ones it names is tool_matches_patterns' to say
    once the tools are known. So a glob without a server (``*_read``) lets every server through, and
    ``files_read`` the server ``files``; a pattern with a dot is about external tools.

    An external tool passes by a pattern for its whole name only (``weather.*``), not by ``weather`` or ``weather/*``.
    No patterns: nothing passes.
    """
    for pattern in patterns or ():
        if _fits(name, pattern):
            return True
        if "." in name:
            continue
        server, slash, _tool = pattern.partition("/")
        if _fits(name, server) if slash else ("." not in pattern
                                              and (_is_glob(pattern) or pattern.startswith(f"{name}_"))):
            return True
    return False


def external_reach(pattern: str, servers: dict[str, bool]) -> Optional[bool]:
    """Whether a pattern can grant a tool of a server in `servers` ({name: enabled}): None when it cannot, else
    whether one of the servers it can reach is enabled.

    Discovery compares an external tool as `server.tool`, the tool filter as `server.tool/server_tool`: only the exact
    dotted name and a pattern ending in `*` pass both, one with a `/` neither. Which tools a server has is unknown
    here, so a pattern that ends in `*` counts as reaching every server its head can match.
    """
    if "/" in pattern:
        return None
    if not any(character in pattern for character in "*?["):
        head, dot, tool = pattern.partition(".")
        return servers.get(head) if dot and tool else None
    if not pattern.endswith("*"):
        return None
    head, dot, _ = pattern.partition(".")
    # with a dot the head faces the server name, without one the whole pattern faces `server.` and the `*` takes the rest
    reached = [on for name, on in servers.items()
               if (fnmatchcase(name, head) if dot else fnmatchcase(f"{name}.", pattern))]
    return any(reached) if reached else None


def _unmatched_hint(pattern: str, tools: List[Tuple[str, str]], servers: List[str]) -> str:
    """What an allowed pattern that matches nothing probably meant."""
    server, _, tool = pattern.partition("/")
    if tool and (server, f"{server}_{tool}") in tools:
        return f"the tool name carries the instance prefix: '{server}/{server}_{tool}'"
    if server in servers and all(s != server for s, _ in tools):
        return f"server '{server}' is enabled but offered this agent no tools -- failed to start, or not a tool?"
    names = [f"{s}/{t}" for s, t in tools] + sorted(set(servers) | {s for s, _ in tools})
    close = difflib.get_close_matches(pattern, names, n=3)
    if close:
        return "closest: " + ", ".join(close)
    return "no tool or server of that name -- misspelt, or its server is not enabled?"


def _function_schema(tool: ToolDef) -> Dict[str, Any]:
    return {"type": "function",
            "function": {"name": tool.name, "description": tool.description, "parameters": tool.input_schema}}


class ToolSchemaBuilder:
    """Expands an agent's servers into the function schemas its model gets."""

    def __init__(
        self,
        agent_name: str,
        tool_integration_manager: ToolIntegrationManager,
        server_getter_func
    ):
        """*server_getter_func* looks a server up by name in every registry, None for an unknown one."""
        self.agent_name = agent_name
        self.tool_integration_manager = tool_integration_manager
        self.get_server = server_getter_func

    async def build_schemas(
        self,
        available_tools: List[str],
        allowed_patterns: Optional[List[str]] = None,
        blocked_patterns: Optional[List[str]] = None
    ) -> Tuple[List[Dict], Dict[str, str], List[str]]:
        """(the function schemas, {tool name: its server}, the names a prompt renders as ``tools``) of the servers and
        external tools discovery let through, held to both pattern lists; None for a list filters nothing.

        An external tool is mapped to its own name (``server.tool``). The names for a prompt are the internal tools and
        those of *available_tools* that have a tool left.
        """
        external, external_mapping = await self.tool_integration_manager.build_tool_schemas(available_tools)
        # By name: two external tools can be shortened to one, and the mapping knows the last of them.
        tools = [(external_mapping[name], schema)
                 for name, schema in {schema["function"]["name"]: schema for schema in external}.items()]
        for server_name in available_tools:
            server = None if "." in server_name else self.get_server(server_name)
            if server:
                tools += [(server_name, schema) for schema in await self._schemas_of(server_name, server)]

        try:
            names = [(server, schema["function"]["name"]) for server, schema in tools]
            self._warn_unmatched_allowed(names, allowed_patterns or [])
            warn_about_capitals(f"Agent '{self.agent_name}', tools.blocked", blocked_patterns or [], names)
            self._warn_unmatched_blocked(names, blocked_patterns or [])
        except Exception:  # a diagnostic must not fail the build
            logger.debug("Checking the tool patterns of %s failed", self.agent_name, exc_info=True)

        tools = [(server, schema) for server, schema in tools
                 if (not allowed_patterns or tool_matches_patterns(schema["function"]["name"], server, allowed_patterns))
                 and not (blocked_patterns and tool_matches_patterns(schema["function"]["name"], server, blocked_patterns))]
        # A call names the tool only: a second one of that name would be shown and never reached. The first keeps it, a
        # plugin's before an external one: a remote server picks the names of its tools.
        owners: Dict[str, str] = {}
        for server_name, schema in sorted(tools, key=lambda tool: "." in tool[0]):
            owners.setdefault(schema["function"]["name"], server_name)

        schemas: List[Dict] = []
        mapping: Dict[str, str] = {}
        for server_name, schema in tools:
            name = schema["function"]["name"]
            if name in mapping or owners[name] != server_name:
                _warn_once(server_name, name, "Tool '%s' of server '%s' is not offered: server '%s' has one of that name",
                           name, server_name, owners[name])
                continue
            mapping[name] = server_name
            schemas.append(schema)

        kept = mapping.keys() | set(mapping.values())
        usable = [name for name in available_tools if name in kept]
        usable += [name for name, server_name in mapping.items() if "." not in server_name]
        return schemas, mapping, usable

    async def _schemas_of(self, server_name: str, server: Any) -> List[Dict[str, Any]]:
        """The function schemas of the tools *server* lists; get_tools() is asked when list_tools() fails or names
        none."""
        self._warn_of_lost_entries(server_name, getattr(server, "plugin_server", server))
        for listing in ("list_tools", "get_tools"):
            if not hasattr(server, listing):
                continue
            try:
                listed = await server.list_tools() if listing == "list_tools" else tool_defs_from_openai(server.get_tools())
                schemas = [_function_schema(tool) for tool in listed]
            except NotImplementedError:  # a server without tools (hooks or a web page only)
                continue
            except Exception as error:
                _warn_once(server_name, "listing", "Server '%s': %s() failed, its tools may be missing: %r",
                           server_name, listing, error)
                continue
            if schemas:
                return schemas
        return []

    @staticmethod
    def _warn_of_lost_entries(server_name: str, server: Any) -> None:
        """Name every entry of the server's get_tools() that is no function schema: no listing takes it over."""
        try:
            lost = [entry for entry in server.get_tools() if not (isinstance(entry, dict) and "function" in entry)]
        except Exception:  # a server that lists its tools another way; one that fails is named by _schemas_of
            return
        for entry in lost:
            name = entry.get("name") if isinstance(entry, dict) else entry
            _warn_once(server_name, f"entry {name}", "Server '%s': its tool %r is left out, get_tools() has to list it as "
                       '{"type": "function", "function": {...}}', server_name, name)

    def _configured_servers(self) -> Tuple[Dict[str, bool], Dict[str, bool]]:
        """{name: enabled} of the configured plugin servers, and of the external ones."""
        config = getattr(self.tool_integration_manager, "system_config", None)
        found = (getattr(getattr(config, "plugins", None), "servers", None),
                 getattr(getattr(config, "external_servers", None), "remote_servers", None))
        plugins, external = ({name: bool(getattr(cfg, "enabled", True)) for name, cfg in servers.items()}
                             if isinstance(servers, dict) else {} for servers in found)
        return plugins, external

    def _warn_unmatched_blocked(self, tools: List[Tuple[str, str]], blocked_patterns: List[str]) -> None:
        """Log every ``tools.blocked`` pattern that is about one of the agent's servers and names none of its tools:
        the tool it means stays open. Not said of a server the agent does not have (a block list may be shared), nor
        of a pattern warn_about_capitals names."""
        servers = {server.partition(".")[0] for server, _ in tools}  # an external tool's is "server.tool"
        known = servers.union(*self._configured_servers())
        for pattern in blocked_patterns:
            if any(tool_matches_patterns(tool, server, [pattern]) for server, tool in tools) \
                    or _but_for_capitals(pattern, tools):
                continue
            head, slash, _tool = pattern.replace(".", "/", 1).partition("/")
            if slash:
                theirs = sorted(name for name in servers if fnmatchcase(name, head))
            else:  # a server, or a tool of the server with the longest name in front of it
                owner = max((name for name in known if f"{pattern}_".startswith(f"{name}_")), key=len, default=None)
                theirs = [owner] if owner in servers else []
            if theirs:
                _warn_once(self.agent_name, f"blocked {pattern}", "Agent '%s': tools.blocked pattern '%s' matches none of "
                           "the tools this agent has of %s -- it blocks nothing (%s)", self.agent_name, pattern,
                           ", ".join(theirs), _unmatched_hint(pattern, tools, theirs))

    def _warn_unmatched_allowed(self, tools: List[Tuple[str, str]], allowed_patterns: List[str]) -> List[str]:
        """Log every ``tools.allowed`` pattern that names none of *tools*, the (server, tool name) pairs of the servers
        discovery let through: a typo, a tool without its instance prefix, a server that is not enabled.

        Not said of a pattern that reaches an enabled external server, whose tools may only come when it connects.
        Only INFO when the pattern's servers are all configured and disabled: that is the operator's choice.
        Each (agent, pattern) once per process. Returns the messages of this call (for tests).
        """
        messages: List[str] = []
        unmatched = [pattern for pattern in dict.fromkeys(allowed_patterns)
                     if (self.agent_name, pattern) not in _REPORTED_UNMATCHED
                     and not any(tool_matches_patterns(tool, server, [pattern]) for server, tool in tools)]
        if not unmatched:
            return messages
        enabled, remote = self._configured_servers()
        for pattern in unmatched:
            reach = external_reach(pattern, remote)
            if reach:
                continue
            _REPORTED_UNMATCHED.add((self.agent_name, pattern))
            head = pattern.split("/", 1)[0]
            reached = [on for name, on in enabled.items() if fnmatchcase(name, head)]
            if reach is False or (reached and not any(reached)):
                message = (f"Agent '{self.agent_name}': tools.allowed pattern '{pattern}' "
                           "gives no tool -- its server is disabled")
                logger.info(message)
            else:
                on = [name for name, is_on in enabled.items() if is_on]
                server = re.split(r"[/.]", pattern, maxsplit=1)[0]
                meant = _but_for_capitals(pattern, tools) or next(
                    (name for name in [*on, *remote] if name != server and name.lower() == server.lower()), None)
                hint = f"capitals count: it is '{meant}'" if meant else _unmatched_hint(pattern, tools, on)
                message = (f"Agent '{self.agent_name}': tools.allowed pattern '{pattern}' "
                           f"matches no tool -- it gives the agent nothing ({hint})")
                logger.warning(message)
            messages.append(message)
        return messages
