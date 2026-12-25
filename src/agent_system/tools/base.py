"""What a tool server is: its tool definitions, the base class plugins inherit, the registry.

A tool server is a plain Python object with ``call(tool, params)``. It speaks no
protocol -- the Model Context Protocol lives in the ``mcp_client`` plugin, which
talks to foreign servers through the official SDK.
"""

from __future__ import annotations

import inspect
import logging
from abc import ABC
from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, TYPE_CHECKING

from ..utils.text import shorten

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig


class ToolServerCapability(Enum):
    """What a tool server offers."""
    TOOLS = "tools"
    RESOURCES = "resources"
    PROMPTS = "prompts"


@dataclass
class ToolDef:
    """One tool: the name the model calls, what it does, and its JSON Schema."""
    name: str
    description: str
    input_schema: Dict[str, Any]  # JSON Schema for input validation


def tool_def_from_function(func_def: Dict[str, Any]) -> ToolDef:
    """A ToolDef from the ``function`` part of an OpenAI tool schema."""
    return ToolDef(
        name=func_def['name'],
        description=func_def.get('description', f'Tool {func_def["name"]}'),
        input_schema=func_def.get('parameters', {}),
    )


def tool_defs_from_openai(tool_schemas: Any) -> List[ToolDef]:
    """ToolDefs for the ``{"type": "function", "function": {...}}`` entries of
    *tool_schemas*; entries of any other shape are skipped."""
    return [tool_def_from_function(schema['function']) for schema in tool_schemas
            if isinstance(schema, dict) and 'function' in schema]


def _name_of(tool: Any) -> str:
    """The name of one entry of a ``list_tools()``: a ToolDef, or a dict with or without the OpenAI ``function``."""
    if isinstance(tool, dict):
        return str((tool.get("function") or tool).get("name"))
    return str(tool.name)


def strip_server_prefix(server_name: str, tool_name: str) -> str:
    """*tool_name* without a leading ``"<server_name>_"``, else unchanged."""
    prefix = f"{server_name}_"
    return tool_name[len(prefix):] if tool_name.startswith(prefix) else tool_name


#: One status row's worth of text: the WebUI shows a row on a single line, whatever is longer nobody sees there.
_STATUS_MESSAGE_LIMIT = 140


def tool_error_of(result: Any) -> str | None:
    """The error text of a failed tool result, None when *result* reports no failure.

    Tools say it in three shapes: ``{"status": "error", ...}``, ``{"error": ...}`` without a status, and
    ``{"success": False, "error": ...}``. An ``error`` beside another status is about the thing the tool looked at
    (``{"status": "failed", "error": ...}`` of a queried job), and ``success: False`` without an ``error`` is an
    answer: the call did its job and the answer is no.
    """
    if not isinstance(result, dict):
        return None
    status, error, success = result.get("status"), result.get("error"), result.get("success")
    if status == "error":
        return str(error or result.get("message") or "failed")
    if error and (success is False or (status is None and success is not True)):
        return str(error)
    return None


def _error_result_message(result: Any) -> str | None:
    """:func:`tool_error_of` as the status row of a call shows it: one line, and none for a call the user cancelled."""
    if not isinstance(result, dict):
        return None
    # A call the user cancelled has not failed (call_with_status ends it as cancelled). Only this flag says so:
    # {"status": "cancelled"} may as well be the state of the job the tool was asked about.
    if result.get("cancelled") is True:
        return None
    text = tool_error_of(result)
    if text is None:
        return None
    # A tool may put a stack trace into its error; the caller has the whole result.
    return shorten(text, _STATUS_MESSAGE_LIMIT, ellipsis="...")


class ToolServer(ABC):
    """Base class for tool servers -- what every plugin inherits.

    - system_config: Complete system configuration (network, logging, LLM, etc.)
    - server_config: this instance's own entry (enabled, type, agent_config overrides)
    """
    name: str

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        self.name = name
        self.system_config = system_config
        self.server_config = server_config
        # Cache for list_tools() to avoid creating new ToolDef objects on every call
        self._list_tools_cache: List[ToolDef] | None = None
        #: Keys of self_tool_descriptions that name no tool of this server, reported already
        self._unknown_descriptions: set[str] = set()

    async def call(self, tool: str, params: dict[str, Any]) -> Any:
        """Run the method behind *tool*, which takes the params: ``async def search(self, params)`` for ``search``.

        ValueError for a name this server does not declare as a tool.
        """
        result = self._tool_method(tool, await self._declared_tool_names())(params)
        # Awaited by what it is: an object with an async __call__ is a coroutine function to no check.
        if inspect.isawaitable(result):
            result = await result
        return result

    def _tool_method(self, tool: str, declared: list[str]) -> Any:
        """The method that runs *tool*, one of the *declared* tools named with the server's prefix or without it.

        The other public methods are no tools: an agent's allow and block lists name declared tools, so a method
        reached by its own name would run past them. A server that declares no tool at all (a search without its key)
        answers a call itself; one whose schema does not load runs nothing.
        """
        method_name = self._get_method_name(tool)
        known = not declared or tool in declared or f"{self.name}_{tool}" in declared
        if not known or method_name.startswith("_") or not hasattr(self, method_name):
            missing = f" Expected method: {method_name}()" if known else ""
            raise ValueError(f"Tool '{tool}' not found in {self.name}. Available tools: {declared}.{missing}")
        method = getattr(self, method_name)
        if not callable(method):
            raise ValueError(f"Tool '{tool}' exists but is not callable in {self.name}")
        return method

    def _get_method_name(self, tool_name: str) -> str:
        """The name of the method that runs *tool_name*."""
        return tool_name

    async def _declared_tool_names(self) -> list[str]:
        """The names of the tools this server declares, in ``get_tools()`` or in a ``list_tools()`` of its own; [] for
        one that declares none."""
        try:
            names = [tool.name for tool in tool_defs_from_openai(self.get_tools())] if hasattr(self, 'get_tools') else []
            if not names and type(self).list_tools is not ToolServer.list_tools:
                tools = self.list_tools()
                names = [_name_of(tool) for tool in (await tools if inspect.isawaitable(tools) else tools) or []]
        except NotImplementedError:
            return []
        return names

    def _get_available_tool_names(self) -> list[str]:
        """The names ``get_tools()`` declares, [] also where the schema does not load."""
        try:
            return [tool.name for tool in tool_defs_from_openai(self.get_tools())]
        except Exception:
            return []

    async def call_with_status(self, action: str, params: dict[str, Any]):
        """``call`` in a status scope of its own: the tool finds it as ``params["_status"]``, and the run's id as
        ``params["_request_id"]``. The caller names the run as ``request_id`` or ``requestId``."""
        from .status import get_status_bus, status_scope

        status_bus = get_status_bus()
        request_id = params.get("request_id") or params.get("requestId")

        method_name = strip_server_prefix(self.name, action)
        scope_name = f"{self.name}.{method_name}()"

        async with status_scope(status_bus, scope_name, request_id=request_id) as status:
            # A copy: the caller's params stay as they came
            params_with_status = {**params, "_status": status}
            # What a tool asks whether its run was cancelled
            if request_id:
                params_with_status["_request_id"] = request_id

            result = await self.call(action, params_with_status)

            # A tool that returns an error without reporting it would end as "completed". Only when it said nothing
            # itself. In a try: the value is the tool's, its ``get`` or ``__bool__`` may raise, and reporting must
            # not break the call it reports on.
            try:
                if not status.ended:
                    message = _error_result_message(result)
                    if message is not None:
                        error_type = result.get("error_type")
                        await status.error(
                            message,
                            meta={"error_type": error_type} if error_type else None)
                    elif isinstance(result, dict) and result.get("cancelled") is True:
                        await status.end("cancelled")
            except Exception:  # pragma: no cover - reporting must not throw
                logging.getLogger(__name__).debug(
                    "Could not report the error result of %s", action, exc_info=True)

            return result

    async def list_tools(self) -> List[ToolDef]:
        """The tools this server offers, from its ``get_tools()`` (OpenAI function entries); cached.

        NotImplementedError for a server with neither (a plugin of hooks or a web page only).
        """
        if self._list_tools_cache is not None:
            return self._list_tools_cache
        if hasattr(self, 'get_tools'):
            try:
                self._list_tools_cache = tool_defs_from_openai(self._with_own_descriptions(self.get_tools()))
                return self._list_tools_cache
            except NotImplementedError:
                pass
        raise NotImplementedError(
            f"Plugin {self.name} must implement list_tools() or get_tools() to provide tool schemas"
        )

    def _with_own_descriptions(self, tools: List[dict]) -> List[dict]:
        """*tools* (OpenAI function entries) with the instance's ``self_tool_descriptions`` over the schema's texts: an
        agent of type basic_agent says what it is for. A changed entry is a copy, the given ones may be a cache."""
        texts = getattr(self.server_config, 'self_tool_descriptions', None)
        if not isinstance(texts, dict) or not texts:
            return tools
        described, names = [], set()
        for tool in tools:
            function = tool.get('function') if isinstance(tool, dict) else None
            name = function.get('name') if isinstance(function, dict) else None
            names.add(name)
            described.append({**tool, 'function': {**function, 'description': texts[name]}} if name in texts else tool)
        for key in sorted(texts.keys() - names - self._unknown_descriptions):
            self._unknown_descriptions.add(key)
            # A key under another instance's name came with inheritance (gamedev: {type: coder} has coder_execute_task).
            logging.getLogger(__name__).log(
                logging.WARNING if key.startswith(f"{self.name}_") else logging.DEBUG,
                "Tool server '%s': self_tool_descriptions names '%s', which is no tool of it. Its tools: %s",
                self.name, key, sorted(str(name) for name in names))
        return described


class ToolServerRegistry:
    """The built servers by name. Bound to a Runtime it also answers for the declared ones (``describe``,
    ``plugin_types``), so that whoever only looks at a server need not build it."""

    def __init__(self) -> None:
        self._servers: dict[str, ToolServer] = {}
        self._runtime: Any = None

    def bind(self, runtime: Any) -> None:
        """Called by Runtime.__init__ for the registry it owns."""
        self._runtime = runtime

    def register(self, name: str, server: ToolServer) -> None:
        self._servers[name] = server

    def get(self, name: str) -> ToolServer:
        # Deliberately NOT building one that is only declared: a start builds
        # every declared server (one that leaves the lazy ones for later is
        # planned), and `resolve_longest_prefix` probes names that do not exist
        # and relies on the KeyError.
        return self._servers[name]

    def describe(self, name: str) -> Any:
        """The ``ServerView`` of a declared server. None: ask the instance -- the registry is unbound, the name is
        unknown, or the declaration cannot answer for its instance (``Runtime.view``)."""
        if self._runtime is None:
            return None
        return self._runtime.view(name)

    def plugin_types(self) -> list[str]:
        """The plugin types with an enabled instance, sorted; [] when unbound.

        What a prompt asks as ``plugins``: installed and switched on. From the
        declarations, which are made once at start: the system prompt is a
        cached prefix and must read the same in every step of a session.
        """
        if self._runtime is None:
            return []
        return sorted({decl.type for decl in self._runtime.declarations().values()
                       if decl.factory is not None})

    def list(self) -> list[str]:
        """The names of the built servers, bound or not. Not the declared ones: callers ask
        ``if name in registry.list()`` and then ``get(name)``, which knows only the built ones."""
        return list(self._servers.keys())
