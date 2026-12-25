"""The tools of a server from its plugin's ``schema.yaml``: shared by SchemaBasedToolServer and SchemaBasedAgent.

Hooks and web pages that read a schema too are ``hooks.schema_based`` and ``plugins.web_base``.
"""
from __future__ import annotations

import logging
from typing import Any

from agent_system.core.schema_base_mixin import SchemaBaseMixin

from .base import strip_server_prefix

logger = logging.getLogger(__name__)


def server_declaration(server: Any, name: str) -> Any:
    """A tool server's schema declaration *name* (bound_only_parameters, status_query_tools, untrusted_output_tools),
    also through a plugin that registers a wrapper around its tool server (``tool_server``) and passes on only
    get_tools; None for a server that declares nothing."""
    for candidate in (server, getattr(server, "tool_server", None)):
        value = getattr(candidate, name, None) if candidate is not None else None
        if value is not None:
            return value
    return None


class SchemaBasedToolMixin(SchemaBaseMixin):
    """Gives a ToolServer its tools from ``schema.yaml`` and the names of the methods that run them.

    Named before ToolServer in the bases, or its ``_get_method_name`` is not the one that counts::

        class MyServer(SchemaBasedToolMixin, ToolServer):
            def __init__(self, ...):
                super().__init__(...)
                self._init_schema_mixin()

    A subclass may override ``get_template_vars`` (what the schema template sees) and ``_get_method_name``.
    """

    name: str  # from ToolServer

    def _init_schema_mixin(self) -> None:
        """Set the caches up; to be called in ``__init__``."""
        self._init_schema_base()
        self._tools_cache: list[dict[str, Any]] | None = None

    def get_tools(self) -> list[dict[str, Any]]:
        """The ``tools:`` of the plugin's schema.yaml, in OpenAI function format; cached.

        RuntimeError when the schema is missing or broken, has no ``tools`` list, or an entry has no name.
        """
        if self._tools_cache is not None:
            return self._tools_cache

        schema_data = self._load_schema()

        if 'tools' not in schema_data:
            raise RuntimeError(
                f"{self.name} plugin schema must contain 'tools' array. "
                f"Found keys: {list(schema_data.keys())}"
            )

        tools = schema_data['tools']
        if not isinstance(tools, list):
            raise RuntimeError(
                f"{self.name} plugin schema 'tools' must be a list"
            )

        # `status_query: true` beside `type: function`: the tool is asked the same way again and again by design (a
        # run's state); the loop detection counts a repeat only with the same answer (loop_detection.py).
        # `status_query: {ignore: [running_s]}` names the top-level keys of its answer that change on every call
        # whether or not anything moved (a clock) -- left out, a poll of a run that stands still repeats.
        # Taken off the entry here: the entry goes to the provider as it is, and an unknown key there can be
        # refused. Copies: the loaded schema itself stays as it was read.
        # `untrusted_output: true`: the tool's result is content from outside (a web page, a file, command
        # output) -- the model's copy says so (servers/agent/components/data_notice.py).
        status_query: dict[str, frozenset[str]] = {}
        untrusted: set[str] = set()
        for position, tool in enumerate(tools, 1):
            function = tool.get("function") if isinstance(tool, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if not name:
                raise RuntimeError(f"{self.name} plugin schema: tool {position} has no function.name")
            declared = tool.get("status_query")
            if declared:
                ignore = declared.get("ignore") if isinstance(declared, dict) else None
                status_query[name] = frozenset(str(key) for key in (ignore if isinstance(ignore, list) else ()))
            if tool.get("untrusted_output") is True:
                untrusted.add(name)
        self._status_query_tools = status_query
        self._untrusted_output_tools = frozenset(untrusted)
        self._tools_cache = self._with_own_descriptions(
            [{k: v for k, v in tool.items() if k not in ("status_query", "untrusted_output")} for tool in tools])
        return self._tools_cache

    @property
    def bound_only_parameters(self) -> frozenset[str]:
        """Parameters every tool of this server takes only from a run's tool bindings (``bound_only:`` at the top of
        schema.yaml, each with its schema for the reader): no tool schema shows them, so the model never sets one, and
        a bound value reaches the tool under ``params["_bound"]`` -- a key nothing but the framework can put into a
        call (tool_call_contract.drop_runtime_params). A run without such a binding calls the tool as before."""
        declared = self._load_schema().get("bound_only")
        return frozenset(str(key) for key in declared) if isinstance(declared, dict) else frozenset()

    @property
    def status_query_tools(self) -> dict[str, frozenset[str]]:
        """The tools of this server that declared ``status_query`` (get_tools), each with the answer keys its
        comparison leaves out."""
        self.get_tools()
        return getattr(self, "_status_query_tools", {})

    @property
    def untrusted_output_tools(self) -> frozenset[str]:
        """The tools of this server that declared ``untrusted_output: true`` (get_tools): their result is content
        from outside, and the model reads it as data (data_notice.py)."""
        self.get_tools()
        return getattr(self, "_untrusted_output_tools", frozenset())

    def clear_schema_cache(self) -> None:
        """Read the schema again at the next access."""
        super().clear_schema_cache()
        self._tools_cache = None
        logger.debug(f"Cleared tools cache for {self.name}")

    def _get_method_name(self, tool_name: str) -> str:
        """The method that runs *tool_name* on a server called ``files``: ``files_read`` -> ``read``, ``read`` ->
        ``read``, and ``files``, the one tool of a server named like it, -> ``execute``."""
        if tool_name == self.name:
            return "execute"
        return strip_server_prefix(self.name, tool_name)
