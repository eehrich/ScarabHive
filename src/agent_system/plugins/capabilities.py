"""What a plugin may do beyond answering tool calls: run something at its start and stop, and offer tools it does not own.

- ``start_plugin()`` / ``stop_plugin()``: optional coroutines on the plugin object, for connections and tasks.
- a provider: a plugin that announces a capability, such as ``EXTERNAL_TOOLS``. The core finds it here without knowing
  the plugin by name.
- tool-catalog listeners: a plugin tells whoever keeps a list of tools that its own have changed.

All of it is per process, as the plugin registry is.
"""
from __future__ import annotations

import asyncio
import inspect
import logging
from typing import Any, Callable, Dict, List, Optional, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

#: The capability of a plugin that offers somebody else's tools, as an MCP client does with a foreign server's.
EXTERNAL_TOOLS = "external_tools"


@runtime_checkable
class PluginLifecycle(Protocol):
    """Optional coroutines a plugin may define. Both are awaited if present."""

    async def start_plugin(self) -> None: ...

    async def stop_plugin(self) -> None: ...


@runtime_checkable
class ExternalToolProvider(Protocol):
    """A plugin that federates tools from somewhere outside this process."""

    async def list_external_tools(self, *, force_refresh: bool = False) -> Dict[str, List[Dict[str, Any]]]:
        """Return ``{server_name: [{name, description, input_schema, blocked}]}`` -- the tools
        the model may be offered; a provider leaves the ones it blocks out."""
        ...

    async def call_external_tool(self, server: str, tool: str, arguments: Dict[str, Any]) -> Any:
        """Call *tool* on *server* and return its result."""
        ...


_providers: Dict[str, Any] = {}
_invalidation_callbacks: List[Callable[[], Any]] = []


# --------------------------------------------------------------------- providers

def register_provider(capability: str, provider: Any) -> None:
    """Announce that *provider* supplies *capability*. The last one wins, with a warning."""
    previous = _providers.get(capability)
    if previous is not None and previous is not provider:
        logger.warning(
            "Capability '%s' was provided by %s and is now taken over by %s",
            capability, type(previous).__name__, type(provider).__name__,
        )
    _providers[capability] = provider


def unregister_provider(capability: str, provider: Any = None) -> None:
    """Withdraw a provider. A stale withdrawal is ignored, not an error."""
    current = _providers.get(capability)
    if current is None:
        return
    if provider is not None and current is not provider:
        return
    del _providers[capability]


def get_provider(capability: str) -> Optional[Any]:
    """The provider for *capability*, or None if nobody offers it."""
    return _providers.get(capability)


# ------------------------------------------------------------------ invalidation

def on_tool_catalog_changed(callback: Callable[[], Any]) -> None:
    """Have *callback*, sync or async, called whenever a plugin says that the available tools changed
    (:func:`notify_tool_catalog_changed`)."""
    if callback not in _invalidation_callbacks:
        _invalidation_callbacks.append(callback)


def remove_tool_catalog_listener(callback: Callable[[], Any]) -> None:
    """Undo :func:`on_tool_catalog_changed`; unknown callbacks are ignored."""
    try:
        _invalidation_callbacks.remove(callback)
    except ValueError:
        pass


#: The callbacks at work: the event loop keeps only weak references, a task could be collected before it ran.
_pending_invalidations: set = set()


def notify_tool_catalog_changed() -> None:
    """Tell every listener that the tool catalog changed, from sync or async code; one that fails is logged.

    An async callback is only scheduled on the running loop (without a loop it runs to its end here): who needs it to
    have happened awaits :func:`anotify_tool_catalog_changed`.
    """
    for callback in list(_invalidation_callbacks):
        try:
            result = callback()
            if inspect.isawaitable(result):
                try:
                    task = asyncio.get_running_loop().create_task(_await_quietly(result))
                    _pending_invalidations.add(task)
                    task.add_done_callback(_pending_invalidations.discard)
                except RuntimeError:
                    asyncio.run(_await_quietly(result))
        except Exception as e:
            logger.debug("Tool-catalog invalidation callback failed: %s", e)


async def anotify_tool_catalog_changed() -> None:
    """:func:`notify_tool_catalog_changed`, returning once every listener is through."""
    for callback in list(_invalidation_callbacks):
        try:
            result = callback()
            if inspect.isawaitable(result):
                await _await_quietly(result)
        except Exception as e:
            logger.debug("Tool-catalog invalidation callback failed: %s", e)


async def _await_quietly(awaitable: Any) -> None:
    try:
        await awaitable
    except Exception as e:
        logger.debug("Async tool-catalog invalidation failed: %s", e)


# ----------------------------------------------------------------------- runtime

async def start_plugin(plugin: Any) -> None:
    """Await ``plugin.start_plugin()`` if it has one. Never raises: the others work without a plugin that fails."""
    hook = getattr(plugin, "start_plugin", None)
    if hook is None:
        return
    try:
        await hook()
    except Exception as e:
        logger.error("Plugin '%s' failed to start: %s", getattr(plugin, "name", plugin), e, exc_info=True)


async def stop_plugin(plugin: Any) -> None:
    """Await ``plugin.stop_plugin()`` if it has one. Never raises."""
    hook = getattr(plugin, "stop_plugin", None)
    if hook is None:
        return
    try:
        await hook()
    except Exception as e:
        logger.warning("Plugin '%s' failed to stop cleanly: %s", getattr(plugin, "name", plugin), e)


def reset() -> None:
    """Drop all providers and callbacks (used by tests)."""
    _providers.clear()
    _invalidation_callbacks.clear()
