"""Registering the hooks a plugin declares in its schema with the HookRegistry.

Two entry points walk all plugins: ToolServerIntegration (the HTTP agent
server) and :func:`register_bootstrapped_plugin_hooks` (processes that only
bootstrap the servers). Both go through :func:`register_all_plugin_hooks`.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Set

from ..config.models import strip_empty_yaml_keys
from .config import HooksConfig, load_hooks_config
from .plugin_hook import HookType, PluginHook
from .registry import get_hook_registry

logger = logging.getLogger(__name__)


def _checked_entry(
    plugin_name: str, plugin_instance: Any, entry: Any, declared: Set[tuple[str, HookType]],
) -> Optional[tuple[str, HookType, Dict[str, Any]]]:
    """A hook entry of a plugin's schema as (name, type, the keys it sets), or None for one that cannot be
    registered; the log says why. ``declared`` collects what the plugin's entries before it declared.
    """
    if not isinstance(entry, dict):
        logger.warning(f"Plugin '{plugin_name}' has a hook entry that is no mapping, skipping: {entry!r}")
        return None
    entry = strip_empty_yaml_keys(entry)
    name, type_name = entry.get('name'), entry.get('type')
    if not name:
        logger.warning(f"Plugin '{plugin_name}' has hook with missing 'name', skipping")
        return None
    if not type_name:
        logger.warning(f"Plugin '{plugin_name}' hook '{name}' missing 'type', skipping")
        return None
    hook_type = HookType.__members__.get(type_name.upper())
    if hook_type is None:
        logger.warning(
            f"Plugin '{plugin_name}' hook '{name}' has invalid type '{type_name}'. "
            f"Valid types: {[t.name.lower() for t in HookType]}"
        )
        return None
    if not hasattr(plugin_instance, f"on_{hook_type.value}"):
        logger.warning(f"Plugin '{plugin_name}' hook '{name}': the plugin has no method "
                       f"'on_{hook_type.value}', skipping")
        return None
    if (name, hook_type) in declared:
        logger.warning(f"Plugin '{plugin_name}' declares the {hook_type.value} hook '{name}' twice; "
                       "the first entry counts")
        return None
    declared.add((name, hook_type))

    on_error = entry.get('on_error')
    if on_error is not None and (on_error != "block" or hook_type != HookType.PRE_TOOL_CALL):
        # Read as the default it would silently let calls through a policy hook
        logger.warning(
            f"Plugin '{plugin_name}' hook '{name}' has on_error {on_error!r}: only "
            f"'block' on a pre_tool_call hook has an effect -- a failing hook lets the call run"
        )
    return name, hook_type, entry


def _effective_settings(
    plugin_name: str, hook_name: str, entry: Dict[str, Any], hooks_config: HooksConfig,
    instance_hook_config: Optional[Dict[str, Any]],
) -> tuple[bool, float, Dict[str, List[str]]]:
    """What applies to a hook, as (enabled, timeout, order). Each of these wins over the one before it, key by key:
    its schema entry, the instance's off switch, the operator's override for the whole plugin, the one for the hook.

    An instance's ``enabled: true`` does not lift a schema's ``enabled: false``: only the operator turns a hook on.
    """
    settings = {'enabled': True, 'timeout': hooks_config.default_timeout, 'order': {}, **entry}
    if isinstance(instance_hook_config, dict) and instance_hook_config.get('enabled') is False:
        settings['enabled'] = False
    settings.update(hooks_config.overrides.get(plugin_name, {}))
    settings.update(hooks_config.overrides.get(f"{plugin_name}.{hook_name}", {}))

    order: Dict[str, List[str]] = {}
    for clause in ('before', 'after'):
        order[clause] = settings['order'].get(clause, [])
        if not isinstance(order[clause], list):
            logger.warning(f"Hook '{hook_name}' has invalid '{clause}' specification (must be list)")
            order[clause] = []
    return hooks_config.enabled and settings['enabled'], settings['timeout'], order


async def register_plugin_hooks(
    plugin_name: str,
    plugin_instance: Any,
    metadata: Dict[str, Any] | None = None,
    registry: Any | None = None,
    hooks_config: HooksConfig | None = None,
    instance_hook_config: Dict[str, Any] | None = None,
) -> List[str]:
    """Register the hooks a plugin declares in its schema.

    An entry that cannot be registered is logged and skipped; the others still register.

    Args:
        plugin_name: The instance's name; its hooks are registered as ``<plugin_name>.<hook>``
        plugin_instance: Has the hook methods: a PluginHook, or any object with the ones its hooks' types need
        metadata: The schema (default: the instance's ``_plugin_metadata``)
        registry: Default: the global one
        hooks_config: ``load_hooks_config(settings)`` (default: no overrides)
        instance_hook_config: The ``hook_config`` of the instance's server config; ``enabled: false`` turns all its
            hooks off, any other value changes nothing

    Returns:
        The full names of the registered hooks, those included that were registered before

    Raises:
        TypeError: The plugin declares hooks and has none of the hook methods
    """
    if metadata is None:
        metadata = getattr(plugin_instance, '_plugin_metadata', None)
    entries = (metadata or {}).get('hooks')
    if not entries:
        logger.debug(f"Plugin '{plugin_name}' declares no hooks")
        return []
    if not isinstance(plugin_instance, PluginHook) and not any(
            hasattr(plugin_instance, f"on_{hook_type.value}") for hook_type in HookType):
        raise TypeError(
            f"Plugin '{plugin_name}' declares hooks but does not implement PluginHook interface "
            "and has none of its methods (on_pre_llm_call, ...). "
            "The plugin class must either inherit from PluginHook or implement async hook methods."
        )
    if registry is None:
        registry = get_hook_registry()
    if hooks_config is None:
        hooks_config = HooksConfig()

    registered: List[str] = []
    declared: Set[tuple[str, HookType]] = set()
    for entry in entries:
        try:
            checked = _checked_entry(plugin_name, plugin_instance, entry, declared)
            if checked is None:
                continue
            hook_name, hook_type, entry = checked
            full_name = f"{plugin_name}.{hook_name}"
            # Registered already when both entry points run in one process, or one of them a second time
            if full_name not in registry.list_hooks(hook_type)[hook_type.value]:
                enabled, timeout, order = _effective_settings(
                    plugin_name, hook_name, entry, hooks_config, instance_hook_config)
                await registry.register_hook(
                    hook_type=hook_type,
                    hook_name=full_name,
                    hook=plugin_instance,
                    order_spec=order,
                    enabled=enabled,
                    timeout=timeout,
                    description=entry.get('description', ''),
                    category=entry.get('category'),
                    plugin=plugin_name,
                    source="plugin_discovery",
                    on_error=entry.get('on_error'),
                )
            registered.append(full_name)
        except Exception as e:
            logger.error(f"Failed to register a hook of plugin '{plugin_name}' ({entry!r}): {e}", exc_info=True)
    return registered


# Logged once each: both entry points may run in one process, and each checks the overrides
_REPORTED_OVERRIDE_WARNINGS: Set[str] = set()


def warn_unknown_hook_overrides(settings: Any, registry: Any = None) -> List[str]:
    """Log every ``hooks.overrides`` key that matches no registered hook, once per process; returns all messages.

    Overrides are looked up by exact name, so a typo, a short name or the name of a renamed instance does nothing and
    says nothing. A global key may name a hook (``<instance>.<hook>``) or an instance with hooks (``<instance>``, for
    all of them), an agent's key only a hook. Call it after all hooks are registered.
    """
    from ..config.settings import get_tool_server_config

    if registry is None:
        registry = get_hook_registry()
    hook_names = {name for names in registry.list_hooks().values() for name in names}
    instances_with_hooks = {name.rsplit(".", 1)[0] for name in hook_names}
    warnings: List[str] = []

    global_overrides = getattr(getattr(settings, "hooks", None), "overrides", None) or {}
    for key in global_overrides:
        if key not in hook_names and key not in instances_with_hooks:
            warnings.append(
                f"hooks.overrides key '{key}' matches no registered hook or hook-owning "
                "instance -- it has no effect (misspelled, renamed instance, or its server "
                "is not enabled?)"
            )

    unknown_agent_keys: Dict[str, List[str]] = {}
    servers = getattr(getattr(settings, "plugins", None), "servers", None) or {}
    for server_name, server_cfg in servers.items():
        if not getattr(server_cfg, "enabled", False):
            continue
        try:
            agent_config = getattr(get_tool_server_config(server_name, settings), "agent_config", None)
        except Exception:
            logger.debug("No merged config for '%s'", server_name, exc_info=True)
            continue
        agent_hooks = getattr(agent_config, "hooks", None)
        for key in (getattr(agent_hooks, "overrides", None) or {}):
            # The hook of a server that is configured and off is missing, not misspelled
            owner = servers.get(key.rsplit(".", 1)[0])
            if key not in hook_names and (owner is None or getattr(owner, "enabled", False)):
                unknown_agent_keys.setdefault(key, []).append(server_name)
    for key, agents in sorted(unknown_agent_keys.items()):
        warnings.append(
            f"agent_config.hooks.overrides key '{key}' (agents: {', '.join(sorted(agents))}) "
            "matches no registered hook -- it has no effect. Use the full "
            "'<instance>.<hook>' name of an enabled server."
        )

    for message in warnings:
        if message not in _REPORTED_OVERRIDE_WARNINGS:
            _REPORTED_OVERRIDE_WARNINGS.add(message)
            logger.warning(message)
    return warnings


async def register_all_plugin_hooks(plugin_registry: Any, settings: Any | None = None) -> List[str]:
    """Register the hooks of every plugin in *plugin_registry* (a PluginToolRegistry); returns their full names.

    ``settings`` (the loaded AgentSystemConfig) supplies the global overrides and each instance's ``hook_config``, from
    its merged server config, the form its agents get too. Without settings, or for an instance they do not know, the
    hook_config the instance was built with applies.

    A plugin whose hooks fail to register is logged and skipped; the others still register.
    """
    from ..config.settings import get_tool_server_config

    hooks_config = load_hooks_config(settings)
    all_registered: List[str] = []

    for server_name in plugin_registry.list_servers():
        server = plugin_registry.get_server(server_name)
        if not server or not getattr(server, 'plugin_schema', None):
            continue
        plugin_schema = server.plugin_schema
        if 'hooks' not in plugin_schema:
            continue

        # The plugin itself, out of its PluginToolAdapter; one with tools and hooks has them on its hooks_plugin
        plugin_instance = server.plugin_server if hasattr(server, 'plugin_server') else server
        if hasattr(plugin_instance, 'hooks_plugin'):
            plugin_instance = plugin_instance.hooks_plugin

        # A server whose merged config does not validate must not stop the start
        try:
            server_cfg = get_tool_server_config(server_name, settings) if settings else None
        except Exception:
            logger.debug("No merged config for '%s'", server_name, exc_info=True)
            server_cfg = None
        instance_hook_config = (getattr(server_cfg, 'hook_config', None) if server_cfg
                                else getattr(server, 'instance_hook_config', None))

        try:
            registered = await register_plugin_hooks(
                plugin_name=server_name,
                plugin_instance=plugin_instance,
                metadata=plugin_schema,
                hooks_config=hooks_config,
                instance_hook_config=instance_hook_config,
            )
        except Exception as e:
            logger.error(f"Failed to register hooks for plugin '{server_name}': {e}", exc_info=True)
            continue
        if registered:
            logger.debug(f"Registered {len(registered)} hook(s) for plugin '{server_name}': {registered}")
        all_registered.extend(registered)

    if settings is not None:
        warn_unknown_hook_overrides(settings)
    return all_registered


async def register_bootstrapped_plugin_hooks(settings: Any | None = None) -> List[str]:
    """Register the hooks of all plugins in the global plugin registry; returns their full names.

    For processes that only call ``bootstrap_servers`` (a plugin's own command, say): without this no hook runs there,
    and a listener like the message debugger misses every LLM call they make. Call it after ``bootstrap_servers``. A
    hook that is registered already stays as it is.

    ``settings`` as for :func:`register_all_plugin_hooks`; no config file is read here.
    """
    from ..plugins.tool_adapter import plugin_tool_registry

    all_registered = await register_all_plugin_hooks(plugin_tool_registry, settings)
    if all_registered:
        logger.info(
            "register_bootstrapped_plugin_hooks: wired %d plugin hooks", len(all_registered)
        )
    return all_registered
