"""A freshly loaded config handed to the servers that run, without a restart: POST /admin/reload-config, `agent-cli
reload` and the Setup panel (api/admin_endpoints.reload_app_config).

A server takes part by a ``reload_config(new_server_config) -> dict`` of what changed -- an agent takes over its whole
``agent_config`` and the models it runs on. A new server, another type and what a process reads only at its start wait
for a restart, and the report names them.
"""
from __future__ import annotations

import inspect
import logging
import os
from typing import Any, Dict, Optional

from pydantic import BaseModel

logger = logging.getLogger(__name__)

#: What a process reads once, at its start: section -> the keys of it that count from the reload on all the same.
#: ``auth`` is api/admin_endpoints' own.
_START_ONLY: Dict[str, tuple] = {
    "default_agent": (), "external_servers": (), "hooks": (), "logging": (), "network": ("ssl_verify",),
    "paths": ("secrets_file",), "processes": (), "session_archive": (), "status": ("llm_heartbeat_interval",),
}


#: Where a hybrid plugin (tools, hooks and web UI in one class) keeps its tool server, which has the ``reload_config``.
_INNER_SERVER_ATTRS = ("server", "tool_server")


def _reload_target(plugin: Any):
    """The bound ``reload_config`` of the plugin or of its inner tool server; None if there is none."""
    fn = getattr(plugin, "reload_config", None)
    if callable(fn):
        return fn
    for attr in _INNER_SERVER_ATTRS:
        inner = getattr(plugin, attr, None)
        if inner is None:
            continue
        fn = getattr(inner, "reload_config", None)
        if callable(fn):
            return fn
    return None


def _takes_system_config(fn: Any) -> bool:
    """Whether a ``reload_config`` takes the fresh system config too (the agent, stategraph): the others keep
    their one-argument contract."""
    try:
        return "system_config" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def keep_start_only(fresh: Any, running: Any) -> list[str]:
    """Put into *fresh* what a process reads once, as *running* has it: what the config says stays what the process
    does, and the next reload still finds the difference. Returns the keys that differ on disk."""
    if os.getenv("AGENT_LOG_LEVEL"):  # wins over the file at a start too
        fresh.logging.level = running.logging.level
    differing: list[str] = []
    for name, live in _START_ONLY.items():
        before, now = getattr(running, name), getattr(fresh, name)
        if isinstance(before, BaseModel) and isinstance(now, BaseModel):
            differing += [f"{name}.{key}" for key in type(now).model_fields
                          if key not in live and getattr(before, key) != getattr(now, key)]
            before = before.model_copy(update={key: getattr(now, key) for key in live})
        elif before != now:
            differing.append(name)
        setattr(fresh, name, before)
    if fresh.plugins and running.plugins and fresh.plugins.plugin_dirs != running.plugins.plugin_dirs:
        differing.append("plugins.plugin_dirs")
        fresh.plugins.plugin_dirs = running.plugins.plugin_dirs
    return differing


def resolve_live_servers(fresh_config: Any) -> Dict[str, Any]:
    """The merged config of every running server from *fresh_config*: None where it has none, the exception where it
    does not resolve. Touches no running server, so it may run in a thread."""
    from agent_system.config.settings import get_tool_server_config
    from agent_system.plugins.tool_adapter import plugin_tool_registry
    from agent_system.runtime import Runtime

    # The servers a plugin offered at the start (a stategraph machine's agent: block) are in no file: the fresh
    # config keeps them, else they would read as gone -- and app.state.config would lose them.
    if Runtime.last_started is not None:
        Runtime.last_started.carry_offered(fresh_config)
    resolved: Dict[str, Any] = {}
    for name in plugin_tool_registry.list_servers():
        # The MERGED config, as bootstrap built the live instance from it: the raw plugins.servers entry holds
        # unresolved base values, and a reload with it would reset what the entry inherits.
        try:
            resolved[name] = get_tool_server_config(name, fresh_config)
        except Exception as e:  # a broken entry must not abort the others
            logger.exception("could not resolve config for server '%s'", name)
            resolved[name] = e
    return resolved


def servers_waiting_for_a_start(fresh_config: Any, resolved: Dict[str, Any]) -> list[str]:
    """The servers *fresh_config* changes in a way no reload applies: new ones, ones switched off, another type, and
    any change of one that takes no reload. Those that are gone from the config are reload_plugin_configs'
    ``not_in_config``."""
    from agent_system.config.settings import get_tool_server_config
    from agent_system.plugins.tool_adapter import plugin_tool_registry
    from agent_system.runtime import Runtime

    runtime = Runtime.last_started
    if runtime is None or runtime.config.plugins is None or fresh_config.plugins is None:
        return []
    started, waiting = runtime.config.plugins.servers, {}
    for name, entry in fresh_config.plugins.servers.items():
        decl = runtime.describe(name)
        if decl is None:
            if entry.enabled and not (name in started and started[name].enabled):  # else: the start tried it, and said why
                waiting[name] = "new"
            continue
        now = resolved.get(name)
        if not entry.enabled:
            waiting[name] = "switched off"
        elif not isinstance(now, BaseModel):
            continue
        elif now.type != decl.type:
            waiting[name] = f"now of type {now.type}"
        elif _reload_target(getattr(plugin_tool_registry.get_server(name), "plugin_server", None)) is None:
            # agent_config: every server inherits the default agent's, whether it is an agent or not
            before = get_tool_server_config(name, runtime.config).model_dump(exclude={"agent_config"})
            if before != now.model_dump(exclude={"agent_config"}):
                waiting[name] = "changed"
    return [f"server {name}: {what}" for name, what in sorted(waiting.items())]


def reload_plugin_configs(fresh_config: Any, resolved: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Refresh live plugin instances from ``fresh_config``; ``resolved`` is what resolve_live_servers made of it, where
    the caller has it already.

    Returns:
        A per-category report:
        - ``refreshed``: [{"server": name, "changes": {field: {old, new}}}]
        - ``unchanged``: [name]  (supports reload, but nothing changed)
        - ``unsupported``: [name]  (no ``reload_config`` — needs a restart to change)
        - ``errors``: [{"server": name, "error": str}]
        - ``not_in_config``: [name]  (live but absent from the fresh config)
    """
    if resolved is None:
        resolved = resolve_live_servers(fresh_config)
    from agent_system.runtime import Runtime
    runtime = Runtime.last_started
    # A client that did not build is tried again: a key added at runtime changes no spec.
    from agent_system.llm.factory import config_reloaded
    config_reloaded()
    # The attachment gate answers from the models of the fresh config: a model
    # added, or given image_input, counts without a restart.
    from agent_system.llm.capabilities import init_capabilities_registry
    init_capabilities_registry(config=fresh_config)
    # A skill added, changed or taken away counts for the prompts, the chat and the skills tool alike: one registry.
    from agent_system.skills.registry import configured_skill_registry
    configured_skill_registry(fresh_config, rescan=True)

    # The process-wide registry that holds the LIVE plugin instances. Its
    # adapters expose the underlying plugin as ``.plugin_server``.
    from agent_system.plugins.tool_adapter import plugin_tool_registry
    from agent_system.servers.agent.server import Agent

    report: Dict[str, Any] = {
        "refreshed": [],
        "unchanged": [],
        "unsupported": [],
        "errors": [],
        "not_in_config": [],
    }

    for name, new_cfg in resolved.items():
        adapter = plugin_tool_registry.get_server(name)
        plugin = getattr(adapter, "plugin_server", None)

        if isinstance(new_cfg, Exception):
            report["errors"].append(
                {"server": name, "error": f"config resolution failed: {new_cfg}"})
            continue
        if new_cfg is None:
            report["not_in_config"].append(name)
            continue

        reload_fn = _reload_target(plugin)
        if reload_fn is None:
            report["unsupported"].append(name)
            continue

        try:
            if _takes_system_config(reload_fn):
                changed = reload_fn(new_cfg, system_config=fresh_config) or {}
            else:
                changed = reload_fn(new_cfg) or {}
            # The adapter keeps the tools it listed once (the admin tool list reads them); the server may now
            # list others -- a SAM's allowed agents, an agent's description.
            if getattr(adapter, "_tools_cache", None) is not None:
                adapter._tools_cache = None
            # Description, visibility and metadata of an agent are applied by its declaration (Runtime.apply_to).
            # Only what the reload took over goes into it: the agent editor reads the running side from the
            # declaration, and a changed type or plugin setting must still read as "needs a restart".
            decl = runtime.describe(name) if runtime is not None else None
            if decl is not None and isinstance(plugin, Agent) and getattr(new_cfg, "agent_config", None) is not None:
                decl.server_config = decl.server_config.model_copy(update={
                    "agent_config": new_cfg.agent_config,
                    **{key: getattr(new_cfg, key) for key in Agent.RELOADED_ENTRY_KEYS}})
                decl.apply_to(plugin, runtime.registry)
            if changed:
                report["refreshed"].append({"server": name, "changes": changed})
            else:
                report["unchanged"].append(name)
        except Exception as e:  # one bad reload must not abort the others
            logger.exception("reload_config failed for server '%s'", name)
            report["errors"].append({"server": name, "error": str(e)})

    logger.info(
        "config reload: %d refreshed, %d unchanged, %d unsupported, %d errors",
        len(report["refreshed"]), len(report["unchanged"]),
        len(report["unsupported"]), len(report["errors"]),
    )
    return report
