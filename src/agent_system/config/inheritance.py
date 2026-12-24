"""Inheritance between entries of the merged configuration: a model entry that ``extends`` another
(llm_system.models, resolved by load_settings before validation) and a server entry whose ``type``
names another server instead of a plugin (plugins.servers, resolved when get_tool_server_config
builds one). Both merge with merging._deep_merge_dict: field-wise deep, lists via +item/!pattern.
"""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

from .fixed_vars import fill_entry, fill_fixed_vars, promote_shadowed
from .merging import _deep_merge_dict, without_nulls
from .models import AgentSystemConfig


class CircularInheritanceError(ValueError):
    """A server's ``type:`` chain that comes back to a server it passed."""


def _resolve_model_inheritance(data: dict) -> None:
    """Resolve ``extends`` on llm_system.models, in place: field-wise deep, lists via +item/!pattern, a null is a
    value. Runs before validation, whose model has no ``extends`` field."""
    llm_system = data.get("llm_system")
    if not isinstance(llm_system, dict):
        return
    models = llm_system.get("models")
    if not isinstance(models, dict) or not models:
        return

    sources = {k: v for k, v in models.items() if isinstance(v, dict)}
    resolved: dict = {}

    def resolve(name: str, chain: tuple) -> dict:
        if name in resolved:
            return resolved[name]
        if name in chain:
            raise ValueError(
                f"llm_system.models: extends cycle {' -> '.join(chain + (name,))}")
        src = sources.get(name)
        if src is None:
            raise ValueError(
                f"llm_system.models: '{chain[-1] if chain else name}' extends "
                f"'{name}', which is not a model entry")
        own = {k: v for k, v in src.items() if k != "extends"}
        parent = src.get("extends")
        out = (_deep_merge_dict(copy.deepcopy(resolve(parent, chain + (name,))),
                                own, name, explicit_none=True)
               if parent else copy.deepcopy(own))
        resolved[name] = out
        return out

    for name in list(sources):
        models[name] = copy.deepcopy(resolve(name, ()))


_plugins_cache: frozenset[str] | None = None
# The resolved entries are not cached: two configs are resolved side by side (a fresh load next to the live one).


def _forget_known_plugin_types() -> None:
    """Read the manifests again at the next question: load_settings starts every load with this."""
    global _plugins_cache
    _plugins_cache = None


def _known_plugin_types() -> frozenset[str]:
    """The plugin type names, for the membership tests below: from the manifests, since discovery would import every
    plugin's module.

    Of the ``plugins`` package only, not of config.plugins.plugin_dirs: where a server of a further root is named
    like its plugin type, a sibling of that type inherits the server's settings, and would lose them otherwise.
    """
    global _plugins_cache
    if _plugins_cache is None:
        from ..plugins.catalog import PluginCatalog
        from ..plugins.discovery import default_plugin_dirs
        _plugins_cache = PluginCatalog(default_plugin_dirs()).types()
    return _plugins_cache


def _resolve_server_inheritance(
    server_name: str,
    config: AgentSystemConfig,
    chain: tuple[str, ...] = (),
    *,
    fixed: Mapping[str, Any] | None = None,
    overlays: Mapping[str, Sequence[dict]] | None = None,
    base: dict | None = None,
) -> tuple[str, dict]:
    """``(plugin type, merged entry)`` of a server whose ``type`` may name another server: *base* (default_config)
    at the root, each parent over it, the server's own entry last. A '+x' or '!x' in an heir acts on the list
    default_config gives, as in a server that names a plugin. An unknown server gives ``(its name, {})``.

    Args:
        chain: the servers passed on the way here
        fixed: fixed_vars filled into every layer before it is merged -- the values the chain ends with
            (get_tool_server_config resolves once without to learn them; config/fixed_vars.py)
        overlays: agent_config overlays per server name, each a layer right over that server's own
            entry, so its heirs inherit it; ``key: null`` removes the inherited key

    Raises CircularInheritanceError where the chain comes back to a server it passed.
    """
    if server_name in chain:
        raise CircularInheritanceError(f"Circular inheritance detected: {' -> '.join((*chain, server_name))}")
    server_config = config.plugins.servers.get(server_name)
    if server_config is None:
        return server_name, {}

    # Only what the entry sets: a model default would override the parent's value.
    entry = fill_entry(server_config.model_dump(exclude_unset=True), fixed)
    typ = entry.get("type", "basic_agent")
    # A type that is a plugin -- also one naming the server itself (content_store: {type: content_store}) -- ends
    # the chain; so does one that is neither a plugin nor a server (bootstrap fails on it later).
    if typ == server_name or typ in _known_plugin_types() or typ not in config.plugins.servers:
        parent = base or {}
    else:
        typ, parent = _resolve_server_inheritance(typ, config, (*chain, server_name), fixed=fixed, overlays=overlays,
                                                  base=base)
        if isinstance(entry.get("agent_config"), dict):
            inherited = (parent.get("agent_config") or {}).get("fixed_vars")
            entry["agent_config"] = promote_shadowed(inherited, entry["agent_config"])
    entry = {**_deep_merge_dict(parent, entry, server_name), "type": typ}
    return typ, _overlaid(server_name, entry, fixed, overlays)


def _overlaid(name: str, entry: dict, fixed: Mapping[str, Any] | None,
              overlays: Mapping[str, Sequence[dict]] | None) -> dict:
    """*entry* with the overlays for *name* merged over its agent_config one by one, filled like an entry: a '+x' adds
    to the list the agent resolves to, a null removes what it sets."""
    for overlay in (overlays or {}).get(name) or ():
        agent_config = entry.get("agent_config") or {}
        overlay = fill_fixed_vars(promote_shadowed(agent_config.get("fixed_vars"), overlay), fixed or {})
        kept, rest = without_nulls(agent_config, overlay)
        entry = {**entry, "agent_config": _deep_merge_dict(kept, rest, f"{name}.agent_config")}
    return entry
