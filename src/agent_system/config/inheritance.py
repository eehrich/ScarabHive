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
    """Resolve ``extends`` on llm_system.models, in place.

    A model entry inherits from another model entry — variants (``-unlimited``,
    ``-nostream``) from theirs, family members from the one that carries the
    shared knobs. Same idea as the agent ``type:`` chains, and the same merge:
    field-wise deep, lists via +item/!pattern.

    Runs before validation: LLMModelConfig has no ``extends`` field, and with
    extra="forbid" an unresolved one is a loud error instead of a silent
    fallback to the defaults.
    """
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


# Cache for plugin discovery (avoid repeated calls)
_plugins_cache: frozenset[str] | None = None
# No cache for the resolved inheritance: it was keyed by server name alone, so a second config object (a fresh load
# from disk next to the live one) got the first one's result. Resolving all 215 servers takes 8 ms without it
# (measured 2026-09-16), the same as with it.


def _forget_known_plugin_types() -> None:
    """Read the manifests again at the next question: load_settings starts every load with this."""
    global _plugins_cache
    _plugins_cache = None


def _known_plugin_types() -> frozenset[str]:
    """The plugin type names, for the membership tests below.

    Read from the manifests, not by discovering: this used to import every
    plugin module in the process just to answer "is this type a plugin?"
    (measured 2026-09-04 in a fresh process: 0.85 s, 187 plugin modules in
    sys.modules). The catalog looks in the same directory discovery would use
    without arguments -- ONE directory, the importable ``plugins`` package,
    not the three in config.plugins.plugin_dirs. Widening that here is not a
    free cleanup: a server whose type is a plugin of a further root inherits its
    ``write_key`` from the sibling server because that type is NOT in
    this set, and would lose it (measured over all 219 servers: that one).
    """
    global _plugins_cache
    if _plugins_cache is None:
        from ..plugins.catalog import PluginCatalog
        from ..plugins.discovery import default_plugin_dirs
        _plugins_cache = PluginCatalog(default_plugin_dirs()).types()
    return _plugins_cache


def _resolve_server_inheritance(
    server_name: str,
    config: "AgentSystemConfig",
    visited: set[str] | None = None,
    *,
    fixed: Mapping[str, Any] | None = None,
    overlays: Mapping[str, Sequence[dict]] | None = None,
    base: dict | None = None,
) -> tuple[str, dict]:
    """Resolve server config inheritance chain.
    
    If a server's type refers to another server (not a plugin), this function
    resolves the inheritance chain and merges configurations.
    
    Args:
        server_name: Name of the server to resolve
        config: AgentSystemConfig instance
        visited: Set of already visited servers (for cycle detection)
        fixed: fixed_vars filled into every layer before it is merged -- the values the chain ends with
            (get_tool_server_config resolves once without to learn them; config/fixed_vars.py)
        overlays: agent_config overlays per server name, each a layer right over that server's own
            entry, so its heirs inherit it; ``key: null`` removes the inherited key
        base: default_config, which an overlay acts on too (see _overlaid)
        
    Returns:
        Tuple of (final_plugin_type, merged_config_dict)
        
    Raises:
        ValueError: If circular inheritance detected
    """

    if visited is None:
        visited = set()

    if server_name in visited:
        raise CircularInheritanceError(f"Circular inheritance detected: {' -> '.join(visited)} -> {server_name}")

    visited.add(server_name)

    # Get server config
    server_config = config.plugins.servers.get(server_name)
    if server_config is None:
        return (server_name, {})  # Not found, return as-is

    # Use exclude_unset=True to only export explicitly set values, not Pydantic defaults
    # This prevents defaults from overriding parent values during inheritance
    server_dict = fill_entry(server_config.model_dump(exclude_unset=True), fixed)
    typ = server_dict.get("type", "basic_agent")

    # A type that is a plugin -- also one naming the server itself (content_store: {type: content_store}) -- ends
    # the chain; so does one that is neither a plugin nor a server (bootstrap fails on it later).
    parent_server = None if typ == server_name or typ in _known_plugin_types() else config.plugins.servers.get(typ)
    if parent_server is None:
        return (typ, _overlaid(server_name, server_dict, fixed, overlays, base))

    # Recursively resolve parent
    parent_type, parent_dict = _resolve_server_inheritance(typ, config, visited, fixed=fixed, overlays=overlays,
                                                           base=base)
    if isinstance(server_dict.get("agent_config"), dict):
        inherited = (parent_dict.get("agent_config") or {}).get("fixed_vars")
        server_dict["agent_config"] = promote_shadowed(inherited, server_dict["agent_config"])

    # Merge: parent config first, then child overrides
    merged = _deep_merge_dict(parent_dict, server_dict, server_name)
    # The final type comes from the resolved parent chain
    merged["type"] = parent_type

    return (parent_type, _overlaid(server_name, merged, fixed, overlays, base))


def _overlaid(name: str, entry: dict, fixed: Mapping[str, Any] | None,
              overlays: Mapping[str, Sequence[dict]] | None, base: dict | None = None) -> dict:
    """*entry* with the overlays for *name* merged over its agent_config one by one, filled like an entry. They act
    on the agent as it resolves, *base* (default_config) included -- a '+x' adds to the list default_config gives,
    a null removes what it sets -- as an overlay over the resolved agent always did."""
    layers = (overlays or {}).get(name) or ()
    if layers and base:
        entry = _deep_merge_dict(base, entry, name)
    for overlay in layers:
        agent_config = entry.get("agent_config") or {}
        overlay = fill_fixed_vars(promote_shadowed(agent_config.get("fixed_vars"), overlay), fixed or {})
        kept, rest = without_nulls(agent_config, overlay)
        entry = {**entry, "agent_config": _deep_merge_dict(kept, rest, f"{name}.agent_config")}
    return entry
