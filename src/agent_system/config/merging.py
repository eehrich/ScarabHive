"""How two pieces of configuration combine. Two merges for two jobs, and neither can do the other's:

- ``deep_merge`` stacks the config FILES -- an include over the master, the local layer over both
  (``overlay_section`` per section): mappings merge, anything else replaces what came before, a list
  or a null too. A ``+x`` in a list stays as written; it belongs to the inheritance below, which runs
  on the result.
- ``_deep_merge_dict`` resolves INHERITANCE -- a server entry over the one its ``type`` names and over
  ``plugins.default_config``, a model entry over the one it ``extends``: lists take the
  ``+item``/``!pattern`` syntax, and a null keeps the inherited value unless the caller says it
  means "no value".

One function for both would change results: the file merge would resolve a ``+x`` before the entry
it belongs to is known, and an include's ``key: null`` would no longer clear what came before.
"""
from __future__ import annotations

from fnmatch import fnmatchcase
from typing import Any


def deep_merge(base: dict, overlay: dict) -> dict:
    """*overlay* over *base*, a new dict: mappings merge at any depth, everything else replaces."""
    result = dict(base)
    
    for key, value in overlay.items():
        if key in result and isinstance(result[key], dict) and isinstance(value, dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = value
    
    return result


def overlay_section(current: Any, value: Any) -> Any:
    """*value* over *current*, as a later config file sets a section: merged where both are mappings
    (deep_merge), else *value* replaces it."""
    return deep_merge(current, value) if isinstance(current, dict) and isinstance(value, dict) else value


def _deep_merge_dict(base: dict, override: dict, _path: str = "",
                     *, explicit_none: bool = False) -> dict:
    """*override* over the inherited *base*, a new dict: mappings merge at any depth, a scalar replaces, a list does
    what :func:`_merge_lists_with_syntax` says. *_path* names the key in its errors.

    ``key: null`` keeps the inherited value (an agent YAML's empty key says nothing). With *explicit_none* it means
    "no value": a model entry has no other way to drop an inherited ``max_tokens`` for the provider's default.
    """
    result = base.copy()

    for key, value in override.items():
        path = f"{_path}.{key}" if _path else str(key)
        if isinstance(value, dict) and (result.get(key) is None or isinstance(result[key], dict)):
            # Also into a value the parent lacks or leaves None, or a nested "+x" would stay as written. Its Nones
            # stay then: there is nothing they could keep.
            fresh = not isinstance(result.get(key), dict)
            result[key] = _deep_merge_dict(result.get(key) or {}, value, path,
                                           explicit_none=explicit_none or fresh)
        elif isinstance(value, list):
            # Also for a key the parent does not have, or a "+x" would stay as written and match nothing. An
            # inherited string ("llm_profile: normal") is a list of one.
            parent = result.get(key)
            base_list = parent if isinstance(parent, list) else [parent] if isinstance(parent, str) else []
            result[key] = _merge_lists_with_syntax(base_list, value, path)
        elif value is not None or explicit_none:
            result[key] = value

    return result


def without_nulls(base: dict, overlay: dict) -> tuple:
    """(*base* without the keys *overlay* sets to null, at any depth; *overlay* without them): merged after this, an
    overlay's ``key: null`` removes the key it inherits (its default applies). Below a key *base* lacks the overlay
    goes to the merge as it is: there a null is a value, as in an agent YAML (``max_tokens: null`` -- the provider's
    default over the model entry's)."""
    kept, rest = dict(base), {}
    for key, value in overlay.items():
        if value is None:
            kept.pop(key, None)
        elif isinstance(value, dict) and isinstance(kept.get(key), dict):
            kept[key], rest[key] = without_nulls(kept[key], value)
        else:
            rest[key] = value
    return kept, rest


def _merge_lists_with_syntax(parent_list: list, child_list: list,
                             path: str = "list") -> list:
    """Merge a child list into the inherited one, or let it replace it.

    - merge: every string carries ``+`` (add) or ``!`` (remove what the pattern matches)
    - replace: no string carries a prefix

    Raises ValueError where a list mixes the two: mostly a forgotten ``+``, and no guess is safe -- as a merge the bare
    entry joins the inherited list, as a replacement the list loses what it inherits.
    """
    strings = [item for item in child_list if isinstance(item, str)]
    prefixed = [s for s in strings if s.startswith(('+', '!'))]
    bare = [s for s in strings if not s.startswith(('+', '!'))]

    if prefixed and bare:
        raise ValueError(
            f"Config '{path}' mixes list merge syntax with replacement entries. "
            f"Prefixed: {prefixed} — these add to / remove from the inherited "
            f"list. Without a prefix: {bare} — a list of those REPLACES the "
            f"inherited list entirely. One list cannot mean both. "
            f"Most likely a '+' was forgotten on {bare}; add it, or drop every "
            f"prefix to replace the list instead."
        )

    if not prefixed:
        return child_list

    # The inherited list may carry prefixes itself: a model entry that extends nothing is merged onto nothing, so its
    # "+x" stays as written, and would ride along into the child's result.
    return _apply_list_ops(_apply_list_ops([], parent_list), child_list)


def _apply_list_ops(base: list, items: list) -> list:
    """Apply ``+``/``!``/bare entries of *items* onto *base*. Takes a mix: the caller refuses one an author wrote."""
    result = list(base)

    for item in items:
        if not isinstance(item, str):
            if item not in result:
                result.append(item)
            continue

        if item.startswith('!'):
            pattern = item[1:]
            result = [r for r in result if not _matches_pattern(r, pattern)]
        else:
            clean_item = item[1:] if item.startswith('+') else item
            if clean_item not in result:
                result.append(clean_item)

    return result


def _matches_pattern(value: str, pattern: str) -> bool:
    """Whether a list entry matches a ``!pattern`` -- fnmatch, case-sensitive;
    ``"plugin/*"`` also matches the bare ``"plugin"``."""
    if not isinstance(value, str):
        return False
    return fnmatchcase(value, pattern) or (pattern.endswith("/*") and value == pattern[:-2])
