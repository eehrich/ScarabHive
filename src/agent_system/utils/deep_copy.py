"""``copy.deepcopy`` for the data a run carries -- dicts, lists, pydantic models of them, strings -- with the same
result in less than half the time.

The hook registry hands every hook a deep copy of the run's context (hooks/registry.py), the whole conversation among
it, for every hook of every step. ``copy.deepcopy`` pays a function call for every string of it, its generic dispatch
for every container and pydantic's own ``__deepcopy__`` for every message. Done inline here:

- atomic values (str, int, float, bool, None, bytes, complex) are kept, as ``copy.deepcopy`` keeps them;
- a plain ``dict`` or ``list``, and the fields of a pydantic model, are copied as a whole, and only what is no atomic
  value is then replaced by its own copy;
- everything else -- a subclass of dict or list, a tuple, a set, a model with a ``__deepcopy__`` of its own, any
  other object -- goes to ``copy.deepcopy``.

One memo throughout, keyed as ``copy.deepcopy`` keys it (the id of the original) and handed on to it: an object the
structure holds twice is copied once and held twice in the copy, and a cycle stays a cycle.
"""
from __future__ import annotations

import copy
from typing import Any, Optional

from pydantic import BaseModel
from pydantic_core import PydanticUndefined

_ATOMIC = frozenset({str, int, float, bool, type(None), bytes, complex})
_PYDANTIC_DEEPCOPY = BaseModel.__deepcopy__


def deep_copy(value: Any, memo: Optional[dict[int, Any]] = None) -> Any:
    """A deep copy of ``value``, as ``copy.deepcopy(value)`` makes it."""
    kind = type(value)
    if kind in _ATOMIC:
        return value
    if memo is None:
        memo = {}
    key = id(value)
    if key in memo:
        return memo[key]
    if kind is dict:
        out_dict = memo[key] = value.copy()
        for k, v in value.items():
            if type(k) not in _ATOMIC:  # rare: built anew, in the same order
                out_dict.clear()
                for own_k, own_v in value.items():
                    out_dict[deep_copy(own_k, memo)] = deep_copy(own_v, memo)
                break
            if type(v) not in _ATOMIC:
                out_dict[k] = deep_copy(v, memo)
        return out_dict
    if kind is list:
        out_list: list = []
        memo[key] = out_list
        out_list.extend(v if type(v) in _ATOMIC else deep_copy(v, memo) for v in value)
        return out_list
    if isinstance(value, BaseModel) and kind.__deepcopy__ is _PYDANTIC_DEEPCOPY:
        model = memo[key] = kind.__new__(kind)
        fields = value.__dict__.copy()
        for k, v in fields.items():
            if type(v) not in _ATOMIC:
                fields[k] = deep_copy(v, memo)
        object.__setattr__(model, "__dict__", fields)
        object.__setattr__(model, "__pydantic_extra__", deep_copy(value.__pydantic_extra__, memo))
        object.__setattr__(model, "__pydantic_fields_set__", value.__pydantic_fields_set__.copy())
        private = getattr(value, "__pydantic_private__", None)
        object.__setattr__(model, "__pydantic_private__", None if private is None else copy.deepcopy(
            {k: v for k, v in private.items() if v is not PydanticUndefined}, memo))
        return model
    return copy.deepcopy(value, memo)
