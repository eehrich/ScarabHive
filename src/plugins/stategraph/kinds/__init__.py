"""Activity kinds (the ``do:`` of a state); importing this package registers the built-in kinds."""

from . import builtin  # noqa: F401  -- registers the built-in kinds (builtin.py)
from .base import (REGISTRY, ActivityError, ActivityKind, KindLookupError, KindSpec, describe_kinds, kind_of,
                   parse_activity, register)

__all__ = ["REGISTRY", "ActivityError", "ActivityKind", "KindLookupError", "KindSpec", "describe_kinds", "kind_of",
           "parse_activity", "register"]
