"""Keys a release took out of a model that refuses unknown ones: dropped with one warning, so an
installation whose config still has one starts."""
from __future__ import annotations

from typing import Any

from ..loader_log import logger

_named: set[tuple[str, str]] = set()  # every agent entry is validated on its own, and again at each spawn


def without_retired_keys(data: Any, section: str, *retired: str) -> Any:
    """*data*, the raw *section* of a config, without the *retired* keys in it. Each is named once per process.

    For a ``model_validator(mode="before")``: anything but a mapping is returned as it is, for the model to judge.
    """
    found = [key for key in retired if key in data] if isinstance(data, dict) else []
    if not found:
        return data
    fresh = [key for key in found if (section, key) not in _named]
    if fresh:
        _named.update((section, key) for key in fresh)
        logger.warning("%s: %s is no longer a setting and has no effect -- take it out of the config",
                       section, ", ".join(fresh))
    return {key: value for key, value in data.items() if key not in found}
