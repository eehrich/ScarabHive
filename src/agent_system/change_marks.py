"""Changes a panel follows live that no run event tells: a plugin whose data other processes write too (a worker, an
agent-cli) names a mark after its panel and says how to read the mark's version -- cheap, a stat, never raising.

The run event stream (api/run_event_routes.py) sends ``{"type": "marks.changed", "marks": {name: version}}`` as it
opens and whenever a version moves, only the marks of panels the viewer may open; ``<pk-refresh mark="name">``
reloads its panel on it. A mark is named after the plugin instance whose panel it belongs to.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable

logger = logging.getLogger(__name__)

_marks: dict[str, Callable[[], str]] = {}


def register_mark(name: str, version: Callable[[], str]) -> None:
    """Follow ``name`` (a plugin instance): ``version()`` says where its data stands, a change in it a change."""
    _marks[name] = version


def unregister_mark(name: str) -> None:
    _marks.pop(name, None)


def mark_names() -> list[str]:
    return list(_marks)


def mark_versions(names: Iterable[str]) -> dict[str, str]:
    """The version of each mark named that is registered; "0" for one whose reader failed. Never raises."""
    versions = {}
    for name in names:
        version = _marks.get(name)
        if version is None:
            continue
        try:
            versions[name] = str(version())
        except Exception as e:  # noqa: BLE001 -- a broken reader costs its own mark, not the stream
            logger.warning("Change mark %s could not be read: %s", name, e)
            versions[name] = "0"
    return versions
