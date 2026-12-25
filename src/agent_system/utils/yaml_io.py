"""YAML loading through libyaml where it is there, several times as fast as the Python parser.

``yaml.safe_load`` always runs the Python parser; the C one is only reached through ``Loader=yaml.CSafeLoader``. It is
as safe: neither builds arbitrary objects.
"""
from __future__ import annotations

from typing import Any, IO

import yaml


def loader() -> type:
    """The loader class ``safe_load`` uses."""
    return getattr(yaml, "CSafeLoader", None) or yaml.SafeLoader


def safe_load(stream: str | bytes | IO[str] | IO[bytes]) -> Any:
    """``yaml.safe_load`` with the C parser where it is there.

    A text the C parser rejects is given to the Python parser: it takes documents libyaml refuses (a ``%YAML 1.3``
    directive, a BOM in the middle), and where it fails too, its error also shows the line. A lone surrogate, on which
    libyaml raises a UnicodeEncodeError, becomes a YAMLError that way. Not for a file object: it is read by then.
    """
    active = loader()
    try:
        return yaml.load(stream, Loader=active)  # noqa: S506 -- a SafeLoader
    except (yaml.YAMLError, UnicodeEncodeError):
        if active is not yaml.SafeLoader and isinstance(stream, (str, bytes)):
            return yaml.load(stream, Loader=yaml.SafeLoader)
        raise
