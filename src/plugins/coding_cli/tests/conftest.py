"""Every coding_cli test starts with no MCP gateway serving or offered in the process.

``grants`` is a module registry: a test elsewhere that builds the mcp_gateway plugin leaves its listener offered,
and on the same xdist worker an agy task over its bound was then split into parts behind that gateway instead of
refused -- green alone, red after the wrong neighbour. A test that wants a gateway serves or offers one itself.
"""
from __future__ import annotations

import pytest

from plugins.mcp_gateway import grants

_REGISTRIES = ("_serving", "_addresses", "_listeners", "_checks")


@pytest.fixture(autouse=True)
def no_gateway_from_other_tests():
    with grants._lock:
        saved = {name: getattr(grants, name).copy() for name in _REGISTRIES}
        for name in _REGISTRIES:
            getattr(grants, name).clear()
    yield
    with grants._lock:
        for name in _REGISTRIES:
            registry = getattr(grants, name)
            registry.clear()
            registry.update(saved[name])
