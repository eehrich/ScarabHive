"""File Ops Tool Server implementation."""

from __future__ import annotations

from .tools_read import ReadTools
from .tools_search import SearchTools
from .tools_write import WriteTools


class FileOpsServer(ReadTools, SearchTools, WriteTools):
    """Tool server providing secure file operations with search capabilities.

    Layers: base.py (config, validator, roots, argument readers); tools_read.py,
    tools_search.py; notices.py (the changed-files hook, on ownership.py) with
    tools_write.py on it.
    """


PLUGIN_FACTORY = FileOpsServer
