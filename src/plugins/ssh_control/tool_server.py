"""SSH Control Tool Server Component

Provides tools for SSH-based remote machine control."""

from __future__ import annotations

from .tools_machines import MachineTools
from .tools_remote import RemoteTools


class SSHControlToolServer(RemoteTools, MachineTools):
    """tool server component for SSH control plugin.

    Layers: base.py (connections, processes, local files), tools_background.py, on it
    tools_remote.py (execute, files, checks); tools_machines.py (add and remove machines).
    """
