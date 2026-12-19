"""Audio Operations Tool Server: the tool families composed into the one server schema.yaml routes to.

base.py holds what every tool shares (storage sandbox, limits, ffmpeg/pydub runs); each tools_*.py
one family of tools; ffmpeg.py, silence.py and envelope.py the work without server state.
"""

from __future__ import annotations

from .tools_edit import EditTools
from .tools_library import LibraryTools
from .tools_mix import MixTools
from .tools_silence import SilenceTools


class AudioOpsServer(EditTools, LibraryTools, MixTools, SilenceTools):
    """Tool server for audio files: cut, merge, create, info, list, load, mix, volume, detect and compress silence."""


# Plugin factory for dynamic loading
PLUGIN_FACTORY = AudioOpsServer
