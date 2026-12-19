"""Control Godot 4 on this machine, over two channels.

**Headless (the binary as a subprocess).** ``check`` parses scripts, ``run``
plays a project or scene and reads what it printed, ``script`` runs a
SceneTree script the agent wrote, ``export`` builds with a preset, ``setup``
creates a project and installs the editor addon. All of it works with the
editor closed, and it is where the truth about "does it run" comes from: a
CI machine has nothing else.

**Editor (a WebSocket to the godot-mcp addon).** The addon that ships with
``satelliteoflove/godot-mcp`` (vendored under ``addon/``) listens on
``127.0.0.1:6550`` as soon as the project is open in the editor, and speaks
``{"id", "command", "params"}`` in, one JSON object out. Scene tree, node
edits, playing the game with a frozen clock, injecting input, screenshots of
the running game and its error log all go through it. The upstream MCP server
in front of that addon is a Node process that repackages 88 addon commands as
21 tools; talking to the socket directly costs one function and removes the
process, the same trade the ``blender`` plugin made.

Measured, and the reason the two channels are not one: ``push_error`` in a
running scene does NOT change the process exit code (0), so ``run`` parses
stderr for ``ERROR:`` blocks instead of trusting the exit status; a parse
error under ``--check-only`` does (1). And ``--headless --import`` loads the
addon, which registers its own autoload in ``project.godot`` -- that is what
lets ``setup`` finish without the editor.

**One connection per command.** The addon accepts a single client, so nothing
here holds a socket between calls. It also closes a connection 45 s after the
last INBOUND packet -- a clock that per-call connecting does not reset while
a command runs. The addon caps its own game-side commands below that (28-30
s); the one that can run past it is ``rescan_filesystem`` on a big project,
and that arrives as a ``STALE`` error rather than a raw disconnect.

**Paths are confined.** Projects must live below ``projects_root``, files the
tools write below ``output_directory``. A model-chosen path eventually points
somewhere it should not."""

from __future__ import annotations

from .tools_live import LiveTools
from .tools_project import ProjectTools


class GodotServer(ProjectTools, LiveTools):
    """Headless Godot runs and a live editor, behind one tool surface.

    Layers: base.py (config, paths, clipping, failures); runner.py (the headless binary) and
    bridge.py (the editor socket); on them tools_project.py and tools_live.py. Pure modules:
    stderr.py, process.py.
    """
