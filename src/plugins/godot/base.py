"""What every godot part shares: configuration, project and output paths, clipping, failure answers."""

from __future__ import annotations

import base64
import binascii
from pathlib import Path, PureWindowsPath
from typing import TYPE_CHECKING, Any

from agent_system.paths import data_path
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.clip import clip_value, middle_cut
from agent_system.utils.io import file_fingerprint
from agent_system.utils.path_sandbox import remote_outside

from .stderr import _is_script

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig


#: The vendored editor addon, copied into every project ``setup`` touches.
ADDON_SOURCE = Path(__file__).parent / "addon" / "godot_mcp"


ADDON_RES_PATH = "res://addons/godot_mcp/plugin.cfg"


#: Registered by the addon itself on first editor load (measured with
#: ``--headless --import``); ``setup`` reports whether it landed.
AUTOLOAD_KEY = "MCPGameBridge"


#: SceneTree script that loads every .gd in a project so parse errors surface.
CHECK_SCRIPT = Path(__file__).parent / "scripts" / "check_scripts.gd"


MAX_RESULT_CHARS = 60_000


#: A game screenshot at max_width 900 is ~1 MB of base64; leave room.
MAX_WS_BYTES = 32 * 1024 * 1024

#: Screenshot width caps, as the schema states them.
MIN_SHOT_WIDTH, MAX_SHOT_WIDTH = 128, 4096


_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


#: Editor commands that may legitimately take long: a step of 50 s of game
#: time, a script run inside the game, an input sequence with screenshots.
_LONG_COMMANDS = {
    "game_time_step", "game_time_step_until", "exec_run",
    "execute_input_sequence", "type_text", "run_project",
    "capture_game_screenshot", "capture_editor_screenshot",
    # A scan walks the project and imports what it finds.
    "rescan_filesystem",
}


class GodotNotReachable(RuntimeError):
    """Nothing answers on the addon socket. Carries what to do about it."""


class GodotCommandError(RuntimeError):
    """The addon answered with ``status: error``."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}" if code else message)
        self.code = code


def _width(value: Any) -> int:
    """A screenshot width cap within the schema's 128..4096. The addon scales
    only when the cap is positive and below the picture: 0, a negative value
    or a huge one returned the full resolution."""
    return max(MIN_SHOT_WIDTH, min(MAX_SHOT_WIDTH, int(value)))


def _pick(params: dict[str, Any], *keys: str) -> dict[str, Any]:
    return {k: params[k] for k in keys if params.get(k) is not None}


def _count_nodes(tree: Any) -> int:
    if not isinstance(tree, dict):
        return 0
    return 1 + sum(_count_nodes(c) for c in (tree.get("children") or []))


def _summary(result: Any) -> str:
    """A few key=value pairs for the status row; never the whole payload."""
    if not isinstance(result, dict) or not result:
        return "ok" if not result else str(result)[:60]
    parts = []
    for key, value in list(result.items())[:4]:
        if isinstance(value, (dict, list)):
            parts.append(f"{key}[{len(value)}]")
        else:
            parts.append(f"{key}={str(value)[:24]}")
    return ", ".join(parts)


class GodotBase(SchemaBasedToolServer):
    """What every godot part shares: configuration, project and output paths, clipping, failure answers."""

    # The helpers blender shares (agent_system.utils.clip), kept as methods
    # for the call sites and the tests.
    _fingerprint = staticmethod(file_fingerprint)
    _short = staticmethod(middle_cut)

    def __init__(self, name: str, system_config: "AgentSystemConfig",
                 server_config: "ToolServerConfig") -> None:
        super().__init__(name, system_config, server_config)
        binary = getattr(server_config, "godot_binary", "godot")
        # A list so a test can substitute an interpreter + stub script.
        self._godot: list[str] = [binary]
        self._host: str = getattr(server_config, "host", "127.0.0.1")
        self._port: int = int(getattr(server_config, "port", 6550))
        self._timeout: float = float(getattr(server_config, "timeout", 60))
        self._long_timeout: float = float(getattr(server_config, "long_timeout", 600))
        self._projects_root: Path = self._abs(
            getattr(server_config, "projects_root", None) or data_path("workspace"))
        self._out_dir: Path = self._abs(
            getattr(server_config, "output_directory", None) or data_path("workspace", "godot"))

    @staticmethod
    def _abs(value: str | Path) -> Path:
        path = Path(value)
        return path if path.is_absolute() else Path.cwd() / path

    # ── the headless channel ────────────────────────────────────────────

    @staticmethod
    def _reason(result: dict[str, Any]) -> str:
        """Why a headless run is not a clean one, for the status row: the
        timeout, else the first error block, else the first unparsed stderr
        line, else the exit code. Empty for a clean run."""
        if result["timed_out"]:
            return f"timed out after {result['timeout']:.0f}s"
        if result["errors"]:
            return GodotBase._first_error(result["errors"])
        if result["stderr"]:
            return result["stderr"].splitlines()[0]
        if result["exit"] not in (0, None):
            return f"exit {result['exit']}"
        return ""

    @staticmethod
    def _clean(result: dict[str, Any]) -> bool:
        return not result["timed_out"] and result["exit"] == 0 and not result["errors"]

    # ── the editor channel ──────────────────────────────────────────────

    def _fail(self, exc: Exception) -> dict[str, Any]:
        kind = type(exc).__name__
        out: dict[str, Any] = {"status": "error", "error": str(exc), "error_type": kind}
        if isinstance(exc, GodotCommandError) and exc.code:
            out["code"] = exc.code
        return out

    def _resolve_project(self, value: str | None, must_exist: bool = True) -> Path:
        """A project directory below ``projects_root``; by name or path."""
        value = (value or "").strip()
        if not value:
            raise ValueError("'project' is required: a name or path below "
                             f"{self._projects_root}")
        # A share or device path is refused on its text: resolving it would
        # already connect to the host (and sign in) before containment could say no.
        if remote_outside(value, self._projects_root, (self._projects_root,)):
            raise ValueError(f"'{value}' resolves outside the projects root ({self._projects_root})")
        candidate = (Path(value) if Path(value).is_absolute()
                     else self._projects_root / value).resolve()
        root = self._projects_root.resolve()
        # A drive or share (C:/..., \\server\share) is absolute wherever it is written: on
        # POSIX it read as a folder named "C:" below the root, and the answer was "no project".
        if (PureWindowsPath(value).drive and not Path(value).is_absolute()) or (
                candidate != root and root not in candidate.parents):
            raise ValueError(f"'{value}' resolves outside the projects root ({root})")
        if must_exist and not (candidate / "project.godot").is_file():
            raise ValueError(f"no project.godot in {candidate}; run the setup tool "
                             "to create a project there")
        return candidate

    def _resolve_output(self, filename: str) -> Path:
        # A drive or share is absolute wherever it is written, as for a project: on POSIX
        # \\host\share\x.png read as a file below the output directory.
        if remote_outside(filename, self._out_dir, (self._out_dir,)) or (
                PureWindowsPath(filename).drive and not Path(filename).is_absolute()):
            raise ValueError(f"'{filename}' resolves outside the output directory ({self._out_dir}); "
                             "pass a plain name or a path below it")
        candidate = (self._out_dir / filename).resolve()
        root = self._out_dir.resolve()
        if candidate != root and root not in candidate.parents:
            raise ValueError(f"'{filename}' resolves outside the output directory ({root}); "
                             "pass a plain name or a path below it")
        candidate.parent.mkdir(parents=True, exist_ok=True)
        return candidate

    @staticmethod
    def _res_path(script: str) -> str:
        """``res://`` for a project-relative path; res:// and a file system path pass through.

        A file system path is one with a drive or share (C:/..., //server/share/...), or one
        rooted at "/" whose folder is there (a new scene is saved into one). Otherwise a leading
        "/" is the project's root, as the schema has it (res:// or project-relative): on Windows
        it never was absolute, and on POSIX "/levels/one.tscn" went to Godot as a path it did
        not know.
        """
        if remote_outside(script.strip(), Path.cwd(), ()):
            # Godot would open it -- load a scene or script from another host.
            raise ValueError(f"'{script}' is on a network share; give a res:// path")
        script = script.strip().replace("\\", "/")
        path = Path(script)
        if (script.startswith("res://") or PureWindowsPath(script).drive
                or (path.is_absolute() and (path.exists()
                                            or (path.parent != Path(path.anchor) and path.parent.is_dir())))):
            return script
        # Only a leading "./" or "/" is noise; a dot that starts a NAME
        # (".tools.gd") is part of it.
        while script.startswith("./"):
            script = script[2:]
        return "res://" + script.lstrip("/")

    @staticmethod
    def _clip(value: Any) -> tuple[Any, str]:
        """The value, and a note saying what was dropped ("" = nothing): see clip_value."""
        return clip_value(value, MAX_RESULT_CHARS)

    def _clipped(self, key: str, value: Any) -> dict[str, Any]:
        """``{key: clipped value, "truncated": bool[, "truncation": note]}``."""
        clipped, note = self._clip(value)
        out: dict[str, Any] = {key: clipped, "truncated": bool(note)}
        if note:
            out["truncation"] = note
        return out

    def _spill_images(self, result: Any, stem: str) -> Any:
        """Pictures inside a reply become files, in place.

        An input sequence with ``screenshot_at_ms`` answers with a
        ``screenshots`` list, and ``capture_*_screenshot`` through the raw
        command passthrough answers with a top-level ``image_base64`` --
        each ~1 MB of base64 that would otherwise land in the model context
        (or be cut to a useless stub by ``_clip``). Written under the output
        directory as ``<stem>_<n>.png``; the entry keeps width/height and
        gets ``path`` instead of the data. Undecodable data is reported in
        the entry, not raised: the rest of the reply is still the answer.
        """
        if not isinstance(result, dict):
            return result
        entries: list[dict[str, Any]] = []
        if isinstance(result.get("image_base64"), str):
            entries.append(result)
        entries += [s for s in (result.get("screenshots") or []) if isinstance(s, dict)
                    and isinstance(s.get("image_base64"), str)]
        for n, entry in enumerate(entries):
            data = entry.pop("image_base64")
            try:
                blob = base64.b64decode(data, validate=True)
                if not blob.startswith(_PNG_MAGIC):
                    raise ValueError("not a PNG")
                target = self._resolve_output(f"{stem}_{n}.png")
                target.write_bytes(blob)
                entry["path"] = str(target)
            except (binascii.Error, ValueError, OSError) as exc:
                entry["image_error"] = f"screenshot data unusable: {exc}"
        return result

    @staticmethod
    def _first_error(errors: list[dict[str, Any]]) -> str:
        """``res://main.gd:4: message`` -- or just the message when the only
        location is an engine source file, which tells the agent nothing."""
        if not errors:
            return ""
        e = errors[0]
        if e.get("file") and _is_script(e["file"]):
            return f"{e['file']}:{e['line']}: {e['message']}"
        return str(e["message"])

    # ── tools: headless ─────────────────────────────────────────────────
