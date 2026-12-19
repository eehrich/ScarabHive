"""Talking to the running editor through the add-on's socket."""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from .base import _LONG_COMMANDS, MAX_WS_BYTES, GodotBase, GodotCommandError, GodotNotReachable


class EditorBridge(GodotBase):
    """Talking to the running editor through the add-on's socket."""

    async def _call(self, command: str, params: dict[str, Any] | None = None,
                    timeout: float | None = None) -> Any:
        """One command over a fresh connection; the envelope unwrapped.

        The addon answers ``{"id", "status": "success", "result"}`` or
        ``{"id", "status": "error", "error": {"code", "message"}}`` -- one
        failure shape, unlike Blender's addon, but a reply whose id is not
        ours is still treated as a failure rather than handed on.
        """
        from websockets.asyncio.client import connect
        from websockets.exceptions import ConnectionClosed, WebSocketException

        rid = uuid.uuid4().hex[:12]
        url = f"ws://{self._host}:{self._port}"
        if timeout is None:
            timeout = self._long_timeout if command in _LONG_COMMANDS else self._timeout
        try:
            ws = await connect(url, open_timeout=5, max_size=MAX_WS_BYTES)
        except (OSError, WebSocketException, asyncio.TimeoutError) as exc:
            raise GodotNotReachable(
                f"no Godot editor is listening on {self._host}:{self._port} "
                f"({exc.__class__.__name__}). Open the project in the Godot editor -- "
                "the godot_mcp addon starts listening when the editor loads it. "
                "If the project has no addon yet, run the setup tool first (editor "
                "closed), then open the project."
            ) from exc
        try:
            await ws.send(json.dumps({"id": rid, "command": command, "params": params or {}}))
            raw = await asyncio.wait_for(ws.recv(), timeout)
        except asyncio.TimeoutError as exc:
            raise GodotCommandError("TIMEOUT", f"{command} gave no answer within {timeout:.0f}s") from exc
        except ConnectionClosed as exc:
            # The addon accepts ONE client and closes a second with 4001 after
            # the handshake -- so that rejection shows up here, on recv, not
            # on connect. 4002 is its idle close: it counts 45 s since the
            # last INBOUND packet, and a command that runs longer than that
            # (rescan_filesystem on a big project) is cut off mid-flight.
            # Everything else means the editor or its game session ended.
            code = getattr(getattr(exc, "rcvd", None), "code", None)
            if code == 4001:
                raise GodotCommandError(
                    "BUSY", f"the addon refused {command}: another client is already "
                    "connected (close 4001). Only one agent can drive one editor.") from exc
            if code == 4002:
                raise GodotCommandError(
                    "STALE", f"the addon closed the connection during {command} as idle "
                    "(close 4002): the command ran past its 45 s activity window.") from exc
            raise GodotCommandError(
                "DISCONNECTED",
                f"the editor closed the connection during {command} ({exc}); "
                "the editor or its game session ended") from exc
        finally:
            await ws.close()

        try:
            reply = json.loads(raw)
        except ValueError as exc:
            raise GodotCommandError(
                "PROTOCOL", f"{command}: the reply is not JSON ({exc}); is something other "
                f"than the godot_mcp addon listening on {self._host}:{self._port}?") from exc
        if not isinstance(reply, dict):
            raise GodotCommandError("PROTOCOL", f"{command}: the reply is not an object")
        if reply.get("id") != rid:
            raise GodotCommandError("PROTOCOL", f"reply id {reply.get('id')!r} is not ours ({rid})")
        if reply.get("status") != "success":
            err = reply.get("error")
            if isinstance(err, dict):
                raise GodotCommandError(str(err.get("code") or ""), str(err.get("message") or err))
            raise GodotCommandError("", str(err or reply))
        return reply.get("result") if reply.get("result") is not None else {}

    # ── shared helpers ──────────────────────────────────────────────────

    async def _refresh_editor(self, project: Path) -> tuple[bool, str | None]:
        """Make a running editor notice what the import wrote.

        Best effort by design: the import's verdict comes from the headless
        run, which is the one that knows which project it touched and which
        files failed. The addon's ``rescan_filesystem`` knows neither -- it
        scans whatever project the editor has open and answers ``scanned:
        true`` whether or not a file failed to import -- so it can refresh
        the editor's view and nothing more.
        """
        try:
            info = await self._call("mcp_handshake", {"server_version": "agent_system"}, timeout=10)
        except GodotNotReachable:
            return False, None  # no editor to refresh: not a defect
        except Exception as exc:
            return False, str(exc)
        open_path = str(info.get("project_path") or "").strip()
        try:
            same = bool(open_path) and Path(open_path).resolve() == project.resolve()
        except OSError:
            same = False
        if not same:
            return False, f"the editor has '{info.get('project_name') or open_path}' open"
        try:
            await self._call("rescan_filesystem", {})
        except Exception as exc:
            # STALE is the likely one: the addon drops a socket idle for 45 s
            # while its own scan may run to 60. The scan finishes regardless.
            return False, str(exc)
        return True, None
