"""Tools on the open editor and the running game: scene, node, play, observe, command."""

from __future__ import annotations

import base64
import binascii
from typing import Any

from .base import _PNG_MAGIC, _count_nodes, _pick, _summary, _width
from .bridge import EditorBridge


class LiveTools(EditorBridge):
    """Tools on the open editor and the running game: scene, node, play, observe, command."""

    async def scene(self, params: dict[str, Any]) -> dict[str, Any]:
        """The scene open in the editor: tree, open, save, reload."""
        status = params["_status"]
        action = (params.get("action") or "tree").strip()
        path = (params.get("scene_path") or "").strip()
        try:
            if action == "tree":
                result = await self._call("get_scene_tree", {
                    "max_depth": int(params.get("max_depth") or 0),
                    "max_children": int(params.get("max_children") or 0)})
            elif action == "open":
                if not path:
                    raise ValueError("'scene_path' is required to open a scene")
                result = await self._call("open_scene", {"scene_path": self._res_path(path)})
            elif action == "save":
                result = await self._call("save_scene", {"path": self._res_path(path)} if path else {})
            elif action == "reload":
                result = await self._call("reload_scene",
                                          {"scene_path": self._res_path(path)} if path else {})
            else:
                raise ValueError(f"unknown action '{action}' (tree, open, save, reload)")
        except Exception as exc:
            await status.error(self._short(f"scene {action} failed: {exc}"))
            return self._fail(exc)

        if action == "tree":
            tree = result.get("tree") if isinstance(result, dict) else None
            root = tree.get("name") if isinstance(tree, dict) else "?"
            line = f"scene tree: root '{root}', {_count_nodes(tree)} nodes"
        else:
            line = f"scene {action}: {path or 'current scene'}"
        await status.end(self._short(line))
        return {"status": "success", "action": action, **self._clipped("result", result)}

    async def node(self, params: dict[str, Any]) -> dict[str, Any]:
        """One node: read its properties, find nodes, set properties, reparent."""
        status = params["_status"]
        action = (params.get("action") or "get").strip()
        node_path = (params.get("node_path") or "").strip()
        try:
            if action == "get":
                if not node_path:
                    raise ValueError("'node_path' is required")
                result = await self._call("get_node_properties", {"node_path": node_path})
            elif action == "find":
                query = {k: params[k] for k in ("name_pattern", "type", "root_path") if params.get(k)}
                result = await self._call("find_nodes", query)
            elif action == "update":
                props = params.get("properties")
                if not node_path or not isinstance(props, dict) or not props:
                    raise ValueError("'node_path' and a non-empty 'properties' object are required")
                result = await self._call("update_node", {"node_path": node_path, "properties": props})
            elif action == "reparent":
                new_parent = (params.get("new_parent_path") or "").strip()
                if not node_path or not new_parent:
                    raise ValueError("'node_path' and 'new_parent_path' are required")
                result = await self._call("reparent_node",
                                          {"node_path": node_path, "new_parent_path": new_parent})
            else:
                raise ValueError(f"unknown action '{action}' (get, find, update, reparent)")
        except Exception as exc:
            await status.error(self._short(f"node {action} {node_path or ''}: {exc}".strip()))
            return self._fail(exc)

        if action == "find":
            line = f"found {result.get('count', len(result.get('matches') or []))} nodes"
        elif action == "get":
            line = f"{node_path}: {len(result.get('properties') or {})} properties"
        elif action == "update":
            line = f"{node_path}: set {', '.join(list(params['properties'])[:4])}"
        else:
            line = f"{node_path} -> {result.get('new_path') or params.get('new_parent_path')}"
        await status.end(self._short(line))
        return {"status": "success", "action": action, **self._clipped("result", result)}

    async def play(self, params: dict[str, Any]) -> dict[str, Any]:
        """Run the game from the editor and drive it: clock, input, scripts."""
        status = params["_status"]
        action = (params.get("action") or "").strip()
        forward: dict[str, Any]
        try:
            if action == "run":
                # None (key sent as null) means "not chosen", i.e. frozen.
                frozen = params.get("frozen")
                forward = {"frozen": True if frozen is None else bool(frozen)}
                if params.get("scene_path"):
                    forward["scene_path"] = self._res_path(params["scene_path"])
                result = await self._call("run_project", forward)
            elif action == "stop":
                result = await self._call("stop_project")
            elif action in ("freeze", "thaw", "status"):
                result = await self._call(f"game_time_{action}")
            elif action == "step":
                forward = _pick(params, "duration_ms", "frames", "inputs", "report")
                if not forward.get("duration_ms") and not forward.get("frames"):
                    raise ValueError("step needs 'duration_ms' or 'frames'")
                result = await self._call("game_time_step", forward)
            elif action == "step_until":
                forward = _pick(params, "until", "max_ms", "inputs", "report")
                if not forward.get("until"):
                    raise ValueError("step_until needs 'until' (a GDScript expression)")
                result = await self._call("game_time_step_until", forward)
            elif action == "input":
                forward = _pick(params, "inputs", "report", "screenshot_at_ms", "screenshot_max_width")
                if "screenshot_max_width" in forward:
                    forward["screenshot_max_width"] = _width(forward["screenshot_max_width"])
                if not forward.get("inputs"):
                    raise ValueError("input needs a non-empty 'inputs' list")
                result = await self._call("execute_input_sequence", forward)
            elif action == "type_text":
                forward = _pick(params, "text", "submit", "delay_ms")
                if not forward.get("text"):
                    raise ValueError("type_text needs 'text'")
                result = await self._call("type_text", forward)
            elif action == "exec":
                source = params.get("source") or ""
                if not source.strip():
                    raise ValueError("exec needs 'source' (GDScript run inside the game)")
                result = await self._call("exec_run", {"source": source})
            else:
                raise ValueError(f"unknown action '{action}' (run, stop, freeze, thaw, status, "
                                 "step, step_until, input, type_text, exec)")
        except Exception as exc:
            await status.error(self._short(f"play {action}: {exc}"))
            return self._fail(exc)

        result = self._spill_images(result, f"play_{action}")
        await status.end(self._short(f"play {action}: {_summary(result)}"))
        return {"status": "success", "action": action, **self._clipped("result", result)}

    async def observe(self, params: dict[str, Any]) -> dict[str, Any]:
        """Look at the game or the editor: screenshot, logs, state, stack."""
        status = params["_status"]
        action = (params.get("action") or "").strip()
        try:
            if action == "screenshot":
                return await self._screenshot(params, status)
            if action == "logs":
                forward = _pick(params, "since", "limit", "severity", "clear")
                result = await self._call("get_log_messages", forward)
                messages = result.get("messages") or []
                total = result.get("match_count")
                count = (f"{len(messages)} of {total}" if isinstance(total, int) and total > len(messages)
                         else str(len(messages)))
                line = (f"{count} log messages since {forward.get('since', 0)}, "
                        f"cursor {result.get('cursor')}")
                if messages:
                    # The addon puts the text of an engine error into `type`
                    # and leaves `message` empty (measured on the Shmup run);
                    # a script's push_error fills `message`.
                    first = messages[0]
                    text = first.get("message") or first.get("type") or first.get("text") or ""
                    line += f": {str(text)[:60]}"
            elif action == "state":
                # What the game bridge actually reads (mcp_game_bridge.gd,
                # get_runtime_state): explicit `paths`, or a selection by
                # group/name/type, plus `include` for extra fields. The
                # {path, fields} "specs" shape belongs to watch_start, not here.
                forward = _pick(params, "paths", "include", "select", "group",
                                "name", "type", "max_nodes")
                result = await self._call("get_runtime_state", forward)
                line = f"runtime state: {_summary(result)}"
            elif action == "stack":
                result = await self._call("get_stack_trace")
                line = f"stack trace: {_summary(result)}"
            elif action == "editor":
                result = await self._call("get_editor_state")
                line = f"editor state: {_summary(result)}"
            else:
                raise ValueError(f"unknown action '{action}' (screenshot, logs, state, stack, editor)")
        except Exception as exc:
            await status.error(self._short(f"observe {action}: {exc}"))
            return self._fail(exc)

        await status.end(self._short(line))
        return {"status": "success", "action": action, **self._clipped("result", result)}

    async def _screenshot(self, params: dict[str, Any], status: Any) -> dict[str, Any]:
        """Game or editor viewport -> PNG under the output directory.

        The addon hands back base64; this returns a PATH, and looking at it is
        ``media_ops_load``'s job -- a picture in every reply would land in the
        context whether the agent needed to look or not.
        """
        source = (params.get("source") or "game").strip()
        name = params.get("filename") or f"{source}.png"
        target = self._resolve_output(name)
        if target.suffix.lower() != ".png":
            target = target.with_suffix(".png")
        forward: dict[str, Any] = {"max_width": _width(params.get("max_width") or 900)}
        if source == "editor":
            if params.get("viewport"):
                forward["viewport"] = params["viewport"]
            result = await self._call("capture_editor_screenshot", forward)
        elif source == "game":
            result = await self._call("capture_game_screenshot", forward)
        else:
            raise ValueError("'source' must be game or editor")
        data = result.get("image_base64") if isinstance(result, dict) else None
        if not data:
            raise RuntimeError(f"the addon returned no image for the {source} screenshot")
        # Decode and check BEFORE touching the file. b64decode without
        # validation turns garbage into b"" -- and writing that would replace
        # the previous screenshot with an empty file, then report "not
        # written" about a file that was, in fact, destroyed.
        try:
            blob = base64.b64decode(data, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise RuntimeError(f"the addon returned undecodable image data for the "
                               f"{source} screenshot ({exc})") from exc
        if not blob.startswith(_PNG_MAGIC):
            raise RuntimeError(f"the addon's {source} screenshot is not a PNG "
                               f"({len(blob)} bytes, starts with {blob[:8]!r})")
        target.write_bytes(blob)
        size_on_disk = target.stat().st_size
        if size_on_disk != len(blob):
            raise RuntimeError(f"{target} holds {size_on_disk} bytes, expected {len(blob)}")
        size = f"{result.get('width')}x{result.get('height')}"
        warnings = result.get("mesh_warnings") or []
        await status.end(self._short(
            f"{source} -> {target.name}, {size}, {len(blob) // 1024} KB"
            + (f", {len(warnings)} mesh warnings" if warnings else "")))
        return {"status": "success", "path": str(target), "bytes": len(blob),
                "width": result.get("width"), "height": result.get("height"),
                "mesh_warnings": warnings}

    async def command(self, params: dict[str, Any]) -> dict[str, Any]:
        """Any addon command by name. The escape hatch for the other 60."""
        status = params["_status"]
        name = (params.get("command") or "").strip()
        if not name:
            await status.error("no command name given")
            return {"status": "error", "error": "'command' is required", "error_type": "ValueError"}
        forward = params.get("params") or {}
        if not isinstance(forward, dict):
            await status.error(self._short(f"{name}: params must be an object"))
            return {"status": "error", "error": "'params' must be an object", "error_type": "ValueError"}
        try:
            result = await self._call(name, forward,
                                      timeout=self._long_timeout if params.get("long") else None)
        except Exception as exc:
            await status.error(self._short(f"{name}: {exc}"))
            return self._fail(exc)
        result = self._spill_images(result, f"command_{name}")
        await status.end(self._short(f"{name}: {_summary(result)}"))
        return {"status": "success", "command": name, **self._clipped("result", result)}
