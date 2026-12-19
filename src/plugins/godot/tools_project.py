"""Tools on a project: status, setup with the add-on, import, check, run, script, export."""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path
from typing import Any

from agent_system.utils.params import as_bool

from .base import (
    ADDON_RES_PATH,
    ADDON_SOURCE,
    AUTOLOAD_KEY,
    CHECK_SCRIPT,
    GodotBase,
    GodotNotReachable,
)
from .bridge import EditorBridge
from .runner import GodotRunner


class ProjectTools(GodotRunner, EditorBridge):
    """Tools on a project: status, setup with the add-on, import, check, run, script, export."""

    async def status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Both channels: the binary's version, and whether an editor answers."""
        status = params["_status"]
        binary: dict[str, Any] = {"command": self._godot[0]}
        try:
            raw = await self._run_raw(["--version"], 30)
            binary["version"] = (raw["stdout"].strip().splitlines() or [""])[-1]
            binary["ok"] = raw["exit"] == 0 and bool(binary["version"])
        except GodotNotReachable as exc:
            binary.update({"ok": False, "error": str(exc)})

        editor: dict[str, Any] = {"host": self._host, "port": self._port, "reachable": False}
        try:
            info = await self._call("mcp_handshake", {"server_version": "agent_system"}, timeout=10)
            editor.update({"reachable": True, "addon_version": info.get("addon_version"),
                           "godot_version": info.get("godot_version"),
                           "project_name": info.get("project_name"),
                           "project_path": info.get("project_path")})
        except Exception as exc:  # a probe: whatever went wrong IS the answer
            editor["hint"] = str(exc)

        parts = [f"binary {binary.get('version') or 'MISSING'}"]
        parts.append(f"editor: '{editor['project_name']}' addon {editor['addon_version']}"
                     if editor["reachable"] else f"editor: none on {self._host}:{self._port}")
        line = ", ".join(parts)
        if not binary.get("ok"):
            await status.error(self._short(line))
        else:
            await status.end(self._short(line))
        return {"status": "success", "binary": binary, "editor": editor,
                "projects_root": str(self._projects_root),
                "output_directory": str(self._out_dir)}

    async def setup(self, params: dict[str, Any]) -> dict[str, Any]:
        """Create a project if needed, install and enable the editor addon."""
        status = params["_status"]
        try:
            project = self._resolve_project(params.get("project"), must_exist=False)
            if not ADDON_SOURCE.is_dir():
                raise RuntimeError(f"vendored addon missing at {ADDON_SOURCE}")
            project.mkdir(parents=True, exist_ok=True)
            cfg = project / "project.godot"
            created = False
            if not cfg.is_file():
                # The feature tag comes from the binary. A binary that does
                # not answer --version is a setup that cannot continue, not
                # one that guesses a version.
                raw = await self._run_raw(["--version"], 30)
                version = raw["stdout"].strip().splitlines()[-1] if raw["stdout"].strip() else ""
                if raw["exit"] != 0 or not version:
                    raise GodotNotReachable(
                        f"{self._godot[0]!r} did not answer --version (exit {raw['exit']}); "
                        "cannot write a project.godot without knowing the engine version")
                cfg.write_text(self._new_project_text(
                    params.get("name") or project.name, params.get("main_scene"), version),
                    encoding="utf-8")
                created = True

            addon_state = self._install_addon(project, as_bool(params.get("force")))
            enabled = self._enable_plugin(cfg)

            # The addon registers its autoload on first editor load, and
            # --import IS an editor load (measured): after it, project.godot
            # carries autoload/MCPGameBridge without the editor ever opening.
            imported = await self._godot_run(["--headless", "--path", str(project), "--import"])
            registered = f"{AUTOLOAD_KEY}=" in cfg.read_text(encoding="utf-8")
        except Exception as exc:
            await status.error(self._short(f"setup failed: {exc}"))
            return self._fail(exc)

        verdict = ("created" if created else "updated") + f", addon {addon_state}"
        reason = self._reason(imported)
        ok = registered and enabled and not imported["timed_out"]
        if not ok:
            why = ("the import " + reason) if imported["timed_out"] else \
                  f"the addon did not register its autoload ({reason or 'import printed nothing'})"
            await status.error(self._short(f"{project.name}: {verdict}, but {why}"))
        else:
            line = f"{project.name}: {verdict}, autoload registered"
            if imported["errors"]:
                line += f", import: {len(imported['errors'])} errors ({reason})"
            await status.end(self._short(line))
        return {"status": "success" if ok else "error",
                "project": str(project), "created": created, "addon": addon_state,
                "plugin_enabled": enabled, "autoload_registered": registered,
                "import": {"exit": imported["exit"], "timed_out": imported["timed_out"],
                           "errors": imported["errors"], "stderr": imported["stderr"]}}

    @staticmethod
    def _new_project_text(name: str, main_scene: str | None, version: str) -> str:
        # Both land between double quotes. A quote or a line break in them
        # would close the string and write lines of their own into the file
        # (an [autoload] entry, say); refused rather than escaped, because the
        # escape rules of Godot's parser were not measured here.
        for label, value in (("name", name), ("main_scene", main_scene or "")):
            if any(c in '"\\' or ord(c) < 32 for c in value):
                raise ValueError(
                    f"'{label}' must not contain a quote, a backslash or a line break: "
                    f"it is written into project.godot as a quoted string ({value!r})")
        feature = ".".join(version.split(".")[:2])
        lines = ["config_version=5", "", "[application]", "",
                 f'config/name="{name}"']
        if main_scene:
            lines.append(f'run/main_scene="{GodotBase._res_path(main_scene)}"')
        lines += [f'config/features=PackedStringArray("{feature}", "Forward Plus")', ""]
        return "\n".join(lines)

    @staticmethod
    def _addon_version(directory: Path) -> str | None:
        cfg = directory / "plugin.cfg"
        if not cfg.is_file():
            return None
        match = re.search(r'^version="([^"]+)"', cfg.read_text(encoding="utf-8"), re.M)
        return match.group(1) if match else None

    def _install_addon(self, project: Path, force: bool) -> str:
        target = project / "addons" / "godot_mcp"
        wanted = self._addon_version(ADDON_SOURCE)
        present = self._addon_version(target)
        if present == wanted and not force:
            return f"{wanted} present"
        if present is None:
            state = "installed"
        elif present == wanted:
            state = "reinstalled"
        else:
            state = f"updated {present} -> {wanted}"
        if target.exists():
            shutil.rmtree(target)
        shutil.copytree(ADDON_SOURCE, target)
        return f"{wanted} {state}"

    @staticmethod
    def _enable_plugin(cfg: Path) -> bool:
        """Add the addon to ``[editor_plugins] enabled=...``; True if it is there now."""
        text = cfg.read_text(encoding="utf-8")
        if ADDON_RES_PATH in text:
            return True
        pattern = re.compile(r"^enabled=PackedStringArray\((.*)\)\s*$", re.M)
        section = text.find("[editor_plugins]")
        match = None
        if section >= 0:
            # Bounded to the section: an `enabled=` key in a later
            # third-party section must not become the plugin list.
            next_section = text.find("\n[", section + 1)
            end = len(text) if next_section < 0 else next_section
            match = pattern.search(text, section, end)
        if match:
            inner = match.group(1).strip()
            new_inner = f'{inner}, "{ADDON_RES_PATH}"' if inner else f'"{ADDON_RES_PATH}"'
            text = text[:match.start(1)] + new_inner + text[match.end(1):]
        elif section >= 0:
            # The section exists without the key: put the key INTO it. A
            # second [editor_plugins] at the end would be a duplicate section.
            header_end = text.index("\n", section) + 1 if "\n" in text[section:] else len(text)
            text = text[:header_end] + f'\nenabled=PackedStringArray("{ADDON_RES_PATH}")\n' + text[header_end:]
        else:
            text = text.rstrip("\n") + f'\n\n[editor_plugins]\n\nenabled=PackedStringArray("{ADDON_RES_PATH}")\n'
        cfg.write_text(text, encoding="utf-8")
        # Read back rather than assume: the value the caller reports is
        # what is on disk now, not what was intended.
        return ADDON_RES_PATH in cfg.read_text(encoding="utf-8")

    async def import_assets(self, params: dict[str, Any]) -> dict[str, Any]:
        """Import everything new or changed in the project.

        A file copied into the project is not usable until it has been
        imported -- and the editor may be closed, or open on a scene that
        does not notice. The headless import is what decides: it takes the
        project as an argument and reports the files that failed.

        A running editor is refreshed afterwards so it sees the result, but
        that refresh cannot fail the import.
        """
        status = params["_status"]
        try:
            project = self._resolve_project(params.get("project"))
            result = await self._godot_run(["--headless", "--path", str(project), "--import"])
        except Exception as exc:
            await status.error(self._short(f"import failed: {exc}"))
            return self._fail(exc)
        errors = result["errors"]
        ok = self._clean(result)
        refreshed, why = await self._refresh_editor(project)
        line = f"{project.name}: import exit {result['exit']}, {len(errors)} errors"
        if refreshed:
            line += ", editor refreshed"
        elif why:
            line += f", editor not refreshed ({why})"
        if ok:
            await status.end(self._short(line))
        else:
            await status.error(self._short(f"{line}: {self._reason(result)}"))
        return {"status": "success", "ok": ok,
                "exit": result["exit"], "timed_out": result["timed_out"],
                "editor_refreshed": refreshed, "editor_note": why,
                "errors": errors, "warnings": result["warnings"], "stderr": result["stderr"]}

    async def check(self, params: dict[str, Any]) -> dict[str, Any]:
        """Parse errors for one script, or for every script in the project."""
        status = params["_status"]
        try:
            project = self._resolve_project(params.get("project"))
            script = (params.get("script") or "").strip()
            if script:
                result = await self._godot_run(
                    ["--headless", "--path", str(project), "--check-only", "-s", self._res_path(script)])
                checked = 1
            else:
                result = await self._godot_run(
                    ["--headless", "--path", str(project), "-s", str(CHECK_SCRIPT)])
                summary = re.search(r"CHECKED (\d+) FAILED (\d+)", result["output"])
                checked = int(summary.group(1)) if summary else 0
                if not summary and self._clean(result):
                    raise RuntimeError("the check script produced no summary: "
                                       + (result["output"] or "no output"))
                # The walker names every script that would not instantiate.
                # One that failed WITHOUT a SCRIPT ERROR block (nothing to
                # parse-locate) still has to show up as an error with its
                # path, or the tool says "1 failed" and cannot say which.
                located = {e["file"] for e in result["errors"] if e.get("file")}
                for failed in re.findall(r"^FAILED (\S+)$", result["output"], re.M):
                    if failed not in located:
                        result["errors"].append({
                            "kind": "CHECK", "file": failed, "line": None, "at": None,
                            "message": "script cannot be instantiated (no parse error "
                                       "printed; abstract class, or a dependency failed)"})
        except Exception as exc:
            await status.error(self._short(f"check failed: {exc}"))
            return self._fail(exc)

        errors = result["errors"]
        ok = self._clean(result)
        label = script or f"{checked} scripts"
        if ok:
            await status.end(self._short(f"{project.name}: {label} parse clean"))
        else:
            await status.error(self._short(
                f"{project.name}: {label}, {len(errors)} errors: {self._reason(result)}"))
        return {"status": "success", "ok": ok, "scripts_checked": checked,
                "errors": errors, "warnings": result["warnings"],
                "exit": result["exit"], "timed_out": result["timed_out"],
                "output": result["output"], "stderr": result["stderr"]}

    async def run(self, params: dict[str, Any]) -> dict[str, Any]:
        """Play the project or a scene headless and read stdout/stderr."""
        status = params["_status"]
        try:
            project = self._resolve_project(params.get("project"))
            args = ["--path", str(project)]
            if not params.get("windowed"):
                args.append("--headless")
            # The schema's default is 60 and nothing in the framework applies
            # schema defaults, so it has to be applied here. An explicit 0
            # keeps its meaning: run until the game quits or the timeout.
            frames = 60 if params.get("frames") is None else int(params["frames"])
            if frames > 0:
                args += ["--quit-after", str(frames)]
            scene = (params.get("scene") or "").strip()
            if scene:
                args.append(self._res_path(scene))
            user_args = params.get("args") or []
            if user_args:
                args += ["--", *[str(a) for a in user_args]]
            timeout = float(params.get("timeout") or self._long_timeout)
            result = await self._godot_run(args, timeout)
        except Exception as exc:
            await status.error(self._short(f"run failed: {exc}"))
            return self._fail(exc)

        errors = result["errors"]
        if result["timed_out"]:
            verdict = "timeout"
        elif errors:
            verdict = "errors"
        elif result["exit"] != 0:
            verdict = f"exit {result['exit']}"
        else:
            verdict = "ok"
        target = scene or "main scene"
        lines = len(result["output"].splitlines())
        line = (f"{project.name} {target}: {verdict}, {len(errors)} errors, "
                f"{len(result['warnings'])} warnings, {lines} lines out")
        if result["stderr"]:
            line += f", {len(result['stderr'].splitlines())} stderr lines"
        if verdict != "ok":
            line += f": {self._reason(result)}"
        if verdict == "ok":
            await status.end(self._short(line))
        else:
            await status.error(self._short(line))
        return {"status": "success", "verdict": verdict, "exit": result["exit"],
                "timed_out": result["timed_out"], "errors": errors,
                "warnings": result["warnings"], **self._clipped("output", result["output"]),
                "stderr": self._clip(result["stderr"])[0]}

    async def script(self, params: dict[str, Any]) -> dict[str, Any]:
        """Run a SceneTree script against the project, editor closed or open."""
        status = params["_status"]
        code = params.get("code") or ""
        if not code.strip():
            await status.error("no code given")
            return {"status": "error", "error": "'code' is required", "error_type": "ValueError"}
        tmp: Path | None = None
        try:
            project = self._resolve_project(params.get("project"))
            if not re.search(r"^\s*extends\s", code, re.M):
                code = "extends SceneTree\n" + code
            frames = max(1, int(params.get("frames") or 1))
            with tempfile.NamedTemporaryFile("w", suffix=".gd", prefix="agent_script_",
                                             delete=False, encoding="utf-8") as fh:
                fh.write(code)
                tmp = Path(fh.name)
            result = await self._godot_run(
                ["--headless", "--path", str(project), "-s", str(tmp), "--quit-after", str(frames)],
                float(params.get("timeout") or self._long_timeout))
        except Exception as exc:
            await status.error(self._short(f"script failed: {exc}"))
            return self._fail(exc)
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)

        # A one-shot script that instantiates a scene and quits leaves nodes
        # alive, and Godot reports that at exit as an ERROR ("N resources
        # still in use at exit"). Measured on the first real script run. It
        # is a leak report for games, not a failure of the script; kept
        # separately so it neither hides nor counts.
        errors = [e for e in result["errors"] if "still in use at exit" not in e["message"]]
        exit_leaks = [e for e in result["errors"] if "still in use at exit" in e["message"]]
        result["errors"] = errors
        first = (result["output"].splitlines() or ["no output"])[0]
        if not self._clean(result):
            await status.error(self._short(
                f"{project.name} script: exit {result['exit']}, {len(errors)} errors: "
                f"{self._reason(result) or first}"))
        else:
            await status.end(self._short(f"{project.name} script: exit 0, {first}"))
        return {"status": "success", "exit": result["exit"], "timed_out": result["timed_out"],
                "errors": errors, "warnings": result["warnings"], "exit_leaks": exit_leaks,
                **self._clipped("output", result["output"]),
                "stderr": self._clip(result["stderr"])[0]}

    async def export(self, params: dict[str, Any]) -> dict[str, Any]:
        """Export with a preset into the output directory."""
        status = params["_status"]
        preset = (params.get("preset") or "").strip()
        if not preset:
            await status.error("no export preset given")
            return {"status": "error", "error": "'preset' is required", "error_type": "ValueError"}
        if preset.startswith("-"):
            # Godot's first argument pass reads the preset as an option of its own
            # (main.cpp: the export flag does not consume it), so "--path" would take over.
            error = f"'preset' must not start with '-' ({preset!r})"
            await status.error(self._short(error))
            return {"status": "error", "error": error, "error_type": "ValueError"}
        try:
            project = self._resolve_project(params.get("project"))
            target = self._resolve_output(params.get("filename") or f"{project.name}_{preset}.export")
            flag = "--export-debug" if as_bool(params.get("debug")) else "--export-release"
            before = self._fingerprint(target)
            result = await self._godot_run(
                ["--headless", "--path", str(project), flag, preset, str(target)])
        except Exception as exc:
            await status.error(self._short(f"export failed: {exc}"))
            return self._fail(exc)

        after = self._fingerprint(target)
        # A changed file is not proof of a finished export: Godot writes the
        # pack incrementally, so a run killed at the timeout or ending with
        # exit 1 leaves a file that is bigger than before and still garbage.
        if after is None or after == before or not self._clean(result):
            written = after is not None and after != before
            reason = self._reason(result) or "nothing written"
            what = "wrote nothing" if not written else "did not finish"
            await status.error(self._short(f"{project.name} export '{preset}' {what}: {reason}"))
            return {"status": "error",
                    "error": f"Godot did not {'write' if not written else 'finish'} {target}: {reason}",
                    "error_type": "MissingOutput" if not written else "ExportFailed",
                    "exit": result["exit"], "timed_out": result["timed_out"],
                    "errors": result["errors"], "output": result["output"],
                    "stderr": result["stderr"]}
        line = f"{project.name} '{preset}' -> {target.name}, {after[1] // 1024} KB"
        if result["warnings"]:
            line += f", {len(result['warnings'])} warnings"
        await status.end(self._short(line))
        return {"status": "success", "path": str(target), "bytes": after[1],
                "errors": result["errors"], "warnings": result["warnings"]}

    # ── tools: editor ───────────────────────────────────────────────────
