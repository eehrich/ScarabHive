"""Running the Godot binary headless."""

from __future__ import annotations

import asyncio
import subprocess
import threading
import time
from typing import Any

from agent_system.config.settings import without_file_secrets

from .base import GodotBase, GodotNotReachable
from .process import _drain, _kill_tree, _text
from .stderr import _clean_stdout, _is_addon_noise, dedupe_load_failures, split_godot_stderr


class GodotRunner(GodotBase):
    """Running the Godot binary headless."""

    def _run_binary(self, args: list[str], timeout: float,
                    started: list[subprocess.Popen | None] | None = None) -> dict[str, Any]:
        """The binary, blocking, in a thread. ``timed_out`` keeps partial output.

        A timeout kills the whole process tree, not just the binary: the
        Windows ``_console.exe`` is a wrapper around the real exe, and a game
        or script may start processes of its own. Killing only the direct
        child left those running, and the wait for the pipes they still held
        kept the call from answering until they ended. ``started`` receives
        the process so a cancelled call can kill it too; a ``None`` in it is
        that cancel, arrived before the process was there to kill.
        """
        cmd = [*self._godot, *args]
        try:
            # The project's scripts run in it: no credential from the secrets files.
            proc = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, env=without_file_secrets(),
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        except OSError as exc:
            raise GodotNotReachable(
                f"cannot start the Godot binary {self._godot[0]!r} ({exc}). "
                "Set `godot_binary` in the plugin config to the console executable."
            ) from exc
        if started is not None:
            started.append(proc)
            if None in started:
                _kill_tree(proc)
        # Own readers rather than communicate(): on Windows a communicate()
        # that times out raises without the output read so far, so an orphan
        # still holding the pipes after the kill took everything printed.
        out: list[bytes] = []
        err: list[bytes] = []
        readers = [threading.Thread(target=_drain, args=(stream, sink), daemon=True)
                   for stream, sink in ((proc.stdout, out), (proc.stderr, err))]
        for reader in readers:
            reader.start()
        timed_out = False
        try:
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
            _kill_tree(proc)
        # Bounded, one deadline for both: a process outside the tree may hold
        # the pipes open for good.
        deadline = time.monotonic() + 5
        for reader in readers:
            reader.join(timeout=max(0.0, deadline - time.monotonic()))
        return {"exit": None if timed_out else proc.returncode, "timed_out": timed_out,
                "stdout": _text(out), "stderr": _text(err)}

    async def _run_raw(self, args: list[str], timeout: float) -> dict[str, Any]:
        """``_run_binary`` in a thread; a cancelled call kills the process."""
        started: list[subprocess.Popen | None] = []
        try:
            return await asyncio.to_thread(self._run_binary, args, timeout, started)
        except asyncio.CancelledError:
            # The thread cannot be cancelled; the process can. Without this a
            # stopped call left the run going until its timeout.
            # Not waited for: this runs on the event loop.
            started.append(None)
            for proc in [p for p in started if p is not None]:
                _kill_tree(proc, wait_s=0)
            raise

    async def _godot_run(self, args: list[str], timeout: float | None = None) -> dict[str, Any]:
        timeout = timeout or self._long_timeout
        raw = await self._run_raw(args, timeout)
        blocks, rest = split_godot_stderr(raw["stderr"])
        errors = dedupe_load_failures(blocks)
        return {
            "exit": raw["exit"],
            "timed_out": raw["timed_out"],
            "timeout": timeout,
            "output": _clean_stdout(raw["stdout"]),
            "errors": [e for e in errors
                       if "WARNING" not in e["kind"] and not _is_addon_noise(e)],
            "warnings": [e for e in errors
                         if "WARNING" in e["kind"] or _is_addon_noise(e)],
            # stderr the block parser did not consume: crash backtraces,
            # printerr(), anything unprefixed. Never silently dropped.
            "stderr": "\n".join(rest),
        }
