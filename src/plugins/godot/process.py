"""The Godot child process: read its pipes with a cap, kill its whole tree."""

from __future__ import annotations

import subprocess
from typing import Any

import psutil

#: Same budget as the blender plugin: a scene tree or a log dump is unbounded.
#: The most output one run keeps per stream in memory (see _drain).
DRAIN_CAP_BYTES = 8 * 1024 * 1024


def _kill_tree(proc: subprocess.Popen, wait_s: float = 5) -> None:
    """The process and everything it started, and back once they are gone
    (at most ``wait_s``). Only while the Popen is not reaped: after that its
    pid may already belong to another process."""
    if proc.returncode is not None:
        return
    try:
        children = psutil.Process(proc.pid).children(recursive=True)
    except psutil.Error:
        children = []
    for p in children:
        try:
            p.kill()
        except psutil.Error:
            pass
    try:
        proc.kill()
    except OSError:
        pass
    # The root through the Popen, not wait_procs: psutil would reap it behind
    # the Popen's back (POSIX), returncode would stay None and the guard above
    # would no longer hold.
    try:
        proc.wait(timeout=wait_s)
    except subprocess.TimeoutExpired:
        pass
    psutil.wait_procs(children, timeout=wait_s)


def _drain(stream: Any, sink: list[bytes], cap: int = 0) -> None:
    # read1: what is there now, so a pipe that never closes still leaves its
    # output in the sink (a text read(n) holds it until n chars or EOF).
    # At most `cap` bytes are kept (DRAIN_CAP_BYTES): the first half and the
    # latest half, the middle dropped once -- a game printing in a loop until
    # the timeout grew the sink without bound.
    cap = cap or DRAIN_CAP_BYTES
    head, size, cut = 0, 0, False
    for chunk in iter(lambda: stream.read1(65536), b""):
        sink.append(chunk)
        size += len(chunk)
        if not cut and size <= cap // 2:
            head = len(sink)
            continue
        while size > cap and len(sink) > head + 1:
            if not cut:
                sink.insert(head, b"\n... [output cut: too long] ...\n")
                head, cut = head + 1, True
            size -= len(sink.pop(head))


def _text(chunks: list[bytes]) -> str:
    return b"".join(chunks).decode("utf-8", "replace").replace("\r\n", "\n")


