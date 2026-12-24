"""What the tests of calls that name no paths share: a stand-in shell on the rig, git, links, and a picture of a
folder that shows a link as a link."""
from __future__ import annotations

import asyncio
import os
import subprocess
from pathlib import Path
from typing import Any, Callable, Dict, List

from agent_system.config.models import AgentSystemConfig, ToolServerConfig
from agent_system.tools.base import ToolServer
from agent_system.utils.path_sandbox import is_link
from file_rewind_rig import Rig, call


class Shell(ToolServer):
    """A server of type ``kind`` with one tool, whose calls run the Python functions handed over, one each. What a
    function returns is the call's result (nothing: success)."""

    def __init__(self, kind: str = "terminal", tool: str = "execute"):
        super().__init__("shell", AgentSystemConfig(), ToolServerConfig(type=kind, enabled=True))
        self.commands: List[Callable[[], Any]] = []
        self._tool = f"shell_{tool}"
        setattr(self, self._tool, self._run)

    def get_tools(self):
        return [{"type": "function", "function": {"name": self._tool, "description": "Run.",
                                                  "parameters": {"type": "object", "properties": {}}}}]

    async def _run(self, params):
        result = self.commands.pop(0)()
        if asyncio.iscoroutine(result):
            result = await result
        return result if isinstance(result, dict) else {"status": "success"}


def shell_of(rig: Rig, kind: str = "terminal", tool: str = "execute") -> Shell:
    if "shell" not in rig.registry.list():
        rig.registry.register("shell", Shell(kind, tool))
    return rig.registry.get("shell")


def agent_of(rig: Rig):
    return rig.agent("with_shell", allowed=["fs/*", "shell/*"])


async def run(rig: Rig, *commands: Callable[[], Any], question: str = "build", **turn: Any):
    """One turn with a step of ``commands``, side by side."""
    shell = shell_of(rig)
    shell.commands.extend(commands)
    return await rig.turn(question, [call(shell._tool) for _ in commands], agent=agent_of(rig), **turn)


async def listing(rig: Rig) -> List[Dict[str, Any]]:
    return (await rig.checkpoints(agent=agent_of(rig)))["checkpoints"]


async def rewind(rig: Rig, **kwargs: Any) -> Dict[str, Any]:
    return await rig.rewind(agent=agent_of(rig), **kwargs)


def counted(entries: List[Dict[str, Any]]) -> List[str]:
    return [u["tool"] for entry in entries for u in entry["untracked"]]


def changed(entries: List[Dict[str, Any]]) -> Dict[str, str]:
    return {Path(f["path"]).name: f["change"] for entry in entries for f in entry["files"]}


def git(work: Path, *args: str) -> str:
    done = subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *args], cwd=work,
                          capture_output=True, check=True)
    return done.stdout.decode()


def repository(work: Path) -> None:
    git(work, "init", "-q")
    git(work, "config", "core.autocrlf", "false")


def committed(work: Path) -> None:
    git(work, "add", "-A")
    git(work, "commit", "-qm", "first")


def folder_link(target: Path, link: Path) -> None:
    """A link to a folder: a symlink, on Windows a junction, which needs no right."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(target), str(link))
    else:
        os.symlink(target, link)


def leads_to(link: Path) -> Path:
    return Path(os.path.realpath(link))


def picture(root: Path) -> Dict[str, Any]:
    """Every entry under ``root`` but git's data, no link entered: relative path -> bytes, "<dir>" or where a link
    leads."""
    found: Dict[str, Any] = {}
    waiting = [root]
    while waiting:
        for path in waiting.pop().iterdir():
            name = path.relative_to(root).as_posix()
            if is_link(path):
                found[name] = ("link", str(leads_to(path)))
            elif path.name == ".git":
                continue
            elif path.is_dir():
                found[name] = "<dir>"
                waiting.append(path)
            else:
                found[name] = path.read_bytes()
    return found


def copies(rig: Rig) -> List[bytes]:
    """The bytes of every file the plugin keeps at this moment."""
    return [path.read_bytes() for path in rig.store.rglob("*") if path.is_file()]
