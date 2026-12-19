"""Claude Code -- or the Antigravity CLI (agy) -- as a child process: its
environment and its start. What the run is built from lives beside it:
cli_claude.py and cli_agy.py (the command lines, homes, gateway grants),
cli_stream.py (its stream, agy's read in Claude Code's shape), cli_quota.py
(the subscription's limits), git_worktree.py (the git worktree it works in).

Every flag here was measured on Claude Code 2.1.257, the MCP servers and
--json-schema on 2.1.285 (concept §2, M-CC-*). The
process runs detached and writes its stream into a file, so a run outlives
the ScarabHive process that started it -- an API restart, a one-shot
agent-cli run -- and whoever looks next finds its end on disk.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable

from agent_system import own_console
from agent_system.utils import proctree as _proctree

# A caller outside the plugin imports these from here.
from .cli_quota import probe_quota, quota_limit

__all__ = ["ENV_NAMES", "child_env", "kill_tree", "launch", "probe_quota", "process_start", "quota_limit"]

# What Claude Code needs to start and find its login. Everything else stays
# out, above all the keys config/secrets.env put into this process: an
# ANTHROPIC_API_KEY would even switch it from the subscription to the API.
ENV_NAMES = frozenset({
    "PATH", "PATHEXT", "SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "OS", "USERPROFILE",
    "HOMEDRIVE", "HOMEPATH", "HOME", "APPDATA", "LOCALAPPDATA", "PROGRAMDATA", "PROGRAMFILES",
    "PROGRAMFILES(X86)", "PROGRAMW6432", "COMMONPROGRAMFILES", "TEMP", "TMP", "TMPDIR", "USERNAME",
    "USERDOMAIN", "COMPUTERNAME", "USER", "LOGNAME", "SHELL", "LANG", "LC_ALL", "LC_CTYPE", "TERM",
    "TZ", "PROCESSOR_ARCHITECTURE", "NUMBER_OF_PROCESSORS", "PSMODULEPATH", "XDG_CONFIG_HOME",
    "XDG_RUNTIME_DIR", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "NODE_EXTRA_CA_CERTS",
    "CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"})


def child_env(extra: Iterable[str] = ()) -> dict[str, str]:
    names = ENV_NAMES | {n.upper() for n in extra}
    env = {k: v for k, v in os.environ.items() if k.upper() in names}
    # An allowed command such as `python -m pytest` runs this process's interpreter, with its packages --
    # not whichever Python the PATH it was started with finds first.
    key = next((k for k in env if k.upper() == "PATH"), "PATH")
    env[key] = os.pathsep.join(p for p in (str(Path(sys.executable).parent), env.get(key, "")) if p)
    return env


def launch(cmd: list[str], cwd: Path, env: dict, stdin: Path, stdout: Path, stderr: Path) -> subprocess.Popen:
    """Started in a group of its own, without a window, so neither Ctrl+C in
    ScarabHive's console nor its end takes the run along."""
    if os.name == "nt":
        options: dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    else:
        options = {"start_new_session": True}
    with open(stdin, "rb") as task, open(stdout, "wb") as out, open(stderr, "wb") as err:
        # out of the job an API on a console of its own dies with (own_console)
        return own_console.popen_outliving(cmd, cwd=cwd, env=env, stdin=task, stdout=out, stderr=err, **options)


# One implementation in the core (agent_system.utils.proctree); the names stay
# here for the server and the tests.
process_start = _proctree.process_start
kill_tree = _proctree.kill_tree
