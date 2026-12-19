"""Claude Code's command line: the tools per mode, the shell rules and the secrets they keep out, its
login, the gateway server's name (both CLIs), and how a task and its attachments reach it."""
from __future__ import annotations

import json
import os
import re
import shutil
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from agent_system.utils import path_sandbox

# Planning reads; editing also writes. --tools is always explicit: under
# --restricted the list still held Artifact, SendMessage, PushNotification and
# more (M-CC-6), and naming exactly these left exactly these (M-CC-9).
PLAN_TOOLS = ("Read", "Glob", "Grep")


EDIT_TOOLS = ("Read", "Edit", "Write", "Glob", "Grep")


# A workdir with web: Claude Code's own search and page reader. Headless, each needs approval like
# an MCP server's tools; measured on 2.1.285 under --restricted: searched and read, nothing refused.
WEB_TOOLS = ("WebSearch", "WebFetch")


# The shell tool may not run these itself, whatever allowed_commands says. A
# program an allowed command starts is no tool call and is not checked.
DENIED_COMMANDS = ("git push", "git remote", "git config", "git worktree")


def find_claude(command: str) -> Optional[list[str]]:
    """The executable to start, or None. npm's claude.cmd would run it through
    cmd.exe, which parses the arguments by its own rules; the executable it
    calls sits beside it."""
    found = shutil.which(command or "claude")
    if found and os.name == "nt" and found.lower().endswith((".cmd", ".bat")):
        exe = Path(found).parent / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
        return [str(exe)] if exe.is_file() else None
    return [found] if found else None


def shell_tool() -> str:
    """Claude Code's shell tool here: on Windows it offers PowerShell, and a
    Bash named in --tools does not appear (M-CC-9)."""
    return "PowerShell" if os.name == "nt" else "Bash"


def secret_rules() -> list[str]:
    """Deny rules for the installation's private files (path_sandbox.private_places: config/*.env, the user store,
    the sessions and their archive, the message debugger's store; path_sandbox.private_files: paths.secrets_file):
    a worktree holds no copy (they are git-ignored), but the read tools reach outside it. Claude
    Code writes an absolute path as //<path>, a Windows drive as /c/ (its permission docs); Read
    covers the read tools, Edit the writing ones."""
    def spelled(path: Path) -> str:
        text = path.resolve().as_posix()
        return f"/{text[0].lower()}{text[2:]}" if re.match(r"^[A-Za-z]:/", text) else text

    secrets, users_db, folders = path_sandbox.private_places()
    patterns = [f"{spelled(secrets)}/*.env", f"{spelled(users_db)}*", *(f"{spelled(folder)}/**" for folder in folders),
                *(spelled(file) for file in path_sandbox.private_files())]
    return [f"{tool}(/{pattern})" for pattern in patterns for tool in ("Read", "Edit")]


def build_command(exe: list[str], *, mode: str, mcp_config: Path, allowed_commands: Iterable[str] = (),
                  mcp_servers: Optional[Mapping[str, Iterable[str]]] = None, model: str = "", resume: str = "",
                  rules: Optional[Path] = None, json_schema: Optional[dict] = None, web: bool = False,
                  effort: str = "", web_with_shell: bool = False, files: bool = True,
                  stream_input: bool = False) -> list[str]:
    """The whole command line. The task goes in on stdin, so nothing the model
    wrote becomes an argument but json_schema; resume is a session id this
    plugin read, mcp_servers the operator's names, each with the tools its
    entry blocks. web: the workdir's runs search and read the web (WEB_TOOLS), in either mode, and
    get no shell: a page can tell the model what to do, and a file it wrote and an allowed command
    would run it -- unless the operator accepts that (web_with_shell, the instance's setting). What the
    worktree shows can still leave in a URL WebFetch calls. files=False: a run in a room (claude_input) gets no
    file tool and no shell -- others work in the same folder -- and takes its task as stream-json.
    stream_input=True: also send stdin as stream-json (e.g. when attaching image blocks to a worktree run)."""
    file_tools = (PLAN_TOOLS if mode == "plan" else EDIT_TOOLS) if files else ()
    tools = [*file_tools, *(WEB_TOOLS if web else ())]
    cmd = [*exe, "-p", "--output-format", "stream-json", "--verbose", "--restricted",
           "--strict-mcp-config", "--mcp-config", str(mcp_config),
           "--permission-mode", "plan" if mode == "plan" else "acceptEdits"]
    if not files or stream_input:
        cmd += ["--input-format", "stream-json"]
    commands = ([c for c in allowed_commands if c] if files and mode != "plan" and (web_with_shell or not web)
                else [])
    servers = (mcp_servers or {}) if mode != "plan" else {}
    shell = shell_tool()
    # Headless, a command nobody approved is refused (M-CC-9): the shell runs
    # exactly these, never the denied ones. An MCP server's tools need the same
    # approval (M-CC-10). --tools does not limit them; plan mode loads no server.
    allowed = [*(f"{shell}({c})" for c in commands), *(f"mcp__{s}" for s in servers), *(WEB_TOOLS if web else ())]
    # A tool the server's entry blocks stays refused, as the MCP client refuses it: a deny rule wins over
    # every allow rule. Claude Code names it mcp__<server>__<tool>, any other character than A-Z a-z 0-9 _ -
    # replaced by _ (its MCP docs) -- so the name is one value, too.
    denied = [*(f"{shell}({c}:*)" for c in DENIED_COMMANDS if commands),
              *(f"mcp__{s}__{re.sub(r'[^A-Za-z0-9_-]', '_', str(t))}"
                for s, blocked in servers.items() for t in blocked),
              *secret_rules()]
    # Variadic: each value list runs to the next flag, and one always follows.
    if allowed:
        cmd += ["--allowedTools", *allowed]
    if denied:
        cmd += ["--disallowedTools", *denied]
    if commands:
        tools.append(shell)
    cmd += ["--tools", ",".join(tools)]
    if isinstance(json_schema, dict):
        # The model's schema, as one value: the JSON of a dict starts with "{",
        # so it is never read as a flag. NaN is no JSON.
        cmd += ["--json-schema", json.dumps(json_schema, allow_nan=False)]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    if resume:
        cmd += ["--resume", resume]
    if rules is not None:
        # --restricted leaves the project's CLAUDE.md unread; appended, it is read (M-CC-9).
        cmd += ["--append-system-prompt-file", str(rules)]
    return cmd


# The MCP server a run's gateway grant is reached by (both CLIs). agy calls a server's tools headless only with an
# allow rule (measured 1.4.8); only the file agy_gateway writes names this one -- a repository's is refused.
GATEWAY_SERVER = "gateway"


# Image MIME types accepted natively by Claude Code's stream-json Anthropic image blocks.
CLAUDE_IMAGE_MIMES = frozenset({"image/jpeg", "image/png", "image/gif", "image/webp"})


# The largest image the Anthropic API takes: a larger one would fail the whole run, so it is named instead.
CLAUDE_IMAGE_MAX_BYTES = 5 * 1024 * 1024


def claude_login_unwritable(env: Mapping[str, str]) -> list[str]:
    """Where Claude Code keeps its login and could not write it under *env* -- its config folder (CLAUDE_CONFIG_DIR,
    else ~/.claude) and, without that variable, ~/.claude.json, which it keeps writing as it runs. The renewed access
    token goes into the folder (.credentials.json); unwritable, every login holds only until the token expires
    (8 h), then each run fails with 401 and its caller falls back -- measured on a server whose service unit made
    the home read-only. A long-lived token (CLAUDE_CODE_OAUTH_TOKEN) is renewed by nobody: nothing to write. No
    home to be found: nothing said -- the check is a warning, never what keeps an instance from starting."""
    if env.get("CLAUDE_CODE_OAUTH_TOKEN"):
        return []
    try:
        home = Path(env.get("HOME") or env.get("USERPROFILE") or Path.home())
    except (RuntimeError, OSError):  # no HOME and no passwd entry for the uid
        return []
    configured = env.get("CLAUDE_CONFIG_DIR")
    paths = [Path(configured)] if configured else [home / ".claude", home / ".claude.json"]
    # One that is not there yet is written into its folder.
    return [str(path) for path in paths if not os.access(path if path.exists() else path.parent, os.W_OK)]


def claude_note(tools: Sequence[str]) -> str:
    """What a Claude Code run with tools on the gateway reads before its task: the names it calls them by. The task
    names a tool as its agent knows it (an agent's prompt, an llm_coding_cli conversation: ``terminal_execute``);
    Claude Code has it as ``mcp__gateway__terminal_execute``, and refuses a call by the plain name as no such tool --
    measured: 6 of 60 runs with a gateway called tools so, some by a shorter name they guessed (2026-11-26).

    *tools*: the grant's tool names under the run's bindings; empty -- no names found -- no note."""
    if not tools:
        return ""
    names = ", ".join(f"mcp__{GATEWAY_SERVER}__{re.sub(r'[^A-Za-z0-9_-]', '_', str(t))}" for t in tools)
    return (f"The tools of your MCP server `{GATEWAY_SERVER}` are called by their full names: {names}. Called by "
            "the name alone the task may give it, such a tool is not found.\n\n")


def claude_input(blocks: Sequence[str], images: Sequence[Mapping[str, str]] = ()) -> str:
    """The task as the one stdin message of Claude Code's stream-json input, a text block for each part -- for a run
    without files, in its workdir's room, or any run with attached image blocks. Measured 2026-11-06 on 2.1.x, each
    against the subscription:
    - Claude Code writes the working directory and the git status (branch, commits, files) into its system prompt,
      ahead of the task: the same task in another folder, on another branch or after a commit read only Claude
      Code's own part from the cache. A run in a worktree of its own shares no prefix with any other; a room is the
      same folder and repository for every run. includeGitInstructions would leave the git part out, but
      --restricted leaves --settings unread.
    - The API caches at a block's end: a task that begins with a whole earlier task reads it back only when that
      part is a block of its own. The same text as one block was written anew, plain stdin text matched no block."""
    content: list[dict[str, Any]] = [{"type": "text", "text": block} for block in blocks if block]
    for image in images:
        media_type, data = str(image.get("media_type") or ""), str(image.get("data") or "")
        if media_type and data:
            content.append({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": data}})
    return json.dumps({"type": "user", "message": {"role": "user", "content": content}}, ensure_ascii=False) + "\n"
