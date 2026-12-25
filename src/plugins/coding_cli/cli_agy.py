"""The Antigravity CLI (agy): its command line, the home and settings a run reads, the gateway grant,
the workspace roots it may not be handed, attached media, and its usage readout."""
from __future__ import annotations

import contextlib
import json
import mimetypes
import os
import re
import shlex
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional, Sequence

from agent_system.utils.io import atomic_write_json
from agent_system.utils.media_types import extension_of, plain_mime
from agent_system.utils.timeutil import parse_iso_utc

from .cli_claude import GATEWAY_SERVER


def find_agy(command: str) -> Optional[list[str]]:
    """The Antigravity CLI to start, or None. Its installer places a native executable; a .cmd or .bat would run
    it through cmd.exe, which parses the arguments -- json_schema among them -- by its own rules."""
    found = shutil.which(command or "agy")
    return [found] if found and not (os.name == "nt" and found.lower().endswith((".cmd", ".bat"))) else None


# The Antigravity CLI (agy), measured on 1.4.8, 2026-10-27. Headless it refuses whatever needs an approval and
# reports it as denied_actions: every shell command, every file outside the workspace (its working directory);
# accept-edits lets it write files inside, plan only read them. Its web search needs no approval and no setting
# switched it off (disabledTools, excludeTools, toolPermission strict): an instance takes only web workdirs.
# It has no allow list for single commands and loads no MCP server of the operator's here. All of this holds for
# the settings agy_home pins; the user's own (an auto-approval, an MCP server, memories) stay out of a run.
# --effort works with a model id without its level (gemini-3.8-flash); with one that names it
# (gemini-3.8-flash-medium) agy refuses the run -- the server drops such an effort.
def build_agy_command(exe: list[str], *, mode: str, model: str = "", resume: str = "",
                      json_schema: Optional[dict] = None, effort: str = "") -> list[str]:
    """The whole agy command line; the task goes in on stdin (agy_input), as Claude Code's does."""
    cmd = [*exe, "--output-format", "stream-json", "--input-format", "stream-json", "--disable-slash-commands",
           "--mode", "plan" if mode == "plan" else "accept-edits"]
    if isinstance(json_schema, dict):
        cmd += ["--json-schema", json.dumps(json_schema, allow_nan=False)]
    if model:
        cmd += ["--model", model]
    if effort:
        cmd += ["--effort", effort]
    if resume:
        cmd += ["--conversation", resume]
    # Last and empty: --print takes the next word as its prompt, a flag too.
    return [*cmd, "--print="]


# The settings an agy run reads: its home is this folder, not the user's (agy_home). The permission preset stays
# agy's default (request-review; agy writes a default it finds back as nothing). agy runs the hooks, plugins and MCP
# servers a workspace's customization roots name, hooks without asking (measured 1.4.8: a command hook in
# hooks.json ran at the session start, from each of the four roots), and an edit run may write its worktree -- so it
# may write no root (a deny rule holds in every mode, measured), and a run does not start on a worktree that
# carries such a file (agy_unsafe).
AGY_ROOTS = (".agents", "_agents", ".agent", "_agent")


AGY_SETTINGS = {"permissions": {"allow": [f"mcp({GATEWAY_SERVER}/*)"],
                                "deny": [f"write_file({root}/)" for root in AGY_ROOTS]}}
# What agy loads from a root and would run: a repository or an earlier run may not hand it a run.
AGY_UNSAFE = ("hooks.json", "plugins", "mcp_config.json")
# agy's own switch for its background updater (the binary says "Auto-update disabled via environment variable").
AGY_NO_UPDATER = "AGY_CLI_DISABLE_AUTO_UPDATE"
# When agy last looked for an update, as the file's time: a run in a home where it is missing or old starts the
# updater, whatever AGY_NO_UPDATER says (measured 1.5.16, 2026-11-25).
AGY_LAST_CHECK = "last_check.timestamp"
# What agy keeps of all conversations in one file -- titles, previews, the last one of each folder -- so its time says
# nothing about one of them. Without these a conversation is resumed all the same, and agy makes them anew (measured
# 1.6.1, 2026-12-21).
AGY_INDEXES = frozenset({"conversation_summaries.db", "jetbox_summaries_proto.pb", "last_conversations.json",
                         "conversation_metadata.json"})
# Claude Code's own variables: its login token goes to no other program.
CLAUDE_ONLY_ENV = frozenset({"CLAUDE_CONFIG_DIR", "CLAUDE_CODE_OAUTH_TOKEN"})


# Temporary directory inside an agy worktree for attached images/audio; removed before commit.
AGY_MEDIA_DIR = ".coding_cli_media"


# Patterns agy writes to stderr, stdout, or an error result when no Google sign-in exists in its HOME.
_UNAUTHENTICATED = re.compile(
    r"(?i)(not\s+(logged|signed)\s+in|not\s+authenticated|(please|must)\s+(sign|log)\s+in|"
    r"please\s+authenticate|auth(?:entication)?\s+(required|failed|error)|"
    r"(login|sign[\s-]?in)\s+(required|failed|error)|failed\s+to\s+authenticate|"
    r"unauthenticated|no\s+.*credentials?\s+found|missing\s+.*credentials?|"
    r"no\s+active\s+account|failed\s+to\s+get\s+(?:access\s+)?token|"
    r"no\s+(?:refresh|access|oauth)\s+token|sign[\s-]?in\s+with\s+google|interactive\s+login|"
    r"run\s+[`'\"]?agy\b.*(login|auth|sign))"
)


def sign_in_command(home: Path, command: Optional[Sequence[str]] = None, windows: bool = os.name == "nt") -> str:
    """Exact interactive command to sign agy in: into *home*, once per user; on Windows into the credential store."""
    if windows:
        return subprocess.list2cmdline(command or ["agy"])
    exe = " ".join(shlex.quote(part) for part in command) if command else "agy"
    return f"HOME={shlex.quote(str(home.resolve()))} {exe}"


def is_unauthenticated(text: str) -> bool:
    """Whether *text* (agy stderr or error result) indicates a missing agy sign-in."""
    return bool(text and _UNAUTHENTICATED.search(text))


def sign_in_note(home: Path, command: Optional[Sequence[str]] = None, windows: bool = os.name == "nt") -> str:
    """Actionable failure note naming the exact sign-in command for *home*."""
    missing = "is not signed in" if windows else f"has no sign-in in {home.resolve()}"
    return f"Antigravity CLI (agy) {missing}; sign in once with: {sign_in_command(home, command, windows)}"


def agy_home(root: Path, env: dict) -> None:
    """Points env's home at `root`, holding the settings an agy run is measured under (AGY_SETTINGS) and nothing
    of the user's -- their permission presets, MCP servers and memories live in their own home. The login is not
    there: on Windows agy finds it in the credential store (measured, 1.4.8).

    The home is given resolved: agy reads its own files (the schemas of a gateway's tools) through a path it
    resolves, and a home reached over a symlink made them files outside the run -- refused, and the run never
    reached the gateway (measured 1.4.10, 2026-10-29)."""
    root = root.resolve()
    settings = root / ".gemini" / "antigravity-cli" / "settings.json"
    settings.parent.mkdir(parents=True, exist_ok=True)
    try:
        current = json.loads(settings.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        current = None
    # Rewritten only when it holds anything else -- in one step, while parallel runs start: a truncated file is no
    # settings at all.
    if current != AGY_SETTINGS:
        atomic_write_json(settings, AGY_SETTINGS)
    for key in [k for k in env if k.upper() in CLAUDE_ONLY_ENV | {"HOME", "USERPROFILE", "HOMEDRIVE", "HOMEPATH"}]:
        del env[key]
    env["HOME"] = str(root)
    if os.name == "nt":
        env["USERPROFILE"] = str(root)
        # agy starts its updater detached, without a console; the `agy --version` it runs then gets one of its
        # own, and a terminal window flashes up on the desktop (measured 2026-11-16). Since 1.5 the variable no
        # longer keeps the updater from starting: what does is a last check that is never old, so it is made
        # now before every run (measured 1.5.16: missing or 3 days old, the updater started; touched, it did not).
        # The user's own agy keeps updating itself; an instance whose env sets the variable to 0 wants updates.
        if env.setdefault(AGY_NO_UPDATER, "1") != "0":
            (settings.parent / AGY_LAST_CHECK).touch()


def agy_unsafe(worktree: Path) -> list[str]:
    """What in `worktree` agy would load and run (AGY_UNSAFE in an AGY_ROOTS folder): a run must not start on it.
    Names are compared without case -- a Windows file system finds .AGENTS/ as .agents/."""
    return sorted(f"{root.name}/{item.name}" for root in worktree.iterdir()
                  if root.name.lower() in AGY_ROOTS and root.is_dir()
                  for item in root.iterdir() if item.name.lower() in AGY_UNSAFE)


def agy_gateway(worktree: Path, url: str, token: Optional[str], eager: Sequence[str] = ()) -> None:
    """Writes (token) or removes (None) the MCP file through which an agy run reaches its gateway grant. The token
    stands in it as it is: agy expands no ${VAR} in a header (measured 1.4.8). Written after agy_unsafe looked,
    removed before the run's commit.

    *eager*: the grant's tool names, registered up front. agy loads MCP tools lazily by default: the model gets their
    names and is to read each schema from a file first, which it does not -- it guessed the parameters and learned
    them from the refusals, about one call in ten on a server. Eager, they are declarations with their parameters
    (measured 1.4.x, 2026-11-11). Only exact names: a pattern (``file_ops_*``) leaves the tools lazy, a name the server
    does not list is passed over without a word."""
    path = worktree / AGY_ROOTS[0] / "mcp_config.json"
    if token is None:
        path.unlink(missing_ok=True)
        with contextlib.suppress(OSError):
            path.parent.rmdir()         # only when nothing else is in it
        return
    path.parent.mkdir(exist_ok=True)
    server: dict[str, Any] = {"serverUrl": url, "headers": {"Authorization": f"Bearer {token}"}}
    if eager:
        server["tools"] = {name: {"eager": True} for name in eager}
    path.write_text(json.dumps({"mcpServers": {GATEWAY_SERVER: server}}), encoding="utf-8")


def agy_note(tools: Optional[Iterable[str]] = None, eager: Sequence[str] = (), task_tool: str = "",
             lazy_schemas: Optional[Mapping[str, tuple[str, dict[str, Any]]]] = None,
             describe_tool: str = "") -> str:
    """What every agy run reads before its task. A headless run has no shell: a command it runs (to list a folder,
    `git status`) is refused and the run ends without an answer -- measured with and without a gateway (1 of 30
    runs with one; 3 of 8 of a tool-less answering agent without, 2026-10-29).

    *tools*: those of the run's gateway grant. A task that names them is read as naming agy's own file tools, and
    those a headless run is refused for a file outside its workspace. A task on a file outside the workspace that
    named no tool: with the note every run took the gateway, without it every run its own tools (measured 1.4.9,
    2026-10-29). Inside the working directory its own tools stay the ones to use.

    *eager*: the grant's tool names as agy_gateway registered them up front: the model calls each as
    mcp_<server>_<name>, its parameters declared (measured 2026-11-11). Without them agy offers the tools lazily,
    only through its call_mcp_tool.

    *task_tool*: a run-scoped local tool on the gateway (e.g. ``read_task_part``) used to read outsourced parts of
    an oversized task; always registered eager.

    *lazy_schemas* / *describe_tool*: tools intentionally deferred to lazy loading when the agent's full schema set
    exceeds agy's ~58-60 KB global eager budget, shown with compact parameter/enum signatures and a gateway lookup
    tool for full documentation."""
    if not tools:
        if task_tool:
            return (f"You have the MCP tool mcp_{GATEWAY_SERVER}_{task_tool} on the server `{GATEWAY_SERVER}` to "
                    "read outsourced parts of this task. You have no shell: a command is refused. Work from the "
                    "task and your file tools.\n\n")
        return "You have no shell: a command is refused. Work from the task and your file tools.\n\n"
    if lazy_schemas and not eager:
        from . import tool_schemas

        extra = f" You also have mcp_{GATEWAY_SERVER}_{task_tool} to read outsourced parts of this task." if task_tool else ""
        base = (f"Besides your own tools you have MCP tools on the server `{GATEWAY_SERVER}`.{extra} "
                "For files outside your working directory use them: your own file tools "
                "(read_file, write_file, edit_file, ...) are refused there. "
                "You have no shell: a command is refused, so look at folders and files with these tools too.\n\n")
        return base + tool_schemas.lazy_note(lazy_schemas, describe_tool, server=GATEWAY_SERVER)
    if task_tool:
        if eager:
            all_eager = [*eager, *([task_tool] if task_tool not in eager else ())]
            reach = f"Call each directly as {', '.join(f'mcp_{GATEWAY_SERVER}_{name}' for name in all_eager)}."
            shown = all_eager
        else:
            reach = (f"Call {task_tool} directly as mcp_{GATEWAY_SERVER}_{task_tool}; reach the others through "
                     f"call_mcp_tool (server `{GATEWAY_SERVER}`).")
            shown = [*tools, task_tool]
    else:
        reach = (f"Call each directly as {', '.join(f'mcp_{GATEWAY_SERVER}_{name}' for name in eager)}."
                 if eager else f"You reach them only through call_mcp_tool (server `{GATEWAY_SERVER}`).")
        shown = list(eager or tools)
    base = (f"Besides your own tools you have the MCP tools of the server `{GATEWAY_SERVER}`: "
            f"{', '.join(shown)}. {reach} For files outside your working "
            "directory use them: your own file tools (read_file, write_file, edit_file, ...) are refused there. "
            "You have no shell: a command is refused, so look at folders and files with these tools too.\n\n")
    if lazy_schemas:
        from . import tool_schemas

        base += tool_schemas.lazy_note(lazy_schemas, describe_tool, server=GATEWAY_SERVER)
    return base


def agy_media_filename(index: int, mime_type: str, name: str = "") -> str:
    """Safe filename for a media attachment staged inside an agy worktree."""
    ext = extension_of(mime_type)
    if not ext:
        guessed = mimetypes.guess_extension(plain_mime(mime_type)) or ""
        ext = guessed if re.fullmatch(r"\.[A-Za-z0-9]{1,8}", guessed) else ".bin"
    raw_stem = Path(name).stem if name else ""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", raw_stem).strip("_")[:40] or "media"
    return f"{index:02d}_{stem}{ext}"


def agy_write_media(worktree: Path, media_dir: str, files: Sequence[tuple[str, bytes]]) -> Path:
    """Write staged media attachments into ``worktree / media_dir`` for agy's ``read_file`` tool."""
    if not media_dir.startswith(f"{AGY_MEDIA_DIR}/"):
        raise ValueError(f"unexpected media_dir: {media_dir!r}")
    root = worktree.resolve()
    target = (worktree / media_dir).resolve()
    target.relative_to(root)
    target.mkdir(parents=True, exist_ok=True)
    for filename, payload in files:
        dest = (target / Path(filename).name).resolve()
        dest.relative_to(target)
        dest.write_bytes(payload)
    return target


def agy_remove_media(worktree: Path, media_dir: str) -> None:
    """Remove a run's staged media folder (and the empty ``.coding_cli_media`` parent) before commit."""
    if not media_dir.startswith(f"{AGY_MEDIA_DIR}/"):
        return
    root = worktree.resolve()
    target = (worktree / media_dir).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return
    if target.exists():
        shutil.rmtree(target)
    parent = worktree / AGY_MEDIA_DIR
    with contextlib.suppress(OSError):
        parent.rmdir()


def agy_input(task: str) -> str:
    """The task as the one stdin message agy's stream-json input takes."""
    return json.dumps({"event": "user", "message": {"role": "user", "content": task}}, ensure_ascii=False) + "\n"


def agy_usage_command(exe: list[str]) -> list[str]:
    """agy's own report of the subscription: one tab-separated line per window -- its model group, the window, the
    share REMAINING, the reset in UTC (measured 2026-12-14: "Gemini Models<TAB>Five Hour Limit Remaining<TAB>77%
    <TAB>2026-12-15T00:07:21Z"). It asks no model."""
    return [*exe, "--print", "/usage"]


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")


def parse_agy_usage(text: str) -> Optional[dict]:
    """agy's /usage lines as the state quota_limit and windows read: {"unifiedWindows": {"<group>:<window>":
    {utilization, resetsAt, group}}}, e.g. "gemini_models:five_hour" -- utilization is what does not remain. None
    when no line reads as a window."""
    found: dict[str, dict] = {}
    for line in text.splitlines():
        cells = [cell.strip() for cell in line.split("\t")]
        if len(cells) != 4:
            continue
        group, window, remaining, resets = cells
        share = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", remaining)
        resets_at = parse_iso_utc(resets)
        if resets_at is None or not share or not group or not window:
            continue
        window = re.sub(r"(?i)\s*limit\s+remaining\s*$", "", window)
        name = f"{_slug(group)}:{_slug(window)}"
        found[name] = {"utilization": max(0.0, min(1.0, (100 - float(share[1])) / 100)),
                       "resetsAt": resets_at.timestamp(), "group": group}
    return {"unifiedWindows": found} if found else None


def agy_model_windows(state: Any, model: str) -> Any:
    """Only the windows of the model group `model` runs on -- a group whose name holds the model's first word
    ("gemini-4-neon-medium" in "Gemini Models", "claude-opus-5-5-high" in "Claude and GPT models"): a full window of
    the other group does not hold its run back. No model, or one no group names: every window counts."""
    found = state.get("unifiedWindows") if isinstance(state, dict) else None
    head = re.split(r"[^a-z0-9]+", (model or "").lower())[0]
    if not head or not isinstance(found, dict):
        return state
    own = {name: w for name, w in found.items()
           if isinstance(w, dict) and head in re.split(r"[^a-z0-9]+", str(w.get("group") or "").lower())}
    return {**state, "unifiedWindows": own} if own else state


def probe_agy_usage(exe: list[str], cwd: Path, env: dict, timeout: float) -> Optional[dict]:
    """The subscription's state as agy reports it now (parse_agy_usage), under the environment the runs get; None
    when it gives none (measured on the server: /usage ran into its timeout once, at 99 %)."""
    options: dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
    try:
        done = subprocess.run(agy_usage_command(exe), stdin=subprocess.DEVNULL, capture_output=True, cwd=cwd,
                              env=env, timeout=timeout, **options)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_agy_usage(done.stdout.decode("utf-8", "replace"))
