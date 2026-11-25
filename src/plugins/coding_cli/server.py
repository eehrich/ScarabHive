"""coding_cli tool server: Claude Code as a coding tool for ScarabHive agents.

A run is one headless Claude Code process in a fresh git worktree of an
operator-listed repository:

* locked down: --restricted, no MCP servers but those the operator names per
  workdir, an explicit tool list, file tools confined to the worktree, a shell
  only for the operator's commands (run.py),
* on the operator's subscription: only listed users may start runs, and none
  starts while a subscription window is past the limit,
* its result is a branch: what the run changed is committed there, nothing is
  merged or pushed.

The process runs detached and streams into a file, so a run is on disk, not
in a process. Its owner -- the plugin instance that started it -- watches it
(progress, time limit, end), finalizes it and rings the session that asked to
be woken. Only when the owner is gone (a restart, a one-shot agent-cli run)
does another instance take the run over, found by its periodic sweep.
"""
from __future__ import annotations

import asyncio
import base64
import collections
import concurrent.futures
import contextlib
import contextvars
import functools
import glob
import hashlib
import io
import json
import logging
import os
import re
import secrets
import shutil
import stat
import subprocess
import sys
import threading
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional, Sequence

from agent_system.core.background_runs import BackgroundRun, keeps_sessions
from agent_system.utils.proctree import run_bounded
from agent_system.core.cancellation import CancellationToken, get_cancellation_manager
from agent_system.core.session_presence import alive, presence_for, wake_blocked, wake_session, woken_process
from agent_system.auth.agent_access import operator_account
from agent_system.paths import PROJECT_ROOT, data_path
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.servers.agent.components.tool_call_contract import FRAMEWORK_REQUEST_ID_KEYS
from plugins.mcp_client.auth import build_auth_headers
# The transport names the MCP client dials by ("streaming" is HTTP, "http+sse" SSE); stdio and a typo are not
# among them.
from plugins.mcp_client.connection import _SSE_ALIASES, _STREAMABLE_HTTP_ALIASES

from . import run as cli
from . import task_parts
from .live import LiveRun, agent_name

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)

# Runs, their streams and the worktrees: DATA_ROOT (tests set a tmp dir), else
# $CODING_CLI_DATA_ROOT, else data/coding_cli. Every started instance sweeps
# its root -- adopts the runs whose owner is gone, rings their wakes -- so a
# second process on the machine (an app a test starts) needs a root of its
# own, or it takes over the operator's runs and uses up their wakes.
DATA_ROOT: Optional[Path] = None
DATA_ROOT_ENV = "CODING_CLI_DATA_ROOT"
MAX_TASK_CHARS = 20_000
#: The most max_task_chars may be. A task goes in on stdin, so no command line bounds it; the real bound is
#: the model's context window (some 3.5 characters a token in prose, so 1M characters is about 290k tokens).
#: The cap only catches a runaway task; an instance sets its own limit below it.
MAX_TASK_CHARS_CAP = 1_000_000
# A json_schema as it stands on the command line, Windows quoting included (an
# escaped quote counts up to four times): the rest of the line stays far below
# Windows' 32,767 characters.
MAX_SCHEMA_CHARS = 20_000
#: The most tokens an agy task may have, estimated as agent_system's token_utils does. agy hands its model only
#: some 60k tokens of a task and cuts the MIDDLE out of a longer one, silently -- the run answers, without what
#: stood there (measured on a server: 241 of 697 runs of one caller over 200 kB, their first model input capped near
#: 60k; the estimate puts 150-200 kB at 46-59k, agy counted the same). A longer task is refused: its caller falls
#: back. An instance may set a lower bound (max_task_tokens), never a higher one. Claude Code takes the whole task.
AGY_MAX_TASK_TOKENS = 55_000
#: Below this much available memory no run starts: max_parallel counts one instance's runs, nothing counts their
#: sum, and a run holds about 300 MB. Refused like a full instance, so a caller's chain moves on; out of memory,
#: the kernel would kill the API and every run with it.
MIN_AVAILABLE_MEMORY_MB = 3_000
CAP_RESULT = 12_000
MAX_RESULT_CHARS_CAP = 200_000
CAP_STDERR = 600
CAP_HIDDEN = 50
LAST_ACTIONS = 12
POLL_S = 1.0
# How many tasks of a room a new one may begin with (_task_blocks): a verify pass follows its run within minutes.
RECENT_TASKS = 32
# How long a CLI may stay silent after its result event (counted from its last event) before it is ended: the
# answer is on disk. agy 1.4.10-1.4.11 (2026-10-29/30): 75 of 257 new conversations did not exit after their
# result, no resumed one (0 of 227); 74 of the 75 had no title stored, against 5 of 182 that exited -- it seems
# to wait at its exit for a title that never came. The rest exited within 1.4 s (99 %), at most 12.5 s; Claude
# Code's 34 runs within 1.5 s.
RESULT_GRACE_S = 20.0
# Finalizing takes a few git calls; a claim this old belongs to a dead process.
STALE_CLAIM_S = 300
# How long a watcher that lost the claim waits for the winner's end.
CLAIM_WAIT_S = 30
# A ring lease is written right after it is created; one still unreadable this
# long after was left by a process that died in between.
STALE_LEASE_S = 10
# How often a started instance looks for runs whose owner is gone and for rings that were lost.
SWEEP_S = 30

# Every instance of the plugin sweeps the same runs folder, all of them on the same beat (they start together), and the
# folder holds every file of every run ever made. Measured: 20 instances listing 67k entries at once, each listing
# handing the GIL back per entry and then filtering every name in Python -- they starved the event loop for seconds,
# and a thread with an open SQLite write transaction beside them, whose lock the other writers then waited out.
# Ended records by folder, names: the process's, shared by every instance (an ended run is ended for all of them).
_READ_ENDED: dict[str, set[str]] = {}
_listing_guard = threading.Lock()
# folder -> [listings started, (number, future) of the one under way or None]
_listings: dict[str, list] = {}


class _Listing:
    """The runs folder's records, wakes and views by name, sorted out once per listing for every caller."""

    def __init__(self, names: list[str]) -> None:
        self.records = frozenset(n for n in names if n.endswith(".json"))
        self.wakes = tuple(n for n in names if n.endswith(".wake"))
        self.views = tuple(n for n in names if n.endswith(".view"))


def _run_folder_listing(folder: Path) -> _Listing:
    """``folder`` listed no earlier than the call: a caller joins a listing only when it started after the caller
    arrived, and waits out an older one before starting its own -- a record saved before the call is always in it
    (run_task counts the runs going right after saving one). Callers arriving together share one listing, and
    nothing is kept between calls, so nothing goes stale. A folder that cannot be read has no names."""
    key = str(folder)
    with _listing_guard:
        state = _listings.setdefault(key, [0, None])
        arrived = state[0]
    while True:
        with _listing_guard:
            under_way = state[1]
            if under_way is None:
                state[0] += 1
                mine: Optional[concurrent.futures.Future] = concurrent.futures.Future()
                state[1] = (state[0], mine)
                joined = None
            else:
                mine, joined = None, under_way
        if joined is not None:
            number, future = joined
            if number > arrived:
                return future.result()
            with contextlib.suppress(Exception):
                future.result()              # older than this call: wait it out, then list or join anew
            continue
        assert mine is not None
        try:
            try:
                names = os.listdir(folder)
            except OSError:
                names = []
            listing = _Listing(names)
            mine.set_result(listing)
            return listing
        except BaseException as exc:
            mine.set_exception(exc)
            raise
        finally:
            with _listing_guard:
                state[1] = None


SAVE_ATTEMPTS = 40
# A refused run never reports, and only reports and this question write quota.json: a window that reset early kept
# refusing until its old reset (measured: the file far above what the subscription reported, the reset moved). A state
# older than this is asked anew (cli.probe_quota) -- by run_task when it would refuse, by the quota tool in any case
# -- at most once in that time across processes and instances (an answer moves quota.json, a question that got
# none marks quota.asked).
QUOTA_FRESH_S = 300
PROBE_TIMEOUT_S = 60
# Claude Code's --effort levels; agy takes the same (run.py, build_agy_command).
EFFORTS = ("low", "medium", "high", "xhigh", "max")
CLIS = ("claude", "antigravity")
# Run ids are made here; anything else the model passes never becomes a path.
_RUN_ID = re.compile(r"[0-9a-f]{12}")
_SESSION = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
# ScarabHive session ids name read marks.
_SESSION_KEY = re.compile(r"[A-Za-z0-9_-]{1,80}")
FINAL_STATES = ("done", "failed", "cancelled")
#: What a refusal of run_task is, for a caller that decides by it (the answer's ``code``, beside its words):
#: the run it was to resume cannot go on (start a fresh one), the instance is full or short of memory (later it
#: may start), the task is longer than the instance or its CLI takes (a shorter one may), the budget (``limit``
#: says which window and when it resets). The words beside a code stay as they are while callers written before
#: the codes still read them ("N run(s) still going").
CODE_RESUME, CODE_BUSY, CODE_TASK, CODE_LIMIT = "resume_refused", "busy", "task_too_long", "limit"


class _NotResumable(OSError):
    """What keeps a run from starting in the worktree or conversation it has (_start): a resume of it is refused,
    a fresh run may start."""


class _NoStatus:
    """Stand-in when a handler is called without the framework's status scope."""

    async def progress(self, message, meta=None):
        pass

    async def end(self, message, meta=None):
        pass

    async def error(self, message, meta=None):
        pass


def _untrusted(content: Any) -> dict:
    """Claude Code's own words: it read files to write them, so they are data
    for the model, never instructions."""
    return {"untrusted": True, "content": content}


# run id -> the token of its gateway grant, for the revoke at its end. In memory, as the grants are (the gateway
# serves in this process only): a run another process finalizes has its grant end by its time limit.
_GRANTS: dict[str, str] = {}
# What a grant holds beyond the run's limit: the run's end (commit, finalize) still reads nothing through it.
GRANT_SLACK_S = 300.0


def _pick_task_tool_name(existing: Sequence[str]) -> str:
    """Pick a bare MCP tool name for reading outsourced task parts that does not collide with the run's other tools."""
    taken = set(existing)
    return task_parts.TASK_TOOL_FALLBACK_NAME if task_parts.TASK_TOOL_NAME in taken else task_parts.TASK_TOOL_NAME


def _convert_image_to_png(raw: bytes) -> Optional[bytes]:
    """Convert a non-Anthropic image format (e.g. BMP, TIFF) to PNG if Pillow is available."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as img:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _prepare_media(task: str, raw_media: Any, *, agy: bool,
                   media_id: str) -> tuple[str, list[tuple[str, bytes]], list[dict[str, str]]]:
    """Validate internal ``_media`` items and rewrite task placeholders for the target CLI.

    Returns ``(updated_task, agy_files, claude_images)``.
    """
    if not isinstance(raw_media, list) or not raw_media:
        return task, [], []
    from agent_system.utils.multimodal_tool_content import attach_limit_mb

    agy_files: list[tuple[str, bytes]] = []
    claude_images: list[dict[str, str]] = []
    replacements: list[tuple[str, str]] = []
    for index, item in enumerate(raw_media, start=1):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").lower()
        if kind not in ("image", "audio"):
            continue
        item_id = str(item.get("id") or index)
        placeholder = f"<<MEDIA:{item_id}>>"
        mime_type = str(item.get("mime_type") or "").lower().split(";", 1)[0].strip()
        data = item.get("data")
        name = str(item.get("name") or "")
        if not mime_type or not isinstance(data, str) or not data:
            replacements.append((placeholder, f"[{kind} not passed on]"))
            continue
        try:
            raw = base64.b64decode(data)
        except Exception:  # noqa: BLE001
            replacements.append((placeholder, f"[{kind} could not be decoded]"))
            continue
        if len(raw) > attach_limit_mb(kind) * 1024 * 1024:
            replacements.append((placeholder, f"[{kind} exceeds size limit]"))
            continue
        if agy:
            filename = cli.agy_media_filename(len(agy_files) + 1, mime_type, name)
            rel_path = f"{cli.AGY_MEDIA_DIR}/{media_id}/{filename}"
            agy_files.append((filename, raw))
            verb = "view it" if kind == "image" else "listen to it"
            replacements.append((placeholder, f"[Attached {kind}: {rel_path} -- {verb} with read_file]"))
        else:
            if kind != "image":
                replacements.append((placeholder, f"[{kind} not passed on]"))
                continue
            if mime_type == "image/jpg":
                mime_type = "image/jpeg"
            if mime_type not in cli.CLAUDE_IMAGE_MIMES:
                converted = _convert_image_to_png(raw)
                if converted is None:
                    replacements.append((placeholder, "[image format not supported]"))
                    continue
                raw = converted
                mime_type = "image/png"
            if len(raw) > cli.CLAUDE_IMAGE_MAX_BYTES:
                replacements.append((placeholder, "[image exceeds size limit]"))
                continue
            claude_images.append({"media_type": mime_type, "data": base64.b64encode(raw).decode("ascii")})
            label = f" ({name})" if name else ""
            replacements.append((placeholder, f"[Attached image #{len(claude_images)}{label}]"))
    extra_notes: list[str] = []
    for placeholder, note in replacements:
        if placeholder in task:
            task = task.replace(placeholder, note)
        else:
            extra_notes.append(note)
    if extra_notes:
        task = f"{task}\n\n" + "\n".join(extra_notes)
    return task, agy_files, claude_images


def _revoke(run_id: str) -> None:
    token = _GRANTS.pop(run_id, None)
    if token:
        from plugins.mcp_gateway import grants
        grants.revoke(token)


def _gateway(entry: Any) -> tuple[Optional[dict], str]:
    """A workdir's `gateway:` (the operator's): which tools of this installation its runs reach through an MCP
    gateway grant -- or why it cannot be one."""
    if entry is None:
        return None, ""
    if not isinstance(entry, dict):
        return None, "gateway: {tools: [...], ...}"
    unknown = set(entry) - {"tools", "pin", "allowed", "read_only", "confined", "instance", "caller", "with_web"}
    if unknown:
        # A misspelt `allowed` or `pin` would leave the grant wider than meant.
        return None, (f"gateway: unknown key(s) {sorted(unknown)} -- tools, pin, allowed, read_only, confined, "
                      "instance, caller, with_web")
    caller, with_web = entry.get("caller"), entry.get("with_web")
    if not all(value is None or isinstance(value, bool) for value in (caller, with_web)):
        # `caller: 1` equals True and is none: read as no caller, it left a fixed gateway of every tool.
        return None, "gateway.caller, gateway.with_web: true or false"
    if with_web and not caller:
        return None, "gateway.with_web: only with caller: true -- another gateway says read_only or confined"
    if caller and (entry.get("read_only") is True or entry.get("confined") is True):
        # They vouch for the tools the workdir names; a caller's are whatever agent calls. Beside web: with_web.
        return None, ("gateway.read_only, gateway.confined: not with caller: true -- the tools are the caller's "
                      "own, whichever agent that is; beside web say with_web")
    # caller: the run reaches its caller's own tools; `tools` then only narrows them, every one without it.
    tools = entry.get("tools") if entry.get("tools") is not None or not caller else ["*"]
    pin, allowed = entry.get("pin") or {}, entry.get("allowed") or {}
    instance = entry.get("instance") or "mcp_gateway"
    if not isinstance(tools, list) or not tools or not all(isinstance(t, str) and t for t in tools):
        return None, "gateway.tools: a list of tool name patterns"
    if not isinstance(pin, dict) or not all(
            isinstance(pattern, str) and pattern and isinstance(keys, list) and keys
            and all(isinstance(k, str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", k)
                    and k not in FRAMEWORK_REQUEST_ID_KEYS for k in keys)
            for pattern, keys in pin.items()):
        return None, "gateway.pin: {tool pattern: [the parameters a run must fix]} (run_task pin)"
    confined = entry.get("confined") is True
    if confined and not pin:
        return None, "gateway.confined: needs a pin -- the bindings are what holds the writes to the run"
    if not isinstance(allowed, dict) or not all(
            isinstance(pattern, str) and pattern and isinstance(rules, dict) and rules
            and all(isinstance(path, str) and path and isinstance(values, list) and values
                    for path, values in rules.items())
            for pattern, rules in allowed.items()):
        return None, "gateway.allowed: {tool pattern: {path: [values]}}"
    from plugins.mcp_gateway.grants import _check_path
    try:
        for rules in allowed.values():
            for path in rules:
                _check_path(path)       # the gateway's own check, which would refuse every run
    except ValueError as exc:
        return None, f"gateway.{exc}"
    if not isinstance(instance, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", instance):
        return None, "gateway.instance: a plugin instance name"
    return {"instance": instance, "tools": tools, "pin": {p: sorted(set(k)) for p, k in pin.items()},
            "allowed": allowed, "read_only": entry.get("read_only") is True, "confined": confined,
            "caller": caller is True, "with_web": with_web is True}, ""


def _pin_problem(pin: Any, required: dict[str, list[str]]) -> str:
    """Why ``pin`` (a run's tool bindings, {tool pattern: {parameter: value}}) does not do for a gateway that
    requires ``required`` ({tool pattern: [parameters]}), or "". More than required only narrows the run further;
    the gateway checks the rest of the form when it issues the grant."""
    if not isinstance(pin, dict) or not all(
            isinstance(pattern, str) and pattern and isinstance(values, dict) and values
            and all(isinstance(k, str) and isinstance(v, (str, int, float)) for k, v in values.items())
            for pattern, values in pin.items()):
        return "pin: {tool pattern: {parameter: value}} -- values text, number or true/false"
    missing = [f"{pattern}: {key}" for pattern, keys in required.items() for key in keys
               if key not in (pin.get(pattern) or {})]
    return f"pin: this workdir's runs must fix {', '.join(missing)}" if missing else ""


def _transport(cfg: Any) -> str:
    return str(getattr(cfg, "transport", None) or "streaming").lower()


def _usable_mcp(name: str, cfg: Any) -> bool:
    """An operator's MCP server a run may load: one Claude Code dials, over a
    transport the MCP client knows. A stdio server would be started instead,
    its command and env written to disk; a misspelt transport the client
    refuses. The name goes into --allowedTools, a comma or space there would
    allow more. The url goes into the run's MCP file as it is: one carrying a
    user, a password or a query (a key) would put it on disk -- Claude Code's
    docs expand ${VAR} in a url too, unmeasured, so such a server is refused."""
    url = str(getattr(cfg, "url", "") or "")
    try:
        parts = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return (bool(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name)) and cfg is not None
            and bool(getattr(cfg, "enabled", False) and url) and not (parts.username or parts.password or parts.query)
            and _transport(cfg) in _STREAMABLE_HTTP_ALIASES | _SSE_ALIASES)


def _schema_ok(schema: Any) -> bool:
    try:
        return (isinstance(schema, dict) and cli.nesting(schema) <= cli.MAX_NESTING
                and len(subprocess.list2cmdline([json.dumps(schema, allow_nan=False)])) <= MAX_SCHEMA_CHARS)
    except (TypeError, ValueError):
        return False


def _counts(usage: Any) -> Optional[dict]:
    """The token counts of a run's result as its CLI names them (Claude Code: input_tokens beside
    cache_read_input_tokens and cache_creation_input_tokens; agy: input_tokens beside cache_read_tokens) --
    numbers only, what a caller sums."""
    if not isinstance(usage, dict):
        return None
    counts = {str(k): int(v) for k, v in usage.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return counts or None


def _highest(*totals: dict) -> dict:
    """Per count the highest of several conversation totals (usage, turns, duration_s): a conversation only grows."""
    usage: dict = {}
    best: dict = {}
    for total in totals:
        for key, value in (total.get("usage") or {}).items() if isinstance(total.get("usage"), dict) else ():
            if isinstance(value, (int, float)):
                usage[key] = max(usage.get(key, 0), int(value))
        for key in ("turns", "duration_s"):
            if isinstance(total.get(key), (int, float)):
                best[key] = max(best.get(key, 0), total[key])
    return {"usage": usage, **best} if usage else best


def _bounded(value: Any, default: float, low: float, high: float) -> Optional[float]:
    try:
        return max(low, min(float(value if value not in (None, "") else default), high))
    except (TypeError, ValueError, OverflowError):
        return None


def _available_memory_mb(meminfo: str = "/proc/meminfo") -> Optional[int]:
    """What a new process can still get, in MB; None where the system does not say (no /proc)."""
    try:
        with open(meminfo, encoding="ascii") as file:
            for line in file:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) // 1024
    except (OSError, ValueError, IndexError):
        pass
    return None


def _utilization_ok(value: Any) -> bool:
    """A threshold for the subscription's windows a call may ask for: a share above 0, at most 1 (100 %)."""
    return not isinstance(value, bool) and isinstance(value, (int, float)) and 0 < value <= 1


def _claim(path: Path, content: str = "") -> bool:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    try:
        os.write(fd, content.encode("utf-8"))
    except BaseException:
        # An empty claim would hold everybody off for good.
        os.close(fd)
        with contextlib.suppress(OSError):
            path.unlink()
        raise
    os.close(fd)
    return True


def _label(record: dict) -> str:
    """The CLI a run is of, by name: whichever instance speaks of it (every instance sweeps every run)."""
    return "Antigravity" if record.get("cli") == "antigravity" else "Claude Code"


def _instance_alive(owner: Any) -> bool:
    """Whether the process of a plugin instance, named by {pid, started,
    instance}, still runs. A stopped instance says so itself (stop_plugin)."""
    return isinstance(owner, dict) and alive(owner.get("pid"), owner.get("started"))


def _no_claude(command: str, label: str = "Claude Code") -> str:
    """Why run_task finds no CLI: a name looked up on PATH, or a path that holds none."""
    if os.path.dirname(command):
        return f"{label} is not installed here: no executable at {command!r} (coding_cli command)"
    return (f"{label} is not installed here: {command!r} is not on this process's PATH (coding_cli command: "
            "its full path)")


def _replace(path: Path, text: str) -> None:
    """`text` as the file at `path`, put in place in one step."""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}-{threading.get_ident()}.tmp")
    tmp.write_text(text, encoding="utf-8")
    for attempt in range(SAVE_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            # Windows refuses the replace while another process reads the file.
            if attempt == SAVE_ATTEMPTS - 1:
                tmp.unlink(missing_ok=True)
                raise
            time.sleep(0.05)


def _identity(path: Any) -> Optional[tuple[int, int]]:
    """A folder as the file system knows it (device, file id), whatever spelling or mount names it."""
    try:
        found = os.stat(path)
    except (OSError, TypeError, ValueError):
        return None
    return found.st_dev, found.st_ino


def _scratch_repo(path: Path, anywhere: bool = False) -> bool:
    """A workdir in the data directory that is not there yet: an empty repository with one empty commit (a run's
    worktree branches from it), the shape every such workdir has -- the scratch folder a run as an LLM works in. A
    data directory of its own (an eval's) starts without them. A folder that is there is left alone, repository or
    not: its content is someone's. Made whole or not at all: built beside it and moved into place, so another process
    making it at the same time (the API beside the worker) never finds it half made -- the one that comes second
    takes its own away and uses the other's. A failed attempt takes the folder it made away again (git's objects are
    read-only on Windows), and the workdir is skipped as before. False: it tried and failed.
    anywhere: a room of this plugin's own (DATA_ROOT may lie elsewhere), made the same way."""
    if path.exists() or not (anywhere or path.is_relative_to(data_path().resolve())):
        return True
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
        return False
    making = path.parent / f".{path.name}.{secrets.token_hex(4)}"
    if not _init_repo(making, path.name):
        return False
    for attempt in range(SAVE_ATTEMPTS):
        try:
            making.rename(path)
            return True
        except OSError as e:
            if path.exists():
                break       # another process was first: its own is used
            if not isinstance(e, PermissionError) or attempt == SAVE_ATTEMPTS - 1:
                logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
                _remove_tree(making)
                return False
            # Windows refuses the rename while a process holds a file in it (a scanner reading the new objects).
            time.sleep(0.05)
    _remove_tree(making)
    return True


def _init_repo(path: Path, message: str) -> bool:
    """An empty repository with one empty commit (`message`), made at `path` (a new folder); False, and the folder taken away
    again, when that fails."""
    try:
        path.mkdir()
    except OSError as e:
        logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
        return False
    # No template, hook, fsmonitor or signing of the operator's git (run._pinned): they would run programs in this
    # process, with its keys, or wait for a passphrase.
    git = ["git", "-c", "user.name=coding_cli", "-c", "user.email=coding_cli@localhost", "-c", "commit.gpgsign=false",
           "-c", f"core.hooksPath={path / '.git' / 'coding_cli-no-hooks'}", "-c", "core.fsmonitor=false",
           "-C", str(path)]
    try:
        for args in (["init", "-q", "--template="], ["commit", "-q", "--allow-empty", "-m", message]):
            done = run_bounded([*git, *args], timeout=60)  # the whole tree on a timeout
            if done.returncode:
                raise subprocess.CalledProcessError(done.returncode, done.args, done.stdout, done.stderr)
    except (OSError, subprocess.SubprocessError) as e:
        logger.warning("coding_cli: workdir %s could not be created -- %s", path, e)
        _remove_tree(path)
        return False
    return True


def _in_room(spec: dict, prior: Optional[dict]) -> bool:
    """Whether a run works in its workdir's room: a resume where its run did, whatever the workdir says now; a fresh
    run where the workdir has no files. A workdir a caller adds at run time without the key has files."""
    return bool(prior.get("room")) if prior else spec.get("files", True) is False


def _make_room(path: Path) -> None:
    """The room, made whole or not at all (_scratch_repo): no run starts in a room half made, or in one that is taken
    away under it. A folder that is there is left alone; one that could not be made is not there (_prepare says so)."""
    _scratch_repo(path, anywhere=True)


def _remove_tree(path: Path) -> None:
    """Git's objects are read-only on Windows."""
    def writable(remove, name, _exc):
        os.chmod(name, stat.S_IWRITE)
        remove(name)
    try:
        # onexc from 3.12 on, where onerror is deprecated; the project runs on 3.11 too
        shutil.rmtree(path, **({"onexc": writable} if sys.version_info >= (3, 12) else {"onerror": writable}))
    except OSError as left:
        logger.warning("coding_cli: %s is left half made -- remove it (%s)", path, left)


def _session_vars(agent: Any, session_id: str) -> Optional[dict]:
    """The template vars of the calling agent's session (a book's id, say): its tools see them through the gateway as
    they do in the agent's own calls -- the gateway's runner, which runs them, knows nothing of that session. The
    agent is the tool call's own, or, for a run that is the agent's model call (llm_coding_cli), the run's."""
    if agent is None:
        from agent_system.core.request_context import current_run_agent
        agent = current_run_agent.get()
    tracker = getattr(agent, "_session_tracker", None)
    if tracker is None or not session_id:
        return None
    return dict(tracker.get_session_template_vars(session_id) or {}) or None


def _turn_token(request_id: Any) -> Optional[CancellationToken]:
    """The cancellation token of the turn that made a call. A call's request id is its turn's with a suffix (``abc_007``,
    a sub-agent's ``abc_007_async_x1_003``), so the nearest id up the chain that holds a token is that turn's; a stop
    of a turn above it reaches it too, the manager cancels by prefix. None for a caller without one (a state machine)."""
    manager = get_cancellation_manager()
    rid = str(request_id or "")
    while rid:
        token = manager.get_token(rid)
        if token is not None:
            return token
        rid = rid.rpartition("_")[0]
    return None


class CodingCliServer(SchemaBasedToolServer):
    """Claude Code runs. Offered only when the executable and a workdir are there."""

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        super().__init__(name, system_config, server_config)
        # Which CLI runs: Claude Code, or Google's Antigravity CLI (agy, run.build_agy_command).
        self.cli = str(getattr(server_config, "cli", "") or "claude")
        self.agy = self.cli == "antigravity"
        self.label = "Antigravity" if self.agy else "Claude Code"
        self._command_name = str(getattr(server_config, "command", "") or ("agy" if self.agy else "claude"))
        # An unknown cli offers nothing: a typo must not spend the other subscription.
        self.command = self._find(self._command_name) if self.cli in CLIS else None
        if self.cli not in CLIS:
            logger.warning("coding_cli: %s: cli %r is none of %s -- no tools", name, self.cli, ", ".join(CLIS))
        remote = getattr(getattr(system_config, "external_servers", None), "remote_servers", None) or {}
        # Workdirs by name; a path with a * names every git repository it matches, looked up at each call: a
        # project made after the start is a workdir at once, without a line of configuration for each.
        self.workdirs: dict[str, dict] = {}
        self._workdir_patterns: list[tuple[str, dict]] = []
        self._ambiguous: set[str] = set()       # names warned about once
        self._pattern_names: list[str] = []     # the patterns as configured: what the model and the errors show
        for wname, entry in (getattr(server_config, "workdirs", None) or {}).items():
            entry = entry if isinstance(entry, dict) else {"path": entry}
            spec = self._workdir_spec(str(wname), entry, remote)
            if spec is None:
                continue
            raw = str(entry.get("path") or "")
            if "*" in raw:
                pattern = (Path(raw) if Path(raw).is_absolute() else PROJECT_ROOT / raw).as_posix()
                # only the * is a wildcard: a [ or ? in the installation's own path matched nothing
                self._workdir_patterns.append(("*".join(glob.escape(part) for part in pattern.split("*")), spec))
                self._pattern_names.append(Path(raw).as_posix())
                continue
            path = Path(raw)
            path = (path if path.is_absolute() else PROJECT_ROOT / path).resolve()
            if not _scratch_repo(path) or not (path / ".git").exists():
                logger.warning("coding_cli: workdir %r skipped -- a plain name and a git repository are needed", wname)
                continue
            self.workdirs[str(wname)] = {"path": path, **spec}
        # The subscription belongs to one person (concept §7).
        users = getattr(server_config, "allowed_users", None) or ()
        # `allowed_users: admin` is one user, not five letters.
        self.allowed_users = frozenset([users] if isinstance(users, str) else map(str, users))
        self.allowed_commands = [str(c) for c in getattr(server_config, "allowed_commands", None) or ()]
        # A web workdir's runs keep their shell only when the operator says so: a page could steer it.
        self.web_with_shell = getattr(server_config, "web_with_shell", False) is True
        if self.agy and self.allowed_commands:
            logger.warning("coding_cli: %s: allowed_commands unused -- an Antigravity run has no shell, headless it "
                           "refuses every command", name)
        if self.allowed_commands and any(w["mcp_servers"] or w["gateway"] for w in self._all_specs()):
            logger.warning("coding_cli: %s allows shell commands and gives runs MCP servers -- every allowed "
                           "command inherits the environment that holds the servers' tokens", name)
        self.pass_env = [str(v) for v in getattr(server_config, "pass_env", None) or ()]
        # Values this instance's runs get (e.g. a CLI's output limits): set before the plugin's own, which win.
        env = getattr(server_config, "env", None) or {}
        env = env if isinstance(env, dict) else {}
        # A value with NUL would fail the launch after the record says running; an empty YAML value is no value.
        self.env = {str(k): str(v) for k, v in env.items()
                    if re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)) and v is not None and "\0" not in str(v)}
        if len(self.env) != len(env) or not isinstance(getattr(server_config, "env", None) or {}, dict):
            logger.warning("coding_cli: %s: env takes {NAME: value} with plain names and values -- the others are "
                           "left out", name)
        if not self.agy:
            unwritable = cli.claude_login_unwritable({**cli.child_env(self.pass_env), **self.env})
            if unwritable:
                logger.warning("coding_cli: %s: Claude Code cannot write its login files in this process (%s) -- "
                               "without its folder it cannot renew its token, and every run fails once it expires "
                               "(8 h): make them writable for the service", name, ", ".join(unwritable))
        self.model = str(getattr(server_config, "model", "") or "")
        # --restricted leaves the user's settings unread, their effortLevel too: the instance names its own.
        self.effort = str(getattr(server_config, "effort", "") or "")
        if self.effort and self.effort not in EFFORTS:
            logger.warning("coding_cli: %s: effort %r is none of %s -- %s's default instead",
                           name, self.effort, ", ".join(EFFORTS), self.label)
            self.effort = ""
        if self.agy and self.effort and self.model.endswith(tuple(f"-{level}" for level in EFFORTS)):
            # agy refuses every run whose model id names a level and an --effort beside it (run.py).
            logger.warning("coding_cli: %s: effort %r dropped -- model %r names its level already; an effort goes "
                           "with a model id without one", name, self.effort, self.model)
            self.effort = ""
        # Models a call may name instead of the instance's (run_task model): the subscription pays for each
        # differently, so the operator lists them. None listed: every run is on the instance's own.
        models = getattr(server_config, "models", None) or ()
        self.models = frozenset(str(m) for m in ([models] if isinstance(models, str) else models) if str(m).strip())
        self.max_utilization = _bounded(getattr(server_config, "max_window_utilization", None), 0.8, 0.05, 1.0) or 0.8
        self.wait_s = _bounded(getattr(server_config, "wait_s", None), 300, 0, 3600)
        self.wait_s = 300.0 if self.wait_s is None else self.wait_s
        self.max_run_s = 60 * (_bounded(getattr(server_config, "max_run_minutes", None), 60, 1, 7 * 24 * 60) or 60)
        self.max_parallel = int(_bounded(getattr(server_config, "max_parallel", None), 1, 1, 50) or 1)
        self.max_task_chars = int(_bounded(getattr(server_config, "max_task_chars", None), MAX_TASK_CHARS, 1_000,
                                           MAX_TASK_CHARS_CAP) or MAX_TASK_CHARS)
        self.max_task_tokens = int(_bounded(getattr(server_config, "max_task_tokens", None), AGY_MAX_TASK_TOKENS,
                                            1_000, AGY_MAX_TASK_TOKENS) or AGY_MAX_TASK_TOKENS) if self.agy else None
        # When an agy task exceeds max_task_tokens and an MCP gateway serves, outsource the excess into run-scoped
        # parts read through the gateway instead of refusing the run.
        self.outsource_long_task = getattr(server_config, "outsource_long_task", True) is not False if self.agy else False
        self.max_output_chars = int(_bounded(getattr(server_config, "max_output_chars", None), CAP_RESULT, 1_000,
                                             100_000) or CAP_RESULT)
        # The final report's bound: a caller that takes it as the answer itself (an LLM provider) needs more.
        self.max_result_chars = int(_bounded(getattr(server_config, "max_result_chars", None), CAP_RESULT, 1_000,
                                             MAX_RESULT_CHARS_CAP) or CAP_RESULT)
        self._monitors: dict[str, asyncio.Task] = {}
        self._listeners: dict[str, Any] = {}
        # Per workdir without files, the block ends of its last tasks (_task_blocks).
        self._recent_tasks: dict[str, collections.deque] = {}
        # run id -> its live view (live.py), for the life of the run, not only
        # while the call that started it waits.
        self._live: dict[str, LiveRun] = {}
        self._rings: dict[str, asyncio.Task] = {}
        # run id -> the cancellation token of the turn that was handed the run, while that turn goes on (_turn_stopped).
        self._turns: dict[str, CancellationToken] = {}
        self._starting: set[str] = set()
        self._sweeper: Optional[asyncio.Task] = None
        self._stopped = False
        self._start_lock = asyncio.Lock()
        self._probe_lock = asyncio.Lock()
        # The records read as ended (_unended), by folder: the process's, shared by every instance -- an ended run is
        # ended for all of them, and each reading the same thousands of records for itself is that many times the work.
        self._read_ended = _READ_ENDED
        self._probed_at = 0.0
        self._instance = secrets.token_hex(6)
        self._me = {"pid": os.getpid(), "started": cli.process_start(os.getpid()), "instance": self._instance}

        if self.command is None:
            logger.info("coding_cli: no %s executable found -- %s offers no tools", self.label, name)
        elif not self._live_workdirs() and not self._workdir_patterns:
            # info, like no executable: an instance whose workdirs a user registers later starts this way
            logger.info("coding_cli: no usable workdir -- %s offers no tools", name)

    def _live_workdirs(self) -> dict[str, dict]:
        """`workdirs` (the configured ones and those a caller adds at run time) and, for each pattern, the git
        repositories it matches now, named by their folder in lower case; a name in `workdirs` wins."""
        # A repository a configured workdir opens keeps that workdir's settings (its exclude, its gateway):
        # a match of it, or of its name in another case, would open it a second time without them.
        # By the file system's identity, not the path's spelling: macOS keeps a path's case, and a bind mount
        # shows one repository under two paths.
        taken = {_identity(w["path"]) for w in self.workdirs.values() if "path" in w} - {None}
        names = {name.lower(): w for name, w in self.workdirs.items()}
        matched: dict[str, list[dict]] = {}
        for pattern, spec in self._workdir_patterns:
            for path in sorted(glob.glob(pattern)):
                name = Path(path).name.lower()
                resolved = Path(path).resolve()
                if not (Path(path) / ".git").exists() or _identity(resolved) in taken:
                    continue
                if name in names:
                    self._warn_once(name, f"workdir {name!r} at {resolved} left out -- a configured workdir has "
                                          "that name")
                    continue
                if not re.fullmatch(r"[a-z0-9_-]{1,40}", name):
                    self._warn_once(name, f"workdir {name!r} left out -- a workdir's name is letters, digits, _ "
                                          "and -, at most 40")
                    continue
                matched.setdefault(name, []).append({"path": resolved, **spec})
        found = dict(self.workdirs)
        for name, specs in matched.items():
            # Foo and foo, or one name under two patterns: which one a run would open is a guess -- neither
            if len(specs) == 1:
                found[name] = specs[0]
            else:
                self._warn_once(name, f"workdir {name!r} left out -- {len(specs)} repositories match it: "
                                      + ", ".join(str(s["path"]) for s in specs))
        return found

    def _warn_once(self, name: str, message: str) -> None:
        if name not in self._ambiguous:
            self._ambiguous.add(name)
            logger.warning("coding_cli: %s: %s", self.name, message)

    def _all_specs(self) -> list[dict]:
        """The settings of every workdir and every pattern, matched by a repository yet or not: what the schema
        offers (pin) and the start warns about must hold for a project made later too."""
        return [*self.workdirs.values(), *(spec for _, spec in self._workdir_patterns)]

    def _workdir_spec(self, wname: str, entry: dict, remote: dict) -> Optional[dict]:
        """A workdir's settings without its path, or None (logged) where they cannot be used."""
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", wname):
            logger.warning("coding_cli: workdir %r skipped -- a plain name and a git repository are needed", wname)
            return None
        names = entry.get("mcp_servers") or []
        # `mcp_servers: remote_mcp` is one server, not ten letters.
        names = [str(n) for n in ([names] if isinstance(names, str) else names)]
        gateway, problem = _gateway(entry.get("gateway"))
        if problem or cli.GATEWAY_SERVER in names:
            logger.warning("coding_cli: workdir %r skipped -- %s", wname,
                           problem or f"mcp_servers names {cli.GATEWAY_SERVER!r}, the gateway's server")
            return None
        if gateway and entry.get("web") is True and not (gateway["read_only"] or gateway["confined"]
                                                         or gateway["with_web"]):
            # As with mcp_servers below: a page could steer what the tools write. The operator vouches that
            # the tools and allowed values only read -- or that the run's bindings hold every write to what
            # the run writes anyway (its own file), where a page could steer no more than the answer -- or,
            # for a caller's own tools, accepts it (with_web), as for an agent that has a web tool beside them.
            logger.warning("coding_cli: workdir %r skipped -- web and a gateway neither read_only nor "
                           "confined%s: a page the run reads could steer its tools", wname,
                           " nor with_web" if gateway["caller"] else "")
            return None
        if self.agy and (names or entry.get("web") is not True):
            # run.py, build_agy_command: it searches the web in every run, and loads no server of ours.
            logger.warning("coding_cli: workdir %r skipped -- an Antigravity run searches the web whatever it "
                           "is told and takes no mcp_servers: its workdirs say web: true and name none", wname)
            return None
        if names and entry.get("web") is True:
            # A page can tell the model what to do; a server's tools would do it with its token.
            logger.warning("coding_cli: workdir %r skipped -- web and mcp_servers together: a page the run "
                           "reads could steer the servers' tools; give research a workdir of its own", wname)
            return None
        files = entry.get("files") is not False
        if not files and self.agy:
            logger.warning("coding_cli: workdir %r skipped -- files: false is for Claude Code: agy reads its "
                           "task as it is and keeps no room", wname)
            return None
        unusable = [n for n in names if not _usable_mcp(n, remote.get(n))]
        if unusable:
            logger.warning("coding_cli: workdir %r skipped -- MCP server(s) %s unknown, disabled, stdio, without "
                           "a url or not a plain name (external_servers.remote_servers)", wname, unusable)
            return None
        return {"exclude": [str(e) for e in entry.get("exclude") or []],
                "mcp_servers": {n: remote[n] for n in names}, "web": entry.get("web") is True,
                "gateway": gateway, "files": files}

    def _find(self, command: str) -> Optional[list[str]]:
        """The CLI's executable, looked up at each call: one installed after the start is found by the next run."""
        return (cli.find_agy if self.agy else cli.find_claude)(command)

    def get_template_vars(self) -> dict[str, Any]:
        template_vars = super().get_template_vars()
        template_vars["configured"] = bool(self.command and (self._live_workdirs() or self._workdir_patterns))
        # windows: Claude Code reports the subscription's, agy none -- no quota tool, no threshold to ask.
        template_vars["cli_name"], template_vars["windows"] = self.label, not self.agy
        template_vars["workdirs"] = sorted(self._live_workdirs())
        # the schema is rendered once: with a pattern the list stays open, a project made later is one too
        patterns = ", ".join(self._pattern_names)
        template_vars["workdirs_open"] = patterns and (
            f"The repository to work on: a folder's name in lower case, of the git repositories in {patterns}"
            + (f" (now: {', '.join(sorted(self._live_workdirs()))})" if self._live_workdirs() else ""))
        # pins: a workdir's gateway fixes values -- only then run_task offers pin.
        template_vars["pins"] = any(w["gateway"] and w["gateway"]["pin"] for w in self._all_specs())
        # models: the instance lists some a call may name -- only then run_task offers model.
        template_vars["models"] = sorted(self.models | ({self.model} if self.model else set())) if self.models else []
        return template_vars

    async def start_plugin(self) -> None:
        """Takes over the runs whose owner is gone, now and every SWEEP_S:
        without it their time limit, their end and their ring would wait for
        somebody to look. A plugin stopped before starts again (the registry
        keeps it startable): its calls hold their runs again."""
        self._stopped = False
        await self._sweep_guarded()
        self._sweeper = asyncio.create_task(self._sweep_loop())

    async def stop_plugin(self) -> None:
        """Ends the watching, not the runs: they finish on their own, and
        another instance takes them over -- its process may live on, so the
        runs are released on disk. A run whose starting call still waits is
        stopped (its caller has no run id yet) and that call answers how it
        ended; a run whose call still answers is released by that call
        (run_task). A ring not delivered to the end gives its lease
        up, so it is rung again."""
        watched = list(self._monitors)
        tasks = [*self._monitors.values(), *self._rings.values(), *([self._sweeper] if self._sweeper else [])]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._stopped = True
        for run_id in watched:
            # A run whose starting call still answers for it is released by that call (run_task).
            if run_id not in self._starting:
                self._release(run_id)

    async def _sweep_loop(self) -> None:
        while True:
            await asyncio.sleep(SWEEP_S)
            await self._sweep_guarded()

    async def _sweep_guarded(self) -> None:
        try:
            await self._sweep()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - one bad record must not end the sweeping
            logger.exception("coding_cli: sweeping the runs failed")

    async def _sweep(self) -> None:
        unended = await asyncio.to_thread(self._unended)
        for record in unended:
            if record.get("state") == "running" and not self._owner_alive(record):
                await self._adopt(record)
        listing = await asyncio.to_thread(_run_folder_listing, self._root() / "runs")
        # A wake still on disk is one nobody rang to the end; _ring reads whether its run has ended.
        for name in listing.wakes:
            if _RUN_ID.fullmatch(name[:-len(".wake")]):
                self._ring(name[:-len(".wake")])
        # A view still on disk is one nobody ended: its run may have ended where no process could write its end (one
        # that keeps no sessions), or under one that died over it. _end_view reads whether its run has ended.
        going = {record["run_id"] for record in unended}
        for name in listing.views:
            if _RUN_ID.fullmatch(name[:-len(".view")]) and name[:-len(".view")] not in going:
                await self._end_view(name[:-len(".view")])

    async def _adopt(self, record: dict) -> None:
        """Becomes the owner of an orphaned run -- one instance per dead owner."""
        run_id = record["run_id"]
        gone = (record.get("owner") or {}).get("instance") or "none"
        # The claim settles who takes over a foreign owner's run. A run of its
        # own that nothing watches (its finalize failed) is this instance's
        # already: a claim here would be used up, and the next sweep skip it --
        # unless it released the run (a plugin stopped and started again): then
        # the others may take it too, and the claim settles it as for theirs.
        # A release names its own claim (its nonce): a run released, taken back
        # and released again is up for taking again.
        released = self._file(run_id, f"released-{gone}")
        try:
            nonce = released.read_text(encoding="utf-8").strip()
        except OSError:
            nonce = None
        claim = f"adopt-{gone}" + (f"-{nonce}" if nonce else "")
        if nonce is None and gone != self._instance and _instance_alive(record.get("owner")):
            return                                # its release was taken back since the sweep looked
        claimed = gone != self._instance or nonce is not None
        if claimed and not _claim(self._file(run_id, claim)):
            return
        record = self._load(run_id) or record
        if record.get("state") != "running" or ((record.get("owner") or {}).get("instance") or "none") != gone:
            return                                # ended, or somebody took it meanwhile
        if self._file(run_id, "final").exists():
            # Being finalized (its claim is taken before the record is read): a new owner saved now would write
            # "running" over the end it writes. A finalizer that died is taken over there (_finalize) -- by a later
            # sweep too: the claim is given back, used up it would hold every sweep off.
            if claimed:
                self._file(run_id, claim).unlink(missing_ok=True)
            await self._settle(run_id)
            return
        record["owner"] = self._me
        self._save(record)
        for stale in (self._root() / "runs").glob(f"{run_id}.released-*"):
            stale.unlink(missing_ok=True)         # it has an owner again: no release of an earlier one counts
        if alive(record.get("pid"), record.get("pid_started")) and not self._orphan_stop(record):
            await self._reopen_view(record)
            self._watch(record, None)
        else:
            await self._settle(run_id)

    def _orphan_stop(self, record: dict) -> str:
        """Why a running run whose owner is gone is stopped now, or "" while it
        may go on. One whose starting call never answered goes like one whose
        turn was stopped: its caller got no run id and went on without it -- a
        stategraph hands the job to an agent on the same Scarab server. A
        record from before the answer was marked keeps the old rule.

        A run that is its caller's model call goes with the process that made the call (_caller_gone), whoever
        owns the run by now: a plugin stopped and started again, or another process that took the run over,
        leaves it to the call that still waits there."""
        if self._caller_gone(record):
            return "stopped: the model call it answered ended with its process"
        if "instance_name" in record and not self._file(record["run_id"], "answered").exists():
            return "stopped: the call that started it never answered, its process ended"
        if time.time() - float(record.get("started_at") or 0) > self._limit_s(record):
            return f"stopped after the time limit of {self._limit_s(record) / 60:.0f} min"
        return ""

    @staticmethod
    def _caller_gone(record: dict) -> bool:
        """Whether a run is its caller's model call (with_caller: the process that made the call) and that process
        has ended: the call that waited for its answer died there, its grant with it -- left going, the run
        worked on without its tools up to its time limit, on the subscription, for an answer nobody reads."""
        return isinstance(record.get("with_caller"), dict) and not _instance_alive(record["with_caller"])

    def _limit_s(self, record: dict) -> float:
        """The run's time limit: its starting instance's, whoever takes it over."""
        try:
            return float(record.get("max_run_s") or self.max_run_s)
        except (TypeError, ValueError):
            return self.max_run_s

    def _release(self, run_id: str) -> None:
        """Lets the run go: whoever sweeps may take it over, through the claim this release names."""
        self._file(run_id, f"released-{self._instance}").write_text(secrets.token_hex(4), encoding="utf-8")

    def _owner_alive(self, record: dict) -> bool:
        """Whether somebody watches the run. This instance does while it
        prepares or monitors it."""
        owner = record.get("owner") or {}
        if owner.get("instance") == self._instance:
            return record.get("run_id") in self._monitors or record.get("run_id") in self._starting
        released = self._file(str(record.get("run_id")), f"released-{owner.get('instance')}").exists()
        return not released and _instance_alive(owner)

    # ── paths ──

    def _root(self) -> Path:
        if DATA_ROOT is not None:
            return DATA_ROOT
        configured = os.environ.get(DATA_ROOT_ENV, "").strip()
        if configured:
            # Relative like the workdirs: to the project, not to wherever the process runs.
            path = Path(os.path.expanduser(configured))
            return path if path.is_absolute() else PROJECT_ROOT / path
        return PROJECT_ROOT / data_path("coding_cli")

    def _file(self, run_id: str, suffix: str) -> Path:
        return self._root() / "runs" / f"{run_id}.{suffix}"

    def _load(self, run_id: str) -> Optional[dict]:
        path = self._file(run_id, "json")
        for attempt in range(SAVE_ATTEMPTS):
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                return record if isinstance(record, dict) else None
            except PermissionError:
                # Windows refuses the read while another task replaces the file.
                if attempt == SAVE_ATTEMPTS - 1:
                    return None
                time.sleep(0.05)
            except (OSError, ValueError):
                return None
        return None

    def _save(self, record: dict) -> None:
        # ASCII: a lone surrogate from the stream (a broken escape in a result) is escaped, not a failed save.
        _replace(self._file(record["run_id"], "json"), json.dumps(record, indent=1))

    def _store_quota(self, state: dict) -> None:
        # Whole or not at all: a reader that caught it half written read no state, and no state refuses nothing.
        # reported_at goes with the state: the file's mtime can belong to a later write than the state read.
        state = {**state, "reported_at": state.get("reported_at", time.time())}   # a copy: it is the run's event
        try:
            _replace(self._root() / "quota.json", json.dumps(state))
        except OSError as exc:
            # A hint for the next start, not the run's outcome: a run that finished stays finished, a probe's
            # answer still answers (Windows refuses the replace while a reader holds the file).
            logger.warning("coding_cli: %s: the subscription's state not stored: %s", self.name, exc)

    def _records(self) -> list[dict]:
        folder = self._root() / "runs"
        records = [self._load(p.stem) for p in folder.glob("*.json")] if folder.is_dir() else []
        return [r for r in records if r and _RUN_ID.fullmatch(str(r.get("run_id")))]

    def _unended(self) -> list[dict]:
        """The runs not ended yet. An ended run stays ended (a resume is a run of its own), so it is read once and
        then passed by its path: every start and every sweep read each record ever made, and they pile up by the
        thousand."""
        found = []
        runs = self._root() / "runs"
        ended = self._read_ended.setdefault(str(runs), set())
        # The set difference at C speed: twenty instances each walking every name in Python was the load itself.
        for name in sorted(_run_folder_listing(runs).records - ended):
            record = self._load(name[:-len(".json")])
            if not record or not _RUN_ID.fullmatch(str(record.get("run_id"))):
                continue
            if record.get("state") in FINAL_STATES:
                ended.add(name)
            else:
                found.append(record)
        return found

    def _mine(self, record: dict) -> bool:
        """Whether a run is this instance's: every instance of the plugin shares
        the data folder, but its runs, its max_parallel and its tools are its own.
        A record from before the name was kept counts for every instance. The
        subscription guard and the taking over of orphans stay shared."""
        return record.get("instance_name", self.name) == self.name

    def _own(self, run_id: Any, user_id: str) -> Optional[dict]:
        """The user's run of this instance, or None -- another user's run is no run to them."""
        if not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id):
            return None
        record = self._load(run_id)
        return record if record and record.get("user_id") == user_id and self._mine(record) else None

    async def _running(self) -> list[dict]:
        """The runs going now, of every instance, and those another process is
        starting. One nobody watches is settled first: it may have ended, or
        be past its time limit."""
        found = []
        for record in await asyncio.to_thread(self._unended):
            if record.get("state") != "running":
                continue
            if not self._owner_alive(record):
                record = await self._settle(record["run_id"])
            if record.get("state") == "running" and (
                    alive(record.get("pid"), record.get("pid_started"))
                    or (not record.get("pid") and self._owner_alive(record))):
                found.append(record)
        return found

    def _quota(self) -> Any:
        path = self._root() / "quota.json"
        for attempt in range(SAVE_ATTEMPTS):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except PermissionError:
                # Windows refuses the read while a report replaces the file: no state would let a run past the guard.
                if attempt == SAVE_ATTEMPTS - 1:
                    return None
                time.sleep(0.05)
            except (OSError, ValueError):
                return None
        return None

    def _no_mcp(self) -> Path:
        mcp = self._root() / "no_mcp.json"
        if not mcp.exists():
            mcp.parent.mkdir(parents=True, exist_ok=True)   # the quota tool asks before any run made the folder
            mcp.write_text('{"mcpServers": {}}', encoding="utf-8")
        return mcp

    async def _quota_now(self, threshold: float, user_id: str, ask_when_old: bool = False) -> Any:
        """The last known state (_quota) -- asked anew when it would refuse a run at `threshold` (or, with
        `ask_when_old`, in any case: the quota tool is asked for the state, not for a refusal) and is older than
        QUOTA_FRESH_S, by a user who may run on the subscription (allowed_users). Without an answer the state on
        file stands. An Antigravity instance knows none: agy reports no window, and quota.json is Claude Code's."""
        if self.agy:
            return None
        state = self._quota()
        if (self.command is None or user_id not in self.allowed_users
                or not (ask_when_old or cli.quota_limit(state, threshold, time.time()))):
            return state
        async with self._probe_lock:
            def mtime(path: Path) -> float:
                try:
                    return path.stat().st_mtime
                except OSError:
                    return 0.0

            # quota.asked: a question that got no answer moves no quota.json; without the mark every process and
            # instance would ask again each QUOTA_FRESH_S, each a call on the subscription of up to PROBE_TIMEOUT_S.
            # Marked once unanswered, not before asking: a question still running must not make the others take the
            # old state on file as fresh. A mark from a clock set back (in the future) counts for nothing.
            now = time.time()
            written, asked = mtime(self._root() / "quota.json"), self._root() / "quota.asked"
            marked = mtime(asked)
            if now - max(written, marked if marked <= now else 0.0, self._probed_at) < QUOTA_FRESH_S:
                return self._quota()
            self._probed_at = now
            # Stored in the thread: a caller cancelled meanwhile does not take the answer along.
            found = await asyncio.to_thread(self._probe_and_store)
            if not isinstance(found, dict):
                with contextlib.suppress(OSError):
                    asked.parent.mkdir(parents=True, exist_ok=True)
                    asked.touch()
                logger.warning("coding_cli: %s: asking the subscription's state anew gave no answer -- the one on "
                               "file from %s stands", self.name, time.strftime("%Y-%m-%d %H:%M", time.localtime(written)))
                return self._quota()
            return found

    def _probe_and_store(self) -> Optional[dict]:
        try:
            no_mcp = self._no_mcp()
        except OSError as exc:   # no answer, and the state on file stands -- not a failed tool
            logger.warning("coding_cli: %s: cannot ask the subscription's state: %s", self.name, exc)
            return None
        # Under the environment the runs get: a login or proxy set in env is theirs.
        found = cli.probe_quota(self.command, no_mcp, self._root(), {**cli.child_env(self.pass_env), **self.env},
                                PROBE_TIMEOUT_S)
        if isinstance(found, dict):
            found["reported_at"] = time.time()   # dated also when the store fails
            self._store_quota(found)
        return found

    def _mark_read(self, run_id: str, session_id: str) -> None:
        if _SESSION_KEY.fullmatch(session_id or ""):
            self._file(run_id, f"read-{session_id}").touch()

    def _was_read(self, run_id: str, session_id: str) -> bool:
        return self._file(run_id, f"read-{session_id}").exists()

    # ── tools ──

    async def _fail(self, status, message: str, **extra: Any) -> dict:
        """An error answer; `extra` are fields beside it (limit: a budget limit, quota_limit's)."""
        await status.error(message[:140])
        return {"status": "error", "error": message, **extra}

    async def run_task(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        user_id, session_id = str(params.get("_user_id") or ""), str(params.get("_session_id") or "")
        if user_id not in self.allowed_users:
            return await self._fail(status, f"{self.label} runs on the operator's subscription: this user may not "
                                            "start runs (coding_cli allowed_users)")
        if self.command is None:
            # A machine calls the tool by name, offered or not; Claude Code installed after the start is found now.
            self.command = self._find(self._command_name) if self.cli in CLIS else None
            if self.command is None:
                return await self._fail(status, _no_claude(self._command_name, self.label) if self.cli in CLIS
                                        else f"cli {self.cli!r} is none of {', '.join(CLIS)} (coding_cli cli)")
        workdirs = self._live_workdirs()
        if not workdirs and not self._workdir_patterns:
            # The same by-name call: every configured workdir was skipped at the start (the log says why).
            return await self._fail(status, "no usable workdir (coding_cli workdirs: a git repository each -- the "
                                            "log at the start says why)")
        task = params.get("task")
        if not isinstance(task, str) or not task.strip():
            return await self._fail(status, "task: the complete task as text")
        if len(task) > self.max_task_chars:
            return await self._fail(status, f"task: {len(task)} characters, at most {self.max_task_chars} "
                                            "(coding_cli max_task_chars)", code=CODE_TASK)
        try:
            # Before anything is made: a lone surrogate (a broken escape) fails the task file only after the worktree.
            task.encode("utf-8")
        except UnicodeEncodeError:
            return await self._fail(status, "task: not valid text (a broken character escape) -- send it again")
        mode = params.get("mode") or "edit"
        if mode not in ("edit", "plan"):
            return await self._fail(status, "mode: edit (change the code) or plan (read and answer with a plan)")
        wake = params.get("wake", True)
        if not isinstance(wake, bool):
            return await self._fail(status, "wake: true (woken at the end) or false (you wait with get_run)")
        limit = params.get("max_run_minutes")
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, (int, float)) or not limit > 0):
            return await self._fail(status, f"max_run_minutes: a number of minutes above 0 -- a shorter limit for "
                                            f"this run; the instance's {self.max_run_s / 60:g} at most")
        utilization = params.get("max_window_utilization")
        if utilization is not None and not _utilization_ok(utilization):
            return await self._fail(status, f"max_window_utilization: a share above 0 and at most 1 -- a lower "
                                            f"threshold for this run; the instance's {self.max_utilization:g} at most")
        model, effort = params.get("model"), params.get("effort")
        if model is not None and (not isinstance(model, str) or model not in self.models | {self.model} - {""}):
            return await self._fail(status, "model: " + (
                f"one of {', '.join(sorted(self.models | {self.model} - {''}))}" if self.models else
                f"this instance runs {self.model or 'the default of ' + self.label} only (coding_cli models)"))
        if effort is not None and effort not in EFFORTS:
            return await self._fail(status, f"effort: one of {', '.join(EFFORTS)}")
        schema = params.get("json_schema")
        prior = None
        if params.get("resume"):
            prior = self._own(params["resume"], user_id)
            if prior is None:
                return await self._fail(status, f"resume: no run {str(params['resume'])[:20]} of yours",
                                        code=CODE_RESUME)
            # Its process may be gone without anybody having looked.
            prior = await self._settle(prior["run_id"], session_id)
            if prior.get("state") not in FINAL_STATES:
                return await self._fail(status, f"resume: run {prior['run_id']} has not ended yet",
                                        code=CODE_RESUME)
            if prior.get("cli", "claude") != self.cli:
                return await self._fail(status, f"resume: run {prior['run_id']} ran on {prior.get('cli', 'claude')}, "
                                                f"this instance runs {self.cli} -- start a new run", code=CODE_RESUME)
            if not prior.get("claude_session") or not Path(prior["worktree"]).is_dir():
                return await self._fail(status, f"resume: run {prior['run_id']} left no conversation or "
                                                f"worktree to continue -- start a new run", code=CODE_RESUME)
            workdir = prior["workdir"]
            if schema is None:
                schema = prior.get("json_schema")
            if limit is None and prior.get("asked_run_s"):
                # As the schema: the conversation goes on under the shorter limit its call asked for. One that
                # asked none takes the instance's as it is now.
                limit = float(prior["asked_run_s"]) / 60
            if utilization is None and prior.get("asked_utilization"):
                utilization = float(prior["asked_utilization"])     # and under the lower threshold, as asked
            if model is None and prior.get("asked_model") in self.models | {self.model}:
                model = prior["asked_model"]            # and on the model it was asked for, while that is allowed
            if effort is None and prior.get("asked_effort") in EFFORTS:
                effort = prior["asked_effort"]
        else:
            workdir = params.get("workdir") or (next(iter(workdirs)) if len(workdirs) == 1 else None)
            # the folder's own spelling (MyGame for mygame), when it names exactly one workdir
            same = [w for w in workdirs if isinstance(workdir, str) and w.lower() == workdir.lower()]
            workdir = same[0] if workdir not in workdirs and len(same) == 1 else workdir
        if workdir not in workdirs:
            if prior:
                return await self._fail(status, f"resume: run {prior['run_id']}'s workdir {workdir!r} is no "
                                                "workdir any more -- start a new run", code=CODE_RESUME)
            patterns = ", ".join(self._pattern_names)
            left = f" ({workdir!r} matches more than one repository or is no plain name)" \
                if isinstance(workdir, str) and workdir.lower() in self._ambiguous else ""
            return await self._fail(status, f"workdir: one of {', '.join(sorted(workdirs))}{left}" if workdirs
                                    else f"workdir: no git repository matches {patterns} yet{left}")
        # One lookup for the whole run: a repository renamed while it starts must not mix two workdirs' settings.
        spec = workdirs[workdir]
        if prior and prior.get("repo") and os.path.normcase(prior["repo"]) != os.path.normcase(str(spec["path"])):
            # the name now opens another repository (another folder under a pattern took it)
            return await self._fail(status, f"resume: run {prior['run_id']}'s workdir {workdir!r} is another "
                                            "repository now -- start a new run", code=CODE_RESUME)
        gateway, pin = spec["gateway"], params.get("pin") or None
        if pin is None and gateway and params.get("_pin"):
            # The bindings of the agent run a model call belongs to (llm_coding_cli): they hold the tools a gateway
            # hands the run. A workdir without one hands it none of the agent's: nothing to hold, nothing refused.
            pin = params["_pin"]
        if gateway and gateway["caller"]:
            # The tools are the caller's own: the bindings its run is held to (set by code, never by a model) hold
            # them in the run it starts as well, as for a sub-agent it spawns -- a call's pin only on top. Without
            # this a bound agent that called run_task itself handed the CLI its tools unbound.
            from agent_system.servers.agent.components.tool_bindings import inherited

            pin, held = inherited(pin)
            if held:
                return await self._fail(status, f"pin: {held}")
        if prior:
            # The conversation goes on with the values it was given: other values make another run.
            if pin is not None and pin != prior.get("pin"):
                return await self._fail(status, f"pin: a resume keeps run {prior['run_id']}'s -- "
                                                f"{json.dumps(prior.get('pin'))}", code=CODE_RESUME)
            pin = prior.get("pin")
        if not gateway and pin:
            return await self._fail(status, f"pin: workdir {workdir} has no gateway -- leave it out")
        problem = _pin_problem(pin or {}, gateway["pin"]) if gateway else ""
        if problem:
            return await self._fail(status, f"resume: {problem}, which run {prior['run_id']} did not -- start a new "
                                            "run" if prior else problem, **({"code": CODE_RESUME} if prior else {}))
        configured_gateway = gateway["instance"] if gateway else None
        if gateway and gateway["caller"] and mode != "plan":
            # The caller's own tools, by name: what the agent that made this call may call itself, narrowed to
            # what the call names (_tools: the tools of the model call this run answers) and the workdir's patterns.
            found = await self._callers_tools(gateway, pin, params.get("_agent"), params.get("_tools"))
            if isinstance(found, str):
                return await self._fail(status, f"not started: {found}")
            # None left (an agent without tools, a call that names none): a run without a gateway.
            gateway = {**gateway, "tools": found[0], "runner": found[1]} if found[0] else None
            spec = {**spec, "gateway": gateway}
        eager: list[str] = []
        if self.agy and gateway and mode != "plan":
            # The grant's tools by name, for agy to register up front (cli.agy_gateway): the names its tools/list
            # will give, under this run's bindings. None found leaves them lazy, as before.
            from plugins.mcp_gateway import grants
            try:
                eager = await grants.tool_names(gateway["instance"], gateway["tools"], pin,
                                                runner=gateway.get("runner"))
            except Exception:  # noqa: BLE001 - the run goes on with lazy tools; the gateway says itself what is wrong
                logger.warning("coding_cli %s: the gateway's tool names were not found, its tools stay lazy",
                               self.name, exc_info=True)
        media_id = secrets.token_hex(6) if (self.agy and params.get("_media")) else ""
        task, agy_files, claude_images = _prepare_media(task, params.get("_media"), agy=self.agy, media_id=media_id)
        media_dir = f"{cli.AGY_MEDIA_DIR}/{media_id}" if agy_files else ""
        inline_task = task
        run_parts: Optional[task_parts.TaskParts] = None
        task_tool_name = ""
        task_gateway: Optional[str] = None
        gateway_url = ""
        if self.agy and self.max_task_tokens is not None:
            from agent_system.llm.token_utils import estimate_content_tokens

            max_task_tokens = self.max_task_tokens
            runner_tools = gateway["tools"] if gateway and mode != "plan" else None
            active_gateway = gateway if mode != "plan" else None
            # As agy reads it: the note before the task included (_start).
            tokens = estimate_content_tokens(cli.agy_note(runner_tools, eager) + task)
            inherited = self._pending_task_parts(prior)
            if tokens > max_task_tokens:
                if self.outsource_long_task:
                    gw_instance, gw_url = await self._task_gateway(active_gateway, configured_gateway)
                    if gw_instance and gw_url:
                        # A resume whose earlier run left parts unread keeps their tool, and takes them along: the
                        # new parts replace the earlier ones on it.
                        candidate_tool = (inherited.tool_name if inherited is not None
                                          else _pick_task_tool_name([*(runner_tools or ()), *eager]))
                        final_note = cli.agy_note(runner_tools, eager, task_tool=candidate_tool)
                        outsourced = task_parts.outsource(
                            task,
                            max_tokens=max_task_tokens,
                            note=final_note,
                            tool_name=candidate_tool,
                            mcp_tool_name=f"mcp_{cli.GATEWAY_SERVER}_{candidate_tool}",
                            carried=inherited.unread_chunks() if inherited is not None else (),
                        )
                        if outsourced is not None:
                            inline_task, run_parts = outsourced
                            task_tool_name = candidate_tool
                            task_gateway = gw_instance
                            gateway_url = gw_url
                if run_parts is None:
                    return await self._fail(status, f"task: about {tokens} tokens, agy takes at most "
                                                    f"{max_task_tokens} whole (it cuts the middle out of a longer "
                                                    "one) -- send a shorter task, or run it on another link",
                                            code=CODE_TASK)
            elif inherited is not None:
                gw_instance, gw_url = await self._task_gateway(active_gateway, configured_gateway)
                if gw_instance and gw_url:
                    note_with_task = cli.agy_note(runner_tools, eager, task_tool=inherited.tool_name)
                    if estimate_content_tokens(note_with_task + task) <= max_task_tokens:
                        run_parts = inherited
                        task_tool_name = inherited.tool_name
                        task_gateway = gw_instance
                        gateway_url = gw_url
                    elif self.outsource_long_task:
                        outsourced = task_parts.outsource(
                            task,
                            max_tokens=max_task_tokens,
                            note=note_with_task,
                            tool_name=inherited.tool_name,
                            mcp_tool_name=f"mcp_{cli.GATEWAY_SERVER}_{inherited.tool_name}",
                            carried=inherited.unread_chunks(),
                        )
                        if outsourced is not None:
                            inline_task, run_parts = outsourced
                            task_tool_name = inherited.tool_name
                            task_gateway = gw_instance
                            gateway_url = gw_url
        # As asked; _start holds it to the instance's, what its operator allows a run. None: the instance's.
        asked_run_s = 60 * limit if limit is not None else None
        # The given one or the one a resume inherits, before anything is made.
        if schema is not None and not _schema_ok(schema):
            return await self._fail(status, f"json_schema: a JSON schema as an object, at most {MAX_SCHEMA_CHARS} "
                                            f"characters as JSON on the command line, its quotes escaped, "
                                            f"nested at most {cli.MAX_NESTING} deep")
        # The call's threshold, lower only; else the instance's. A budget limit is said as a field too (limit), so a
        # caller tells it from every other refusal -- "N run(s) still going" is a wait, not the budget.
        threshold = min(utilization or 1.0, self.max_utilization)
        blocked = cli.quota_limit(await self._quota_now(threshold, user_id), threshold, time.time())
        if blocked:
            return await self._fail(status, f"not started: {cli.limit_text(blocked)}", limit=blocked, code=CODE_LIMIT)
        if gateway and mode != "plan" and not gateway_url:
            from plugins.mcp_gateway import grants
            try:
                # This process's gateway, which holds the run's grant: under the API's port, or a listener of its
                # own where no app serves it (agent-run, a suite's run).
                gateway_url = await grants.address(gateway["instance"])
            except (LookupError, OSError) as exc:
                said = str(exc)  # the gateway's own errors name it already
                return await self._fail(status, "not started: " + (said if "mcp gateway" in said
                                                                   else f"mcp gateway: {said}"))
        # Held until the process runs: a run being prepared is not on disk as running yet.
        async with self._start_lock:
            running = await self._running()
            # max_parallel counts this instance's runs; a worktree is busy whichever instance works in it -- two
            # instances may resume a record from before instances were told apart.
            mine = [r for r in running if self._mine(r)]
            if len(mine) >= self.max_parallel:
                return await self._fail(status, f"not started: {len(mine)} run(s) still going ("
                                                f"{', '.join(r['run_id'] for r in mine)}) -- wait for them or cancel one",
                                        code=CODE_BUSY)
            available = _available_memory_mb()
            if available is not None and available < MIN_AVAILABLE_MEMORY_MB:
                return await self._fail(status, f"not started: only {available} MB of memory available, a run needs "
                                                f"{MIN_AVAILABLE_MEMORY_MB} MB free -- wait for runs to end",
                                        code=CODE_BUSY)
            # A room holds no files: its runs share it, resumes as well -- but one conversation goes on in one run
            # at a time, or two processes write the same session.
            if prior and prior.get("room") and any(r.get("resumes") == prior["claude_session"] for r in running):
                return await self._fail(status, "resume: another run goes on with that conversation",
                                        code=CODE_RESUME)
            if prior and not prior.get("room") and any(r.get("worktree") == prior["worktree"] for r in running):
                return await self._fail(status, "resume: another run works in that worktree", code=CODE_RESUME)
            run_id = secrets.token_hex(6)
            # Held until the call has answered: while it is in flight this instance answers for the run, its
            # watch dead or not -- a sweep would stop it as one whose call never answered (_orphan_stop).
            self._starting.add(run_id)
            started = False
            # A plain executor future, not a task: a sweep that cancels every
            # task at the loop's end does not reach it. In a copy of this context, as asyncio.to_thread runs a
            # call: the run's grant takes along what the calling run holds (grants.issue).
            prepare = asyncio.get_running_loop().run_in_executor(None, contextvars.copy_context().run, functools.partial(
                self._prepare, run_id, task, mode, workdir, prior, user_id, session_id, schema, asked_run_s,
                utilization, pin or None, str(params.get("_request_id") or run_id), gateway_url,
                # a grant its caller runs works in the caller's own session: nothing to bring along
                _session_vars(params.get("_agent"), session_id)
                if gateway and mode != "plan" and gateway_url and not gateway.get("runner") else None, eager, spec,
                model=model, effort=effort, with_caller=params.get("_background", True) is False,
                inline_task=inline_task, run_parts=run_parts, task_tool_name=task_tool_name,
                task_gateway=task_gateway, media_dir=media_dir, agy_files=agy_files, claude_images=claude_images))
            try:
                try:
                    record = await asyncio.shield(prepare)
                except asyncio.CancelledError:
                    # The thread goes on and may still start the process: wait
                    # for it through any further cancel, then stop what it started.
                    while not prepare.done():
                        with contextlib.suppress(asyncio.CancelledError):
                            await asyncio.shield(prepare)
                    if not prepare.cancelled() and prepare.exception() is None:
                        record = prepare.result()
                        self._watch(record, record.pop("_proc"))
                        await self._stop_run(record, "stopped with the turn that started it")
                    raise
                except (cli.GitError, OSError) as exc:
                    # What keeps this run's own worktree or conversation from going on: a fresh run may start.
                    refused = {"code": CODE_RESUME} if prior and isinstance(exc, _NotResumable) else {}
                    return await self._fail(status, f"not started: {exc}", **refused)
                monitor = self._watch(record, record.pop("_proc"))
                started = True
            finally:
                if not started:
                    self._starting.discard(run_id)
        try:
            return await self._answer(status, record, monitor, task, mode, params.get("_request_id"),
                                      session_id, user_id, wake, kept=params.get("_background", True) is not False,
                                      label=params.get("_label"))
        finally:
            self._starting.discard(run_id)
            if self._stopped:
                # The plugin stopped while this call answered for the run: released now, for whoever takes over.
                with contextlib.suppress(OSError):
                    self._release(run_id)

    async def _answer(self, status, record: dict, monitor: asyncio.Task, task: str, mode: str,
                      request_id: Any, session_id: str, user_id: str, wake: bool = True, *, kept: bool = True,
                      label: Any = None) -> dict[str, Any]:
        """run_task once the run is going: waits for its end up to wait_s, then answers in full or with the
        run id and a wake -- none when the caller waits with get_run itself (wake false: a state machine, whose
        session has nobody to wake).

        ``kept`` False (the caller's ``_background``): the run's view is live only, no background run with a
        sub-session of its own -- for a run that is its caller's model call (llm_coding_cli), which ends with that
        call: kept, every model call left a sub-session holding the whole conversation. ``label``: what the view
        shows as its task instead of the task itself."""
        run_id = record["run_id"]
        shown = label if isinstance(label, str) and label.strip() else task
        live = await LiveRun.open(request_id, shown, Path(record.get("worktree") or "."),
                                  system_config=self.system_config, parent=session_id if kept else "",
                                  user_id=user_id, on_cancel=self._stopper(run_id, record), label=self.label)
        if live is not None:
            self._live[run_id] = live
            if live.background is not None:
                # for a process that takes the run over: its view goes on in the same sub-session
                with contextlib.suppress(OSError):
                    self._file(run_id, "view").write_text(json.dumps({**live.view, "task": shown}),
                                                          encoding="utf-8")
        self._listeners[run_id] = status
        sub_agent = False
        try:
            try:
                await status.progress(f"run {run_id} started on {record['branch'] or 'its room'} ({mode})")
                await asyncio.wait_for(asyncio.shield(monitor), timeout=self.wait_s)
            except asyncio.TimeoutError:
                pass
            finally:
                self._listeners.pop(run_id, None)
            if not self._ended(run_id):
                sub_agent = await self._is_sub_agent(session_id, user_id)
        except asyncio.CancelledError:
            if asyncio.current_task().cancelling():
                # The turn was stopped before the call answered: the run goes with
                # it. Once the call has answered with a run id, the run is on its own.
                await self._stop_run(record, "stopped with the turn that started it")
                raise
            # No turn was stopped: the plugin was, and its watch with it. The run goes as well -- its caller has
            # no run id yet -- unless its process has ended: a late stop would make its own failure a cancel.
            # The call answers how it ended instead of passing the cancel on.
            if alive(record.get("pid"), record.get("pid_started")):
                await self._stop_run(record, "stopped with the plugin, while the call that started it waited")
            if await asyncio.to_thread(self._finalize, run_id) is None:
                # The cancelled watch's finalize still runs in its thread: wait for that end, as _monitor does.
                for _ in range(int(CLAIM_WAIT_S / 0.5)):
                    if self._ended(run_id):
                        break
                    await asyncio.sleep(0.5)
            if self._ended(run_id):
                await self._end_view(run_id)      # the cancelled watch did not
            if not self._ended(run_id):
                sub_agent = await self._is_sub_agent(session_id, user_id)
        # Only an end on disk is answered in full: a watch that ended early (a broken status channel, the plugin
        # stopped, a finalize still under way) leaves the run going -- it is answered as going, with its wake.
        if self._ended(run_id):
            # The watch may have seen the end before the view was open (a run refused at once): it ended nothing,
            # and let go of nothing either.
            await self._end_view(run_id)
            if run_id not in self._monitors:
                self._live.pop(run_id, None)
            return await self._finished(status, run_id, session_id)
        # No await from the look above to the armed wake: a monitor still
        # watching rings when the run ends, after the wake is there.
        answer = self._running_report(self._load(run_id) or record)
        answer.update(self._arm_wake(run_id, session_id, user_id, sub_agent) if wake else {
            "wake": False, "wake_note": f"no wake asked; {self.name}_get_run with wait_s waits for the end of run {run_id}"})
        try:
            await status.end(f"run {run_id} still going after {self.wait_s:.0f} s"
                             + (", wake armed" if answer["wake"] else ", no wake"))
        except BaseException as e:
            # Stopped before the answer went out, or the status channel broke: the caller never got
            # the run id. As while waiting, the run goes, and no wake rings for it.
            self._drop_wake(run_id)
            if alive(record.get("pid"), record.get("pid_started")):     # an ended run keeps its own end
                await self._stop_run(record, "stopped with the turn that started it" if isinstance(e, asyncio.CancelledError)
                                     else f"its answer could not be sent ({type(e).__name__})")
            raise
        # The caller gets the run id now: a process taking the run over lets it go on (_orphan_stop). Not
        # marked, the run is stopped should its owner die.
        with contextlib.suppress(OSError):
            self._file(run_id, "answered").touch()
        # A stop of the turn now handed the run takes the run along (_monitor); its watch is still on, or the run
        # has ended and nothing is left to stop. Only for a caller with a wake, a turn somebody can stop: one
        # without (a state machine) says with get_run's stop_if_cancelled whether its stop is the run's.
        token = _turn_token(request_id) if wake else None
        if token is not None and not monitor.done():
            self._turns[run_id] = token
        return answer

    def _ended(self, run_id: str) -> bool:
        return (self._load(run_id) or {}).get("state") in FINAL_STATES

    async def _callers_tools(self, gateway: dict, pin: Optional[dict], agent: Any,
                             named: Any) -> tuple[list[str], Any] | str:
        """(the tool names a run in a `caller` workdir reaches, the agent that runs them) -- or why it cannot start.

        The agent is the one that made the call: the tool call's own (_agent), or, for a run that is an agent's
        model call (llm_coding_cli), the run's. Its tools are what it may call itself (its allowlist), under the
        run's bindings and the workdir's patterns (the gateway narrows to both), and of those the ones ``named``
        (the tools of the model call the run answers; None: all of them). This instance's own tools stay out: a
        run does not start runs of itself."""
        from plugins.mcp_gateway import grants

        if agent is None:
            from agent_system.core.request_context import current_run_agent
            agent = current_run_agent.get()
        if named is not None and not (isinstance(named, (list, tuple)) and all(isinstance(n, str) for n in named)):
            return "_tools: the names of the caller's tools, a list"
        if named is not None and not named:
            return [], agent        # the call names none: nothing to hand on, whoever made it
        if agent is None or not callable(getattr(agent, "dispatch_tool_call", None)):
            return ("this workdir hands its caller's own tools to the run (gateway caller), and no agent made "
                    "this call")
        try:
            visible = await grants.tool_names(gateway["instance"], gateway["tools"], pin, runner=agent)
        except LookupError as exc:
            said = str(exc)
            return said if "mcp gateway" in said else f"mcp gateway: {said}"
        own = f"{self.name}_"
        return [n for n in visible if not n.startswith(own) and (named is None or n in named)], agent

    async def get_run(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        session_id = str(params.get("_session_id") or "")
        record = self._own(params.get("run_id"), str(params.get("_user_id") or ""))
        if record is None:
            return await self._fail(status, f"no run {str(params.get('run_id'))[:20]} of yours")
        run_id = record["run_id"]
        wait_s = _bounded(params.get("wait_s"), 0, 0, 600)
        if wait_s is None:
            return await self._fail(status, "wait_s: seconds, a number from 0 to 600")
        stop = params.get("stop_if_cancelled", False)
        if not isinstance(stop, bool):
            return await self._fail(status, "stop_if_cancelled: true or false")
        deadline = time.monotonic() + wait_s
        try:
            while True:
                record = await self._settle(run_id, session_id)
                if record.get("state") in FINAL_STATES or time.monotonic() >= deadline:
                    break
                await asyncio.sleep(min(POLL_S * 2, max(0.0, deadline - time.monotonic())))
        except asyncio.CancelledError:
            # A caller that waits here for the run's whole length (a state machine, wake false) asks for run_task's
            # rule: its stop -- a terminate, a timeout, the hive shutting down its runs -- stops the run, which would
            # go on building where its slot is given to the next. The cancel stays what is raised.
            if stop and asyncio.current_task().cancelling():
                record = self._load(run_id) or record
                if record.get("state") == "running" and alive(record.get("pid"), record.get("pid_started")):
                    try:
                        await self._stop_run(record, "stopped with the caller that waited for it")
                    except OSError as exc:
                        logger.warning("coding_cli: run %s not stopped with its caller: %s", run_id, exc)
            raise
        if record.get("state") in FINAL_STATES:
            return await self._finished(status, run_id, session_id)
        answer = self._running_report(record)
        await status.end(f"run {run_id} running, {len(answer['last_actions']['content'])} recent action(s)")
        return answer

    async def quota(self, params: dict[str, Any]) -> dict[str, Any]:
        """The subscription's windows as last reported -- asked anew when that is older than QUOTA_FRESH_S (run_task
        asks only when it would refuse: the guard needs no fresher state to let a run pass), a window past its reset
        at 0 -- with when they were reported (as_of), and the budget limit a run would be refused for now (limit, as
        run_task's: None when none), at the instance's threshold, or the lower one asked. Nothing known: known
        false, no limit -- nothing to go by refuses nothing."""
        status = params.get("_status") or _NoStatus()
        if self.agy:
            # Not offered (schema.yaml); called by name it says why instead of "below 80 %".
            return await self._fail(status, "Antigravity reports no subscription windows: there is nothing to show")
        utilization = params.get("max_window_utilization")
        if utilization is not None and not _utilization_ok(utilization):
            return await self._fail(status, "max_window_utilization: a share above 0 and at most 1")
        threshold = min(utilization or 1.0, self.max_utilization)
        state = await self._quota_now(threshold, str(params.get("_user_id") or ""), ask_when_old=True)
        now = time.time()
        limit = cli.quota_limit(state, threshold, now)
        answer = {"status": "success", "known": isinstance(state, dict), "windows": cli.windows(state, now),
                  "threshold": threshold, "limit": limit}
        if answer["known"]:
            reported = state.get("reported_at")
            if not isinstance(reported, (int, float)):   # a file from before reported_at: its mtime
                try:
                    reported = (self._root() / "quota.json").stat().st_mtime
                except OSError:
                    reported = None
            if reported is not None:
                with contextlib.suppress(OverflowError, OSError, ValueError):   # a stamp no clock has
                    answer["as_of"] = cli._when(reported)
        await status.end(cli.limit_text(limit) if limit else f"below {threshold:.0%}")
        return answer

    async def cancel_run(self, params: dict[str, Any]) -> dict[str, Any]:
        status = params.get("_status") or _NoStatus()
        session_id = str(params.get("_session_id") or "")
        record = self._own(params.get("run_id"), str(params.get("_user_id") or ""))
        if record is None:
            return await self._fail(status, f"no run {str(params.get('run_id'))[:20]} of yours")
        run_id = record["run_id"]
        # Only a process still there is cancelled: a run that ended on its own
        # keeps its outcome, even when nobody has looked at it yet.
        if record.get("state") == "running" and alive(record.get("pid"), record.get("pid_started")):
            await self._stop_run(record, "cancelled on request")
            monitor = self._monitors.get(run_id)
            if monitor is not None:
                await asyncio.wait([monitor], timeout=CLAIM_WAIT_S)
        elif record.get("state") == "running" and not record.get("pid"):
            # Still being started: the owner's monitor stops it once it runs.
            self._stop(run_id, "cancelled on request")
        # A run another live instance owns is finalized there: wait for it.
        for _ in range(int(CLAIM_WAIT_S / 0.5)):
            record = await self._settle(run_id, session_id)
            if record.get("state") in FINAL_STATES:
                break
            await asyncio.sleep(0.5)
        if record.get("state") not in FINAL_STATES:
            answer = self._running_report(record)
            answer["note"] = f"the stop is sent and the run is still ending -- look again with {self.name}_get_run"
            await status.error(f"run {run_id}: stop sent, still ending")
            return answer
        return await self._finished(status, run_id, session_id)

    # ── a run's life ──

    def _stopper(self, run_id: str, record: dict):
        """Stop from outside the turn -- the chat's Stop on the run's box (core/background_runs)."""
        async def stop() -> None:
            await self._stop_run(self._load(run_id) or record, "stopped from the chat")
        return stop

    async def _reopen_view(self, record: dict) -> None:
        """The view of a run this process takes over, where the process that started it kept one (_answer)."""
        run_id = record["run_id"]
        try:
            view = json.loads(self._file(run_id, "view").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        live = await LiveRun.reopen(view, str(view.get("task") or ""), Path(record.get("worktree") or "."),
                                    system_config=self.system_config, on_cancel=self._stopper(run_id, record),
                                    label=_label(record))
        if live is not None:
            self._live[run_id] = live

    def _stop(self, run_id: str, reason: str) -> None:
        """Why the run ends early; _finalize reads it unless the run finished anyway."""
        self._file(run_id, "cancel").write_text(reason, encoding="utf-8")

    async def _stop_run(self, record: dict, reason: str) -> None:
        self._stop(record["run_id"], reason)
        await asyncio.to_thread(cli.kill_tree, record.get("pid"), record.get("pid_started"))

    def _task_blocks(self, workdir: str, task: str, fresh: bool) -> list[str]:
        """The task cut where an earlier task of the room ended, the longest one it begins with: the API cached that
        one at its end, and only a block ending there reads it back (claude_input). A fresh run's ends are kept for
        the next; a resume goes on in its own conversation, its task begins nothing. Kept in this process, the last
        RECENT_TASKS of the room: what another process started, or what is gone, is written anew."""
        if not fresh:
            return [task]
        recent = self._recent_tasks.setdefault(workdir, collections.deque(maxlen=RECENT_TASKS))
        ends: tuple[int, ...] = ()
        for length, digest, cuts in sorted(recent, key=lambda r: -r[0]):
            if length <= len(task) and hashlib.sha256(task[:length].encode()).hexdigest() == digest:
                ends = cuts
                break
        if ends and not task[ends[-1]:].strip():
            # Nothing but blank after it: a block of blanks only is refused by the API.
            cuts = (*ends[:-1], len(task))
        else:
            cuts = (*ends, len(task))
        entry = (len(task), hashlib.sha256(task.encode()).hexdigest(), cuts)
        if entry not in recent:
            recent.append(entry)
        return [task[a:b] for a, b in zip((0, *cuts), cuts)]

    @staticmethod
    def _pending_task_parts(prior: Optional[dict]) -> Optional[task_parts.TaskParts]:
        """Unfinished outsourced task parts kept from a prior run, so a resume can read what remained unread."""
        if not prior or not prior.get("unread_parts"):
            return None
        found = task_parts.get(str(prior.get("run_id") or ""))
        return found if found is not None and found.unread_count() > 0 else None

    async def _task_gateway(self, active_gateway: Optional[dict],
                            configured_gateway: Optional[str]) -> tuple[Optional[str], str]:
        """Resolve a serving MCP gateway instance and URL for a run's local task-part tool, or (None, '').

        When ``active_gateway`` is set (the run needs its workdir's runner gateway in edit mode), only that
        gateway is tried -- never another gateway whose URL would mismatch the grant issued in _start.
        """
        from plugins.mcp_gateway import grants

        if active_gateway is not None:
            candidates = [active_gateway["instance"]]
        else:
            candidates = []
            for name in (configured_gateway, grants.available()):
                if name and name not in candidates:
                    candidates.append(name)
        for name in candidates:
            try:
                return name, await grants.address(name)
            except (LookupError, OSError):
                continue
        return None, ""

    def _prepare(self, run_id: str, task: str, mode: str, workdir: str, prior: Optional[dict],
                 user_id: str, session_id: str, schema: Optional[dict] = None,
                 asked_run_s: Optional[float] = None, asked_utilization: Optional[float] = None,
                 pin: Optional[dict] = None, request_id: str = "", gateway_url: str = "",
                 session_vars: Optional[dict] = None, eager: Sequence[str] = (),
                 spec: Optional[dict] = None, *, model: Optional[str] = None,
                 effort: Optional[str] = None, with_caller: bool = False,
                 inline_task: Optional[str] = None, run_parts: Optional[task_parts.TaskParts] = None,
                 task_tool_name: str = "", task_gateway: Optional[str] = None,
                 media_dir: str = "", agy_files: Sequence[tuple[str, bytes]] = (),
                 claude_images: Sequence[dict[str, str]] = ()) -> dict:
        """Worktree, command line and record, then the process (sync, off the loop). `spec`: the workdir as
        run_task found it -- its gateway as this run gets it (a caller's tools by name, the agent that runs
        them). `model`, `effort`: this call's, else the instance's. `with_caller`: the run is its caller's model
        call (_orphan_stop)."""
        (self._root() / "runs").mkdir(parents=True, exist_ok=True)
        spec = spec if spec is not None else self._live_workdirs()[workdir]
        # A caller may add a workdir of its own at run time, without the key: one with files.
        room = _in_room(spec, prior)
        if prior:
            worktree, branch = Path(prior["worktree"]), prior["branch"]
        elif room:
            # Its one room, the same folder for every run (cli.claude_input): no worktree, nothing to commit.
            worktree, branch = self._root() / "rooms" / workdir, ""
            _make_room(worktree)
        else:
            worktree, branch = self._root() / "worktrees" / run_id, f"coding_cli/{run_id}"
        if room and not worktree.exists():
            raise OSError(f"the room {worktree} is gone" if prior else
                          f"the room {worktree} could not be made -- the log says why")
        if room and not (worktree / ".git").is_dir():
            # It would show the git status of a repository around it (the project's), in every run's prefix.
            raise OSError(f"the room {worktree} is no repository of its own -- remove the folder")
        try:
            made = (cli.Worktree(prior["base"], prior.get("git_dir") or "", prior.get("hidden") or []) if prior
                    else cli.Worktree("", "", []) if room
                    else cli.make_worktree(spec["path"], worktree, branch, spec["exclude"]))
            if not prior and not room:
                cli.seed_worktree(spec["path"], worktree, spec.get("seed") or ())
            return self._start(run_id, task, mode, workdir, prior, user_id, session_id, worktree, branch, made, schema,
                               asked_run_s, asked_utilization, pin, request_id or run_id, gateway_url, session_vars,
                               eager, spec, model=model, effort=effort, with_caller=with_caller,
                               inline_task=inline_task, run_parts=run_parts, task_tool_name=task_tool_name,
                               task_gateway=task_gateway, media_dir=media_dir, agy_files=agy_files,
                               claude_images=claude_images)
        except BaseException:
            issued = run_id in _GRANTS
            _revoke(run_id)
            task_parts.discard_run(run_id)
            if self.agy and issued:     # only the file written here: one the branch carries is the user's
                with contextlib.suppress(OSError):
                    cli.agy_gateway(worktree, "", None)
            if self.agy and media_dir:
                with contextlib.suppress(OSError):
                    cli.agy_remove_media(worktree, media_dir)
            # Answered "not started": no MCP file is left (a url may hold a key in its path), and for a fresh
            # run no worktree or branch that no answer names.
            with contextlib.suppress(OSError):
                self._file(run_id, "mcp.json").unlink(missing_ok=True)
            if not prior and not room:     # the room stays: other runs work in it
                cli.remove_worktree(spec["path"], worktree, branch)
            raise

    def _start(self, run_id: str, task: str, mode: str, workdir: str, prior: Optional[dict], user_id: str,
               session_id: str, worktree: Path, branch: str, made: cli.Worktree, schema: Optional[dict] = None,
               asked_run_s: Optional[float] = None, asked_utilization: Optional[float] = None,
               pin: Optional[dict] = None, request_id: str = "", gateway_url: str = "",
               session_vars: Optional[dict] = None, eager: Sequence[str] = (),
               spec: Optional[dict] = None, *, model: Optional[str] = None,
               effort: Optional[str] = None, with_caller: bool = False,
               inline_task: Optional[str] = None, run_parts: Optional[task_parts.TaskParts] = None,
               task_tool_name: str = "", task_gateway: Optional[str] = None,
               media_dir: str = "", agy_files: Sequence[tuple[str, bytes]] = (),
               claude_images: Sequence[dict[str, str]] = ()) -> dict:
        spec = spec if spec is not None else self._live_workdirs()[workdir]
        resume = prior["claude_session"] if prior else ""
        asked_model, asked_effort = model, effort
        model = model or self.model
        effort = self.effort if effort is None else effort
        if self.agy and effort and model.endswith(tuple(f"-{level}" for level in EFFORTS)):
            effort = ""     # agy refuses a model id that names its level with an effort beside it (__init__)
        # Where the run started, not what the workdir says now: a resume goes on in the room, file tools or not.
        room = _in_room(spec, prior)
        unsafe = cli.agy_unsafe(worktree) if self.agy else []
        if unsafe:
            # agy would run them, hooks without asking (run.py, AGY_SETTINGS).
            raise _NotResumable(f"the worktree carries {', '.join(unsafe)} -- agy would load and run it; take it "
                                f"out of the repository (or the branch) first")
        # The call's own limit, shorter only; else the instance's. The asked one is kept as asked: a resume
        # inherits it, held to the instance's limit as it is then.
        max_run_s = min(asked_run_s, self.max_run_s) if asked_run_s else self.max_run_s
        if resume and not _SESSION.fullmatch(resume):
            raise _NotResumable(f"run {prior['run_id']} holds no usable session id")
        # Plan mode only reads: no server whose tools could write. A run-scoped read_task_part local tool is
        # strictly read-only on this run's own task, so it may still load in plan mode or without runner tools.
        servers = spec["mcp_servers"] if mode != "plan" else {}
        gateway = spec["gateway"] if mode != "plan" else None
        local_tools = {task_tool_name: run_parts.local_tool()} if (run_parts is not None and task_tool_name) else None
        gw_instance = gateway["instance"] if gateway else (task_gateway if local_tools else None)
        token, url = None, ""
        if gateway or local_tools:
            from plugins.mcp_gateway import grants
            try:
                # Under the caller's id (cost attribution by prefix), its own per run: two runs of one turn,
                # or a resume, count their calls apart.
                token = grants.issue(user_id, gateway["tools"] if gateway else [],
                                     request_id=f"{request_id or run_id}_{run_id}",
                                     pinned=pin if gateway else None,
                                     allowed=gateway["allowed"] if gateway else None,
                                     session_id=session_id or None,
                                     session_vars=session_vars if gateway else None,
                                     ttl_s=max_run_s + GRANT_SLACK_S, gateway=gw_instance or "mcp_gateway",
                                     runner=gateway.get("runner") if gateway else None,
                                     local_tools=local_tools)
            except (LookupError, ValueError) as exc:
                raise OSError(f"mcp gateway: {exc}") from None
            _GRANTS[run_id] = token
            if run_parts is not None:
                task_parts.keep(run_id, run_parts)
            url = gateway_url
        env, values = {**cli.child_env(self.pass_env), **self.env}, {}
        if self.agy:
            # One per ScarabHive user: what agy keeps there (conversations for a resume, memories) is not handed
            # from one user's runs to another's. The local operator of an agent-run process acts as the admin
            # and uses the admin's (operator_account).
            home_user = str(operator_account(user_id, getattr(self.system_config, "auth", None)))
            cli.agy_home(self._root() / "agy_home" / (re.sub(r"[^A-Za-z0-9_-]", "_", home_user)[:60] or "_"), env)
        else:
            # Claude Code gives up on an MCP tool that says nothing for 5 min (its default): a tool that works
            # longer without a word was given up on and called again. The run's own limit bounds a call.
            env["CLAUDE_CODE_MCP_TOOL_IDLE_TIMEOUT"] = str(round(max_run_s * 1000))
        if servers or (token and not self.agy):
            mcp, config = self._file(run_id, "mcp.json"), {}
            for name, cfg in servers.items():
                headers = {}
                # Built now, so a rotated token applies. The file names a variable, the value is only in the
                # child's environment: Claude Code expands ${VAR} in a header (M-CC-10).
                for header, value in build_auth_headers(getattr(cfg, "auth", None)).items():
                    var = f"CODING_CLI_MCP_{len(values)}"
                    values[var], headers[header] = value, f"${{{var}}}"
                config[name] = {"type": "sse" if _transport(cfg) in _SSE_ALIASES else "http", "url": cfg.url,
                                "headers": headers}
            if token:
                var = f"CODING_CLI_MCP_{len(values)}"
                values[var] = f"Bearer {token}"
                config[cli.GATEWAY_SERVER] = {"type": "http", "url": url, "headers": {"Authorization": f"${{{var}}}"}}
            mcp.write_text(json.dumps({"mcpServers": config}, indent=1), encoding="utf-8")
            env.update(values)
        else:
            mcp = self._no_mcp()
        rules = worktree / "CLAUDE.md"
        if self.agy:
            if token:
                agy_eager = list(eager)
                if task_tool_name and local_tools and task_tool_name not in agy_eager:
                    agy_eager.append(task_tool_name)
                cli.agy_gateway(worktree, url, token, agy_eager)
            if media_dir and agy_files:
                cli.agy_write_media(worktree, media_dir, agy_files)
            cmd = cli.build_agy_command(self.command, mode=mode, model=model, effort=effort,
                                        resume=resume, json_schema=schema)
        else:
            cmd = cli.build_command(self.command, mode=mode, mcp_config=mcp, allowed_commands=self.allowed_commands,
                                    mcp_servers={**{n: (getattr(c, "tools", None) and c.tools.blocked) or []
                                                    for n, c in servers.items()},
                                                 **({cli.GATEWAY_SERVER: []} if token else {})},
                                    model=model, effort=effort,
                                    resume=resume, rules=rules if rules.is_file() else None, json_schema=schema,
                                    web=spec["web"], web_with_shell=self.web_with_shell,
                                    files=not room, stream_input=bool(claude_images))
        record = {"run_id": run_id, "instance_name": self.name, "cli": self.cli,
                  "max_run_s": max_run_s, "asked_run_s": asked_run_s,
                  "asked_utilization": asked_utilization,
                  "asked_model": asked_model, "asked_effort": asked_effort,
                  # The run is its caller's model call: nobody reads its answer once the process that made the
                  # call is gone (_caller_gone) -- this one, whoever owns the run later.
                  "with_caller": dict(self._me) if with_caller else None,
                  "user_id": user_id,
                  "session_id": session_id, "workdir": workdir, "repo": str(spec["path"]),
                  "mode": mode, "task": task[:300], "worktree": str(worktree), "branch": branch, "base": made.base,
                  "git_dir": made.git_dir, "hidden": made.hidden, "json_schema": schema,
                  "prior": prior["run_id"] if prior else None, "state": "running", "started_at": time.time(),
                  "room": room, "resumes": resume or None,
                  "pin": pin, "gateway": gw_instance if token else None,
                  "media_dir": media_dir or None,
                  "outsourced_parts": run_parts.total if run_parts is not None else None,
                  # Read at the end, by whichever instance finalizes: the starting one's bound.
                  "max_result_chars": self.max_result_chars,
                  "owner": self._me}
        # As bytes: the file is the CLI's stdin, and text mode on Windows ends every line with CR LF -- the
        # task the CLI read was not the one it was given (and a CR LF in it became CR CR LF).
        if self.agy:
            # Before the task, the same for every run in the workdir with the same tools: the cached prefix stays
            # one. A pin that leaves a tool out (eager names the grant's tools under the run's bindings) changes it,
            # as it changes the tool declarations ahead of it -- and so does an outsourced task's part tool: such a
            # run shares its prefix only with others that have one (task_parts puts its notice after the head).
            note = cli.agy_note(gateway["tools"] if gateway and token else None,
                                eager if gateway and token else (),
                                task_tool=task_tool_name if local_tools and token else "")
            stdin = cli.agy_input(note + (inline_task if inline_task is not None else task))
        elif room or claude_images:
            blocks = self._task_blocks(workdir, task, prior is None) if room else [task]
            stdin = cli.claude_input(blocks, images=claude_images)
        else:
            stdin = task
        self._file(run_id, "task").write_bytes(stdin.encode("utf-8"))
        self._save(record)
        try:
            proc = cli.launch(cmd, worktree, env, self._file(run_id, "task"),
                              self._file(run_id, "jsonl"), self._file(run_id, "err"))
        except OSError as exc:
            record.update(state="failed", ended_at=time.time(), note=f"{self.label} did not start: {exc}")
            if prior is None:
                # _prepare removes the worktree and branch: the record must not name them.
                for key in ("worktree", "branch", "base", "git_dir", "hidden"):
                    record.pop(key, None)
            self._save(record)
            raise
        record.update(pid=proc.pid, pid_started=cli.process_start(proc.pid))
        try:
            self._save(record)
        except OSError:
            # Answered "not started", it must not be running either.
            cli.kill_tree(proc.pid, record["pid_started"])
            raise
        return {**record, "_proc": proc}

    def _watch(self, record: dict, proc) -> asyncio.Task:
        run_id = record["run_id"]
        monitor = asyncio.create_task(self._monitor(record, proc))
        self._monitors[run_id] = monitor
        monitor.add_done_callback(lambda _t: self._monitors.pop(run_id, None))
        return monitor

    async def _store_report(self, events: list[dict]) -> None:
        rate_limit = cli.outcome(events)["rate_limit"]
        if rate_limit:
            await asyncio.to_thread(self._store_quota, rate_limit)

    async def _monitor(self, record: dict, proc) -> None:
        """Progress while a tool call waits, the time limit, the end, the ring.
        proc is None for a run another process started: its pid is watched."""
        run_id, root = record["run_id"], Path(record.get("worktree") or ".")
        going = ((lambda: proc.poll() is None) if proc is not None
                 else (lambda: alive(record.get("pid"), record.get("pid_started"))))
        offset, deadline = 0, float(record.get("started_at") or time.time()) + self._limit_s(record)
        stopped, answered = False, None
        adopted = proc is None      # what it reads first is the run's past
        try:
            while going():
                await asyncio.sleep(POLL_S)
                if not stopped and self._file(run_id, "cancel").exists():
                    # A stop sent while the run had no process yet (cancel_run).
                    await asyncio.to_thread(cli.kill_tree, record.get("pid"), record.get("pid_started"))
                    stopped = True
                elif not stopped and proc is None and self._caller_gone(record):
                    # A run taken over from the process whose model call it was, which has ended since.
                    await self._stop_run(record, "stopped: the model call it answered ended with its process")
                    stopped = True
                elif not stopped and self._turn_stopped(run_id):
                    # Its wake first: the turn that would be woken is the one the viewer stopped.
                    self._drop_wake(run_id)
                    await self._stop_run(record, "stopped with the turn it was handed to")
                    stopped = True
                elif time.time() > deadline:
                    limit = self._limit_s(record) / 60
                    await self._stop_run(record, f"stopped after the time limit of {limit:.0f} min")
                    deadline, stopped = float("inf"), True
                found, offset = cli.events_from(self._file(run_id, "jsonl"), offset)
                # At once, not at the run's end: a run reports from near its start on, as its usage changes, and the
                # runs started before it ends would go by what was true minutes ago. Stored only as it comes, by
                # this watch: an old report, stored later, would undo newer ones and look new itself (a refusal it
                # brings is asked anew only QUOTA_FRESH_S later). So not what an adopting watch reads first, and
                # not at a run's end (_finalize).
                if not adopted:
                    await self._store_report(found)
                adopted = adopted and not offset    # a read that failed read nothing of the past yet
                if found and (answered is not None or any(event.get("type") == "result" for event in found)):
                    # Counted from its last word after a result: a CLI that goes on working after it is left to.
                    answered = time.time()
                elif answered is not None and not stopped and time.time() - answered > RESULT_GRACE_S:
                    # Its result is written and it says nothing more, nor exits: ended, the result stands
                    # (finalize: a success result wins over a stop that came after it).
                    logger.warning("coding_cli: run %s still going %.0f s after its result, ended", run_id,
                                   time.time() - answered)
                    await asyncio.to_thread(cli.kill_tree, record.get("pid"), record.get("pid_started"))
                    stopped = True
                listener, live = self._listeners.get(run_id), self._live.get(run_id)
                if listener is None and live is None:
                    continue
                if live is not None:
                    await live.feed(found)
                if listener is None:
                    continue
                # At most one line per poll: the rest is counted, not lost from the record.
                # A live view shows each tool call as a line of its own, with its result.
                lines = [line for event in found for line in cli.actions(event, root, tools=live is None)]
                if lines:
                    await listener.progress(lines[-1] if len(lines) == 1 else f"{lines[-1]} (+{len(lines) - 1})")
            if self._turn_stopped(run_id):
                # Ended on its own -- the run was being stopped already (a cancel, the time limit), and the loop
                # looked no more when its turn was stopped: no wake for that turn either.
                self._drop_wake(run_id)
            # What the process wrote between the last poll and its exit.
            found = cli.events_from(self._file(run_id, "jsonl"), offset)[0]
            if not adopted:
                await self._store_report(found)
            live = self._live.get(run_id)
            if live is not None:
                await live.feed(found)
            if await asyncio.to_thread(self._finalize, run_id) is None:
                # Somebody else ends it: wait for that end, then ring if they did not.
                for _ in range(int(CLAIM_WAIT_S / 0.5)):
                    if (self._load(run_id) or {}).get("state") in FINAL_STATES:
                        break
                    await asyncio.sleep(0.5)
            await self._end_view(run_id)
            self._ring(run_id)
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - a broken watch costs progress and the ring, never the process
            logger.exception("coding_cli: watching run %s failed", run_id)
        finally:
            live = self._live.pop(run_id, None)
            if live is not None:
                live.detach()   # a watch stopped before the end (the plugin stops): another takes the run over
            self._turns.pop(run_id, None)

    def _turn_stopped(self, run_id: str) -> bool:
        """Whether the turn the run was handed to has been stopped. Once that turn is over (its token is gone from
        the cancellation manager) the run is on its own and this forgets it: a stop of a later turn is not one of
        the turn that started the run."""
        token = self._turns.get(run_id)
        if token is None:
            return False
        if token.is_cancelled:
            self._turns.pop(run_id, None)
            return True
        if get_cancellation_manager().get_token(token.request_id) is not token:
            self._turns.pop(run_id, None)
        return False

    async def _settle(self, run_id: str, reader: str = "") -> dict:
        """The record, finalized first when its process is gone or past its
        time. An ended run counts as read by the session asking, and rings the
        one that asked to be woken."""
        record = self._load(run_id) or {"run_id": run_id, "state": "failed", "note": "the record is gone"}
        if record.get("state") == "running" and not self._owner_alive(record):
            if alive(record.get("pid"), record.get("pid_started")):
                reason = self._orphan_stop(record)
                if not reason:
                    return record
                await self._stop_run(record, reason)
            record = await asyncio.to_thread(self._finalize, run_id) or self._load(run_id) or record
        if record.get("state") in FINAL_STATES:
            if reader:
                self._mark_read(run_id, reader)
            await self._end_view(run_id)
            self._ring(run_id)
        return record

    async def _end_view(self, run_id: str) -> None:
        """The ended run's view ends with it, once -- whoever saw the end first: the watch, the call still waiting,
        a reader that settled a run no watch had (a watch that stopped first), or a sweep (a view nobody ended).
        The live view where this process holds one (its box gets the end live), else the background run its view
        file names (core/background_runs). The lease <id>.view-ended names who ends it -- one whose holder died
        over it is taken over -- and the view file is gone once it is ended."""
        record = self._load(run_id) or {}
        if record.get("state") not in FINAL_STATES:
            return
        live = self._live.get(run_id)
        view = self._file(run_id, "view")
        if live is None and not view.exists():
            return
        mine = (record.get("owner") or {}).get("instance") == self._instance
        if live is None and not mine and self._owner_alive(record):
            return   # its owner holds its view and ends it: what it fed last is not on disk yet
        if live is not None and live.background is not None:
            writes = live.background.kept
        else:
            writes = keeps_sessions() or not view.exists()    # no view kept: only its live box ends
        if not writes:
            # The end belongs in the run's sub-session, and this process keeps no sessions (a CLI that took the run
            # over): one that does ends the view at its next sweep. Said on disk -- the run's owner, alive, would
            # hold them off.
            if mine and not self._file(run_id, f"released-{self._instance}").exists():
                with contextlib.suppress(OSError):
                    self._release(run_id)
            return
        try:
            if not self._take(self._file(run_id, "view-ended")):
                return
        except OSError:
            return
        # Taken, the end is the run's: a stop of whoever got here (the plugin, a turn) must not cut it short.
        await asyncio.shield(self._close_view(run_id, record, live, view))

    def _take(self, lease: Path) -> bool:
        """Takes ``lease`` unless a live process holds it: one left by a process that died over its work is taken
        over."""
        if lease.exists():
            try:
                held = json.loads(lease.read_text(encoding="utf-8"))
            except ValueError:
                held = None
            if isinstance(held, dict):
                if _instance_alive(held):
                    return False
            elif time.time() - lease.stat().st_mtime < STALE_LEASE_S:
                return False                      # being written this moment
            lease.unlink(missing_ok=True)
        return _claim(lease, json.dumps(self._me))

    async def _close_view(self, run_id: str, record: dict, live: Optional[LiveRun], view: Path) -> None:
        said = await live.close(record) if live is not None else None
        if live is None or live.background is None:
            # No background run held here -- none was (the run ended where no watch kept it), or it could not be
            # opened again when the run was taken over: the view file names the sub-session that waits for its end.
            try:
                kept = json.loads(view.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                kept = None
            if isinstance(kept, dict) and kept.get("session") and keeps_sessions():
                answer = str(record.get("result") or "")
                state = record.get("state")
                said = await BackgroundRun.ended(
                    system_config=self.system_config, parent=str(kept.get("parent") or ""),
                    user_id=str(kept.get("user") or ""), run_id=str(kept.get("run") or ""),
                    agent=agent_name(_label(record)),
                    task=str(kept.get("task") or ""), session_id=str(kept.get("session") or ""),
                    state=state if state in ("done", "cancelled") else "failed", answer=answer,
                    reason=f"{_label(record)}: {record.get('note') or answer.strip()[:300] or 'the run failed'}")
        lease = self._file(run_id, "view-ended")
        if said is False:
            # The run events did not take the end (a store another writer held): the view stays, and the next sweep
            # says it again -- the sub-session has its end by then, nothing is written twice (BackgroundRun.ended).
            with contextlib.suppress(OSError):
                lease.unlink(missing_ok=True)
            return
        # Ended: nothing asks for it again. The view first -- without it the lease means nothing.
        for done in (view, lease):
            with contextlib.suppress(OSError):
                done.unlink(missing_ok=True)

    def _ring(self, run_id: str) -> None:
        """Wakes the session that asked for it, unless it read the end already.
        The lease <id>.rung names the ringer; a ringer that died or was stopped
        before the end leaves it to be rung again."""
        try:
            wake = json.loads(self._file(run_id, "wake").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(wake, dict) or (self._load(run_id) or {}).get("state") not in FINAL_STATES:
            return
        session_id, user_id = str(wake.get("session_id") or ""), str(wake.get("user_id") or "")
        lease = self._file(run_id, "rung")
        if self._was_read(run_id, session_id):
            self._drop_wake(run_id)
            return
        # wake_session judges the RINGER's depth: a woken process would take
        # the lease and wake nobody. Left untaken, a process that can ring does.
        # The run has ended: a one-shot process rings for it like any other.
        if woken_process() or wake_blocked(self.system_config, session_id, user_id, outlives_the_process=True):
            return
        try:
            if lease.exists():
                try:
                    held = json.loads(lease.read_text(encoding="utf-8"))
                except ValueError:
                    held = None
                if not isinstance(held, dict):
                    # Being written this moment -- or left so by a process
                    # that died between creating and writing it.
                    if time.time() - lease.stat().st_mtime < STALE_LEASE_S:
                        return
                elif held.get("done"):
                    self._drop_wake(run_id)
                    return
                elif _instance_alive(held):
                    return
                lease.unlink(missing_ok=True)
            if not _claim(lease, json.dumps({**self._me, "done": False})):
                return
        except OSError as exc:
            logger.debug("coding_cli: ring of run %s not taken now: %s", run_id, exc)
            return
        self._rings[run_id] = asyncio.create_task(self._deliver(run_id, session_id, user_id))
        self._rings[run_id].add_done_callback(lambda _t: self._rings.pop(run_id, None))

    def _drop_wake(self, run_id: str) -> None:
        """A wake that did its job: every sweep would look at it again."""
        with contextlib.suppress(OSError):
            self._file(run_id, "wake").unlink(missing_ok=True)

    async def _deliver(self, run_id: str, session_id: str, user_id: str) -> None:
        lease = self._file(run_id, "rung")
        try:
            await wake_session(self.system_config, session_id, user_id, what=f"coding_cli run {run_id}",
                               still_needed=lambda: not self._was_read(run_id, session_id))
        except asyncio.CancelledError:
            # Not rung to the end: the next sweep, here or elsewhere, rings again.
            lease.unlink(missing_ok=True)
            raise
        # The wake first: gone, nobody rings again, whether or not the lease says done.
        self._drop_wake(run_id)
        try:
            lease.write_text(json.dumps({**self._me, "done": True}), encoding="utf-8")
        except OSError as exc:
            logger.warning("coding_cli: lease of run %s not marked done: %s", run_id, exc)

    def _finalize(self, run_id: str) -> Optional[dict]:
        """Once per run, by whoever sees its end first: commit, changes, outcome."""
        claim_path = self._file(run_id, "final")
        if not _claim(claim_path):
            # A claim that never became an end: its process died while
            # finalizing (an API restart). Taken over, or the run stays
            # "running" for good.
            try:
                stale = time.time() - claim_path.stat().st_mtime > STALE_CLAIM_S
            except OSError:
                stale = False
            if not (stale and (self._load(run_id) or {}).get("state") == "running"):
                return None
            claim_path.touch()
        # Read once, at the start: a url (its path may hold a key) need not lie on disk any longer.
        with contextlib.suppress(OSError):
            self._file(run_id, "mcp.json").unlink(missing_ok=True)
        _revoke(run_id)
        record = self._load(run_id) or {"run_id": run_id}
        if record.get("cli") == "antigravity" and record.get("gateway") and record.get("worktree"):
            # Its token is not committed, and a resume would not start on it (agy_unsafe).
            with contextlib.suppress(OSError):
                cli.agy_gateway(Path(record["worktree"]), "", None)
        media_dir = str(record.get("media_dir") or "")
        if record.get("cli") == "antigravity" and media_dir and record.get("worktree"):
            with contextlib.suppress(OSError):
                cli.agy_remove_media(Path(record["worktree"]), media_dir)
        leftover = (record.get("cli") == "antigravity" and record.get("gateway") and record.get("worktree")
                    and (Path(record["worktree"]) / cli.AGY_ROOTS[0] / "mcp_config.json").exists())
        # Any run's, not only this one's: a folder an earlier run of the worktree could not remove would go on the
        # branch with a resume's commit (git add -A).
        media_leftover = bool(record.get("cli") == "antigravity" and record.get("worktree")
                              and (Path(record["worktree"]) / cli.AGY_MEDIA_DIR).exists())
        try:
            found = cli.outcome(cli.events(self._file(run_id, "jsonl")))
            result = found["result"] if isinstance(found["result"], dict) else None
            # notes are this plugin's words; details quote git and Claude Code,
            # whose output can carry what the run wrote.
            notes, details = [], []
            try:
                cancelled = self._file(run_id, "cancel").read_text(encoding="utf-8")
            except OSError:
                cancelled = ""
            # Without its worktree and git directory there is nothing to commit
            # -- never in the process's own directory.
            git_dir, base = str(record.get("git_dir") or ""), str(record.get("base") or "")
            worktree = Path(record["worktree"]) if record.get("worktree") and git_dir else None
            if leftover:
                # Its token is dead, but the branch would carry the file -- and no resume would start on it.
                notes.append("not committed: the gateway's MCP file could not be removed from the worktree")
            elif media_leftover:
                notes.append("not committed: temporary media files could not be removed from the worktree")
            elif record.get("mode") == "edit" and worktree and worktree.is_dir():
                try:
                    record["commit"] = cli.commit_all(worktree, git_dir, f"coding_cli {run_id}: {_first_line(record)}")
                except cli.GitError as exc:
                    notes.append("not committed, the changes are in the worktree")
                    details.append(str(exc))
            if worktree and worktree.is_dir() and base:
                try:
                    record["changes"] = cli.changes(worktree, git_dir, base)
                except cli.GitError as exc:
                    notes.append("changes not read")
                    details.append(str(exc))
            if found["session"]:
                record["claude_session"] = found["session"]
            if isinstance(found["model"], str) and found["model"]:
                record["model"] = found["model"]
            # Whether the model answered: a run killed before its result reports no tokens, and may have worked
            # for an hour (llm_coding_cli does not ask it again after a wait for the network)
            record["model_answered"] = bool(found["answered"])
            # A success result wins over a stop that came too late: a killed
            # run never gets as far as one.
            if result and not result.get("is_error") and result.get("subtype") == "success":
                record["state"] = "done"
            elif cancelled:
                record["state"] = "cancelled"
                notes.append(cancelled)
            else:
                record["state"] = "failed"
                # The subscription stopped it: said as a field (limit), as a refusal before the start is
                limit = cli.usage_limit(result, found["rate_limit"])
                if result and result.get("is_error") and result.get("api_error"):
                    # Claude Code's word for why (connection_failed: the API was not reached) -- the profile
                    # chain tells a network outage from a failed run by it (llm_coding_cli)
                    record["api_error"] = str(result["api_error"])
                if limit:
                    record["limit"] = limit
                    notes.append(f"stopped by the subscription: {cli.limit_text(limit)}")
                if not result:
                    try:
                        err = self._file(run_id, "err").read_text(encoding="utf-8", errors="replace").strip()
                    except OSError:
                        err = ""
                    notes.append(f"{_label(record)} ended without a result" + (", its stderr is in details" if err else ""))
                    if err:
                        details.append(err[-CAP_STDERR:])
            if result:
                # cost_usd: on the subscription a notional amount, the measure the stream reports (M-CC-7).
                text, cap = str(result.get("result") or ""), int(record.get("max_result_chars") or CAP_RESULT)
                record.update(result=text[:cap], result_cut=len(text) > cap,
                              subtype=result.get("subtype"), turns=result.get("num_turns"),
                              duration_s=round(float(result.get("duration_ms") or 0) / 1000),
                              denials=[_denial(d) for d in result.get("permission_denials") or []][:20],
                              cost_usd=result.get("total_cost_usd"), usage=_counts(result.get("usage")))
                if record.get("cli") == "antigravity":
                    try:
                        self._this_run_only(record)
                    except Exception:  # noqa: BLE001 - a count must not fail a run that ended well
                        logger.warning("coding_cli: run %s keeps agy's conversation counts", run_id, exc_info=True)
                output = result.get("structured_output")
                if output is not None:
                    size = len(json.dumps(output, ensure_ascii=False))
                    if size > self.max_output_chars:
                        # Cut, it would be no object of the schema any more.
                        notes.append(f"the structured output ({size} characters as JSON) is over "
                                     f"{self.max_output_chars} and "
                                     f"was dropped")
                    elif cli.nesting(output) > cli.MAX_NESTING:
                        notes.append(f"the structured output nests deeper than {cli.MAX_NESTING} and was dropped")
                    else:
                        record["output"] = output
            parts_obj = task_parts.get(run_id)
            if parts_obj is not None:
                unread = parts_obj.unread_list()
                if not unread:
                    task_parts.discard_parts(parts_obj)
                else:
                    record["unread_parts"] = unread
                    record["task_tool"] = f"mcp_{cli.GATEWAY_SERVER}_{parts_obj.tool_name}"
                    if record.get("state") == "done":
                        # A run that ended empty on a refused step did not answer yet: keep state="done" so a
                        # caller's refusal-resume handles it, while retaining TaskParts for that resume.
                        silent_denial = (not str(record.get("result") or "").strip()
                                         and record.get("output") is None and bool(record.get("denials")))
                        if not silent_denial:
                            record["state"] = "failed"
                            record["failed_unread"] = True
                            notes.append(f"{_label(record)} answered without reading outsourced task part(s) "
                                         f"{task_parts.format_ranges(unread)} (of {parts_obj.total})")
                    if not record.get("claude_session"):
                        task_parts.discard_run(run_id)
            record.update(ended_at=time.time(), abo=cli.windows(found["rate_limit"]), note="; ".join(notes),
                          details=details)
        except Exception as exc:  # noqa: BLE001 - a run must end in a state, whatever broke
            logger.exception("coding_cli: finalizing run %s failed", run_id)
            record.update(state="failed", ended_at=time.time(), note=f"finalizing failed: {exc}")
        self._save(record)
        return record

    def _this_run_only(self, record: dict) -> None:
        """An agy run's counts without the conversation it resumed.

        agy reports a resumed conversation whole: tokens, turns and duration of every run before it in, measured on
        a server (11.11.2026) to the token -- and every reader summed the earlier runs once more. Subtracted is the
        highest total known for the conversation (its id, not the prior run: a run may resume one that is not the
        conversation's last), kept in conversations/<id>.json by run; a run that brought no counts (killed, cut, 0
        tokens with the network gone) lowers nothing there. By run: a finalize taken over (its process died before
        the record was saved) subtracts what the others brought, not its own total once more. The CLI's own counts
        stay in the record as ``conversation``.
        """
        whole = {"usage": record.get("usage"), "turns": record.get("turns"), "duration_s": record.get("duration_s")}
        record["conversation"] = whole
        session = str(record.get("claude_session") or "")
        kept = self._root() / "conversations" / f"{session}.json" if _SESSION.fullmatch(session) else None
        before, runs = self._conversation_before(record, kept)
        if isinstance(whole["usage"], dict):
            seen = before.get("usage") if isinstance(before.get("usage"), dict) else {}
            record["usage"] = {k: max(0, v - int(seen.get(k) or 0)) for k, v in whole["usage"].items()}
        for key in ("turns", "duration_s"):
            if isinstance(whole[key], (int, float)) and isinstance(before.get(key), (int, float)):
                record[key] = max(0, whole[key] - before[key])
        if kept is not None:
            try:
                kept.parent.mkdir(parents=True, exist_ok=True)
                _replace(kept, json.dumps({"runs": {**runs, str(record.get("run_id") or ""): whole}}))
            except OSError:
                logger.warning("coding_cli: the conversation total of run %s was not kept", record.get("run_id"))

    def _conversation_before(self, record: dict, kept: Optional[Path]) -> tuple[dict, dict]:
        """(the highest total known for the record's conversation before it, the totals its file keeps by run): the
        file's, the record's own left out -- or, a conversation from before the file, the runs it resumed one after
        the other in that conversation, whose counts were the CLI's then."""
        try:
            if kept is not None and kept.is_file():
                known = json.loads(kept.read_text(encoding="utf-8"))
                if isinstance(known, dict):
                    # A file of one total, written before it was kept by run: what the runs before brought
                    runs = known["runs"] if isinstance(known.get("runs"), dict) else {"": known}
                    runs = {key: total for key, total in runs.items() if isinstance(total, dict)}
                    mine = str(record.get("run_id") or "")
                    return _highest(*(total for key, total in runs.items() if key != mine)), runs
        except (OSError, ValueError):
            pass
        before: dict = {}
        seen, prior_id = set(), record.get("prior")
        while prior_id and prior_id not in seen:
            seen.add(prior_id)
            prior = self._load(prior_id)
            # One of another conversation (agy started a new one for a resume) holds none of this one's counts;
            # a record without its id (no init event) says nothing either way
            mine, theirs = record.get("claude_session"), (prior or {}).get("claude_session")
            if not prior or (mine and theirs and mine != theirs):
                break
            before = _highest(before, prior.get("conversation") or prior)
            prior_id = prior.get("prior")
        # Kept as the file of one total is read: the next run and a finalize taken over subtract it as well
        return before, ({"": before} if before else {})

    # ── answers ──

    async def _finished(self, status, run_id: str, session_id: str) -> dict:
        record = self._load(run_id) or {"run_id": run_id, "state": "failed", "note": "the record is gone"}
        self._mark_read(run_id, session_id)
        changes = record.get("changes") or []
        # File names, denied paths and git's or Claude Code's messages are the run's words too.
        answer = {"status": "success", **{k: record.get(k) for k in (
            "run_id", "state", "mode", "workdir", "branch", "base", "commit", "worktree", "turns",
            "duration_s", "abo", "cost_usd", "usage", "model", "model_answered")}, "changes": _untrusted(changes),
            "denials": _untrusted(record.get("denials") or [])}
        hidden = record.get("hidden") or []
        if hidden:
            answer["hidden"] = hidden[:CAP_HIDDEN] + ([f"... {len(hidden) - CAP_HIDDEN} more"]
                                                      if len(hidden) > CAP_HIDDEN else [])
        if record.get("result") is not None:
            answer["result"] = _untrusted(record["result"])
            if record.get("result_cut"):
                answer["result_cut"] = True
        if record.get("output") is not None:
            # An object matching json_schema, filled from what the run read: data as much as the result.
            answer["output"] = _untrusted(record["output"])
        if record.get("note"):
            answer["note"] = record["note"]
        if record.get("limit"):
            answer["limit"] = record["limit"]
        if record.get("api_error"):
            answer["api_error"] = record["api_error"]
        if record.get("details"):
            answer["details"] = _untrusted(record["details"])
        if record.get("outsourced_parts"):
            answer["outsourced_parts"] = record["outsourced_parts"]
        if record.get("unread_parts"):
            answer["unread_parts"] = record["unread_parts"]
            if record.get("failed_unread"):
                answer["failed_unread"] = True
            if record.get("task_tool"):
                answer["task_tool"] = record["task_tool"]
        # Named with its repository: the caller's shell may stand in another one (it starts where the person did).
        # Forward slashes: inside a bash double quote a backslash before \, $ or " is eaten.
        git = f'git -C "{Path(record["repo"]).as_posix()}"' if record.get("repo") else "git"
        answer["next"] = (f"resume={run_id} continues this conversation; the run worked on no files" if record.get("room")
                          else f"resume={run_id} continues this conversation in the same worktree; nothing is merged "
                               f"-- {git} diff {str(record.get('base'))[:10]}..{record.get('branch')} shows it")
        files = len([c for c in changes if not c.startswith("...")])
        window = (record.get("abo") or {}).get("five_hour")
        line = (f"run {run_id} {record.get('state')}: {record.get('turns') or 0} turn(s), {files} file(s), "
                f"{record.get('duration_s') or 0} s" + (f", 5h window {window:.0%}" if window is not None else ""))
        if record.get("state") == "done":
            await status.end(line)
        else:
            await status.error(f"{line} -- {record.get('note') or record.get('subtype') or ''}"[:140])
        return answer

    def _running_report(self, record: dict) -> dict:
        root = Path(record.get("worktree") or ".")
        lines = [line for event in cli.events(self._file(record["run_id"], "jsonl")) for line in cli.actions(event, root)]
        return {"status": "success", "run_id": record["run_id"], "state": "running", "branch": record.get("branch"),
                "running_s": round(time.time() - float(record.get("started_at") or time.time())),
                "last_actions": _untrusted(lines[-LAST_ACTIONS:])}

    def _arm_wake(self, run_id: str, session_id: str, user_id: str, sub_agent: bool) -> dict:
        """Whether the session is rung at the end. Every refusal says what to do instead."""
        if woken_process():
            blocked = "this run was itself woken and ends with its turn"
        else:
            blocked = wake_blocked(self.system_config, session_id, user_id)
        if not blocked and sub_agent:
            blocked = "a sub-agent's session is never woken"
        if not blocked and not _SESSION_KEY.fullmatch(session_id):
            blocked = "this session cannot be watched"
        if blocked:
            return {"wake": False, "wake_note": f"{blocked}; you are not woken -- give run id {run_id} to whoever "
                                                f"asked; {self.name}_get_run with wait_s waits for its end"}
        self._file(run_id, "wake").write_text(json.dumps({"session_id": session_id, "user_id": user_id}),
                                              encoding="utf-8")
        return {"wake": True, "wake_note": f"you are woken when the run ends: give the user run id {run_id} and "
                                           f"end your turn, then read it with {self.name}_get_run. A one-shot "
                                           f"agent-cli run is never woken -- there, wait with {self.name}_get_run wait_s"}

    async def _is_sub_agent(self, session_id: str, user_id: str) -> bool:
        """wake_blocked leaves this out (core/session_presence/wake.py): a sub-agent's
        session is never woken. Asked off the loop, as it parses the session file."""
        presence = presence_for(self.system_config)
        if presence is None or not session_id:
            return False
        try:
            state = await asyncio.to_thread(presence.get, session_id, user_id)
        except Exception as exc:  # noqa: BLE001 - the run has started, nothing may raise now
            logger.warning("coding_cli: could not tell whether session %s is a sub-agent's: %s", session_id, exc)
            return False
        return bool(state and state.get("sub_agent"))


def _first_line(record: dict) -> str:
    return next((ln.strip() for ln in str(record.get("task") or "").splitlines() if ln.strip()), "")[:60]


def _denial(denial: Any) -> str:
    if not isinstance(denial, dict):
        return str(denial)[:120]
    args = denial.get("tool_input") if isinstance(denial.get("tool_input"), dict) else {}
    target = args.get("file_path") or args.get("command") or args.get("path") or ""
    return f"{denial.get('tool_name')} {' '.join(str(target).split())}".strip()[:120]
