"""What the service's parts share: its errors, its waits and limits, and the checks of a request's arguments."""

from __future__ import annotations

import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, Optional

from .engine.debugger import Breakpoint, Watchpoint, parse_points
from .engine.journal import resumable_failure
from .engine.run_constants import LEASE_SECONDS

logger = logging.getLogger("plugins.stategraph.service")  # one logger for the service, as before the split


NEW_MACHINE = """\
stategraph: 1
id: {id}
title: {title}
description: ""
initial: start
states:
  start:
    transitions:
      - target: done
  done:
    type: final
"""


def _canonical(value: Any) -> str:
    return json.dumps(value or {}, sort_keys=True, default=str)


def _other_request(row: dict[str, Any], machine_id: str, params: Optional[dict[str, Any]],
                   mocks: Optional[dict[str, Any]], mock_only: bool) -> str:
    """What differs between a run's row and a new request under its key: "" when it is the same request."""
    options = row.get("mocks") or {}
    differs = [name for name, equal in (
        ("machine", row.get("machine_id") == machine_id),
        ("params", _canonical(row.get("params")) == _canonical(params)),
        ("mocks", _canonical(options.get("mocks")) == _canonical(mocks)),
        ("mock_only", bool(options.get("mock_only")) == bool(mock_only))) if not equal]
    return ", ".join(differs)


def _one_file_twice(files: Any) -> Optional[tuple[str, str]]:
    """Two paths of a save that name one file on this system (``m.yaml`` and ``./m.yaml``; on Windows ``M.yaml``
    too), or None."""
    seen: dict[str, str] = {}
    for rel in files or {}:
        key = os.path.normcase(os.path.normpath(str(rel)))
        if key in seen:
            return seen[key], str(rel)
        seen[key] = str(rel)
    return None


class ServiceError(Exception):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status
        self.message = message


class RunFailed(ServiceError):
    """run_to_end(raise_error=True) of a run that failed with no exception of this process behind it (a timeout,
    a divergence, a run another process ended): ``error`` is the run's error, ``run_id`` the run."""

    def __init__(self, run_id: str, error: dict[str, Any]):
        super().__init__(500, f"run {run_id} failed: {error.get('type')}: {error.get('message')}")
        self.run_id = run_id
        self.error = error


class EventOutcomeUnknown(ServiceError):
    """Another process took the event but did not say what came of it: it most likely landed, so it is not one to
    send again blindly."""


#: A run id becomes the session id sg_<run id> and a journal key: letters, digits, _ and -.
_RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")


#: How long terminate waits for the run to end (its finally activities run first) before it answers.
TERMINATE_WAIT = 10.0
#: How long a control request waits for the process that holds the run to take it (it looks each second).
CONTROL_WAIT = 5.0
#: The statuses a run row has.
RUN_STATUSES = ("running", "paused", "waiting", "interrupted", "succeeded", "failed", "cancelled")
#: The folder of machines in the first writable root that name none: the author's own.
OWN_GROUP = "My machines"


#: The empty inject values already reported: one error per value, not one per run.
_EMPTY_INJECT: set[tuple[str, str, str]] = set()


def usable_inject(inject: dict[str, dict[str, Any]], where: str) -> dict[str, dict[str, Any]]:
    """``inject_params`` without its empty values (an unset ``${VAR}`` reads as ""): such a value is not injected,
    and an error names it once (API-11) -- the tool's own error then says what is missing."""
    usable: dict[str, dict[str, Any]] = {}
    for pattern, extra in inject.items():
        kept = {}
        for param, value in (extra or {}).items():
            if value is None or value == "":
                if (where, pattern, param) not in _EMPTY_INJECT:
                    _EMPTY_INJECT.add((where, pattern, param))
                    logger.error("stategraph: inject_params of %s: %s.%s is empty (an unset variable?) -- not "
                                 "injected", where, pattern, param)
                continue
            kept[param] = value
        usable[pattern] = kept
    return usable


def _keeps(keep_on_cancel: Callable[[], bool], run_id: str) -> bool:
    """``run_to_end``'s question after its caller's cancel; a question that breaks terminates, as before."""
    try:
        return bool(keep_on_cancel())
    except Exception:
        logger.warning("stategraph: keep_on_cancel of %s raised; the run is terminated", run_id, exc_info=True)
        return False


def _digest(token: str) -> str:
    """A callback token as runs.db keeps it: its hash only (the token is in the URL and the run's journal)."""
    import hashlib

    return hashlib.sha256(str(token).encode()).hexdigest()


#: The journal rows a run's answer carries (not the bookkeeping rows: request counts, leases).
JOURNAL_KINDS = ("activity", "trace", "event", "edit", "timer", "lifecycle")

#: control_run's arguments besides the action, and their types (the tool's and the panel's parameters).
_CONTROL_ARGS: dict[str, type] = {"state": str, "machine": str, "at_step": int, "definition": str,
                                  "breakpoints": list, "watchpoints": list, "expr": str, "path": str,
                                  "pause": bool, "mocks": dict}


def _stopped(row: dict[str, Any]) -> bool:
    """A run no process runs whose resume takes it on where it stopped: interrupted, or failed resumably (FEAT-9,
    journal.resumable_failure: an internal error too)."""
    return row.get("status") == "interrupted" or (row.get("status") == "failed"
                                                   and resumable_failure(row.get("error")))


def owner_gone(owner: str, lease_until: Optional[str]) -> bool:
    """Whether a run's owner (``host:pid:...``, runner.owner_id) is a process of this host that is gone: no
    process has its pid, or the one that has it started after the owner last renewed its lease (the pid was
    reused). Another host's owner -- or one in another pid namespace of this host (a container) -- is never
    judged: its lease decides (RES-8)."""
    import psutil

    from .engine.runner import host_identity

    host, _, rest = owner.partition(":")
    pid_text = rest.partition(":")[0]
    if host != host_identity() or not pid_text.isdigit():
        return False
    pid = int(pid_text)
    if pid == os.getpid():
        return False
    try:
        process = psutil.Process(pid)
        if os.name == "nt":     # no zombies there, and status() walks every process of the system (session_presence)
            if pid not in psutil.pids():
                return True
        elif process.status() == psutil.STATUS_ZOMBIE:
            return True
        renewed = _timestamp(lease_until)
        return renewed is not None and process.create_time() > renewed - LEASE_SECONDS + 1.0
    except psutil.NoSuchProcess:
        return True
    except psutil.Error:  # not ours to look at: alive, as far as we can tell
        return False


def _timestamp(text: Optional[str]) -> Optional[float]:
    from datetime import datetime

    try:
        return datetime.fromisoformat(str(text)).timestamp() if text else None
    except ValueError:
        return None


def _utc_in(seconds: float) -> str:
    from datetime import datetime, timedelta, timezone

    return (datetime.now(timezone.utc) + timedelta(seconds=seconds)).isoformat(timespec="milliseconds")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_control_args(kwargs: dict[str, Any]) -> None:
    """Every argument of its type before anything acts on it: a wrong one is the caller's mistake (422), not a
    crash inside the run or the fork."""
    for key, value in kwargs.items():
        kind = _CONTROL_ARGS.get(key)
        if kind is None:
            raise ServiceError(422, f"unknown argument {key!r} for control_run")
        if value is not None and not (_is_int(value) if kind is int else isinstance(value, kind)):
            raise ServiceError(422, f"{key} must be {'a whole number' if kind is int else 'a ' + kind.__name__}, "
                                    f"not {type(value).__name__}")
    if kwargs.get("at_step") is not None and kwargs["at_step"] < 0:
        raise ServiceError(422, "at_step must be 0 or more")
    if kwargs.get("definition") not in (None, "snapshot", "current"):
        raise ServiceError(422, f"definition must be snapshot or current, not {kwargs['definition']!r}")
    _check_points(kwargs.get("breakpoints"), kwargs.get("watchpoints"))


#: At most so many tags per run, and so long a tag name or text value.
MAX_TAGS, TAG_CHARS = 20, 200


def _check_tags(tags: Any) -> None:
    """Tags are a flat object (FEAT-7): names a word, values a text or a number -- what list_runs filters on."""
    if tags is None:
        return
    if not isinstance(tags, dict) or len(tags) > MAX_TAGS:
        raise ServiceError(422, f"tags must be an object of at most {MAX_TAGS} entries")
    for name, value in tags.items():
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", name):
            raise ServiceError(422, f"tag name {name!r} must be a word of letters, digits, _ . -")
        if isinstance(value, bool) or not isinstance(value, (str, int, float)) or len(str(value)) > TAG_CHARS:
            raise ServiceError(422, f"tag {name}: a text or a number of at most {TAG_CHARS} characters, "
                                    f"not {value!r}"[:300])


def _check_steps(steps: Any) -> None:
    if not _is_int(steps) or not 1 <= steps <= 500:
        raise ServiceError(422, f"steps must be a whole number from 1 to 500, not {steps!r}")


def _check_points(breakpoints: Any, watchpoints: Any) -> None:
    try:
        parse_points(breakpoints, Breakpoint)
        parse_points(watchpoints, Watchpoint)
    except ValueError as exc:
        raise ServiceError(422, str(exc)) from None


def _required(kwargs: dict[str, Any], key: str) -> str:
    value = kwargs.get(key)
    if not value:
        raise ServiceError(422, f"{key} is required for this action")
    return str(value)


def _id_of(yaml_text: str) -> Optional[str]:
    from .model.loader import parse_yaml

    try:
        data = parse_yaml(yaml_text)
    except Exception:
        return None
    value = data.get("id") if isinstance(data, dict) else None
    return str(value) if value else None


def _origin(machine: Any) -> str:
    """The folder a machine that names no group shows in: the author's own for the first writable root, else the
    folder that holds its machines/ directory -- the plugin it comes with, writable in place or not."""
    if machine.own:
        return OWN_GROUP
    folder = Path(machine.path).parent
    return folder.parent.name if folder.name == "machines" else folder.name


def _same_file(a: Any, b: Any) -> bool:
    return os.path.normcase(os.path.realpath(str(a))) == os.path.normcase(os.path.realpath(str(b)))
