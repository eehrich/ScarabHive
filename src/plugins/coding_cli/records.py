"""Runs on disk: their records, the subscription's state (quota.json), read marks."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Any, Optional

from agent_system.core.session_ids import is_session_id
from agent_system.core.session_presence import alive

from . import cli_agy, cli_quota
from . import run as cli
from . import files
from .constants import FINAL_STATES, PROBE_TIMEOUT_S, QUOTA_FRESH_S, SAVE_ATTEMPTS, _RUN_ID
from .files import _run_folder_listing

logger = logging.getLogger(__name__)


class RunRecords:
    """Runs on disk: their records, the subscription's state (quota.json), read marks. A part of CodingCliServer."""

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
        files._replace(self._file(record["run_id"], "json"), json.dumps(record, indent=1))

    def _quota_name(self, suffix: str = "json") -> Path:
        """quota.json is Claude Code's, quota-agy.json Antigravity's: one data root serves both, and a full window of
        the one subscription must not hold back the other's runs."""
        return self._root() / (f"quota-agy.{suffix}" if self.agy else f"quota.{suffix}")

    def _store_quota(self, state: dict) -> None:
        # Whole or not at all: a reader that caught it half written read no state, and no state refuses nothing.
        # reported_at goes with the state: the file's mtime can belong to a later write than the state read.
        state = {**state, "reported_at": state.get("reported_at", time.time())}   # a copy: it is the run's event
        try:
            files._replace(self._quota_name(), json.dumps(state))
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
        path = self._quota_name()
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

    def _counted(self, state: Any, model: str) -> Any:
        """The windows a run on `model` is held back by: for agy only its model group's (cli_agy.agy_model_windows)."""
        return cli_agy.agy_model_windows(state, model or self.model) if self.agy else state

    async def _quota_now(self, threshold: float, user_id: str, ask_when_old: bool = False, model: str = "") -> Any:
        """The last known state (_quota) -- asked anew when it would refuse a run on `model` at `threshold` (or,
        with `ask_when_old`, in any case: the quota tool is asked for the state, not for a refusal; an agy run, as
        no agy run reports it) and is older than QUOTA_FRESH_S, by a user who may run on the subscription (allowed_users). Without an answer the state
        on file stands. Claude Code is asked with a smallest run, agy with its /usage report."""
        state = self._quota()
        if (self.command is None or user_id not in self.allowed_users
                or not (ask_when_old or cli_quota.quota_limit(self._counted(state, model), threshold, time.time()))):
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
            written, asked = mtime(self._quota_name()), self._quota_name("asked")
            marked = mtime(asked)
            if now - max(written, marked if marked <= now else 0.0, self._probed_at) < QUOTA_FRESH_S:
                return self._quota()
            self._probed_at = now
            # Stored in the thread: a caller cancelled meanwhile does not take the answer along.
            found = await asyncio.to_thread(self._probe_and_store, user_id)
            if not isinstance(found, dict):
                with contextlib.suppress(OSError):
                    asked.parent.mkdir(parents=True, exist_ok=True)
                    asked.touch()
                logger.warning("coding_cli: %s: asking the subscription's state anew gave no answer -- the one on "
                               "file from %s stands", self.name, time.strftime("%Y-%m-%d %H:%M", time.localtime(written)))
                return self._quota()
            return found

    def _probe_and_store(self, user_id: str = "") -> Optional[dict]:
        if self.agy:
            # Under the home and environment the user's runs get: their login is the one asked.
            env = {**cli.child_env(self.pass_env), **self.env}
            try:
                cli_agy.agy_home(self._agy_home(user_id), env)
            except OSError as exc:
                logger.warning("coding_cli: %s: cannot ask the subscription's state: %s", self.name, exc)
                return None
            found = cli_agy.probe_agy_usage(self.command, self._root(), env, PROBE_TIMEOUT_S)
            if isinstance(found, dict):
                found["reported_at"] = time.time()
                self._store_quota(found)
            return found
        try:
            no_mcp = self._no_mcp()
        except OSError as exc:   # no answer, and the state on file stands -- not a failed tool
            logger.warning("coding_cli: %s: cannot ask the subscription's state: %s", self.name, exc)
            return None
        # Under the environment the runs get: a login or proxy set in env is theirs.
        found = cli_quota.probe_quota(self.command, no_mcp, self._root(), {**cli.child_env(self.pass_env), **self.env},
                                PROBE_TIMEOUT_S)
        if isinstance(found, dict):
            found["reported_at"] = time.time()   # dated also when the store fails
            self._store_quota(found)
        return found

    def _mark_read(self, run_id: str, session_id: str) -> None:
        if is_session_id(session_id):   # it names the file
            self._file(run_id, f"read-{session_id}").touch()

    def _was_read(self, run_id: str, session_id: str) -> bool:
        return self._file(run_id, f"read-{session_id}").exists()
