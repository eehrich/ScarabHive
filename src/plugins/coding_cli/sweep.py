"""Runs whose owner is gone: found by the periodic sweep, taken over or stopped."""
from __future__ import annotations

import asyncio
import logging
import os
import secrets
import time
from pathlib import Path

from agent_system.core.session_presence import alive

from . import constants, files
from .common import _instance_alive
from .constants import (
    _RUN_ID,
    _SESSION,
    FINAL_STATES,
)
from .files import _run_folder_listing

logger = logging.getLogger(__name__)


class RunSweep:
    """A part of CodingCliServer."""

    async def _sweep_loop(self) -> None:
        cleaned = None
        while True:
            if self.keep_runs_s and (cleaned is None or time.monotonic() - cleaned >= constants.CLEAN_S):
                cleaned = time.monotonic()
                try:
                    await asyncio.to_thread(self._clean)
                except Exception:  # noqa: BLE001 - the sweeping goes on
                    logger.exception("coding_cli: deleting the old runs failed")
            await asyncio.sleep(constants.SWEEP_S)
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

    def _clean(self) -> int:
        """Delete the files of this instance's runs that ended more than keep_runs_days ago; returns how many runs.

        A run whose worktree is still there stays: its branch may hold work nobody merged. So does one that a
        remaining run goes on from.
        """
        cut = time.time() - self.keep_runs_s
        records = {record["run_id"]: record for record in self._records()}

        def old(record: dict) -> bool:
            return (self._mine(record) and record.get("state") in FINAL_STATES
                    and float(record.get("ended_at") or record.get("started_at") or time.time()) < cut
                    and (bool(record.get("room")) or not record.get("worktree") or not Path(record["worktree"]).exists()))

        gone = {run_id for run_id, record in records.items() if old(record)}
        for run_id in records.keys() - gone:
            prior = records[run_id].get("prior")
            while prior in gone:
                gone.discard(prior)
                prior = records[prior].get("prior")
        if not gone:
            return 0
        stuck = set()
        # The record last: a run deleted in part is found again. One listing, for the folder holds many thousand files.
        for name in sorted(os.listdir(self._root() / "runs"), key=lambda name: name.partition(".")[2] == "json"):
            run_id, _, suffix = name.partition(".")
            if run_id in gone and not (suffix == "json" and run_id in stuck):
                try:
                    (self._root() / "runs" / name).unlink(missing_ok=True)
                except OSError:  # open in another process
                    stuck.add(run_id)
        sessions = {str(records[run_id].get("claude_session")) for run_id in gone - stuck} - {
            str(records[run_id].get("claude_session")) for run_id in (records.keys() - gone) | stuck}
        for session in sessions:
            if _SESSION.fullmatch(session):
                try:
                    (self._root() / "conversations" / f"{session}.json").unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("coding_cli: the totals of conversation %s were not deleted (%s)", session, exc)
        logger.info("coding_cli: %s: %d old runs deleted", self.name, len(gone - stuck))
        return len(gone - stuck)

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
        if claimed and not files._claim(self._file(run_id, claim)):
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
