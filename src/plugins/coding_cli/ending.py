"""A run's end: its view closed, its branch and record finalized, the session that asked woken."""
from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from pathlib import Path
from typing import Optional

from agent_system.core.background_runs import BackgroundRun, keeps_sessions
from agent_system.core.session_ids import is_session_id
from agent_system.core.session_presence import presence_for, wake_blocked, wake_session, woken_process

from . import cli_agy, cli_claude, cli_quota, cli_stream, git_worktree
from . import task_parts
from .live import LiveRun, agent_name
from . import files
from .common import _counts, _denial, _first_line, _highest, _instance_alive, _label, _untrusted
from .constants import (
    CAP_HIDDEN, CAP_RESULT, CAP_STDERR, FINAL_STATES, LAST_ACTIONS, STALE_CLAIM_S, STALE_LEASE_S, _SESSION,
)
from .gateways import _revoke

logger = logging.getLogger(__name__)


class RunEnding:
    """A run's end: its view closed, its branch and record finalized, the session that asked woken. A part of
    CodingCliServer."""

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
        return files._claim(lease, json.dumps(self._me))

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
            if not files._claim(lease, json.dumps({**self._me, "done": False})):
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
        if not files._claim(claim_path):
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
                cli_agy.agy_gateway(Path(record["worktree"]), "", None)
        media_dir = str(record.get("media_dir") or "")
        if record.get("cli") == "antigravity" and media_dir and record.get("worktree"):
            with contextlib.suppress(OSError):
                cli_agy.agy_remove_media(Path(record["worktree"]), media_dir)
        leftover = (record.get("cli") == "antigravity" and record.get("gateway") and record.get("worktree")
                    and (Path(record["worktree"]) / cli_agy.AGY_ROOTS[0] / "mcp_config.json").exists())
        # Any run's, not only this one's: a folder an earlier run of the worktree could not remove would go on the
        # branch with a resume's commit (git add -A).
        media_leftover = bool(record.get("cli") == "antigravity" and record.get("worktree")
                              and (Path(record["worktree"]) / cli_agy.AGY_MEDIA_DIR).exists())
        try:
            found = cli_stream.outcome(cli_stream.events(self._file(run_id, "jsonl")))
            result = found["result"] if isinstance(found["result"], dict) else None
            # notes are this plugin's words; details quote git and Claude Code,
            # whose output can carry what the run wrote.
            notes, details = [], []
            try:
                cancelled = self._file(run_id, "cancel").read_text(encoding="utf-8")
            except OSError:
                cancelled = ""
            self._commit_run(record, run_id, leftover, media_leftover, notes, details)
            if found["session"]:
                record["claude_session"] = found["session"]
            if isinstance(found["model"], str) and found["model"]:
                record["model"] = found["model"]
            # Whether the model answered: a run killed before its result reports no tokens, and may have worked
            # for an hour (llm_coding_cli does not ask it again after a wait for the network)
            record["model_answered"] = bool(found["answered"])
            self._end_state(record, run_id, result, found, cancelled, notes, details)
            if result:
                self._take_result(record, run_id, result, notes)
            if any((found["streamed_usage"] or {}).values()) and not any((record.get("usage") or {}).values()):
                # Killed before its result, or ended by the limit or a lost network, whose result counts nothing:
                # what it spent all the same, for the caller that books it (llm_coding_cli).
                record["usage"] = found["streamed_usage"]
                notes.append("tokens counted from the stream, its output count is a lower bound")
            self._parts_read(record, run_id, notes)
            record.update(ended_at=time.time(), abo=cli_quota.windows(found["rate_limit"]), note="; ".join(notes),
                          details=details)
        except Exception as exc:  # noqa: BLE001 - a run must end in a state, whatever broke
            logger.exception("coding_cli: finalizing run %s failed", run_id)
            record.update(state="failed", ended_at=time.time(), note=f"finalizing failed: {exc}")
        self._save(record)
        return record

    def _commit_run(self, record: dict, run_id: str, leftover: bool, media_leftover: bool, notes: list,
                    details: list) -> None:
        """An edit run's changes committed on its branch -- unless a file the run must not carry is left in the
        worktree -- and what changed since its base read into the record."""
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
                record["commit"] = git_worktree.commit_all(worktree, git_dir, f"coding_cli {run_id}: {_first_line(record)}")
            except git_worktree.GitError as exc:
                notes.append("not committed, the changes are in the worktree")
                details.append(str(exc))
        if worktree and worktree.is_dir() and base:
            try:
                record["changes"] = git_worktree.changes(worktree, git_dir, base)
            except git_worktree.GitError as exc:
                notes.append("changes not read")
                details.append(str(exc))

    def _end_state(self, record: dict, run_id: str, result: Optional[dict], found: dict, cancelled: str,
                   notes: list, details: list) -> None:
        """How the run ended: done (a success result), cancelled (asked to stop), or failed -- with the
        subscription's limit, the API's error and the CLI's stderr where they say why."""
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
            limit = cli_quota.usage_limit(result, found["rate_limit"])
            if result and result.get("is_error") and result.get("api_error"):
                # Claude Code's word for why (connection_failed: the API was not reached) -- the profile
                # chain tells a network outage from a failed run by it (llm_coding_cli)
                record["api_error"] = str(result["api_error"])
            if limit:
                record["limit"] = limit
                notes.append(f"stopped by the subscription: {cli_quota.limit_text(limit)}")
            try:
                err = self._file(run_id, "err").read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                err = ""
            if not result:
                notes.append(f"{_label(record)} ended without a result" + (", its stderr is in details" if err else ""))
                if err:
                    details.append(err[-CAP_STDERR:])
            # Only where the model never answered: a run that got an answer was signed in, and its texts are the
            # task's (a failing login test, say).
            if record.get("cli") == "antigravity" and not (found["answered"] or found["turn"]):
                result_text = str((result or {}).get("result") or (result or {}).get("error") or "")
                stream_text = ""
                if not result:
                    try:
                        stream = self._file(run_id, "jsonl").read_text(encoding="utf-8", errors="replace")
                    except OSError:
                        stream = ""
                    # agy's own words: its events quote the task
                    stream_text = "\n".join(line for line in stream.splitlines() if not line.startswith("{"))[-CAP_STDERR:]
                if (cli_agy.is_unauthenticated(err)
                        or cli_agy.is_unauthenticated(result_text)
                        or cli_agy.is_unauthenticated(stream_text)):
                    home = self._agy_home(str(record.get("user_id") or ""))
                    notes.append(cli_agy.sign_in_note(home, self.command))

    def _take_result(self, record: dict, run_id: str, result: dict, notes: list) -> None:
        """The CLI's result into the record: its text (to the bound), counts, denials, structured output."""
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
            elif cli_stream.nesting(output) > cli_stream.MAX_NESTING:
                notes.append(f"the structured output nests deeper than {cli_stream.MAX_NESTING} and was dropped")
            else:
                record["output"] = output

    def _parts_read(self, record: dict, run_id: str, notes: list) -> None:
        """Whether the run read every outsourced part of its task: an answer without them failed (unless it ended
        on a refused step); unread parts stay for a resume of its conversation."""
        parts_obj = task_parts.get(run_id)
        if parts_obj is not None:
            unread = parts_obj.unread_list()
            if not unread:
                task_parts.discard_parts(parts_obj)
            else:
                record["unread_parts"] = unread
                record["task_tool"] = f"mcp_{cli_claude.GATEWAY_SERVER}_{parts_obj.tool_name}"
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
                files._replace(kept, json.dumps({"runs": {**runs, str(record.get("run_id") or ""): whole}}))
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
        lines = [line for event in cli_stream.events(self._file(record["run_id"], "jsonl")) for line in cli_stream.actions(event, root)]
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
        if not blocked and not is_session_id(session_id):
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
