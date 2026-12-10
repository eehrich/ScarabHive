"""Parent-session waking and unread-ending handoff mixin for SubAgentManagerServer."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any, Optional

from agent_system.core.session_presence import wake_blocked, wake_session
from agent_system.services.session_service import is_ephemeral_session
from agent_system.utils.params import as_bool

if TYPE_CHECKING:
    from plugins.sub_agent_manager.manager import SubAgentManager

    from .server import SubAgentManagerServer

logger = logging.getLogger(__name__)


class ParentWaking:
    """Session wake messaging, cross-process unread handoff, and wake_session orchestration."""

    async def _async_started_message(self: SubAgentManagerServer, params: dict[str, Any], parent_session_id: str,
                                     manager: Optional[SubAgentManager]) -> str:
        """What `create(blocking=false)` or `continue(blocking=false)` tells the model about the job it just started.

        The tool description promises the wake without conditions, because it describes the
        argument and not this session. What `wake_blocked` can answer up front -- presence
        switched off, no session behind the call, a wake chain already at `max_wake_depth` --
        a caller told nothing about ends its turn over and waits for good. So the answer says
        which of the two it is, with the reason, because the reason is what a model can act on.

        `wake_blocked` names two exits it cannot check up front. One is checked here all the same
        (`_never_woken`): a sub-agent's own session, which is never woken. Told it may sleep, a
        sub-agent that starts a job ended its turn over it, handing its caller an answer that was
        only "I am waiting", and the job's result reached nobody. The other stays open: whether
        the process holding the job outlives the turn. It shows only at the ending, as a wake that
        did not happen, so being woken stays the good case and polling the fallback.
        """
        started = "Sub-agent execution started in background."
        if not as_bool(params.get("wake_when_done")):
            return f"{started} Use poll or wait to check status."
        try:
            # `manager` is never None here: the create and the continue path built one.
            if manager is None:
                raise ValueError("Sub-agent manager unavailable")
            user_id = manager._extract_user_id(parent_session_id, params)
            blocked = (wake_blocked(self.system_config, parent_session_id, user_id)
                       or await self._never_woken(manager, user_id, parent_session_id))
        except Exception as e:
            # The job is running. A create must not fail over the wording of its own answer, and
            # the neutral sentence is the one that was there before any of this.
            logger.warning("Could not tell whether %s can be woken: %s", parent_session_id, e)
            return f"{started} Use poll or wait to check status."
        if blocked:
            return (f"{started} This session will NOT be woken ({blocked}) -- do not end your "
                    f"turn over it: poll or wait for the result yourself.")
        return (f"{started} You may end your turn: this session is woken when it finishes, "
                f"however it ends except a cancel or delete of your own, and you poll the "
                f"instance then.")

    @staticmethod
    async def _never_woken(manager: SubAgentManager, user_id: str, session_id: str) -> str:
        """Why a session that could be woken is not: it is a sub-agent's own -- the run that
        spawned it takes its answer, and the core wakes none (`notify`, by the same link
        `session_presence._stored_session` reads). "" otherwise.

        The core leaves this out of `wake_blocked` because it would parse the session file on the
        caller's loop at every armed wake. A create has just read and written this very session,
        so here it is the session manager's cache, or one read off the loop.

        And a throwaway session (a stateless call: openai_api, a headless run) is never woken
        either (`_wake_parent`): nobody continues it, so a woken run would answer nobody.
        """
        if is_ephemeral_session(session_id):
            return ("this call runs on a throwaway session that nobody continues, so a woken run "
                    "would answer nobody")
        session = await manager._session_service.session_manager.load_session(user_id, session_id)
        if session.get("parent_session"):
            return ("this is a sub-agent's own session, and those are never woken: ending your "
                    "turn hands your answer to the run that spawned you")
        return ""

    def _ending_is_unread(self: SubAgentManagerServer, instance_id: str) -> bool:
        """Whether this job's ending is still waiting for somebody to read it.

        The ending sits in the job marked `_awaiting_poll` until somebody takes it, and whoever
        takes it takes the job with it -- a poll, a wait, a `continue` on the instance, or the
        caller's own `delete` of it. So the answer is "is it still there", not "did a poll
        happen": the three others each mean the caller is awake and handling it itself.

        The id is enough to ask with, and nothing here needs to hold the entry itself: an
        instance_id is minted once per spawn and checked against every session on disk
        (`_generate_instance_id`), so no second job is ever filed under one.

        Asked between rings to stop them: a ring that goes out after the woken run has already
        read the result starts a SECOND run, which is a whole turn on the user's money.

        Read without the lock on purpose. This is asked on the loop between rings, a dict lookup
        is atomic per step, and taking the lock would make the ringing wait on whatever else the
        manager is doing.
        """
        job = self._async_jobs.get(instance_id)
        return bool(job and job.get("_awaiting_poll"))

    def _announce_ending(self: SubAgentManagerServer, instance_id: str) -> bool:
        """Whether the sub-agent hook (only_run_ends) should announce this ending now, once.

        An unread ending the caller did not bring about itself; the mark sits on the job, so
        it goes when the job is read. Marked when asked: a pre_llm_call whose LLM call then
        fails has spent it, and the ending still waits for a poll or wait.
        """
        job = self._async_jobs.get(instance_id)
        if not job or not job.get("_awaiting_poll") or job.get("_ended_by_caller") or job.get("_announced"):
            return False
        job["_announced"] = True
        return True

    async def _ending_still_unread(self: SubAgentManagerServer, instance_id: str, manager: Optional[SubAgentManager],
                                   parent_session_id: str, user_id: str, stored: bool) -> bool:
        """`_ending_is_unread`, and for an ending stored unread, the stored state too -- the guard
        the bell hands the core.

        A caller woken into a run of its own reads the ending from the stored state, where this
        process's entry says nothing. The ringing went on over a read ending, up to its budget,
        and the marker its last ring left woke a second, paid run once that caller's turn let go.
        Its reading clears the stored mark (`_hand_over`), and then the entry here goes too:
        nobody reads it any more. An ending that could not be stored has only the entry.

        A load that fails raises: the core logs it and rings on, which costs at most a woken run.
        """
        if not self._ending_is_unread(instance_id):
            return False
        if not stored or manager is None:
            return True
        # From the file: a hand-over by another process that lands within one mtime tick of this
        # process's last read or write of the parent is invisible to the cache.
        parent = await manager._session_service.session_manager.load_session(
            user_id, parent_session_id, bypass_cache=True)
        entry = ((parent.get("metadata") or {}).get("sub_agents") or {}).get(instance_id) or {}
        # Handed over is an explicit None. A mark that is not there at all was lost -- a whole-file
        # save of the parent by another process can eat the write that stored it -- and stopping
        # then loses the news; ringing on costs at most a woken run.
        if entry.get("ending_unread", True):
            return True
        async with self._async_jobs_lock:
            job = self._async_jobs.get(instance_id)
            if job is not None and job.get("_awaiting_poll"):
                del self._async_jobs[instance_id]
        return False

    @staticmethod
    async def _hand_over(manager: SubAgentManager, parent_session_id: str, instance_id: str) -> None:
        """Clear the stored "unread" of an ending just handed to its caller from the stored state --
        the mark the bell of the process that ran the job asks for (`_ending_still_unread`)."""
        try:
            await manager.update_sub_session_metadata(
                parent_session_id=parent_session_id, sub_session_id=instance_id, ending_unread=None)
        except Exception as error:  # the answer is given; the bell rings on, which costs a woken run
            logger.debug(f"Could not mark the ending of {instance_id} read: {error}")

    async def _wake_parent(self: SubAgentManagerServer, instance_id: str, parent_session_id: str,
                           manager: Optional[SubAgentManager], params: dict[str, Any],
                           *, stored: bool = False) -> None:
        """Tell the session that started this job to look: it may have ended its turn over it.

        Waking is core (`core/session_presence.wake_session`), and so is the REPEATING, which is
        the part this plugin got wrong on its own. A session that is still held when the job ends
        is only handed a marker, and the next LLM step of that same turn takes the marker in the
        belief that a pre-LLM hook passes the waiting input on. Nothing passes on "your sub-agent
        is done", so a single ring that lands inside the caller's own turn is thrown away and the
        caller sleeps over a finished job. How narrow that is: in the session it was reported
        from, the turn ended 4.3 seconds before its job did -- three times in a row it came in
        just behind the turn, and one more poll would have put it inside.

        `still_needed` says the ending is still in hand. It answers "no" once a poll or a wait has
        handed it over -- and also once the job is simply GONE, which is what the core's own
        wording covers ("read by its caller, or gone from the registry"): a `continue` on the
        instance takes it too, and so does the caller's own `delete`. In each of those the caller
        is demonstrably awake and working, which is when the ringing should stop.

        The guard is `_ending_still_unread`; whether the ending was stored (`stored`) is decided by
        `_finish_job`, the one place that has the job entry as the ending left it.

        A background job lives in the process that started it. That is the API, where the job runs
        on after the turn that asked for it, and `agent-cli chat`, whose prompt waits on the same
        loop. A one-shot `agent-cli run` that ends its turn takes the job with it, and nothing is
        left to wake anybody. The guide says so.

        A throwaway session is not woken: nobody continues it, and a woken run of its parent
        record (agent-cli, on the `Coordinator Session` this manager wrote) would be an agent's
        turn that answers nobody -- or, the record already deleted with its turn, a wake that
        finds no session.
        """
        if is_ephemeral_session(parent_session_id):
            logger.debug("Not waking %s for sub-agent %s: a throwaway session, nobody continues it",
                         parent_session_id, instance_id)
            return
        try:
            # Everything from here on belongs to the wake, reading the config included: a job that
            # is over and recorded must not end in its caller's exception handler, which would
            # record it a second time, as failed.
            #
            # Without a manager the job did not even get started -- and a caller that went to
            # sleep over it waits forever unless the id it injected answers instead.
            user_id = (manager._extract_user_id(parent_session_id, params) if manager is not None
                       else str(params.get("_user_id") or ""))
            if not user_id:
                logger.warning("Cannot wake %s for sub-agent %s: no user for the session",
                               parent_session_id, instance_id)
                return
            state = await wake_session(
                self.system_config, parent_session_id, user_id,
                what=f"sub-agent {instance_id}",
                still_needed=functools.partial(
                    self._ending_still_unread, instance_id, manager, parent_session_id, user_id, stored),
                # The run that asked for the job, by the id of its create call. Asked instead, the
                # core reads the ringing task's current request -- a job still carries its sub-agent's
                # there, and a stopped sub-agent read as a stopped caller that is never woken.
                started_by=str(params.get("_request_id") or ""),
            )
            if stored and state in ("woke_session", "being_woken"):
                # Woken into a process of its own (`notify` starts an agent-cli run): that run reads
                # the ending from the stored state, and nothing here reads this entry any more. Held
                # on, it kept the result for the life of this process, one per woken job. Only a
                # stored ending: unstored, the entry is the only answer there is.
                async with self._async_jobs_lock:
                    job = self._async_jobs.get(instance_id)
                    if job is not None and job.get("status") in ("completed", "failed", "cancelled"):
                        del self._async_jobs[instance_id]
        except Exception as e:
            # The job is done and recorded; a wake that fails costs the caller a poll, not the run.
            logger.warning("Could not wake %s for finished sub-agent %s: %s",
                           parent_session_id, instance_id, e)
