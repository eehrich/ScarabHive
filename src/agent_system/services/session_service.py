"""Between an agent's session tracker and the stored session: open a session for a run, save it after the run, and
checkpoint it while the run goes on. For the API, the CLI and plugins alike."""

import asyncio
import logging
import weakref
from uuid import uuid4
from typing import List, Dict, Any, Optional

from agent_system.chat_actions import typed_text
from agent_system.core.session_ids import (  # noqa: F401 - EPHEMERAL_SESSION_PREFIX: for importers of this module
    EPHEMERAL_SESSION_PREFIX,
    is_ephemeral_session,
    sanitize_user_id,
)
from agent_system.services.session_manager import DEFAULT_TITLE
from agent_system.services.session_store import (
    SessionDeletedError, SessionNotFoundError, SessionOfAnotherIdError, SessionPermissionError,
)

logger = logging.getLogger(__name__)


DEFAULT_CHECKPOINT_INTERVAL_SECONDS = 30


def _trim_to_safe_boundary(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """The messages up to the last point where every tool call has its result.

    What follows (usually an assistant's tool call whose tool is still running) is left out: loaded again, a call
    without a result would break the conversation.
    """
    open_ids: set[str] = set()
    last_safe_end = 0
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                tc_id = tc.get("id") if isinstance(tc, dict) else None
                if tc_id:
                    open_ids.add(tc_id)
        elif role == "tool":
            tcid = msg.get("tool_call_id")
            if tcid:
                open_ids.discard(tcid)
        if not open_ids:
            last_safe_end = i + 1
    return messages[:last_safe_end]


def _msg_to_dict(msg: Any) -> Dict[str, Any]:
    """A ChatMessage as a JSON-ready dict. Always a copy: the caller adds ``estimated_tokens`` to it, which does not
    belong into the tracker's own message."""
    if isinstance(msg, dict):
        return dict(msg)
    if hasattr(msg, "model_dump"):
        return msg.model_dump(mode="json")
    if hasattr(msg, "dict"):
        return msg.dict()
    return dict(msg)


def _merge_vars(record: Dict[str, Any], template_vars: Dict[str, Any]) -> None:
    """Merge a run's template_vars into the record's context_vars (added and changed, none removed)."""
    if template_vars:
        stored = record.get("context_vars")
        record["context_vars"] = {**(stored if isinstance(stored, dict) else {}), **template_vars}


def _own_vars(agent: Any) -> Dict[str, Any]:
    """The template_vars of the agent's config, which a session without any of its own starts on."""
    return dict(getattr(getattr(agent, "agent_config", None), "template_vars", None) or {})


def _record_choice(record: Dict[str, Any], llm_choice: Dict[str, Any]) -> None:
    """Write what was chosen for the run's model into the record (``SessionService.save_session``)."""
    # None is "nobody picked one"; of a record without the key that is not known (cli_utils/session_defaults.py)
    record["llm_profile_override"] = llm_choice.get("profile") or None
    for key, part in (("llm_params", "params"), ("llm_tiers", "tiers")):
        if chosen := dict(llm_choice.get(part) or {}):
            record[key] = chosen
        else:
            record.pop(key, None)
    # None: this run knows of none. What a session was started with stays until another agent takes it over (_store).
    if llm_choice.get("start_tiers") is not None:
        record["start_tiers"] = dict(llm_choice["start_tiers"])


def _estimate_message_tokens(msg_dict: Dict[str, Any]) -> int:
    """The tokens of a message as the session API shows them: the shared estimator's, so that the number agrees with the
    context plugins', and the reasoning, which it does not count."""
    from agent_system.llm.token_utils import estimate_content_tokens, estimate_token_count
    from agent_system.utils.reasoning_artifacts import thinking_text

    tokens = estimate_token_count([msg_dict])
    tokens += estimate_content_tokens(thinking_text(msg_dict))
    return max(1, tokens)


def _add_estimated_tokens(messages_dicts: List[Dict[str, Any]]) -> None:
    """Fill in ``estimated_tokens`` where missing. Off the event loop: the estimator reads media files for their
    duration."""
    for msg_dict in messages_dicts:
        if "estimated_tokens" not in msg_dict:
            msg_dict["estimated_tokens"] = _estimate_message_tokens(msg_dict)


#: The title of the parent record the sub-agent manager creates when a run starts sub-agents before its own first
#: save, which replaces it with the title a fresh session gets.
PLACEHOLDER_TITLE = "Coordinator Session"


def _runs_below(tracker: Any, session_id: str) -> Optional[str]:
    """The session *session_id* runs below, for the save that makes its record; None for one of its own.

    An agent called as a tool runs on a session below its caller's (Agent.tool_session_id), which its metadata names.
    """
    metadata = tracker.get_session_metadata(session_id) if hasattr(tracker, "get_session_metadata") else None
    parent = metadata.get("parent_session_id") if isinstance(metadata, dict) else None
    return parent if isinstance(parent, str) and parent else None


class SessionService:
    """Opens and saves the sessions of a ``SessionManager`` for the agents that run on them."""

    def __init__(self, session_manager, checkpoint_interval_seconds: int = DEFAULT_CHECKPOINT_INTERVAL_SECONDS):
        """``checkpoint_interval_seconds``: how often a running request's session is saved meanwhile; 0 turns it off."""
        self.session_manager = session_manager
        self.checkpoint_interval_seconds = checkpoint_interval_seconds
        self._checkpoint_tasks: Dict[str, asyncio.Task] = {}
        # weak: a lock goes with the last one who holds or waits on it
        self._save_locks: "weakref.WeakValueDictionary[str, asyncio.Lock]" = weakref.WeakValueDictionary()

    async def load_and_restore_session(
        self,
        agent,
        user_id: str,
        session_id: str
    ) -> tuple[bool, int]:
        """Read a stored session into the agent's tracker, in place of what that holds.

        Returns:
            Whether there is such a session, and how many messages it has.

        Raises:
            SessionPermissionError: the session is another user's
            OSError, ValueError: it is there and cannot be read. Not "no such session": the run would start from
                nothing and its save replace the stored conversation.
        """
        if not self.session_manager:
            logger.warning("No session manager available, cannot load session")
            return False, 0

        try:
            session_data = await self.session_manager.load_session(user_id, session_id)
        except SessionOfAnotherIdError as exc:   # nor one to start: it could not be saved
            raise ValueError(str(exc)) from exc
        except SessionNotFoundError:
            logger.debug(f"[SESSION] Session {session_id} not found")
            return False, 0

        # A record without messages is read in like any other: another process may have emptied it (/undo down to
        # nothing), and the copy in memory must not stay for the next save.
        from agent_system.llm.models import ChatMessage
        from agent_system.utils.json_utils import history_safe_tool_calls

        messages = []
        for msg_dict in session_data.get("messages") or []:
            try:
                # Invalid arguments JSON in a stored tool call would make every later request of the session fail.
                if isinstance(msg_dict, dict) and msg_dict.get("tool_calls"):
                    msg_dict = {**msg_dict, "tool_calls": history_safe_tool_calls(msg_dict["tool_calls"])}
                messages.append(ChatMessage(**msg_dict))
            except Exception as e:
                logger.warning(f"Failed to convert message to ChatMessage: {e}, skipping")

        tracker = agent._session_tracker
        tracker.set_session_messages(session_id, messages)
        tracker.set_session_metadata(session_id, {
            "user_id": user_id,
            "agent_name": session_data.get("agent_name"),
            "llm_profile": session_data.get("llm_profile"),
            "start_tiers": session_data.get("start_tiers"),
        })
        # Of the session, not of agent.agent_config, which all sessions on the agent share. In place of what the
        # tracker holds: merged, a var removed in another process would come back.
        tracker.clear_session_template_vars(session_id)
        tracker.set_session_template_vars(session_id, session_data.get("context_vars") or _own_vars(agent))

        try:
            self.session_manager.mark_seen(session_id)
        except Exception as e:  # without the stamp the next claim goes by the length of the conversation
            logger.warning("[SESSION] Could not mark %s as seen: %s", session_id, e)
        logger.debug(f"[SESSION] Loaded session {session_id} with {len(messages)} messages")
        return True, len(messages)

    async def open_for_run(self, agent, user_id: str, session_id: str, llm_profile: str,
                           in_use: bool = False, holding: str | None = None,
                           llm_choice: Optional[dict] = None) -> bool:
        """Ready *session_id* on *agent* for a run; returns whether it existed. The one step for /run, /events, agent-cli
        and agent-run.

        A stored session is read into the tracker. A new one starts from nothing, on the agent's template_vars:
        whatever this process still holds under the id (a first save that failed) is not it. The metadata then names
        this run: user, agent, *llm_profile*, and *llm_choice* when given (see save_session).

        The read happens under the agent's session lock, taken as a writer: an append or /undo that saves meanwhile
        would otherwise be put back by the older copy. When a run of this agent has the lock, the session is that
        run's: nothing is touched, and only whose it is gets checked. The opener's run gets it once the lock is free.

        The opening is marked in the tracker (mark_opened), so that nobody drops the session before the run begins.

        Args:
            in_use: a run of this process has the session, on another agent or after it let go of the lock: a session
                without a record is not started from nothing
            holding: the request id under which the caller holds the lock itself

        Raises:
            SessionPermissionError: the session is another user's
            OSError: another agent is still writing the session
            OSError, ValueError: see load_and_restore_session
        """
        tracker = agent._session_tracker
        opener = None
        if holding is None or tracker.check_session_locked(session_id) != (True, holding):
            opener = f"open_{uuid4().hex[:12]}"
            if not await tracker.acquire_session_lock(session_id, opener, timeout=5.0, writer=True):
                if not tracker.check_session_locked(session_id)[0]:
                    # Another agent's write outlasted the wait: nothing here holds the conversation, and a run on an
                    # empty history would save over it.
                    raise OSError(f"session {session_id} is still being written; try again in a moment")
                # Marked before the look-up waits: the run that has the session may end meanwhile, and what
                # settles it drops a session nobody has opened since (SessionTracker.forget_if_untouched).
                opening = tracker.mark_opened(session_id)
                try:
                    owner = await self.session_manager.find_session_owner_async(session_id)
                    if owner is not None and owner != sanitize_user_id(user_id):
                        raise SessionPermissionError(f"User {user_id} doesn't own session {session_id}")
                except BaseException:
                    tracker.withdraw_opening(session_id, opening)
                    raise
                return True
        try:
            return await self._open(agent, tracker, user_id, session_id, llm_profile, in_use, llm_choice)
        finally:
            if opener is not None:
                await tracker.release_session_lock(session_id, opener)

    async def _open(self, agent, tracker, user_id: str, session_id: str, llm_profile: str, in_use: bool,
                    llm_choice: Optional[dict] = None) -> bool:
        exists, _ = await self.load_and_restore_session(agent, user_id, session_id)
        # What the record says, or without one the run before, which saved nothing.
        known = tracker.get_session_metadata(session_id) or {}
        if not exists and not in_use:
            # A title the same user's first run was given and never wrote (it saved nothing) is this run's to write.
            carried = self._title_to_write(agent, session_id) if known.get("user_id") == user_id else None
            tracker.discard_session(session_id)
            if carried:
                tracker.carry_title(session_id, carried)
            if own_vars := _own_vars(agent):
                tracker.set_session_template_vars(session_id, own_vars)
        metadata = {"user_id": user_id, "agent_name": agent.name, "llm_profile": llm_profile}
        if llm_choice is not None:
            metadata["llm_choice"] = llm_choice
        start_tiers = (llm_choice or {}).get("start_tiers")
        if start_tiers is None and known.get("user_id") == user_id and known.get("agent_name") == agent.name:
            start_tiers = known.get("start_tiers")
        if start_tiers is not None:     # the session goes on with them (ApiRun._take_start_tiers)
            metadata["start_tiers"] = start_tiers
        tracker.set_session_metadata(session_id, metadata)
        tracker.mark_opened(session_id)
        return exists

    def save_lock(self, session_id: str) -> asyncio.Lock:
        """One write of *session_id* at a time: its saves, a rename (update_session), and plugins that load, change and
        save the record. Each reads the record before it writes, so the later one has to see what the earlier wrote.
        Not reentrant: nothing that holds it may reach another of these writes."""
        lock = self._save_locks.get(session_id)
        if lock is None:
            lock = self._save_locks[session_id] = asyncio.Lock()
        return lock

    async def save_session(self, agent, user_id: str, session_id: str, agent_name: str, llm_profile: str, *,
                           title: Optional[str] = None, after_run: bool = False,
                           llm_choice: Optional[dict] = None) -> bool:
        """Save the session's conversation as the agent's tracker holds it, one write of the session at a time
        (save_lock). Returns whether it was written. An ephemeral session is not.

        Args:
            title: the session's title from now on; without one, the first user message names a session nobody has
            after_run: for a save that follows a run its caller started. The run lets go of the agent's session lock at
                its end; whoever holds it now (another run, whose tool call has no result yet, or an append that saves
                itself) is left the session, and nothing is written. Not for a save by the one who holds the lock.
            llm_choice: what was chosen for the run's model: ``{"profile": <a profile picked over the agent's own, or
                None>, "params": <llm_params>, "tiers": <the models of its sub-agents' tiers>}``. Stored beside
                llm_profile, which names the profile that ran either way, so that a restore does not take the agent's
                own profile for a choice. An empty part removes the record's; None leaves them all.
        """
        if is_ephemeral_session(session_id):
            return False
        if not self.session_manager:
            logger.warning("No session manager available, cannot save session")
            return False
        async with self.save_lock(session_id):
            tracker = agent._session_tracker
            if after_run:
                locked, owner = tracker.check_session_locked(session_id)
                if locked:
                    logger.info("[SESSION] %s is held by request %s; the save after a run leaves it to that one",
                                session_id, owner)
                    return False
            try:
                messages = [_msg_to_dict(message) for message in tracker.get_session_messages(session_id)]
                if not messages and not tracker.emptied(session_id):
                    logger.debug(f"[SESSION] No messages in session {session_id}, skipping save")
                    return False
                return await self._store(agent, user_id, session_id, messages, agent_name=agent_name,
                                         llm_profile=llm_profile, title=title, llm_choice=llm_choice)
            except SessionDeletedError:
                logger.info(f"[SESSION] Session {session_id} was deleted while its run went on; not saving it again")
                return False
            except Exception as save_err:
                logger.error(f"[SESSION] Failed to save session {session_id}: {save_err}", exc_info=True)
                return False

    async def _store(self, agent, user_id: str, session_id: str, messages: List[Dict[str, Any]], *,
                     agent_name: Optional[str] = None, llm_profile: Optional[str] = None,
                     title: Optional[str] = None, llm_choice: Optional[dict] = None) -> bool:
        """Write a conversation and the session's template vars into its record: a run's save, or a checkpoint. The caller
        holds the save lock. False when nothing was written.

        A session without a record gets one once it has a message. ``agent_name`` and ``llm_profile`` name the run that
        is over; without them (a checkpoint) a stored record keeps its own and a new one gets the tracker's.
        """
        tracker = agent._session_tracker
        await asyncio.to_thread(_add_estimated_tokens, messages)
        # A title the run was given (SessionTracker.carry_title) counts as one typed until a save has written it.
        carried = self._title_to_write(agent, session_id)
        given = title or carried
        template_vars = dict(tracker.get_session_template_vars(session_id) or {})
        made = False

        def change(record: Dict[str, Any]) -> None:
            if given:
                record["title"] = given
            elif messages and record.get("title") in (DEFAULT_TITLE, PLACEHOLDER_TITLE, None, ""):
                record["title"] = self._extract_session_title(messages)
            if agent_name:
                if record.get("agent_name") != agent_name:
                    record.pop("start_tiers", None)     # chosen for the agent the session was started with
                record["agent_name"] = agent_name
            if llm_profile:
                record["llm_profile"] = llm_profile
            _merge_vars(record, {**_own_vars(agent), **template_vars} if made else template_vars)
            if llm_choice is not None:
                _record_choice(record, llm_choice)

        # No messages leave the stored ones, unless the conversation was taken back to nothing (/undo).
        stored = messages if messages or tracker.emptied(session_id) else None
        for _ in range(2):  # once more when the record comes or goes between the look-up and the write
            owner = await self.session_manager.find_session_owner_async(session_id)
            if owner is None:
                if not messages:
                    return False
                known = tracker.get_session_metadata(session_id) or {}
                try:
                    await self.session_manager.create_session(
                        session_id=session_id, user_id=user_id,
                        title=given or self._extract_session_title(messages),
                        agent_name=agent_name or known.get("agent_name") or getattr(agent, "name", "agent"),
                        llm_profile=llm_profile or known.get("llm_profile") or "normal",
                        parent_session_id=_runs_below(tracker, session_id))
                except ValueError as made_meanwhile:
                    if "already exists" not in str(made_meanwhile):
                        raise
                    continue
                made, owner = True, user_id
            elif user_id and user_id != "anonymous" and owner != sanitize_user_id(user_id):
                # Two users' first runs on one id: the record is the one's who saved first.
                logger.warning("[SESSION] %s belongs to another user than its run's; that run is not saved into it",
                               session_id)
                return False
            try:
                await self.session_manager.change_session(owner, session_id, change, messages=stored)
            except SessionNotFoundError:
                continue
            self._title_written(agent, session_id, carried)
            logger.debug(f"[SESSION] Session {session_id} saved with {len(messages)} messages")
            return True
        raise OSError(f"the record of session {session_id} came and went while it was being saved")

    @staticmethod
    def _title_to_write(agent, session_id: str) -> Optional[str]:
        """The title the caller gave the session its run started (SessionTracker.carry_title), until a save has written
        it."""
        tracker = getattr(agent, "_session_tracker", None)
        title = tracker.title_to_write(session_id) if hasattr(tracker, "title_to_write") else None
        return title if isinstance(title, str) else None

    @staticmethod
    def _title_written(agent, session_id: str, written: Optional[str]) -> None:
        """After a save: the carried title it wrote is let go, or the next save would undo a rename. One carried
        meanwhile stays."""
        tracker = getattr(agent, "_session_tracker", None)
        if written and hasattr(tracker, "title_written"):
            tracker.title_written(session_id, written)

    def _extract_session_title(self, messages_dicts: List[Dict[str, Any]]) -> str:
        """A title from the first user message, at most 50 characters; ``DEFAULT_TITLE`` when there is none."""
        for msg_dict in messages_dicts:
            # A note a plugin injected is not what the user asked, nor is what a hook wrote in front of the task.
            if msg_dict.get("role") == "user" and not msg_dict.get("injected_by"):
                content = msg_dict.get("content", "")
                text = None
                if isinstance(content, str):
                    text = content
                elif isinstance(content, list) and len(content) > 0:
                    text = next((part.get("text", "") for part in content
                                 if isinstance(part, dict) and part.get("type") == "text"), None)
                if text is not None:
                    return typed_text(msg_dict, text)[:50]

        return DEFAULT_TITLE

    async def checkpoint_session(self, agent, user_id: str, session_id: str) -> bool:
        """Save the session while its run goes on, up to the last tool call that has its result, in turn with its other
        writes (save_lock). Returns whether it was written: not for an ephemeral session, nor when there is nothing yet
        that could be loaded again."""
        tracker = getattr(agent, "_session_tracker", None)
        if is_ephemeral_session(session_id) or not self.session_manager or tracker is None:
            return False
        async with self.save_lock(session_id):
            try:
                messages = _trim_to_safe_boundary(
                    [_msg_to_dict(message) for message in tracker.get_session_messages(session_id)])
                if not messages and not tracker.get_session_template_vars(session_id):
                    return False
                return await self._store(agent, user_id, session_id, messages)
            except Exception as e:
                logger.debug(f"[CHECKPOINT] Failed for session {session_id}: {e}")
                return False

    def start_checkpoint_loop(self, agent, user_id: str, session_id: str) -> Optional[asyncio.Task]:
        """Start a background task that checkpoints this session periodically. None when one runs already.

        Returns the loop this call started, for ``stop_checkpoint_loop(..., started=...)``: a run nested in another on
        the same session must not stop the outer run's.
        """
        if self.checkpoint_interval_seconds <= 0:
            return None
        existing = self._checkpoint_tasks.get(session_id)
        if existing is not None and not existing.done():
            return None

        interval = self.checkpoint_interval_seconds

        async def _loop() -> None:
            try:
                while True:
                    await asyncio.sleep(interval)
                    await self.checkpoint_session(agent, user_id, session_id)
            except asyncio.CancelledError:
                return

        try:
            task = asyncio.create_task(_loop(), name=f"session-checkpoint-{session_id}")
        except RuntimeError:
            return None  # no running event loop
        self._checkpoint_tasks[session_id] = task
        return task

    async def stop_checkpoint_loop(self, session_id: str, final_checkpoint_agent=None,
                                   final_checkpoint_user_id: Optional[str] = None,
                                   started: Optional[asyncio.Task] = None) -> None:
        """Stop the session's checkpoint loop.

        ``started``: the loop the caller started; only that one is stopped. Without it, whatever loop runs for the
        session. With ``final_checkpoint_agent`` one last checkpoint is made afterwards.
        """
        if started is None:
            task = self._checkpoint_tasks.pop(session_id, None)
        else:
            task = started
            if self._checkpoint_tasks.get(session_id) is started:
                del self._checkpoint_tasks[session_id]
        if task is not None and not task.done():
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

        if final_checkpoint_agent is not None and final_checkpoint_user_id is not None:
            try:
                await self.checkpoint_session(final_checkpoint_agent, final_checkpoint_user_id, session_id)
            except Exception as e:
                logger.debug(f"[CHECKPOINT] Final checkpoint failed for {session_id}: {e}")
