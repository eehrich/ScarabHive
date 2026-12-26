"""The chat's session side: the context a REPL carries, and the session it holds.

_ChatContext bundles what one REPL knows about the conversation it runs. Around
it lives what acts on that session as a whole: its messages and the prompt
history they seed, the metadata the chat records for it, moving onto a fresh
one, saving it, and session presence (core/session_presence/) -- holding the
open session, claiming a turn, and the wake watch at the prompt.
"""
from __future__ import annotations

import asyncio
import logging
import sys
import threading
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, Iterator, Optional, Sequence

from agent_system.chat_actions import typed_text
from agent_system.chat_commands import PluginCommand, needs_escape as _needs_escape
from ...core.session_ids import is_ephemeral_session
from ...core.session_presence import SessionBusy, presence_for
from ...llm.message_roles import is_injected_note
from ..event_loop import drain
from . import display, interruptible

if TYPE_CHECKING:
    from .prompt_input import _PromptEditor

logger = logging.getLogger(__name__)


class _ChatContext:
    """Everything one REPL needs, bundled so helpers stay signature-sane."""

    def __init__(self, *, agent: Any, entry_name: str, session_service: Any,
                 session_user: str, session_id: str, was_new_session: bool,
                 llm_profile: str, llm_override: Any,
                 llm_profile_info: Optional[str], show_status: bool,
                 session_manager: Any = None,
                 template_vars: Optional[dict] = None,
                 llm_params: Optional[dict] = None,
                 session_title: Optional[str] = None,
                 attachments: Sequence[str] = (),
                 runtime: Any = None,
                 llm_tiers: Optional[dict] = None) -> None:
        self.agent = agent
        # Which agents are meant for chat (/sessions). Not Runtime.last_started:
        # an in-process pipeline that bootstraps its own swaps that.
        self.runtime = runtime
        self.entry_name = entry_name
        self.session_service = session_service
        self.session_manager = session_manager
        self.session_user = session_user
        self.session_id = session_id
        self.was_new_session = was_new_session
        self.llm_profile = llm_profile
        self.llm_override = llm_override
        self.llm_profile_info = llm_profile_info
        self.show_status = show_status
        # CLI --vars overrides: /new re-applies them over the agent config's defaults.
        self.template_vars = dict(template_vars or {})
        # The session that has a record (None: none yet), and the agent it ran on: /agent switches
        # entry_name, and the exit hint must not name the new agent for the old one's session --
        # the CLI obeys an explicit --agent and would write the wrong one into the record.
        self.last_saved: Optional[str] = None
        self.last_saved_agent: Optional[str] = None
        # The session whose last save failed; None while they work.
        self.save_failed: Optional[str] = None
        # The person's last message when it never got into the session: its turn was refused, or was over
        # before the run put it there (repl._ask). /retry sends it again, and neither /retry nor /undo may
        # take the exchange before it for the last one.
        self.refused_task: Any = None
        # Cumulative usage across the chat, for the exit line and prompt status bar.
        self.total_usage: dict[str, float] = {}
        # Last turn's (tokens_in_window, window_size), for the live prompt status bar.
        self.last_context: Optional[tuple[int, Optional[int]]] = None
        # Files queued by /attach (or --attach) for the next message; they existed when queued.
        self.attachments: list[str] = list(attachments)
        # --llm-params: they go with every profile /model switches to.
        self.llm_params = dict(llm_params or {})
        # The models of its sub-agents' tiers (--worker-llm, /model worker ...; llm/model_tiers.py)
        self.llm_tiers = dict(llm_tiers or {})
        # --session-title names the session the chat started on, and only it:
        # dropped once written, and when /new or /resume leaves that session.
        self.session_title = session_title
        # Display-only title kept for the live status bar / banner after save or /resume.
        self.display_title: Optional[str] = session_title
        # The agent's slash commands. Here so that a line typed during a turn
        # is classified by the same rule as one typed at the prompt.
        self.plugin_commands: list[PluginCommand] = []
        # Session records for "/resume" without an id and for completing one,
        # newest first. Filled on demand: listing them stats every session.
        self.recent_sessions: list[dict] = []

    def llm_label(self) -> str:
        """Profile plus the model behind it."""
        if self.llm_profile_info:
            return self.llm_profile_info
        try:
            client = getattr(self.agent, "llm", None)
            model = getattr(client, "model", None)
            if model:
                return f"{self.llm_profile} ({model})"
        except Exception:
            logger.debug("Could not resolve model for banner", exc_info=True)
        return self.llm_profile


def _tracker(ctx: "_ChatContext") -> Any:
    """The agent's session tracker; None for an agent without one."""
    return getattr(ctx.agent, "_session_tracker", None)


def _session_messages(ctx: "_ChatContext") -> list:
    tracker = _tracker(ctx)
    if tracker is None:
        return []
    try:
        return list(tracker.get_session_messages(ctx.session_id) or [])
    except Exception:
        logger.debug("Could not read session messages", exc_info=True)
        return []


#: A longer stored message does not come back into a one-line prompt. A /skill
#: invocation is one: what the session holds is the expanded skill body.
_HISTORY_MAX_CHARS = 2000


def _history_seed(ctx: "_ChatContext") -> list[str]:
    """The prompt history of a session: its own user messages, oldest first.

    Slash commands never enter the session, so they live in the history only
    until the process ends.
    """
    seed: list[str] = []
    for message in _session_messages(ctx):
        if getattr(message, "role", None) != "user" or is_injected_note(message):
            continue
        text = typed_text(message).strip()
        if not text or (seed and seed[-1] == text):
            continue
        if len(text) > _HISTORY_MAX_CHARS:
            continue
        # "//compact" is stored as "/compact"; recalled raw it would run the
        # command instead of re-sending the message.
        if _needs_escape(text):
            text = "/" + text
        seed.append(text)
    return seed


def _own_profile(ctx: "_ChatContext") -> Optional[str]:
    """The LLM profile the agent's configuration names."""
    return getattr(getattr(ctx.agent, "agent_config", None), "default_llm_profile", None)


def _choose_llm(ctx: "_ChatContext", client: Any, profile: str, label: Optional[str], *,
                params: Optional[dict] = None, tiers: Optional[dict] = None) -> None:
    """The one place that changes what the next turn runs on. *client* None: the agent's own.
    *params*, *tiers*: None leaves the chat's. _note_the_llm puts it into the session."""
    previous = ctx.llm_override
    ctx.llm_override, ctx.llm_profile, ctx.llm_profile_info = client, profile, label
    if previous is not None and previous is not client:
        import asyncio
        from ...llm.factory import close_client
        from ..event_loop import run_async
        try:
            asyncio.get_running_loop().create_task(close_client(previous))
        except RuntimeError:
            try:
                run_async(close_client(previous))
            except Exception:
                logger.debug("Failed to close previous CLI LLM override", exc_info=True)
        except Exception:
            logger.debug("Failed to schedule close of previous CLI LLM override", exc_info=True)
    if params is not None:
        ctx.llm_params = params
    if tiers is not None:
        ctx.llm_tiers = tiers


def _note_the_llm(ctx: "_ChatContext") -> None:
    """Put the chat's choice into its session's metadata."""
    tracker = _tracker(ctx)
    if tracker is not None:
        tracker.set_session_metadata(ctx.session_id, _session_metadata(ctx))


def _llm_choice(ctx: "_ChatContext") -> dict:
    """What this chat chose for its model (SessionService.save_session): a profile other than the
    agent's own, the params, and its sub-agents' models. An override on the agent's own primary carries params only."""
    picked = ctx.llm_profile if ctx.llm_override is not None and ctx.llm_profile != _own_profile(ctx) else None
    return {"profile": picked, "params": dict(ctx.llm_params), "tiers": dict(ctx.llm_tiers)}


def _session_metadata(ctx: "_ChatContext") -> dict:
    """What the tracker holds for this chat's session: the turn loop reads it for tool context, and the
    agent's own saves write llm_profile and the choice from it -- the record a later resume reads."""
    return {"user_id": ctx.session_user, "agent_name": ctx.entry_name,
            "llm_profile": ctx.llm_profile, "llm_choice": _llm_choice(ctx)}


def _report_what_stays_behind(ctx: "_ChatContext", previous: str) -> None:
    """Say what the session being left takes with it (its title), and what waits for the next message.

    Not whether that title reached the disk: it did where the session has a
    record, and is lost where /title came before the first message.
    """
    if ctx.session_title:
        print(f"(the title '{ctx.session_title}' stays with {previous})")
    if ctx.attachments:
        print(f"({len(ctx.attachments)} attachment(s) stay queued for the "
              f"next message -- /attach clear drops them)")


def _open_fresh_session(ctx: "_ChatContext", editor: Optional["_PromptEditor"]) -> str:
    """Move the chat onto a brand-new session and let go of the old one.

    The prompt history belongs to the session, so it changes with it.
    """
    previous = ctx.session_id
    _report_what_stays_behind(ctx, previous)
    fresh = _init_fresh_session(ctx)
    try:
        _hold_session(ctx, fresh)
        ctx.session_id = fresh
        ctx.was_new_session = True
        ctx.session_title = None
        ctx.display_title = None
        ctx.refused_task = None
        ctx.last_context = None
    finally:
        # Wherever a Ctrl-C lands, the session the chat is on stays held and the other one does not.
        _release_session(ctx, previous if ctx.session_id == fresh else fresh)
    if editor:
        editor.reseed(_history_seed(ctx))
    return fresh


def _init_fresh_session(ctx: _ChatContext) -> str:
    """Create a new session id and seed the tracker like the CLI bootstrap does."""
    from ...utils.id import short_id

    new_id = short_id()
    tracker = _tracker(ctx)
    if tracker is not None:
        tracker.set_session_messages(new_id, [])
        agent_config = getattr(ctx.agent, "agent_config", None)
        config_vars = getattr(agent_config, "template_vars", None) if agent_config else None
        # Same order as the CLI bootstrap: config defaults first, then --vars.
        merged = dict(config_vars or {})
        merged.update(ctx.template_vars)
        if merged:
            tracker.set_session_template_vars(new_id, merged)
        tracker.set_session_metadata(new_id, _session_metadata(ctx))
    return new_id


def _hold_session(ctx: "_ChatContext", session_id: str) -> bool:
    """Hold the session the chat has open (core/session_presence/): the conversation stays in memory between
    turns, so no woken run may take it up meanwhile. False, with nothing taken: another process runs it.

    The new session is taken before the old one is let go."""
    presence = presence_for(getattr(ctx.agent, "system_config", None))
    if presence is None:
        return True
    try:
        presence.hold(session_id, ctx.session_user, ctx.entry_name)
    except SessionBusy as busy:
        display._say(f"{busy}. Nothing changed here.")
        return False
    return True


def _release_session(ctx: "_ChatContext", session_id: Optional[str]) -> None:
    """Let go of a session the chat left; input that came in for it wakes it."""
    presence = presence_for(getattr(ctx.agent, "system_config", None))
    if presence is not None and session_id:
        presence.release(session_id, ctx.session_user)


def _claim_turn(ctx: "_ChatContext", request_id: str) -> Optional[Any]:
    """The turn is the session's last run from its start (core/session_presence/),
    not only once its run takes the session: a stop noted in between (_cancel_turn)
    would otherwise count for the previous turn. Nested in the chat's own hold;
    the run's hold under the same id nests in this one."""
    presence = presence_for(getattr(ctx.agent, "system_config", None))
    if presence is None:
        return None
    try:
        return presence if presence.hold(ctx.session_id, ctx.session_user, ctx.entry_name,
                                         run=request_id) else None
    except SessionBusy:
        return None   # another process has it; the chat's own hold said so already


class _WokenAtThePrompt(Exception):
    """A wake-up arrived while the REPL sat at the prompt, doing nothing."""


#: How often the prompt asks whether input is waiting. A stat() per tick.
_WAKE_POLL_S = 0.5


def _take_wake_mark(ctx: "_ChatContext") -> list[str]:
    """Clear the wake mark before the turn the REPL starts for it; returns why it was woken, as the rings said.

    A turn that never gets to an LLM call (a config error, a refused hold) would
    leave it set, and the watcher would start another turn a tick later. It also
    ends the ringing for the news this turn is told (session_presence.take_for_wake).
    """
    presence = presence_for(getattr(ctx.agent, "system_config", None))
    if presence is None:
        return []
    try:
        return presence.take_for_wake(ctx.session_id, ctx.session_user)
    except OSError:
        logger.debug("Could not take the wake mark", exc_info=True)
        return []


@contextmanager
def _watch_for_wake(ctx: "_ChatContext",
                    editor: Optional["_PromptEditor"]) -> Iterator[None]:
    """Cut into the waiting prompt when input arrives for this session.

    A held session is told about waiting input by a mark on disk, which a run
    picks up on its LLM calls. The chat holds its session between turns too,
    where no call runs: a sub-agent finished with ``wake_when_done`` would wait
    until the person typed something. So the prompt itself asks.

    Only with the line editor: no thread can interrupt ``input()``. And not
    while anything is typed: ``exit()`` discards the buffer, and their own line
    starts a turn that takes the mark itself.
    """
    presence = presence_for(getattr(ctx.agent, "system_config", None))
    if presence is None or editor is None:
        yield
        return

    stop = threading.Event()

    def _watch() -> None:
        while not stop.wait(_WAKE_POLL_S):
            try:
                if not presence.pending(ctx.session_id, ctx.session_user):
                    continue
                app = editor.app()
                loop = getattr(app, "loop", None)
                if loop is None or not getattr(app, "is_running", False):
                    continue
                loop.call_soon_threadsafe(_cut_in, app)
            except Exception:
                logger.debug("Wake watcher tick failed", exc_info=True)

    def _cut_in(app: Any) -> None:
        # On the prompt's own loop, where neither the buffer nor the future
        # changes underneath: they may have since the tick saw the mark.
        try:
            if editor.typed_text().strip():
                return
            if app.future is None or app.future.done():
                return
            app.exit(exception=_WokenAtThePrompt)
        except Exception:
            logger.debug("Could not cut into the prompt", exc_info=True)

    watcher = threading.Thread(target=_watch, name="chat-wake-watch", daemon=True)
    watcher.start()
    try:
        yield
    finally:
        stop.set()
        watcher.join(timeout=_WAKE_POLL_S * 2)


def _resume_hint(ctx: "_ChatContext", session_id: str,
                 agent_name: Optional[str] = None) -> str:
    """The exact command that brings this session back."""
    parts = ["agent-cli chat", f"--session {session_id}",
             f"--agent {agent_name or ctx.entry_name}"]
    if ctx.session_user != "cli_user":
        parts.append(f"--session-user {ctx.session_user}")
    return " ".join(parts)


def _save_now(loop: asyncio.AbstractEventLoop, ctx: "_ChatContext") -> bool:
    """Save the session; a Ctrl-C lets the save finish, a second one stops it.

    Left pending it would finish unseen during the next command -- after /new
    possibly while a woken process takes the session up.
    """
    task = loop.create_task(_save_session(ctx))
    try:
        saved = interruptible._run_to_the_end(loop, task, "finishing the save -- Ctrl-C again to abandon it")
    except KeyboardInterrupt:
        saved = drain(loop, task, "the save") and task.result()
        if not saved:
            print("\n(save interrupted)", file=sys.stderr)
            return False
    if saved:
        ctx.last_saved = ctx.session_id
        ctx.last_saved_agent = ctx.entry_name
        ctx.was_new_session = False
        ctx.session_title = None  # written; a later save keeps it
        ctx.save_failed = None
    elif ctx.save_failed != ctx.session_id and _session_messages(ctx) and not is_ephemeral_session(ctx.session_id):
        # The service only logs what went wrong, and the chat mutes console logging.
        ctx.save_failed = ctx.session_id
        print("(this session is NOT being saved -- the log says why; /export keeps a copy)", file=sys.stderr)
    return bool(saved)


async def _save_session(ctx: _ChatContext) -> bool:
    return bool(await ctx.session_service.save_session(
        agent=ctx.agent,
        user_id=ctx.session_user,
        session_id=ctx.session_id,
        agent_name=ctx.entry_name,
        llm_profile=ctx.llm_profile,
        title=ctx.session_title,
        llm_choice=_llm_choice(ctx),
    ))
