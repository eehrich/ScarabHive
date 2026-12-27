"""One turn of the chat: the task through the agent, and every way it ends.

run_chat_turn feeds the agent's event stream into the renderer and adds up
what its calls cost. _execute_turn runs it on the REPL's loop, claimed for
the session and with the type-ahead beside it, and gives back what it took
(_Taken) whatever a Ctrl-C hits; _cancel_turn is the two-stage
Ctrl-C -- a graceful cancel through the agent first, a hard one when the
grace runs out. _render_answer shows what came back. What runs, and what the
chat does with the result, is the REPL's (repl.py).
"""
from __future__ import annotations

import asyncio
import logging
import sys
from contextlib import aclosing
from typing import TYPE_CHECKING, Any, Optional

from agent_system.chat_actions import message_role

from ...core.session_presence import note_stop
from ...llm.message_roles import opens_a_turn
from ...llm.model_tiers import run_tiers
from ..session_defaults import load_session_start_tiers
from ..common import show_answer, status_lines
from ..event_loop import drain, run_on
from . import context, display, token_usage, typeahead

if TYPE_CHECKING:
    from .context import _ChatContext
    from .display import ChatRenderer
    from .prompt_input import _PromptEditor

logger = logging.getLogger(__name__)


# Graceful-cancel budget after Ctrl-C before the turn task is cancelled hard.
_CANCEL_GRACE_S = 15.0


async def run_chat_turn(
    agent: Any,
    task: Any,
    session_id: str,
    renderer: ChatRenderer,
    *,
    show_status: bool = True,
    llm_override: Any = None,
    llm_profile_info: Optional[str] = None,
    state: Optional[dict] = None,
    llm_tiers: Optional[dict] = None,
) -> dict:
    """Run one task (a str or a ChatMessage) through the agent, feeding all output into the renderer.

    `state` is the caller's dict: what a Ctrl-C handler outside needs of a turn
    that never returns (its request_id, its usage, a refusal) stands in it as
    soon as it is known.
    """
    usage = token_usage.TurnUsage(agent, llm_override)
    result: dict[str, Any] = {"summary": None, "cancelled": False, "errors": [],
                              "usage": usage.totals}
    if state is None:
        state = {}
    state["usage"] = usage.totals

    def on_status(event: Any) -> None:
        renderer.handle_status(event)
        # what the run asks the person at the terminal (_execute_turn says whether it may)
        questions = state.get("questions")
        if questions is not None:
            questions.see(event)

    try:
        # Closed here, whatever ends the loop: a run left open keeps its session locked until it is collected as
        # garbage, and the next turn is refused.
        async with status_lines(show_status, on_status), aclosing(agent.run_events(
            task,
            request_id=state.get("request_id"),
            session_id=session_id,
            llm_override=llm_override,
            llm_profile_info_override=llm_profile_info,
            llm_tiers=llm_tiers or {},
        )) as events:
            async for ev in events:
                t = ev.get("type")
                if t == "start":
                    state["request_id"] = ev.get("request_id")
                elif t in ("thinking_delta", "reasoning_delta"):
                    # --no-status: stdout carries answers only.
                    if show_status:
                        renderer.thinking_delta()
                elif t == "thinking_complete":
                    renderer.thinking_done()
                    assistant = ev.get("assistant") or {}
                    content = assistant.get("content")
                    # Only intermediate steps (with tool calls): the last step's
                    # content arrives again as the final event.
                    if show_status and assistant.get("tool_calls") and isinstance(content, str):
                        renderer.narration(content)
                    usage.call(ev)
                elif t == "heartbeat":
                    if show_status:
                        renderer.thinking_tick()
                elif t == "final":
                    result["summary"] = ev.get("summary") or ""
                    result["reply_suggestion"] = ev.get("reply_suggestion")
                    usage.final(ev)
                elif t == "error":
                    message = str(ev.get("message") or "unknown error")
                    result["errors"].append(message)
                    renderer.error_line(f"ERROR: {message}")
                    from ...servers.agent.server import refused_before_the_run

                    if refused_before_the_run(ev):  # it ran nothing: the chat saves nothing after it
                        # in the state too: a Ctrl-C drops this result (_cancel_turn)
                        result["refused"] = state["refused"] = ev["error_type"]
                elif t == "cancelled":
                    result["cancelled"] = True
                elif t == "end":
                    break
    finally:
        renderer.close()
    return {**result, **usage.context()}


class _Taken:
    """What a turn holds while it runs: the claim on its session, its tasks, the keys, the marks under its id.

    Each is noted here in the line that takes it, for a Ctrl-C right behind it.
    """

    def __init__(self, loop: asyncio.AbstractEventLoop, ctx: _ChatContext, renderer: ChatRenderer, state: dict) -> None:
        self._loop, self._ctx, self._renderer, self._state = loop, ctx, renderer, state
        self._named = state["request_id"]
        self.claims: list[Any] = []
        self.turn: Optional["asyncio.Task"] = None
        self.poller: Optional["asyncio.Task"] = None
        self.reader: Optional[typeahead._KeyReader] = None
        self._steps = [self._end_the_run, self._stop_typing, self._let_go_of_the_session, self._forget_its_ids]

    def give_back(self) -> bool:
        """Give back what is not given back yet; True when a Ctrl-C fell into it.

        The step it hit runs again, as each of them may, and none is left out.
        """
        hit = False
        while self._steps:
            try:
                while self._steps:
                    self._steps[0]()
                    del self._steps[0]
            except KeyboardInterrupt:
                hit = True
            except Exception:
                logger.warning("The end of a turn failed at %s", self._steps[0].__name__, exc_info=True)
                del self._steps[0]
        return hit

    def _end_the_run(self) -> None:
        if self.turn is not None and not self.turn.done():   # another Ctrl-C on the way into its cancel
            drain(self._loop, self.turn, "the turn")

    def _stop_typing(self) -> None:
        if self.reader is not None:
            typeahead._stop_typing(self._loop, self.reader, self.poller, self._renderer, self._state)

    def _let_go_of_the_session(self) -> None:
        while self.claims:   # off the list in the line that lets go: a second time it would take the chat's own hold
            self.claims.pop().release(self._ctx.session_id, self._ctx.session_user)

    def _forget_its_ids(self) -> None:
        from ...core.request_context import release_request_user_tree, release_run_attended

        release_run_attended(self._named)
        # What the turn registered under its request id (a tool call, a sub-agent) goes with it.
        for request_id in {self._named, self._state.get("request_id")} - {None, ""}:
            release_request_user_tree(request_id)


def _execute_turn(loop: asyncio.AbstractEventLoop, ctx: _ChatContext,
                  task: str, renderer: ChatRenderer,
                  editor: Optional["_PromptEditor"] = None) -> dict:
    """One turn on the REPL's loop, with two-stage Ctrl-C handling. *task*: a str or a ChatMessage.

    ``editor`` gets the lines typed during the turn into its history.
    """
    from ...utils.id import short_id

    state: dict[str, Any] = {"editor": editor, "request_id": short_id()}
    taken = _Taken(loop, ctx, renderer, state)
    hit = False
    try:
        try:
            result = _claim_and_run(loop, ctx, task, renderer, state, taken)
        finally:
            hit = taken.give_back()
    finally:
        taken.give_back()   # for a Ctrl-C on the way into the first one: what is given back is off its list
    if hit:   # the turn was over: its answer stands, what was queued behind it goes
        result["interrupted"] = True
    for key in ("typed_queue", "typed_partial"):
        if state.get(key):
            result[key] = state[key]
    if state.get("delivered") and result.get("summary"):
        result["unanswered"] = _waits_behind_the_answer(ctx)
    return result


def _claim_and_run(loop: asyncio.AbstractEventLoop, ctx: _ChatContext, task: Any, renderer: ChatRenderer,
                   state: dict, taken: _Taken) -> dict:
    """The turn from its claim on the session to its result, the one of a cancelled or broken turn too."""
    from ...core.request_context import set_run_attended
    from ..questions import TurnQuestions

    named, editor = state["request_id"], state["editor"]
    try:
        # Before it starts: a Ctrl-C before its run takes the session stops it all the same.
        taken.claims += filter(None, [context._claim_turn(ctx, named)])
        # Only with ANSI: the input line stands below the live region.
        reader = taken.reader = typeahead._KeyReader(active=renderer.ansi)
        if reader.enabled and editor:   # a line begun during the turn before this one goes on in it
            reader.buffer, editor.draft = editor.draft, ""
        # A person at the terminal: what the run asks them (ask_user, tool_approval)
        # is shown on a status line and answered with the next line typed -- so the
        # run is attended where both work, as the web chat's runs are.
        attended = reader.enabled and ctx.show_status
        if attended:
            state["questions"] = TurnQuestions(named, ctx.session_user, renderer.println, agent=ctx.entry_name)
        set_run_attended(named, attended)
        # Read from the record each turn: they are the session's, and /resume, /new and /agent change that.
        started_with = run_on(loop, load_session_start_tiers(
            ctx.session_manager, ctx.session_user, ctx.session_id, ctx.entry_name,
            getattr(ctx.agent, "system_config", None)))
        taken.turn = loop.create_task(run_chat_turn(
            ctx.agent, task, ctx.session_id, renderer,
            show_status=ctx.show_status,
            llm_override=ctx.llm_override,
            llm_profile_info=ctx.llm_profile_info,
            state=state,
            llm_tiers=run_tiers({**context._llm_choice(ctx), "start_tiers": started_with}),
        ))
        if reader.enabled:
            taken.poller = loop.create_task(typeahead._poll_typed_input(reader, renderer, ctx, state))
        return run_on(loop, taken.turn)
    except KeyboardInterrupt:
        if taken.turn is None:  # it landed in the set-up: there is no run to cancel
            note_stop(named)
            return {"summary": None, "cancelled": True, "errors": [], "usage": {}}
        return _cancel_turn(loop, ctx, taken.turn, state, renderer)
    except Exception as e:
        # A broken turn (LLM auth, network, an agent's bug) does not end the chat.
        logger.error("Chat turn failed: %s", e, exc_info=True)
        renderer.close()
        display._say(f"Turn failed: {e}", error=True)
        return {"summary": None, "cancelled": False, "errors": [str(e)],
                "usage": state.get("usage") or {}}


def _waits_behind_the_answer(ctx: _ChatContext) -> bool:
    """Whether a message stands behind the last answer: it came after the run's last step had begun."""
    for message in reversed(context._session_messages(ctx)):
        if message_role(message) == "assistant":
            return False
        if opens_a_turn(message):
            return True
    return False


def _cancel_turn(loop: asyncio.AbstractEventLoop, ctx: _ChatContext,
                 turn: "asyncio.Task", state: dict, renderer: ChatRenderer) -> dict:
    """Ctrl-C during a turn: graceful cancel first, hard cancel as fallback."""
    try:
        return _cancel_gracefully(loop, ctx, turn, state, renderer)
    except (Exception, KeyboardInterrupt, asyncio.CancelledError):
        # The grace ran out, a second Ctrl-C, or the turn broke while it unwound. Left pending it would go on
        # inside the next prompt.
        logger.debug("The turn did not end gracefully", exc_info=True)
        drain(loop, turn, "the turn")
    renderer.close()
    # The turn's own result is gone with it; its usage lives on in the state, and a refusal before the run.
    return {"summary": None, "cancelled": True, "errors": [],
            "usage": state.get("usage") or {}, **({"refused": state["refused"]} if state.get("refused") else {})}


def _cancel_gracefully(loop: asyncio.AbstractEventLoop, ctx: _ChatContext,
                       turn: "asyncio.Task", state: dict, renderer: ChatRenderer) -> dict:
    """Ask the agent to end the turn and wait for it: its result, or what kept it from ending raised."""
    # The type-ahead still runs while the turn unwinds: a line typed now must not
    # answer a question of the run its person just stopped (an Allow beats the cancel).
    state.pop("questions", None)
    renderer.close()
    print("\nCancelling turn... (Ctrl-C again to force)", file=sys.stderr)
    request_id = state.get("request_id")
    if request_id:
        # Its person stopped it: noted, so that nothing starts the session again
        # by itself -- not the wake watcher, not leaving the chat
        # (core/session_presence/).
        note_stop(request_id)
        # The agent unwinds and yields its cancelled/end events as usual.
        try:
            def deliver():
                return asyncio.wait_for(ctx.agent.cancel_request(request_id), timeout=5)
            _run_waiter(loop, deliver(), again=deliver)
        except KeyboardInterrupt:
            logger.debug("second Ctrl-C during graceful cancel")
        except Exception:
            logger.debug("cancel_request failed", exc_info=True)
    # wait_for cancels the task itself if the grace period runs out.
    result = _run_waiter(loop, asyncio.wait_for(turn, _CANCEL_GRACE_S))
    # The turn may have completed since the Ctrl-C: a finished answer is
    # shown, and the Ctrl-C counts for what was queued behind it.
    if result.get("summary") is None:
        result["cancelled"] = True
    result["interrupted"] = True
    return result


def _run_waiter(loop: asyncio.AbstractEventLoop, coro: Any, *, again: Any = None) -> Any:
    """run_until_complete for a wait_for wrapper that a Ctrl-C must not leave behind.

    A second Ctrl-C ends the loop run with the wrapper still pending, and it
    would wake inside the next run_until_complete and raise the turn's
    KeyboardInterrupt there. It is a task made here, so that it can be drained
    and its exception retrieved.

    ``again`` makes the waiter anew: for the graceful cancel, which a Ctrl-C
    must not lose, or the turn goes on calling the LLM until the grace runs
    out. That waiter runs to its own timeout instead of being cancelled, and
    one the Ctrl-C landed in is made again; a cancel is idempotent.
    """
    waiter = loop.create_task(coro)
    try:
        return run_on(loop, waiter)
    except BaseException:
        for _ in range(3 if again else 0):
            if waiter.done():
                if waiter.cancelled() or not isinstance(waiter.exception(), KeyboardInterrupt):
                    break
                waiter = loop.create_task(again())
            try:
                run_on(loop, asyncio.gather(waiter, return_exceptions=True))
            except KeyboardInterrupt:
                logger.debug("another Ctrl-C while the cancel was being delivered")
        if not waiter.done():
            drain(loop, waiter, "the cancel wait")
        elif not waiter.cancelled():
            waiter.exception()  # retrieved: it is the one being raised
        raise


def _render_answer(renderer: ChatRenderer, summary: str) -> None:
    renderer.commit()
    print()
    try:
        show_answer(summary)
    except KeyboardInterrupt:   # stops the drawing, not the save after it
        print("\n(display interrupted)", file=sys.stderr)
    print()
