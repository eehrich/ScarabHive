"""The one-shot run of `agent-cli run`: how it is stopped, shown, and printed.

The task runs once in its open session, collected quietly with --raw or streamed (status lines, tool calls,
thinking, errors and the answer as they arrive); the result is printed after. The chat has a renderer of its own
(cli_utils/chat/).
"""
from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any, Coroutine, Dict, Optional, Union

import yaml

from ...core.cancellation import get_cancellation_manager
from ...llm.models import ChatMessage, task_text
from ...utils.json_utils import dumps_lenient
from ...utils.text import printable
from ..common import colorize, format_status_event, show_answer, status_lines, supports_color
from ..event_loop import drain, get_cli_loop, run_on

if TYPE_CHECKING:
    from ...servers.agent.server import Agent

_GREY, _GREY_OFF = "\x1b[90m", "\x1b[0m"


def _tty_text(text: str, *, multiline: bool = True) -> str:
    """Strip terminal control/escape sequences when writing to an interactive terminal."""
    return printable(text, multiline=multiline) if sys.stdout.isatty() else text


class RunControl:
    """A one-shot run's request id, whether its user stopped it, and the errors the stream already showed.

    A Ctrl-C is its user stopping the run. The hold says so as it lets go (core/session_presence/): the session is
    marked, and nothing starts it again by itself.
    """

    def __init__(self, request_id: str) -> None:
        self.request_id = request_id
        self.stopped = False
        # The errors the stream showed as they came; the block after the run names the rest (an exception has no event).
        self.streamed_errors: list = []

    def stop(self) -> None:
        """Note the stop and cancel the run's request: its tool calls, its sub-agents."""
        self.stopped = True
        get_cancellation_manager().cancel_request(self.request_id)

    def run(self, collecting: Coroutine[Any, Any, dict], task: Union[str, ChatMessage]) -> dict:
        """The result of *collecting* the run of *task*, also of one a Ctrl-C stopped: it is unwound here, while it
        can still save what it has."""
        loop = get_cli_loop()
        run = loop.create_task(collecting)
        try:
            result = run_on(loop, run)
        except KeyboardInterrupt:   # out of the loop, as nearly every one: the run is still waiting for the model
            self.stop()
            result = run.result() if drain(loop, run, "the run") else {
                "task": task_text(task), "calls": [], "cancelled": True}
        if result.get("cancelled") and not self.stopped:
            self.stop()   # in the run's own frames
        return result


async def stream_run(
    agent: Agent,
    task: Union[str, ChatMessage],
    control: RunControl,
    session_id: str,
    *,
    verbose: bool,
    show_tools: bool = False,
    show_status: bool = True,
    llm_override=None,
    llm_profile_info: Optional[str] = None,
    llm_tiers: Optional[dict] = None,
) -> dict:
    """Run *task* and show it as it goes: status lines, tool calls, thinking, the errors and the answer."""
    # Whether this step streamed thinking: an LLM that does not stream ends a block that was never opened.
    thinking_streamed = False

    def close_thinking_block() -> None:
        """End the grey line of a thinking block, or it bleeds into what follows."""
        nonlocal thinking_streamed
        if thinking_streamed:
            print(_GREY_OFF if supports_color() else "")
        thinking_streamed = False

    def show(ev: Dict[str, Any]) -> None:
        nonlocal thinking_streamed
        t = ev.get("type")
        if t == "tool_call" and show_tools:
            print(colorize(_tty_text(f"TOOL CALL -> server={ev.get('server')} action={ev.get('action')}", multiline=False), "36"))
            print(_tty_text(dumps_lenient(ev.get("params") or {}, indent=2)))
        elif t == "tool_result" and show_tools:
            print(colorize(_tty_text(f"TOOL RESULT <- server={ev.get('server')} action={ev.get('action')}", multiline=False), "32"))
            print(_tty_text(dumps_lenient(ev.get("result"), indent=2)))
        elif t == "thinking_delta":
            delta = ev.get("delta", "")
            if delta and show_status:
                # Once per block, not around every token.
                if not thinking_streamed and supports_color():
                    print(_GREY, end="")
                thinking_streamed = True
                print(_tty_text(delta), end="", flush=True)
        elif t == "thinking_complete":
            close_thinking_block()
        elif t == "thinking":
            close_thinking_block()
            if verbose:
                print(f"[LLM] thinking (step {ev.get('step')})")
        elif t == "error":
            # As it comes: after a Ctrl-C behind it nothing else would say why the run failed.
            control.streamed_errors.append(ev.get("message"))
            print(colorize(_tty_text(f"ERROR: {ev.get('message')}"), "31"))
        elif t == "final" and ev.get("summary"):
            print("", flush=True)
            show_answer(ev["summary"])

    from ...servers.agent.result_utils import collect_final_result
    async with status_lines(show_status, lambda event: print(format_status_event(event))):
        try:
            return await collect_final_result(
                agent, task, request_id=control.request_id, session_id=session_id,
                llm_override=llm_override, llm_profile_info_override=llm_profile_info,
                llm_tiers=llm_tiers or {}, on_event=show)
        finally:
            close_thinking_block()


def run_one_shot(agent: Agent, task: Union[str, ChatMessage], control: RunControl,
                 session_id: str, *, raw: bool, verbose: bool, show_tools: bool,
                 show_status: bool, llm_override: Any, llm_profile_info: Optional[str],
                 llm_tiers: Optional[dict] = None) -> dict:
    """Run *task* once: collected with --raw, else streamed with status. The process ends with it: a job the run
    starts in the background is told to poll, not to wait for a wake (core/session_presence/wake.py)."""
    from ...core.session_presence import process_ends_with_its_run
    from ...servers.agent.result_utils import collect_final_result

    process_ends_with_its_run()
    try:
        if raw:
            collecting = collect_final_result(
                agent, task, request_id=control.request_id, session_id=session_id, llm_override=llm_override,
                llm_profile_info_override=llm_profile_info, llm_tiers=llm_tiers or {})
        else:
            collecting = stream_run(
                agent, task, control, session_id, verbose=verbose, show_tools=show_tools, show_status=show_status,
                llm_override=llm_override, llm_profile_info=llm_profile_info, llm_tiers=llm_tiers)
        return control.run(collecting, task)
    finally:
        process_ends_with_its_run(False)


def print_result(result: dict, *, raw: bool, show_tools: bool, verbose: bool,
                 streamed_errors: list) -> None:
    """The result as JSON with --raw; else the tool calls and the errors after the run. The answer is not
    repeated: the stream printed it as it arrived."""
    if raw:
        print(dumps_lenient(result, indent=2), flush=True)   # before the shutdown, which can take a while
        return
    calls = result.get("calls") or []
    if calls and show_tools:
        print("\nTool calls:")
        for call in calls:
            print(colorize(_tty_text(f"- {call.get('server')} :: {call.get('action')}", multiline=False), "36"))
            try:
                shown = yaml.safe_dump(call.get("result"), allow_unicode=True, sort_keys=False)
            except yaml.YAMLError:   # a tool's own object
                shown = dumps_lenient(call.get("result"))
            for line in shown.rstrip().splitlines():
                print(f"    {_tty_text(line, multiline=False)}")

    errors = [error for error in result.get("errors") or [] if error not in streamed_errors]
    if errors:
        print("\n" + colorize("Errors:", "31"))
        for error in errors:
            print(f"  - {_tty_text(str(error))}")

    if verbose:
        print("\n" + colorize("Raw result JSON:", "35"))
        print(_tty_text(dumps_lenient(result, indent=2)))
