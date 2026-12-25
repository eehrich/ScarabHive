"""A coding CLI (Claude Code, Antigravity) as one link of an agent's profile chain.

The agent runs as always; its model call goes to a coding_cli instance instead of an API. The CLI gets the
conversation as one task, runs its own tool loop -- the tools of the instance's workdir, through the MCP gateway:
the agent's own, where the workdir's gateway says ``caller`` -- and its final answer comes back as the assistant
message, without tool calls. A later call of the same session resumes that run with the messages added since; so does
the turn after a cancelled one. Whatever keeps the CLI from answering raises an error the chain moves on at.
"""
from __future__ import annotations

import asyncio
import json
import logging
import secrets
import time
from datetime import datetime, timezone
from typing import Any, Optional

from agent_system.llm.models import (
    ChatMessage, LLMClient, LLMConnectionError, LLMQuotaExhaustedError, LLMServerError,
)
from agent_system.llm.retry_utils import execute_with_cancellation
from agent_system.utils.fields import field_of
from plugins.coding_cli.task_parts import format_ranges
from plugins.llm_common.request_end import RequestReport

from . import run_answer
from .conversation import CONVERSATIONS, Known, known, render_with_media
from .runs import Runs

logger = logging.getLogger(__name__)

#: provider name -> the coding_cli `cli` it must find on the instance.
CLI_OF = {"claude_code": "claude", "antigravity": "antigravity"}
#: provider name -> the media coding_cli passes on to that CLI.
MEDIA_OF = {"claude_code": {"allow_images": True}, "antigravity": {"allow_images": True, "allow_audio": True}}
#: LLMModelConfig.thinking_level as the CLIs' --effort; "none" asks for none (the instance's stays).
EFFORT_OF = {"minimal": "low", "low": "low", "medium": "medium", "high": "high", "xhigh": "xhigh", "max": "max"}

#: How long an agy run that found its login expired waits before it starts once more, and how long no run is started
#: again after the second one failed the same way: a login that is gone costs no wait per call.
AUTH_RETRY_S = 15
LOGIN_LOST_S = 600
#: (instance, user) -> until when that login counts as gone. For every client, and per user, as agy may keep the login
#: in the user's home of the instance.
_login_lost_until: dict[tuple[str, str], float] = {}

#: agy ends a run on a step that is refused headless, with an empty answer. Resumed with these words it answers.
REFUSED_NOTE = ("Your last step was refused ({denied}): such steps are refused in this run, and there is no shell. "
                "Go on with your other tools and answer the task as it was asked.")
#: To an agy run that answered without all parts of a task that was too long for it: it still has the tool to read them.
UNREAD_NOTE = ("You answered without reading outsourced task part(s) {parts} (of {total}). "
               "Read ALL remaining part(s) with `{tool}` first -- they are part of your task (you may call it for "
               "multiple parts in parallel) -- and then give your complete answer.")


class CodingCliClient(LLMClient):
    def __init__(self, provider: str, model: str, *, context_window: int, capabilities: Any = None,
                 thinking_level: Optional[str] = None) -> None:
        """*model*: the coding_cli instance, or ``<instance>/<model>`` for one of the models it lists.
        *thinking_level* is sent as the run's effort."""
        self.provider = provider
        self.instance, _, self.cli_model = model.partition("/")
        self.model = model  # the key model_health blocks this link by
        self.effort = EFFORT_OF.get(thinking_level or "")
        self.base_url = f"coding_cli:{self.instance}"
        self.context_window = context_window
        self.capabilities = capabilities

    async def chat(self, messages: list, cancellation_token=None) -> str:
        return (await self.chat_tools(messages, [], cancellation_token=cancellation_token))["assistant"]["content"]

    async def chat_tools(self, messages: list, tools: list, cancellation_token=None, status_scope=None) -> dict[str, Any]:
        from agent_system.core.request_context import (
            current_run_agent, current_run_session, current_run_user, current_tool_bindings, current_tool_scope,
        )
        from agent_system.tools.status import current_request_id

        request_id, user, session = current_request_id.get(), current_run_user.get(), current_run_session.get()
        if not request_id or not user or not session:
            # The CLI's tool calls belong to the agent's session; there is none to give them.
            raise self.failed("no agent run around the call (request, user and session are needed)")
        agent, bindings = current_run_agent.get(), current_tool_bindings.get()
        label = getattr(agent, "name", None)
        settings = {
            # By name: a workdir that hands its caller's tools on gives the run exactly these.
            "_tools": _in_scope(_callable_names(tools, agent, session), current_tool_scope.get(), agent),
            # The run is this call and ends with it: no background run of its own.
            "_background": False, "_label": f"model call of {label}" if label else "model call",
            **({"model": self.cli_model} if self.cli_model else {}),
            **({"effort": self.effort} if self.effort else {}),
            # Never as `pin`, which a workdir without a gateway refuses: it hands the run no tool they could hold.
            **({"_pin": bindings} if bindings else {}),
        }
        # coding_cli resumes a run on the model, effort and bindings it was started with: another, or none, is another
        # conversation.
        key = (self.instance, self.cli_model, self.effort or "", json.dumps(bindings or {}, sort_keys=True, default=str),
               user, session)
        runs = Runs(self._server(), {"_user_id": user, "_session_id": session, "request_id": request_id},
                    cancellation_token)
        return await _ModelCall(self, runs, messages, key, settings, (self.instance, user), cancellation_token).answered()

    def _server(self) -> Any:
        from agent_system import app_state

        registry = app_state.registry  # the API's, or agent-run's: the instance runs in this process either way
        try:
            server = registry.get(self.instance) if registry is not None else None
        except KeyError:
            server = None
        if server is None:
            raise self.failed(f"coding_cli instance {self.instance!r} is not running in this process")
        cli = getattr(server, "cli", None)
        if cli != CLI_OF[self.provider]:
            raise self.failed(f"instance {self.instance!r} runs cli {cli!r}, provider {self.provider} needs "
                              f"{CLI_OF[self.provider]!r} -- fix the model entry", level=logging.ERROR)
        return server

    def failed(self, why: str, level: int = logging.WARNING, *, reached: bool = False) -> LLMServerError:
        """An error the chain moves on at. Unless the CLI's model was *reached*, the chain does not count it as a
        provider that got the request, and may wait for the network."""
        logger.log(level, "%s %s: %s -- the next link of the chain answers", self.provider, self.instance, why)
        return LLMServerError(f"{self.provider} {self.instance}: {why}", self.provider, self.instance,
                              reach_unknown=not reached)


class _ModelCall:
    """One model call and the runs that answer it, each a request of its own for the hooks."""

    def __init__(self, client: CodingCliClient, runs: Runs, messages: list, key: tuple[str, ...],
                 settings: dict[str, Any], login: tuple[str, str], cancellation_token: Any) -> None:
        self._client = client
        self._runs = runs
        self._messages = list(messages)  # as asked: the steps written into the history may go into the caller's list
        self._key = key
        self._settings = settings
        self._login = login
        self._token = cancellation_token
        self._args: dict[str, Any] = {}
        self._report: Optional[RequestReport] = None
        self._answer: Any = None
        #: The usage of runs another run of this call went on from, and those runs: their conversation holds its turns.
        self._spent: list[dict[str, Any]] = []
        self._went_on: list[str] = []
        #: The runs' steps, once they stand in the agent's history, and the run as a later call may go on from it.
        self._written: Optional[list[ChatMessage]] = None
        self._mark: Optional[Known] = None

    async def answered(self) -> dict[str, Any]:
        error: Optional[BaseException] = None
        try:
            try:
                await self._ask_until_it_answers()
            except Exception as exc:  # coding_cli raised instead of answering, say
                raise self._client.failed(f"coding_cli call failed: {type(exc).__name__}: {exc}") from exc
            text = self._text()
            # What the CLI's conversation holds, as the agent's history will: the steps, then this answer. Before the
            # end is reported: a cancel in here still says what was spent.
            self._mark = await asyncio.to_thread(
                known, self._answer["run_id"], [*self._messages, *self._steps_written()], text)
        except BaseException as exc:
            error = exc
            raise
        finally:
            try:
                await self._close(error)
            finally:
                self._settle(error)
        return {"assistant": {"role": "assistant", "content": text, "served_by": self._served_by},
                "usage": run_answer.summed(*self._spent, run_answer.usage_of(self._answer)), "finish_reason": "stop"}

    # --- the runs ----------------------------------------------------------------------------------------------

    async def _ask_until_it_answers(self) -> None:
        goes_on = await asyncio.to_thread(CONVERSATIONS.going_on, self._key, self._messages)
        added = await self._task(goes_on[1]) if goes_on else {"task": ""}
        if added["task"].strip():
            await self._ask({**added, "resume": goes_on[0]})
        else:
            await self._ask(await self._task(self._messages))
        if "resume" in self._args and run_answer.refused_to_resume(self._answer):
            why = self._answer.get("error")
            logger.info("%s: run %s cannot be resumed (%s), starting a fresh one", self._served_by,
                        self._args["resume"], why)
            await self._report_end(f"resume refused: {why}")
            await self._ask(await self._task(self._messages))
        if self._client.provider != "antigravity":
            return
        if run_answer.lost_its_login(self._answer) and time.monotonic() >= _login_lost_until.get(self._login, 0.0):
            await self._start_once_more()
        if denied := run_answer.refused_steps(self._answer):
            named = ", ".join(denied)
            await self._go_on(f"ended on a refused step: {named}", REFUSED_NOTE.format(denied=named))
        if unread := run_answer.unread_parts(self._answer):
            missing = format_ranges(unread)
            await self._go_on(f"answered without reading outsourced task part(s): {missing}", UNREAD_NOTE.format(
                parts=missing, total=self._answer.get("outsourced_parts") or max(unread),
                tool=self._answer.get("task_tool") or "mcp_gateway_read_task_part"))

    async def _task(self, messages: list) -> dict[str, Any]:
        """*messages* as coding_cli's arguments. In a thread: attachments are read, converted and encoded here."""
        task, media = await asyncio.to_thread(render_with_media, messages, **MEDIA_OF[self._client.provider])
        return {"task": task, **({"_media": media} if media else {})}

    async def _ask(self, task: dict[str, Any]) -> None:
        """One run on *task*, to its end."""
        await self._begin(task)
        await self._run()

    async def _begin(self, task: dict[str, Any]) -> None:
        self._args, self._answer = {**task, **self._settings}, None
        self._report = RequestReport(self._client, self._client.provider, is_streaming=False)
        await self._report.start(self._client.base_url, _without_data(self._args))

    async def _run(self) -> None:
        self._answer = None  # of a call that is stopped now, the end of this run counts
        self._answer = await self._runs.run(self._args)
        if run_answer.is_done(self._answer):
            _login_lost_until.pop(self._login, None)

    async def _start_once_more(self) -> None:
        """agy renews its login itself, and a run that starts while it does finds it expired."""
        logger.info("%s: run %s found the login expired, starting once more in %d s", self._served_by,
                    self._answer.get("run_id"), AUTH_RETRY_S)
        await execute_with_cancellation(asyncio.sleep(AUTH_RETRY_S), self._token)
        await self._run()
        if run_answer.lost_its_login(self._answer):
            _login_lost_until[self._login] = time.monotonic() + LOGIN_LOST_S

    async def _go_on(self, why: str, note: str) -> None:
        """Resume the run that just ended, once, with *note*."""
        logger.info("%s: run %s %s -- resuming it once", self._served_by, self._answer.get("run_id"), why)
        # The media once more: agy reads them as files, which went with the run.
        media = {name: self._args[name] for name in ("_media",) if name in self._args}
        resumed = {"task": note, "resume": self._answer["run_id"], **media}
        self._spent.append(run_answer.usage_of(self._answer))
        try:
            await self._report_end(why)
        except asyncio.CancelledError:
            await self._begin(resumed)  # its end carries what was spent; no other request is open
            raise
        if "resume" in self._args:
            self._went_on.append(self._args["resume"])
        await self._ask(resumed)

    # --- what is made of them -----------------------------------------------------------------------------------

    @property
    def _served_by(self) -> str:
        return f"{self._client.provider}:{self._client.instance}"

    def _text(self) -> str:
        """The answer, or the error the chain moves on at."""
        client, answer = self._client, self._answer
        if not isinstance(answer, dict):
            raise client.failed(f"no answer from coding_cli: {str(answer)[:200]}")
        run = f"run {answer.get('run_id') or '-'}"
        if not run_answer.is_done(answer):
            why = answer.get("error") or answer.get("note") or answer.get("state") or "no reason given"
            named = f"{client.provider} {client.instance}: {why}"
            if isinstance(limit := answer.get("limit"), dict):
                resets = limit.get("resets_at")
                wait = max(0.0, float(resets) - time.time()) if isinstance(resets, (int, float)) else None
                logger.warning("%s: the subscription's limit -- %s", self._served_by, why)
                raise LLMQuotaExhaustedError(named, client.provider, client.instance, retry_after=wait)
            # Before the cause: a run that worked and then lost the network must not run twice, tools and all, after
            # a wait for it.
            reached = run_answer.reached_its_model(answer) or any(usage["total_tokens"] for usage in self._spent)
            if not reached and (cause := run_answer.transport_cause(answer)) is not None:
                logger.warning("%s: the CLI did not reach its API -- %s", self._served_by, cause)
                raise LLMConnectionError(named, client.provider, client.instance) from cause
            raise client.failed(f"{run} {answer.get('state') or 'not started'}: {why}", reached=reached)
        if answer.get("result_cut"):
            raise client.failed(f"{run}: the answer is longer than the instance hands on "
                                "(coding_cli max_result_chars)", reached=True)
        text = run_answer.words(answer.get("result"))
        if not isinstance(text, str) or not text.strip():
            raise client.failed(f"{run} ended without an answer", reached=True)
        return text

    async def _close(self, error: Optional[BaseException]) -> None:
        """Write the runs' steps into the history and report the last run's end."""
        try:
            if self._answer is None:
                self._answer = await self._runs.last_words()
        finally:
            self._steps_written()
            if self._report is not None and not self._report.ended:
                if error is None:
                    await self._report_end(None)
                else:
                    await self._report_end(f"{type(error).__name__}: {error}", unanswered=run_answer.summed(
                        *self._spent, run_answer.usage_of(self._answer)))

    async def _report_end(self, error: Optional[str], unanswered: Optional[dict[str, Any]] = None) -> None:
        """*unanswered* is what a call spent that raises: no post_llm_call books it, so the report carries it, under
        the model its answered calls are booked by."""
        answer = self._answer
        await self._report.end(
            model=(answer.get("model") if isinstance(answer, dict) else None) or self._client.model,
            response_data=answer, usage=run_answer.usage_of(answer), finish_reason=None if error else "stop", error=error,
            unanswered_usage=unanswered, unanswered_model=self._client.model if unanswered else None,
            routing={"selected": self._served_by})

    def _settle(self, error: Optional[BaseException]) -> None:
        """Which conversations a later call may still go on with."""
        stopped = isinstance(error, asyncio.CancelledError)
        if stopped and not run_answer.worth_resuming(self._answer):
            return  # one of them holds the work so far; resumed, it is told the next message twice at worst
        if "resume" in self._args and run_answer.went_on(self._answer):
            self._went_on.append(self._args["resume"])
        CONVERSATIONS.forget(self._key, self._went_on)
        if stopped:
            self._mark = known(self._answer["run_id"], [*self._messages, *self._steps_written()], None)
        if self._mark is not None:
            CONVERSATIONS.remember(self._key, self._mark)

    def _steps_written(self) -> list[ChatMessage]:
        if self._written is None:
            self._written = self._write_steps()
        return self._written

    def _write_steps(self) -> list[ChatMessage]:
        """The runs' calls as steps of the agent's history (``current_model_steps``, only in the agent loop's own
        call), so that another model, a restart or a reader knows what was done. The messages the history took."""
        from agent_system.core.request_context import current_model_steps

        take = current_model_steps.get()
        if not self._runs.steps or take is None:
            return []
        try:
            written = _step_messages(self._runs.steps, self._served_by)
            return written if take(written) else []  # too late for a run that was saved already
        except Exception:  # the answer stands; the CLI's conversation, which the next call resumes, holds the steps
            logger.exception("%s: the run's %d tool step(s) could not be written into the agent's history",
                             self._served_by, len(self._runs.steps))
            return []


def _step_messages(taken: list[dict[str, Any]], served_by: str) -> list[ChatMessage]:
    """Each call of a run as an API model's loop writes it: the call, then what it answered."""
    now, tag, out = datetime.now(timezone.utc), secrets.token_hex(4), []
    for number, step in enumerate(taken, 1):
        call_id = f"cli_{tag}_{number}"
        function = {"name": step["name"], "arguments": json.dumps(step["arguments"], ensure_ascii=False, default=str)}
        out += [ChatMessage(role="assistant", content=None, served_by=served_by, timestamp=now,
                            # the request the call ran under: the chat shows it on that status line, not a second time
                            tool_request_ids={call_id: step["request_id"]} if step.get("request_id") else None,
                            tool_calls=[{"id": call_id, "type": "function", "function": function}]),
                ChatMessage(role="tool", tool_call_id=call_id, name=step["name"], content=step["text"], timestamp=now,
                            multimodal_content=step["media"] or None)]
    return out


def _without_data(args: dict[str, Any]) -> dict[str, Any]:
    """*args* for a report: how much each medium holds instead of what."""
    if "_media" not in args:
        return args
    return {**args, "_media": [{**item, "data": f"<{len(item['data'])} b64 chars>"} for item in args["_media"]]}


def _callable_names(tools: Any, agent: Any, session: str) -> list[str]:
    """The names of a call's tools. With ``tool_search`` among them those it would load as well: the CLI cannot call
    it, and its own tool list is lazy already."""
    from agent_system.servers.agent.deferred_tools import TOOL_SEARCH

    names = _tool_names(tools)
    if TOOL_SEARCH not in names:
        return names
    names += _tool_names(agent.get_run_tool_schemas(session)) if agent is not None else []
    return [name for name in dict.fromkeys(names) if name != TOOL_SEARCH]


def _tool_names(tools: Any) -> list[str]:
    names = (field_of(field_of(tool, "function") or tool, "name") for tool in tools or ())
    return [name for name in names if isinstance(name, str) and name]


def _in_scope(names: list[str], scope: Any, agent: Any) -> list[str]:
    """The tools the agent run's tool scope lets through: the agent's own loop would refuse the others."""
    if scope is None:
        return names
    from agent_system.servers.agent.components.tool_scope import admits

    resolve = getattr(agent, "_resolve_flat_tool_name", None)
    return [name for name in names if admits(scope, name, resolve(name)[1] if resolve else None)]
