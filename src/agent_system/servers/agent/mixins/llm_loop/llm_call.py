"""The LLM call of a step: _call_llm_with_streaming, its streaming and its polled path.

One call, one model, no retries: those and the fallback chain are fallback.py. While the model is
silent, status events and heartbeats keep flowing and a Stop ends the wait (_CallWatch). Both paths
end on one thinking_complete event, with a provider's content filter turned into an error by the same
rule (_content_filter_as_error).

The paths are module functions: _call_llm_with_streaming needs of its ``self`` only ``name`` and
``_reasoning_loop_config``, and hands them on as arguments.
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import logging
from typing import TYPE_CHECKING, Any, AsyncIterator, Awaitable, Callable, Dict, Iterable, Iterator, List, Optional

from .....core.cancellation import CancellationToken
from .....core.request_context import current_model_steps
from .....llm.caller_llm import context_for_tool
from .....llm.models import ChatMessage, LLMClient, abandon_report, new_call_facts
from .....llm.structured_output import ResponseFormat
from .....llm.text_sanitizer import WholeCharacterStream
from .....tools.status import StatusScope
from ... import reply_suggestion
from ...components.waiting import TICK_S, events_while
from ...reasoning_loop import ReasoningLoopError, build_detectors

if TYPE_CHECKING:
    from ...server import Agent

logger = logging.getLogger(__name__)

# How long after a Stop a client may take to end its call itself (_CallWatch): it books the call with the usage it has
# seen, and a cancel from here cuts into that.
STREAM_GRACE_S = 1.0
# A blocking client may be a coding CLI, whose stop waits 30 s for its process to end and 30 s for the run's record.
# A forced cancel does not wait for it: it cancels the run's own task.
BLOCKING_GRACE_S = 75.0
# How long a model call that was cancelled is given to clean up (_let_go).
CLEANUP_WAIT_S = 15.0

# llm_progress hooks fire every this many characters of thinking. A hook sets its own, coarser interval on top;
# this one bounds what the dispatch costs a stream.
_REASONING_PROGRESS_TICK = 2000


def _content_filter_as_error(assistant: Any, finish_reason: Optional[str], llm: Any,
                             refusal: Optional[str] = None) -> None:
    """Mark a provider content-filter stop as an upstream error, in place: the "error" key engages the fallback chain.

    A filter is deterministic per content: the same model asked again refuses again, and a partial answer it cut
    is no complete one. Left alone: an answer that carries an error already, and one with tool calls (Gemini
    reports a non-standard finish_reason and still returns usable ones).

    *refusal* is the provider's own reason, as a client hands it next to finish_reason; it goes into the message.
    """
    if (finish_reason != "content_filter" or not isinstance(assistant, dict)
            or "error" in assistant or assistant.get("tool_calls")):
        return
    why = f": {refusal}" if refusal else ""
    assistant["error"] = {
        "message": (f"Provider content filter blocked the response "
                    f"(model={getattr(llm, 'model', '?')}){why}"),
        "type": "content_filter",
    }


def _name_the_model(event: dict, llm: Any) -> dict:
    """Name on a thinking_complete the model that ran the call, in place.

    A fallback or a walk around a blocked LLM runs on a client the caller never
    handed in, and a surface pricing the call needs its model.
    """
    model = getattr(llm, "model", None)
    if isinstance(model, str) and model:
        event["model"] = model
        # Who answered, not what the client is: a batch client's sync fallback bills in full.
        event["batch"] = getattr(llm, "last_was_batch", None) is True
    return event


class _ThinkingWatch:
    """The thinking of one streaming call: the reasoning-loop detectors and the llm_progress ticks.

    Both belong to the call: a retry and a stream restart (reset) begin with empty windows. build_detectors
    gives two, a short window and a long one for the periods the short one cannot span.
    """

    def __init__(self, agent_name: str, llm: Any, reasoning_loop_config: Dict[str, Any],
                 watch_reasoning: bool,
                 on_reasoning_progress: Optional[Callable[[str, int, int], Awaitable[Any]]]):
        self._agent_name = agent_name
        self._llm = llm
        self._config = reasoning_loop_config
        self._watch = watch_reasoning
        self._on_progress = on_reasoning_progress
        self.reset()

    def reset(self) -> None:
        self.detectors = build_detectors(
            # Off for the retry the detector itself asked for: there is nothing sensible left to do after a second abort.
            enabled=bool(self._config["enabled"]) and self._watch,
            repetition_threshold=float(
                self._config["repetition_threshold"]))
        self.parts: List[str] = []
        self.chars = 0
        self.ticked_at = 0

    async def record(self, delta: str) -> None:
        """One thinking delta: raises ReasoningLoopError on a loop, ticks the progress hooks."""
        # What a client calls a thinking delta: raw reasoning for most models, for the OpenAI family a summary of it.
        # The threshold is calibrated on raw reasoning, so there it catches only the degenerate case.
        for _detector in self.detectors:
            loop_reason = _detector.record(delta)
            if loop_reason:
                logger.warning(
                    "[%s] Aborting the call: %s (model=%s, %d characters "
                    "of thinking so far)",
                    self._agent_name, loop_reason, getattr(self._llm, "model", "?"),
                    _detector.characters_seen)
                # A client that reports the stream it is left with writes the reason into its row.
                abandon_report.set({"reported": False, "fields": {
                    "error": f"reasoning loop aborted: {loop_reason}",
                    "finish_reason": "reasoning_loop_aborted",
                    "response_data": {"reasoning_loop": {
                        "characters": _detector.characters_seen,
                        "reason": loop_reason}}}})
                raise ReasoningLoopError(
                    loop_reason,
                    characters=_detector.characters_seen)

        if self._on_progress is not None:
            self.parts.append(delta)
            self.chars += len(delta)
            if self.chars - self.ticked_at >= _REASONING_PROGRESS_TICK:
                try:
                    await self._on_progress(
                        "".join(self.parts), self.chars,
                        self.ticked_at)
                except Exception as exc:  # an observer never breaks the call
                    logger.warning("[%s] llm_progress hooks failed: %s",
                                   self._agent_name, exc)
                self.ticked_at = self.chars


class _CallWatch:
    """What is watched for while a model call says nothing: its limit, a Stop, the next heartbeat.

    *grace_s* is how long a client may take to end the call itself after a Stop; *max_ticks* limits the call (None:
    the client's own timeouts do).
    """

    def __init__(self, step: int, token: Optional[CancellationToken], heartbeat_s: float, *,
                 grace_s: float, max_ticks: Optional[int] = None):
        self._step = step
        self._token = token
        # 0 or less: no heartbeats; less than a tick: one per tick.
        self._heartbeat = max(1, int(heartbeat_s / TICK_S)) if heartbeat_s > 0 else 0
        self._grace = grace_s
        self._max_ticks = max_ticks
        self._silent = 0        # ticks since the client last said something
        # When the Stop was first seen. A time, not a count: a stream that flows is looked at once per chunk.
        self._stopped_at: Optional[float] = None

    def heard(self) -> None:
        self._silent = 0

    def __call__(self) -> Iterator[dict]:
        now = asyncio.get_running_loop().time()
        self._silent += 1
        if self._max_ticks is not None and self._silent > self._max_ticks:
            raise asyncio.TimeoutError(f"LLM task timed out after {self._max_ticks * TICK_S:.0f} seconds "
                                       f"(max_iterations={self._max_ticks})")
        if self._token is not None and self._token.is_cancelled:
            if self._stopped_at is None:
                self._stopped_at = now
            if now - self._stopped_at > self._grace:
                raise asyncio.CancelledError("Request cancelled by user")
        if self._heartbeat and self._silent % self._heartbeat == 0:
            yield {"type": "heartbeat", "step": self._step + 1, "timestamp": now}


async def _let_go(call: asyncio.Task) -> None:
    """End a model call the run leaves, and wait for its cleanup: the provider's request is given back, and what the
    client still reports or hands over is there. Bounded: a cleanup that hangs does not hold the cancel up."""
    if not call.done() and not call.cancelling():       # a second cancel would cut the cleanup
        call.cancel()
    await asyncio.wait({call}, timeout=CLEANUP_WAIT_S)
    if not call.done():
        logger.warning("A model call has not ended %.0f s after its cancel: it may go on and be billed", CLEANUP_WAIT_S)
    elif not call.cancelled() and call.exception() is not None:
        logger.warning("A model call failed while it was being ended: %r", call.exception())


class _StreamReader:
    """A client's stream, opened, read and closed in one task of its own.

    One task: what the client holds across its yields (a timeout, a cancel scope) has to end where it began. A task of
    its own: the run can wait for a chunk without being stuck in the client. A chunk is read when the run asks for it
    and not ahead, so a run that leaves with a chunk in hand leaves the client at its ``yield``, where a client
    reports a stream its caller abandons.
    """

    def __init__(self, stream: AsyncIterator[dict]):
        self._asked: asyncio.Queue[asyncio.Future] = asyncio.Queue()
        self._context = contextvars.copy_context()
        self._task = asyncio.create_task(self._read(stream), context=self._context)

    def next(self) -> asyncio.Future:
        """The next chunk, or None at the end of the stream; what the client raises, as it raised it."""
        chunk = asyncio.get_running_loop().create_future()
        self._asked.put_nowait(chunk)
        return chunk

    async def _read(self, stream: AsyncIterator[dict]) -> None:
        asked = await self._asked.get()
        try:
            async with contextlib.aclosing(stream):
                async for chunk in stream:
                    asked.set_result(chunk)
                    asked = await self._asked.get()
        except BaseException as error:
            if asked.done():        # the run has left (close)
                raise
            asked.set_exception(error)
        else:
            asked.set_result(None)

    async def close(self) -> None:
        """Leave the stream; at its end there is nothing to leave."""
        # The client reads the run's reason for leaving in its own context (llm.models.abandon_report).
        self._context.run(abandon_report.set, abandon_report.get())
        await _let_go(self._task)


async def _streamed_call(
    llm: LLMClient,
    messages: List[ChatMessage],
    tools_schema: List[Dict[str, Any]],
    cancellation_token: CancellationToken,
    step: int,
    yield_pending_status_fn: Callable[[], Iterable[dict]],
    status_scope: Optional[StatusScope],
    wire_format: Dict[str, Any],
    thinking: _ThinkingWatch,
    agent_name: str,
    heartbeat_interval_seconds: float,
):
    """The streaming path: the deltas as they come, status events between them and while none comes."""
    accumulated_content = []
    final_assistant = None
    final_usage = None
    final_finish_reason = None  # "length", "content_filter", ...
    final_refusal = None  # the provider's reason for a content filter, see _content_filter_as_error

    watch = _CallWatch(step, cancellation_token, heartbeat_interval_seconds, grace_s=STREAM_GRACE_S)
    reader = _StreamReader(llm.chat_tools_streaming(
        messages, tools_schema,
        cancellation_token=cancellation_token,
        status_scope=status_scope,
        **wire_format,
    ))
    try:
        while True:
            arrived = reader.next()
            async with contextlib.aclosing(events_while(arrived, yield_pending_status_fn, watch=watch)) as events:
                async for event in events:
                    yield event
            chunk = arrived.result()
            if chunk is None:
                break
            watch.heard()
            chunk_type = chunk.get("type")

            if chunk_type == "thinking_delta":
                yield {"type": "reasoning_delta", "step": step + 1, "delta": chunk["delta"]}

                await thinking.record(chunk["delta"])

            elif chunk_type == "content_delta":
                yield {"type": "thinking_delta", "step": step + 1, "delta": chunk["delta"], "accumulated": chunk["accumulated"]}
                accumulated_content.append(chunk["delta"])

            elif chunk_type == "stream_restart":
                # The client starts over after deltas went out: this call's buffers and loop windows too, and the
                # chat empties the step's thinking (the answer it renders from `accumulated`).
                accumulated_content = []
                thinking.reset()
                yield {"type": "reasoning_reset", "step": step + 1}

            elif chunk_type == "final":
                final_assistant = chunk["assistant"]
                if "usage" in chunk:
                    final_usage = chunk["usage"]
                if chunk.get("finish_reason"):
                    final_finish_reason = chunk["finish_reason"]
                final_refusal = chunk.get("refusal")
    finally:
        # Left early (a ReasoningLoopError, a cancel), the client reports that call's end at once, not when GC finds it.
        await reader.close()

    # A streaming client reports a filter only by the finish_reason; its assistant never has the "error" key.
    _content_filter_as_error(final_assistant, final_finish_reason, llm, final_refusal)
    if final_assistant is not None and "error" not in final_assistant:
        _model = getattr(llm, "model", "?")
        if final_finish_reason == "incomplete_stream":
            # No error, not even when empty: that would move the rest of the run onto the fallback, or end one that has
            # none, for what is mostly a hiccup of the network. An empty answer is asked again by the step.
            logger.warning(
                "[%s] Stream ended without a [DONE] marker; the answer may be "
                "truncated (model=%s, chars=%d, tool_calls=%d)",
                agent_name, _model, len(final_assistant.get("content") or ""),
                len(final_assistant.get("tool_calls") or []),
            )

    if final_assistant:
        result = {"type": "thinking_complete", "step": step + 1, "assistant": final_assistant}
        if final_usage:
            result["usage"] = final_usage
        # "length" among them: without it a cut-off answer would count as complete.
        if final_finish_reason:
            result["finish_reason"] = final_finish_reason
        yield result
    else:
        yield {"type": "thinking_complete", "step": step + 1, "assistant": {"role": "assistant", "content": "".join(accumulated_content)}}


async def _polled_call(
    llm: LLMClient,
    messages: List[ChatMessage],
    tools_schema: List[Dict[str, Any]],
    cancellation_token: CancellationToken,
    step: int,
    yield_pending_status_fn: Callable[[], Iterable[dict]],
    status_scope: Optional[StatusScope],
    wire_format: Dict[str, Any],
    timeouts: Any,
    heartbeat_interval_seconds: float,
    hand_down: Optional[str] = None,
    on_steps: Optional[Callable[[list], None]] = None,
):
    """The non-streaming path: the answer in one piece, status events and heartbeats while it is awaited. *on_steps*
    takes the tool steps a model that is a run of its own made (current_model_steps), in this call's context only."""
    # The context holds the profile the run hands its tools: a model that is a run of its own (a coding CLI) makes the
    # run's tool calls itself, and a sub-agent one of them starts follows the run's switch (llm/caller_llm.py).
    context = context_for_tool(hand_down)
    late = False        # the call has ended: the run saves its history, steps handed over after it go nowhere

    def take(steps: list) -> bool:
        if late or on_steps is None:
            # a cleanup that outlasted the wait below: the run, or the next one of the session, is past them
            logger.warning("A model handed %d steps over after its call had ended: not kept", len(steps))
            return False
        on_steps(steps)
        return True

    if on_steps is not None:
        context.run(current_model_steps.set, take)
    llm_task = asyncio.create_task(llm.chat_tools(
        messages, tools_schema,
        cancellation_token=cancellation_token,
        status_scope=status_scope,
        **wire_format,
    ), context=context)

    # The limit is a net for a call that is truly stuck (24 h by default): a batch has its own (max_wait_hours in
    # llm.yaml), any other call its client's request timeout.
    watch = _CallWatch(step, cancellation_token, heartbeat_interval_seconds, grace_s=BLOCKING_GRACE_S,
                       max_ticks=timeouts.llm_task_max_iterations if timeouts else 864000)
    try:
        async with contextlib.aclosing(events_while(llm_task, yield_pending_status_fn, watch=watch)) as events:
            async for event in events:
                yield event
    except BaseException:
        # Its cleanup ends before the run saves its history: a model that is a run of its own hands the calls it made
        # over there (on_steps), and the history saved before them would not hold them.
        try:
            await _let_go(llm_task)
        finally:
            late = True
        raise

    llm_out = llm_task.result()
    result = {"type": "thinking_complete", "step": step + 1, "assistant": llm_out.get("assistant", {})}
    if "usage" in llm_out:
        result["usage"] = llm_out["usage"]
    if llm_out.get("finish_reason"):
        result["finish_reason"] = llm_out["finish_reason"]
    # Not every blocking client turns the filter into an error itself.
    _content_filter_as_error(result["assistant"], llm_out.get("finish_reason"), llm, llm_out.get("refusal"))
    yield result


class LLMCallMixin:
    """The LLM call of a step (see the module docstring).

    Relies on Agent.__init__ for ``name`` and ``_reasoning_loop_config`` (the streaming path) and
    ``timeouts`` and ``system_config`` (the polled path).
    """

    async def _call_llm_with_streaming(
        self: Agent,
        llm: LLMClient,
        messages: List[ChatMessage],
        tools_schema: List[Dict[str, Any]],
        cancellation_token: CancellationToken,
        step: int,
        yield_pending_status_fn,
        status_scope: Optional[StatusScope] = None,
        watch_reasoning: bool = True,
        on_reasoning_progress=None,
        response_format: Optional[ResponseFormat] = None,
        hand_down: Optional[str] = None,
        on_steps: Optional[Callable[[list], None]] = None,
        heartbeat_interval_seconds: float = 0.0,
    ):
        """Ask *llm* once: the events of the call as they come, ending on one ``thinking_complete``.

        A client with ``chat_tools_streaming`` gives thinking_delta and reasoning_delta events; any other
        answers in one piece. Status events go out in between.

        Args:
            status_scope: Where a non-streaming client reports its own progress (a batch's state).
            on_reasoning_progress: Optional ``async (text, chars, previous_chars)``, awaited every
                _REASONING_PROGRESS_TICK characters of thinking.
            response_format: The structured output to put on the wire, only ever one the LLM said it takes.
                None: the keyword is not passed at all, so a client that never wired it is not given it.
            hand_down: The LLM profile the run hands its tools (_profile_to_hand_down), for what a
                non-streaming model starts itself (a coding CLI's tool calls).
            on_steps: Takes the tool steps a non-streaming model that is a run of its own made into the
                run's history (current_model_steps); a streaming model makes none.
            heartbeat_interval_seconds: How often a heartbeat goes out while the model says nothing; 0: never.
        """
        wire_format = {"response_format": response_format} if response_format is not None else {}
        new_call_facts()    # before a path copies this context for the task its client runs in
        if llm.supports_streaming():
            call = _streamed_call(
                llm, messages, tools_schema, cancellation_token, step, yield_pending_status_fn,
                status_scope, wire_format,
                _ThinkingWatch(self.name, llm, self._reasoning_loop_config,
                               watch_reasoning, on_reasoning_progress),
                self.name, heartbeat_interval_seconds)
        else:
            call = _polled_call(
                llm, messages, tools_schema, cancellation_token, step, yield_pending_status_fn,
                status_scope, wire_format,
                self.timeouts, heartbeat_interval_seconds, hand_down, on_steps)
        # The reply the agent suggests comes off here, where both paths pass: nothing has read the answer yet.
        suggests = response_format is None and reply_suggestion.enabled(getattr(self, "agent_config", None))
        held = reply_suggestion.StreamFilter() if suggests else None
        # Closed with this generator: a stream left early is closed at once, not when GC finds it.
        characters = WholeCharacterStream()
        async with contextlib.aclosing(call) as events:
            async for event in events:
                event = characters.event(event)
                if held is not None and event is not None:
                    event = _without_suggestion_tag(event, held)
                if event is not None:
                    yield event


def _without_suggestion_tag(event: Dict[str, Any], held: reply_suggestion.StreamFilter) -> Optional[Dict[str, Any]]:
    """*event* with the suggested reply's tag taken off; None for a delta held back whole."""
    kind = event.get("type")
    if kind == "thinking_delta":
        return held.delta(event)
    if kind == "reasoning_reset":
        held.reset()
    elif kind == "thinking_complete":
        assistant = event.get("assistant") or {}
        content = assistant.get("content")
        if isinstance(content, str):
            text, reply = reply_suggestion.split(content, event.get("finish_reason"))
            if text != content:
                event = {**event, "assistant": {**assistant, "content": text}}
            if reply:
                event["reply_suggestion"] = reply
    return event
