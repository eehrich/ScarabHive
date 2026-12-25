"""The LLM call of a step with its recoveries: the retry loop until the step has an answer.

_call_step_llm calls the step's LLM until it answers, and decides here, in the one place, what each
failure means; the rules are in docs/_arch_agent_architecture.md ("What Triggers a Block"). In short:
some failures are asked once more on the same model (an error in the body, a reasoning loop, a short
rate limit), some block the LLM for every agent (llm/model_health.py), and then the step takes its
next fallback (step_llm.py). With the chain used up the error goes to the caller, unless no LLM of it
could even be reached: then the step waits for the network, within network_outage_seconds.
"""
from __future__ import annotations

import asyncio
import contextlib
import copy
import errno
import functools
import hashlib
import logging
import socket
import ssl
import time
from typing import TYPE_CHECKING, Any, Dict, Optional
from urllib.parse import urlsplit

import httpcore
import httpx

from .....llm import network_state
from .....llm.model_health import model_health
from .....llm.message_roles import opens_a_turn
from .....llm.models import (
    LLMConnectionError,
    LLMQuotaExhaustedError,
    LLMRateLimitError,
    LLMServerError,
    abandon_report,
)
from .....llm.structured_output import (
    JSON_OBJECT, STRUCTURED_OUTPUT_UNSUPPORTED, supports_response_format, unsupported_message,
)
from ...components.waiting import events_while
from ...reasoning_loop import ReasoningLoopError
from .llm_call import _name_the_model
from .....utils.reasoning_artifacts import strip_tool_set_bound_reasoning
from .state import LoopState, StepEnd, StepState


def tools_fingerprint(tools: list) -> str:
    """The tool list a request carries, by its names in order (ChatMessage.tools_key).

    Names, not whole schemas: a description that changes per call would unbind
    every block on every call."""
    names = [((t.get("function") or {}).get("name") or t.get("name") or "") if isinstance(t, dict) else str(t)
             for t in tools or []]
    return hashlib.sha1("\n".join(names).encode("utf-8"), usedforsecurity=False).hexdigest()[:16]


if TYPE_CHECKING:
    from ...server import Agent

logger = logging.getLogger(__name__)


#: ``injected_by`` of the note that describes a run's structured output to the model.
FORMAT_NOTE = "agent.structured_output"

# This machine is out of file descriptors: httpx reports it as a ConnectError, like an unreachable endpoint.
_LOCAL_EXHAUSTION_ERRNOS = frozenset({errno.EMFILE, errno.ENFILE})

#: A network outage: the first wait before the chain is asked again, and the longest one (each
#: further wait doubles). Short enough that a run comes back within two minutes of the network.
OUTAGE_FIRST_WAIT_S = 10.0
OUTAGE_MAX_WAIT_S = 120.0
#: The clock the outage budget is measured on (tests replace it).
_now = time.monotonic

# The way to the endpoint is gone: unroutable, the network down, the connect timed out. A refused
# connection is not among them: the host answered -- a wrong port, a local server not started.
_UNREACHABLE_ERRNOS = frozenset({errno.ENETUNREACH, errno.EHOSTUNREACH, errno.ENETDOWN, errno.ETIMEDOUT})

#: Failures of a connection that was up: the request may have reached the provider.
_AFTER_CONNECT = (httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError, httpx.ReadTimeout,
                  httpx.WriteTimeout, httpcore.ReadError, httpcore.WriteError, httpcore.RemoteProtocolError,
                  httpcore.ReadTimeout, httpcore.WriteTimeout)


def _never_reached(exc: BaseException) -> bool:
    """Did this call fail before any request could reach the provider (connect, DNS)?

    A read timeout, a broken stream or an unreadable body come from a provider that may have got the
    request: asked again they repeat, and may be billed again. A refused connection and TLS are no
    outage either. The whole cause chain is read (the clients ``raise ... from``); a failure of a
    connection that was up decides first, for it carries the OSError of its dropped socket as cause.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    found = False
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, (ssl.SSLError, ConnectionRefusedError) + _AFTER_CONNECT):
            return False
        if isinstance(cur, (httpx.ConnectError, httpx.ConnectTimeout, socket.gaierror)):
            found = True
        elif isinstance(cur, OSError) and cur.errno in _UNREACHABLE_ERRNOS:
            found = True
        elif type(cur).__name__ in ("ClientConnectorError", "ClientConnectorDNSError"):   # aiohttp (Gemini SDK)
            found = True
        cur = cur.__cause__ or cur.__context__
    return found


def _host_of(client: Any) -> str:
    """Where a client's calls go, as the network evidence counts hosts (llm/network_state.py): the
    host of its base_url, else the base_url itself (a coding CLI's ``coding_cli:<instance>``), else
    the client's class -- not its model: two models of one SDK client go to one provider."""
    base = str(getattr(client, "base_url", None) or getattr(client, "_base_url", None) or "")
    return urlsplit(base).hostname or base or type(client).__name__


def _is_local_resource_exhaustion(exc: BaseException) -> bool:
    """Is this transport failure our own machine running out of file descriptors?

    A provider that cannot be reached and a process that cannot open a socket both surface as
    httpx.ConnectError. The first is what fallbacks are for; the second meets every client of the chain,
    and walking it only moves the run onto pricier models.
    """
    seen: set[int] = set()
    cur: BaseException | None = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, OSError) and cur.errno in _LOCAL_EXHAUSTION_ERRNOS:
            return True
        cur = cur.__cause__ or cur.__context__
    return False


async def _wait_unless_cancelled(seconds: float, token: Any) -> None:
    """Sleep *seconds*; a cancel of *token* ends the wait as CancelledError."""
    if token is None:
        await asyncio.sleep(seconds)
        return
    try:
        await asyncio.wait_for(token.wait_for_cancellation(), timeout=seconds)
    except asyncio.TimeoutError:
        return
    raise asyncio.CancelledError()


async def _pause(run: LoopState, seconds: float):
    """Wait *seconds* before the next call; the line that says so goes out while the wait lasts. A cancel of the run
    ends it as CancelledError."""
    wait = asyncio.ensure_future(_wait_unless_cancelled(seconds, run.main_token))
    async with contextlib.aclosing(events_while(wait, run.pending_status_events)) as events:
        async for event in events:
            yield event
    wait.result()


class FallbackMixin:
    """The step's LLM call and its recoveries (see the module docstring).

    Relies on Agent.__init__ for ``name``, ``_hook_manager`` and ``_step_llms``, on step_llm.py for
    the fallback (``_take_fallback``, ``_switch_to_fallback``) and on step.py for the events a cancel
    or a timeout ends the run with.
    """

    async def _call_step_llm(self: Agent, run: LoopState, st: StepState):
        """Phase: the step's LLM call, retried and moved along the fallback chain until it answers.

        Leaves the answer in ``st.llm_out``; ends the run (``st.end``) when no LLM is left to ask,
        on a cancel and on a timeout. An error no fallback can help with goes up as it came.
        """
        self._start_round(run, st)
        while True:  # Retry loop for fallbacks (rate limits + upstream errors)
            if st.model_steps:
                # The model that failed made tool steps first (a coding CLI's whole run): the history grew as over
                # many steps. The hooks run as before a next step, for the model asked now -- unsized, the work of
                # hours overflowed the window of every fallback. The budget note goes: they are followed by it anew.
                st.model_steps = False
                run.messages = [m for m in run.messages if m is not st.budget_note]
                self._step_llms[run.session_id] = st.current_llm
                async with contextlib.aclosing(self._run_pre_llm_hooks(run, st)) as events:
                    async for event in events:
                        yield event
                if st.ended():
                    return
            async with contextlib.aclosing(self._prepare_llm_call(run, st)) as events:
                async for event in events:
                    yield event
            if st.ended():
                return
            try:
                if st.network_wait is not None:
                    # Inside the try, like the rate-limit wait: a cancel during it ends the run
                    seconds, st.network_wait = st.network_wait, None
                    async with contextlib.aclosing(_pause(run, seconds)) as events:
                        async for event in events:
                            yield event
                    self._after_outage_wait(run, st)
                    continue  # prepared afresh for the LLM picked now
                if st.rate_limit_wait is not None:
                    (seconds, limit), st.rate_limit_wait = st.rate_limit_wait, None
                    async with contextlib.aclosing(_pause(run, seconds)) as events:
                        async for event in events:
                            yield event
                    if not model_health.available(st.current_llm, run.request_id):
                        # Another request's 429 blocked the model meanwhile, or that request probes it: this step
                        # walks around it too, as one failure of that burst (health_asked_at is the call's).
                        raise limit
                st.call_started = asyncio.get_event_loop().time()
                st.health_asked_at = model_health.now()
                async with contextlib.aclosing(self._attempt_llm_call(run, st)) as events:
                    async for event in events:
                        yield event

                # Upstream errors (a content filter, say) arrive as HTTP 200 with {"error": ...} in the body, not
                # as exceptions. Before the thinking_complete goes out: a retry leaks nothing to the client.
                _assistant_check: Dict[str, Any] = st.llm_out.get("assistant", {}) if st.llm_out else {}
                if "error" in _assistant_check:
                    st.round_reached = True
                    async with contextlib.aclosing(self._on_upstream_error(run, st, _assistant_check["error"])) as events:
                        async for event in events:
                            yield event
                    if st.ended():
                        return
                    continue

                # An answer lifts the LLM's block for every agent, if it was set before this call went out.
                model_health.release(st.current_llm, asked_at=st.health_asked_at)
                # An answer ends an outage: a later one gets the whole budget, and the base it
                # moved off is not brought back (one endpoint down is what the swap is for).
                run.outage_started, run.outage_began, run.outage_waits = None, None, 0
                network_state.note_answer()
                if st.pending_thinking_complete:
                    yield _name_the_model(st.pending_thinking_complete, st.current_llm)
                break

            except ReasoningLoopError as e:
                st.round_reached = True
                await self._on_reasoning_loop(run, st, e)
                continue

            except (LLMRateLimitError, LLMQuotaExhaustedError) as e:
                st.round_reached = True
                if await self._fall_back_on_rate_limit(run, st, e):
                    continue  # Retry with fallback
                raise

            except LLMServerError as e:
                if not e.reach_unknown:
                    st.round_reached = True
                if await self._fall_back_on_server_error(run, st, e):
                    continue  # Retry with fallback (request-scoped)
                raise

            except (LLMConnectionError, httpx.TransportError, ssl.SSLError,
                    httpx.HTTPStatusError) as e:
                if await self._fall_back_on_transport_error(run, st, e):
                    continue  # Retry with fallback
                raise

            except asyncio.CancelledError:
                # Streaming was cancelled - send proper status events and cancelled event
                async with contextlib.aclosing(self._cancelled_events(run, st.step, during_llm_call=True)) as events:
                    async for event in events:
                        yield event
                st.end = StepEnd.RUN
                return

            except asyncio.TimeoutError as e:
                # The call's own deadline (a batch job that takes too long), not a cancel of the user.
                timeout_msg = str(e) if str(e) else "LLM request timed out"
                logger.error(f"Request {run.request_id} timed out during LLM call at step {st.step + 1}: {timeout_msg}")
                async with contextlib.aclosing(self._stop_events(
                            run, st.step, "timeout",
                            worker_line=f"timeout at step {st.step + 1}: {timeout_msg}",
                            coordinator_line=f"timeout at step {st.step + 1}",
                            last_event={"type": "error", "request_id": run.request_id, "step": st.step + 1,
                                        "message": timeout_msg, "error_type": "timeout"})) as events:
                    async for event in events:
                        yield event
                st.end = StepEnd.RUN
                return

    async def _prepare_llm_call(self: Agent, run: LoopState, st: StepState):
        """Before each call of the retry loop: the session's step model, the structured output for
        this call's model, the schemas of deferred tools the history calls."""
        # For tools that size the context themselves (compact, summarize), see llm_for_session.
        self._step_llms[run.session_id] = st.current_llm
        # Decided per call: a fallback within the step is another model. The field goes on every call of the run,
        # tool steps included: it is part of the cached prefix (OpenAI renders the schema into the context,
        # Anthropic drops the cache when it changes), and on the last call only it would miss the cache there.
        st.wire_format = None
        response_format = run.response_format
        if response_format is not None:
            if supports_response_format(st.current_llm, response_format):
                st.wire_format = response_format
            elif not response_format.prompt_fallback:
                # A guard: every switch of model asks takes_format first. Without it a switch that does not would
                # send the request without its field.
                model_health.drop_probe(st.current_llm, run.request_id)
                error_msg = unsupported_message(st.current_llm, response_format)
                logger.warning("[%s] %s", self.name, error_msg)
                yield {"type": "error", "message": error_msg,
                       "error_type": STRUCTURED_OUTPUT_UNSUPPORTED}
                st.end = StepEnd.RUN
                return
            # A schema-less JSON mode says nothing about the shape, and a model without the field hears of the
            # format only here. Before the budget note, which has to stay the last thing the model reads.
            messages = run.messages
            # Once per request: a copy an earlier request of the session left stands far back in the history.
            asked = max((i for i, m in enumerate(messages) if opens_a_turn(m)), default=-1)
            if (st.wire_format is None or response_format.type == JSON_OBJECT) and not any(
                    getattr(m, "injected_by", None) == FORMAT_NOTE and m.content == run.format_note_text
                    for m in messages[asked + 1:]):
                note = self._structured_output_note(run.format_note_text, FORMAT_NOTE)
                if st.budget_note is not None and messages and messages[-1] is st.budget_note:
                    messages.insert(len(messages) - 1, note)
                else:
                    messages.append(note)
        # A tool the history calls goes out with its schema: hooks (tool_preload) and appended messages may have
        # written calls in since the run started.
        if run.context.deferred_tools is not None:
            run.context.deferred_tools.restore(run.messages, run.tools_schema)
        # A tool that joined the list since the last answer unbinds every earlier Claude thinking block from its
        # request, and an enforcing account refuses each request that still carries them. Compared by names, not
        # by length: a tool swapped for another unbinds them as well.
        key = tools_fingerprint(run.tools_schema)
        made_under = next((m.tools_key for m in reversed(run.messages)
                           if getattr(m, "tools_key", None) is not None), None)
        if made_under is not None and key != made_under:
            strip_tool_set_bound_reasoning(run.messages)
        run.tools_key = key

    async def _reasoning_progress(self: Agent, run: LoopState, st: StepState,
                                  text: str, chars: int, previous: int) -> None:
        # current_llm at call time: after a fallback the hooks see the model that is thinking.
        await self._hook_manager.execute_llm_progress_hooks(
            reasoning_text=text, reasoning_chars=chars,
            previous_reasoning_chars=previous, step=st.step,
            request_id=run.request_id, session_id=run.session_id, llm=st.current_llm)

    async def _attempt_llm_call(self: Agent, run: LoopState, st: StepState):
        """One call on the step's current LLM: its events go out as they come, all but the
        thinking_complete, which is kept back (``st.pending_thinking_complete``) until it is
        settled that the answer is no error."""
        st.pending_thinking_complete = None
        if st.reasoning_shown:
            # The step asks again: the page adds each delta to the step's thinking and would keep the failed call's.
            st.reasoning_shown = False
            yield {"type": "reasoning_reset", "step": st.step + 1}
        async with contextlib.aclosing(self._call_llm_with_streaming(
                llm=st.current_llm,
                messages=run.messages,
                tools_schema=run.tools_schema,
                cancellation_token=run.main_token,
                step=st.step,
                yield_pending_status_fn=run.pending_status_events,
                status_scope=run.status_worker,
                watch_reasoning=st.current_llm is not st.reasoning_loop_llm,
                on_reasoning_progress=(functools.partial(self._reasoning_progress, run, st)
                                       if self._hook_manager.wants_llm_progress()
                                       else None),
                response_format=st.wire_format,
                hand_down=self._profile_to_hand_down(run.llm_override),
                on_steps=functools.partial(self._take_model_steps, run, st),
                heartbeat_interval_seconds=self.system_config.status.llm_heartbeat_interval,
            )) as events:
            async for event in events:
                kind = event.get("type")
                if kind != "thinking_complete":
                    if kind == "reasoning_delta":
                        st.reasoning_shown = True
                    elif kind == "reasoning_reset":
                        st.reasoning_shown = False
                    yield event
                    continue
                # A copy: every reader of the run gets the event, and what one of them does to it must not reach the
                # message kept in the session.
                llm_out: Dict[str, Any] = {"assistant": copy.deepcopy(event["assistant"])}
                if "usage" in event:
                    llm_out["usage"] = event["usage"]
                for key in ("finish_reason", "reply_suggestion"):
                    if event.get(key):
                        llm_out[key] = event[key]
                st.llm_out = llm_out
                st.pending_thinking_complete = event

    async def _on_upstream_error(self: Agent, run: LoopState, st: StepState, error_info: Dict[str, Any]):
        """An error in the body of an answer: the same model once more, then the next fallback;
        with the chain used up, the error ends the run. Retried unless ``st.end`` is set."""
        error_msg = error_info.get("message", "Unknown LLM error")
        error_type = error_info.get("type", "unknown")
        logger.warning(f"LLM returned upstream error: {error_type} - {error_msg}")
        # Billed all the same: the usage of the failed call reaches the caller's sum, its content does not.
        pending_thinking_complete = st.pending_thinking_complete
        if pending_thinking_complete and pending_thinking_complete.get("usage"):
            yield _name_the_model({
                "type": "thinking_complete",
                "step": pending_thinking_complete.get("step"),
                "assistant": {},
                "usage": pending_thinking_complete["usage"],
            }, st.current_llm)

        if (not str(error_type).startswith("content_filter")
                and not error_info.get("retried")
                and not any(c is st.current_llm for c in st.body_error_retried)):
            # Mostly a hiccup of the gateway, not the request: going straight to the fallback would leave the run on
            # it. Not for a content filter (the same model refuses the same text again) and not for an error its
            # client marks "retried" (it went through a whole cycle with backoff).
            st.body_error_retried.append(st.current_llm)
            logger.warning(
                f"[{self.name}] Upstream error from LLM, "
                f"asking {getattr(st.current_llm, 'model', '?')} once more")
            await run.status_worker.progress(
                f"LLM error ({error_type}), retrying once",
                meta={"step": st.step + 1})
            return
        content_filter = str(error_type).startswith("content_filter")
        if content_filter and st.current_llm is run.active_llm and not st.escalated:
            # The base stays the run's base after a filter (below), and so the last candidate of _take_fallback:
            # when the fallbacks fail too, the step would ask it again for the answer it just refused.
            st.fallback_taken.add(len(st.fallback_profiles))
        # No block: an upstream error says the gateway stumbled, not that this LLM is gone. A content filter refused
        # one answer and the model is up: the next step asks the base again.
        if await self._move_on(run, st, failure=f"LLM error ({error_type})", error=error_msg,
                               swap_base=not content_filter):
            return
        yield {"type": "error", "message": error_msg, "error_type": error_type}
        st.end = StepEnd.RUN

    async def _on_reasoning_loop(self: Agent, run: LoopState, st: StepState, e: ReasoningLoopError) -> None:
        """The thinking of the call went in circles: the same model once more, unwatched."""
        # The same client, no fallback: nothing is wrong with the provider, the model or the request, the sampling
        # was unlucky. Only this client goes unwatched; a fallback taken afterwards is watched and may abort here
        # again, bounded by the chain, which shrinks with every switch.
        current_llm = st.current_llm
        st.reasoning_loop_llm = current_llm
        logger.warning(
            "[%s] Reasoning loop after %d characters of thinking "
            "(%s) — retrying the same model once: %s",
            self.name, e.characters, e.reason,
            getattr(current_llm, "model", "?"))
        await run.status_worker.progress(
            "Thinking went in circles, retrying once",
            meta={"step": st.step + 1, "reasoning_characters": e.characters})

        # The abort leaves the stream before the client's own post-response notification, and the message debugger
        # would keep a request without a response. Tokens are unknown (usage comes with the completed response), so
        # a cost report misses them. The client's private notifier: there is no public one, and an entry with
        # "error" is the shape it uses for its own failed attempts. A client that reports every ending already
        # wrote the row when the stream closed (abandon_report); a second one would count the call twice.
        pending = abandon_report.get()
        abandon_report.set(None)
        notify = (None if pending is not None and pending.get("reported")
                  else getattr(current_llm, "_notify_post_response", None))
        if notify is not None:
            await notify({
                # Without a PROVIDER the class name still says whose row it is.
                "provider": getattr(current_llm, "PROVIDER", None) or type(current_llm).__name__,
                "model": getattr(current_llm, "model", "?"),
                "url": "", "is_streaming": True,
                "duration_ms": (asyncio.get_event_loop().time()
                                - st.call_started) * 1000,
                "error": f"reasoning loop aborted: {e.reason}",
                "finish_reason": "reasoning_loop_aborted",
                "response_data": {"reasoning_loop": {
                    "characters": e.characters,
                    "reason": e.reason,
                }},
            })

    async def _fall_back_on_rate_limit(self: Agent, run: LoopState, st: StepState,
                                       e: LLMRateLimitError | LLMQuotaExhaustedError) -> bool:
        """A rate limit or an exhausted quota: the LLM is blocked, the step moves to the next
        fallback. False (logged) when none is left -- the error goes up."""
        is_quota_exhausted = isinstance(e, LLMQuotaExhaustedError)
        if not is_quota_exhausted and await self._retry_after_rate_limit(run, st, e):
            return True
        reason = "quota exhausted" if is_quota_exhausted else "rate limit hit"
        # Of the LLM, not of this agent: every agent walks around it until it runs out or the LLM answers someone.
        # A rate limit starts short and grows while the LLM keeps failing; a quota does not come back in a minute.
        pause = model_health.block(
            st.current_llm, max_pause=run.max_block_seconds,
            rate_limit=not is_quota_exhausted, retry_after=e.retry_after,
            asked_at=st.health_asked_at, reason=f"{reason}, seen by {self.name}")
        # No swap of the run's base: the next step asks the blocks again and returns to the base once it is free.
        if await self._move_on(run, st, failure=reason.capitalize(), error=e, swap_base=False,
                               addition=f", retry in {pause:.0f}s" if pause and pause >= 1 else "",
                               meta={"blocked_seconds": pause}):
            return True
        logger.error(f"[{self.name}] No fallback profiles available, {reason}")
        return False

    async def _retry_after_rate_limit(self: Agent, run: LoopState, st: StepState,
                                      e: LLMRateLimitError) -> bool:
        """A 429 on a model nobody has blocked yet: the next call waits the model entry's
        rate_limit_retry_seconds and asks the same client again, once per client and step. True
        when it will; False sends the step to the block and the fallback.

        An upstream 429 behind a gateway mostly clears within seconds, while the block lasts at least a
        minute and moves every agent's calls onto the fallback model.
        """
        seconds = float(getattr(st.current_llm, "rate_limit_retry_seconds", 0) or 0)
        if (seconds <= 0
                or getattr(e, "retried", False)            # the client waited and asked again itself
                or (e.retry_after or 0) > seconds          # the provider asks for longer
                or model_health.remaining(st.current_llm) > 0  # another request blocked it already
                or any(c is st.current_llm for c in st.rate_limit_retried)):
            return False
        st.rate_limit_retried.append(st.current_llm)
        st.rate_limit_wait = (seconds, e)
        model = getattr(st.current_llm, "model", "?")
        logger.warning(f"[{self.name}] {e.__class__.__name__}: {e}. Asking {model} again in {seconds:.0f}s")
        await run.status_worker.progress(
            f"Rate limit hit, retrying {model} in {seconds:.0f}s",
            meta={"step": st.step + 1, "retry_in_seconds": seconds})
        return True

    async def _fall_back_on_server_error(self: Agent, run: LoopState, st: StepState,
                                         e: LLMServerError) -> bool:
        """A 5xx: the step moves to the next fallback, no block. False (logged) when none is left."""
        # No block: a transient outage, the next step asks the primary again.
        self._note_round_failure(st)
        failure = f"Server error {e.status_code}" if e.status_code else "Failure without a status"
        if await self._move_on(run, st, failure=failure, error=e, swap_base=True):
            return True
        if self._round_met_an_outage(run, st) and await self._wait_out_outage(run, st, e):
            return True     # a coding CLI that cannot say why was last, a link before it found no route
        logger.error(f"[{self.name}] No fallback profiles available, server error unrecoverable")
        return False

    async def _fall_back_on_transport_error(self: Agent, run: LoopState, st: StepState,
                                            e: Exception) -> bool:
        """A transport error or a 4xx: the step moves to the next fallback, an endpoint-level 4xx
        blocks the LLM first. False (logged) when none is left, and when this machine ran out of
        file descriptors, which no profile can help with."""
        # A transport error blocks nothing, for the reason of a 5xx; it also arrives as a raw
        # httpx.TransportError, from clients that re-raise it untyped. A 4xx arrives as
        # httpx.HTTPStatusError and says this provider refuses this request, which a fallback may take:
        #   400/413/422      about the request (too long, a cap exceeded): another one may pass, no block.
        #   401/402/403/404  about the key, the credit or the model: every request here fails, so the LLM is
        #                    blocked for every agent instead of being asked again in each step.
        self._note_round_failure(st)
        status_code = getattr(getattr(e, "response", None), "status_code", None)
        endpoint_level = status_code in (401, 402, 403, 404)
        if status_code is None and _is_local_resource_exhaustion(e):
            # The next client cannot open a socket either: the chain would burn its fallbacks and hide the cause
            # behind a provider-shaped error.
            logger.error(
                f"[{self.name}] Out of file descriptors while calling "
                f"the LLM ({e}). This is a local resource limit, not a "
                f"provider failure — not switching profiles. Check the "
                f"process's open descriptors against LimitNOFILE."
            )
            return False
        if status_code is not None or not _never_reached(e):
            st.round_reached = True     # an answer of some kind, or a provider that got the request
        else:
            st.round_unreachable = True
            network_state.note_unreachable(_host_of(st.current_llm), run.request_id)
        kind = f"HTTP {status_code}" if status_code else "Connection error"
        if endpoint_level:
            model_health.block(
                st.current_llm, max_pause=run.max_block_seconds, rate_limit=False,
                asked_at=st.health_asked_at, reason=f"{kind}, seen by {self.name}")
        if await self._move_on(run, st, failure=kind, error=e, swap_base=True):
            return True
        if self._round_met_an_outage(run, st) and await self._wait_out_outage(run, st, e):
            return True
        logger.error(f"[{self.name}] No fallback profiles available, {kind} unrecoverable")
        return False

    async def _move_on(self: Agent, run: LoopState, st: StepState, *, failure: str, error: Any, swap_base: bool,
                       addition: str = "", meta: Optional[Dict[str, Any]] = None) -> bool:
        """The step goes on with the next fallback of its chain; False when none is left.

        *swap_base*: the fallback also becomes the run's base when it was the base that failed -- else every later
        step asks the dead one first, and its hooks size the context for a model that never answers.
        """
        taken = self._take_fallback(run, st)
        if not taken:
            return False
        profile, client = taken
        logger.warning(f"[{self.name}] {failure} from {getattr(st.current_llm, 'model', '?')}: {error}. "
                       f"Switching to fallback profile: {profile}")
        await run.status_worker.progress(
            f"{failure}, switching to {profile}{addition}",
            meta={"step": st.step + 1, "fallback": profile, **(meta or {})})
        self._switch_to_fallback(run, st, profile, client, swap_base=swap_base)
        return True

    @staticmethod
    def _note_round_failure(st: StepState) -> None:
        """A call of the round failed: the first such is when an outage would have begun."""
        if st.round_failed_at is None:
            st.round_failed_at = _now()

    @staticmethod
    def _round_met_an_outage(run: LoopState, st: StepState) -> bool:
        """No call of the round reached a provider, and one found no way to it -- or none could
        tell, and other runs of the process have just found the network gone."""
        if st.round_reached:
            return False
        return st.round_unreachable or network_state.network_down(exclude=run.request_id)

    def _start_round(self: Agent, run: LoopState, st: StepState) -> None:
        """A round of the chain begins (a step, or the next try after an outage wait): nothing was
        reached yet, and the base it starts from is kept to come back to."""
        st.round_reached = st.round_unreachable = False
        st.round_base = (run.active_llm, run.base_profile, run.display_profile_info)
        st.round_failed_at = None

    async def _wait_out_outage(self: Agent, run: LoopState, st: StepState, e: Exception) -> bool:
        """No LLM of the round could even be reached: the network, most likely, not every provider at once.
        The step waits (``st.network_wait``, taken at the top of the retry loop) and asks again from the
        base the round started on, where walking on would end the run. False once network_outage_seconds
        have passed since the outage began, failed calls included. Time in which other runs of the process
        found the network gone too does not count (up to LONGEST_OUTAGE_S): the budget is for providers
        that are down while the network is up."""
        now = _now()
        if run.outage_started is None:
            # the failed calls of the first round count too
            run.outage_started = run.outage_began = st.round_failed_at if st.round_failed_at is not None else now
        if (network_state.network_down(exclude=run.request_id)
                and now - run.outage_began < network_state.LONGEST_OUTAGE_S):
            run.outage_started = now    # while other runs find the network gone too, nothing counts
        left = run.max_outage_seconds - (now - run.outage_started)
        if left <= 0:
            return False
        # the exponent capped: a wait of hours would otherwise overflow the float
        seconds = min(OUTAGE_FIRST_WAIT_S * 2 ** min(run.outage_waits, 8), OUTAGE_MAX_WAIT_S, left)
        run.outage_waits += 1
        logger.warning(
            f"[{self.name}] No LLM of the chain could be reached ({e}); waiting {seconds:.0f}s for "
            f"the network ({now - run.outage_started:.0f} of {run.max_outage_seconds:.0f}s gone)")
        await run.status_worker.progress(
            f"No LLM reachable, waiting {seconds:.0f}s for the network",
            meta={"step": st.step + 1, "outage_wait_s": seconds})
        st.network_wait = seconds
        return True

    def _after_outage_wait(self: Agent, run: LoopState, st: StepState) -> None:
        """After an outage wait: the base the round started on, and the step's LLM and chain picked
        afresh, as at the start of a step -- a new round."""
        if st.round_base is not None:
            run.active_llm, run.base_profile, run.display_profile_info = st.round_base
        previous = st.current_llm
        self._apply_step_pick(run, st)
        if st.current_llm is not previous:
            model_health.drop_probe(previous, run.request_id)
        self._start_round(run, st)
