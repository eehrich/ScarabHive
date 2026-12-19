"""The kinds that run the machine's own code or reach outside: call, emit, callback."""

from __future__ import annotations

import asyncio
import contextvars
import datetime
import functools
import inspect
from typing import TYPE_CHECKING, Any, Optional

from pydantic import Field, field_validator

from plugins.stategraph.model.spec import check_name

from .base import ActivityKind, KindSpec, register
from .support import (
    _CALL_POOL,
    _end_request,
    _in_thread,
    _own_request,
    check_callable_ref,
    resolve_callable,
)

if TYPE_CHECKING:
    from plugins.stategraph.engine.activity import ActivityRun


# ------------------------------------------------------------------------- call

class CallSpec(KindSpec):
    call: str = Field(description="a companion function name, or package.module:function")
    args: dict[str, Any] = Field(default_factory=dict, description="keyword arguments (templates)")

    @field_validator("call")
    @classmethod
    def _call(cls, value: str) -> str:
        return check_callable_ref(value, "call")


@register
class CallKind(ActivityKind):
    key = "call"
    spends = True
    spec_model = CallSpec
    template_fields = ("args",)
    title = "Python"
    icon = "terminal"
    summary = ("Call a Python function (sync or async) with rendered keyword arguments; a first parameter "
               "named sg receives the read-only scope and sg.tool() for journaled tool calls; out = its "
               "return value")

    async def run(self, spec: CallSpec, act: "ActivityRun") -> Any:
        """A sync function runs in a worker thread of ``_CALL_POOL``, so the loop -- terminate, timeouts, the lease
        heartbeat -- goes on meanwhile. A thread cannot be stopped: on a timeout or terminate the activity ends at
        once and the thread's late result is dropped, while the thread keeps its worker until it returns. Its
        ``sg`` works there except ``sg.tool()``, which a sync function can only return (it is awaited on the
        loop), not run."""
        from plugins.stategraph.engine.backend_calls import CALL_SPEND, _Spend

        fn = resolve_callable(spec.call, act, "call")
        args = act.render(spec.args, "args")
        params = list(inspect.signature(fn).parameters)
        sg = act.sg_api() if params[:1] == ["sg"] else None
        head = () if sg is None else (sg,)
        # What the LLM calls under it cost (CALL_SPEND): into the activity's meta like an agent's, so the run's
        # spend -- and a resume, which replays the row -- counts it once.
        requested = _own_request(act)  # its LLM calls under a request id of its own (the message debugger)
        meter = _Spend(None)
        metering = CALL_SPEND.set(meter)
        try:
            if inspect.iscoroutinefunction(fn):
                result = fn(*head, **args)
            else:  # the context vars go along (the run's request id and user), as with asyncio.to_thread
                run = functools.partial(contextvars.copy_context().run, _in_thread, fn, *head, **args)
                result = await asyncio.get_running_loop().run_in_executor(_CALL_POOL, run)
                if sg is not None:
                    sg._unreturned(result)
            return await result if inspect.isawaitable(result) else result
        finally:
            _end_request(act, requested)
            CALL_SPEND.reset(metering)
            if meter.tokens["prompt"] or meter.tokens["completion"] or meter.cost or meter.unpriced:
                meter.into(act.meta)  # a failed or stopped call cost too
            if sg is not None:
                sg._close()


# ------------------------------------------------------------------------- emit

class EmitSpec(KindSpec):
    emit: Any = Field(description="what the run tells about itself (template): a status line for its caller, a "
                                  "message in its session")


@register
class EmitKind(ActivityKind):
    key = "emit"
    spec_model = EmitSpec
    template_fields = ("emit",)
    title = "Emit"
    icon = "message-square"
    summary = ("Tell how far the run is: a status line its caller sees (a machine agent's caller, the chat) and a "
               "message in the run's session; out = the text. Journaled: a replay does not tell it again")

    def label(self, spec: EmitSpec) -> str:
        return str(spec.emit)[:80]

    async def run(self, spec: EmitSpec, act: "ActivityRun") -> Any:
        from plugins.stategraph.engine.backend import tell

        text = act.text(act.render(spec.emit, "emit"))
        await tell(act, text)
        return text


# --------------------------------------------------------------------- callback

#: How long a callback URL holds at most, and by default.
CALLBACK_MAX = 30 * 24 * 3600.0
CALLBACK_DEFAULT = "168h"


class CallbackSpec(KindSpec):
    callback: str = Field(description="the event its URL sends -- one this machine declares (a literal)")
    frame: Optional[str] = Field(None, description="the frame the event goes to (template); default: the one that "
                                                   "takes it")
    expires: Any = Field(CALLBACK_DEFAULT, description="how long the URL holds (a duration, at most 720h)")

    @field_validator("callback")
    @classmethod
    def _event(cls, value: str) -> str:
        return check_name(value, "callback event")

    @field_validator("expires")
    @classmethod
    def _expires(cls, value: Any) -> Any:
        from plugins.stategraph.model.spec import parse_duration

        seconds = parse_duration(value)
        if seconds is None or not 0 < seconds <= CALLBACK_MAX:
            raise ValueError(f"expires: a duration of at most {CALLBACK_MAX / 3600:g}h")
        return value


@register
class CallbackKind(ActivityKind):
    key = "callback"
    spec_model = CallbackSpec
    template_fields = ("frame",)
    title = "Callback URL"
    icon = "link"
    summary = ("A URL that sends one event to this run, once, until it expires -- for a system outside (a mail, a "
               "webhook) to answer a wait; out = {url, event, expires}. POST to it sends the event (a JSON body "
               "{data} its data), GET shows what it would send")

    def label(self, spec: CallbackSpec) -> str:
        return f"URL for {spec.callback}"

    async def run(self, spec: CallbackSpec, act: "ActivityRun") -> Any:
        import hashlib
        import secrets
        import time

        from plugins.stategraph.model.spec import parse_duration

        frame = act.render(spec.frame, "frame") if spec.frame else None
        token = secrets.token_urlsafe(32)
        now = time.time()
        expires = now + float(parse_duration(spec.expires) or 0)
        act.run.store.add_callback(hashlib.sha256(token.encode()).hexdigest(), act.run_id, spec.callback,
                                   str(frame) if frame else None, expires, now=now)
        stamp = datetime.datetime.fromtimestamp(expires, datetime.timezone.utc).isoformat(timespec="seconds")
        # the token in the query: the path stays one that network.remote_paths (exact paths) can list
        return {"url": f"{act.run.callback_base}?token={token}", "event": spec.callback, "expires": stamp}
