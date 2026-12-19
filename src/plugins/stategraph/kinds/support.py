"""What the kinds share: a kind value chosen by a parameter, companion function references, the pool sync
calls run in, and an activity's own request id."""

from __future__ import annotations

import concurrent.futures
import importlib
import re
from typing import TYPE_CHECKING, Any, Optional

from .base import ActivityError

if TYPE_CHECKING:
    from plugins.stategraph.engine.activity import ActivityRun

_PARAM_REF = re.compile(r"^\{\{\s*params\.([a-z][a-z0-9_]*)\s*\}\}$")


def param_ref(value: Any) -> Optional[str]:
    """``{{ params.x }}`` -> ``x`` (a kind value chosen by a parameter; the validator checks its enum)."""
    match = _PARAM_REF.match(value.strip()) if isinstance(value, str) else None
    return match.group(1) if match else None


def _own_request(act: "ActivityRun") -> tuple[str, Any]:
    """A request id of the activity's own (``<run>_NNN``, in ``meta.request_id``) for what it runs here: the LLM
    calls it makes report under it (the message debugger finds them by it; the run id stays its prefix). A finally
    or close activity's request is protected like an agent's: a terminate does not cut it."""
    from agent_system.tools.status import current_request_id
    from plugins.stategraph.engine.backend_calls import _protect

    request_id = act.request_id()
    act.meta["request_id"] = request_id
    _protect(act, request_id)
    return request_id, current_request_id.set(request_id)


def _end_request(act: "ActivityRun", requested: tuple[str, Any]) -> None:
    from agent_system.tools.status import current_request_id
    from plugins.stategraph.engine.backend_calls import _unprotect

    current_request_id.reset(requested[1])
    _unprotect(act, requested[0])


def _in_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """``fn`` in a worker thread. A StopIteration it raises never reaches the awaiting future -- asyncio cannot set
    it there, and the run would wait forever -- so it leaves as a coroutine turns it: a RuntimeError."""
    try:
        return fn(*args, **kwargs)
    except StopIteration as exc:
        raise RuntimeError(f"{getattr(fn, '__name__', 'the function')} raised StopIteration") from exc


#: Sync call functions run here, not in the loop's default executor, which the app shares (auth and others): a
#: hung call keeps one of these workers, never one of the app's.
# ponytail: one pool of 8 for every run of the process -- 8 hung calls make every further sync call wait (its
# timeout counts the wait); a pool per run, or a bigger one, if runs starve each other.
_CALL_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="stategraph-call")


_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MODULE_REF = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")


def check_callable_ref(value: str, what: str) -> str:
    """A companion function name (``build_task``) or ``package.module:function``."""
    if not (_IDENT.match(value) or _MODULE_REF.match(value)):
        raise ValueError(f"{what} must name a companion function (build_task) or package.module:function")
    return value


def resolve_callable(ref: str, act: "ActivityRun", where: str) -> Any:
    if ":" not in ref:
        try:
            return act.namespace.function(ref, f"{act.path}.do.{where}")
        except Exception as exc:
            raise ActivityError("config", str(exc)) from exc
    module_name, _, attr = ref.partition(":")
    try:
        fn = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ActivityError("config", f"cannot import {ref}: {exc}") from exc
    if not callable(fn):
        raise ActivityError("config", f"{ref} is not callable")
    return fn
