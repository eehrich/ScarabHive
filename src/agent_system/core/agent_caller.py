"""AgentCaller — code calls a sub-agent and gets text or a validated object back.

The one primitive for code-orchestrated workflows: Python owns the control flow, an agent is a leaf call
``task -> structured result``. Transport is the ``sub_agent_manager`` plugin's tool ``<instance>_manage_sub_agent``
(operations ``create`` / ``continue``), reached in-process via ``Agent.call_tool``.

A run that failed, was cancelled or stopped early is never an answer, for the text calls no less than for the JSON
ones: the manager puts how it ended into ``outcome`` (its ``status`` only says that the run is over).
"""
from __future__ import annotations

import asyncio
import html
import json
import logging
import re
import time
from collections import Counter
from itertools import groupby
from typing import Any, Awaitable, Callable, MutableMapping, NamedTuple, Optional, TypeVar

from pydantic import TypeAdapter, ValidationError

from agent_system.core.cancellation import CancellationToken
from agent_system.utils.json_utils import repair_json, strip_markdown_fences

logger = logging.getLogger(__name__)

T = TypeVar("T")

#: How a failed run's text begins ("Error: ..."), for a reader who has only the text.
_FAILED_AS_CONTENT = ("Error: ", "Cancelled: ")
_FAILURE_STATUSES = ("error", "limit_reached", "cancelled")
_HTML_TAG_RE = re.compile(r"</?(?:p|br|pre|code|li|ul|ol|h[1-6])\b")


class _NotRetried(RuntimeError):
    """A refusal the next try would meet again, or a run somebody stopped."""


class AgentCaller:
    """Per-run handle: call sub-agents through one SAM instance.

    Args:
        agent: the host ``Agent`` (needs ``call_tool``).
        sam_instance: plugin instance name, e.g. ``"coder_sam"``; the tool is
            ``f"{sam_instance}_manage_sub_agent"``.
        session_id / user_id / request_id: forwarded as ``_session_id`` etc.
        cancellation_token: checked before every attempt.
        retries: extra attempts after the first (agent error OR bad JSON);
            negative values are treated as 0.
        model_fallback: after all retries, try once more with the advanced
            (2nd) LLM profile — unless the call already used it.
        counters: shared mapping for call analytics (``total``, per agent
            type, ``transport_failures``, ``transport_failures:<agent type>``
            — follow-ups count under ``follow_up`` —, ``schema_retries``).
            Pass the run's own dict to keep the numbers with the run.
        progress: optional ``async (str) -> None`` for status lines.
    """

    def __init__(
        self,
        agent: Any,
        *,
        sam_instance: str,
        session_id: str | None = None,
        user_id: str | None = None,
        request_id: str | None = None,
        cancellation_token: CancellationToken | None = None,
        retries: int = 2,
        model_fallback: bool = False,
        counters: MutableMapping[str, int] | None = None,
        progress: Callable[[str], Awaitable[None]] | None = None,
    ) -> None:
        if agent is None:
            raise RuntimeError("AgentCaller requires an agent context")
        self.agent = agent
        self.tool_name = f"{sam_instance}_manage_sub_agent"
        self.session_id = session_id
        self.user_id = user_id
        self.request_id = request_id
        self.cancellation_token = cancellation_token
        self.retries = max(0, retries)
        self.model_fallback = model_fallback
        self.counters: MutableMapping[str, int] = (
            counters if counters is not None else Counter()
        )
        self._progress = progress
        #: instance_id of the most recent create that returned one (also when
        #: its text was empty). Convenience for SEQUENTIAL follow-ups only —
        #: under ``asyncio.gather`` it belongs to whichever create finished
        #: last, not to your call.
        self.last_instance_id: str | None = None

    async def call_text(
        self,
        agent_type: str,
        task: str,
        *,
        use_advanced_model: bool = False,
        tool_bindings: dict | None = None,
    ) -> str:
        """Spawn a sub-agent, one attempt, return its result text.

        ``tool_bindings`` (``{tool pattern: {parameter: value}}``) hold the sub-agent's tool calls to those values
        (servers/agent/components/tool_bindings.py); every follow-up of the instance passes the same again."""
        text, _ = await self._create(agent_type, task, use_advanced_model=use_advanced_model,
                                     tool_bindings=tool_bindings)
        return text

    async def _create(
        self, agent_type: str, task: str, *, use_advanced_model: bool, tool_bindings: dict | None = None,
    ) -> tuple[str, str | None]:
        """One ``create``: ``(text, instance_id)``. The id is returned, not only stored: of several calls at a time
        each has to send its schema feedback to its own instance.
        """
        params: dict[str, Any] = {
            "operation": "create",
            "agent_type": agent_type,
            "task": task,
            "blocking": True,  # non-blocking create returns no result text; fan-out is gather()
        }
        if use_advanced_model:
            params["use_advanced_model"] = True
        if tool_bindings:
            params["_tool_bindings"] = tool_bindings
        await self._note(f"▶ {agent_type}")
        t0 = time.monotonic()
        result = await self._invoke(params, label=agent_type)
        instance_id = result.get("instance_id") or None
        if instance_id:
            self.last_instance_id = instance_id
        self._reject_transport_failure(agent_type, result)
        text = self._result_text(result, agent_type)
        await self._note(f"✓ {agent_type} ({time.monotonic() - t0:.1f}s)")
        return text, instance_id

    async def follow_up_text(
        self,
        instance_id: str,
        message: str,
        *,
        use_advanced_model: bool = False,
        tool_bindings: dict | None = None,
    ) -> str:
        """Continue an existing sub-agent, one attempt, return its text.

        ``use_advanced_model`` holds for one request: a follow-up does not inherit it from the create call.
        """
        params: dict[str, Any] = {
            "operation": "continue",
            "instance_id": instance_id,
            "message": message,
        }
        if use_advanced_model:
            params["use_advanced_model"] = True
        if tool_bindings:
            params["_tool_bindings"] = tool_bindings
        result = await self._invoke(params, label=instance_id)
        self._reject_transport_failure("follow_up", result)
        return self._result_text(result, instance_id)

    async def call(
        self,
        agent_type: str,
        task: str,
        *,
        schema: type[T] | None = None,
        use_advanced_model: bool = False,
        tool_bindings: dict | None = None,
    ) -> Any:
        """Call a sub-agent and return its JSON result, with retries.

        Without ``schema``: a ``dict``. With ``schema`` (pydantic model,
        dataclass, TypedDict, ``list[X]`` …): the validated object; a
        validation failure is fed back once to the same instance before the
        attempt counts as failed.
        """
        adapter = None if schema is None else TypeAdapter(schema)
        self.counters[agent_type] = self.counters.get(agent_type, 0) + 1
        self.counters["total"] = self.counters.get("total", 0) + 1

        async def once(advanced: bool) -> Any:
            raw, instance_id = await self._create(
                agent_type, task, use_advanced_model=advanced, tool_bindings=tool_bindings)
            return await self._validated(raw, adapter, instance_id, advanced, tool_bindings)

        try:
            return await self._with_retries(f"Sub-agent {agent_type}", lambda: once(use_advanced_model))
        except _NotRetried:
            raise
        except Exception as failed:
            if not self.model_fallback or use_advanced_model:
                raise
            logger.warning(
                "All %d attempts for %s failed — trying advanced-model fallback",
                1 + self.retries, agent_type,
            )
            self.check_cancelled()
            try:
                return await once(True)
            except Exception as e:
                logger.error("Advanced-model fallback for %s also failed: %s", agent_type, e)
                raise failed from None

    async def follow_up(
        self,
        instance_id: str,
        message: str,
        *,
        schema: type[T] | None = None,
        use_advanced_model: bool = False,
        tool_bindings: dict | None = None,
    ) -> Any:
        """Continue a sub-agent and return its JSON result, with retries."""
        adapter = None if schema is None else TypeAdapter(schema)

        async def once() -> Any:
            raw = await self.follow_up_text(
                instance_id, message, use_advanced_model=use_advanced_model, tool_bindings=tool_bindings)
            return await self._validated(raw, adapter, instance_id, use_advanced_model, tool_bindings)

        return await self._with_retries(f"Follow-up {instance_id}", once)

    def check_cancelled(self) -> None:
        """Raise ``asyncio.CancelledError`` if the run was cancelled."""
        if self.cancellation_token and self.cancellation_token.is_cancelled:
            raise asyncio.CancelledError("Run cancelled (user abort)")

    async def _with_retries(self, what: str, once: Callable[[], Awaitable[Any]]) -> Any:
        """The first result of *once* in ``1 + retries`` attempts, else its last error."""
        attempts = 1 + self.retries
        for attempt in range(1, attempts + 1):
            self.check_cancelled()
            try:
                return await once()
            except _NotRetried:
                self.check_cancelled()  # stopped together with this run: the caller ends as cancelled
                raise
            except Exception as e:
                if attempt == attempts:
                    logger.error("%s failed after %d attempts: %s", what, attempts, e)
                    raise
                logger.warning("%s failed (attempt %d/%d): %s — retrying", what, attempt, attempts, e)

    async def _validated(
        self, raw: str, adapter: Optional[TypeAdapter], instance_id: str | None,
        use_advanced_model: bool, tool_bindings: dict | None,
    ) -> Any:
        """The object *raw* carries; one that does not fit goes back to its instance once, with the errors."""
        if adapter is None:
            return parse_json_object(raw)
        try:
            return adapter.validate_python(parse_json_value(raw))
        except ValidationError as misfit:
            if not instance_id:
                raise
            errors = _error_lines(misfit)
            self.counters["schema_retries"] = self.counters.get("schema_retries", 0) + 1
            logger.warning(
                "Result of %s does not match %s — feeding the errors back once: %s",
                instance_id, misfit.title, "; ".join(errors),
            )
            raw = await self.follow_up_text(
                instance_id, _schema_feedback(errors), use_advanced_model=use_advanced_model,
                tool_bindings=tool_bindings,
            )
            return adapter.validate_python(parse_json_value(raw))

    async def _invoke(self, params: dict[str, Any], *, label: str) -> dict[str, Any]:
        params.update({
            "_session_id": self.session_id,
            "_user_id": self.user_id,
            "_request_id": self.request_id,
            "_agent": self.agent,
            # A run that waits for an agent stops for a message to its caller, which is then free to read it.
            # Code reads no messages: every run it starts would stop before its first step.
            "_pauses": False,
        })
        result = await self.agent.call_tool(self.tool_name, params)
        if not isinstance(result, dict):
            raise RuntimeError(f"{self.tool_name} returned {type(result).__name__}, expected dict")
        status = result.get("status", "")
        if status in _FAILURE_STATUSES:
            refused = status != "error" or bool(result.get("error_type"))  # an error without a type: it broke
            raise (_NotRetried if refused else RuntimeError)(result.get("error") or f"Sub-agent {label}: {status}")
        return result

    @staticmethod
    def _result_text(result: dict[str, Any], label: str) -> str:
        text = result.get("result", "")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError(f"Sub-agent {label} returned an empty result")
        return text

    def _reject_transport_failure(self, label: str, result: dict[str, Any]) -> None:
        """Refuse the text of a run that did not complete: it is the reason, and a text caller would store it as
        the answer. Counted before the raise: the counter tells a clean run from one that survived many failures."""
        text = str(result.get("result") or "")
        outcome = result.get("outcome") or ("error" if text.startswith(_FAILED_AS_CONTENT) else "completed")
        if outcome == "completed":
            return
        self.counters["transport_failures"] = self.counters.get("transport_failures", 0) + 1
        key = f"transport_failures:{label}"
        self.counters[key] = self.counters.get(key, 0) + 1
        logger.warning(
            "Sub-agent %s did NOT answer (transport/lifecycle, not a format "
            "problem): %r. Run total: %d.",
            label, text[:120], self.counters["transport_failures"],
        )
        raise (RuntimeError if outcome == "error" else _NotRetried)(
            f"Sub-agent {label} did not answer: {text[:200].strip()}")

    async def _note(self, line: str) -> None:
        if self._progress is not None:
            await self._progress(line)


#: Where an object or a list of objects opens -- not a `{x}` or `[2]` of the prose around it: a brace before a
#: quote, a bare key, a comment or its end. A list of strings counts at the beginning of a line.
_JSON_OPENS = re.compile(r"""(?:\[\s*){0,8}\{\s*(?:["'“”}/#]|\w+\s*:)|^(?:\[\s*){1,8}["']""", re.MULTILINE)
#: A raw line break inside a string is taken as it stands.
_DECODER = json.JSONDecoder(strict=False)
_WORD = re.compile(r"[^\W\d_]{2}")
#: ``Scene 2:``, ``### Scene 2``, ``2.``
_NUMBERED = re.compile(r"\W*(?:[^\W\d]+\W+)?(\d+)")
_ID_KEY = re.compile(r"(?:^|_)(?:id|nr|number|index)$|Id$")


def parse_json_value(text: str) -> Any:
    """The JSON object or array in a sub-agent's text; several of them on their own are a list.

    Raises ``ValueError`` when there is none, and for a text that is the sub-agent's failure.
    """
    values = _json_values(text)
    return values[0] if len(values) == 1 else values


def parse_json_object(text: str) -> dict[str, Any]:
    """The one JSON object a sub-agent was asked for: of several the last, of an array its first."""
    values = _json_values(text)
    return _last([value for value in values if isinstance(value, dict)]) or _as_object(values[-1])


def _json_values(text: str) -> list[Any]:
    """The objects and lists that stand in *text*, in their order; ``ValueError`` when there is none."""
    # A failure is no answer, also where the provider's error body in it would parse.
    if text.startswith(_FAILED_AS_CONTENT):
        raise ValueError(f"Sub-agent did not answer: {text[:200].strip()}")
    text = strip_markdown_fences(text)
    try:
        whole = _DECODER.decode(text)
    except (ValueError, RecursionError):
        whole = None
    if isinstance(whole, (dict, list)):
        return [whole]
    values = _values_in(text)
    if not values and ("&quot;" in text or _HTML_TAG_RE.search(text)):
        # JSON written as HTML. A repair of it as it stands loses fields without an error.
        plain = html.unescape(re.sub(r"<[^>]+>", " ", text))
        values = _values_in(plain)
        if values:
            logger.warning("JSON arrived HTML-encoded — unescaped and parsed.")
        elif not _JSON_OPENS.search(text):
            text = plain
    values = values or _values_in(text, repair=True) or _repaired(text)
    if values:
        return values

    head = text[:300].replace("\n", "\\n")
    tail = text[-150:].replace("\n", "\\n") if len(text) > 450 else ""
    logger.warning(
        "JSON parse failed after all strategies (len=%d): head=%r%s",
        len(text), head, f" | tail={tail!r}" if tail else "",
    )
    raise ValueError(f"Could not parse JSON from sub-agent output ({len(text)} chars)")


class _Found(NamedTuple):
    """A value of a text."""

    value: Any
    before: str  # the text between the value before it and this one
    in_sentence: bool  # words stand before it on its line, or before the first of the values it directly follows


def _values_in(text: str, *, repair: bool = False) -> list[Any]:
    """The values that open in *text*, each read to its own end, as far as they are the answer.

    One that does not decode has no end to go on from: with *repair* it is repaired together with the rest of the
    text, without it there is no result at all.
    """
    found: list[_Found] = []
    end, in_sentence = 0, False
    while opened := _JSON_OPENS.search(text, end):
        before = text[end:opened.start()]
        if not found or _WORD.search(before):
            in_sentence = bool(_WORD.search(before.rpartition("\n")[2]))
        try:
            value, end = _DECODER.raw_decode(text, opened.start())
        except (ValueError, RecursionError) as problem:
            if not repair:
                return []
            found += [_Found(value, "" if at else before, in_sentence)
                      for at, value in enumerate(_repaired(text[opened.start():], str(problem)))]
            break
        found.append(_Found(value, before, in_sentence))
    return _the_answer([one for one in found if one.value] or found[:1])


def _the_answer(found: list[_Found]) -> list[Any]:
    """The values that count. Items all do: numbered ones, and any that no word stands between. Otherwise a value on
    a line of its own counts before one mentioned in a sentence, and of two objects with the same fields the later
    (a draft, then the answer)."""
    numbers = [_number_before(one) for one in found]
    if None not in numbers and len(set(numbers)) == len(found):
        return [one.value for one in found]
    own_line = [one for one in found if not one.in_sentence]
    counting = [one for one in found if not one.in_sentence or any(_empties(own.value, one.value) for own in own_line)]
    values = [value for value, _ in groupby(one.value for one in counting or found)]
    if (len(values) == 2 and all(isinstance(value, dict) for value in values) and values[0].keys() == values[1].keys()
            and any(_WORD.search(one.before) for one in found[1:])
            and not any(_ID_KEY.search(key) and values[0][key] != values[1][key] for key in values[0])):
        values = [_last(values)]
    if len(values) < len(found):
        logger.warning("Sub-agent gave %d JSON values, %d counted: the others are a draft, an example or said twice",
                       len(found), len(values))
    return values


def _number_before(one: _Found) -> str | None:
    """The number a value is given on the line before it, or on its own."""
    lines = [line for line in one.before.splitlines() if re.search(r"\w", line) and not line.startswith("```")]
    number = _NUMBERED.match(lines[-1]) if lines else None
    return number[1] if number else None


def _last(objects: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The last of *objects*, or the one before it that it only empties: ``{"issues": []}`` after the issues shows
    what an answer without any would be."""
    return next((one for one in reversed(objects[:-1]) if _empties(objects[-1], one)), objects[-1]) if objects else None


def _empties(later: Any, earlier: Any) -> bool:
    """Whether no list in *later* has an item, but one of *earlier* does, in a field that *later* leaves empty."""
    return (isinstance(later, dict) and isinstance(earlier, dict) and not _has_items(later)
            and any(_has_items(earlier.get(key)) for key, value in later.items() if not value or isinstance(value, dict)))


def _has_items(value: Any) -> bool:
    if isinstance(value, dict):
        return any(map(_has_items, value.values()))
    return isinstance(value, list) and bool(value)


def _repaired(text: str, problem: str = "no JSON value opens in it") -> list[Any]:
    """What json-repair reads out of *text*, said in the log: a cut-off value lacks its end after it. It returns one
    value, or a list of several; what it made of prose has no object in it and is left out."""
    repaired = repair_json(text)
    several = isinstance(repaired, list) and (
        text.startswith("{") or any(isinstance(value, list) for value in repaired[:1]))
    values = [value for value in (repaired if several else [repaired])
              if isinstance(value, dict) and value
              or isinstance(value, list) and any(isinstance(item, dict) for item in value)]
    if values:
        logger.warning("JSON of a sub-agent is damaged (%s) — repaired", problem)
    return values


def _as_object(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    if isinstance(value, list):
        first = next((v for v in value if isinstance(v, dict)), None)
        if first is not None:
            logger.warning(
                "Sub-agent returned a JSON array of %d — taking the first object", len(value),
            )
            return first
    raise ValueError(f"Expected a JSON object, got {type(value).__name__}")


def _error_lines(err: ValidationError, limit: int = 8) -> list[str]:
    return [f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in err.errors()[:limit]]


def _schema_feedback(errors: list[str]) -> str:
    return (
        "Your answer does not match the expected JSON format:\n"
        + "\n".join(f"- {line}" for line in errors)
        + "\n\nReturn ONLY the corrected, COMPLETE JSON answer — same "
        "structure, no explanation, no Markdown fences."
    )
