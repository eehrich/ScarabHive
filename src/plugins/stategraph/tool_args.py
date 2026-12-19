"""Reading a tool call's arguments: a required one, an object, a flag, a number, and the slash command's line."""

from __future__ import annotations

import json
import math
import shlex
from typing import Any, Optional

from .service_common import ServiceError


def _need(params: dict[str, Any], key: str) -> str:
    value = params.get(key)
    if not value:
        raise ServiceError(422, f"{key} is required")
    return str(value)


def _request(text: str, types: Any = lambda machine_id: {}) -> tuple[str, dict[str, Any]]:
    """``<machine id> [params]`` (the slash command's line): params as a JSON object or as ``key=value`` words
    (shell-quoted; ``types(machine_id)`` -- {param: declared type} -- says which values read as JSON)."""
    machine_id, _, rest = text.strip().partition(" ")
    rest = rest.strip()
    if not machine_id:
        raise ServiceError(422, "name the machine: <machine id> [{json params} | key=value ...]")
    if not rest:
        return machine_id, {}
    if rest.startswith("{"):
        try:
            given = json.loads(rest)
        except ValueError as exc:
            raise ServiceError(422, f"the params after the machine id are no JSON object: {exc}") from None
        if not isinstance(given, dict):
            raise ServiceError(422, "the params after the machine id must be a JSON object")
        return machine_id, given
    lexer = shlex.shlex(rest, posix=True)
    lexer.whitespace_split, lexer.escape = True, ""  # quotes group words; a backslash stays (C:\data\x.txt)
    try:
        words = list(lexer)
    except ValueError as exc:
        raise ServiceError(422, f"params: {exc} (quote a value with spaces: key='two words')") from None
    declared = types(machine_id)
    given = {}
    for word in words:
        key, sep, value = word.partition("=")
        if not sep or not key:
            raise ServiceError(422, f"params: key=value words or a JSON object, not {word!r}")
        given[key] = _word_value(value, declared.get(key))
    return machine_id, given


def _word_value(value: str, declared: Optional[str]) -> Any:
    """A key=value word is text; a param declared as another type reads it as JSON (n=3, flag=true, ids=[1,2])."""
    if declared in (None, "string", "any"):
        return value
    try:
        return json.loads(value)
    except ValueError:
        return value  # the run's param check says what is wrong


def _object(params: dict[str, Any], key: str) -> Optional[dict[str, Any]]:
    """An object argument; a model often sends it as a JSON string, which is taken when it holds an object."""
    value = params.get(key)
    if value is None or value == "":
        return None
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            raise ServiceError(422, f"{key} must be an object, not a string (JSON that does not parse)") from None
    if not isinstance(value, dict):
        raise ServiceError(422, f"{key} must be an object, not {type(value).__name__}")
    return value


def _flag(params: dict[str, Any], key: str) -> bool:
    value = params.get(key)
    if value is None:
        return False
    if not isinstance(value, bool):
        raise ServiceError(422, f"{key} must be true or false, not {value!r}")
    return value


def _number(params: dict[str, Any], key: str, default: float, low: float, high: float) -> float:
    value = params.get(key)
    if value is None or value == "":
        return float(default)
    try:
        number = float(value) if not isinstance(value, bool) else math.nan
    except (TypeError, ValueError):
        number = math.nan
    if not low <= number <= high:  # NaN fails it too
        raise ServiceError(422, f"{key} must be a number from {low:g} to {high:g}, not {value!r}")
    return number
