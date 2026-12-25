"""What coding_cli answers about a run: how it ended, what it spent, why there is none."""
from __future__ import annotations

import errno
import re
import socket
from typing import Any, Optional

from agent_system.llm.pricing import normalize_usage

#: Beside a call no run answered. Never the size of the agent's context: a run is a conversation of its own, its
#: counts the sum of its model calls.
NO_USAGE = {"cost": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "reflects_context": False}

#: coding_cli's codes (plugins/coding_cli/constants.py): a run that cannot be resumed, though a fresh one may start;
#: and no room for a run -- with ``memory_mb`` beside it the machine is short of memory, else the instance is full.
_RESUME_REFUSED, _BUSY = "resume_refused", "busy"

#: The end of the result of a Claude Code run that did not reach its API: "... check your internet or DNS (ENOTFOUND)".
_NODE_ERROR_CODE = re.compile(r"\((E[A-Z_]+)\)\s*$")
_FAILED_LOOKUPS = frozenset({"ENOTFOUND", "EAI_AGAIN"})


def is_error(answer: Any) -> bool:
    """No run, or none this answer says anything of."""
    return isinstance(answer, dict) and answer.get("status") == "error"


def is_done(answer: Any) -> bool:
    return isinstance(answer, dict) and not is_error(answer) and answer.get("state") == "done"


def refused_to_resume(answer: Any) -> bool:
    return is_error(answer) and answer.get("code") == _RESUME_REFUSED


def short_of_memory(answer: Any) -> bool:
    return is_error(answer) and answer.get("code") == _BUSY and answer.get("memory_mb") is not None


def words(value: Any) -> Any:
    """The CLI's own words, which coding_cli hands over as ``{"untrusted": true, "content": ...}``."""
    return value.get("content") if isinstance(value, dict) and value.get("untrusted") else value


def usage_of(answer: Any) -> dict[str, Any]:
    """The run's tokens as the usage store reads them, at no cost: the subscription pays.

    Both CLIs count the cache beside their input, agy under a name of its own. agy's output holds its thinking.
    """
    raw = answer.get("usage") if isinstance(answer, dict) else None
    if not isinstance(raw, dict) or not raw:
        return dict(NO_USAGE)
    call = normalize_usage(raw)
    reads = int(raw.get("cache_read_tokens") or 0)
    prompt = call.prompt_tokens + reads
    return {**NO_USAGE, "prompt_tokens": prompt, "completion_tokens": call.completion_tokens,
            "total_tokens": prompt + call.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": call.cached_tokens + reads,
                                      "cache_write_tokens": call.cache_write_tokens}}


def summed(*usages: dict[str, Any]) -> dict[str, Any]:
    """The usage of several runs as that of the one call they answered."""
    if len(usages) == 1:
        return usages[0]
    details = [usage.get("prompt_tokens_details") or {} for usage in usages]
    return {**NO_USAGE,
            **{name: sum(usage[name] for usage in usages) for name in ("prompt_tokens", "completion_tokens", "total_tokens")},
            "prompt_tokens_details": {name: sum(detail.get(name, 0) for detail in details)
                                      for name in ("cached_tokens", "cache_write_tokens")}}


def reached_its_model(answer: Any) -> bool:
    """Whether the model worked for this run. A run that was killed counts no tokens, but its stream shows it."""
    return usage_of(answer)["total_tokens"] > 0 or (isinstance(answer, dict) and answer.get("model_answered") is True)


def went_on(answer: Any) -> bool:
    """Whether a resumed conversation is another than before, or what failed the run. As it was only without a run, or
    when no network, login or room in the subscription's window was there before the model answered: any other failure
    may be the conversation's own, and would come again with every resume."""
    if is_error(answer):
        return False
    held_up = isinstance(answer, dict) and (
        transport_cause(answer) is not None or lost_its_login(answer) or isinstance(answer.get("limit"), dict))
    return not held_up or reached_its_model(answer)


def worth_resuming(answer: Any) -> bool:
    """Whether the conversation of a stopped run can go on. Before the model's first answer it may lack the task, and
    the parts of the task it left unread are kept for hours only."""
    return (isinstance(answer, dict) and bool(answer.get("run_id")) and not is_error(answer)
            and answer.get("state") != "failed" and answer.get("model_answered") is True
            and not answer.get("unread_parts"))


def refused_steps(answer: Any) -> list[str]:
    """The steps that were refused in a run that ended without an answer."""
    text = words(answer.get("result")) if is_done(answer) else "no end"
    if (isinstance(text, str) and text.strip()) or not answer.get("run_id"):
        return []
    denials = words(answer.get("denials"))
    return [str(step) for step in denials if step] if isinstance(denials, list) else []


def unread_parts(answer: Any) -> list[int]:
    """The parts of an outsourced task that a run which answered has not read."""
    if (not isinstance(answer, dict) or answer.get("state") != "failed" or answer.get("failed_unread") is not True
            or not answer.get("run_id") or not isinstance(answer.get("unread_parts"), list)):
        return []
    return [part for part in answer["unread_parts"] if isinstance(part, int) and not isinstance(part, bool)]


def lost_its_login(answer: Any) -> bool:
    """agy ended before its first turn on "authentication failed or timed out"."""
    return (isinstance(answer, dict) and answer.get("state") == "failed" and not answer.get("turns")
            and "authentication" in str(words(answer.get("result")) or ""))


def transport_cause(answer: dict[str, Any]) -> Optional[OSError]:
    """Why a run did not reach its API, as Python names it, or None. The chain tells an outage by it: a refused
    connection is none, for the host answered."""
    if answer.get("api_error") != "connection_failed":
        return None
    found = _NODE_ERROR_CODE.search(str(words(answer.get("result")) or ""))
    code = found.group(1) if found else ""
    if code in _FAILED_LOOKUPS:
        return socket.gaierror(code)
    number = getattr(errno, code, None) if code else None
    return OSError(number, code) if number is not None else OSError(code or "connection_failed")
