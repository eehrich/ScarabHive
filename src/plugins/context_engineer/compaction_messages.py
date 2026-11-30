"""Pure message predicates, placeholder detection, turn boundaries, shape diffing, and token estimation."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from agent_system.llm.message_roles import is_input, opens_a_turn
from agent_system.llm.token_utils import estimate_token_count

from .compaction_config import (
    ARCHIVED_REF_TYPE,
    PRUNE_NOTICE_TYPE,
    RETRIEVAL_MARKER,
    TOOL_RESULT_REF_TYPE,
)

#: Placeholder types whose body already lives in a store. Dropping one costs
#: its address only — the content stays reachable through the retrieval tools.
_PLACEHOLDER_TYPES = (ARCHIVED_REF_TYPE, TOOL_RESULT_REF_TYPE, PRUNE_NOTICE_TYPE)

#: The role each placeholder is WRITTEN on. The agent can see these JSON blobs
#: in its own context and reproduce one in an answer; on shape alone such an
#: echo counts as a placeholder, gets ranked as free to drop AND excluded from
#: archiving — deleted with no copy anywhere. The role is what separates the
#: real thing from a quotation of it.
#:
#: ``archived_ref`` is absent on purpose: Layer 2 preserves the ORIGINAL role of
#: whatever it archived, so every role is legitimate there and nothing can tell
#: an echo apart. That residue is accepted — an echoed archive pointer is an
#: address whose target is still in the archive, so the loss is the quotation.
_PLACEHOLDER_ROLES = {
    TOOL_RESULT_REF_TYPE: ("tool",),
    PRUNE_NOTICE_TYPE: ("system",),
}


def _is_retrieval_result(message: dict[str, Any]) -> bool:
    """Whether a TOOL message is an answer from the context-retrieval tools.

    Their output is content the agent just pulled OUT of storage; putting it
    straight back is a loop with no exit (see the call site).

    The role check is load-bearing, not decoration: this predicate now also
    decides what is exempt from archiving, and a user who pastes a retrieval
    answer back into the chat to ask about it writes a REAL message that merely
    looks like one. Without the check that message would be deleted and never
    stored.
    """
    if message.get("role") != "tool":
        return False
    content = message.get("content")
    if not isinstance(content, str) or RETRIEVAL_MARKER not in content:
        return False
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return False
    return isinstance(data, dict) and data.get(RETRIEVAL_MARKER) is True


def _message_shape(msg: Any) -> tuple:
    """The objects a pass replaces when it rewrites a message.

    References, compared by identity: the passes swap a message dict, reassign
    its content, or replace/delete items of its content and media lists — all
    visible here without serializing anything, which matters because compact()
    runs on every LLM call. Holding the references also keeps a freed object's
    id from being reused by its replacement.
    """
    if not isinstance(msg, dict):
        return (msg, None, None, None, None)
    content = msg.get("content")
    media = msg.get("multimodal_content")
    return (msg, content, tuple(content) if isinstance(content, list) else None,
            media, tuple(media) if isinstance(media, list) else None)


def _first_changed_index(before: list[tuple], messages: list[dict[str, Any]]) -> int | None:
    """Position of the first message that differs from its shape in ``before``."""
    for i, (old, msg) in enumerate(zip(before, messages)):
        new = _message_shape(msg)
        if old[0] is not new[0] or old[1] is not new[1] or old[3] is not new[3]:
            return i
        for old_items, new_items in ((old[2], new[2]), (old[4], new[4])):
            if (old_items is None) != (new_items is None):
                return i
            if old_items is not None and (
                    len(old_items) != len(new_items)
                    or any(a is not b for a, b in zip(old_items, new_items))):
                return i
    if len(before) != len(messages):
        return min(len(before), len(messages))
    return None


def _ref_type(message: dict[str, Any]) -> str | None:
    """The placeholder type of a message, or None if it carries real content.

    Cheap substring test before the JSON parse: this runs over every message on
    every compaction, and the vast majority are ordinary text.
    """
    content = message.get("content")
    if not isinstance(content, str):
        return None
    # Deliberately NOT windowed to the first N characters, matching
    # is_compaction_system_message in the agent core: a window couples this to
    # JSON key order, and one `sort_keys=True` in a producer would push "type"
    # past it. This predicate decides protection, ranking and archive exclusion
    # — losing it silently would stack breadcrumbs and mis-rank candidates.
    if not any(t in content for t in _PLACEHOLDER_TYPES):
        return None
    try:
        data = json.loads(content)
    except (ValueError, TypeError):
        return None
    if not isinstance(data, dict):
        return None
    ref_type = data.get("type")
    if ref_type not in _PLACEHOLDER_TYPES:
        return None
    allowed = _PLACEHOLDER_ROLES.get(ref_type)
    if allowed is not None and message.get("role") not in allowed:
        return None  # an echo of a placeholder, not a placeholder
    return ref_type


def _is_prune_notice(message: dict[str, Any]) -> bool:
    """The breadcrumb. Role is already part of ``_ref_type``'s answer."""
    return _ref_type(message) == PRUNE_NOTICE_TYPE


def _is_archive_pointer(message: dict[str, Any]) -> bool:
    """Whether a message is ALREADY the placeholder left by a previous archival."""
    return _ref_type(message) == ARCHIVED_REF_TYPE


def _arrival_indices(messages: list[dict[str, Any]]) -> range:
    """Positions after the last assistant message: the round no request carried yet.

    Rewriting only these leaves the prompt-cache prefix byte-identical, and no
    model-written assistant turn sits at or after them, so no reasoning artifact
    is touched. An injected assistant message does not end the round: tool_preload
    appends its calls as assistant/tool pairs in the same pass, none of them sent.
    """
    last = max((i for i, msg in enumerate(messages)
                if msg.get("role") == "assistant" and not msg.get("injected_by")),
               default=-1)
    return range(last + 1, len(messages))


def _opens_turn(msg: dict[str, Any]) -> bool:
    """A message nobody injected that opened a request: a person, a pipeline
    calling the agent, or the wake of a woken run (a `developer` message,
    cli_utils/agent_runner.wake_message — the run speaking, but the head of its
    turn all the same). The marked messages the agent loop and the hooks add
    (step budget note, loop intervention, follow-ups, debate posts) belong to
    the request before them — counted as turns, every one of them aged that
    request, and Layers 2 and 3 archived or dropped the task still being worked
    on. On the role alone a woken run started no turn at all: its own task was
    outside the protected set, and a session woken again and again without
    anybody typing kept the age of every message frozen at the last human turn."""
    return opens_a_turn(msg)


def _request_user_indices(messages: list[dict[str, Any]]) -> set[int]:
    """The messages the current request stands on, by three different claims:
    the last input (the API needs one), the last one a PERSON wrote, and the
    head of the current turn.

    They used to be two, because two of them were the same message. The agent
    loop adds marked user messages after a person's (step budget note, loop
    intervention, follow-ups, debate posts), and the task or the image they
    refer to was compacted like any old turn -- that is what the "person" slot
    is for, and it has to keep meaning a PERSON: a woken run's wake is the head
    of its turn but never carries what a person sent, so letting the head take
    that slot spends it on a message with no media and drops the human's last
    real one out of the set entirely."""
    last = [i for i, msg in enumerate(messages) if is_input(msg)][-1:]
    person = [i for i, msg in enumerate(messages)
              if msg.get("role") == "user" and msg.get("injected_by") is None][-1:]
    head = [i for i, msg in enumerate(messages) if _opens_turn(msg)][-1:]
    return {*last, *person, *head}


def estimate_messages_tokens(messages: Sequence[Any]) -> int:
    """Estimate total tokens in messages, aligned with LLM token estimation.

    Uses the same estimation path as context_summarizer to avoid drift,
    while skipping media items marked as compacted since they won't be
    encoded at LLM call time.
    """
    sanitized_messages: list[Any] = []
    for msg in messages:
        if not isinstance(msg, dict):
            sanitized_messages.append(msg)
            continue

        msg_copy = dict(msg)
        for key in ("multimodal_content", "content"):
            parts = msg_copy.get(key)
            if isinstance(parts, list):
                msg_copy[key] = [part for part in parts
                                 if not (isinstance(part, dict) and part.get("compacted"))]

        sanitized_messages.append(msg_copy)

    return estimate_token_count(sanitized_messages)
