"""Reasoning artifacts a provider verifies on replay, and what to strip when the history behind them changes.

Encrypted reasoning items, Claude's and Gemini's signatures are bound to the history that produced them; plain reasoning
text is not (:func:`carries_proof`). Every code path that changes persisted history calls
:func:`invalidate_reasoning_artifacts` afterwards: a chain that no longer matches is refused with a 400 only at a later
model call, far from the change. What each provider checks, and what a client does with the latest turn's
``rd_orphaned`` flag: docs/llm_catalog.md, "When the history changes behind a reasoning chain".
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from agent_system.utils.fields import field_of

logger = logging.getLogger(__name__)

#: Set on the latest assistant message when the reasoning before it was removed; the LLM client acts on it by its
#: ``reasoning_details_mode`` and never sends it. A declared field of ChatMessage, so it survives a session round trip.
RD_ORPHANED_FLAG = "rd_orphaned"

#: Format tag of the block in which the Responses route keeps a turn's
#: verbatim output items; no other route can send it.
RESPONSES_ITEMS_FORMAT = "openai-responses-items-v1"


def _pop(msg: Any, key: str) -> Any:
    if isinstance(msg, dict):
        return msg.pop(key, None)
    val = getattr(msg, key, None)
    if val is not None:
        # None, not delattr: a pydantic model without the attribute raises on access instead of giving the default.
        try:
            setattr(msg, key, None)
        except Exception:
            pass
    return val


def _set(msg: Any, key: str, value: Any) -> None:
    if isinstance(msg, dict):
        msg[key] = value
    else:
        try:
            setattr(msg, key, value)
        except Exception:
            pass  # frozen/slotted message objects: flag is best-effort


def thinking_text_from_details(details: Any) -> str:
    """The readable thinking text carried inside ``reasoning_details``.

    Two shapes occur in stored sessions: flat blocks (``reasoning.text`` with ``text``, ``reasoning.summary`` with
    ``summary``), and a verbatim block whose ``items`` are the provider's output items, a reasoning item with its text in
    ``content[]`` or ``summary[]``. Separate blocks are separate sections, so they are joined like paragraphs. ``data`` is
    the encrypted payload, no text.

    Accepts a list of blocks or the streaming accumulator (index -> block).
    """
    if isinstance(details, dict):
        details = [details[index] for index in sorted(details)]
    fragments: list[str] = []
    items_texts: list[str] = []
    for block in details or []:
        if not isinstance(block, dict):
            continue
        for item in block.get("items") or ():
            if not isinstance(item, dict) or item.get("type") != "reasoning":
                continue
            for field in ("content", "summary"):
                for part in item.get(field) or ():
                    if (isinstance(part, dict)
                            and isinstance(part.get("text"), str)
                            and part["text"].strip()):
                        items_texts.append(part["text"])
        value = block.get("text") or block.get("summary")
        if isinstance(value, str) and value.strip():
            fragments.append(value)
    return "\n\n".join(fragments + items_texts)


def thinking_text(msg: Any) -> str:
    """The thinking text of one message, wherever it currently lives.

    It is stored once: as ``reasoning_content`` when the provider sent it on its own, or inside ``reasoning_details`` when
    that artifact is kept verbatim anyway. Readers ask here instead of picking one field.
    """
    own = field_of(msg, "reasoning_content")
    if isinstance(own, str) and own.strip():
        return own
    return thinking_text_from_details(field_of(msg, "reasoning_details"))


def _keep_thinking_text(msg: Any) -> None:
    """Move the thinking text onto the message before its artifacts are lost.

    For an artifact dropped because a provider refuses it: its text would be lost for good. Not for
    :func:`invalidate_reasoning_artifacts`, which runs after a compaction: the text would undo part of what that saved.

    Never overwrites an existing value.
    """
    if field_of(msg, "reasoning_content"):
        return
    text = thinking_text_from_details(field_of(msg, "reasoning_details"))
    if text:
        _set(msg, "reasoning_content", text)


def strip_reasoning_artifacts_containing(messages: list, item_id: str) -> int:
    """Remove reasoning artifacts of the message(s) carrying block *item_id*.

    For the 400 "encrypted content for item rs_... could not be verified": the provider names one defective item, and the
    others still verify once it is gone, so the rest of the chain and the prompt cache survive.

    The message loses its whole ``reasoning_details``: a sibling ``reasoning.summary`` has no id of its own and is useless
    without its encrypted twin. Returns the number of messages touched.
    """
    touched = 0
    for msg in messages:
        if field_of(msg, "role") != "assistant":
            continue
        blocks = field_of(msg, "reasoning_details") or []
        if any(isinstance(b, dict) and b.get("id") == item_id for b in blocks):
            _keep_thinking_text(msg)
            _pop(msg, "reasoning_details")
            _pop(msg, RD_ORPHANED_FLAG)
            touched += 1
    if touched:
        logger.info(
            "Reasoning artifacts stripped from %d message(s) carrying "
            "defective item %s (rest of the chain preserved)",
            touched, item_id,
        )
    return touched


def strip_reasoning_artifacts_served_by(messages: list, backend: str) -> int:
    """Remove the reasoning artifacts of the messages *backend* answered.

    For a refusal after a provider pin was released: the backend that takes the retry cannot verify what the released one
    signed, but accepts its own part of the chain. Returns the number of messages touched.
    """
    touched = 0
    for msg in messages:
        if (field_of(msg, "role") == "assistant" and field_of(msg, "served_by") == backend
                and field_of(msg, "reasoning_details")):
            _keep_thinking_text(msg)
            _pop(msg, "reasoning_details")
            _pop(msg, RD_ORPHANED_FLAG)
            touched += 1
    if touched:
        logger.info("Reasoning artifacts stripped from %d message(s) served by %s "
                    "(the rest of the chain preserved)", touched, backend)
    return touched


def last_served_by(messages: list) -> Optional[str]:
    """The backend that answered the latest assistant turn naming one."""
    for msg in reversed(messages):
        if field_of(msg, "role") == "assistant" and field_of(msg, "served_by"):
            return field_of(msg, "served_by")
    return None


def strip_all_reasoning_artifacts(messages: list) -> int:
    """Remove all provider reasoning artifacts from *messages*: the full reset after a provider refused the chain.

    Strip the stored messages, not only the serialized request: the session would carry the broken chain into the same
    400 on every turn. A model switch needs no reset (:func:`produced_by_another_model`).

    Tool calls lose their ``extra_content`` too: native Gemini keeps its thought signature there. Anthropic
    ``thinking_blocks`` stay, as they belong to the same history after a switch back; on an orphaned turn the
    ``rd_orphaned`` flag then stays as well, or its invalidated blocks would travel again.
    Returns the number of messages touched.
    """
    touched = 0
    for msg in messages:
        if field_of(msg, "role") != "assistant":
            continue
        _keep_thinking_text(msg)
        had = _pop(msg, "reasoning_details") is not None
        calls = unsigned_tool_calls(field_of(msg, "tool_calls"))
        if calls is not None:
            _set(msg, "tool_calls", calls)
            had = True
        had_flag = (not field_of(msg, "thinking_blocks")
                    and _pop(msg, RD_ORPHANED_FLAG) is not None)
        if had or had_flag:
            touched += 1
    if touched:
        logger.info(
            "All reasoning artifacts stripped from %d message(s) "
            "(the provider refused the chain; it restarts fresh)",
            touched,
        )
    return touched


#: Part of Anthropic's refusal (lower case) of a thinking block replayed behind an edited history. "Invalid `signature`
#: in `thinking` block" without it means a tampered signature, which no strip heals.
BINDING_REFUSAL = "bound to a different conversation"

#: The ``reasoning_details`` format of Claude's thinking on the chat route.
CLAUDE_DETAILS_FORMAT = "anthropic-claude-v1"


def strip_tool_set_bound_reasoning(messages: list) -> int:
    """Remove the reasoning bound to the tool list it was produced under.

    Claude 5.x binds each thinking block to the system prompt and tool list of its request: once a deferred tool joins the
    list, every earlier block is refused or silently dropped. That is ``thinking_blocks`` (native route) and the
    ``anthropic-claude-v1`` blocks (chat route); other providers' reasoning stays. The text moves to
    ``reasoning_content``. Returns the number of messages touched.
    """
    touched = 0
    for msg in messages:
        if field_of(msg, "role") != "assistant":
            continue
        changed = False
        thinking = field_of(msg, "thinking_blocks")
        if thinking:
            text = "".join(b.get("thinking") or "" for b in thinking if isinstance(b, dict))
            if text and not field_of(msg, "reasoning_content"):
                _set(msg, "reasoning_content", text)
            _pop(msg, "thinking_blocks")
            _pop(msg, "thinking_model")
            changed = True
        blocks = field_of(msg, "reasoning_details")
        if blocks:
            keep = [b for b in blocks if not (isinstance(b, dict) and b.get("format") == CLAUDE_DETAILS_FORMAT)]
            if len(keep) != len(blocks):
                _keep_thinking_text(msg)
                if keep:
                    _set(msg, "reasoning_details", keep)
                else:
                    _pop(msg, "reasoning_details")
                changed = True
        touched += changed
    if touched:
        logger.info("Tool-list-bound reasoning stripped from %d message(s) (a tool joined the list)", touched)
    return touched


#: Where a provider puts the signature of a tool call (Gemini's
#: ``extra_content.google.thought_signature``).
TOOL_CALL_SIGNATURE_KEY = "extra_content"


def unsigned_tool_calls(tool_calls: Any) -> Optional[list]:
    """*tool_calls* without their signatures, or ``None`` when none carries one.

    New dicts in a new list: the calls belong to the stored history.
    """
    if not isinstance(tool_calls, list) or not any(
            isinstance(tc, dict) and TOOL_CALL_SIGNATURE_KEY in tc for tc in tool_calls):
        return None
    return [{k: v for k, v in tc.items() if k != TOOL_CALL_SIGNATURE_KEY}
            if isinstance(tc, dict) else tc for tc in tool_calls]


def own_tool_call_signatures_only(d: dict, msg: Any, model: Any) -> None:
    """Drop the tool-call signatures from request dict *d* when another model made *msg*:
    only native Gemini reads its signatures.
    """
    if produced_by_another_model(msg, model):
        calls = unsigned_tool_calls(d.get("tool_calls"))
        if calls is not None:
            d["tool_calls"] = calls


def produced_by_another_model(msg: Any, model: Any) -> bool:
    """Whether *msg*'s reasoning artifacts came, even in part, from a model other than *model*.

    Artifacts are its ``reasoning_details`` and its tool-call signatures. A client asks this per request and leaves a
    foreign message's artifacts out of its payload; the stored history keeps them, so that a switch back finds the first
    model's chain. A merged message names both producers (``a|b``) and is foreign to each. Without a
    ``reasoning_model`` the origin is unknown and counts as the model's own.
    """
    origin = field_of(msg, "reasoning_model")
    if not origin or not isinstance(model, str) or not model:
        return False
    return any(part != model for part in str(origin).split("|"))


#: Fields in which a provider hands back a payload it verifies on replay:
#: OpenAI/Gemini ``encrypted_content`` (Responses items), ``data``
#: (``reasoning.encrypted`` blocks), Claude ``signature``.
_PROOF_KEYS = frozenset({"encrypted_content", "data", "signature"})


def carries_proof(artifact: Any) -> bool:
    """Whether a reasoning artifact holds something the provider verifies.

    Only such an artifact is bound to the history it came from. Plain reasoning text is just echoed, and DeepSeek wants
    that of a tool turn back. Deciding by shape keeps the rule free of model names.
    """
    if isinstance(artifact, dict):
        return any((key in _PROOF_KEYS and isinstance(value, str) and value)
                   or carries_proof(value) for key, value in artifact.items())
    if isinstance(artifact, list):
        return any(carries_proof(value) for value in artifact)
    return False


def _bound_to_history(msg: Any) -> bool:
    return bool(field_of(msg, "thinking_blocks")) or carries_proof(field_of(msg, "reasoning_details"))


def invalidate_reasoning_artifacts(messages: list, start: int = 0) -> int:
    """Strip the reasoning artifacts a change of the persisted history made invalid; call it after the change.

    Every assistant message from *start* on loses them, except the latest: an open tool round trip may need its signature
    on the next request, so that one is flagged ``rd_orphaned`` and the client decides. Reasoning without proof
    (:func:`carries_proof`) is bound to nothing and stays.

    ``start``: index of the first changed message. Turns before it keep their artifacts; stripping them would also move
    the prompt-cache break to the front of the conversation.

    Returns the number of messages stripped or flagged; 0 when the history carried nothing bound to it.
    """
    touched = 0
    last_assistant_idx = -1
    for i, msg in enumerate(messages):
        if field_of(msg, "role") == "assistant":
            last_assistant_idx = i

    if last_assistant_idx < 0:
        return 0

    for i, msg in enumerate(messages):
        if i < start or field_of(msg, "role") != "assistant" or not _bound_to_history(msg):
            continue
        if i == last_assistant_idx:
            _set(msg, RD_ORPHANED_FLAG, True)
            touched += 1
            continue
        # The text is not rescued (see _keep_thinking_text). thinking_blocks are the same artifact on Anthropic's route.
        had = _pop(msg, "reasoning_details") is not None
        if _pop(msg, "thinking_blocks") is not None:
            _pop(msg, "thinking_model")
            had = True
        if had:
            touched += 1

    if touched:
        logger.info(
            "Reasoning artifacts invalidated after history mutation: "
            "%d message(s) stripped/flagged (chain will rebuild fresh)",
            touched,
        )
    return touched
