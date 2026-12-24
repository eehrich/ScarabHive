"""The role vocabulary, and the ladder a client walks when its route lacks one.

``developer`` is the role for information the RUN puts in front of the model
mid-conversation -- a budget, a deadline, what a job just did -- as opposed to
``system`` (what the agent is) and ``user`` (what a person said). The OpenAI
Responses API has it as an input item role; most other wire formats do not,
and each refuses a different set:

    Responses input items   user, assistant, system, developer   -> native
    Chat Completions        developer, system, user, assistant, tool -> native
                            ("with o1 models and newer, `developer` messages
                            replace the previous `system` messages")
    OpenRouter chat         user, assistant, system, tool -> no developer
    Anthropic Messages      user, assistant  ("there is no `system` role for
                            input messages in the Messages API")
    Gemini generateContent  user, model      (400: "Role 'developer' is not
                            supported. Please use a valid role: MODEL, USER")
    Ollama /api/chat        system, user, assistant, tool

So there is no single wire form, but every route has a rung of this ladder,
and on each of them the note keeps its place in the history: hoisted into the
system prompt, a fact that began to hold at turn nine would read as if it had
held from the start.

    developer  the role itself
    system     a system turn in the message list: still an instruction, told
               apart from the conversation by its role
    user       a user turn wrapped in <developer_note> tags, the only thing
               left that tells it from what a person typed

A client names two rungs: the highest its wire format permits (a fact about
the API, not the model) and the one to use when nothing is declared. They
differ where the backend behind an endpoint takes less than the format: an
OpenAI-compatible host may be llama.cpp, whose chat template renders an
unknown role as nothing at all. ``capabilities.developer_role`` on the model
entry says what that backend really takes.
"""
from __future__ import annotations

import json
import logging
from typing import Any, Optional

from ..utils.fields import field_of

logger = logging.getLogger(__name__)

SYSTEM = "system"
DEVELOPER = "developer"
USER = "user"
ASSISTANT = "assistant"
TOOL = "tool"

#: Roles whose content is an instruction rather than a turn of the
#: conversation: what stands at the head of a history, and what the sequence
#: rules must not mistake for the first thing a person said.
#:
#: No promise that they survive: compaction and the summariser do not read
#: this set, and an old developer note may go. What must outlive that belongs
#: in the system prompt, or in a hook that puts it back on every call.
INSTRUCTION_ROLES = frozenset({SYSTEM, DEVELOPER})

#: The rungs, best first.
RUNGS = (DEVELOPER, SYSTEM, USER)

NOTE_OPEN = "<developer_note>"
NOTE_CLOSE = "</developer_note>"


#: One field of a message, whether it arrives as a dict or a ChatMessage.
_field = field_of


def role_of(msg: object) -> str:
    """The role of a message, whether it arrives as a dict or a ChatMessage."""
    return str(_field(msg, "role") or "")


#: Roles a note can wear in the message list. Not `system`: the blocks plugins
#: insert with that role stand at the head, in front of all these searches.
_NOTE_ROLES = frozenset({USER, DEVELOPER})


def is_injected_note(msg: object) -> bool:
    """Something the run or a hook put in front of the model, not a turn taken.

    For the searches that walk back to the last thing a person wrote
    (tool_preload, context_engineer): on the role alone they would stop at the
    first note and find nothing behind it.
    """
    return role_of(msg) in _NOTE_ROLES and bool(_field(msg, "injected_by"))


def opens_a_turn(msg: object) -> bool:
    """Whether this message is the head of a turn: what a request stands on.

    That is what a person or a pipeline sent, and the wake of a woken run: its
    task is a ``developer`` message (``cli_utils/agent_runner.wake_message``)
    and opens a turn as a typed line does, though no person is talking.

    Not the notes added in the middle of a turn (the step budget, a loop
    intervention, a scripted follow-up, a debate post). They carry
    ``injected_by`` and belong to the request in front of them: counted as
    turns they would age it, and compaction would archive the task still being
    worked on.

    The opposite of ``is_injected_note`` over the same roles. "What did a
    person write" is that question, and a wake is no answer to it.
    """
    return role_of(msg) in _NOTE_ROLES and not _field(msg, "injected_by")


def is_input(msg: object) -> bool:
    """Whether the model is being asked to act on this message: any ``user``
    turn, whoever put it there, and the wake of a woken run.

    The question about the tail, what stands last in front of the answer: for a
    reminder placed before the last input, a post delivered into the current
    turn, or "is there anything here for the model at all". Asked with
    ``opens_a_turn``, the question about the head, they would end up in front
    of the whole answered exchange. The two differ on the messages the run
    added inside a turn.
    """
    return role_of(msg) == USER or opens_a_turn(msg)


def leading_instructions(messages: list) -> list:
    """The instruction block at the head of a history: the system prompt, further
    system messages and any developer note placed with them. A history that is
    rebuilt has to keep all of it, not only ``messages[0]``."""
    block = []
    for msg in messages:
        if role_of(msg) not in INSTRUCTION_ROLES:
            break
        block.append(msg)
    return block


#: System messages that are compacted conversation, not prompt. The agent's own
#: system prompt is rebuilt from config on every turn and is not persisted;
#: these carry conversation state and would be lost for good.
#:   archived_ref  - stands where a message moved into the archive
#:   pruned_notice - says how much left the view, as a running total: dropped,
#:                   it would report the last round's share only
_COMPACTION_SYSTEM_TYPES = ("archived_ref", "pruned_notice")


def is_compaction_system_message(message: Any) -> bool:
    """Whether a system message carries compacted conversation and must persist.

    One definition for every place that filters system messages out of the
    conversation: a message one of them misses does not come back.
    """
    content = (message.get("content") if isinstance(message, dict)
               else getattr(message, "content", None))
    if not isinstance(content, str):
        return False
    # A cheap reject before the parse. Over the whole text: in the first N
    # characters alone, "type" is found or not by the order of the JSON keys.
    if "_ref" not in content and "_notice" not in content:
        return False
    try:
        parsed = json.loads(content)
    except (json.JSONDecodeError, TypeError, ValueError):
        return False
    return (isinstance(parsed, dict)
            and parsed.get("type") in _COMPACTION_SYSTEM_TYPES)


def conversation_messages(messages: list) -> list:
    """The messages that are conversation: every non-system message, and the
    system messages that are compacted conversation. What persistence, the
    pre-LLM auto-sync and a viewer of a live run keep."""
    return [msg for msg in messages
            if role_of(msg) != SYSTEM or is_compaction_system_message(msg)]


def as_note(text: str) -> str:
    """Wrap text so a user turn still says it is not a user speaking."""
    return f"{NOTE_OPEN}\n{text}\n{NOTE_CLOSE}"


#: Config mistakes already reported: some routes resolve the rung per message,
#: and one config line would fill the log.
_reported: set[tuple[str, str, str]] = set()


def _report_once(key: tuple[str, str, str], message: str, *args) -> None:
    if key in _reported:
        return
    _reported.add(key)
    logger.warning(message, *args)


def resolve_rung(declared: Optional[str], *, ceiling: str, default: str, route: str) -> str:
    """Which rung a developer message rides on this route.

    ``declared`` is capabilities.developer_role from the model entry, or None.
    ``ceiling`` is what the wire format permits at all -- a declaration above
    it is a config error that would 400 every call, so it is refused here,
    once, instead of at the provider on every call.
    """
    if declared is None:
        return default
    if declared not in RUNGS:
        _report_once((declared, ceiling, route),
                     "capabilities.developer_role=%r is not one of %s; "
                     "using %r on %s", declared, RUNGS, default, route)
        return default
    if RUNGS.index(declared) < RUNGS.index(ceiling):
        _report_once((declared, ceiling, route),
                     "capabilities.developer_role=%r is above what %s accepts "
                     "(%r); using %r", declared, route, ceiling, ceiling)
        return ceiling
    return declared


def rung_for_position(rung: str, *, last: bool, opens: bool = False) -> str:
    """Which rung a developer message rides, given where it stands.

    *last*: the note asks (``notes_that_ask``). It ends the request, or did
    when the model answered it: every route passes that and not "is the last
    item", or the note would change its role in the next request.

    A developer message is read but demands no answer. The last message is what
    the model is being asked, and a woken run's whole task arrives as one: left
    on its rung behind an answer, some models continue that answer or return
    nothing, and Google refuses the request because it ends with a model turn.

    *opens*: no user turn stands where the conversation has to begin
    (``conversation_opener``). On a route that hoists system messages out, the
    request would then open on the model's own tool call, which Gemini refuses.

    Decided here and not where such a message is built: the stored transcript
    keeps saying who spoke. A route still does the rewriting, the tags and the
    shape of the content part. The Realtime session (llm_openai) does not ask:
    it requests each response explicitly.
    """
    return USER if last or opens else rung


def conversation_opener(messages: list) -> object | None:
    """The developer message that has to open the conversation as a turn, or None.

    Only where no user turn stands in front of the model's first message: a
    woken run whose user turn was compacted away. Then it is the first
    developer message that opens a turn (the wake), and where none does, the
    last one in front of that first message. A developer note ahead of a user
    turn is the leading block (``leading_instructions``) and stays as it is.

    The wake and not a note a hook put behind it: with the note as the opener,
    the run's task would stay on the instruction rung, in the system prompt on
    a route that hoists it.

    Compared by identity (``msg is opener``), so a route passes the list it
    sends, with ``injected_by`` still on it: without it the wake is not to be
    told from a note.
    """
    wake = note = None
    for msg in messages:
        role = role_of(msg)
        if role == DEVELOPER:
            if not opens_a_turn(msg):
                note = msg
            elif wake is None:
                wake = msg
        elif role == USER:
            return None
        elif role != SYSTEM:
            break
    return wake if wake is not None else note


#: What stops a note from asking: something that asks after it. Everything else
#: is the model's own output, on the Responses route also items without a role
#: (``function_call``, ``reasoning``, a server tool's call): the asking side is
#: the one that can be listed in full.
_ASKING_ROLES = frozenset({USER, SYSTEM, "tool"})
_ASKING_TYPES = frozenset({"function_call_output"})


def notes_that_ask(messages: list) -> set[int]:
    """``id()`` of the developer notes that ride the user rung: those the model answered.

    A note asks when nothing but other notes and the model's own output follow
    it. That holds for the note at the end of a request (*last* in
    ``rung_for_position``) and stays true once the model has answered it. By
    position alone the note would go out as a user turn in one request and on
    the route's rung in the next: a message already sent is rewritten, the
    cache read ends there, and Claude binds its thinking to that prefix.

    A note followed by a user or tool message keeps the route's rung for good:
    the history is append-only.
    """
    asking: set[int] = set()
    answered = True  # the end of the request counts as "the model answers next"
    opener = conversation_opener(messages)
    for msg in reversed(messages):
        if msg is opener:
            # It rides as the opener; the notes in front of it are the leading
            # block, which stays as it is (conversation_opener).
            break
        role = role_of(msg)
        if role == DEVELOPER:
            if answered:
                asking.add(id(msg))
        elif role in _ASKING_ROLES or field_of(msg, "type") in _ASKING_TYPES:
            answered = False
        else:
            answered = True
    return asking


def developer_turn(text: str, rung: str) -> tuple[str, str]:
    """(role, text) for a developer note sent on ``rung``."""
    if rung == DEVELOPER:
        return DEVELOPER, text
    if rung == SYSTEM:
        return SYSTEM, text
    return USER, as_note(text)
