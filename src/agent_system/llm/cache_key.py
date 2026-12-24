"""Prompt caching: the automatic ``prompt_cache_key``, explicit breakpoints, Anthropic's ``cache_control``.

``prompt_cache_key: "auto"`` hashes the leading system messages in full and the first other message up to
PREFIX_CHARS. The key is a routing hint: calls with the same prefix meet on one cache shard, parallel runs of one
agent do not crowd it. Injected messages (``injected_by``) stay out, because they are rebuilt on every call and
would move the run to another shard: what tells two runs apart belongs in the system prompt or in the task message.

What the providers do, and why the ladder below looks as it does: docs/caching_systems.md, "Prompt caching at the
model providers".
"""

from __future__ import annotations

import hashlib
import threading
from typing import Any, Iterator

from agent_system.utils.id import short_hash

PROMPT_CACHE_KEY_AUTO = "auto"
#: About the smallest unit a provider caches (1024 tokens): runs that differ only later share a cache group.
PREFIX_CHARS = 4096

_SYSTEM_ROLES = {"system", "developer"}

#: Stands between the blocks of a pipeline's task text. A client that can mark a block's end for the cache splits
#: there, every other one has to take the line out (``strip_cache_breakpoints``), or the model reads it.
CACHE_BP_SENTINEL = "\n<<<CACHE_BREAKPOINT>>>\n"
#: OpenAI writes at most four prefixes per request, and one of them is its own.
MAX_EXPLICIT_BREAKPOINTS = 3


def split_cache_breakpoint_blocks(text: str) -> list[str]:
    """Split text at CACHE_BP_SENTINEL into blocks (the sentinel is dropped).

    At most MAX_EXPLICIT_BREAKPOINTS boundaries are kept; further
    sentinels are merged into the last block. Empty blocks (sentinel
    at the start/end, double sentinel) are dropped. Without a sentinel: [text].
    """
    if CACHE_BP_SENTINEL not in text:
        return [text]
    raw = text.split(CACHE_BP_SENTINEL)
    blocks = [b for b in raw if b]
    if not blocks:
        return [""]
    if len(blocks) > MAX_EXPLICIT_BREAKPOINTS + 1:
        head = blocks[:MAX_EXPLICIT_BREAKPOINTS]
        tail = "".join(blocks[MAX_EXPLICIT_BREAKPOINTS:])
        blocks = head + [tail]
    return blocks


def strip_cache_breakpoints(text: str) -> str:
    """Remove the sentinel without residue (for providers without breakpoint support)."""
    if CACHE_BP_SENTINEL not in text:
        return text
    return "".join(text.split(CACHE_BP_SENTINEL))


# The segment ladder is for agents that make many single calls with a growing shared prefix (task_sequence). Their task
# reads [static] S [append_only] S [volatile], S being the sentinel, and the client marks the append_only part where
# the earlier calls of this process marked it (CacheBoundaryRegistry).

#: Marker styles per model (LLMModelConfig.prompt_cache_marker_style)
MARKER_STYLE_OPENAI = "openai"        # prompt_cache_breakpoint (GPT-5.6+)
MARKER_STYLE_ANTHROPIC = "anthropic"  # cache_control ephemeral
MARKER_STYLE_NONE = "none"            # strip markers (deepseek/gemini/...)

#: prompt_cache_mode values (AgentConfig)
CACHE_MODE_AUTO = "auto"
CACHE_MODE_MULTI_TURN = "multi_turn"
CACHE_MODE_TASK_SEQUENCE = "task_sequence"
CACHE_MODE_ONE_SHOT = "one_shot"
CACHE_MODE_OFF = "off"


class CacheBoundaryRegistry:
    """The rungs of the segment ladder per cache key: the offsets in the append_only part that carry a marker.

    A stored prefix is read again only if the next request repeats its blocks and their markers exactly; only
    appending is allowed, a marker moved or left out ends every read behind it. So each call repeats all rungs of the
    call before and adds at most one at the end. A text that no longer matches up to its last rung starts anew.

    A rung is committed when the request is planned: calls in parallel cost at most a miss, never a wrong read.
    """

    _MAX_KEYS = 128  # more than the task sequences that run at once
    #: Growth before a new rung (about 1024 tokens): less would not be cached and only add markers.
    MIN_RUNG_CHARS = 4096
    #: Past this no rung is added and the growth stays unmarked. Old ones cannot go instead: reads need them repeated.
    MAX_RUNGS = 64

    def __init__(self) -> None:
        self._entries: dict[str, tuple[list[int], str]] = {}  # LRU, oldest first
        self._lock = threading.Lock()  # a long request is built in a worker thread

    @staticmethod
    def _digest(text: str) -> str:
        return short_hash(text, 16, "replace")

    def rungs_for(self, key: str, append_text: str) -> list[int]:
        """Valid rung list for the current append block (else [])."""
        entry = self._entries.get(key)
        if not entry:
            return []
        rungs, digest = entry
        if not rungs:
            return []
        last = rungs[-1]
        if last <= len(append_text) and self._digest(append_text[:last]) == digest:
            return rungs
        return []

    def commit(self, key: str, append_text: str, rungs: list[int]) -> list[int]:
        """Advance the rung list (plan time) and return it.

        Appends a new rung at the append end if it has grown by
        at least MIN_RUNG_CHARS since the last one.
        """
        if not append_text:
            return rungs
        last = rungs[-1] if rungs else 0
        if (
            len(rungs) < self.MAX_RUNGS
            and (len(append_text) - last >= self.MIN_RUNG_CHARS or not rungs)
        ):
            rungs = rungs + [len(append_text)]
        entry = (rungs, self._digest(append_text[:rungs[-1]]))
        with self._lock:
            self._entries.pop(key, None)
            self._entries[key] = entry
            while len(self._entries) > self._MAX_KEYS:
                del self._entries[next(iter(self._entries))]
        return rungs


#: One for the process: clients are built per agent and per switched profile, and the ladder outlives them.
boundary_registry = CacheBoundaryRegistry()


def plan_cache_blocks(
    text: str,
    *,
    mode: str | None,
    key: str | None,
    max_markers: int = MAX_EXPLICIT_BREAKPOINTS,
    registry: CacheBoundaryRegistry | None = None,
) -> list[tuple[str, bool]] | None:
    """Sentinel text as ``(block, marked?)`` pairs; None for a text without a sentinel, which stays as it is.

    ``off`` takes the sentinels out and marks nothing. ``task_sequence`` with a registry and a key builds the ladder
    and commits its new rung here. Otherwise the declared boundaries are marked, the last ``max_markers`` of them: the
    longest prefixes are worth most, and on Anthropic system and tools take slots too.
    """
    if CACHE_BP_SENTINEL not in text:
        return None
    if mode == CACHE_MODE_OFF:
        return [(strip_cache_breakpoints(text), False)]
    blocks = split_cache_breakpoint_blocks(text)
    if len(blocks) < 2:
        return [(blocks[0] if blocks else "", False)]

    # Only for the declared form [static] S [append_only] S [volatile]: with more boundaries the pipeline knows better.
    if (
        mode == CACHE_MODE_TASK_SEQUENCE
        and registry is not None
        and key
        and len(blocks) == 3
    ):
        static_text, append_text, volatile_text = blocks
        rungs = registry.rungs_for(key, append_text)
        rungs = registry.commit(key, append_text, rungs)
        # What stands behind the last rung goes out unmarked, together with the volatile part: a marker at the moving
        # end would be missing in the next call, and the reads would end in front of it.
        out: list[tuple[str, bool]] = [(static_text, True)]
        prev_r = 0
        for r in rungs:
            out.append((append_text[prev_r:r], True))
            prev_r = r
        out.append((append_text[prev_r:] + volatile_text, False))
        return [(blk, m) for blk, m in out if blk]

    n_boundaries = len(blocks) - 1
    marked_from = max(0, n_boundaries - max_markers)
    return [
        (blk, marked_from <= i < n_boundaries)
        for i, blk in enumerate(blocks)
    ]


def _key_field(msg: Any, name: str) -> Any:
    """A field of a message, dict or ChatMessage.

    The key is derived from the original messages: a finished payload no longer says ``injected_by``, and a block
    rebuilt on every call would count as prompt.
    """
    if isinstance(msg, dict):
        return msg.get(name)
    return getattr(msg, name, None)


def _iter_msg_texts(msg: Any) -> Iterator[str]:
    """What of one message enters the hash: its role, so that role boundaries count, and its text parts.

    Reads Chat Completions messages and Responses input items (a function_call item by its name, arguments and
    output). Images and audio are skipped.
    """
    role = _key_field(msg, "role")
    if role:
        yield f"<{role}>"
    content: Any = _key_field(msg, "content")
    if isinstance(content, str):
        yield content
    elif isinstance(content, list):
        for part in content:
            # A dict or, in a ChatMessage, a model: without its text every agent with list content had one key.
            text = part.get("text") if isinstance(part, dict) else getattr(part, "text", None)
            if isinstance(text, str):
                yield text
    # Responses-API function_call / function_call_output items
    for key in ("name", "arguments", "output"):
        val = _key_field(msg, key)
        if isinstance(val, str) and val:
            yield val


def derive_prompt_cache_key(configured: str, messages: list) -> str:
    """The effective ``prompt_cache_key``: *configured* as it is, for ``"auto"`` the hash the module docstring
    describes (``auto-`` and 16 hex digits)."""
    if configured != PROMPT_CACHE_KEY_AUTO:
        return configured
    h = hashlib.sha256()
    first: Any = None      # the message that names the run
    injected: Any = None   # the first injected one, if no task follows it
    for msg in messages:
        # Not a message. Taken for the first one it would end the loop, and the task behind it would not count.
        if not isinstance(msg, dict) and not hasattr(msg, "role"):
            continue
        role = str(_key_field(msg, "role") or "")
        if role in _SYSTEM_ROLES:
            # An injected block (a todo list, restored context) is rebuilt on every step: hashed along, each change
            # would send the run to another shard, away from the unchanged prompt in front of the block.
            if _key_field(msg, "injected_by"):
                continue
            for frag in _iter_msg_texts(msg):
                h.update(frag.encode("utf-8", "replace"))
            continue
        if _key_field(msg, "injected_by"):
            # A note injected right behind the system prompt is the same text for every run of the agent: as "the
            # first message" it would put them all on one shard.
            injected = injected if injected is not None else msg
            continue
        # A run whose only task is injected (a woken session, the summary heading a compacted chat) is named by that.
        # The answer behind it would not do: it is not there on the first call, and the key would move.
        first = msg if role == "user" or injected is None else injected
        break
    else:
        first = injected
    # Only this window: what is appended to the conversation later must not change the key.
    taken = 0
    for frag in _iter_msg_texts(first) if first is not None else ():
        if taken >= PREFIX_CHARS:
            break
        piece = frag[: PREFIX_CHARS - taken]
        h.update(piece.encode("utf-8", "replace"))
        taken += len(piece)
    return f"auto-{h.hexdigest()[:16]}"


# Anthropic's cache_control, for every route a Claude model is behind (native, httpx, Responses). Everything up to a
# marker is cached, so one at the end of a stable part covers all before it. The routes differ in their message format;
# what is marked, and in which order, is decided here, and each client calls the helpers where its data is at hand.

#: The marker. Copied for each use (``dict(...)``), so that no request changes another's.
ANTHROPIC_EPHEMERAL: dict = {"type": "ephemeral"}

#: At most this many per request, system, tools and messages together: one more is an HTTP 400.
ANTHROPIC_MAX_CACHE_BLOCKS = 4

#: Text blocks of Chat Completions and of the Responses API. System and tool markers go on one, never on an image.
_ANTHROPIC_TEXT_TYPES = ("text", "input_text", "output_text")

#: What carries the marker at the end of a conversation. On the native route a turn that used tools ends in a
#: tool_result block: with text alone such a turn would not be cached.
_ANTHROPIC_TAIL_TYPES = _ANTHROPIC_TEXT_TYPES + ("tool_result",)

#: Roles whose presence proves that the conversation goes on.
_HISTORY_ROLES = ("assistant", "tool")


def anthropic_cache_conversation(mode: str | None, has_history: bool) -> bool:
    """Whether the end of the conversation is marked, so that the next round reads all before it instead of paying it.

    ``multi_turn``: from the first round. ``auto`` or None: once there is an assistant or tool message, so that a
    single call pays for no write. ``task_sequence`` (the ladder), ``one_shot`` and ``off``: no.
    """
    if mode == CACHE_MODE_MULTI_TURN:
        return True
    if mode in (None, CACHE_MODE_AUTO):
        return has_history
    return False


def messages_have_history(message_dicts: list) -> bool:
    """>=1 assistant/tool message => ongoing conversation (not a single call)."""
    return any(
        isinstance(m, dict) and m.get("role") in _HISTORY_ROLES
        for m in message_dicts
    )


def _mark_last_block_of(blocks: list, block_types: tuple) -> bool:
    """cache_control: ephemeral on the LAST block whose type is in ``block_types``.

    Returns whether it marked; a non-list marks nothing.
    """
    if not isinstance(blocks, list):
        return False
    for i in range(len(blocks) - 1, -1, -1):
        b = blocks[i]
        if isinstance(b, dict) and b.get("type") in block_types:
            b["cache_control"] = dict(ANTHROPIC_EPHEMERAL)
            return True
    return False


def _mark_content_tail(msg: Any, block_types: tuple) -> bool:
    """cache_control on the tail of one message's content; returns whether it marked.

    Bare-string content is first lifted into a text block that carries the
    marker; a block list gets it on its last block of ``block_types``.
    """
    if not isinstance(msg, dict):
        return False
    content = msg.get("content")
    if isinstance(content, str):
        if not content:
            return False
        msg["content"] = [
            {"type": "text", "text": content, "cache_control": dict(ANTHROPIC_EPHEMERAL)}
        ]
        return True
    if isinstance(content, list):
        return _mark_last_block_of(content, block_types)
    return False


def mark_last_text_block(blocks: list) -> bool:
    """cache_control: ephemeral on the LAST text block of a block list.

    Returns whether something was marked. Idempotent on the same block. Understands
    chat-completions and Responses text block types (_ANTHROPIC_TEXT_TYPES).
    """
    return _mark_last_block_of(blocks, _ANTHROPIC_TEXT_TYPES)


def mark_message_tail(msg: dict) -> bool:
    """cache_control on the last text block of one message; bare-string content
    is lifted into a text block first. Returns whether something was marked."""
    return _mark_content_tail(msg, _ANTHROPIC_TEXT_TYPES)


def mark_last_system(message_dicts: list) -> bool:
    """cache_control on the LAST system message (whose marker covers the entire
    system prefix). Only the last — marking every one blows the 4-block limit together
    with tool/tail markers. Returns whether something was marked."""
    last_system = None
    for msg in message_dicts:
        if isinstance(msg, dict) and msg.get("role") == "system":
            last_system = msg
    if last_system is None:
        return False
    return mark_message_tail(last_system)


def mark_conversation_tail(message_dicts: list) -> bool:
    """The marker at the end of the last message; the caller asks ``anthropic_cache_conversation`` first. A plain text
    is lifted into a text block, a tool_result block is marked like text. Returns whether something was marked.

    With ``reasoning_details_mode: keep_last`` (the default) a thinking model's older reasoning blocks are taken out
    every round: the prefix changes, and nothing behind the first of them is read. A thinking agent whose whole
    conversation should be cached needs ``keep_all``."""
    if not message_dicts:
        return False
    # Not on a developer note: the run rebuilds it for every call, so a marker there is never read again.
    tail = [m for m in message_dicts if not (isinstance(m, dict) and m.get("role") == "developer")]
    if not tail:
        return False
    return _mark_content_tail(tail[-1], _ANTHROPIC_TAIL_TYPES)


def mark_last_tool(tools: list) -> bool:
    """cache_control on the last tool definition (covers the whole tool block).
    Returns whether something was marked."""
    if not tools:
        return False
    last = tools[-1]
    if isinstance(last, dict):
        last["cache_control"] = dict(ANTHROPIC_EPHEMERAL)
        return True
    return False


def _iter_cache_carriers(container: Any) -> Iterator[dict]:
    """cache_control-bearing dicts from a container (message dict with a
    content list, tool dict, or raw text block)."""
    if not isinstance(container, dict):
        return
    content = container.get("content")
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and "cache_control" in part:
                yield part
    elif "cache_control" in container:
        yield container


def cap_cache_control(
    ordered_groups: list,
    max_blocks: int = ANTHROPIC_MAX_CACHE_BLOCKS,
) -> None:
    """Keep the last ``max_blocks`` cache_control markers of a request and take the earlier ones out, in place.

    The last marker covers what the earlier ones would, and one too many is an HTTP 400. ``ordered_groups`` holds
    lists of containers in Anthropic's prefix order: tools, system, messages."""
    carriers: list[dict] = []
    for group in ordered_groups:
        for container in group or []:
            carriers.extend(_iter_cache_carriers(container))
    excess = len(carriers) - max_blocks
    for c in carriers[:excess] if excess > 0 else []:
        c.pop("cache_control", None)


#: prompt_cache_ttl says how long the agent pauses between calls, not a provider's number: "short" (the default) or
#: "long" (minutes pass: long tools, waits). On Anthropic "long" asks for 1 h (a write costs 2x input instead of 1.25x,
#: only for the tokens new since the last call) and "short" sends no ttl, which is 5 minutes. GPT-5.6 keeps 30 minutes
#: by itself and Gemini's implicit cache has no setting, so neither needs one.
ANTHROPIC_TTL = {"long": "1h"}

#: Minutes such a ttl keeps the prefix after its last write or hit.
ANTHROPIC_TTL_MINUTES = {"1h": 60}


def cache_life_minutes(config: Any, *, sends_anthropic_markers: bool) -> Any:
    """How long the prompt cache of a model config lives: what its markers ask
    for where they carry a ttl, else the entry's prompt_cache_ttl_minutes.

    The one rule for everyone who needs the number (context_engineer through
    the client, the backend pin), so that a 1 h cache never meets a reader of 5."""
    ttl = ANTHROPIC_TTL.get(getattr(config, "prompt_cache_ttl", None) or "")
    if sends_anthropic_markers and ttl:
        return ANTHROPIC_TTL_MINUTES[ttl]
    return getattr(config, "prompt_cache_ttl_minutes", None)


def stamp_cache_ttl(ordered_groups: list, setting: str | None) -> None:
    """Put the ttl ``setting`` (prompt_cache_ttl) asks for on every
    cache_control marker of the request, in place.

    All markers get the same one: Anthropic wants every 1 h breakpoint before
    any 5 min one, and one ttl for all keeps that true. "short" or None leaves
    the markers as they are (5 min is Anthropic's default)."""
    ttl = ANTHROPIC_TTL.get(setting or "")
    if ttl is None:
        return
    for group in ordered_groups:
        for container in group or []:
            for carrier in _iter_cache_carriers(container):
                carrier["cache_control"] = {**carrier["cache_control"], "ttl": ttl}
