"""Configuration, result types, shared constants, and trial context for layered compaction."""

from __future__ import annotations

import logging
from contextvars import ContextVar
from dataclasses import dataclass, field, fields, replace
from typing import Any, NamedTuple

from agent_system.utils.params import as_bool

logger = logging.getLogger(__name__)


@dataclass
class CompactionConfig:
    """Configuration for layered compaction."""

    # Token thresholds for each layer
    layer1_threshold: int = 80000  # Start reversible compaction
    layer2_threshold: int = 100000  # Start semi-reversible compaction
    layer3_threshold: int = 120000  # Start irreversible compaction

    # Target tokens after compaction
    target_tokens: int = 60000

    # Byte size limit (Gemini has 100MB limit, use 90MB as safe threshold)
    # If request_bytes exceeds this, force compaction regardless of token count
    max_request_bytes: int = 90 * 1024 * 1024  # 90 MB
    target_request_bytes: int = 70 * 1024 * 1024  # 70 MB target after compaction

    # Tool result settings
    tool_result_min_size: int = 500  # Min tokens to store externally
    tool_result_keep_last: int = 3   # Keep last N tool results inline (unless too large)
    tool_result_max_inline_size: int = 5000  # Max tokens before auto-archive (even if in last N)
    # A NEW tool result larger than this share of the model's context window is
    # stored on arrival, below every threshold (Pre-Layer T). 0 disables it.
    tool_result_max_window_share: float = 0.25
    # A NEW tool result of this many tokens is stored on arrival AND a cheap
    # model writes what it says into the placeholder -- for a hand-over to an
    # expensive agent, which pays for every token of a long answer it was handed.
    # The full text stays in the store and is read back with the read tool.
    # 0 disables it -- that count is the switch. The profile is a NAME from
    # config/llm.yaml, never a model: which model condenses text is the
    # operator's to configure and to change when a cheaper one appears.
    tool_result_summary_from: int = 0
    tool_result_summary_profile: str = "summarizer"
    # When Pre-Layer P (or Layer 3) moves messages out of view, the profile writes a checkpoint of what they
    # established -- objective, decisions, work state, next move, files -- into the one breadcrumb, updated on
    # every prune instead of stacked (checkpoint.py). A NAME from config/llm.yaml; empty disables it.
    prune_checkpoint_profile: str = ""
    # Which tools' results a summary may replace, as fnmatch patterns over the
    # tool name ("*_manage_sub_agent"). Empty = every tool, which is what a
    # hand-over agent wants; an agent that also READS files with the same hook
    # names the hand-over tools here, so its file reads arrive whole.
    tool_result_summary_tools: list[str] = field(default_factory=list)

    # Message archival settings
    archive_after_turns: int = 10    # Archive messages older than N turns
    keep_system_messages: bool = True  # Never archive system messages

    # Irreversible settings
    drop_after_turns: int = 50       # Drop messages older than N turns
    max_summary_tokens: int = 100    # Max tokens for archived summaries

    # Message limit - drops oldest messages if exceeded (Pre-Layer P)
    # Counts ALL messages including tool calls/results, not just user messages
    # Set to 0 to disable
    max_messages: int = 0            # 0 = disabled, e.g., 200 = keep max 200 messages

    # The hysteresis of Pre-Layer P: past max_messages, a prune keeps this
    # many (200 / 100 = over 200, drop to 100). Every prune rewrites the front
    # of the conversation and breaks the prompt cache behind it, and the next
    # one comes about max_messages - prune_to new messages later
    # (min_tokens_between_compactions can hold it longer) — so the deeper the
    # cut, the rarer the break. Equal to max_messages prunes whenever the list
    # is over the limit. 0, or a value above max_messages (a per-agent
    # max_messages below the inherited value), prunes to half the limit.
    max_messages_prune_to: int = 0

    # Hysteresis for the layers that rewrite messages (P, 1, 2, 3): once one
    # ran, the next run waits until the context has grown by this many tokens.
    # Every run breaks the provider prompt cache from the first changed message
    # on. The watermarks (a layer threshold down to target_tokens) are the
    # hysteresis whenever a compaction gets below the threshold; this covers the
    # case where it cannot, which otherwise compacts on every call. Tokens, not
    # time or turns: the same agent is three times slower on another provider,
    # and a turn is a user message nobody injected — a whole agent run is one.
    min_tokens_between_compactions: int = 20000

    # A run of the layers that rewrite messages (1, 2, 3) is kept only when it
    # takes at least this share of the context; a shallower one is thrown away
    # and the context goes out as it was. Every kept run breaks the provider
    # prompt cache from the first changed message on: the next call pays the
    # whole context at the input price instead of the cached one (10-20x), and
    # a few percent fewer tokens do not earn that back before the next run
    # (measured: 2-5 % saved every ~10 calls, each break ten times a cached call).
    # Not for /compact, the byte limit, or a context past
    # force_above_window_share. 0 keeps every run.
    min_reduction: float = 0.2

    # Layers 2 and 3 are due by the level the layers started at (after Pre-Layer
    # P and the media passes) instead of what Layer 1 left. Off, a context just
    # past their threshold is taken back under it by Layer 1 alone, and the
    # next run comes from there again: run after run of 8-20 %, a cache break
    # each (measured on a 400k window). On, with the thresholds set equal,
    # every run is one deep cut down to target_tokens. Off by default: an
    # agent whose context is mostly preloaded material it needs whole keeps
    # Layer 1's gentler runs.
    layers_due_at_start: bool = False

    # A call after a pause longer than the provider keeps its prompt cache
    # (the model's prompt_cache_ttl_minutes) pays the whole context at the
    # input price anyway: compacting on it breaks nothing. Then Layer 1 runs
    # whatever the token count, and neither min_reduction nor
    # min_tokens_between_compactions holds it -- whoever opens the call: a
    # person, a wake, a tool that ran long. Layers 2 and 3 are due from
    # cold_cache_deep_share of their thresholds: at their full ones a context
    # of 170k under a 200k Layer 3 got Layer 1 alone, and the next warm call
    # paid the cut again as a break of its own. 1.0 keeps the thresholds: they
    # take messages out of the view, and an agent whose context is material it
    # needs whole keeps them.
    compact_when_cache_cold: bool = True
    cold_cache_deep_share: float = 1.0
    # The pause for a model that names no prompt_cache_ttl_minutes. 30:
    # measured on the server (27.08.-17.11.2026), most routes keep a
    # session's prefix 15-30 min (DeepSeek V4 Flash on OpenRouter 7 % cached
    # after 15-30 min, Gemini Flash 11 %, both 0-3 % past 30); a route that
    # keeps it longer names its own (DeepSeek V4.1 Flash: 120).
    cache_cold_after_minutes: float = 30.0

    # The thresholds as shares of the model's context window (for_window): each
    # lowers its token value to share x window where that is less. The token
    # values assume a 200k-1M model -- on a 128k model layer1_threshold 140000
    # lies beyond the window and nothing ever ran. They stay the ceiling: a
    # large window is no reason to carry more, every call pays for what it
    # carries, cached or not. 0 switches a share off; an agent that overrides a
    # token threshold switches the inherited share for it off (the hook).
    layer1_window_share: float = 0.55
    layer2_window_share: float = 0.65
    layer3_window_share: float = 0.75
    target_window_share: float = 0.30
    # Past this share of the window a run is kept however little it takes:
    # the next call would not fit. 0 = never forced by the window.
    force_above_window_share: float = 0.85

    # Media deduplication settings
    deduplicate_media: bool = True  # Auto-compact older duplicate media (by file hash)

    # Media removal settings (compact media after certain events)
    compact_media_after_user_message: bool = False  # Compact all media when a new user message arrives
    compact_media_after_final_response: bool = False  # Compact all media when agent sends final response

    # Pre-Layer M: media items leave all but the last N messages that contain
    # media, whatever the token count -- under min_reduction only when that is
    # worth the cache break (see always_compact_media_max).
    # Set to 0 to disable, >0 to enable and keep last N media-containing messages
    always_compact_media_keep_last: int = 0  # 0 = disabled, 5 = keep last 5 messages with media

    # How far BELOW keep_last that pass evicts — a distance, unlike Pre-Layer
    # P's absolute max_messages_prune_to. Nothing goes while at most keep_last
    # messages carry media;
    # past that only the newest max(1, keep_last - headroom) keep theirs.
    # Without it each new media message evicts the oldest kept one on the next
    # call: an old message rewritten and the prompt cache broken from there,
    # every call. With it `headroom` new media messages arrive without a break
    # after each one (while keep_last - headroom >= 1). Media the model has
    # not seen yet always stays for one call. 0 = evict down to keep_last.
    always_compact_media_headroom: int = 0
    # Under min_reduction the media pile up past keep_last until taking them
    # out is worth the cache break. Past this many PICTURES (items, not
    # messages: a round of parallel results carries several) Pre-Layer M runs
    # however little it takes. 20 because Anthropic accepts at most 2000 px a
    # side once a request carries more than 20 images; before the gate the
    # window kept about keep_last (12). Only where M can evict (keep_last > 0
    # and more messages with media than that). 0 = no cap.
    always_compact_media_max: int = 20

    # Media store settings (for storing inline base64 before compaction)
    store_media_before_compaction: bool = True  # Save inline media to disk before removing
    media_store_ttl_seconds: int = 86400 * 7  # 7 days TTL for stored media
    media_store_max_files: int = 500  # Max files per session

    def for_window(self, window: int | None) -> "CompactionConfig":
        """This config with its thresholds bound to a model's context window.

        Itself where nothing changes -- no window known, no share set, or every
        token value already below its share.
        """
        if not isinstance(window, int) or window <= 0:
            return self
        changed: dict[str, Any] = {}
        for name, share_name in WINDOW_SHARES.items():
            share = getattr(self, share_name)
            if share > 0 and int(window * share) < getattr(self, name):
                changed[name] = int(window * share)
        # The hold between two runs comes down with them: no longer than the
        # way from the target back up to Layer 1. On a 32k model the 20000 of
        # min_tokens_between_compactions were more than the way from the target
        # to the window's end -- after its first run nothing ran until the
        # reading stood at 100 % of the window.
        if "layer1_threshold" in changed:
            way_back = changed["layer1_threshold"] - changed.get("target_tokens", self.target_tokens)
            if 0 < way_back < self.min_tokens_between_compactions:
                changed["min_tokens_between_compactions"] = way_back
        return replace(self, **changed) if changed else self


#: True while layers 1-3 run on a copy to measure what they would take
#: (_apply_layers_if_worth_it): nothing is stored then, the placeholders are
#: stand-ins of the real size. A context variable, not an attribute of the
#: strategy: a /compact for the same session can run beside the hook, and a
#: flag on the strategy would switch ITS storing off -- placeholders to nothing.
_TRIAL: ContextVar[bool] = ContextVar("context_engineer_trial", default=False)


#: Token threshold -> the share of the context window that bounds it.
WINDOW_SHARES = {
    "layer1_threshold": "layer1_window_share",
    "layer2_threshold": "layer2_window_share",
    "layer3_threshold": "layer3_window_share",
    "target_tokens": "target_window_share",
}


#: Config keys the plugin consumes that are NOT CompactionConfig fields.
#: Anything a config file sets must be one or the other — see
#: ``unknown_config_keys``, which is what turns a typo into a log line instead
#: of silence.
PLUGIN_LEVEL_KEYS = frozenset({
    "session_ttl_seconds",
    "max_tracked_sessions",
    "enable_semantic_search",
    "core_memory_max_tokens",
    "storage_path",
    "session_data_ttl_days",
    "profiles",
})

#: The key an agent's override names a profile with: a set of values under
#: ``profiles`` in plugins.yaml, between the plugin's values and the agent's own.
PROFILE_KEY = "profile"


#: What an unreadable filter falls back to: the empty pattern, which matches no
#: NAMED tool, while a nameless result is turned away by the use site's own
#: check. The empty LIST cannot serve here -- it means "every tool" and would
#: turn a typo into the most permissive filter there is.
MATCHES_NO_TOOL = ""


def _coerce(value: Any, type_name: str, field_name: str, default: Any = None) -> Any:
    """YAML already yields ints and bools; this only catches the odd string.

    A value that cannot be coerced is passed through UNCHANGED rather than
    dropped: a wrong type is the operator's to see, and silently substituting
    a default here would be the same disappearing act this module exists to
    stop.

    The exception is ``list[str]``, which is ITERATED at its use site: passing
    a number through raises there and costs the whole compaction. A value of
    that type is therefore dropped instead -- with a warning, and to a pattern
    that matches nothing rather than to the empty list, which the use site
    reads as "everything". An absent value (``None``) is not that case: it is
    the key left blank, and it yields the empty list the default already is.
    """
    try:
        if type_name == "bool":  # not passed through: any text is true where it is asked
            try:
                return as_bool(value, default, strict=True)
            except ValueError:
                logger.warning("[ContextEngineer] config '%s' = %r is neither true nor false; using %r",
                               field_name, value, default)
                return default
        if type_name == "int":
            return int(value)
        if type_name == "float":
            return float(value)
        if type_name == "list[str]":
            # A single pattern written as a plain string is the likely slip,
            # and iterating a str would match its CHARACTERS.
            if isinstance(value, str):
                return [p.strip() for p in value.split(",") if p.strip()]
            if isinstance(value, (list, tuple)):
                return [str(v) for v in value]
            if value is None:
                return []
            # Everything else is dropped rather than passed through, against
            # this function's own rule: a list is ITERATED at the use site, so
            # a number there raises inside the hook and the whole compaction is
            # lost -- silently, until the context outgrows the provider. A
            # mapping would be worse: it iterates its keys and filters by them
            # without a word.
            #
            # It is dropped to a pattern that matches NOTHING, not to the empty
            # list: empty means "every tool" at the use site, so an unreadable
            # filter would turn into the most permissive one there is. The
            # operator who writes this key writes it to keep results away from
            # another provider; a typo must not hand them over.
            logger.warning(
                "[ContextEngineer] config '%s' = %r is not a list of strings; "
                "nothing is summarized until it is one", field_name, value)
            return [MATCHES_NO_TOOL]
    except (TypeError, ValueError):
        logger.warning(
            "[ContextEngineer] config '%s' = %r is not a %s; using it as-is",
            field_name, value, type_name)
    return value


def compaction_config_from(values: dict[str, Any]) -> CompactionConfig:
    """Build the config by FIELD NAME. The dataclass IS the schema.

    Every setting used to be hand-written in three separate lists (read it in
    server.py, copy it onto the hook, name it again when constructing this
    object) and a key missing from any of them was dropped without a word.
    Measured on the shipped config: 5 of 25 settings never arrived — among
    them a request-size guard an operator had deliberately lowered to 29 MB
    to stay under a provider cap, running at 90 MB.
    """
    return CompactionConfig(**{
        f.name: _coerce(values[f.name], str(f.type), f.name, f.default)
        for f in fields(CompactionConfig) if f.name in values
    })


def unknown_config_keys(values: Any) -> list[str]:
    """Keys that reach neither the compaction config nor the plugin itself.

    This is the half a generic mapping cannot do on its own: mapping by field
    name makes a correctly-named key arrive, but a MISSPELLED one still lands
    nowhere. Shipped example: `semantic_search`, where the code reads
    `enable_semantic_search` — set to true for months, off the whole time.
    """
    known = {f.name for f in fields(CompactionConfig)} | PLUGIN_LEVEL_KEYS
    return sorted(set(values) - known)


@dataclass
class CompactionResult:
    """Result of a compaction operation."""

    original_tokens: int
    final_tokens: int
    tokens_saved: int

    # What was done
    tool_results_stored: int = 0
    messages_archived: int = 0
    messages_dropped: int = 0
    media_deduplicated: int = 0  # Duplicate media compacted
    media_compacted_after_event: int = 0  # Media compacted due to user/final message trigger
    media_always_compacted: int = 0  # Media compacted by always_compact_media_keep_last
    media_bytes_saved: int = 0  # Bytes saved by media compaction (for byte-limit compaction)
    messages_pruned: int = 0  # Messages pruned by max_messages limit (Pre-Layer P)

    # Layer applied (int for L1/L2/L3, str "M" for media, "B" for byte-limit, "P" for prune)
    layers_applied: list[int | str] = field(default_factory=list)

    # Modified messages
    modified_messages: list[dict[str, Any]] = field(default_factory=list)

    # Message estimate taken right before the first layer that rewrites
    # messages (see _take_baseline), and the media savings booked until then.
    estimated_before: int | None = None
    saved_before_baseline: int = 0

    # What the list looked like when compact() started (see _message_shape):
    # _finalize compares against it to find the first message a pass changed.
    shapes_before: list[tuple] | None = field(default=None, repr=False)

    # Tokens a run of layers 1-3 would have taken when it was thrown away as
    # too shallow (min_reduction); None when no run was thrown away.
    discarded_saving: int | None = None

    @property
    def reduction_percent(self) -> float:
        """Calculate reduction percentage."""
        if self.original_tokens == 0:
            return 0.0
        return ((self.original_tokens - self.final_tokens) / self.original_tokens) * 100


class _MediaPick(NamedTuple):
    """One media item chosen for eviction, plus the words for its hint.

    Everything that distinguishes the eviction reasons lives in ``subject`` and
    ``reason``; the mechanics below them are identical for all of them.
    """

    msg_idx: int
    item_idx: int
    item: dict[str, Any]
    in_mm: bool
    subject: str
    reason: str


#: Marker of the JSON placeholder that replaces an archived message in place.
ARCHIVED_REF_TYPE = "archived_ref"

#: Key the retrieval tools put in their own answers so compaction can recognise
#: them. Deliberately NOT a tool-name match: the tool names are built from the
#: server name in plugins.yaml, so renaming the server there would silently
#: switch the exemption off and bring the retrieval loop back. The answer
#: identifying itself survives any renaming.
RETRIEVAL_MARKER = "retrieval_result"

#: Key a tool puts in its own answer to say how to fetch that answer again (the skills plugin: the call that
#: reads the skill). A stored result's placeholder carries it on, so the agent sees what it lost and how to get it
#: back without paging through the store. The answer identifies itself, as with RETRIEVAL_MARKER.
REREAD_KEY = "reread"

#: Marker of the placeholder Layer 1 leaves where a tool result was externalised.
TOOL_RESULT_REF_TYPE = "tool_result_ref"

#: Heading of the restoration-block section that explains those placeholders.
#: The placeholder itself names no way back, so the hook shows the section as
#: soon as the first one exists (hooks_engineer.py, restoration block).
TOOL_RESULTS_SECTION = "## Tool Results"

#: Marker of the single breadcrumb Pre-Layer P leaves after removing messages.
#: Without it a bulk removal is invisible to the agent, which is the "no
#: silent drift" invariant applied to the context: a self-healing step nobody
#: can see is indistinguishable from one that never happened.
PRUNE_NOTICE_TYPE = "pruned_notice"

#: What the summarizing model is shown, what may come back, and how short that
#: has to be to be a summary at all.
SUMMARY_INPUT_CHARS = 60_000
SUMMARY_CHARS = 1_200
SUMMARY_MAX_SHARE = 0.5
#: All the summaries of one round together, well short of the hook's budget,
#: and the least that is worth starting a call with.
SUMMARY_ROUND_S = 20.0
SUMMARY_MIN_CALL_S = 1.0

#: The session every caller lands in that brought no session id of its own.
#: Named rather than spelled out four times, because it is the one value whose
#: appearance means "someone forgot" and not "someone chose".
_SHARED_SESSION_ID = "default"
