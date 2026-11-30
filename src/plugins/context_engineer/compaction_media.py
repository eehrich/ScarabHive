"""Media compaction primitives and passes (`MediaCompaction` mixin)."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Iterator

from agent_system.llm.token_utils import (
    estimate_content_tokens,
    estimate_media_tokens,
    inline_payload,
)
from agent_system.paths import resolve_data_path
from agent_system.utils.multimodal_tool_content import extract_inline_media, frozen_media

from .compaction_config import (
    _SHARED_SESSION_ID,
    _TRIAL,
    CompactionResult,
    _MediaPick,
)
from .compaction_messages import (
    _arrival_indices,
    _request_user_indices,
    estimate_messages_tokens,
)

if TYPE_CHECKING:
    from .compaction import LayeredCompactionStrategy

logger = logging.getLogger(__name__)

#: Media item types that can appear in a message's ``content`` list.
_MEDIA_TYPES = ("image", "image_url", "audio", "video")

#: What a hint CALLS each of them. Not ``type.title()``: that spells
#: ``image_url`` as "Image_Url", a word the model has never seen, and it raises
#: outright on an item whose ``type`` is not a string — which
#: ``multimodal_content`` does not promise.
_MEDIA_SUBJECTS = {"image": "Image", "image_url": "Image",
                   "audio": "Audio", "video": "Video"}


class MediaCompaction:
    """Media byte/hash estimation, disk storage, eviction, dedup, Pre-Layer M/B, and L1 multimodal compaction."""

    def _add_media_hint_to_content(
        self: LayeredCompactionStrategy,
        msg: dict[str, Any],
        hint_text: str,
    ) -> None:
        """Add a media compaction hint to a message's content.

        For user/assistant messages with list content, appends a text item.
        For tool messages with string content, appends hint after the JSON.

        Args:
            msg: Message dict to modify
            hint_text: Hint text to add (e.g., "[Audio removed. read(ref=...)]")
        """
        content = msg.get("content")
        role = msg.get("role", "")

        if isinstance(content, list):
            # List content (user/assistant) - append text item
            content.append({"type": "text", "text": hint_text})
        elif isinstance(content, str):
            # String content (tool messages) - append to JSON or plain text
            if role == "tool":
                # Try to inject into JSON, otherwise append as text
                try:
                    data = json.loads(content)
                    if isinstance(data, dict):
                        # APPEND, never assign: one tool result routinely carries
                        # several attachments, and each gets its own hint through
                        # here. Assigning let the last one silently delete every
                        # earlier hint, so a removed attachment left no trace at
                        # all — the plain-text branch below always appended.
                        previous = data.get("_media_compacted")
                        data["_media_compacted"] = (
                            f"{previous}\n{hint_text}" if previous else hint_text)
                        msg["content"] = json.dumps(data, ensure_ascii=False)
                    else:
                        # Non-dict JSON, append as suffix
                        msg["content"] = content + f"\n\n{hint_text}"
                except (json.JSONDecodeError, TypeError):
                    # Plain text, append
                    msg["content"] = content + f"\n\n{hint_text}"
            else:
                # Other roles - append as text
                msg["content"] = content + f"\n\n{hint_text}"
        elif content is None:
            # No content yet - create it
            msg["content"] = hint_text

    def _estimate_request_bytes(self: LayeredCompactionStrategy, messages: list[dict[str, Any]]) -> int:
        """Estimate the total request size in bytes.

        This is important for providers like Gemini that have byte-size limits (100MB).

        Args:
            messages: Conversation messages

        Returns:
            Estimated size in bytes
        """
        total_bytes = 0

        for msg in messages:
            # Estimate JSON overhead for message structure
            role = msg.get("role", "")
            total_bytes += len(role) + 20  # role + JSON structure

            content = msg.get("content")
            if isinstance(content, str):
                total_bytes += len(content.encode("utf-8"))
            elif isinstance(content, list):
                for item in content:
                    if isinstance(item, dict):
                        # Text content
                        if item.get("type") == "text":
                            text = item.get("text", "")
                            total_bytes += len(text.encode("utf-8")) if isinstance(text, str) else 0

                        # Inline media - check various formats
                        elif item.get("type") in _MEDIA_TYPES:
                            total_bytes += self._estimate_item_bytes(item)

            # Tool calls
            tool_calls = msg.get("tool_calls", [])
            if tool_calls:
                total_bytes += len(json.dumps(tool_calls))

            # Multimodal content in tool responses (may have inline data or file paths)
            multimodal_content = msg.get("multimodal_content", [])
            if multimodal_content:
                for mm_item in multimodal_content:
                    if isinstance(mm_item, dict):
                        # Use _estimate_item_bytes which handles both inline data and file paths
                        total_bytes += self._estimate_item_bytes(mm_item)

        return total_bytes

    def _media_past_cap(self: LayeredCompactionStrategy, messages: list[dict[str, Any]]) -> bool:
        """More evictable pictures than always_compact_media_max, and Pre-Layer M can
        take some: without it (keep_last 0, or no message over keep_last) forcing
        the run took nothing out and let the layers past the gate."""
        cap, keep_last = self.config.always_compact_media_max, self.config.always_compact_media_keep_last
        if cap <= 0 or keep_last <= 0:
            return False
        items, with_media = self._evictable_media(messages)
        return len(items) > cap and len(with_media) > keep_last

    async def _apply_media_passes(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
        bytes_exceeded: bool,
        media_event: str | None,
    ) -> None:
        """Pre-Layer M, the duplicates, the event pass and Pre-Layer B."""
        # Pre-Layer M: Always compact media (keep last N), whatever the token count
        # This is the most aggressive media compaction, runs first if enabled
        if self.config.always_compact_media_keep_last > 0:
            await self._compact_media_always(result)
            # Mark that always-compact media was applied (shown as "M" in UI)
            if result.media_always_compacted > 0 and "M" not in result.layers_applied:
                result.layers_applied.append("M")

        # Pre-Layer: Media deduplication (if enabled)
        # This is independent of token thresholds - duplicates waste space regardless
        if self.config.deduplicate_media:
            await self._deduplicate_media(result)

        # Pre-Layer: Event-triggered media compaction
        # Compact all media if configured to do so on user message or final response
        if media_event:
            await self._compact_media_after_event(result, trigger=media_event)

        # If byte size is the issue, compact media aggressively
        # Keep media only in the last 2 messages (of any role), evict the large
        # items (10 KB and up) in all others. Measured again: request_bytes is
        # from before the passes above, and when they already brought the
        # request under the limit, this one took every large item outside the
        # last two messages for nothing.
        bytes_exceeded = bytes_exceeded and (
            self._estimate_request_bytes(result.modified_messages)
            > self.config.max_request_bytes)
        if bytes_exceeded:
            await self._compact_media_for_byte_limit(result)
            # Mark that size-limit compaction was applied (shown as "B" in UI)
            if "B" not in result.layers_applied:
                result.layers_applied.append("B")

    def _compute_media_hash(self: LayeredCompactionStrategy, item: dict[str, Any]) -> str | None:
        """Identity of a media item, for duplicate detection.

        A path identifies a file; everything else is identified by its actual
        payload, pulled out by the ONE shared extractor
        (`extract_inline_media`) that also feeds `_store_inline_media`.

        This used to be a fourth hand-written format reader and recognised
        exactly one of the five wire shapes — the OpenAI data URL. Anthropic
        `source.data`, Gemini `inline_data`, `audio_url` and `video_url` all
        hashed to None, so deduplication silently never fired for them: the
        same 40 MB image twice in a conversation stayed twice in the request.

        It also hashed only the first 1000 base64 characters. Two different
        videos sharing a prefix (container header plus metadata) compared
        equal, and one of them was dropped as a duplicate. Hashing the full
        payload costs a hash over bytes we already hold in memory.

        Args:
            item: Media item dict (from multimodal_content or content list)

        Returns:
            Hash string or None if the item carries neither path nor payload
        """
        file_path = item.get("path", "")
        if file_path:
            normalized = os.path.normpath(file_path)
            return hashlib.md5(normalized.encode(), usedforsecurity=False).hexdigest()[:16]

        try:
            raw_bytes, _, _ = extract_inline_media(item)
        except ValueError:
            # The extractor deliberately raises on a corrupt payload rather
            # than pretending there is no media. Identity is a different
            # question: an item we cannot decode is simply not provably equal
            # to anything, so it must not be merged with another one — and it
            # must not take the whole compaction down either.
            logger.debug("Media item has an undecodable payload, not hashable")
            return None

        if raw_bytes:
            return hashlib.md5(raw_bytes, usedforsecurity=False).hexdigest()[:16]

        return None

    def _get_media_filename(self: LayeredCompactionStrategy, item: dict[str, Any]) -> str:
        """Extract original filename from media item.

        Args:
            item: Media item dict

        Returns:
            Filename string or 'unknown'
        """
        file_path = item.get("path", "")
        if file_path:
            return os.path.basename(file_path)

        # Try name field
        name = item.get("name", "")
        if name:
            return name

        # Try to extract from description
        desc = item.get("description", "")
        if desc:
            return desc[:50]  # Use first 50 chars of description

        return "unknown"

    def _iter_media(
        self: LayeredCompactionStrategy,
        messages: list[dict[str, Any]],
        *,
        mm_types: tuple[str, ...] | None = None,
    ) -> Iterator[tuple[int, int, dict[str, Any], bool]]:
        """Every media item in the conversation — both storage places, one walk.

        Yields ``(msg_idx, item_idx, item, in_mm)``. ``in_mm`` is not decoration:
        it decides HOW the item leaves later, and the two ways are genuinely
        different (see ``_evict_media``).

        ``mm_types=None`` means every dict in ``multimodal_content`` counts.
        That is what three of the four selections want, because a tool
        attachment carries no dependable ``type`` — only the always-compact rule
        narrows it, and it says so.
        """
        for msg_idx, msg in enumerate(messages):
            content = msg.get("content")
            if isinstance(content, list):
                for item_idx, item in enumerate(content):
                    if isinstance(item, dict) and item.get("type", "") in _MEDIA_TYPES:
                        yield msg_idx, item_idx, item, False

            mm_content = msg.get("multimodal_content")
            if isinstance(mm_content, list):
                for item_idx, item in enumerate(mm_content):
                    if not isinstance(item, dict):
                        continue
                    if mm_types is None or item.get("type", "") in mm_types:
                        yield msg_idx, item_idx, item, True

    def _media_subject(
        self: LayeredCompactionStrategy,
        item: dict[str, Any],
        with_filename: bool = True,
    ) -> str:
        """What a hint calls the item it replaces (see ``_MEDIA_SUBJECTS``)."""
        subject = _MEDIA_SUBJECTS.get(str(item.get("type", "")), "Media")
        if with_filename:
            return f"{subject} '{self._get_media_filename(item)}'"
        return subject

    def _media_hint(
        self: LayeredCompactionStrategy,
        subject: str,
        reason: str,
        path: str,
        *,
        unrecoverable: str = "",
    ) -> str:
        """The ONE place a model-facing media hint is written.

        The path stays in DOUBLE QUOTES because that is literally what the model
        copies into ``read(ref="…")``. Every eviction path used to spell this
        out for itself, which is how eleven of these hints kept pointing at
        ``recall(query=…)`` long after that tool was deleted — a dead
        instruction handed over at the exact moment the bytes left the context.
        """
        if path:
            return f'[{subject} {reason} read(ref="{path}") loads it again.]'
        return unrecoverable or f"[{subject} {reason}]"

    def _can_evict(self: LayeredCompactionStrategy, item: dict[str, Any], in_mm: bool) -> bool:
        """Whether eviction takes anything out. A content item with no path and
        no bytes -- an image by remote URL -- has nothing to store, and its hint
        would replace the only address it has (Layer 1 keeps these too)."""
        return in_mm or bool(item.get("path")) or bool(self._estimate_item_bytes(item))

    async def _evict_media(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
        picks: list[_MediaPick],
        *,
        store: bool = False,
        count_bytes: bool = True,
    ) -> int:
        """Throw the picked media out and leave exactly one hint per item.

        The ONE eviction. Everything above it only decides WHICH items go. The
        asymmetry between the two storage places is real and lives here:

        * ``content`` item → REPLACED in place by a ``{"type": "text"}`` item,
          because a content list is positional and the model reads it in order.
        * ``multimodal_content`` item → DELETED, hint appended to the content,
          because that list is re-encoded verbatim at call time and has no slot
          for prose.

        ``store`` saves an inline payload to disk first, but only for content
        items — a ``multimodal_content`` item already IS a file reference. An
        item that ends up with no address gets a hint WITHOUT a ``read(...)``
        suffix: dedup used to substitute the literal "N/A" there, handing the
        model ``read(ref="N/A")`` — the dead instruction ``_media_hint`` exists
        to prevent, and ``read(ref="")`` for an item carrying an empty path.

        Returns the number of items evicted; ``tokens_saved`` and (unless
        ``count_bytes`` is off) ``media_bytes_saved`` are booked here. The
        per-reason counter stays with the caller — one of them assigns where the
        others add, and that difference is load-bearing in ``_finalize``.
        """
        messages = result.modified_messages
        mm_removals: dict[int, list[tuple[int, str]]] = defaultdict(list)
        evicted = 0

        for msg_idx, item_idx, item, in_mm, subject, reason in picks:
            path = item.get("path", "")
            if not self._can_evict(item, in_mm):
                continue
            if store and not in_mm and not path:
                source = item.get("source", {})
                item_type = item.get("type", "")
                media_type = (source.get("media_type", item_type)
                              if isinstance(source, dict) else item_type)
                # Off the event loop: this base64-decodes and writes a file, and
                # the byte-limit caller arrives with dozens of items at 90 MB.
                path = await asyncio.to_thread(
                    self._store_inline_media,
                    item, str(media_type), self._current_session_id) or path

            hint = self._media_hint(subject, reason, path)

            if in_mm:
                mm_removals[msg_idx].append((item_idx, hint))
            else:
                messages[msg_idx]["content"][item_idx] = {"type": "text", "text": hint}

            evicted += 1
            result.tokens_saved += estimate_media_tokens(item)
            if count_bytes:
                result.media_bytes_saved += self._estimate_item_bytes(item)
            logger.debug("Evicted media: %s", hint)

        # Delete from the tail forwards so the lower indices stay valid.
        for msg_idx, removals in mm_removals.items():
            msg = messages[msg_idx]
            mm_list = msg.get("multimodal_content", [])
            for item_idx, hint in sorted(removals, key=lambda x: x[0], reverse=True):
                # Every index came from enumerating THIS list, nothing shrinks it
                # between selection and here, and the descending order keeps the
                # lower ones valid — so a miss is impossible, not merely unlikely.
                # It used to be skipped silently, which would have left three
                # counters claiming an eviction that never happened.
                assert item_idx < len(mm_list), (
                    f"multimodal_content shrank under the eviction: index "
                    f"{item_idx} of {len(mm_list)} in message {msg_idx}")
                del mm_list[item_idx]
                self._add_media_hint_to_content(msg, hint)

        return evicted

    async def _deduplicate_media(self: LayeredCompactionStrategy, result: CompactionResult) -> None:
        """Selection: the same bytes twice — every occurrence but the newest goes.

        Nothing is written to disk here, and that is deliberate: the payload is
        still in the conversation a few messages further down.

        The newest stays although the older copy would be the cache-friendly
        one: evicting the newer writes the hint at the end, while evicting the
        older rewrites the prompt from that message on. Keeping the older was
        built and measured wrong twice. Layer 1 keeps media only on the newest
        tool results and in the last user message, so in the same run it took
        the older copy too and neither was left. And a path item is identified
        by its path, not its bytes: a tool that renders again to the same file
        had its new render hidden behind "shown earlier" — while the old slot,
        read from disk at call time, carried the new bytes anyway.
        """
        if not self.config.deduplicate_media:
            return

        by_hash: dict[str, list[tuple[int, int, dict[str, Any], bool]]] = defaultdict(list)
        for found in self._iter_media(result.modified_messages):
            media_hash = self._compute_media_hash(found[2])
            if media_hash:
                by_hash[media_hash].append(found)

        picks = [
            _MediaPick(msg_idx, item_idx, item, in_mm, self._media_subject(item),
                       "- duplicate compacted. Newer version exists later in "
                       "conversation.")
            for occurrences in by_hash.values() if len(occurrences) > 1
            # Ascending by message index, so the LAST one is the newest.
            for msg_idx, item_idx, item, in_mm in sorted(occurrences,
                                                         key=lambda o: o[0])[:-1]
        ]

        result.media_deduplicated += await self._evict_media(
            result, picks, count_bytes=False)

        if result.media_deduplicated > 0:
            result.final_tokens = estimate_messages_tokens(result.modified_messages)
            if not _TRIAL.get():
                logger.info(f"Media deduplication: {result.media_deduplicated} duplicates compacted")

    def _store_inline_media(
        self: LayeredCompactionStrategy,
        item: dict[str, Any],
        media_type: str,
        session_id: str,
    ) -> str | None:
        """Store inline base64 media to disk before compaction.

        Args:
            item: Media item with various formats:
                - source.data (Anthropic/Gemini format)
                - image_url.url (OpenAI format)
                - inline_data.data (Gemini native format)
                - audio_url (data URL format)
            media_type: MIME type (e.g., "audio/flac", "image/png")
            session_id: Session ID for organization

        Returns:
            File path if stored successfully, None if media_store not available or failed
        """
        if not self.media_store or not self.config.store_media_before_compaction or _TRIAL.get():
            return None

        # media_store_max_files is a PER-SESSION quota, so everyone who arrives
        # without a session id shares one pot and evicts each other's files.
        # Once per strategy is enough to find the caller; per item would be
        # dozens of lines in a single byte-limit compaction.
        if session_id == _SHARED_SESSION_ID and not self._warned_shared_session:
            self._warned_shared_session = True
            logger.warning(
                "Storing media under the shared '%s' session — no session id "
                "reached the compaction, so this run shares one per-session "
                "file quota with every other such caller", _SHARED_SESSION_ID)

        try:
            # ONE extractor for every wire shape, shared with media_ops:
            # agent_system.utils.multimodal_tool_content.extract_inline_media.
            # This used to be four hand-written format branches here, and they
            # were one short — `video_url` was missing, so inline video was
            # evicted without ever being stored and could not be restored.
            raw_bytes, mime, source_name = extract_inline_media(item)
            if raw_bytes is None:
                # Kept for the diagnostic, not for the outcome: without it the
                # encode below raises and the outer handler returns None too.
                # A mutation removing this stays green for exactly that reason.
                logger.debug(f"No inline data found in item with keys: {list(item.keys())}")
                return None

            # Raw bytes straight through: media_store.store() takes
            # `str | bytes` and b64decodes a string right back. Encoding
            # here would cost an encode, a decode and a 1.33x copy per
            # item — on the byte-limit path that is dozens of items at 90 MB.
            media_type = mime or media_type
            source_name = source_name or item.get("name")

            # Store the media
            stored_path = self.media_store.store(
                data=raw_bytes,
                media_type=media_type,
                session_id=session_id,
                source_name=source_name,
            )

            return stored_path

        except Exception as e:
            logger.warning(f"Failed to store inline media: {e}")
            return None

    async def _compact_media_for_byte_limit(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
        keep_last_n: int = 2,
    ) -> None:
        """Aggressively compact media to reduce request byte size.

        This is called when the request size exceeds max_request_bytes (e.g., Gemini's 100MB limit).
        Compacts ALL media except in the last N messages.

        Args:
            result: CompactionResult to update
            keep_last_n: Number of recent messages to keep media for
        """
        messages = result.modified_messages
        if not messages:
            return

        # Selection: everything outside the last N messages, but only items big
        # enough to be part of the problem — a 2 KB thumbnail never blew a
        # 90 MB request, and evicting it costs a hint that is nearly as long.
        cutoff = max(0, len(messages) - keep_last_n)
        picks = []
        for msg_idx, item_idx, item, in_mm in self._iter_media(messages):
            if msg_idx >= cutoff:
                continue
            item_bytes = self._estimate_item_bytes(item)
            if item_bytes < 10000:
                continue
            picks.append(_MediaPick(
                msg_idx, item_idx, item, in_mm, self._media_subject(item),
                f"removed to reduce request size. Saved {item_bytes / 1024:.0f}KB."))

        bytes_before = result.media_bytes_saved
        # store=True like every other eviction: this one fires at 90 MB, i.e.
        # when the payload is at its largest, and used to drop inline data with
        # no copy on disk and a hint that could name no address.
        compacted_count = await self._evict_media(result, picks, store=True)

        if compacted_count > 0:
            result.final_tokens = estimate_messages_tokens(messages)
            result.media_compacted_after_event += compacted_count
            bytes_saved = result.media_bytes_saved - bytes_before
            logger.warning(
                f"Byte limit compaction: {compacted_count} media items compacted, "
                f"saved {bytes_saved / (1024*1024):.1f}MB"
            )

    def _estimate_item_bytes(self: LayeredCompactionStrategy, item: dict) -> int:
        """Estimate bytes for a single media item.

        Checks for inline data first, then falls back to file size if path exists.
        Returns base64-encoded size estimate (file_size * 4/3) for path-based items.
        Returns 0 for already-compacted items (they have no data).
        """
        # Skip already compacted items - they have no data
        if item.get("compacted"):
            return 0

        # Every wire shape, through the reader the token estimate uses. The
        # hand-written branches here missed a dict inline_data (it counted as
        # len(dict) = 2 bytes), video_url and a string image_url, so the
        # request-size gate could not see those payloads at all.
        payload = inline_payload(item)
        if payload is not None:
            return payload[0]

        # A bare payload on the item itself: older entries and hand-built items.
        for field_name in ("data", "inline_data", "content"):
            field_data = item.get(field_name)
            if isinstance(field_data, (str, bytes)) and field_data:
                return len(field_data)

        # A path: what the request encodes, in the encoder's order -- the bytes
        # its tool returned while frozen (the file may since be moved or
        # rewritten), else the file. Counted from disk alone, a moved file was 0.
        frozen = frozen_media(item)
        if frozen is not None:
            return int(len(frozen) * 4 / 3)
        file_path = str(resolve_data_path(item.get("path", ""))) if item.get("path") else ""
        if file_path and os.path.isfile(file_path):
            try:
                file_size = os.path.getsize(file_path)
                # Base64 encoding increases size by ~33%
                return int(file_size * 4 / 3)
            except (OSError, IOError):
                pass

        return 0

    async def _compact_media_after_event(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
        trigger: str = "user_message",
    ) -> None:
        """Compact all media items except those in the most recent message
        (and, on a user message, the request and what the model has not seen).

        This is triggered by config options:
        - compact_media_after_user_message: When a new user message arrives
        - compact_media_after_final_response: When agent sends final response

        Args:
            result: CompactionResult to update
            trigger: What triggered this compaction ('user_message' or 'final_response')
        """
        messages = result.modified_messages
        if not messages:
            return

        # Selection: everything but the newest message — and, while the turn
        # runs, the request the agent loop's notes may follow. After the final
        # response the request is done with.
        keep = {len(messages) - 1}
        if trigger == "user_message":
            keep.update(_request_user_indices(messages))
            # and what the model has not seen yet: tool_preload's results sit
            # behind the person's message, and of two preloaded images the
            # first went before the model ever saw it.
            keep.update(_arrival_indices(messages))
        picks = []
        for msg_idx, item_idx, item, in_mm in self._iter_media(messages):
            if msg_idx in keep:
                continue
            if item.get("compacted") and not in_mm:
                continue  # already a placeholder
            picks.append(_MediaPick(
                msg_idx, item_idx, item, in_mm,
                # The content variant names no file and never has — its hint
                # sits in the reading order right where the item was, so the
                # position already says which one went.
                self._media_subject(item, with_filename=in_mm),
                f"removed after {trigger}."))

        result.media_compacted_after_event += await self._evict_media(
            result, picks, store=True)

        if result.media_compacted_after_event > 0:
            result.final_tokens = estimate_messages_tokens(messages)
        if result.media_compacted_after_event > 0 and not _TRIAL.get():
            logger.info(
                f"Media compaction after {trigger}: "
                f"{result.media_compacted_after_event} items compacted"
            )

    async def _compact_media_always(
        self: LayeredCompactionStrategy,
        result: CompactionResult,
    ) -> None:
        """Always compact media items, keeping only the last N messages with media
        and whatever arrived since the model's last answer.

        This runs regardless of token count and is controlled by
        config.always_compact_media_keep_last (0 = disabled).

        Unlike _compact_media_after_event, this keeps the last N messages that
        CONTAIN media, not just the last N messages overall.

        Args:
            result: CompactionResult to update
        """
        messages = result.modified_messages
        keep_count = self.config.always_compact_media_keep_last
        if not messages or keep_count <= 0:
            return

        found, with_media = self._evictable_media(messages)
        if len(with_media) <= keep_count:
            return

        # Past the limit, down to below it (always_compact_media_headroom).
        headroom = max(0, self.config.always_compact_media_headroom)
        # And whatever the model has not seen yet: parallel calls bring several images in one
        # round, and the pass kept only the newest — an agent asking for five previews at once
        # saw only one of them.
        protected = set(with_media[-max(1, keep_count - headroom):]) | set(_arrival_indices(messages))
        picks = [
            _MediaPick(msg_idx, item_idx, item, in_mm,
                       self._media_subject(item), "compacted.")
            for msg_idx, item_idx, item, in_mm in found
            if msg_idx not in protected
        ]

        compacted_count = await self._evict_media(result, picks, store=True)
        result.media_always_compacted = compacted_count
        if compacted_count > 0:
            result.final_tokens = estimate_messages_tokens(messages)

        if compacted_count > 0 and not _TRIAL.get():
            logger.info(
                f"Always-compact media: {compacted_count} items compacted, "
                f"{len(protected & set(with_media))} of {len(with_media)} messages with media kept "
                f"(keep_last={keep_count}, headroom={headroom})"
            )

    def _evictable_media(
        self: LayeredCompactionStrategy,
        messages: list[dict[str, Any]],
    ) -> tuple[list[tuple], list[int]]:
        """The media Pre-Layer M can take, and the messages that carry it.

        Selection: the last N messages that CARRY media keep theirs, the rest
        lose it. multimodal_content is narrowed to real media here, unlike
        everywhere else — this is the only rule that lets an item decide
        whether a whole MESSAGE counts as recent, so a stray attachment must
        not spend one of the N slots.
        Only what can be evicted counts: a message whose sole media is a
        remote URL never loses it, and counted it kept the window one over
        the limit, so every new image broke the cache again.
        """
        found = [(msg_idx, item_idx, item, in_mm)
                 for msg_idx, item_idx, item, in_mm
                 in self._iter_media(messages, mm_types=("image", "audio", "video"))
                 if self._can_evict(item, in_mm)]
        return found, sorted({msg_idx for msg_idx, _, _, _ in found})

    async def _compact_text_file_item(
        self: LayeredCompactionStrategy,
        item: dict[str, Any],
        result: CompactionResult,
        session_id: str,
    ) -> dict[str, Any] | None:
        """Externalise a large ``text_file`` content item to the tool-result store, or return None."""
        # An attached text file goes to the tool-result store. It used to
        # become a $VAR, which is gone; the store holds the same thing
        # (content, ref, summary) and its refs already work with list and
        # read, so this is one store instead of two rather than a new path.
        file_content = item.get("content", "")
        file_name = item.get("name") or "file"
        token_count = estimate_content_tokens(file_content)
        if token_count < self.config.tool_result_min_size or not file_content:
            return None
        # Content-derived key, so re-attaching the same file lands
        # on the same row instead of filling the store with copies.
        file_key = (
            f"file_{file_name}_"
            f"{hashlib.sha256(file_content.encode()).hexdigest()[:16]}"
        )
        reference = await self._store_and_reference(
            tool_call_id=file_key,
            tool_name=file_name,
            content=file_content,
            session_id=session_id,
            summary=" ".join(file_content.split())[:200],
        )
        ref_id = json.loads(reference).get("ref_id", "")
        hint = (
            f'[File "{file_name}" stored, {token_count} tokens. '
            f'read(ref="{ref_id}", find="...") for the parts you need.]'
        )
        result.tool_results_stored += 1
        result.tokens_saved += token_count - estimate_content_tokens(hint)
        logger.debug(f"Stored text_file '{file_name}' ({token_count} tokens) → {ref_id}")
        return {"type": "text", "text": hint}

    def _compact_inline_media_item(
        self: LayeredCompactionStrategy,
        item: dict[str, Any],
        result: CompactionResult,
        session_id: str,
    ) -> dict[str, Any] | None:
        """Evict a large inline media item (saving to disk first), or return None."""
        inline_tokens = estimate_media_tokens(item)
        # Only a payload: an image by remote URL costs as much, but
        # there is nothing to store, and the hint would lose the URL.
        if inline_tokens < self.config.tool_result_min_size or inline_payload(item) is None:
            return None
        subject = self._media_subject(item, with_filename=False)
        # Only steers the stored file's extension — _store_inline_media
        # re-derives the type from the payload it actually finds.
        source = item.get("source", {})
        media_type = (source.get("media_type", subject.lower())
                      if isinstance(source, dict) else subject.lower())

        item_bytes = self._estimate_item_bytes(item)
        stored_path = self._store_inline_media(item, media_type, session_id)

        replacement = {"type": "text", "text": self._media_hint(
            subject, "removed.", stored_path or "",
            # The advice used to be "use store_fact BEFORE
            # compaction" — read at the one moment compaction has
            # already happened. What is left to do is ask again.
            unrecoverable=(
                f"[{subject} removed - not recoverable. Ask for it "
                f"again if you still need it.]"),
        )}
        result.tokens_saved += inline_tokens
        result.media_compacted_after_event += 1
        result.media_bytes_saved += item_bytes
        logger.debug(
            f"Removed {subject.lower()} inline data: {inline_tokens:,} "
            f"tokens, {item_bytes / 1024:.0f}KB saved")
        return replacement

    async def _compact_multimodal_content(
        self: LayeredCompactionStrategy,
        content: list,
        result: CompactionResult,
        session_id: str = "default",
        preserve_media: bool = False,
    ) -> list:
        """Compact multimodal content by replacing large items with references.

        Handles:
        - text_file items: Move large content to the tool-result store
        - audio items: Replace large base64 data with [Audio removed] placeholder
        - image items: Replace large base64 data with [Image removed] placeholder

        Args:
            content: Multimodal content list (text, image, text_file, audio, etc.)
            result: CompactionResult to update tokens_saved
            session_id: Session ID for media storage
            preserve_media: If True, skip audio/image/video compaction (preserve media in last user msg)

        Returns:
            Compacted content list with large items replaced
        """
        compacted = []

        for item in content:
            if not isinstance(item, dict):
                compacted.append(item)
                continue

            item_type = item.get("type", "")
            replacement: dict[str, Any] | None = None
            if item_type == "text_file":
                replacement = await self._compact_text_file_item(item, result, session_id)
            elif item_type in _MEDIA_TYPES and not preserve_media:
                # Inline audio/image payloads: save to disk first, so the placeholder
                # can name an address instead of an apology. Skipped entirely when
                # preserve_media is set (the last user message keeps its media).
                replacement = self._compact_inline_media_item(item, result, session_id)

            compacted.append(replacement if replacement is not None else item)

        return compacted

    async def _compact_multimodal_content_items(
        self: LayeredCompactionStrategy,
        mm_content: list,
        result: CompactionResult,
        msg: dict[str, Any] | None = None,
    ) -> tuple[list, int]:
        """Compact multimodal_content items (file paths) by removing from list and adding hint to content.

        This handles MultimodalToolContent objects that reference files which will be
        base64-encoded at LLM call time. We compact by:
        1. Removing the item from multimodal_content
        2. Adding a text hint to the message content explaining how to restore

        Args:
            mm_content: List of MultimodalToolContent dicts with path, type, mime_type
            result: CompactionResult for tracking
            msg: Message dict to add hints to (if None, hints are not added)

        Returns:
            Tuple of (compacted list with large items removed, tokens saved)
        """
        compacted = []
        tokens_saved = 0
        hints_to_add: list[str] = []

        for item in mm_content:
            if not isinstance(item, dict):
                compacted.append(item)
                continue

            item_type = item.get("type", "")
            file_path = item.get("path", "")

            if not file_path:
                compacted.append(item)
                continue

            inline_tokens = estimate_media_tokens(item)

            if inline_tokens >= self.config.tool_result_min_size:
                # Compact large audio/image/video files
                # Estimate bytes for tracking (base64 encoded size)
                item_bytes = self._estimate_item_bytes(item)

                hints_to_add.append(self._media_hint(
                    self._media_subject(item, with_filename=False),
                    "compacted.", file_path))
                tokens_saved += inline_tokens

                # Track media compaction for UI
                result.media_compacted_after_event += 1
                result.media_bytes_saved += item_bytes

                if not _TRIAL.get():
                    logger.info(
                        f"Compacted {item_type} file: {inline_tokens:,} tokens, "
                        f"{item_bytes / 1024:.0f}KB saved (path: {file_path})")
                # Don't append to compacted - item is removed

            else:
                # Small enough to keep
                compacted.append(item)

        # Add hints to message content
        if msg is not None:
            for hint in hints_to_add:
                self._add_media_hint_to_content(msg, hint)

        return compacted, tokens_saved
