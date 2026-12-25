"""Gemini refuses a request of more than 100 MB: the attachments of the oldest turns leave one that is larger."""
from __future__ import annotations

import json
import logging
import math
from typing import Any

__all__ = ["within_the_limit"]

logger = logging.getLogger(__name__)

_MAX_BYTES = 100 * 2 ** 20
#: Attachments leave in steps of this size: between two steps every request begins like the one before.
_STEP_BYTES = 20 * 2 ** 20
#: The latest contents keep their attachments: they are what the model is asked about.
_KEPT = 2


def _part_bytes(part: dict[str, Any]) -> int:
    if "inlineData" in part:
        return len(part["inlineData"]["data"])
    if "text" in part:
        return len(part["text"].encode("utf-8", "replace"))
    return len(json.dumps(part))


def within_the_limit(contents: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """*contents*, with a note in the place of each attachment that had to go."""
    size = sum(_part_bytes(part) for content in contents for part in content["parts"])
    if size <= _MAX_BYTES:
        return contents
    surplus = math.ceil((size - _MAX_BYTES) / _STEP_BYTES) * _STEP_BYTES
    removed, compacted = 0, []
    for position, content in enumerate(contents):
        parts = []
        for part in content["parts"]:
            if "inlineData" in part and position < len(contents) - _KEPT and removed < surplus:
                mime, length = part["inlineData"]["mimeType"], len(part["inlineData"]["data"])
                part = {"text": f"[{mime.split('/')[0].title()} removed: {mime}, {length / 1024:.0f}KB - compacted to "
                                f"reduce request size]"}
                removed += length
            parts.append(part)
        compacted.append({**content, "parts": parts})
    logger.warning("A request of %.1f MB is over Gemini's limit of %.1f MB: %.1f MB of attachments left out",
                   size / 2 ** 20, _MAX_BYTES / 2 ** 20, removed / 2 ** 20)
    return compacted
