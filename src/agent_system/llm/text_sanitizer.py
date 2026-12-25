"""Text sanitization utilities for LLM-safe content processing."""

import logging
import re
from typing import Any, Optional, Union

logger = logging.getLogger(__name__)

#: What shows nothing and can hide text from a reader or a search: controls (not tab and line ends), DEL and C1,
#: zero-width space, direction marks, BOM, noncharacters, and the tag characters that smuggle ASCII.
_INVISIBLE = re.compile(
    r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F-\x9F\u200B\u200E\u200F\u202A-\u202E\u2060-\u2069\uFEFF\uFFFE\uFFFF"
    r"\U000E0000-\U000E007F]")
#: ZWNJ and ZWJ are spelling beside a letter outside ASCII or an emoji: Persian, Hindi, a Persian ending on a Latin
#: word. Between ASCII, at an edge or beside the bars of a chat marker (U+FF5C, U+2581) they spell nothing, but split a
#: word or the marker for whoever searches the text; and three in a row are no spelling but a text hidden in bits.
_LOOSE_JOINERS = re.compile(
    r"[\u200C\u200D]{3,}|(?<![^\x00-\x7F\uFF5C\u2581])[\u200C\u200D]+(?![^\x00-\x7F\uFF5C\u2581])")


def sanitize_for_llm(text: Optional[Union[str, bytes]]) -> str:
    """*text* without what no reader sees and no provider takes; "" for None and for what cannot be read as text.

    Everything visible stays exactly as it is spelled, whitespace and line ends included: the model writes back what
    it read (an edit's oldString, a file name), and a normalized copy would match nothing.
    """
    if not text:
        return ""
    if isinstance(text, bytes):
        text = text.decode('utf-8', errors='ignore')
    try:
        text = text.encode('utf-8', errors='ignore').decode('utf-8')  # lone surrogates: no provider takes them
        return _LOOSE_JOINERS.sub('', _INVISIBLE.sub('', text))
    except Exception as e:
        logger.warning("Text sanitization failed completely, returning empty string: %s", e)
        return ""


def sanitize_json_content(content: str) -> str:
    """``sanitize_for_llm`` for a text that is JSON-encoded afterwards: ``json.dumps`` escapes the rest."""
    content = sanitize_for_llm(content)

    return content


#: Half a character: what a text cut at UTF-16 units, or a broken JSON escape, leaves of an emoji.
_HALF = re.compile("[\ud800-\udfff]")


def whole_characters(value: Any) -> Any:
    """*value*, a text or lists and objects of texts, with the halves of a character put together and a lone half as
    U+FFFD: nothing that writes UTF-8 (a session file, a request, an event stream) takes a half."""
    if isinstance(value, str):
        return value.encode("utf-16", "surrogatepass").decode("utf-16", "replace") if _HALF.search(value) else value
    if isinstance(value, list):
        return [whole_characters(item) for item in value]
    if isinstance(value, dict):
        return {whole_characters(key): whole_characters(item) for key, item in value.items()}
    return value


class WholeCharacterStream:
    """The events of one streamed model call with whole characters only.

    A gateway that cuts text at UTF-16 units sends an emoji as two deltas, half of it in each. A half at the end of a
    delta waits for the next one; what still waits at the end is a lone half, U+FFFD in the whole answer. Only the
    delta is looked at: ``accumulated``, the answer so far, comes along with every one of them.
    """

    def __init__(self) -> None:
        self._reset()

    def _reset(self) -> None:
        self._waiting: dict[str, str] = {}      # the kind of delta -> the first half at the end of its last one
        self._answer: Optional[str] = None      # the answer so far, once a half was in it; None: as it comes

    def event(self, event: dict) -> Optional[dict]:
        """What to send in place of *event*; None for a delta that is held back whole."""
        kind, delta = event.get("type"), event.get("delta")
        if kind == "reasoning_reset":           # the call starts over
            self._reset()
        elif kind == "thinking_complete":
            return {**event, "assistant": whole_characters(event.get("assistant"))}
        elif isinstance(delta, str) and (self._waiting.get(kind) or self._answer is not None or _HALF.search(delta)):
            return self._joined(event, kind, delta)
        return event

    def _joined(self, event: dict, kind: Any, delta: str) -> Optional[dict]:
        text = self._waiting.pop(kind, "") + delta
        if "\ud800" <= text[-1:] <= "\udbff":
            text, self._waiting[kind] = text[:-1], text[-1]
        out = {**event, "delta": whole_characters(text)}
        if isinstance(event.get("accumulated"), str):
            if self._answer is None:
                self._answer = event["accumulated"][:-len(delta)]
            out["accumulated"] = self._answer = self._answer + out["delta"]
        return out if out["delta"] else None
