"""Text sanitization utilities for LLM-safe content processing."""

import logging
import re
from typing import Optional, Union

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
