"""The reply an agent suggests to its user: written by the model itself, at the end of its answer.

An agent with ``agent_config.reply_suggestion`` on is told (INSTRUCTION, at the end of its system
prompt) to close an answer that waits for the user with ``<suggested_reply>...</suggested_reply>``.
The LLM call takes that tag off the answer before anything reads it -- the history, the session
file, the hooks, every event -- and hands the reply on as ``reply_suggestion`` on the run's final
event; the chat puts it into the empty input, where Tab takes it. No call of its own: a few output
tokens of the call that answers anyway.

Only a tag at the very end counts. An answer that only names the tag (the agent working on this
very file) keeps it -- unless it ends on it.
"""
from __future__ import annotations

import re
from typing import Any, Optional

OPEN, CLOSE = "<suggested_reply>", "</suggested_reply>"

INSTRUCTION = (
    "When your answer ends by asking the user something -- a confirmation, a choice, a short piece "
    f"of information -- end it with {OPEN}the reply they will most likely give{CLOSE}: in their "
    "language, in the words they would type, at most one line, and nothing after it. When you do "
    "not wait for an answer from them, leave it out. The tag is taken off before they see your "
    "answer; they can take the reply with one key."
)

#: A complete tag at the end of what it is matched on (from the last opening tag), whitespace after it allowed.
_TRAILING = re.compile(re.escape(OPEN) + r"((?:(?!" + re.escape(CLOSE) + r").)*)" + re.escape(CLOSE) + r"\s*\Z", re.DOTALL)

#: The answer was cut off (the output cap, a stream that ended early): an opened tag may lack its end.
_CUT = ("length", "incomplete_stream")

#: The tag as a model writes it in the parameter syntax of its own tool-call format
#: (``<parameter name="suggested_reply">yes</｜DSML｜ parameter>``), at the end of the answer.
_PARAMETER_OPEN = r'<[^<>]{0,40}?parameter\s+name="suggested_reply"[^<>]*>'
_AS_PARAMETER = re.compile(_PARAMETER_OPEN + r'([^<]*)</[^<>]*parameter>(\s*)\Z')
#: That form opened and not followed by anything else (yet): a streaming answer may still end on it.
_PARAMETER_PENDING = re.compile(r'<[^<>]{0,40}?parameter\s+name="suggested_reply"'
                                r'(?:[^<>]*\Z|[^<>]*>[^<]*(?:<(?:/[^<>]*>?)?)?\s*\Z)')
#: How the parameter form begins, for an answer that ends on the beginning of one.
_PARAMETER_STARTS = ('<parameter name="suggested_reply">', '<｜DSML｜parameter name="suggested_reply">')


def enabled(agent_config: Any) -> bool:
    """Whether the agent suggests replies (agent_config may be None, or absent on a test stand-in)."""
    return bool(getattr(agent_config, "reply_suggestion", False))


def split(text: str, finish_reason: Optional[str] = None) -> tuple[str, Optional[str]]:
    """The answer without its trailing tag, and the reply in it (None: none, or an empty one). Several
    in a row all come off; the reply is the last one's.

    An answer cut off inside the tag loses the opened tag too, with no reply: half a reply is no
    suggestion, and the tag must not reach the user. Only on a cut -- an answer that merely ends
    on a mention of the opening tag is left alone.
    """
    text = _AS_PARAMETER.sub(lambda m: f"{OPEN}{m.group(1)}{CLOSE}{m.group(2)}", text)
    end = len(text)
    if finish_reason in _CUT:
        opened = _opened_at(text)
        # A beginning of the tag ("<s") may be anything else the answer was cut in: the tag's only after another
        # tag, or with enough of it there.
        if (text.startswith(("<sugg", "<parameter", "<｜DSML"), opened) or _PARAMETER_PENDING.match(text, opened)
                or _tags_from(text, opened) < opened):
            end = opened
    start = _tags_from(text, end)
    if start == len(text):
        return text, None
    match = _TRAILING.match(text, text.rfind(OPEN)) if end == len(text) else None
    return text[:start].rstrip(), (" ".join(match.group(1).split()) or None) if match else None


def _tags_from(text: str, end: int) -> int:
    """Where the complete tags that *text* up to *end* ends on start (*end*: there are none)."""
    while True:
        # From the LAST opening tag: one named earlier in the answer must not reach to the end's closing tag
        # and take the text in between along.
        start = text.rfind(OPEN, 0, end)
        if start < 0 or not _TRAILING.match(text, start, end):
            return end
        end = start


def _opened_at(text: str) -> int:
    """Where a tag starts that *text* ends inside of, its opening tag maybe unfinished (len(text): none)."""
    start = text.rfind(OPEN)
    if start >= 0 and CLOSE not in text[start:]:
        return start
    # The tag in the parameter syntax of a model's tool-call format (_AS_PARAMETER), nothing after it.
    name = text.rfind('name="suggested_reply"')
    if name >= 0:
        start = text.rfind("<", 0, name)
        if start >= 0 and _PARAMETER_PENDING.match(text, start):
            return start
    # The answer ends on the beginning of an opening tag ("<sugg"): it may become one.
    for length in range(min(max(map(len, (OPEN, *_PARAMETER_STARTS))) - 1, len(text)), 0, -1):
        if any(opening.startswith(text[-length:]) for opening in (OPEN, *_PARAMETER_STARTS)):
            return len(text) - length
    return len(text)


def _held_from(text: str) -> int:
    """Where the part of a streaming answer starts that may still turn into the trailing tag."""
    # Complete tags right before it are still the trailing ones.
    return _tags_from(text, _opened_at(text))


class StreamFilter:
    """Holds back the streamed part of an answer that may be the tag.

    Looks at the answer alone, built from the deltas: a client may put the call's thinking in front
    of it in ``accumulated`` (the Anthropic client does), which must neither be cut into the deltas
    nor be searched for the tag. ``accumulated`` loses only the held tail, so each delta let through
    still continues the ``accumulated`` of the last one. A held part that turns out to be text (a
    ``<b>``, a mention followed by more) goes out with the next delta; one still held at the end
    reaches the user with the whole answer (thinking_complete), as the chat draws it then.
    """

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        """The call started over: the stream's text starts from nothing again."""
        self.text, self.sent = "", 0

    def delta(self, event: dict) -> Optional[dict]:
        """The thinking_delta event to send in place of *event*, or None when all of it is held."""
        delta, accumulated = event.get("delta"), event.get("accumulated")
        if not isinstance(delta, str) or not isinstance(accumulated, str):
            return event
        self.text += delta
        upto = max(_held_from(self.text), self.sent)
        if upto <= self.sent:
            return None
        held = len(self.text) - upto
        out = {**event, "delta": self.text[self.sent:upto],
               "accumulated": accumulated[:len(accumulated) - held] if held else accumulated}
        self.sent = upto
        return out
