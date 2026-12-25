"""The agent's conversation as a CLI run gets it: one task text with its media, and which run goes on from it."""
from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from agent_system.llm.cache_key import strip_cache_breakpoints
from agent_system.llm.models import in_brackets, read_part
from agent_system.utils.fields import field_of
from agent_system.utils.multimodal_media import MultimodalError, encode_media
from plugins.coding_cli.task_parts import ROLE_SECTION

__all__ = ["CONVERSATIONS", "Conversations", "Known", "known", "render", "render_with_media"]


def render(messages: list[Any]) -> str:
    """The messages as text, each under its role, the system prompt first. A tool call another link made is shown."""
    return render_with_media(messages)[0]


def render_with_media(messages: list[Any], *, allow_images: bool = False,
                      allow_audio: bool = False) -> tuple[str, list[dict[str, Any]]]:
    """:func:`render`, and the media it names as ``<<MEDIA:id>>``, for coding_cli's ``_media``. What is not allowed
    is named, not dropped without a word."""
    blocks: list[str] = []
    media: list[dict[str, Any]] = []
    allowed = {kind for kind, allow in (("image", allow_images), ("audio", allow_audio)) if allow}
    for message in messages:
        role = str(field_of(message, "role") or "user")
        text = strip_cache_breakpoints(_content_text(field_of(message, "content"), media, allowed))
        if role == "system":
            blocks.append(f"# Instructions\n\n{_without_role_headings(text)}")
            continue
        for call in field_of(message, "tool_calls") or []:
            function = field_of(call, "function") or {}
            text += f"\n[called {field_of(function, 'name')} with {field_of(function, 'arguments')}]"
        for item in field_of(message, "multimodal_content") or []:
            text += _tool_media(item, media, allowed)
        if text.strip():
            text = _INSTRUCTIONS.sub(r"\\\g<0>", _without_role_headings(text.strip()))
            blocks.append(f"## {role}\n\n{text}")
    return "\n\n".join(blocks), media


#: The heading of the system prompt, in a message.
_INSTRUCTIONS = re.compile(r"(?m)^# Instructions[ \t\r]*$")


def _without_role_headings(text: str) -> str:
    """A line like the heading of a message, in a web page say, would read as a turn of the conversation."""
    return ROLE_SECTION.sub(r"\\\g<0>", text)


def _content_text(content: Any, media: list[dict[str, Any]], allowed: set[str]) -> str:
    if not isinstance(content, list):
        return "" if content is None else str(content)
    lines = []
    for item in content:
        part = read_part(item)
        if part.kind in ("text", "text_file"):
            lines.append(part.as_text())
        elif part.data and part.kind in allowed:
            lines.append(_attached(media, part.kind, part.mime or _DEFAULT_MIME[part.kind], part.data, part.name))
        else:
            lines.append(f"[{field_of(item, 'type') or 'part'} not passed on{in_brackets(part.name)}]")
    return "\n".join(line for line in lines if line)


def _tool_media(item: Any, media: list[dict[str, Any]], allowed: set[str]) -> str:
    """The line for one file of a tool's result."""
    kind = str(field_of(item, "type") or "").lower()
    if kind not in allowed:
        return f"\n[{kind} not passed on]" if kind else ""
    encoded = encode_media(item)
    if isinstance(encoded, MultimodalError):
        return f"\n[{encoded.as_text()}]"
    name = Path(str(field_of(item, "path") or "")).name
    said = f" ({encoded.description})" if encoded.description else ""
    return f"\n{_attached(media, kind, encoded.mime_type, encoded.data, name)}{said}"


_DEFAULT_MIME = {"image": "image/png", "audio": "audio/wav"}


def _attached(media: list[dict[str, Any]], kind: str, mime_type: str, data: str, name: Optional[str]) -> str:
    number = str(len(media) + 1)
    media.append({"id": number, "kind": kind, "mime_type": mime_type, "data": data, "name": name or ""})
    return f"<<MEDIA:{number}>>"


@dataclass(frozen=True)
class Known:
    """A run as a later call's messages are compared with it."""

    run_id: str
    #: How many messages it was given, and their fingerprint.
    count: int
    fingerprint: str
    #: The digest of its answer; None for a run the user stopped, which gave none.
    answered: Optional[str]


def known(run_id: str, messages: list[Any], answer: Optional[str]) -> Known:
    """The run that was given *messages*; without an *answer* it was stopped."""
    if answer is None:
        messages = [messages[place] for place in _lasting(messages)]
    return Known(run_id, len(messages), _fingerprint(messages), None if answer is None else _answer_digest(answer))


class Conversations:
    """The runs a later call may go on with, the newest last under each *key*: whatever has to be the same for a
    run to be resumed.

    Several to a key: a hook's own call in between, another conversation, must not cost the agent's its run. Kept in
    the process, not in a client: a continued sub-agent is built anew, with clients of its own.
    """

    MAX_KEYS = 256
    RUNS_PER_KEY = 8

    def __init__(self) -> None:
        self._runs: OrderedDict[tuple[str, ...], list[Known]] = OrderedDict()

    def run_ids(self, key: tuple[str, ...]) -> list[str]:
        return [run.run_id for run in self._runs.get(key, [])]

    def remember(self, key: tuple[str, ...], run: Known) -> None:
        """A later call whose messages begin with those of *run* may resume it."""
        others = [other for other in self._runs.pop(key, []) if other.run_id != run.run_id]
        self._runs[key] = [*others, run][-self.RUNS_PER_KEY:]
        while len(self._runs) > self.MAX_KEYS:
            self._runs.popitem(last=False)

    def forget(self, key: tuple[str, ...], run_ids: list[str]) -> None:
        kept = [run for run in self._runs.pop(key, []) if run.run_id not in run_ids]
        if kept:
            self._runs[key] = kept

    def going_on(self, key: tuple[str, ...], messages: list[Any]) -> Optional[tuple[str, list[Any]]]:
        """The run that reaches furthest into *messages*, the newest of equals, and the messages added since.

        None for a history that was compacted since, another conversation, or nothing new.
        """
        best: Optional[tuple[int, Known]] = None
        for run in reversed(self._runs.get(key, [])):
            places = _lasting(messages) if run.answered is None else range(len(messages))
            if run.count >= len(places) or _fingerprint([messages[i] for i in places[:run.count]]) != run.fingerprint:
                continue
            end = places[run.count - 1] + 1 if run.count else 0
            if best is None or end > best[0]:
                best = (end, run)
        if best is None:
            return None
        end, run = best
        added = messages[end:]
        # Its own answer, as the agent keeps it, is the CLI's last turn already.
        if (field_of(added[0], "role") == "assistant" and not field_of(added[0], "tool_calls")
                and _answer_digest(_content_text(field_of(added[0], "content"), [], set())) == run.answered):
            added = added[1:]
        return run.run_id, added


CONVERSATIONS = Conversations()


def _lasting(messages: list[Any]) -> list[int]:
    """Where *messages* hold no volatile note of a hook: the session drops one that no answer followed, and the next
    call builds it anew."""
    from agent_system.servers.agent.components.session_tracking import is_volatile_note

    return [place for place, message in enumerate(messages) if not is_volatile_note(message)]


def _fingerprint(messages: list[Any]) -> str:
    """The messages' text and every other part as it stands in them. The file of a tool's result by its description,
    not read again: one that is gone since must not make this another conversation."""
    seen = hashlib.sha256(render(messages).encode("utf-8", "replace"))
    for message in messages:
        content = field_of(message, "content")
        parts = [part for part in content if field_of(part, "type") != "text"] if isinstance(content, list) else []
        for part in [*parts, *(field_of(message, "multimodal_content") or [])]:
            plain = part.model_dump() if hasattr(part, "model_dump") else part
            seen.update(b"\0" + json.dumps(plain, sort_keys=True, default=str).encode("utf-8", "replace"))
    return seen.hexdigest()


def _answer_digest(answer: str) -> str:
    """Without the reply suggested at its end: the agent's history keeps the answer without that tag."""
    from agent_system.servers.agent.reply_suggestion import split

    return hashlib.sha256(split(answer)[0].encode("utf-8", "replace")).hexdigest()
