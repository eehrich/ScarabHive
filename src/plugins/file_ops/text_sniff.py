"""Is a file text, and in which codec: the sniff a search and a read apply before touching the content."""
from __future__ import annotations

import codecs
import re
from pathlib import Path
from typing import Iterable, Optional

#: Bytes read to decide text-vs-binary. Same sniff the indexer uses.
SNIFF_BYTES = 4096


def is_text_file(path: Path) -> bool:
    """Whether the file carries searchable text — decided by CONTENT.

    Shared with the indexer on purpose: two readings of "is this text" drift,
    and the drift is invisible. The rule has history — an allow-list of "text"
    extensions once hid .asm, .s and .inc files, and the only symptom was a
    search reporting "0 matches in 0 files", which reads like absence rather
    than like a file nobody looked at.

    No list can be complete, so there is none: a NUL byte in the first few KB
    is the classic binary marker, and everything else is searchable.
    """
    return bool(text_verdict(path))  # unreadable — nothing to search


def text_verdict(path: Path) -> Optional[bool]:
    """``is_text_file``, with None for a file that could not be read at all.

    The index needs the difference: a binary file is left out until it changes,
    a locked one is tried again by the next pass.
    """
    try:
        with open(path, "rb") as handle:
            chunk = handle.read(SNIFF_BYTES)
    except OSError:
        return None
    if not chunk:
        return False  # empty file carries no searchable text
    return looks_like_text(chunk)


def looks_like_text(chunk: bytes) -> bool:
    """The content rule of ``is_text_file``, on the first bytes of a file."""
    if b"\x00" in chunk:
        return False  # NUL byte: binary
    # Control characters outside tab/newline/CR/formfeed/escape. Text in any
    # encoding stays far below the threshold; binaries blow past it. ESC was
    # counted although this line exempted it: a coloured test log read as binary.
    control = sum(1 for byte in chunk if byte < 0x09 or (0x0e <= byte < 0x20 and byte != 0x1b))
    return control / len(chunk) <= 0.10


_UTF8_SEQUENCE = re.compile(rb"[\xc2-\xdf][\x80-\xbf]|[\xe0-\xef][\x80-\xbf]{2}|[\xf0-\xf4][\x80-\xbf]{3}")
_HIGH_BYTE = re.compile(rb"[\x80-\xff]")
_C1_BYTE = re.compile(rb"[\x80-\x9f]")


def codec_of(chunks: Iterable[bytes]) -> Optional[str]:
    """The codec of a text from before UTF-8, else None: cp1252 when it uses the characters only that has
    (curly quotes, the euro sign), else latin-1, which maps every byte, so a rewrite changes nothing but the edit.

    A text whose non-ASCII bytes are mostly UTF-8 stays UTF-8: one damaged character does not make it latin-1."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    cp1252 = codecs.getincrementaldecoder("cp1252")()
    broken = c1 = False
    fits_cp1252 = True
    high = in_utf8 = 0
    for chunk in chunks:
        if not broken:
            try:
                decoder.decode(chunk)
            except UnicodeDecodeError:
                broken = True
        high += len(_HIGH_BYTE.findall(chunk))
        in_utf8 += sum(map(len, _UTF8_SEQUENCE.findall(chunk)))
        c1 = c1 or _C1_BYTE.search(chunk) is not None
        if fits_cp1252:
            try:
                cp1252.decode(chunk)
            except UnicodeDecodeError:
                fits_cp1252 = False
    if not broken:
        try:
            decoder.decode(b"", final=True)
        except UnicodeDecodeError:
            broken = True    # it ends inside a character
    if not broken or in_utf8 * 2 > high:
        return None
    return "cp1252" if c1 and fits_cp1252 else "latin-1"


def single_byte_codec(path: Path) -> Optional[str]:
    """``codec_of`` the file at *path*; None also for a binary file and one that cannot be read."""
    try:
        with open(path, "rb") as handle:
            chunk = handle.read(SNIFF_BYTES)
            if not chunk or not looks_like_text(chunk):
                return None
            handle.seek(0)
            return codec_of(iter(lambda: handle.read(1 << 20), b""))
    except OSError:
        return None      # the read or edit that follows says what it is
