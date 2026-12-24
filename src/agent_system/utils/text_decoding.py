"""Text files written by hand or by a shell, decoded by their first bytes."""
from __future__ import annotations


def text_encoding(data: bytes) -> str:
    """UTF-16 where the data starts with that BOM (PowerShell 5.1's ``>`` writes it), else UTF-8, whose BOM is dropped."""
    return "utf-16" if data[:2] in (b"\xff\xfe", b"\xfe\xff") else "utf-8-sig"


def decode_text(data: bytes) -> tuple[str, str]:
    """The text, its line ends as ``\\n``, and the encoding it was read in.

    What is neither UTF-16 nor UTF-8 is taken for an ANSI file; latin-1 reads any byte, so this never raises.
    """
    encoding = text_encoding(data)
    if encoding == "utf-16":
        text = data.decode(encoding, "replace")  # cut off inside a character: the rest is still UTF-16
    else:
        for encoding in (encoding, "cp1252", "latin-1"):
            try:
                text = data.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
    return text.replace("\r\n", "\n").replace("\r", "\n"), encoding
