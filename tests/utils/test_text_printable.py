"""printable: text another account wrote is shown on the terminal and cannot steer it."""
from __future__ import annotations

import pytest

from agent_system.utils.text import cut_to_width, display_width, printable

FAMILY = "\U0001F468\u200d\U0001F469\u200d\U0001F467"   # one emoji: three joined by U+200D
PERSIAN = "\u0645\u06cc\u200c\u062e\u0648\u0627\u0647\u0645"   # a word written with U+200C


@pytest.mark.parametrize("text, shown", [
    ("\x1b]0;owned\x07title", "]0;ownedtitle"),        # would set the window's title
    ("\x1b[1A\x1b[2Kgone", "[1A[2Kgone"),              # would erase the line above
    ("\x9b2Jgone", "2Jgone"),                          # the same as one byte of the C1 range
    ("a\u202egnp.exe", "agnp.exe"),                    # would show the rest of the line backwards
    ("a\u2066b\u2069c", "abc"),
    ("two\r\nlines\tand   a gap ", "two lines and a gap"),
    ("a \x07 b", "a b"),
])
def test_one_line_that_the_terminal_only_shows(text, shown):
    assert printable(text) == shown


def test_multiline_keeps_line_breaks_tabs_and_gaps_and_nothing_else():
    assert printable("a\r\nb\tc  d\n\n  e\x1b[0m\rf\u202e", multiline=True) == "a\nb\tc  d\n\n  e[0mf"


@pytest.mark.parametrize("text", [FAMILY, PERSIAN])
def test_joiners_stay_or_the_text_falls_apart(text):
    assert printable(text) == text
    assert printable(text, multiline=True) == text


def test_a_cut_counts_columns_and_never_splits_a_wide_character():
    assert cut_to_width("\u65e5\u672c\u8a9e", 5) == "\u65e5\u672c"
    assert display_width(cut_to_width("a\u65e5b\u672c", 4)) == 4
    assert cut_to_width("abc", 0) == ""
