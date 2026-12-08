"""refusal_reason: the one line a client hands on as why a content filter stopped an answer."""
from __future__ import annotations

from plugins.llm_common.refusal import refusal_reason


def test_refusal_reason_joins_what_is_there_and_caps_it():
    assert refusal_reason(None, "", "  ") is None
    assert refusal_reason("cyber", None, "explained") == "cyber: explained"
    assert len(refusal_reason("x" * 2000)) == 500
