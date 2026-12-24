"""Developer notes on their endpoint's rung: a note that asks goes as a user turn, and never changes afterwards."""
from __future__ import annotations

import copy

import pytest

from agent_system.llm.message_roles import DEVELOPER, NOTE_CLOSE, NOTE_OPEN, SYSTEM, USER
from plugins.llm_common.developer_notes import place_developer_notes

QUESTION = {"role": "user", "content": "count to three"}
NOTE = {"role": "developer", "content": "step 4 of 30"}
ANSWER = {"role": "assistant", "content": "one two three"}
CALL = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1"}]}
TAGGED = {"role": "user", "content": f"{NOTE_OPEN}\nstep 4 of 30\n{NOTE_CLOSE}"}


def _placed(*messages: dict, declared=None, default=DEVELOPER, **options) -> list[dict]:
    rows = copy.deepcopy(list(messages))
    place_developer_notes(rows, declared, default=default, route="here", **options)
    return rows


def test_the_note_a_request_ends_on_asks():
    """Behind the model's own answer it would ask for nothing, and get an empty answer or a refusal."""
    assert _placed(QUESTION, ANSWER, NOTE) == [QUESTION, ANSWER, TAGGED]


@pytest.mark.parametrize("behind", [{"role": "tool", "content": "r"}, {"type": "function_call_output", "output": "r"},
                                    QUESTION])
@pytest.mark.parametrize("default,declared,role", [(DEVELOPER, None, DEVELOPER), (SYSTEM, None, SYSTEM),
                                                   (SYSTEM, DEVELOPER, DEVELOPER), (DEVELOPER, SYSTEM, SYSTEM)])
def test_one_that_something_asking_follows_takes_the_endpoints_rung(behind, default, declared, role):
    assert _placed(QUESTION, NOTE, behind, default=default, declared=declared) == [
        QUESTION, {**NOTE, "role": role}, behind]


def test_an_endpoint_without_the_role_gets_only_user_turns():
    assert _placed(QUESTION, NOTE, QUESTION, declared=USER) == [QUESTION, TAGGED, QUESTION]


@pytest.mark.parametrize("default", [DEVELOPER, SYSTEM])
def test_an_answered_note_stays_as_it_was_sent(default):
    """The next request must begin with this one: the cache read ends where they differ."""
    request = (QUESTION, CALL, {"role": "tool", "tool_call_id": "c1", "content": "milk"}, NOTE)
    assert _placed(*request, ANSWER, QUESTION, default=default)[:4] == _placed(*request, default=default)


def test_a_note_keeps_its_parts():
    parts = [{"type": "input_text", "text": "look"}, {"type": "input_image", "image_url": "x"}]
    assert _placed(QUESTION, {"role": "developer", "content": parts}, text_type="input_text")[1]["content"] == [
        {"type": "input_text", "text": NOTE_OPEN}, *parts, {"type": "input_text", "text": NOTE_CLOSE}]


def test_who_wrote_a_message_is_read_and_not_sent():
    """The wake opens the conversation, not the note a hook put in front of it."""
    wake = {"role": "developer", "content": "You were woken."}
    placed = _placed({**NOTE, "injected_by": "a_hook"}, wake, CALL, {"role": "tool", "content": "r"})
    assert not any("injected_by" in row for row in placed)
    assert [row["role"] for row in placed] == ["developer", "user", "assistant", "tool"]


def test_no_messages_are_no_error():
    assert _placed() == []
