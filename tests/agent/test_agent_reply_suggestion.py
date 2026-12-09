"""The reply an agent suggests to its user (servers/agent/reply_suggestion.py).

The model closes an answer that waits for the user with <suggested_reply>...</suggested_reply>. The
LLM call takes the tag off before anything reads the answer -- no client sees it streaming, the
history and the session keep the answer without it -- and the run's final event carries the reply.
"""
from __future__ import annotations

from unittest.mock import AsyncMock

import pytest

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig, ToolServerConfig,
)
from agent_system.servers.agent import reply_suggestion
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry

ANSWER = "Done. Shall I push?"
TAGGED = f"{ANSWER}\n<suggested_reply>yes, push</suggested_reply>\n"
# The tag in the parameter syntax of a model's own tool-call format: as seen, and with the format's prefix.
PARAMETER = f'{ANSWER}\n\n<parameter name="suggested_reply">yes, push</｜DSML｜ parameter>\n'
DSML_PARAMETER = f'{ANSWER}\n<｜DSML｜parameter name="suggested_reply" string="true">yes</｜DSML｜parameter>'


def _agent(**agent_config):
    llm_system = LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake-key")},
        profiles={"normal": LLMProfile(model_ref="m")}, default_profile="normal")
    config = ToolServerConfig(type="agent", enabled=True,
                              agent_config=AgentConfig(max_steps=1, **agent_config))
    return Agent("test_agent", AgentSystemConfig(llm_system=llm_system), config, ToolServerRegistry())


def _llm(text: str, pieces: int = 3, finish_reason: str = "stop"):
    """A streaming model that hands *text* out in small deltas -- the tag split across them."""
    async def stream(messages, tools, cancellation_token=None, status_scope=None, **kwargs):
        sent = ""
        step = max(1, len(text) // (len(text) // pieces or 1))
        for i in range(0, len(text), step):
            sent += text[i:i + step]
            yield {"type": "content_delta", "delta": text[i:i + step], "accumulated": sent}
        yield {"type": "final", "finish_reason": finish_reason, "usage": {},
               "assistant": {"role": "assistant", "content": text}}

    llm = AsyncMock()
    llm.supports_streaming = lambda: True
    llm.chat_tools_streaming = stream
    return llm


async def _call(agent, llm, **options):
    return [e async for e in agent._call_llm_with_streaming(
        llm, [], [], cancellation_token=None, step=0, yield_pending_status_fn=lambda: [], **options)]


# --- the tag at the end of an answer ---------------------------------------------------------

@pytest.mark.parametrize("text, expected", [
    (TAGGED, (ANSWER, "yes, push")),
    (ANSWER, (ANSWER, None)),
    (f"{ANSWER}<suggested_reply>  </suggested_reply>", (ANSWER, None)),
    # Named in the middle (the agent working on this feature): the answer stays as it is.
    ("Write <suggested_reply>x</suggested_reply> at the end.", None),
    ("It starts with <suggested_reply> and more.", None),
    # Named first, then a real one: the text in between stays, and the reply is the last tag's.
    ("Use <suggested_reply>x</suggested_reply> like this.\n<suggested_reply>yes</suggested_reply>",
     ("Use <suggested_reply>x</suggested_reply> like this.", "yes")),
    # Two in a row: both come off, the last one is the reply.
    (f"{ANSWER}\n<suggested_reply>yes</suggested_reply>\n<suggested_reply>no</suggested_reply>", (ANSWER, "no")),
    # A closing tag too many: no tag at the end.
    (f"{ANSWER}<suggested_reply>yes</suggested_reply> and </suggested_reply>", None),
])
def test_only_a_tag_at_the_end_comes_off(text, expected):
    assert reply_suggestion.split(text) == (expected or (text, None))


def test_the_tag_written_as_a_tool_call_parameter_comes_off_too():
    # A model that writes the tag in the parameter syntax of its own tool-call format.
    text = f'{ANSWER}\n\n<parameter name="suggested_reply">yes, push</｜DSML｜ parameter>'
    assert reply_suggestion.split(text) == (ANSWER, "yes, push")
    # Not at the end: the answer stays as it is.
    middle = 'Write <parameter name="suggested_reply">x</｜DSML｜ parameter> at the end.'
    assert reply_suggestion.split(middle) == (middle, None)
    assert reply_suggestion.split(DSML_PARAMETER) == (ANSWER, "yes")
    # Cut off inside it: the opened form goes, with no reply.
    for begun in ('<parameter name="suggested_reply">ye', "<parameter name=", "<｜DSML｜par"):
        assert reply_suggestion.split(f"{ANSWER}\n{begun}", "length") == (ANSWER, None), begun


def test_a_model_stuck_in_a_loop_of_tags_loses_them_all():
    assert reply_suggestion.split(ANSWER + "<suggested_reply>yes</suggested_reply>" * 3000) == (ANSWER, "yes")


def test_an_answer_cut_off_inside_the_tag_loses_the_tag_and_suggests_nothing():
    cut = f"{ANSWER}\n<suggested_reply>yes, pu"
    assert reply_suggestion.split(cut, "length") == (ANSWER, None)
    for begun in ("<", "<sugg", "<suggested_reply>", "<suggested_reply>n</sugg"):
        assert reply_suggestion.split(TAGGED + begun, "length") == (ANSWER, None), begun
    assert reply_suggestion.split(f"{ANSWER} <sugg", "length") == (ANSWER, None)
    assert reply_suggestion.split("if a <", "length") == ("if a <", None)
    # Not cut: an answer that only ends on a mention of the opening tag is left alone.
    assert reply_suggestion.split(cut, "stop") == (cut, None)


@pytest.mark.parametrize("tagged", [TAGGED, f"{TAGGED}<suggested_reply>no</suggested_reply>", PARAMETER, DSML_PARAMETER],
                         ids=["one", "two", "parameter", "dsml_parameter"])
def test_the_stream_never_shows_the_tag_and_stays_a_prefix_of_the_answer(tagged):
    for size in range(1, len(tagged) + 1):
        held, shown = reply_suggestion.StreamFilter(), ""
        for i in range(0, len(tagged), size):
            out = held.delta({"type": "thinking_delta", "delta": tagged[i:i + size],
                              "accumulated": tagged[:i + size]})
            if out is None:
                continue
            assert out["accumulated"] == shown + out["delta"], f"not continued (size {size})"
            shown = out["accumulated"]
            assert "<" not in shown, f"the tag showed (size {size}): {shown!r}"
        assert shown.rstrip() == ANSWER


def test_thinking_in_front_of_the_answer_is_neither_cut_into_the_deltas_nor_searched():
    """The Anthropic client puts the call's thinking in front of the answer in ``accumulated``."""
    thinking = "I end with <suggested_reply> as told. "
    held, shown, sent = reply_suggestion.StreamFilter(), thinking, ""
    for i in range(0, len(TAGGED), 4):
        out = held.delta({"delta": TAGGED[i:i + 4], "accumulated": thinking + TAGGED[:i + 4]})
        if out is None:
            continue
        assert out["accumulated"] == shown + out["delta"]
        shown, sent = out["accumulated"], sent + out["delta"]
        if i < len(ANSWER) - 4:
            assert sent == TAGGED[:i + 4], "the answer was held back for the thinking's mention"
    assert sent.rstrip() == ANSWER


def test_a_held_part_that_is_text_after_all_goes_out_with_the_next_delta():
    held = reply_suggestion.StreamFilter()
    assert held.delta({"delta": "a <", "accumulated": "a <"})["accumulated"] == "a "
    assert held.delta({"delta": "b> c", "accumulated": "a <b> c"})["delta"] == "<b> c"


# --- the LLM call ----------------------------------------------------------------------------

async def test_the_call_takes_the_tag_off_before_any_reader_and_hands_the_reply_on():
    events = await _call(_agent(reply_suggestion=True), _llm(TAGGED))

    streamed = [e for e in events if e["type"] == "thinking_delta"]
    assert streamed and all("<" not in e["delta"] + e["accumulated"] for e in streamed)
    complete = next(e for e in events if e["type"] == "thinking_complete")
    assert complete["assistant"]["content"] == ANSWER
    assert complete["reply_suggestion"] == "yes, push"


async def test_after_a_restart_the_stream_is_held_back_from_its_new_start():
    async def stream(messages, tools, cancellation_token=None, status_scope=None, **kwargs):
        yield {"type": "content_delta", "delta": "first try <sugg", "accumulated": "first try <sugg"}  # ends held
        yield {"type": "stream_restart"}
        yield {"type": "content_delta", "delta": "ok", "accumulated": "ok"}
        yield {"type": "final", "finish_reason": "stop", "usage": {},
               "assistant": {"role": "assistant", "content": "ok"}}

    llm = _llm("")
    llm.chat_tools_streaming = stream
    events = await _call(_agent(reply_suggestion=True), llm)

    streamed = [e for e in events if e["type"] == "thinking_delta"]
    assert [(e["delta"], e["accumulated"]) for e in streamed] == [("first try ",) * 2, ("ok", "ok")]


@pytest.mark.parametrize("agent_config, options", [
    ({}, {}),                                                      # the switch off
    ({"reply_suggestion": True}, {"response_format": object()}),   # a structured answer
], ids=["off", "structured"])
async def test_without_the_switch_or_with_a_structured_answer_nothing_is_touched(agent_config, options):
    llm = _llm(TAGGED)
    if options:
        llm.chat_tools_streaming = _with_format(llm.chat_tools_streaming)
    events = await _call(_agent(**agent_config), llm, **options)

    complete = next(e for e in events if e["type"] == "thinking_complete")
    assert complete["assistant"]["content"] == TAGGED
    assert "reply_suggestion" not in complete
    assert "".join(e["delta"] for e in events if e["type"] == "thinking_delta") == TAGGED


def _with_format(stream):
    async def wrapped(messages, tools, cancellation_token=None, status_scope=None, response_format=None):
        async for chunk in stream(messages, tools, cancellation_token, status_scope):
            yield chunk
    return wrapped


async def test_a_run_ends_with_the_reply_on_its_final_event_and_keeps_the_answer_without_the_tag():
    agent = _agent(reply_suggestion=True)
    agent.llm = _llm(TAGGED)

    events = [e async for e in agent.run_events("do it", session_id="s1")]

    final = next(e for e in events if e.get("type") == "final")
    assert final["summary"] == ANSWER
    assert final["reply_suggestion"] == "yes, push"
    kept = [m for m in agent._session_tracker.get_session_messages("s1") if m.role == "assistant"]
    assert [m.content for m in kept] == [ANSWER], "the history kept the tag"
    assert not any("suggested_reply" in str(e) for e in events if e.get("type") != "final")


# --- the instruction ---------------------------------------------------------------------------

def _rendered(system_prompt: str, **agent_config) -> str:
    return _agent(system_prompt=system_prompt, **agent_config)._render_prompts([], 1, 1)[0]


def test_the_instruction_ends_the_system_prompt_of_an_agent_that_suggests_replies():
    assert _rendered("You help.", reply_suggestion=True) == f"You help.\n\n{reply_suggestion.INSTRUCTION}"
    assert _rendered("You help.") == "You help."


def test_a_prompt_with_its_own_wording_is_not_told_twice():
    own = "End a question with <suggested_reply>their answer</suggested_reply>."
    assert _rendered(own, reply_suggestion=True) == own
