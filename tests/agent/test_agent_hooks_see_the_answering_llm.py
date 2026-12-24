"""The LLM hooks get the model that answers the step, not the run's base model.

The step loop picked the model — back to the original, around a blocked LLM,
escalation — only AFTER the pre-LLM hooks had run with the run's base client,
and handed the post-LLM hooks that base client too. Hooks that size the
context by context.llm (context_engineer's arrival cap, context_summarizer's
trigger, context_usage_tracker's percentage) measured a model the call never
went to: a fallback with a smaller window was sized by the original's.
"""

import asyncio
from types import SimpleNamespace

import httpx
import pytest

from agent_system.config.models import (
    AgentConfig,
    AgentSystemConfig,
    LLMModelConfig,
    LLMProfile,
    LLMSystemConfig,
    ToolServerConfig,
)
from agent_system.llm.batch.batch_client import BatchLLMClient
from agent_system.llm.model_health import model_health
from agent_system.llm.models import ChatMessage, LLMRateLimitError, LLMServerError
from agent_system.tools.base import ToolServerRegistry
from agent_system.servers.agent.escalation import StuckEscalator
from agent_system.servers.agent.mixins.llm_loop.llm_call import LLMCallMixin
from agent_system.servers.agent.server import Agent
from agent_system.utils.reasoning_artifacts import produced_by_another_model


@pytest.fixture
def system_config():
    models = {"big": LLMModelConfig(provider="openai", model="big", context_window=1_000_000),
              "small": LLMModelConfig(provider="openai", model="small", context_window=65_000),
              "mid": LLMModelConfig(provider="openai", model="mid", context_window=200_000)}
    profiles = {name: LLMProfile(model_ref=name) for name in models}
    return AgentSystemConfig(llm_system=LLMSystemConfig(models=models, profiles=profiles,
                                                        default_profile="big"))


class _ScriptedLLM:
    """Call 1: a tool call (uses the step). Later: the final answer. Optionally
    answers with a reasoning block and runs a callback before answering."""

    def __init__(self, name, context_window, reasoning=False, before_answer=None, model=None):
        self.name = name
        # Every real client has a model name; the reasoning it leaves is tagged with it.
        self.model = model or name
        self.context_window = context_window
        self.call_count = 0
        # Per call: would a client of this model send reasoning (its own), and
        # does the history still hold any (another model's included)?
        self.saw_artifacts = []
        self.history_artifacts = []
        self._reasoning = reasoning
        self._before_answer = before_answer

    def supports_streaming(self):
        return False

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        self.call_count += 1
        self.saw_artifacts.append(any(getattr(m, "reasoning_details", None)
                                      and not produced_by_another_model(m, self.model) for m in messages))
        self.history_artifacts.append(any(getattr(m, "reasoning_details", None) for m in messages))
        if self._before_answer:
            self._before_answer()
        if self.call_count == 1:
            assistant = {"role": "assistant", "content": "",
                         "tool_calls": [{"id": f"c-{self.name}", "function": {
                             "name": "some_tool", "arguments": "{}"}}]}
            if self._reasoning:
                assistant["reasoning_details"] = [{"format": "openai-responses-items-v1",
                                                   "type": "reasoning.responses_items",
                                                   "items": [{"type": "reasoning", "id": "rs_1"}]}]
            return {"assistant": assistant}
        return {"assistant": {"role": "assistant", "content": f"FINAL-{self.name}", "tool_calls": None}}


def _agent(system_config, original, max_steps=1, llm_profile=("big", "small"), **agent_cfg):
    agent_config = AgentConfig(llm_profile=list(llm_profile), max_steps=max_steps, **agent_cfg)
    agent_config.tools.allowed = ["*"]
    server_config = ToolServerConfig(type="agent", enabled=True, agent_config=agent_config)
    return Agent("test_agent", system_config, server_config, ToolServerRegistry(), llm=original)


def _block(llm):
    """Another agent ran into a refusal of this LLM: blocked for every agent."""
    model_health.block(llm, max_pause=3600, rate_limit=False, reason="test")


def _falls_back_to(agent, fallback):
    agent._create_fallback_llm = lambda profile: fallback


def _record_hooks(agent, during_pre=None):
    """Replace both hook entry points with recorders that change nothing.

    during_pre(step) runs inside the pre-LLM hooks — standing in for another
    request that blocks or frees an LLM meanwhile.
    """
    seen = {"pre": [], "post": [], "session_llm": [], "session_llm_pre": []}

    async def pre(messages, step, request_id, session_id, llm=None, cancellation_token=None, **_):
        seen["pre"].append((step, llm, [m.model_copy() for m in messages]))
        # What a tool run inside the hooks (tool_preload) gets from the agent.
        seen["session_llm_pre"].append(agent.llm_for_session(session_id))
        if during_pre:
            during_pre(step)
        return messages

    async def post(messages, llm_response, step, request_id, session_id, llm=None, **_):
        seen["post"].append((step, llm))
        seen["session_llm"].append(agent.llm_for_session(session_id))
        return llm_response, {}

    agent._hook_manager.execute_pre_llm_hooks = pre
    agent._hook_manager.execute_post_llm_hooks = post
    return seen


async def _run(agent, **kwargs):
    events = []
    async for event in agent.run_events("test task", **kwargs):
        events.append(event)
        if event.get("type") == "end":
            break
    return events


def _announced(events):
    """The 'Calling LLM (...)' status lines, in order."""
    return [str(e) for e in events if "Calling LLM" in str(e)]


@pytest.mark.asyncio
async def test_the_hooks_see_the_fallback_a_blocked_llm_walks_to(system_config):
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000)
    agent = _agent(system_config, original)
    _falls_back_to(agent, fallback)
    _block(original)
    seen = _record_hooks(agent)

    await _run(agent)

    assert fallback.call_count >= 1 and original.call_count == 0, "fixture: step did not run on the fallback"
    assert seen["pre"] and seen["pre"][0][1] is fallback, "pre-LLM hooks sized the original's window"
    assert seen["post"] and seen["post"][0][1] is fallback, "post-LLM hooks got the model that did not answer"


@pytest.mark.asyncio
async def test_a_run_out_block_returns_to_the_original_before_the_hooks(system_config, monkeypatch):
    """Step 1 runs on the fallback and leaves a reasoning block, then the
    block runs out. Step 2's hooks must see the original, and the history they
    work on is the one that goes out: the switch rewrites nothing, the client
    leaves the fallback's reasoning out of its own request."""
    now = [1000.0]
    monkeypatch.setattr(model_health, "_clock", lambda: now[0])
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    agent = _agent(system_config, original, max_steps=3)

    def the_block_runs_out():
        now[0] += 99_999

    fallback = _ScriptedLLM("fallback", 65_000, reasoning=True, before_answer=the_block_runs_out)
    _falls_back_to(agent, fallback)
    _block(original)
    seen = _record_hooks(agent)

    await _run(agent)

    assert fallback.call_count == 1 and original.call_count >= 1, "fixture: no recovery happened"
    step2 = [entry for entry in seen["pre"] if entry[0] == 1]
    assert step2, "no hooks ran for step 2"
    _, llm, messages = step2[0]
    assert llm is original, "the hooks of the recovered step still saw the fallback"
    assert any(m.reasoning_details for m in messages), "the switch stripped the history"
    assert original.saw_artifacts[0] is False, "the fallback's reasoning reached the original"
    assert original.history_artifacts[0] is True, "the switch stripped the history"


class _ServerErrorLLM(_ScriptedLLM):
    """Answers every call with a 504 after the client's own retries."""

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        self.call_count += 1
        raise LLMServerError("gateway timeout", provider="openai", model=self.name, status_code=504)


@pytest.mark.asyncio
async def test_walking_around_a_blocked_llm_keeps_one_fallback_client_and_its_reasoning(system_config):
    """Every step walks around the blocked original anew. A fallback client
    built per step is another model to the step loop each time: it strips the
    history on every step and the fallback never sees its own reasoning."""
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    agent = _agent(system_config, original, max_steps=3)
    built = []

    def build(profile):
        built.append(_ScriptedLLM("fallback", 65_000, reasoning=True))
        return built[-1]

    agent._create_fallback_llm = build
    _block(original)
    _record_hooks(agent)

    await _run(agent)

    assert built and built[0].call_count >= 2, "fixture: the fallback did not carry two steps"
    assert len(built) == 1, f"the fallback client was built {len(built)} times"
    assert built[0].saw_artifacts[1] is True, "the fallback's own reasoning was stripped between its steps"


class _LimitedOnSecondCallLLM(_ScriptedLLM):
    """Step 1: a tool call with reasoning. Step 2: a 429."""

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        if self.call_count == 1:
            self.call_count += 1
            raise LLMRateLimitError("429", model=self.name)
        return await super().chat_tools(messages, tools, cancellation_token, status_scope)


@pytest.mark.asyncio
async def test_a_switch_inside_a_step_keeps_the_failed_models_reasoning_from_the_fallback(system_config):
    """The 429 comes in step 2, after step 1 left the original's reasoning in the
    history; the retry on the fallback runs in that same step, where no
    between-steps comparison sees the switch."""
    original = _LimitedOnSecondCallLLM("original", 1_000_000, reasoning=True, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000)
    agent = _agent(system_config, original, max_steps=3)
    _falls_back_to(agent, fallback)
    _record_hooks(agent)

    await _run(agent)

    assert original.call_count == 2 and fallback.call_count >= 1, "fixture: step 2 did not switch after the 429"
    assert fallback.saw_artifacts[0] is False, "the rate-limited model's reasoning reached the fallback"
    assert fallback.history_artifacts[0] is True, "the switch stripped the history"


@pytest.mark.asyncio
async def test_a_5xx_fallback_carries_the_rest_of_the_request(system_config):
    """The post-LLM hooks got the base client after the retry loop switched, and
    the 5xx path - unlike its upstream/connection twins - left every later step
    starting on the failing original, its hooks sized for it."""
    original = _ServerErrorLLM("original", 1_000_000)
    fallback = _ScriptedLLM("fallback", 65_000)
    agent = _agent(system_config, original, max_steps=3)
    agent._create_fallback_llm = lambda profile: fallback
    seen = _record_hooks(agent)

    await _run(agent)

    assert fallback.call_count >= 2, "fixture: the fallback did not carry two steps"
    assert seen["post"][0][1] is fallback, "post-LLM hooks got the client that failed"
    assert seen["session_llm"][0] is fallback, "tools after the switch were told the failed client answers"
    assert [llm for step, llm, _ in seen["pre"] if step == 1] == [fallback], (
        "step 2 started on the failing original again")
    assert original.call_count == 1


@pytest.mark.asyncio
async def test_a_block_set_by_another_request_during_the_hooks_is_honoured(system_config):
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000)
    agent = _agent(system_config, original)
    _falls_back_to(agent, fallback)

    def another_request_hits_a_429(step):
        _block(original)

    _record_hooks(agent, during_pre=another_request_hits_a_429)

    await _run(agent)

    assert original.call_count == 0, "called the model another request had just found rate-limited"
    assert fallback.call_count >= 1


@pytest.mark.asyncio
async def test_a_block_lifted_by_another_request_during_the_hooks_is_used_without_foreign_reasoning(system_config):
    """Step 1 runs on the fallback and leaves reasoning; during step 2's hooks
    the original answers another request. Step 2 must reach the original, with
    the fallback's reasoning stripped from THIS request's history."""
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000, reasoning=True)
    agent = _agent(system_config, original, max_steps=3)
    _falls_back_to(agent, fallback)
    _block(original)

    def the_original_answers_another_request(step):
        if step == 1:
            model_health.release(original)

    _record_hooks(agent, during_pre=the_original_answers_another_request)

    await _run(agent)

    assert fallback.call_count == 1 and original.call_count >= 1, "step 2 stayed on the fallback"
    assert original.saw_artifacts[0] is False, "the fallback's reasoning reached the original"
    assert original.history_artifacts[0] is True, "the switch stripped the history"


@pytest.mark.asyncio
async def test_tools_can_ask_for_the_model_answering_the_step(system_config):
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000)
    agent = _agent(system_config, original)
    _falls_back_to(agent, fallback)
    _block(original)
    seen = _record_hooks(agent)

    await _run(agent)

    assert seen["session_llm"] and seen["session_llm"][0] is fallback
    assert seen["session_llm_pre"][0] is fallback, "a tool run inside the pre-LLM hooks got agent.llm"
    assert not agent._step_llms, "the request ended but its step model stayed registered"


def _open_escalation(agent, monkeypatch, advanced, rounds=2):
    escalator = StuckEscalator(enabled=True, rounds=rounds, max_calls=6)
    escalator.trigger("stuck")
    monkeypatch.setattr(agent, "_create_stuck_escalator", lambda already_advanced: escalator)
    monkeypatch.setattr(agent, "_get_escalation_llm", lambda: advanced)
    return escalator


@pytest.mark.asyncio
async def test_a_re_pick_away_from_a_blocked_escalation_spends_no_round(system_config, monkeypatch):
    original = _ScriptedLLM("original", 65_000)
    advanced = _ScriptedLLM("advanced", 1_000_000, model="m-advanced")
    agent = _agent(system_config, original)
    escalator = _open_escalation(agent, monkeypatch, advanced)

    def another_request_hits_a_429(step):
        _block(advanced)

    _record_hooks(agent, during_pre=another_request_hits_a_429)

    await _run(agent)

    assert advanced.call_count == 0 and original.call_count >= 1, "fixture: no re-pick away from the advanced model"
    assert escalator.calls_used == 0, "a round was spent on an advanced call never made"


@pytest.mark.asyncio
async def test_a_re_pick_onto_a_fallback_keeps_the_originals_reasoning_from_it(system_config):
    """Another request blocks the original during this request's hooks; this
    request's history still carries the original's reasoning items."""
    original = _ScriptedLLM("original", 1_000_000, reasoning=True, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000)
    agent = _agent(system_config, original, max_steps=3)
    _falls_back_to(agent, fallback)

    def another_request_hits_a_429(step):
        if step == 1:
            _block(original)

    _record_hooks(agent, during_pre=another_request_hits_a_429)

    await _run(agent)

    assert original.call_count == 1 and fallback.call_count >= 1, "fixture: step 2 did not switch"
    assert fallback.saw_artifacts[0] is False, "the original's reasoning reached the fallback"
    assert fallback.history_artifacts[0] is True, "the switch stripped the history"


@pytest.mark.asyncio
async def test_a_rate_limited_escalation_falls_back_to_the_free_base(system_config, monkeypatch):
    """No advanced chain behind the escalation and no normal fallback: the
    step's chain was empty, so a 429 on the advanced model ended the run while
    the base model was free."""
    original = _ScriptedLLM("original", 65_000)
    limited = _TransportErrorLLM(LLMRateLimitError("429", model="m-denied"))
    agent = _agent(system_config, original, max_steps=2, llm_profile=("big",), llm_profile_advanced=["mid"])
    _open_escalation(agent, monkeypatch, limited, rounds=1)
    _record_hooks(agent)

    events = await _run(agent)

    assert limited.call_count == 1, "fixture: the escalated step did not run into the 429"
    assert original.call_count >= 1, "the run did not return to the free base"
    assert not any(e.get("type") == "error" for e in events), "the run ended in an error"


@pytest.mark.asyncio
async def test_a_re_pick_hands_back_the_probe_it_took_and_does_not_use(system_config, monkeypatch):
    """The first pick walks around the blocked original onto a fallback whose
    block has run out — this request becomes its prober. During the hooks the
    original answers elsewhere, the re-pick returns to it, and the fallback is
    never called: its probe must not keep every other request off it."""
    now = [1000.0]
    monkeypatch.setattr(model_health, "_clock", lambda: now[0])
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000, model="m-fallback")
    agent = _agent(system_config, original)
    _falls_back_to(agent, fallback)
    model_health.block(fallback, max_pause=3600, rate_limit=True)
    now[0] += 3600                                   # the fallback's block ran out
    _block(original)

    def the_original_answers_elsewhere(step):
        if step == 0:
            model_health.release(original)

    _record_hooks(agent, during_pre=the_original_answers_elsewhere)

    await _run(agent)

    assert fallback.call_count == 0 and original.call_count >= 1, "fixture: no re-pick back to the original"
    assert model_health.available(_ScriptedLLM("fallback", 65_000, model="m-fallback"), "another-request"), (
        "the unused probe kept the fallback blocked for other requests")


@pytest.mark.asyncio
async def test_an_escalation_that_did_not_build_is_not_announced(system_config, monkeypatch):
    original = _ScriptedLLM("original", 65_000)
    agent = _agent(system_config, original)
    _open_escalation(agent, monkeypatch, advanced=None)
    _record_hooks(agent)

    events = []
    async for event in agent.run_events("test task"):
        events.append(event)
        if event.get("type") == "end":
            break

    calling = [str(e) for e in events if "Calling LLM" in str(e)]
    assert calling, "fixture: no 'Calling LLM' status reached the event stream"
    assert not any("escalated" in text for text in calling), calling


@pytest.mark.asyncio
async def test_a_5xx_on_the_escalation_model_does_not_swap_the_base(system_config, monkeypatch):
    """The advanced model failed, not the base: the step goes back to the base
    before the chain moves it to another model, and the run goes on with its
    base model."""
    original = _ScriptedLLM("original", 1_000_000)
    advanced = _ServerErrorLLM("advanced", 1_000_000)
    fallback = _ScriptedLLM("fallback", 65_000)
    # Two steps: a third would be escalated again by the stuck detector.
    agent = _agent(system_config, original, max_steps=2)
    agent._create_fallback_llm = lambda profile: fallback
    _open_escalation(agent, monkeypatch, advanced, rounds=1)
    seen = _record_hooks(agent)

    events = await _run(agent)

    assert advanced.call_count == 1, "fixture: the escalated step did not fail once"
    assert fallback.call_count == 0 and original.call_count == 2, (
        "the failed escalation went to the chain's fallback although the base was free")
    assert [llm for step, llm, _ in seen["pre"] if step == 1] == [original], (
        "the base model was replaced although only the escalation model failed")
    assert ":fallback" not in _announced(events)[-1], "step 2 on the base was announced as the fallback"


@pytest.mark.asyncio
async def test_a_swapped_in_fallback_is_not_its_own_fallback(system_config):
    """After the base's 5xx put 'small' in charge, a 5xx on 'small' retried
    'small' — the chain of later steps did not leave the swapped profile out."""
    original = _ServerErrorLLM("original", 1_000_000)
    small = _FlakyLLM("small", 65_000, fail_on_call=2)
    built = []

    def build(profile):
        built.append(profile)
        return small if profile == "small" else _ScriptedLLM(profile, 1_000_000)

    agent = _agent(system_config, original, max_steps=3)
    agent._create_fallback_llm = build
    _record_hooks(agent)

    await _run(agent)

    assert small.call_count >= 2, "fixture: 'small' never failed"
    assert built.count("small") == 1, built


@pytest.mark.asyncio
async def test_reasoning_reaches_the_next_call_when_the_model_stays(system_config):
    """Control for the strip tests: without a switch the reasoning is carried."""
    original = _ScriptedLLM("original", 1_000_000, reasoning=True)
    agent = _agent(system_config, original, max_steps=3)
    _record_hooks(agent)

    await _run(agent)

    assert original.call_count >= 2 and original.saw_artifacts[1] is True


@pytest.mark.asyncio
async def test_a_switch_between_steps_keeps_the_previous_models_reasoning_from_the_next(system_config):
    """Another request blocks the original while this one runs its tools —
    between two steps, outside the hook window the re-pick watches."""
    fallback = _ScriptedLLM("fallback", 65_000)
    original = None

    def another_request_hits_a_429():
        _block(original)

    original = _ScriptedLLM("original", 1_000_000, reasoning=True, before_answer=another_request_hits_a_429,
                            model="m-original")
    agent = _agent(system_config, original, max_steps=3)
    _falls_back_to(agent, fallback)
    _record_hooks(agent)

    await _run(agent)

    assert original.call_count == 1 and fallback.call_count >= 1, "fixture: step 2 did not switch"
    assert fallback.saw_artifacts[0] is False, "the original's reasoning reached the fallback"
    assert fallback.history_artifacts[0] is True, "the switch stripped the history"


@pytest.mark.asyncio
async def test_a_switch_back_finds_the_first_models_own_reasoning(system_config):
    """Away to the fallback for one step and back: the original gets its chain
    again. The switch used to strip the history, and the original started over
    with nothing (and a cold cache)."""
    fallback = None
    original = None

    def another_request_hits_a_429():
        _block(original)

    def the_original_answers_another_request():
        model_health.release(original)

    original = _ScriptedLLM("original", 1_000_000, reasoning=True, before_answer=another_request_hits_a_429)
    fallback = _ScriptedLLM("fallback", 65_000, before_answer=the_original_answers_another_request)
    agent = _agent(system_config, original, max_steps=3)
    _falls_back_to(agent, fallback)
    _record_hooks(agent)

    await _run(agent)

    assert original.call_count == 2 and fallback.call_count == 1, "fixture: not away and back"
    assert fallback.saw_artifacts[0] is False, "the original's reasoning reached the fallback"
    assert original.saw_artifacts[1] is True, "the original lost its own reasoning to the switch"


@pytest.mark.asyncio
async def test_after_an_override_failed_the_label_names_the_model_answering(system_config):
    failing_override = _ServerErrorLLM("mid", 200_000)
    small = _ScriptedLLM("small", 65_000)
    agent = _agent(system_config, _ScriptedLLM("big", 1_000_000), max_steps=2,
                   llm_profile=("big", "small", "mid"))
    agent._create_fallback_llm = lambda profile: small
    _record_hooks(agent)

    events = await _run(agent, llm_override=failing_override, llm_profile_info_override="mid:openai/mid")

    assert small.call_count == 2, "fixture: the swap did not carry step 2"
    assert "mid:" not in _announced(events)[-1], "step 2 was announced as the override that failed"


@pytest.mark.asyncio
async def test_after_a_swap_the_failed_override_is_no_fallback(system_config):
    failing_override = _ServerErrorLLM("mid", 200_000)
    small = _FlakyLLM("small", 65_000, fail_on_call=2)
    built = []

    def build(profile):
        built.append(profile)
        if profile == "big":
            # The agent's own primary is an override's first fallback: it fails
            # too, so the swap lands on 'small'.
            return _ServerErrorLLM("big", 1_000_000)
        return small if profile == "small" else _ScriptedLLM(profile, 1_000_000)

    agent = _agent(system_config, _ScriptedLLM("big", 1_000_000), max_steps=3,
                   llm_profile=("big", "small", "mid"))
    agent._create_fallback_llm = build
    _record_hooks(agent)

    await _run(agent, llm_override=failing_override, llm_profile_info_override="mid:openai/mid")

    assert small.call_count >= 2, "fixture: 'small' never failed"
    assert "mid" not in built, built


@pytest.mark.asyncio
async def test_a_lifted_block_does_not_move_a_base_the_run_swapped(system_config, monkeypatch):
    """A 401 blocked the LLM AND made the fallback this run's base. When the
    block runs out in the same run, the pick returns that very fallback —
    stripping its own reasoning only cost the cache."""
    now = [1000.0]
    monkeypatch.setattr(model_health, "_clock", lambda: now[0])

    def the_block_runs_out():
        now[0] += 99_999

    denied = _TransportErrorLLM(httpx.HTTPStatusError(
        "Client error '401 Unauthorized'", request=httpx.Request("POST", "https://x/v1/chat"),
        response=httpx.Response(401, text="bad key")))
    fallback = _ScriptedLLM("fallback", 65_000, reasoning=True, before_answer=the_block_runs_out)
    agent = _agent(system_config, denied, max_steps=3)
    agent._create_fallback_llm = lambda profile: fallback
    _record_hooks(agent)

    await _run(agent)

    assert fallback.call_count >= 2, "fixture: the fallback did not carry two steps"
    assert fallback.saw_artifacts[1] is True, "the recovery stripped the reasoning of the model that stays"


class _TransportErrorLLM(_ScriptedLLM):
    """Raises the given error on every call."""

    def __init__(self, exc):
        super().__init__("denied", 1_000_000, model="m-denied")
        self._exc = exc

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        self.call_count += 1
        raise self._exc


class _FlakyLLM(_ScriptedLLM):
    """Scripted, but answers call number fail_on_call with a 504."""

    def __init__(self, name, context_window, fail_on_call):
        super().__init__(name, context_window)
        self._fail_on_call = fail_on_call

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        if self.call_count + 1 == self._fail_on_call:
            self.call_count += 1
            raise LLMServerError("gateway timeout", provider="openai", model=self.name, status_code=504)
        return await super().chat_tools(messages, tools, cancellation_token, status_scope)


class _NamedModelLLM(_ScriptedLLM):
    """Scripted, named after its model profile (``big``, ``small``)."""

    def __init__(self, name, context_window, reasoning=False):
        super().__init__(name, context_window, reasoning=reasoning)
        self.model = name


async def _second_request_after(agent, between):
    """Request 1 on the fallback of a blocked original, *between* runs, then
    request 2 of the same session. The step model of request 1 is gone by then."""
    agent_fallback = _NamedModelLLM("small", 65_000, reasoning=True)
    _falls_back_to(agent, agent_fallback)
    _block(agent.llm)
    _record_hooks(agent)
    await _run(agent, session_id="s-cross")
    assert agent_fallback.call_count >= 1, "fixture: request 1 did not run on the fallback"
    between()
    await _run(agent, session_id="s-cross")
    return agent_fallback


@pytest.mark.asyncio
async def test_a_switch_since_the_previous_request_keeps_its_reasoning_from_the_new_model(system_config):
    """The original answered another request while this session was idle: this
    session's next request had no step model left to compare with."""
    original = _NamedModelLLM("big", 1_000_000)
    agent = _agent(system_config, original)

    await _second_request_after(agent, between=lambda: model_health.release(original))

    assert original.call_count >= 1, "fixture: request 2 did not run on the original"
    assert original.saw_artifacts[0] is False, "the fallback's reasoning from request 1 reached the original"
    assert original.history_artifacts[0] is True, "the switch stripped the history"


@pytest.mark.asyncio
async def test_reasoning_reaches_the_next_request_when_the_model_stays(system_config):
    """Control: the session carries reasoning across requests, and the same
    model keeps it."""
    original = _NamedModelLLM("big", 1_000_000)
    agent = _agent(system_config, original)

    fallback = await _second_request_after(agent, between=lambda: None)

    assert original.call_count == 0 and fallback.call_count >= 3, "fixture: request 2 left the fallback"
    assert fallback.saw_artifacts[2] is True, "reasoning of the model that stays was stripped"


@pytest.mark.asyncio
async def test_the_final_answer_after_an_escalated_last_step_gets_no_foreign_reasoning(
        system_config, monkeypatch):
    """The call after max_steps picks its model itself (the base, the
    escalation window ended with the loop)."""
    original = _ScriptedLLM("original", 65_000)
    advanced = _ScriptedLLM("advanced", 1_000_000, reasoning=True)
    agent = _agent(system_config, original)
    _open_escalation(agent, monkeypatch, advanced)
    _record_hooks(agent)

    await _run(agent)

    assert advanced.call_count == 1 and original.call_count == 1, "fixture: no escalated step before the final call"
    assert original.saw_artifacts[0] is False, "the advanced model's reasoning reached the final call"
    assert original.history_artifacts[0] is True, "the switch stripped the history"


@pytest.mark.asyncio
async def test_the_hooks_see_the_escalation_model(system_config, monkeypatch):
    original = _ScriptedLLM("original", 65_000)
    advanced = _ScriptedLLM("advanced", 1_000_000)
    agent = _agent(system_config, original)

    def open_window(already_advanced):
        escalator = StuckEscalator(enabled=True, rounds=2, max_calls=6)
        escalator.trigger("stuck")
        return escalator

    monkeypatch.setattr(agent, "_create_stuck_escalator", open_window)
    monkeypatch.setattr(agent, "_get_escalation_llm", lambda: advanced)
    seen = _record_hooks(agent)

    await _run(agent)

    assert advanced.call_count >= 1, "fixture: the step was not escalated"
    assert seen["pre"][0][1] is advanced
    assert seen["post"][0][1] is advanced


@pytest.mark.asyncio
async def test_each_answer_names_the_model_that_gave_it(system_config):
    """A surface pricing the call (the chat footer) only knows the client it
    handed in; a walk around a blocked LLM answers on another one."""
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000, model="m-fallback")
    agent = _agent(system_config, original)
    _falls_back_to(agent, fallback)
    _block(original)
    _record_hooks(agent)

    events = await _run(agent)

    answered = [(e.get("model"), e.get("batch")) for e in events
                if e.get("type") == "thinking_complete"]
    assert answered, "fixture: no call answered"
    assert set(answered) == {("m-fallback", False)}


@pytest.mark.asyncio
async def test_the_worker_end_line_names_the_model_that_answered(system_config):
    """"completed" alone hid a fallback: the line names who answered, not who was configured."""
    original = _ScriptedLLM("original", 1_000_000, model="m-original")
    fallback = _ScriptedLLM("fallback", 65_000, model="m-fallback")
    agent = _agent(system_config, original)
    _falls_back_to(agent, fallback)
    _block(original)
    _record_hooks(agent)

    events = await _run(agent)

    [end] = [e for e in events if e.get("type") == "status"
             and e.get("server") == "test_agent_worker" and e.get("phase") == "end"]
    assert end["message"] == "completed (m-fallback)"


class _SignedToolCallLLM(_ScriptedLLM):
    """Native Gemini: the thought signature rides on the tool call, no reasoning_details."""

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        result = await super().chat_tools(messages, tools, cancellation_token, status_scope)
        for call in result["assistant"].get("tool_calls") or []:
            call["extra_content"] = {"google": {"thought_signature": "SIG"}}
        return result


@pytest.mark.asyncio
async def test_a_signed_tool_call_names_the_model_that_signed_it(system_config):
    """Untagged artifacts count as every model's own, so a switch sent native
    Gemini's signatures to the next provider."""
    original = _SignedToolCallLLM("original", 1_000_000, model="m-gemini")
    agent = _agent(system_config, original)
    seen = _record_hooks(agent)

    await _run(agent)

    answered = [m for m in seen["pre"][-1][2] if m.role == "assistant" and m.tool_calls]
    assert answered, "fixture: the tool turn is not in the history"
    assert answered[0].tool_calls[0]["extra_content"], "fixture: the signature was not kept"
    assert answered[0].reasoning_model == "m-gemini"


class _SharedClient(BatchLLMClient):
    """The one client of a profile; a call takes, and reports, the time its last message names."""

    model = "shared"

    def __init__(self, streams):
        self.supports_streaming = lambda: streams

    async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
        await self._notify_pre_request({})
        seconds = float(messages[-1].content)
        await asyncio.sleep(seconds)
        await self._notify_post_response({"duration_ms": seconds * 1000})
        self.last_was_batch = seconds > 0.1
        return {"assistant": {"role": "assistant", "content": "answer"}}

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        yield {"type": "final", **await self.chat_tools(messages, tools)}


@pytest.mark.parametrize("streams", [True, False], ids=["streaming", "polled"])
async def test_runs_on_one_client_read_the_facts_of_their_own_call(streams):
    """Agents of one type share their client: the latency and the batch discount of whichever call ended last went to
    both runs. A run's tools and hooks work in tasks of their own, so they are asked from one as well."""
    client = _SharedClient(streams)
    loop = SimpleNamespace(name="a", _reasoning_loop_config={"enabled": False, "repetition_threshold": 1},
                           timeouts=None, system_config=SimpleNamespace(status=SimpleNamespace(llm_heartbeat_interval=0)))

    def facts():
        return client._last_response_duration_ms, client.last_was_batch

    async def run(seconds, start):
        await asyncio.sleep(start)
        async for _ in LLMCallMixin._call_llm_with_streaming(
                loop, client, [ChatMessage(role="user", content=str(seconds))], [], None, 0, list):
            pass
        await asyncio.sleep(0.3)        # the other run's call ends meanwhile

        async def hook():
            return facts()

        return facts(), await asyncio.create_task(hook())

    slow, fast = await asyncio.gather(run(0.2, 0), run(0.05, 0.05))
    assert slow == ((200.0, True), (200.0, True))
    assert fast == ((50.0, False), (50.0, False))
    assert facts() == (200.0, True), "asked from outside any run it is the last call that ended"
