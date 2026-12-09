"""A call after a pause the provider's prompt cache did not outlive compacts before it goes out.

Such a call pays the whole context at the input price anyway, so a rewrite costs no cache: Layer 1 runs below
its threshold, and neither min_reduction nor the hysteresis -- both there to spare a warm cache -- holds it.
Whoever opens the call does not matter. The pause is read from the usage tracker's database, the cache's
lifetime from the model the call goes to (prompt_cache_ttl_minutes), else cache_cold_after_minutes.
"""

from __future__ import annotations

import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_system.config.models import AgentSystemConfig, LLMModelConfig
from agent_system.hooks import HookContext, HookType
from agent_system.llm import registry
from agent_system.llm.models import ChatMessage
from agent_system.plugins.tool_adapter import PluginToolAdapter, plugin_tool_registry
from plugins.context_engineer import hooks as hooks_mod
from plugins.context_engineer import hooks_tokens
from plugins.context_engineer.compaction import CompactionConfig, LayeredCompactionStrategy, estimate_messages_tokens
from plugins.context_engineer.hooks import ContextEngineerPlugin
from plugins.context_usage_tracker.tracker import UsageTracker

PLUGIN_DIR = Path(hooks_mod.__file__).parent
BIG = "a large tool result line with enough words to count " * 60   # ~945 tokens

#: Layer 1 far above what the messages hold (~8k): a warm call never reaches it.
CONFIG = {"layer1_threshold": 100_000, "layer2_threshold": 10**9, "layer3_threshold": 10**9,
          "target_tokens": 500, "min_tokens_between_compactions": 20_000,
          "always_compact_media_keep_last": 0, "tool_result_keep_last": 2}


@pytest.fixture
def plugin(tmp_path):
    impl = ContextEngineerPlugin(PLUGIN_DIR, stats_history=[])
    impl._storage_base = tmp_path
    yield impl
    for sid in list(impl._session_components):
        impl.cleanup_session(sid)


@pytest.fixture
def tracker(tmp_path):
    t = UsageTracker(storage_path=tmp_path / "usage")
    yield t
    t.db.close()


def _messages(results: int = 8) -> list[dict]:
    messages = [{"role": "user", "content": "go"}]
    for i in range(results):
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": f"c{i}", "type": "function", "function": {"name": "t", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": f"c{i}", "name": "t", "content": f"{i} {BIG}"},
        ]
    return messages


def _last_call(tracker, session: str, model: str = "", prompt_tokens: int = 8_000, message_count: int = 0) -> None:
    """The session's last LLM call as the usage tracker's hook writes it."""
    tracker.record_usage(agent_id="a", agent_name="a", session_id=session, total_tokens=prompt_tokens,
                         prompt_tokens=prompt_tokens, context_window=200_000, model=model,
                         message_count=message_count).result(timeout=10)


async def _call(plugin, monkeypatch, *, session="s", tracker=None, pause_min=0.0, ttl="unset",
                reading=None, agent_config=None, model=None, **config):
    """One pre-LLM call ``pause_min`` minutes after the tracker's last call of ``session``."""
    if reading is not None:
        monkeypatch.setattr(plugin, "_read_tokens", lambda *a: (reading, True))
    now = time.time() + pause_min * 60
    monkeypatch.setattr(hooks_tokens, "time", SimpleNamespace(time=lambda: now, monotonic=time.monotonic))
    llm = SimpleNamespace(context_window=200_000)
    if model is not None:
        llm.model = model
    if ttl != "unset":
        llm.prompt_cache_ttl_minutes = ttl   # build_client sets it, None included
    # Registered where the runtime puts an enabled instance (plugin_tool_registry.get_plugin).
    monkeypatch.setattr(plugin_tool_registry, "plugin_servers", {} if tracker is None else {
        "context_usage_tracker": PluginToolAdapter("context_usage_tracker", SimpleNamespace(tracker=tracker))})
    # A real Agent has no agent_id: the tracker books its calls under the agent name.
    agent = SimpleNamespace(system_config=AgentSystemConfig(), agent_config=agent_config)
    return await plugin.engineer_context(HookContext(
        hook_type=HookType.PRE_LLM_CALL, request_id="r", session_id=session, llm=llm, agent=agent, agent_name="a",
        messages=[ChatMessage(**m) for m in _messages()], hook_config={**CONFIG, **config}))


def _stored(answer) -> int:
    return (answer.metadata or {}).get("tool_results_stored", 0)


@pytest.mark.asyncio
@pytest.mark.parametrize("ttl,pause,cold", [
    (5, 4, False), (5, 6, True),          # the model's own lifetime
    (30, 20, False), (30, 40, True),
    (None, 20, False), (None, 40, True),  # none named: cache_cold_after_minutes (30)
])
async def test_a_call_after_the_cache_expired_runs_layer_one_below_its_threshold(
        plugin, tracker, monkeypatch, ttl, pause, cold):
    _last_call(tracker, "s")
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=pause, ttl=ttl)
    assert (_stored(answer) > 0) is cold, answer.metadata
    if not cold:
        assert answer.metadata["reason"] == "below_threshold"
        assert all(BIG in m.content for m in answer.context.messages if m.role == "tool")


@pytest.mark.asyncio
async def test_a_cold_cache_keeps_a_run_min_reduction_would_throw_away(plugin, tracker, monkeypatch):
    """150k read, ~5k to take: warm, not worth the break; cold, there is no break to pay for."""
    _last_call(tracker, "warm")
    _last_call(tracker, "cold")
    warm = await _call(plugin, monkeypatch, session="warm", tracker=tracker, pause_min=1, ttl=5, reading=150_000)
    cold = await _call(plugin, monkeypatch, session="cold", tracker=tracker, pause_min=6, ttl=5, reading=150_000)
    assert warm.metadata.get("reason") == "not_worth_it", "fixture: the warm run was kept"
    assert _stored(cold) > 0, cold.metadata


@pytest.mark.asyncio
async def test_a_cold_cache_is_not_held_by_the_hysteresis(plugin, tracker, monkeypatch):
    _last_call(tracker, "s")
    first = await _call(plugin, monkeypatch, tracker=tracker, ttl=5, reading=110_000, min_reduction=0)
    assert _stored(first) > 0, "fixture: the first run did not run"
    held = await _call(plugin, monkeypatch, tracker=tracker, pause_min=1, ttl=5, reading=111_000,
                       min_reduction=0, tool_result_keep_last=1)
    assert held.metadata.get("reason") == "hysteresis", "fixture: the warm call was not held"
    cold = await _call(plugin, monkeypatch, tracker=tracker, pause_min=6, ttl=5, reading=111_000,
                       min_reduction=0, tool_result_keep_last=1)
    assert _stored(cold) > 0, cold.metadata


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ["switched_off", "no_tracker", "first_call"])
async def test_nothing_happens_without_a_known_pause_or_when_switched_off(plugin, tracker, monkeypatch, case):
    if case != "first_call":
        _last_call(tracker, "s")
    answer = await _call(plugin, monkeypatch, tracker=None if case == "no_tracker" else tracker,
                         pause_min=60, ttl=5, compact_when_cache_cold=case != "switched_off")
    assert answer.metadata["reason"] == "below_threshold", answer.metadata


def test_every_client_carries_its_models_cache_lifetime():
    """The hook reads it off the client of THIS call -- an llm_profile override included, a batch one too."""
    from agent_system.llm.batch.batch_client import BatchLLMClient

    for provider in ("openai_responses", "openai_httpx", "anthropic", "gemini"):
        cfg = LLMModelConfig(provider=provider, model="some/model", api_key="k",
                             base_url="https://openrouter.ai/api/v1", prompt_cache_ttl_minutes=5)
        # the real seam: the root conftest swaps build_client for a fake
        client = registry._orig_build_client(cfg)
        assert client.prompt_cache_ttl_minutes == 5, provider
        batch = BatchLLMClient(client, queue_manager=None, batch_provider_config=None, model_name="m",
                               batch_provider="openai")
        assert batch.prompt_cache_ttl_minutes == 5, provider


@pytest.mark.asyncio
async def test_a_client_without_a_lifetime_reads_the_agents_model(plugin, tracker, monkeypatch):
    """A client not built through build_client: the model the agent is configured with, 5 min -- not the 30 for
    a model that names none."""
    from agent_system.llm import factory

    monkeypatch.setattr(factory, "resolve_llm_config_for_agent",
                        lambda system, agent: SimpleNamespace(spec=SimpleNamespace(prompt_cache_ttl_minutes=5)))
    _last_call(tracker, "s")
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=10,   # no ttl on the client
                         agent_config=object())
    assert _stored(answer) > 0, answer.metadata


# --- a switch of model: the cache and the count that matter are the ones of the model this call goes to ---


@pytest.mark.asyncio
async def test_a_model_the_session_never_called_has_a_cold_cache(plugin, tracker, monkeypatch):
    _last_call(tracker, "s", model="m-a")
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=1, ttl=60, model="m-b")
    assert _stored(answer) > 0, answer.metadata


@pytest.mark.asyncio
async def test_back_from_a_fallback_the_models_own_cache_is_still_warm(plugin, tracker, monkeypatch):
    _last_call(tracker, "s", model="m-b")
    _last_call(tracker, "s", model="m-a")   # one step on the fallback
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=1, ttl=5, model="m-b")
    assert answer.metadata["reason"] == "below_threshold", answer.metadata


@pytest.mark.asyncio
async def test_back_after_the_models_own_cache_expired_it_is_cold(plugin, tracker, monkeypatch):
    from plugins.context_usage_tracker import tracker as tracker_mod

    ten_minutes_ago = time.time() - 600
    with monkeypatch.context() as past:
        past.setattr(tracker_mod.time, "time", lambda: ten_minutes_ago)
        _last_call(tracker, "s", model="m-b")   # 10 min ago
    _last_call(tracker, "s", model="m-a")
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=1, ttl=5, model="m-b")
    assert _stored(answer) > 0, answer.metadata


@pytest.mark.asyncio
async def test_a_client_without_a_model_name_keeps_the_pause_rule(plugin, tracker, monkeypatch):
    _last_call(tracker, "s", model="m-a")
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=1, ttl=5)   # no model on the client
    assert answer.metadata["reason"] == "below_threshold", answer.metadata


def _reading(plugin, tracker, monkeypatch, model: str, messages: list[dict], remember: bool = True,
             session: str = "s") -> tuple[int, bool]:
    """The hook's reading of ``messages`` for a call to ``model``, remembered as the hook's main reading is."""
    monkeypatch.setattr(plugin_tool_registry, "plugin_servers", {
        "context_usage_tracker": PluginToolAdapter("context_usage_tracker", SimpleNamespace(tracker=tracker))})
    strategy = LayeredCompactionStrategy(tool_store=None, core_memory=None, archival_memory=None,
                                         config=CompactionConfig())
    context = HookContext(hook_type=HookType.PRE_LLM_CALL, request_id="r", session_id=session,
                          llm=SimpleNamespace(model=model), messages=[])
    return plugin._read_tokens(context, messages, strategy, remember)


@pytest.mark.asyncio
@pytest.mark.parametrize("grown,learned", [(2, True), (5, False)])
async def test_a_count_of_another_model_is_read_on_this_models_scale(plugin, tracker, monkeypatch, grown, learned):
    """m-b counts 1.5x the estimate, m-a about the estimate: back on m-b after a step on m-a, the reading is
    the estimate on m-b's scale, not m-a's count -- and does not move the hysteresis base. The scale is learned
    from the hook's own call that went out unchanged, and only from the count of that call: one that came back
    more than the answer longer (a summary, a cut in between) teaches nothing."""
    first = _messages()
    answer = await _call(plugin, monkeypatch, tracker=tracker, model="m-b")   # below threshold: goes out unchanged
    assert answer.metadata["reason"] == "below_threshold", answer.metadata
    _reading(plugin, tracker, monkeypatch, "m-b", first, remember=False)   # a second reading of that call (the gate's)
    est = estimate_messages_tokens(first)
    _last_call(tracker, "s", model="m-b", prompt_tokens=round(est * 1.5), message_count=len(first) + grown)
    second, third = _messages(12), _messages(14)   # longer than the count recorded: a shorter list is a cut one
    est2, _ = _reading(plugin, tracker, monkeypatch, "m-a", second)       # m-b's count arrives: the scale
    counted = round(est2 * 1.3)   # over the estimate of the next list, under m-b's scaled value
    _last_call(tracker, "s", model="m-a", prompt_tokens=counted, message_count=len(second) + 2)

    reading, whole = _reading(plugin, tracker, monkeypatch, "m-b", third)

    estimate = estimate_messages_tokens(third)
    expected = round(estimate * 1.5) if learned else counted
    assert abs(reading - expected) <= estimate * 0.02, (reading, expected)
    assert whole is False, "another model's count moved the hysteresis base"

    # The scale is this session's: its count carries what is appended after the hook, a constant another
    # session's scale would multiply into this one.
    _last_call(tracker, "t", model="m-a", prompt_tokens=counted, message_count=len(second) + 2)
    other, _ = _reading(plugin, tracker, monkeypatch, "m-b", third, session="t")
    assert abs(other - counted) <= estimate * 0.02, "another session's scale was applied"


@pytest.mark.asyncio
async def test_a_coding_cli_step_after_an_api_step_reads_its_own_last_call(plugin, tracker, monkeypatch):
    """A coding CLI's run records no context size, so the conversation reading never sees it; its last call
    is still there to tell the pause by -- read from the sized calls alone, it was cold a second after."""
    _last_call(tracker, "s", model="m-a")
    tracker.record_usage(agent_id="a", agent_name="a", session_id="s", total_tokens=10, prompt_tokens=10,
                         context_window=200_000, model="cli/m", message_count=5,
                         reflects_context=False).result(timeout=10)
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=1, ttl=5, model="cli/m")
    assert answer.metadata["reason"] == "below_threshold", answer.metadata
    late = await _call(plugin, monkeypatch, tracker=tracker, pause_min=6, ttl=5, model="cli/m")
    assert _stored(late) > 0, late.metadata


@pytest.mark.asyncio
async def test_a_call_without_an_agent_on_the_target_model_warms_nothing(plugin, tracker, monkeypatch):
    """A decision booked under the session's id with the target's model string caches no conversation."""
    _last_call(tracker, "s", model="m-a")
    tracker.record_usage(agent_id="provider", agent_name="provider", session_id="s", total_tokens=10,
                         prompt_tokens=10, context_window=0, model="m-b").result(timeout=10)
    answer = await _call(plugin, monkeypatch, tracker=tracker, pause_min=1, ttl=5, model="m-b")
    assert _stored(answer) > 0, answer.metadata


@pytest.mark.asyncio
async def test_a_count_from_before_the_remembered_call_teaches_no_scale(plugin, tracker, monkeypatch):
    """The remembered call never came back (failed, its record lost): the count read is an older call's, and
    paired with this list it would teach a scale off by the difference."""
    first = _messages()
    _last_call(tracker, "s", model="m-b", prompt_tokens=round(estimate_messages_tokens(first) * 2.5),
               message_count=len(first) + 1)   # before it, and a scale that would show
    answer = await _call(plugin, monkeypatch, tracker=tracker, model="m-b", pause_min=0.5, ttl=5)
    assert answer.metadata["reason"] == "below_threshold", answer.metadata
    second, third = _messages(12), _messages(14)
    _reading(plugin, tracker, monkeypatch, "m-a", second)   # the older m-b count is the latest here
    _last_call(tracker, "s", model="m-a", prompt_tokens=20_000, message_count=len(second) + 2)
    reading, _ = _reading(plugin, tracker, monkeypatch, "m-b", third)
    assert reading == max(20_000, estimate_messages_tokens(third)), "a scale was learned from an older count"


def test_without_a_learned_scale_the_other_models_count_stands_but_moves_no_base(plugin, tracker, monkeypatch):
    _last_call(tracker, "s", model="m-a", prompt_tokens=50_000, message_count=3)
    reading, whole = _reading(plugin, tracker, monkeypatch, "m-b", _messages(1))
    assert (reading, whole) == (50_000, False)

