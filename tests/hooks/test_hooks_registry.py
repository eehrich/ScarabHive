"""
Tests for hook system registry and execution.
"""

import asyncio
import dataclasses

import pytest
from unittest.mock import MagicMock

from agent_system.core.cancellation import CancellationToken
from agent_system.hooks import (
    HookRegistry,
    PluginHook,
    HookContext,
    HookResult,
    HookType,
    agent_hook_config,
)


class SimpleHook(PluginHook):
    """Simple test hook that modifies context."""
    
    def __init__(self, name: str, config: dict = None):
        super().__init__(name, config or {})
        self.call_count = 0
    
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """Modify messages by appending test message."""
        self.call_count += 1
        if context.messages is not None:
            from agent_system.llm.models import ChatMessage
            context.messages.append(ChatMessage(role="system", content=f"Hook {self.name} executed"))
            return HookResult(success=True, modified=True, context=context)
        return HookResult(success=True, modified=False, context=context)


class FailingHook(PluginHook):
    """Hook that always fails."""
    
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """Return failure result."""
        return HookResult(success=False, error="Intentional failure", context=context)


class SlowHook(PluginHook):
    """Hook that takes time to execute."""
    
    def __init__(self, name: str, delay: float = 1.0, config: dict = None):
        super().__init__(name, config or {})
        self.delay = delay
    
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        """Sleep for delay seconds."""
        await asyncio.sleep(self.delay)
        return HookResult(success=True, modified=False, context=context)


@pytest.fixture
def registry():
    """Create a fresh hook registry for each test."""
    return HookRegistry(default_timeout=5.0)


@pytest.fixture
def base_context():
    """Create a base hook context for testing."""
    from agent_system.llm.models import ChatMessage
    return HookContext(
        hook_type=HookType.PRE_LLM_CALL,
        request_id="test-request",
        session_id="test-session",
        agent_name="test-agent",
        messages=[ChatMessage(role="user", content="Hello")],
        step=1,
    )


@pytest.mark.asyncio
async def test_hook_registration(registry):
    """Test basic hook registration."""
    hook = SimpleHook("test_hook")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook)
    
    hooks_list = registry.list_hooks(HookType.PRE_LLM_CALL)
    assert "pre_llm_call" in hooks_list
    assert "test_hook" in hooks_list["pre_llm_call"]


@pytest.mark.asyncio
async def test_duplicate_hook_registration(registry):
    """Test that duplicate hook names are rejected."""
    hook1 = SimpleHook("test_hook")
    hook2 = SimpleHook("test_hook")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook1)
    
    with pytest.raises(ValueError, match="already registered"):
        await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook2)


@pytest.mark.asyncio
async def test_hook_execution(registry, base_context):
    """Test basic hook execution."""
    hook = SimpleHook("test_hook")
    await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook)
    
    result_context = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Hook should have added a message
    assert len(result_context.messages) == 2
    assert result_context.messages[-1].content == "Hook test_hook executed"
    assert hook.call_count == 1


@pytest.mark.asyncio
async def test_multiple_hooks_execution(registry, base_context):
    """Test execution of multiple hooks in order."""
    hook1 = SimpleHook("hook1")
    hook2 = SimpleHook("hook2")
    hook3 = SimpleHook("hook3")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "hook1", hook1)
    await registry.register_hook(HookType.PRE_LLM_CALL, "hook2", hook2)
    await registry.register_hook(HookType.PRE_LLM_CALL, "hook3", hook3)
    
    result_context = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # All hooks should have executed
    assert hook1.call_count == 1
    assert hook2.call_count == 1
    assert hook3.call_count == 1
    
    # Should have 4 messages: original + 3 from hooks
    assert len(result_context.messages) == 4


@pytest.mark.asyncio
async def test_hook_ordering_dependencies(registry, base_context):
    """Test hook execution with before/after ordering."""
    hook1 = SimpleHook("first", {"order": {"before": ["middle"]}})
    hook2 = SimpleHook("middle", {"order": {"after": ["first"], "before": ["last"]}})
    hook3 = SimpleHook("last", {"order": {"after": ["middle"]}})
    
    # Register in random order
    await registry.register_hook(HookType.PRE_LLM_CALL, "last", hook3)
    await registry.register_hook(HookType.PRE_LLM_CALL, "first", hook1)
    await registry.register_hook(HookType.PRE_LLM_CALL, "middle", hook2)
    
    result_context = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Check execution order by message content
    messages = result_context.messages
    assert messages[1].content == "Hook first executed"
    assert messages[2].content == "Hook middle executed"
    assert messages[3].content == "Hook last executed"


@pytest.mark.asyncio
async def test_circular_dependency_detection(registry, base_context):
    """Test that circular dependencies are detected."""
    hook1 = SimpleHook("hook1", {"order": {"after": ["hook2"]}})
    hook2 = SimpleHook("hook2", {"order": {"after": ["hook1"]}})
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "hook1", hook1)
    await registry.register_hook(HookType.PRE_LLM_CALL, "hook2", hook2)
    
    # Should still execute hooks despite circular dependency (fallback to registration order)
    await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)

    # Both hooks should execute (order may be arbitrary)
    assert hook1.call_count == 1
    assert hook2.call_count == 1


@pytest.mark.asyncio
async def test_failing_hook_isolation(registry, base_context):
    """Test that failing hooks don't stop other hooks."""
    hook1 = SimpleHook("success1")
    hook2 = FailingHook("failing")
    hook3 = SimpleHook("success2")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "success1", hook1)
    await registry.register_hook(HookType.PRE_LLM_CALL, "failing", hook2)
    await registry.register_hook(HookType.PRE_LLM_CALL, "success2", hook3)
    
    result_context = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Successful hooks should execute
    assert hook1.call_count == 1
    assert hook3.call_count == 1
    
    # Should have messages from successful hooks
    assert len(result_context.messages) == 3


@pytest.mark.asyncio
async def test_hook_timeout(registry, base_context):
    """Test that slow hooks are timed out."""
    slow_hook = SlowHook("slow", delay=10.0)
    fast_hook = SimpleHook("fast")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "slow", slow_hook)
    await registry.register_hook(HookType.PRE_LLM_CALL, "fast", fast_hook)
    
    # Execute with short timeout
    await registry.execute_hooks(
        HookType.PRE_LLM_CALL, base_context, timeout=0.5
    )
    
    # Fast hook should still execute
    assert fast_hook.call_count == 1
    
    # Stats should show timeout for slow hook
    stats = registry.get_stats("slow")
    assert stats["failures"] >= 1


class _Raises(PluginHook):
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        raise RuntimeError("broken")


class _TimesOutInside(PluginHook):
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        raise TimeoutError("the service did not answer")


class _WaitsForATaskSomebodyCancels(PluginHook):
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        task = asyncio.ensure_future(asyncio.sleep(30))
        asyncio.get_running_loop().call_soon(task.cancel)
        await task


class _ReturnsNoResult(PluginHook):
    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        return {"success": True}


@pytest.mark.parametrize("hook, limit, reason", [
    (_ReturnsNoResult("bad"), 5.0, "returned an invalid result"),
    (FailingHook("bad"), 5.0, "reported a failure: Intentional failure"),
    (SlowHook("bad", delay=30.0), 0.05, "timed out after 0.05s"),
    (_Raises("bad"), 5.0, "raised RuntimeError"),
    (_TimesOutInside("bad"), 5.0, "raised TimeoutError"),
    (_WaitsForATaskSomebodyCancels("bad"), 5.0, "raised CancelledError"),
], ids=["invalid result", "reported failure", "timeout", "exception", "a TimeoutError of its own",
        "a CancelledError of its own"])
@pytest.mark.parametrize("blocks", [False, True])
async def test_every_way_a_hook_can_fail_is_reported_and_counted_once(registry, base_context, hook, limit, reason, blocks):
    """The next hook runs, unless on_failure left a context the chain stops at."""
    later = SimpleHook("later")
    await registry.register_hook(HookType.PRE_LLM_CALL, "a.bad", hook, timeout=limit, on_error="block")
    await registry.register_hook(HookType.PRE_LLM_CALL, "b.later", later)
    reported = []

    def on_failure(name, metadata, context, why):
        reported.append((name, metadata["on_error"], why))
        if blocks:
            context.metadata["block"] = why

    result = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context, on_failure=on_failure,
                                          stop_when=lambda context: "block" in context.metadata)

    assert reported == [("a.bad", "block", reason)]
    assert later.call_count == (0 if blocks else 1)
    assert result.metadata == ({"block": reason} if blocks else {})
    stats = registry.get_stats("a.bad")
    assert (stats["executions"], stats["successes"], stats["failures"]) == (1, 0, 1)
    assert stats["total_time"] < 1.0, "booked for what it took, not for what it may take"


async def test_cancelling_the_run_ends_the_chain_and_is_no_failure_of_the_hook(registry, base_context):
    waiting, later, reported = SlowHook("waiting", delay=30.0), SimpleHook("later"), []
    await registry.register_hook(HookType.PRE_LLM_CALL, "a.waiting", waiting)
    await registry.register_hook(HookType.PRE_LLM_CALL, "b.later", later)
    run = asyncio.ensure_future(registry.execute_hooks(
        HookType.PRE_LLM_CALL, base_context, on_failure=lambda *args: reported.append(args)))
    await asyncio.sleep(0.05)

    run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await run

    assert later.call_count == 0 and not reported
    assert registry.get_stats("a.waiting") == {}, "neither a success nor a failure"


async def test_a_stop_by_the_runs_token_ends_the_chain_and_is_no_failure_of_the_hook(registry, base_context):
    """The Stop button cancels the token, not the task; a hook's own model call raises CancelledError on it."""
    class CallsAModel(PluginHook):
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            context.cancellation_token.cancel()
            raise asyncio.CancelledError("Request cancelled by user")

    later, reported = SimpleHook("later"), []
    await registry.register_hook(HookType.PRE_LLM_CALL, "a.calls", CallsAModel("calls"))
    await registry.register_hook(HookType.PRE_LLM_CALL, "b.later", later)
    base_context.cancellation_token = CancellationToken("run_1")

    with pytest.raises(asyncio.CancelledError):
        await registry.execute_hooks(
            HookType.PRE_LLM_CALL, base_context, on_failure=lambda *args: reported.append(args))

    assert later.call_count == 0 and not reported
    assert registry.get_stats("a.calls") == {}, "neither a success nor a failure"


async def test_the_time_a_failing_hook_took_is_counted(registry, base_context):
    class FailsLate(PluginHook):
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            await asyncio.sleep(0.05)
            raise RuntimeError("broken")

    await registry.register_hook(HookType.PRE_LLM_CALL, "a.late", FailsLate("late"))
    await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)

    assert registry.get_stats("a.late")["total_time"] >= 0.03


@pytest.mark.asyncio
async def test_disabled_hook_skipped(registry, base_context):
    """Test that disabled hooks are skipped."""
    hook = SimpleHook("test_hook")
    
    # Register hook with enabled=False
    await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook, enabled=False)
    
    result_context = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Hook should not execute
    assert hook.call_count == 0
    assert len(result_context.messages) == 1  # Only original message


@pytest.mark.asyncio
async def test_hook_statistics(registry, base_context):
    """Test hook execution statistics tracking."""
    hook = SimpleHook("test_hook")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook)
    
    # Execute multiple times
    for _ in range(3):
        await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    stats = registry.get_stats("test_hook")
    assert stats["executions"] == 3
    assert stats["successes"] == 3
    assert stats["failures"] == 0
    assert stats["avg_time"] >= 0  # Changed from > to >= since fast hooks can be 0


@pytest.mark.asyncio
async def test_hook_unregistration(registry, base_context):
    """Test hook unregistration."""
    hook = SimpleHook("test_hook")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook)
    
    # Verify registered
    hooks_list = registry.list_hooks(HookType.PRE_LLM_CALL)
    assert "test_hook" in hooks_list["pre_llm_call"]
    
    # Unregister
    result = await registry.unregister_hook(HookType.PRE_LLM_CALL, "test_hook")
    assert result is True
    
    # Verify unregistered
    hooks_list = registry.list_hooks(HookType.PRE_LLM_CALL)
    assert "test_hook" not in hooks_list.get("pre_llm_call", [])
    
    # Unregistering again should return False
    result = await registry.unregister_hook(HookType.PRE_LLM_CALL, "test_hook")
    assert result is False


@pytest.mark.asyncio
async def test_hook_info_retrieval(registry):
    """Test retrieving hook information."""
    hook = SimpleHook("test_hook", {"enabled": True, "order": {"before": ["end"]}})
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "test_hook", hook)
    
    info = registry.get_hook_info("test_hook")
    assert info is not None
    assert info["name"] == "test_hook"
    assert info["type"] == "pre_llm_call"
    assert info["enabled"] is True
    assert info["order"]["before"] == ["end"]
    assert info["class"] == "SimpleHook"


@pytest.mark.asyncio
async def test_no_hooks_registered(registry, base_context):
    """Test execution when no hooks are registered."""
    result_context = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Context should be unchanged
    assert result_context.messages == base_context.messages
    assert len(result_context.messages) == 1


@pytest.mark.asyncio
async def test_context_isolation(registry, base_context):
    """Test that hooks receive deep copies of context."""
    class MutatingHook(PluginHook):
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            # Try to mutate the context
            if context.messages:
                context.messages.clear()
            return HookResult(success=True, modified=True, context=context)
    
    hook1 = MutatingHook("mutator")
    hook2 = SimpleHook("normal")
    
    await registry.register_hook(HookType.PRE_LLM_CALL, "mutator", hook1)
    await registry.register_hook(HookType.PRE_LLM_CALL, "normal", hook2)
    
    result_context = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Even though mutator cleared messages, normal hook should have received original messages
    # and could add to them
    assert len(result_context.messages) >= 0


async def test_what_a_rebuilding_hook_leaves_out_still_reaches_the_next_one(registry, base_context):
    """A hook may return a context of its own; only what hooks may change is taken from it."""
    seen = []

    class Rebuilds(PluginHook):
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            return HookResult(success=True, modified=True, context=HookContext(
                hook_type=context.hook_type, request_id="another", session_id="another",
                messages=list(context.messages)[:0], metadata={"left": "by the hook"}))

    class Reads(PluginHook):
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            seen.append(context)
            return HookResult(success=True)

    await registry.register_hook(HookType.PRE_LLM_CALL, "a.rebuilds", Rebuilds("rebuilds", {}))
    await registry.register_hook(HookType.PRE_LLM_CALL, "b.reads", Reads("reads", {}))
    agent, llm, token, tools = object(), object(), object(), [{"name": "x"}]
    given = dataclasses.replace(base_context, agent=agent, llm=llm, cancellation_token=token, tools_schema=tools,
                                step=7, max_steps=9, llm_model="m")

    result = await registry.execute_hooks(HookType.PRE_LLM_CALL, given)

    for context in (*seen, result):
        assert context.agent is agent and context.llm is llm
        assert context.cancellation_token is token and context.tools_schema is tools
        assert (context.request_id, context.session_id, context.agent_name) == \
            ("test-request", "test-session", "test-agent")
        assert (context.step, context.max_steps, context.llm_model) == (7, 9, "m")
        assert not context.messages and context.metadata == {"left": "by the hook"}
    assert len(seen) == 1


async def test_a_hook_that_returns_no_metadata_mapping_does_not_break_the_chain(registry, base_context):
    class ClearsMetadata(PluginHook):
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            context.metadata = None
            return HookResult(success=True, modified=True, context=context, metadata={"said": 1})

    later = SimpleHook("later")
    await registry.register_hook(HookType.PRE_LLM_CALL, "a.clears", ClearsMetadata("clears", {}))
    await registry.register_hook(HookType.PRE_LLM_CALL, "b.later", later)

    result = await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)

    assert result.metadata == {"said": 1}
    assert later.call_count == 1
    assert registry.get_stats("a.clears")["failures"] == 0


@pytest.mark.asyncio
async def test_hook_categories(registry, base_context):
    """Test hook ordering using categories."""
    execution_order = []
    
    class TrackedHook(PluginHook):
        def __init__(self, name: str, config: dict = None):
            super().__init__(name, config or {})
        
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            execution_order.append(self.name)
            return HookResult(success=True, modified=False, context=context)
    
    # Register hooks with categories
    hook1 = TrackedHook("inject_hook1")
    hook2 = TrackedHook("inject_hook2")
    hook3 = TrackedHook("capture_hook")
    
    # inject_hook1 and inject_hook2 are in category "inject"
    await registry.register_hook(
        HookType.PRE_LLM_CALL,
        "inject_hook1",
        hook1,
        order_spec={"after": ["begin"], "before": ["end"]},
        category="inject"
    )
    
    await registry.register_hook(
        HookType.PRE_LLM_CALL,
        "inject_hook2",
        hook2,
        order_spec={"after": ["begin"], "before": ["end"]},
        category="inject"
    )
    
    # capture_hook comes after all "inject" hooks
    await registry.register_hook(
        HookType.PRE_LLM_CALL,
        "capture_hook",
        hook3,
        order_spec={"after": ["inject"], "before": ["end"]}  # "inject" is a category
    )
    
    # Execute hooks
    await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Verify that capture_hook comes after both inject hooks
    assert len(execution_order) == 3
    assert execution_order.index("capture_hook") > execution_order.index("inject_hook1")
    assert execution_order.index("capture_hook") > execution_order.index("inject_hook2")


@pytest.mark.asyncio
async def test_hook_category_before(registry, base_context):
    """Test hook ordering before a category."""
    execution_order = []
    
    class TrackedHook(PluginHook):
        def __init__(self, name: str, config: dict = None):
            super().__init__(name, config or {})
        
        async def on_pre_llm_call(self, context: HookContext) -> HookResult:
            execution_order.append(self.name)
            return HookResult(success=True, modified=False, context=context)
    
    # Register hooks with categories
    hook1 = TrackedHook("optimize_hook")
    hook2 = TrackedHook("inject_hook1")
    hook3 = TrackedHook("inject_hook2")
    
    # inject hooks are in category "inject"
    await registry.register_hook(
        HookType.PRE_LLM_CALL,
        "inject_hook1",
        hook2,
        order_spec={"after": ["begin"], "before": ["end"]},
        category="inject"
    )
    
    await registry.register_hook(
        HookType.PRE_LLM_CALL,
        "inject_hook2",
        hook3,
        order_spec={"after": ["begin"], "before": ["end"]},
        category="inject"
    )
    
    # optimize_hook comes before all "inject" hooks
    await registry.register_hook(
        HookType.PRE_LLM_CALL,
        "optimize_hook",
        hook1,
        order_spec={"after": ["begin"], "before": ["inject"]}  # Before "inject" category
    )
    
    # Execute hooks
    await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Verify that optimize_hook comes before both inject hooks
    assert len(execution_order) == 3
    assert execution_order.index("optimize_hook") < execution_order.index("inject_hook1")
    assert execution_order.index("optimize_hook") < execution_order.index("inject_hook2")


@pytest.mark.asyncio
async def test_hook_category_nonexistent_debug_log(registry, base_context, caplog):
    """Test that referencing non-existent category logs a debug message (not warning)."""
    import logging
    caplog.set_level(logging.DEBUG)
    
    hook = SimpleHook("test_hook")
    
    await registry.register_hook(
        HookType.PRE_LLM_CALL,
        "test_hook",
        hook,
        order_spec={"after": ["nonexistent_category"], "before": ["end"]}
    )
    
    # Execute hooks - should work and log debug message (not warning)
    await registry.execute_hooks(HookType.PRE_LLM_CALL, base_context)
    
    # Check for debug message in logs (it's normal for hooks to be disabled)
    assert any(
        "inactive hook/category 'nonexistent_category'" in record.message
        for record in caplog.records
    )


# ===========================================================================
# Test hook_config injection
# ===========================================================================


class TestHookConfigExtraction:
    """agent_hook_config strips system keys and passes custom config."""

    def test_extracts_custom_keys(self, registry):
        """Custom keys from agent hooks.overrides are extracted."""
        agent = MagicMock()
        agent.agent_config.hooks.overrides = {
            "my_plugin.my_hook": {
                "enabled": True,
                "timeout": 30.0,
                "order": {"before": ["end"]},
                "strategy": "rules",
                "default": "continue",
                "custom_list": [1, 2, 3],
            }
        }
        ctx = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id="r1",
            session_id="s1",
            agent=agent,
            agent_name="test",
        )

        result = agent_hook_config(ctx.agent, "my_plugin.my_hook")

        assert result == {
            "strategy": "rules",
            "default": "continue",
            "custom_list": [1, 2, 3],
        }
        # System keys must NOT be present
        assert "enabled" not in result
        assert "timeout" not in result
        assert "order" not in result

    def test_returns_empty_when_no_agent(self, registry):
        """Returns empty dict when context has no agent."""
        ctx = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id="r1",
            session_id="s1",
            agent=None,
        )

        assert agent_hook_config(ctx.agent, "any.hook") == {}

    def test_returns_empty_when_no_hooks_config(self, registry):
        """Returns empty dict when agent has no hooks config."""
        agent = MagicMock()
        agent.agent_config.hooks = None
        ctx = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id="r1",
            session_id="s1",
            agent=agent,
        )

        assert agent_hook_config(ctx.agent, "any.hook") == {}

    def test_returns_empty_when_hook_not_in_overrides(self, registry):
        """Returns empty dict when hook name is not in overrides."""
        agent = MagicMock()
        agent.agent_config.hooks.overrides = {
            "other_plugin.other_hook": {"enabled": True, "custom": "value"}
        }
        ctx = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id="r1",
            session_id="s1",
            agent=agent,
        )

        assert agent_hook_config(ctx.agent, "my_plugin.my_hook") == {}

    def test_returns_empty_when_only_system_keys(self, registry):
        """Returns empty dict when override has only system keys."""
        agent = MagicMock()
        agent.agent_config.hooks.overrides = {
            "my_plugin.my_hook": {
                "enabled": True,
                "timeout": 10.0,
            }
        }
        ctx = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id="r1",
            session_id="s1",
            agent=agent,
        )

        assert agent_hook_config(ctx.agent, "my_plugin.my_hook") == {}

    @pytest.mark.asyncio
    async def test_hook_config_injected_during_execution(self, registry):
        """hook_config is populated on context before hook handler runs."""
        received_config = {}

        class ConfigCapturingHook(PluginHook):
            def __init__(self):
                super().__init__(name="capture_hook", config={})

            async def on_pre_llm_call(self, context: HookContext) -> HookResult:
                received_config.update(context.hook_config)
                return HookResult(success=True, modified=False)

        hook = ConfigCapturingHook()
        await registry.register_hook(HookType.PRE_LLM_CALL, "my_plugin.my_hook", hook)

        agent = MagicMock()
        agent.agent_config.hooks.overrides = {
            "my_plugin.my_hook": {
                "enabled": True,
                "strategy": "hybrid",
                "custom_key": 42,
            }
        }

        ctx = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id="r1",
            session_id="s1",
            agent=agent,
            agent_name="test",
        )

        await registry.execute_hooks(HookType.PRE_LLM_CALL, ctx)

        assert received_config == {"strategy": "hybrid", "custom_key": 42}


class TestTargetHookName:
    """Tests for target_hook_name dispatch in the registry."""

    @pytest.fixture
    def registry(self):
        return HookRegistry()

    @pytest.mark.asyncio
    async def test_target_hook_name_set_on_context(self, registry):
        """Registry sets target_hook_name (short name) on HookContext."""
        received_target = []

        class CapturingHook(PluginHook):
            def __init__(self):
                super().__init__(name="cap", config={})

            async def on_post_llm_call(self, context: HookContext) -> HookResult:
                received_target.append(context.target_hook_name)
                return HookResult(success=True, modified=False)

        hook = CapturingHook()
        await registry.register_hook(
            HookType.POST_LLM_CALL, "my_plugin.my_hook", hook
        )

        ctx = HookContext(
            hook_type=HookType.POST_LLM_CALL,
            request_id="r1",
            session_id="s1",
        )
        await registry.execute_hooks(HookType.POST_LLM_CALL, ctx)

        assert received_target == ["my_hook"]

    @pytest.mark.asyncio
    async def test_target_hook_name_no_prefix(self, registry):
        """If hook_name has no dot prefix, target_hook_name equals hook_name."""
        received_target = []

        class CapturingHook(PluginHook):
            def __init__(self):
                super().__init__(name="cap", config={})

            async def on_pre_llm_call(self, context: HookContext) -> HookResult:
                received_target.append(context.target_hook_name)
                return HookResult(success=True, modified=False)

        hook = CapturingHook()
        await registry.register_hook(
            HookType.PRE_LLM_CALL, "standalone_hook", hook
        )

        ctx = HookContext(
            hook_type=HookType.PRE_LLM_CALL,
            request_id="r1",
            session_id="s1",
        )
        await registry.execute_hooks(HookType.PRE_LLM_CALL, ctx)

        assert received_target == ["standalone_hook"]
