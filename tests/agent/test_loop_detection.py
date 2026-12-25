"""Tests for tool call loop detection.

Verifies that the ToolCallLoopDetector correctly identifies:
1. Repeated identical tool calls
2. Repeated sequences of tool calls
3. Generates appropriate intervention messages
4. Drops a call repeated past the threshold, and answers it
5. Per-request isolation (no cross-contamination between requests)
"""

import json

import pytest
from pydantic import ValidationError

from agent_system.config.models import AgentConfig
from agent_system.config.models.agent import LoopDetectionConfig
from agent_system.servers.agent.components.tool_call_contract import tool_message_never_ran
from agent_system.servers.agent.loop_detection import (
    ToolCallLoopDetector,
    ToolCallRecord,
)


class TestToolCallRecord:
    """Tests for ToolCallRecord creation and hashing."""
    
    def test_from_tool_call_basic(self):
        """Test creating a record from a basic tool call."""
        tool_call = {
            "id": "call_1",
            "function": {
                "name": "search",
                "arguments": '{"query": "test"}'
            }
        }
        record = ToolCallRecord.from_tool_call(tool_call, step=1)
        
        assert record.tool_name == "search"
        assert record.arguments == {"query": "test"}
        assert record.step == 1
        assert record.arguments_hash  # Should have a hash
    
    def test_identical_args_same_hash(self):
        """Test that identical arguments produce the same hash."""
        tc1 = {
            "function": {"name": "search", "arguments": '{"query": "test", "limit": 10}'}
        }
        tc2 = {
            "function": {"name": "search", "arguments": '{"limit": 10, "query": "test"}'}
        }
        
        r1 = ToolCallRecord.from_tool_call(tc1, step=1)
        r2 = ToolCallRecord.from_tool_call(tc2, step=2)
        
        # Same args, different order -> same hash (due to sort_keys=True)
        assert r1.arguments_hash == r2.arguments_hash
    
    def test_different_args_different_hash(self):
        """Test that different arguments produce different hashes."""
        tc1 = {
            "function": {"name": "search", "arguments": '{"query": "test1"}'}
        }
        tc2 = {
            "function": {"name": "search", "arguments": '{"query": "test2"}'}
        }
        
        r1 = ToolCallRecord.from_tool_call(tc1, step=1)
        r2 = ToolCallRecord.from_tool_call(tc2, step=2)
        
        assert r1.arguments_hash != r2.arguments_hash
    
    def test_signature_format(self):
        """Test signature format for matching."""
        tc = {
            "function": {"name": "my_tool", "arguments": '{"arg": "value"}'}
        }
        record = ToolCallRecord.from_tool_call(tc, step=1)
        
        sig = record.signature()
        assert sig.startswith("my_tool:")
        assert len(sig) > len("my_tool:")


class TestToolCallLoopDetector:
    """Tests for the main loop detector."""
    
    def test_no_loop_with_different_calls(self):
        """Test that different tool calls don't trigger loop detection."""
        detector = ToolCallLoopDetector(exact_match_threshold=3)
        
        calls = [
            {"function": {"name": "search", "arguments": '{"q": "a"}'}},
            {"function": {"name": "search", "arguments": '{"q": "b"}'}},
            {"function": {"name": "read", "arguments": '{"file": "x"}'}},
        ]
        
        for i, call in enumerate(calls):
            result = detector.record_and_check(call, step=i)
            assert not result.is_loop
    
    def test_no_loop_when_interleaved_with_other_tools(self):
        """Test that same tool+args called multiple times with other tools
        in between does NOT trigger exact match - only consecutive calls count."""
        detector = ToolCallLoopDetector(
            exact_match_threshold=3,
            sequence_threshold=99  # Disable sequence detection for this test
        )
        
        target_call = {"function": {"name": "set_task", "arguments": '{"task": "content"}'}}
        other_call = {"function": {"name": "check_status", "arguments": '{"scope": "structure"}'}}
        
        # Pattern: set_task → check_status → set_task → check_status → set_task
        # Total set_task calls = 3, but never more than 1 consecutive
        for i in range(3):
            result = detector.record_and_check(target_call, step=i * 2)
            assert not result.is_loop, f"Should not trigger at call {i+1} (interleaved)"
            if i < 2:
                detector.record_and_check(other_call, step=i * 2 + 1)
    
    def test_exact_match_loop_detected(self):
        """Test detection of identical repeated tool calls."""
        detector = ToolCallLoopDetector(exact_match_threshold=3)
        
        identical_call = {"function": {"name": "search", "arguments": '{"query": "test"}'}}
        
        # First two calls - no loop
        result1 = detector.record_and_check(identical_call, step=0)
        result2 = detector.record_and_check(identical_call, step=1)
        assert not result1.is_loop
        assert not result2.is_loop
        
        # Third call - loop detected!
        result3 = detector.record_and_check(identical_call, step=2)
        assert result3.is_loop
        assert result3.loop_type == "exact"
        assert result3.repetition_count == 3
        assert result3.tool_name == "search"
    
    def test_intervention_message_generated(self):
        """Test that intervention messages are generated for loops."""
        detector = ToolCallLoopDetector(exact_match_threshold=2)
        
        call = {"function": {"name": "failing_tool", "arguments": '{"x": 1}'}}
        
        detector.record_and_check(call, step=0)
        result = detector.record_and_check(call, step=1)
        
        assert result.is_loop
        assert result.intervention
        assert "failing_tool" in result.intervention
        assert "2" in result.intervention  # Count mentioned
    
    def test_a_call_repeated_past_the_threshold_is_dropped_and_no_other(self):
        """The same tool with other arguments is another call: it was dropped along with the repeated one."""
        detector = ToolCallLoopDetector(exact_match_threshold=2, block_after_threshold=3)
        same = {"function": {"name": "read", "arguments": '{"a": 1}'}}
        other = {"function": {"name": "read", "arguments": '{"a": 2}'}}

        results = [detector.record_batch_and_check([same], step=step) for step in range(2)]
        results.append(detector.record_batch_and_check([other, same, same], step=2))
        assert [list(r.dropped) for r in results] == [[], [], []], "another call came in between"
        results = [detector.record_batch_and_check(calls, step=3 + step)
                   for step, calls in enumerate([[same], [same, other], [other]])]
        assert [list(r.dropped) for r in results] == [[], [0], []]
        assert "3 times in a row" in results[1].dropped[0]

    def test_identical_calls_of_one_answer_are_one_question(self):
        """The model has seen no result yet, so it cannot be stuck: five variants of an image are asked for this way."""
        detector = ToolCallLoopDetector(exact_match_threshold=2, sequence_threshold=2, block_after_threshold=5)
        a, b, c = ({"function": {"name": name, "arguments": '{"x": 1}'}} for name in ("tool_a", "tool_b", "tool_c"))

        assert not detector.record_batch_and_check([c, c, c, c, c], step=0).is_loop
        assert not detector.record_batch_and_check([a, b, a, b, a, b], step=1).is_loop
        again = [detector.record_batch_and_check([b, b], step=step) for step in (2, 3)]
        assert [r.repetition_count for r in again] == [2, 3], again

    def test_one_answer_runs_an_identical_call_so_many_times_and_not_more(self):
        detector = ToolCallLoopDetector(block_after_threshold=5)
        a = {"function": {"name": "tool_a", "arguments": '{"x": 1}'}}
        b = {"function": {"name": "tool_a", "arguments": '{"x": 2}'}}

        result = detector.record_batch_and_check([a, a, a, b, a, a, a, a, b], step=0)
        assert not result.is_loop
        assert list(result.dropped) == [6, 7]
        assert "more than 5 times" in result.dropped[6]

    def test_the_same_call_below_its_own_threshold_is_no_sequence(self):
        """Four of them are also a pair, twice: `exact_match_threshold: 5` said nothing against that."""
        detector = ToolCallLoopDetector(exact_match_threshold=5, sequence_threshold=2, block_after_threshold=9)
        call = {"function": {"name": "read", "arguments": '{"x": 1}'}}
        results = [detector.record_and_check(call, step=step) for step in range(5)]
        assert [r.loop_type for r in results] == ["", "", "", "", "exact"]

    def test_batch_check_non_consecutive_across_batches(self):
        """Test that same tool in different batches with other tools in between does NOT trigger."""
        detector = ToolCallLoopDetector(exact_match_threshold=2)
        
        # First batch has tool_a and tool_b
        batch1 = [
            {"function": {"name": "tool_a", "arguments": '{"x": 1}'}},
            {"function": {"name": "tool_b", "arguments": '{"y": 2}'}},
        ]
        result1 = detector.record_batch_and_check(batch1, step=0)
        assert not result1.is_loop
        
        # Second batch has tool_a again, but tool_b was in between → NOT consecutive
        batch2 = [
            {"function": {"name": "tool_a", "arguments": '{"x": 1}'}},
            {"function": {"name": "tool_c", "arguments": '{"z": 3}'}},
        ]
        result2 = detector.record_batch_and_check(batch2, step=1)
        assert not result2.is_loop  # tool_b broke the consecutive chain
    
    def test_sequence_detection(self):
        """Test detection of repeated sequences of tool calls."""
        detector = ToolCallLoopDetector(
            exact_match_threshold=10,  # High to not trigger
            sequence_threshold=2
        )
        
        sequence = [
            {"function": {"name": "step1", "arguments": '{}'}},
            {"function": {"name": "step2", "arguments": '{}'}},
        ]
        
        # First sequence
        for i, call in enumerate(sequence):
            result = detector.record_and_check(call, step=i)
            assert not result.is_loop
        
        # Second sequence - should trigger
        for i, call in enumerate(sequence):
            result = detector.record_and_check(call, step=i + 2)
        
        # The last call of the repeated sequence should detect the loop
        assert result.is_loop
        assert result.loop_type == "sequence"


class TestLoopDetectorConstruction:
    """Construction as on the production path: Agent._create_loop_detector builds
    the detector via ToolCallLoopDetector(**config-dict)."""

    def test_default_config(self):
        """Detector with default parameters."""
        detector = ToolCallLoopDetector()

        assert detector.exact_match_threshold == 3
        assert detector.sequence_threshold == 2
        assert detector.history_size == 20

    def test_custom_config(self):
        """Detector from a config dict (production pattern: **config)."""
        config = {
            "history_size": 30,
            "exact_match_threshold": 5,
            "sequence_threshold": 3,
            "block_after_threshold": 8,
        }

        detector = ToolCallLoopDetector(**config)

        assert detector.exact_match_threshold == 5
        assert detector.sequence_threshold == 3
        assert detector.history_size == 30
        assert detector.block_after_threshold == 8

    def test_disabled_detects_nothing(self):
        """enabled=False (loop_detection.enabled: false) switches every
        strategy off: no sequence, no exact match, no note, no blocking."""
        detector = ToolCallLoopDetector(enabled=False)
        a = {"function": {"name": "a", "arguments": "{}"}}
        b = {"function": {"name": "b", "arguments": "{}"}}

        results = [detector.record_and_check(c, step=i)
                   for i, c in enumerate([a, b, a, b, a, b])]
        results += [detector.record_and_check(a, step=6 + i) for i in range(8)]
        results.append(detector.record_batch_and_check([a, b, a, b, *[a] * 9], step=14))

        for result in results:
            assert not result.is_loop
            assert not result.intervention
            assert not result.drop_call
            assert not result.dropped


class TestInterventionMessages:
    """Tests for intervention message generation."""
    
    def test_gentle_nudge_at_threshold(self):
        """Test gentle message at exactly threshold."""
        detector = ToolCallLoopDetector(exact_match_threshold=2)
        
        call = {"function": {"name": "test_tool", "arguments": '{"arg": "value"}'}}
        
        detector.record_and_check(call, step=0)
        result = detector.record_and_check(call, step=1)
        
        assert "NOTICE" in result.intervention
        assert "test_tool" in result.intervention
    
    def test_warning_above_threshold(self):
        """Test warning message above threshold but before block."""
        detector = ToolCallLoopDetector(
            exact_match_threshold=2,
            block_after_threshold=5
        )
        
        call = {"function": {"name": "test_tool", "arguments": '{"arg": "value"}'}}
        
        for i in range(4):
            result = detector.record_and_check(call, step=i)
        
        assert "WARNING" in result.intervention
    
    def test_critical_at_block_threshold(self):
        """Test critical message when tool is blocked."""
        detector = ToolCallLoopDetector(
            exact_match_threshold=2,
            block_after_threshold=3
        )
        
        call = {"function": {"name": "test_tool", "arguments": '{"arg": "value"}'}}
        
        for i in range(5):
            result = detector.record_and_check(call, step=i)
        
        assert "CRITICAL" in result.intervention or "blocked" in result.intervention.lower()


class TestPerRequestIsolation:
    """Verify that separate ToolCallLoopDetector instances don't share state.

    The Agent creates a fresh detector per request via _create_loop_detector()
    so that concurrent requests and sequential requests don't contaminate each
    other's loop history.
    """

    def test_separate_detectors_dont_share_history(self):
        """Two detectors built from the same config must be independent."""
        config = {"exact_match_threshold": 3, "block_after_threshold": 5}

        det_a = ToolCallLoopDetector(**config)
        det_b = ToolCallLoopDetector(**config)

        call = {"function": {"name": "search", "arguments": '{"q": "x"}'}}

        # Feed 2 identical calls into detector A (just below threshold)
        det_a.record_and_check(call, step=0)
        det_a.record_and_check(call, step=1)

        # Detector B should still be empty — one more call should NOT trigger
        result_b = det_b.record_and_check(call, step=0)
        assert not result_b.intervention, (
            "Fresh detector must not inherit history from another instance"
        )

    def test_sequential_request_isolation(self):
        """Simulates two sequential requests each creating their own detector.

        Even though both requests make the same calls, the second request's
        detector starts fresh and should not trigger based on the first
        request's history.
        """
        config = {"exact_match_threshold": 3, "block_after_threshold": 5}
        call = {"function": {"name": "search", "arguments": '{"q": "x"}'}}

        # --- First "request" ---
        det_1 = ToolCallLoopDetector(**config)
        for step in range(2):
            det_1.record_and_check(call, step=step)
        # det_1 has 2 consecutive identical calls (1 below threshold=3)

        # --- Second "request" (fresh detector) ---
        det_2 = ToolCallLoopDetector(**config)
        result = det_2.record_and_check(call, step=0)
        assert not result.intervention, (
            "Second request's detector must not carry over from first request"
        )

    def test_concurrent_detectors_independent_blocking(self):
        """Simulates two concurrent requests where only one exceeds threshold.

        Detector A receives many repeated calls and triggers blocking.
        Detector B receives the same call once — it must NOT block.
        """
        config = {"exact_match_threshold": 2, "block_after_threshold": 3}
        call = {"function": {"name": "write_file", "arguments": '{"path": "/tmp/x"}'}}

        det_a = ToolCallLoopDetector(**config)
        det_b = ToolCallLoopDetector(**config)

        # Drive detector A past the block threshold
        for step in range(5):
            result_a = det_a.record_and_check(call, step=step)
        assert result_a.drop_call, "Detector A should drop the call"

        # Detector B has only one call — no blocking
        result_b = det_b.record_and_check(call, step=0)
        assert not result_b.intervention
        assert not result_b.drop_call

    def test_construction_produces_independent_instances(self):
        """Two detectors constructed from the same config dict share no
        state (production pattern: per-request detector via **config)."""
        config = {
            "exact_match_threshold": 2,
            "block_after_threshold": 4,
        }
        det_x = ToolCallLoopDetector(**config)
        det_y = ToolCallLoopDetector(**config)

        assert det_x is not det_y, "Construction must not return the same object"
        assert det_x._history is not det_y._history, (
            "Instances must not share the same history deque"
        )


class TestRepeatsWithAnswers:
    """A call repeats only with the same answer: a status query asked the same way
    again and again follows something that moves while its answer changes."""

    @staticmethod
    def _poll(detector, step, answer):
        call = {"id": f"call_{step}", "function": {"name": "get_run", "arguments": '{"run_id": "r1"}'}}
        result = detector.record_and_check(call, step=step)
        detector.record_results([{"role": "tool", "tool_call_id": f"call_{step}", "content": answer}],
                                lambda name: frozenset() if name == "get_run" else None)
        return result

    def test_a_query_answered_anew_each_time_is_no_loop(self):
        detector = ToolCallLoopDetector(exact_match_threshold=3, block_after_threshold=5)
        results = [self._poll(detector, step, f"running {step}s") for step in range(6)]
        assert not any(r.is_loop for r in results), [r.intervention for r in results]
        assert not any(r.drop_call for r in results)

    def test_a_query_answered_the_same_each_time_is_a_loop(self):
        detector = ToolCallLoopDetector(exact_match_threshold=3)
        results = [self._poll(detector, step, "running") for step in range(3)]
        assert [r.is_loop for r in results] == [False, False, True]

    def test_a_streak_of_the_same_answer_counts_from_the_last_change(self):
        detector = ToolCallLoopDetector(exact_match_threshold=3)
        answers = ["a", "b", "b", "b"]
        results = [self._poll(detector, step, answer) for step, answer in enumerate(answers)]
        assert [r.is_loop for r in results] == [False, False, False, True]

    def test_a_sequence_whose_answers_change_is_no_loop(self):
        """A wait between two polls: the pair repeats, the answers do not."""
        detector = ToolCallLoopDetector(sequence_threshold=2)
        results = []
        for step in range(4):
            calls = [{"id": "call_0", "function": {"name": "sleep", "arguments": '{"s": 30}'}},
                     {"id": "call_1", "function": {"name": "get_run", "arguments": '{"run_id": "r1"}'}}]
            results.append(detector.record_batch_and_check(calls, step=step))
            detector.record_results([{"tool_call_id": "call_0", "content": "slept"},
                                     {"tool_call_id": "call_1", "content": f"running {step}"}],
                                    lambda name: frozenset() if name == "get_run" else None)
        assert not any(r.is_loop for r in results), [r.intervention for r in results]

    def test_a_sequence_answered_alike_is_a_loop_once_two_rounds_are_answered(self):
        detector = ToolCallLoopDetector(sequence_threshold=2)
        results = []
        for step in range(3):
            calls = [{"id": "call_0", "function": {"name": "sleep", "arguments": '{"s": 30}'}},
                     {"id": "call_1", "function": {"name": "get_run", "arguments": '{"run_id": "r1"}'}}]
            results.append(detector.record_batch_and_check(calls, step=step))
            detector.record_results([{"tool_call_id": "call_0", "content": "slept"},
                                     {"tool_call_id": "call_1", "content": "running"}],
                                    lambda name: frozenset() if name == "get_run" else None)
        assert [r.is_loop for r in results] == [False, False, True]
        assert results[-1].loop_type == "sequence"

    def test_a_poll_whose_clock_alone_changes_is_a_loop(self):
        """The answer's clock, declared, is left out: a run that stands still repeats."""
        detector = ToolCallLoopDetector(exact_match_threshold=3)
        results = []
        for step in range(3):
            call = {"id": f"call_{step}", "function": {"name": "get_run", "arguments": '{"run_id": "r1"}'}}
            results.append(detector.record_and_check(call, step=step))
            detector.record_results([{"tool_call_id": f"call_{step}",
                                      "content": '{"state": "running", "running_s": %d}' % (10 * step)}],
                                    lambda name: frozenset({"running_s"}) if name == "get_run" else None)
        assert [r.is_loop for r in results] == [False, False, True]

    def test_a_sequence_answered_in_full_counts_without_a_discount(self):
        """One call per step: the pair is answered in full when the next one is asked -- two answered alike
        are a loop then, not one call later."""
        detector = ToolCallLoopDetector(sequence_threshold=2)
        loops = []
        for step in range(4):
            name = "sleep" if step % 2 == 0 else "get_run"
            call = {"id": f"call_{step}", "function": {"name": name, "arguments": "{}"}}
            loops.append(detector.record_and_check(call, step=step).is_loop)
            detector.record_results([{"tool_call_id": f"call_{step}", "content": "A"}],
                                    lambda n: frozenset() if n == "get_run" else None)
        # sleep, get_run(A), sleep, then get_run predicted A -- not answered yet, no evidence
        assert loops == [False, False, False, False]
        call = {"id": "call_4", "function": {"name": "sleep", "arguments": "{}"}}
        assert detector.record_and_check(call, step=4).is_loop, "two answered pairs alike went unseen"

    def test_an_id_used_again_in_a_later_step_leaves_the_earlier_answer(self):
        """A provider numbering its calls per answer (call_0 every step) must not
        write the new answer into the old calls: that made the answers alike."""
        detector = ToolCallLoopDetector(exact_match_threshold=3)
        for step, answer in enumerate(["a", "b"]):
            detector.record_and_check({"id": "call_0", "function": {"name": "t", "arguments": "{}"}}, step=step)
            detector.record_results([{"tool_call_id": "call_0", "content": answer}], lambda name: frozenset())
        result = detector.record_and_check({"id": "call_0", "function": {"name": "t", "arguments": "{}"}}, step=2)
        assert not result.is_loop


@pytest.mark.asyncio
@pytest.mark.parametrize("status_query, changing", [(True, True), (True, False), (False, True)])
async def test_the_agent_loop_hands_the_answers_to_the_detector(caplog, monkeypatch, status_query, changing):
    """Through the real step loop and the real lookup: the run's tool-name mapping names the tool's SERVER, the
    server's declaration the tool. The same call every step, answered anew each time, is no loop for a tool its
    server declares a status query; answered alike it is, and so is any other tool whatever its answers -- those
    cases show the fixture reaches the detector at all."""
    import itertools
    from types import SimpleNamespace

    import test_agent_max_steps_final_call as final_call
    from agent_system.llm.models import ChatMessage
    from agent_system.servers.agent.tool_schema_builder import ToolSchemaBuilder
    from test_reasoning_loop_wiring import _real_agent

    tool = "statusy_get_run"
    monkeypatch.setattr(final_call, "_tool_call", lambda n, args: {
        "id": f"call_{n}", "type": "function", "function": {"name": tool, "arguments": args}})

    async def schemas(self, usable_tools, **kwargs):
        entry = {"type": "function", "function": {"name": tool, "description": "x",
                                                  "parameters": {"type": "object", "properties": {}}}}
        return [entry], {tool: "statusy"}, [tool]
    monkeypatch.setattr(ToolSchemaBuilder, "build_schemas", schemas)

    llm = final_call._LLM(same_args=True, text_on_final="done")
    agent = _real_agent()
    server = SimpleNamespace(status_query_tools={tool: frozenset()} if status_query else {})
    # Only the server's own name finds it, as the registry does.
    agent._get_server_from_any_registry = lambda name: server if name == "statusy" else None
    agent.agent_config.max_steps = 5
    agent._loop_detection_config = {"history_size": 20, "exact_match_threshold": 3, "sequence_threshold": 2,
                                    "block_after_threshold": 5}
    agent.llm = llm
    llm.agent = agent
    count = itertools.count()

    async def answering(**kwargs):
        call = kwargs["tool_calls"][0]
        content = f"running {next(count)}s" if changing else "running"
        yield {"type": "complete", "messages": [ChatMessage(role="tool", tool_call_id=call["id"],
                                                            name=tool, content=content)]}
    agent._tool_execution_manager.execute_tools_streaming = answering
    with caplog.at_level("WARNING"):
        [event async for event in agent.run_events("poll it", request_id="loop_answers", session_id="loop_answers")]

    assert ("Tool loop detected" in caplog.text) is not (status_query and changing), caplog.text[-2000:]


def test_a_tool_that_is_no_status_query_loops_whatever_its_answer_carries():
    """The terminal answers with its execution_time, different every run: the same failing command five times
    is still a loop -- the answer counts only for a declared status query."""
    detector = ToolCallLoopDetector(exact_match_threshold=3, block_after_threshold=5)
    results = []
    for step in range(5):
        call = {"id": f"call_{step}", "function": {"name": "terminal_run", "arguments": '{"command": "pytest"}'}}
        results.append(detector.record_and_check(call, step=step))
        detector.record_results([{"tool_call_id": f"call_{step}",
                                  "content": '{"exit_code": 1, "execution_time": %f}' % (1.5 + step)}],
                                lambda name: frozenset() if name == "get_run" else None)
    assert [r.is_loop for r in results] == [False, False, True, True, True]
    assert results[-1].drop_call


class TestSettings:
    @pytest.mark.parametrize("setting", [
        {"exact_match_threshold": 0, "block_after_threshold": 0}, {"exact_match_threshold": 1},
        {"sequence_threshold": 1}, {"block_after_threshold": 1}, {"history_size": -1}, {"exact_match_treshold": 5},
    ])
    def test_a_value_that_stops_every_call_is_refused(self, setting):
        """0 stopped the first call of every tool, a negative history failed every run at its start."""
        with pytest.raises(ValidationError):
            AgentConfig(loop_detection=setting)

    def test_the_smallest_values_are_allowed(self):
        settings = LoopDetectionConfig(history_size=4, exact_match_threshold=2, sequence_threshold=2,
                                       block_after_threshold=2)
        assert settings.enabled

    @pytest.mark.parametrize("setting, calls, found", [
        ({"exact_match_threshold": 25, "block_after_threshold": 30}, "a" * 25, "exact"),
        ({"exact_match_threshold": 25}, "a" * 25, "dropped"),
        ({"block_after_threshold": 25}, "a" * 25, "dropped"),
        ({"exact_match_threshold": 9999}, "a" * 30, ""),  # as good as switched off
        ({"history_size": 4}, "abcdabcd", "sequence"),
        ({"history_size": 6, "sequence_threshold": 6}, "abcd" * 6, "sequence"),
    ])
    def test_a_history_too_short_for_the_thresholds_is_made_long_enough(self, setting, calls, found):
        """Such a config is no reason to stop the whole process: an agent may set one of the numbers and inherit the
        others."""
        import test_agent_max_steps_final_call as final_call

        agent = final_call._real_agent()
        agent.agent_config = AgentConfig(loop_detection=setting)
        agent._derive_from_config()
        detector = agent._create_loop_detector()
        *_, last = [detector.record_batch_and_check(
            [{"id": "1", "function": {"name": "search", "arguments": json.dumps({"q": call})}}], step)
            for step, call in enumerate(calls)]
        assert ("dropped" if last.dropped else last.loop_type) == found

    def test_an_error_streak_needs_a_step(self):
        with pytest.raises(ValidationError):
            AgentConfig(escalate_error_streak=0)

    def test_a_config_that_still_unblocks_after_steps_loads_and_is_told(self, caplog, monkeypatch):
        monkeypatch.setattr("agent_system.config.models.retired._named", set())
        with caplog.at_level("WARNING"):
            settings = AgentConfig(loop_detection={"auto_unblock_after_steps": 3, "exact_match_threshold": 4})
            AgentConfig(loop_detection={"auto_unblock_after_steps": 3})
        assert settings.loop_detection.exact_match_threshold == 4
        assert caplog.text.count("auto_unblock_after_steps") == 1, caplog.text


class _Asks:
    """A model that makes the given calls (their arguments), one list per answer, then says "done"."""

    model = "test/model"

    def __init__(self, *answers):
        self.answers = list(answers)
        self.seen = []
        self.agent = None

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.seen.append(list(messages))
        if not self.answers:
            yield {"type": "final", "assistant": {"role": "assistant", "content": "done"}}
            return
        yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"{len(self.seen)}.{n}", "type": "function",
             "function": {"name": "missing_tool", "arguments": json.dumps({"a": argument})}}
            for n, argument in enumerate(self.answers.pop(0))]}}


async def _answers(*calls_per_answer) -> tuple[list[tuple[str, bool]], _Asks]:
    """The run's tool messages in their order -- (call id, whether the call was dropped) -- and its model."""
    import test_agent_max_steps_final_call as final_call

    llm = _Asks(*calls_per_answer)
    _, _, stored = await final_call._run(llm, max_steps=len(calls_per_answer) + 1, session="repeated_calls")
    for request in [*llm.seen, stored]:
        assert not final_call._orphans(request), "a call without an answer went into the history"
    return [(m.tool_call_id, tool_message_never_ran(m)) for m in stored if m.role == "tool"], llm


async def test_the_identical_calls_of_one_answer_run():
    answers, llm = await _answers("aaaaa")
    assert answers == [(f"1.{n}", False) for n in range(5)]
    assert "agent.loop_intervention" not in [m.injected_by for m in llm.seen[1]]


async def test_a_repeated_call_is_answered_instead_of_run_and_other_arguments_run():
    answers, llm = await _answers("a", "a", "a", "a", "ba", "a", "b", "a")
    dropped = [call for call, never_ran in answers if never_ran]
    assert dropped == [], "fixture: b came in between, the count starts again"
    answers, llm = await _answers("a", "a", "a", "a", "a", "ab", "b", "a")
    assert [call for call, never_ran in answers if never_ran] == ["5.0", "6.0"], answers
    assert [call for call, _ in answers][4:7] == ["5.0", "6.0", "6.1"], "not in the order of the calls"
    refusal = next(m for m in llm.seen[5] if m.role == "tool" and m.tool_call_id == "5.0")
    assert "5 times in a row" in refusal.content, refusal.content


async def test_a_runaway_answer_runs_its_first_calls_only():
    answers, _ = await _answers("aaaabaaaa")
    assert answers == [(f"1.{n}", n > 5) for n in range(9)]


async def test_a_call_that_is_not_run_leaves_its_event():
    """The chat shows a call by its events: without one it would wait for a result for good."""
    import test_agent_max_steps_final_call as final_call

    events, _, _ = await final_call._run(_Asks("aaaaaaa", "a"), max_steps=3, session="dropped_calls_events")
    refused = [event for event in events if event.get("type") == "tool_error" and event.get("blocked")]
    assert [(event["tool"], event["error"][:7]) for event in refused] == [("missing_tool", "Not run")] * 2, events


async def test_the_end_of_a_run_names_the_calls_of_the_last_answer_that_ran():
    import test_agent_max_steps_final_call as final_call

    events, _, _ = await final_call._run(_Asks("b", "aaaaaaa"), max_steps=1, session="dropped_calls_end")
    [error] = [event["message"] for event in events if event.get("type") == "error"]
    assert error.count("missing_tool") == 5, error


async def test_a_query_refused_as_a_repeat_stays_refused(monkeypatch):
    """The refusal is no answer of the query: taken for one, the query looked changed and ran again."""
    from types import SimpleNamespace

    monkeypatch.setattr("agent_system.servers.agent.server.Agent._resolve_flat_tool_name",
                        lambda self, name: (SimpleNamespace(status_query_tools={"missing_tool": frozenset()}), name))
    answers, _ = await _answers(*"aaaaaaa")
    assert [never_ran for _, never_ran in answers] == [False] * 4 + [True] * 3, answers
