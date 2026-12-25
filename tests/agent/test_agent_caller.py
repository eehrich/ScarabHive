"""AgentCaller — the SAM tool boundary is faked, everything before it is real."""
from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any

import pytest
from pydantic import BaseModel, field_validator
from pydantic.errors import PydanticSchemaGenerationError

from agent_system.core.agent_caller import AgentCaller, parse_json_object, parse_json_value
from agent_system.core.cancellation import CancellationToken


class FakeAgent:
    """Records every SAM call; answers from a scripted queue."""

    def __init__(self, replies: list[dict[str, Any]]) -> None:
        self.replies = list(replies)
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, tool_name: str, params: dict[str, Any]) -> Any:
        self.calls.append((tool_name, params))
        return self.replies.pop(0)


def ok(text: str, instance_id: str = "inst-1") -> dict[str, Any]:
    return {"status": "completed", "instance_id": instance_id, "result": text}


def caller(agent: FakeAgent, **kw: Any) -> AgentCaller:
    return AgentCaller(
        agent, sam_instance="t_sam", session_id="s1", user_id="u1", request_id="r1", **kw,
    )


class Verdict(BaseModel):
    score: int
    issues: list[str]


def test_call_returns_dict_and_forwards_context() -> None:
    agent = FakeAgent([ok('{"a": 1}')])
    c = caller(agent)
    assert asyncio.run(c.call("checker", "task")) == {"a": 1}
    tool, params = agent.calls[0]
    assert tool == "t_sam_manage_sub_agent"
    assert params["operation"] == "create"
    assert params["agent_type"] == "checker"
    assert (params["_session_id"], params["_user_id"], params["_request_id"]) == ("s1", "u1", "r1")
    assert params["_agent"] is agent
    assert c.last_instance_id == "inst-1"
    assert c.counters["checker"] == 1 and c.counters["total"] == 1


def test_schema_failure_is_fed_back_once_to_the_same_instance() -> None:
    agent = FakeAgent([
        ok('{"score": "hoch", "issues": []}', instance_id="inst-7"),
        ok('{"score": 4, "issues": ["x"]}'),
    ])
    c = caller(agent)
    result = asyncio.run(c.call("judge", "task", schema=Verdict))
    assert result == Verdict(score=4, issues=["x"])
    assert len(agent.calls) == 2, "expected exactly one follow-up"
    _, follow = agent.calls[1]
    assert follow["operation"] == "continue"
    assert follow["instance_id"] == "inst-7"
    assert "score" in follow["message"], "feedback must name the failing field"
    assert c.counters["schema_retries"] == 1


def test_schema_failure_twice_counts_as_failed_attempt_and_retries_fresh() -> None:
    agent = FakeAgent([
        ok('{"score": "a", "issues": []}', instance_id="i1"),
        ok('{"score": "b", "issues": []}'),          # follow-up still invalid
        ok('{"score": 1, "issues": []}', instance_id="i2"),  # fresh attempt
    ])
    c = caller(agent, retries=1)
    result = asyncio.run(c.call("judge", "task", schema=Verdict))
    assert result.score == 1
    ops = [p["operation"] for _, p in agent.calls]
    assert ops == ["create", "continue", "create"]


def test_error_status_retries_then_raises() -> None:
    agent = FakeAgent([
        {"status": "error", "error": "boom"},
        {"status": "limit_reached", "error": "full"},
    ])
    c = caller(agent, retries=1)
    with pytest.raises(RuntimeError, match="full"):
        asyncio.run(c.call("x", "task"))
    assert len(agent.calls) == 2


def test_model_fallback_runs_once_with_advanced_model() -> None:
    agent = FakeAgent([
        {"status": "error", "error": "e1"},
        ok('{"ok": true}'),
    ])
    c = caller(agent, retries=0, model_fallback=True)
    assert asyncio.run(c.call("x", "task")) == {"ok": True}
    assert "use_advanced_model" not in agent.calls[0][1]
    assert agent.calls[1][1]["use_advanced_model"] is True


def test_failed_as_content_is_counted_and_retried() -> None:
    agent = FakeAgent([ok("Error: DNS lookup failed"), ok('{"b": 2}')])
    c = caller(agent, retries=1)
    assert asyncio.run(c.call("x", "task")) == {"b": 2}
    assert c.counters["transport_failures"] == 1
    assert c.counters["transport_failures:x"] == 1


def test_text_level_calls_count_transport_failures_too() -> None:
    """The count lives at the transport seam (_create/follow_up_text), not
    in call(): text-level users — a pipeline's wrappers — must be covered, and a
    failed continue counts under ``follow_up`` (it used to count nowhere).

    Both seams now REFUSE the failure as well as counting it. The counting is
    the half that has to survive the refusal: it is what tells an unhealthy
    run from a quiet one afterwards, and what distinguishes "the report was
    clean" from "the reviewer died".
    """
    agent = FakeAgent([
        ok("Error: DNS lookup failed"),
        ok("Cancelled: run aborted"),
    ])
    c = caller(agent)
    with pytest.raises(RuntimeError, match="did not answer"):
        asyncio.run(c.call_text("x", "task"))
    with pytest.raises(RuntimeError, match="did not answer"):
        asyncio.run(c.follow_up_text("inst-1", "again"))
    assert c.counters["transport_failures"] == 2
    assert c.counters["transport_failures:x"] == 1
    assert c.counters["transport_failures:follow_up"] == 1


def test_empty_result_is_an_error() -> None:
    agent = FakeAgent([ok("   ")])
    c = caller(agent, retries=0)
    with pytest.raises(RuntimeError, match="empty"):
        asyncio.run(c.call_text("x", "task"))


def test_cancellation_is_checked_before_each_attempt() -> None:
    token = CancellationToken("r1")
    token.cancel()
    agent = FakeAgent([ok("{}")])
    c = caller(agent, cancellation_token=token)
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(c.call("x", "task"))
    assert agent.calls == [], "must not spawn after cancel"


def test_follow_up_uses_continue_and_parses() -> None:
    agent = FakeAgent([ok('{"n": 1}')])
    c = caller(agent)
    assert asyncio.run(c.follow_up("inst-9", "again")) == {"n": 1}
    _, p = agent.calls[0]
    assert p["operation"] == "continue" and p["instance_id"] == "inst-9" and p["message"] == "again"


def test_progress_hook_receives_start_and_end() -> None:
    lines: list[str] = []

    async def note(s: str) -> None:
        lines.append(s)

    agent = FakeAgent([ok("{}")])
    asyncio.run(caller(agent, progress=note).call("writer", "t"))
    assert [ln[0] for ln in lines] == ["▶", "✓"]


# -- parsing ------------------------------------------------------------------

def test_parse_html_escaped_json_is_healed() -> None:
    text = "<pre><code>{&quot;issues&quot;: [{&quot;code&quot;: &quot;X1&quot;}]}</code></pre>"
    assert parse_json_object(text) == {"issues": [{"code": "X1"}]}


def test_parse_html_paragraph_form_is_healed() -> None:
    text = '<p>{<br>  "a": 1<br>}</p>'
    assert parse_json_object(text) == {"a": 1}


def test_parse_json_in_prose_and_fences() -> None:
    assert parse_json_object('Here you go:\n```json\n{"a": 1}\n```\nDone.') == {"a": 1}


@pytest.mark.parametrize("wrapper", ["{}", "Here you go:\n```json\n{}\n```\nDone."])
def test_a_valid_answer_that_quotes_a_code_block_is_read(wrapper) -> None:
    answer = {"summary": "Run ```bash\npytest -q\n``` first", "score": 7}
    assert parse_json_object(wrapper.replace("{}", json.dumps(answer))) == answer


def test_parse_array_first_object_or_error() -> None:
    assert parse_json_object('[{"a": 1}, {"a": 2}]') == {"a": 1}
    assert parse_json_value('[1, 2]') == [1, 2]
    with pytest.raises(ValueError):
        parse_json_object("[1, 2]")
    with pytest.raises(ValueError):
        parse_json_object("no json here at all")


# -- review findings pinned ------------------------------------------------------

def test_cancelled_status_is_a_failure() -> None:
    agent = FakeAgent([{"status": "cancelled", "instance_id": "i", "result": "Cancelled: user"}])
    with pytest.raises(RuntimeError, match="cancelled"):
        asyncio.run(caller(agent, retries=0).call("x", "t"))


def test_follow_up_retries_on_bad_json_and_empty() -> None:
    agent = FakeAgent([
        {"status": "completed", "result": ""},
        {"status": "completed", "result": "not json"},
        {"status": "completed", "result": '{"ok": 1}'},
    ])
    c = caller(agent, retries=2)
    assert asyncio.run(c.follow_up("inst", "again")) == {"ok": 1}
    assert len(agent.calls) == 3
    assert all(p["operation"] == "continue" for _, p in agent.calls)


def test_counters_mapping_is_shared_with_the_run() -> None:
    shared: dict[str, int] = {}
    agent = FakeAgent([ok("Error: net"), ok("{}")])
    asyncio.run(caller(agent, counters=shared, retries=1).call("x", "t"))
    assert shared["total"] == 1 and shared["transport_failures"] == 1


def test_negative_retries_still_make_one_attempt() -> None:
    agent = FakeAgent([{"status": "error", "error": "boom"}])
    with pytest.raises(RuntimeError, match="boom"):
        asyncio.run(caller(agent, retries=-3).call("x", "t"))


def test_concurrent_calls_feed_schema_errors_to_their_own_instance() -> None:
    """Two calls under gather. A's create returns first, then A yields (progress
    hook) and B's create returns — so ``last_instance_id`` is B's when A
    validates. A's schema feedback must still go to A's own instance."""

    box: dict[str, AgentCaller] = {}

    class ScriptedAgent:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []
            self.a_done = asyncio.Event()

        async def call_tool(self, tool_name: str, params: dict[str, Any]) -> Any:
            self.calls.append(params)
            if params["operation"] == "create":
                if params["agent_type"] == "A":
                    self.a_done.set()
                    return ok('{"score": "bad", "issues": []}', instance_id="inst-A")
                await self.a_done.wait()
                return ok('{"score": 2, "issues": []}', instance_id="inst-B")
            # Precondition of this test: by the time A asks for its follow-up,
            # B's create has already overwritten the shared field. Without this
            # the assertion below would hold trivially.
            assert box["c"].last_instance_id == "inst-B", "interleaving did not happen"
            return ok('{"score": 1, "issues": []}', instance_id=params["instance_id"])

    async def yield_once(_: str) -> None:
        await asyncio.sleep(0)

    agent = ScriptedAgent()
    c = caller(agent, progress=yield_once)  # type: ignore[arg-type]
    box["c"] = c

    async def run() -> tuple[Any, Any]:
        return await asyncio.gather(
            c.call("A", "t", schema=Verdict), c.call("B", "t", schema=Verdict),
        )

    a, b = asyncio.run(run())
    assert (a.score, b.score) == (1, 2)
    follow_ups = [p for p in agent.calls if p["operation"] == "continue"]
    assert [p["instance_id"] for p in follow_ups] == ["inst-A"]


class TestParseJsonValueRepairGuard:
    """Review 2026-08-19 (a pipeline's switch to the core parser): repair_json extracts
    dict-free number lists out of prose ("see items [1] and [2]") — accepting
    those as a result means no retry and a silent "0 findings"."""

    def test_repaired_dict_free_list_raises(self):
        with pytest.raises(ValueError):
            parse_json_value("I checked the scene. See items [1] and [2] in the text.")

    def test_repaired_list_with_objects_passes_through(self):
        value = parse_json_value('Findings: [{"code": "W1"}, {"code": "W2"}] done.')
        assert isinstance(value, list) and len(value) == 2

    def test_bare_dict_free_array_still_valid_via_fast_path(self):
        assert parse_json_value("[1, 2, 3]") == [1, 2, 3]

    @pytest.mark.parametrize("answer, value", [
        ('Done.\n{"issues": [1]}\nSee {x} and [note].', {"issues": [1]}),
        ('The files of [note]:\n["a.py", "b.py"]\nThat is all.', ["a.py", "b.py"])], ids=["object", "names"])
    def test_a_value_on_its_own_line_wins_over_the_brackets_of_the_prose(self, answer, value):
        assert parse_json_value(answer) == value

    def test_of_a_list_with_one_broken_item_no_other_is_lost(self):
        assert parse_json_value('[\n{"id": 1},\n{"id": 2,}\n]') == [{"id": 1}, {"id": 2}]


class TestAFailureIsNeverAResult:
    """The transport seam refuses it, so no caller can persist it.

    ``ok()`` is the production shape: the manager labels a failed run
    ``status="completed"`` and puts the failure in ``result``, so the status
    check waves it through. The text callers have no retry
    (``_call_sub_agent`` is a single attempt) and write what they get --
    a finalize step into a report's stored summary, a drafting step into
    each section's summary.
    One 429 and the transport's complaint is a report's published summary.
    """

    FAILURE = "Error: Agent execution failed: Error code: 429 - {'error': {'x': 1}}"

    @pytest.mark.asyncio
    async def test_call_text_refuses_it_instead_of_returning_it(self):
        agent = FakeAgent([ok(self.FAILURE)])

        with pytest.raises(RuntimeError, match="did not answer"):
            await caller(agent).call_text("report_summarizer", "fasse zusammen")

    @pytest.mark.asyncio
    async def test_follow_up_text_refuses_it_too(self):
        agent = FakeAgent([ok("{}"), ok(self.FAILURE)])
        c = caller(agent)
        await c.call_text("agent_x", "erst ein guter Lauf")

        with pytest.raises(RuntimeError, match="did not answer"):
            await c.follow_up_text("inst-1", "und jetzt weiter")

    @pytest.mark.asyncio
    async def test_the_structured_path_retries_it(self):
        """``call()`` wraps the attempt, so the raise becomes a retry -- which
        is what a transient network fault deserves. Second attempt answers."""
        agent = FakeAgent([ok(self.FAILURE), ok('{"score": 1, "issues": []}')])

        result = await caller(agent, retries=1).call("agent_x", "task", schema=Verdict)

        assert result.score == 1
        assert len(agent.calls) == 2, "the failure was not retried"

    @pytest.mark.asyncio
    async def test_a_real_answer_is_untouched(self):
        """The guard is narrow: only the two markers, and only at the START.

        The witness has to CONTAIN the marker without beginning with it, or
        the boundary is untested -- an earlier version used "Error codes are
        covered in section 3.", which has no colon at all, and the mutation
        "match the marker anywhere" stayed green. A section summary quoting a
        machine is the ordinary case, not a contrived one.
        """
        summary = 'Abschnitt 3: Der Funk meldet "Error: Kein Signal", und die Technik stutzt.'
        agent = FakeAgent([ok(summary)])

        text = await caller(agent).call_text("section_summarizer", "task")

        assert text == summary


class TestATransportFailureIsNotAFormatProblem:
    """A sub-agent that never answered hands its failure back AS its answer.

    Measured on the server (2026-09-04 21:21:45): a model burned
    131_072 output tokens, 131_070 of them on reasoning, and produced nothing.
    ``_count_transport_failure`` logged "did NOT answer (transport/lifecycle,
    NOT a format problem)" -- and one millisecond later the parser logged
    "JSON parse failed after all strategies". What reached the pipeline, and
    the operator reading it, was "Could not parse JSON from sub-agent": the
    wrong end of the problem.
    """

    #: verbatim from logs/api.log, the whole message -- an earlier version of
    #: this witness quoted only its first sentence and still called itself
    #: verbatim
    REAL = ("Error: LLM hit its output token limit without producing any content "
            "(finish_reason=length, completion_tokens=131072, of which "
            "reasoning=131070). The model exhausted its budget before answering "
            "— lower the thinking/reasoning level, raise max_tokens, or use "
            "a different model.")

    #: The reason the guard is the FIRST thing the parser does. Every one of
    #: these carries a brace span, so ``repair_json`` used to return the
    #: provider's error body as if the sub-agent had answered it -- and the
    #: caller's ``parsed.get("issues", [])`` then read "0 findings" with no
    #: exception and no retry. Sources: sub_agent_manager/server.py wraps the
    #: agent's message, servers/agent/mixins/run.py stringifies the provider
    #: exception, and provider SDKs stringify with their JSON body.
    ERROR_BODIES_THAT_USED_TO_PARSE = [
        "Error: Agent execution failed: Error code: 429 - "
        "{'error': {'message': 'Rate limit', 'type': 'rate_limit_error'}}",
        'Error: LLM call failed after 3 retries: {"type": "overloaded_error"}',
        'Cancelled: [{"issue": 1}]',
    ]

    def test_the_message_names_the_cause_not_the_json(self):
        with pytest.raises(ValueError) as excinfo:
            parse_json_value(self.REAL)

        message = str(excinfo.value)
        assert "did not answer" in message, message
        assert "token limit" in message, "the cause itself has to survive into the message"
        assert "parse JSON" not in message, message

    def test_it_does_not_log_a_parse_failure(self, caplog):
        """The misleading half: a warning that contradicts the one two
        functions up, in the same millisecond."""
        with caplog.at_level(logging.WARNING, logger="agent_system.core.agent_caller"):
            with pytest.raises(ValueError):
                parse_json_value(self.REAL)

        assert not [r for r in caplog.records if "JSON parse failed" in r.getMessage()],             [r.getMessage() for r in caplog.records]

    def test_a_real_parse_failure_still_says_so(self):
        """The other way, or the branch above would swallow the case it is
        named after. Text that is simply not JSON keeps its own message."""
        with pytest.raises(ValueError, match="Could not parse JSON"):
            parse_json_value("the reviewer thought about it and gave up")

    @pytest.mark.parametrize("body", ERROR_BODIES_THAT_USED_TO_PARSE)
    def test_an_error_body_is_never_read_as_an_answer(self, body):
        """The placement test, and the one that measures the real damage.

        Move the guard back behind the parse attempts and every one of these
        comes out as a dict again -- silently, because a transport failure
        that PARSES raises nothing, retries nothing, and reads downstream as
        an empty finding list. The version of this guard that sat at the end
        of the function caught only the brace-free minority.
        """
        with pytest.raises(ValueError, match="did not answer"):
            parse_json_value(body)

    @pytest.mark.parametrize("answer,expected", [
        ('{"a": 1}', {"a": 1}),
        ('```json\n{"b": 2}\n```', {"b": 2}),
        ("Here it is: {\"c\": 3}, done.", {"c": 3}),
        ('[{"d": 4}]', [{"d": 4}]),
    ])
    def test_an_early_return_must_not_swallow_a_real_answer(self, answer, expected):
        """The other direction. The guard is now the first thing the parser
        does, so it has to be narrow: only the two markers the sub-agent
        manager itself prepends, nothing that merely mentions an error."""
        assert parse_json_value(answer) == expected

    def test_an_answer_that_only_talks_about_errors_still_parses(self):
        """A reviewer reporting on errors is not a failed reviewer -- the
        marker has to be at the START, not anywhere in the text."""
        assert parse_json_value('{"issues": ["Error: the ship sank twice"]}') == {
            "issues": ["Error: the ship sank twice"]
        }


def test_a_schema_call_hands_the_sam_exactly_what_it_always_did() -> None:
    """Structured output (F11) is opt-in for the run, and AgentCaller does not opt in: its schema
    stays a prompt-and-validate contract. What reaches the SAM for a schema call -- and so what the
    sub-agent's run is started with -- is the same key set as before F11, create and follow-up."""
    agent = FakeAgent([
        ok('{"score": "hoch", "issues": []}', instance_id="inst-7"),
        ok('{"score": 4, "issues": []}'),
    ])
    asyncio.run(caller(agent).call("judge", "task", schema=Verdict))
    (_, create), (_, follow) = agent.calls
    runtime = {"_session_id", "_user_id", "_request_id", "_agent", "_pauses"}
    assert set(create) == {"operation", "agent_type", "task", "blocking"} | runtime
    assert set(follow) == {"operation", "instance_id", "message"} | runtime
    assert create["_pauses"] is follow["_pauses"] is False


def ended(outcome: str, text: str) -> dict[str, Any]:
    """The manager's answer for a blocking run: ``status`` says that it is over, ``outcome`` how it ended."""
    return {**ok(text), "outcome": outcome}


class TestTheRunsOutcomeDecides:
    """How a run ended is told by the manager's ``outcome``, not read out of the text."""

    @pytest.mark.parametrize("outcome, text", [
        ("error", "the model refused it"),
        ("cancelled", "stopped by the user"),
        ("paused", "Paused: stopped before step 1 because the user wrote to the conversation."),
    ])
    async def test_only_a_completed_run_gave_an_answer(self, outcome, text):
        agent = FakeAgent([ended(outcome, text), ended(outcome, text)])
        c = caller(agent)
        with pytest.raises(RuntimeError, match="did not answer"):
            await c.call_text("writer", "task")
        with pytest.raises(RuntimeError, match="did not answer"):
            await c.follow_up_text("inst-1", "again")
        assert c.counters["transport_failures"] == 2
        assert c.counters["transport_failures:writer"] == c.counters["transport_failures:follow_up"] == 1

    async def test_an_answer_may_begin_with_the_word_error(self):
        text = "Error: is the word the log repeats forty times."
        c = caller(FakeAgent([ended("completed", text)]))
        assert await c.call_text("writer", "task") == text
        assert "transport_failures" not in c.counters


class TestWhatIsNotTriedAgain:
    REFUSALS = [
        {"status": "limit_reached", "error": "Maximum number of active sub-agents reached"},
        {"status": "error", "error": "not allowed by this sub-agent manager", "error_type": "agent_blocked"},
        ended("cancelled", "Cancelled: stopped by the user"),
    ]

    @pytest.mark.parametrize("reply", REFUSALS)
    async def test_what_the_next_try_would_meet_again(self, reply):
        agent = FakeAgent([dict(reply) for _ in range(4)])
        c = caller(agent, retries=2, model_fallback=True)
        with pytest.raises(RuntimeError):
            await c.call("writer", "task")
        assert len(agent.calls) == 1
        with pytest.raises(RuntimeError):
            await c.follow_up("inst-1", "again")
        assert len(agent.calls) == 2

    @pytest.mark.parametrize("retries", [0, 2])
    async def test_a_run_stopped_together_with_its_caller_ends_the_call_as_cancelled(self, retries):
        token = CancellationToken("r1")

        class StoppedMeanwhile(FakeAgent):
            async def call_tool(self, tool_name: str, params: dict[str, Any]) -> Any:
                token.cancel()
                return await super().call_tool(tool_name, params)

        agent = StoppedMeanwhile([ended("cancelled", "Cancelled: Request was cancelled")])
        with pytest.raises(asyncio.CancelledError):
            await caller(agent, retries=retries, cancellation_token=token).call("writer", "task")

    async def test_a_schema_that_cannot_be_checked_starts_no_run(self):
        class NotAModel:
            pass

        agent = FakeAgent([ok('{"a": 1}') for _ in range(3)])
        c = caller(agent)
        with pytest.raises(PydanticSchemaGenerationError):
            await c.call("judge", "task", schema=NotAModel)
        with pytest.raises(PydanticSchemaGenerationError):
            await c.follow_up("inst-1", "again", schema=NotAModel)
        assert agent.calls == []


async def test_the_feedback_has_one_line_per_error() -> None:
    class Picky(BaseModel):
        score: int

        @field_validator("score")
        @classmethod
        def _in_range(cls, value: int) -> int:
            if value < 1:
                raise ValueError("too low; the scale starts at 1")
            return value

    agent = FakeAgent([ok('{"score": 0}'), ok('{"score": 3}')])
    assert (await caller(agent).call("judge", "task", schema=Picky)).score == 3
    lines = [line for line in agent.calls[1][1]["message"].splitlines() if line.startswith("- ")]
    assert len(lines) == 1 and "too low; the scale starts at 1" in lines[0], lines


class TestEveryValueOfAnAnswerIsRead:
    """No object of an answer goes missing on the way: each value is read from where it opens to its own end."""

    @pytest.mark.parametrize("text, expected", [
        ('Result: [{"id": 1}]', [{"id": 1}]),
        ('Result: [{"id": 1}, {"id": 2}] -- that is all.', [{"id": 1}, {"id": 2}]),
        ('{"id": 1}\n{"id": 2}\n{"id": 3}', [{"id": 1}, {"id": 2}, {"id": 3}]),
        ('{"id": 1},\n{"id": 2}', [{"id": 1}, {"id": 2}]),
        ('{"summary": "ok"}\n[{"id": 3}]', [{"summary": "ok"}, [{"id": 3}]]),
        # cut off by the output limit: a list stays one, with every item that got through
        ('[{"id": 1}, {"id": 2}, {"id": 3, "te', [{"id": 1}, {"id": 2}, {"id": 3}]),
        ('Here: [{"id": 1}, {"id": 2, "te', [{"id": 1}, {"id": 2}]),
        ('[{"id": 1},]\nThat is all, see {x}.', [{"id": 1}]),
    ])
    def test_the_items_of_a_list(self, text, expected):
        assert parse_json_value(text) == expected

    @pytest.mark.parametrize("text, expected", [
        ('{"a": 1}\nNote: {x} stays a placeholder, see [2].', {"a": 1}),
        ('{"a": 1,}\nNote: see [2].', {"a": 1}),
        ('The set {x} is empty, as in [1]: {"issues": []}', {"issues": []}),
        # the first one was a draft: same fields, corrected after a sentence
        ('I considered {"score": 1, "why": []} but decided:\n{"score": 9, "why": ["a"]}',
         {"score": 9, "why": ["a"]}),
        # said twice
        ('{"a": 1}\n\n{"a": 1}', {"a": 1}),
        ('{"a": 1} {}', {"a": 1}),
        # a line break as it stands inside a string is no damage
        ('Here: {"text": "one\ntwo", "n": 1}', {"text": "one\ntwo", "n": 1}),
    ])
    def test_what_stands_around_an_object_is_no_part_of_it(self, text, expected):
        assert parse_json_value(text) == expected

    @pytest.mark.parametrize("text, expected", [
        # numbered, or with ids of their own
        ('Scene 1: {"mood": "calm"}\nScene 2: {"mood": "tense"}', [{"mood": "calm"}, {"mood": "tense"}]),
        ('### Scene 1\n\n{"ok": true}\n\n### Scene 2\n\n{"ok": true}', [{"ok": True}, {"ok": True}]),
        ('Scene 1: {"mood": "calm"}\nScene 2:\n{"mood": "tense"}', [{"mood": "calm"}, {"mood": "tense"}]),
        ('The first:\n{"id": 1, "mood": "calm"}\nThe second:\n{"id": 2, "mood": "calm"}',
         [{"id": 1, "mood": "calm"}, {"id": 2, "mood": "calm"}]),
        # more than a draft and its answer
        ('The low {"score": 1}, the middle {"score": 5}, the high {"score": 9}', [{"score": 1}, {"score": 5}, {"score": 9}]),
        # the first on the line that announces them
        ('The scenes: {"id": 1}\n{"id": 2}', [{"id": 1}, {"id": 2}]),
        # lists of lists, also of names
        ('Groups:\n[["a", "b"], ["c"]]', [["a", "b"], ["c"]]),
    ])
    def test_items_with_words_between_them_stay(self, text, expected):
        assert parse_json_value(text) == expected

    @pytest.mark.parametrize("text, expected", [
        ('Draft: {"score": 1}. Final: {"score": 9}', {"score": 9}),
        ('{"score": 1}\nNo, on a second look:\n{"score": 9}', {"score": 9}),
        ('Scene 1:\n{"id": 1, "mood": "calm"}\nNow corrected:\n{"id": 1, "mood": "tense"}', {"id": 1, "mood": "tense"}),
        # a line of its own counts before a sentence, whichever comes first
        ('{"score": 9}\n\nWithout the ending it would be {"score": 1}.', {"score": 9}),
        ('The last one had {"score": 1}, this one:\n\n{"score": 9}', {"score": 9}),
        ('{"score": 9}\nA failure would read {"error": "none"}.', {"score": 9}),
    ])
    def test_of_a_draft_or_a_mention_and_the_answer_the_answer_counts(self, text, expected):
        assert parse_json_value(text) == parse_json_object(text) == expected

    FINDINGS = {"approved": False, "issues": [{"scene": 5}, {"scene": 7}]}

    @pytest.mark.parametrize("text", [
        '%s\n\nIf nothing had been wrong, the answer would be {"approved": true, "issues": []}.',
        '%s\n\nWithout findings it is:\n{"approved": true, "issues": []}',
        'I found %s. Without findings it is {"approved": true, "issues": []}.',
        'I found %s. Without findings it is:\n{"approved": true, "issues": []}',
        'The form is {"approved": true, "issues": []}. The answer:\n%s',
        'The form is:\n{"approved": true, "issues": []}\nThe answer is %s',
    ])
    def test_an_answer_without_findings_never_takes_the_place_of_one_with_them(self, text):
        text %= json.dumps(self.FINDINGS)
        assert parse_json_value(text) == parse_json_object(text) == self.FINDINGS

    def test_nor_for_a_caller_that_wants_one_object_of_several(self):
        assert parse_json_object('{"issues": [{"scene": 5}], "score": 3}\n{"issues": []}') == {"issues": [{"scene": 5}], "score": 3}
        assert parse_json_object('{"issues": [{"scene": 5},]}\nFixed, it is:\n{"issues": []}') == {"issues": [{"scene": 5}]}, "damaged"

    @pytest.mark.parametrize("text", ["[" * 32_000, "[ " * 16_000, "[\n" * 16_000, '{"a":' * 32_000],
                             ids=["brackets", "spaced", "lines", "objects"])
    def test_a_model_that_only_opens_brackets_is_refused_at_once(self, text):
        """Seconds of reading would hold up every other run of the process."""
        started = time.perf_counter()
        with pytest.raises(ValueError, match="Could not parse JSON"):
            parse_json_value(text)
        assert time.perf_counter() - started < 3

    @pytest.mark.parametrize("text, expected", [
        ("{score: 5, issues: [{\"code\": \"W1\"}]}", {"score": 5, "issues": [{"code": "W1"}]}),
        ('{ // the verdict\n "a": 1 }', {"a": 1}),
        ("{'a': True, 'b': 1}", {"a": True, "b": 1}),
        ("{\u201ca\u201d: 1}", {"a": 1}),
        ('{"text": "He said "no" twice", "n": 1}', {"text": 'He said "no" twice', "n": 1}),
        ('{"issues": [{"id": 1}, {"id": 2, "te', {"issues": [{"id": 1}, {"id": 2}]}),
    ])
    def test_what_is_no_valid_json_is_repaired_as_a_whole(self, text, expected):
        assert parse_json_value(text) == expected

    def test_a_repair_is_said(self, caplog):
        with caplog.at_level(logging.WARNING, logger="agent_system.core.agent_caller"):
            parse_json_value('{"a": 1}')
            assert not caplog.records, "nothing was repaired"
            parse_json_value('[{"id": 1}, {"id": 2, "te')
        assert len(caplog.records) == 1 and "repaired" in caplog.records[0].getMessage()

    @pytest.mark.parametrize("scalar", ["42", "null", "true", '"done"'])
    def test_a_scalar_is_no_result(self, scalar):
        with pytest.raises(ValueError, match="Could not parse JSON"):
            parse_json_value(scalar)

    def test_a_caller_that_wants_one_object_gets_the_last(self):
        assert parse_json_object('{"plan": "look"}\n{"score": 9}') == {"score": 9}
        assert asyncio.run(caller(FakeAgent([ok('{"plan": "look"}\n{"score": 9}')])).call("x", "t")) == {"score": 9}

    @pytest.mark.parametrize("text, expected", [
        ("<p>Result:</p><pre><code>[{&quot;id&quot;: 1}]</code></pre>", [{"id": 1}]),
        # valid JSON that carries HTML in a text field stays as it is, also after a sentence
        ('Result: {"text": "<p>one</p>"}', {"text": "<p>one</p>"}),
        # HTML and cut off
        ("<pre><code>[{&quot;id&quot;: 1}, {&quot;id&quot;: 2, &quot;te", [{"id": 1}, {"id": 2}]),
    ])
    def test_json_that_arrives_as_html(self, text, expected):
        assert parse_json_value(text) == expected
