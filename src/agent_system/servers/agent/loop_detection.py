"""Detects a run that calls the same tools over and over without getting anywhere.

Two patterns: the same call again and again, and the same short sequence of calls again and again. The run gets a
note first; a call repeated past ``block_after_threshold`` does not run any more (mixins/llm_loop/tool_step.py).
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Tuple

from ...utils.json_utils import repair_json

#: Calls in the longest series that is looked for.
_LONGEST_SEQUENCE = 4


def _content_hash(content: Any, ignore: frozenset = frozenset()) -> str:
    """The answer's fingerprint; a JSON object answer without the top-level keys in *ignore* (a clock)."""
    if ignore:
        try:
            parsed = json.loads(content) if isinstance(content, str) else content
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            content = {key: value for key, value in parsed.items() if key not in ignore}
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, default=str)
    return hashlib.md5(text.encode(), usedforsecurity=False).hexdigest()[:12]


@dataclass
class ToolCallRecord:
    """One tool call of the run.

    A status query (``status_query`` in its schema: a run's progress, a job's state) is asked the same way again and
    again by design. It repeats only with the same answer too, its clock left out. Until it has run it is taken to
    get the answer of its last identical call; record_results puts the real one in (``answered``). Any other tool
    keeps an empty answer: the call alone decides.
    """
    tool_name: str
    arguments_hash: str
    arguments: Dict[str, Any]
    step: int
    call_id: str = ""
    result_hash: str = ""
    answered: bool = False

    @classmethod
    def from_tool_call(cls, tool_call: Dict[str, Any], step: int) -> "ToolCallRecord":
        func = tool_call.get("function", {})
        tool_name = func.get("name", "unknown")
        args_str = func.get("arguments", "{}")
        
        try:
            if isinstance(args_str, str):
                arguments = json.loads(args_str)
            else:
                arguments = args_str or {}
        except json.JSONDecodeError:
            repaired = repair_json(args_str)
            arguments = repaired if repaired is not None and isinstance(repaired, dict) else {"_raw": args_str}
        
        args_hash = hashlib.md5(
            json.dumps(arguments, sort_keys=True, default=str).encode(), usedforsecurity=False
        ).hexdigest()[:12]
        
        return cls(
            tool_name=tool_name,
            arguments_hash=args_hash,
            arguments=arguments,
            step=step,
            call_id=str(tool_call.get("id") or ""),
        )

    def call_key(self) -> str:
        """The call alone: tool and arguments."""
        return f"{self.tool_name}:{self.arguments_hash}"

    def signature(self) -> str:
        """The call and its answer: what has to repeat for a loop."""
        return f"{self.call_key()}:{self.result_hash}"


@dataclass
class LoopDetectionResult:
    """What the detector says to a call, or to all calls of an answer."""
    is_loop: bool = False
    loop_type: str = ""  # "exact", "sequence"
    tool_name: str = ""
    repetition_count: int = 0
    intervention: str = ""  # the note the model gets
    drop_call: bool = False  # this call is not to run
    #: The calls of an answer that are not to run: position -> what the model reads instead of a result.
    dropped: Dict[int, str] = field(default_factory=dict)


class ToolCallLoopDetector:
    """The recent tool calls of one run, and whether they go round in circles.

    Only what follows directly counts: the same call with another one in between is a retry, not a loop. What
    counts is the times the model asked, not the calls: it sees no result before its answer is complete, so
    identical calls side by side in one answer (five variants of an image) are one question.
    """

    def __init__(
        self,
        history_size: int = 20,
        exact_match_threshold: int = 3,
        sequence_threshold: int = 2,
        block_after_threshold: int = 5,
        enabled: bool = True,
    ):
        """The thresholds are config/models/agent.py's LoopDetectionConfig; *enabled* False finds nothing and drops
        nothing. A history too short to reach a threshold is made long enough."""
        self.enabled = enabled
        self.history_size = max(history_size, exact_match_threshold, block_after_threshold,
                                _LONGEST_SEQUENCE * sequence_threshold)
        self.exact_match_threshold = exact_match_threshold
        self.sequence_threshold = sequence_threshold
        self.block_after_threshold = block_after_threshold
        self._history: deque[ToolCallRecord] = deque(maxlen=self.history_size)
        self._current_step: int = 0

    def _count_consecutive_from_tail(self, signature: str) -> int:
        """How many times in a row the newest calls are this one."""
        count = 0
        for record in reversed(self._history):
            if record.signature() != signature:
                break
            count += 1
        return count

    def record_and_check(self, tool_call: Dict[str, Any], step: int) -> LoopDetectionResult:
        """Record one call of the answer of *step*; a loop when it repeats what came directly before it."""
        if not self.enabled:
            return LoopDetectionResult()
        return self._check(ToolCallRecord.from_tool_call(tool_call, step))

    def _check(self, record: ToolCallRecord) -> LoopDetectionResult:
        self._current_step = record.step
        # Not run yet: taken to get the answer its last identical call got (record_results corrects it).
        record.result_hash = next((r.result_hash for r in reversed(self._history)
                                   if r.call_key() == record.call_key()), "")
        newest = self._history[-1] if self._history else None
        if newest is None or (newest.step, newest.signature()) != (record.step, record.signature()):
            self._history.append(record)

        count = self._count_consecutive_from_tail(record.signature())
        if count >= self.exact_match_threshold:
            return LoopDetectionResult(
                is_loop=True, loop_type="exact", tool_name=record.tool_name, repetition_count=count,
                intervention=self._generate_intervention_message(record, count),
                drop_call=count >= self.block_after_threshold)
        repeated = self._check_sequence_pattern()
        if repeated:
            sequence, count = repeated
            return LoopDetectionResult(
                is_loop=True, loop_type="sequence", tool_name=record.tool_name, repetition_count=count,
                intervention=self._generate_sequence_intervention(sequence))
        return LoopDetectionResult(tool_name=record.tool_name)

    def record_batch_and_check(self, tool_calls: List[Dict[str, Any]], step: int) -> LoopDetectionResult:
        """Record the calls of one answer: the loop with the most repetitions, and the calls that are not to run --
        one asked for the ``block_after_threshold``-th time in a row, and the identical ones of a single answer
        beyond that many."""
        worst = LoopDetectionResult()
        if not self.enabled:
            return worst
        dropped: Dict[int, str] = {}
        asked: Counter[str] = Counter()
        for position, tool_call in enumerate(tool_calls):
            record = ToolCallRecord.from_tool_call(tool_call, step)
            result = self._check(record)
            if result.repetition_count > worst.repetition_count:
                worst = result
            asked[record.call_key()] += 1
            if result.drop_call:
                dropped[position] = (
                    f"Not run: '{record.tool_name}' was called {result.repetition_count} times in a row with the same "
                    "arguments. Take another way, or say what is in the way.")
            elif asked[record.call_key()] > self.block_after_threshold:
                dropped[position] = (
                    f"Not run: this answer calls '{record.tool_name}' more than {self.block_after_threshold} times "
                    f"with the same arguments; the first {self.block_after_threshold} calls were run.")
        worst.dropped = dropped
        return worst

    def record_results(self, tool_messages: List[Any],
                       status_query: Callable[[str], Optional[frozenset]]) -> None:
        """Put the answers the status queries of this step got into their records, matched by call id -- of this
        step only: a provider that numbers its calls per answer (call_0, call_1) reuses the ids. A call without an
        answer (a blocked one) keeps the one it was taken to get.

        *status_query* gives the answer keys a status query's comparison leaves out, None for any other tool. Those
        are not compared by their answer: it may carry what changes on every run (an execution time), and the same
        failing command would never be a loop."""
        if not self.enabled:
            return
        answers = {}
        for message in tool_messages:
            call_id = (message.get("tool_call_id") if isinstance(message, dict)
                       else getattr(message, "tool_call_id", None))
            if call_id:
                content = (message.get("content") if isinstance(message, dict)
                           else getattr(message, "content", None))
                answers[str(call_id)] = content
        for record in self._history:
            if record.step != self._current_step or record.call_id not in answers:
                continue
            ignore = status_query(record.tool_name)
            if ignore is not None:
                record.result_hash = _content_hash(answers[record.call_id], ignore)
                record.answered = True

    def _check_sequence_pattern(self) -> Optional[Tuple[List[str], int]]:
        """The newest two to four calls when they repeat the ones before them, and how many times the model asked for
        them; None when they do not."""
        records = list(self._history)
        signatures = [r.signature() for r in records]
        for length in range(2, min(_LONGEST_SEQUENCE, len(records) // 2) + 1):
            newest = signatures[-length:]
            if len(set(newest)) == 1:  # one call again and again: the exact match's business, by its threshold
                continue
            asked_in = set()  # the steps the repetitions began in: two in one answer are one question
            for end in range(len(records), length - 1, -length):
                if signatures[end - length:end] != newest:
                    break
                asked_in.add(records[end - length].step)
            count = len(asked_in)
            # A status query not answered yet is taken to get its predecessor's answer and always matches: no
            # evidence. Without this every second round of a poll (a wait, then a status query) would be a loop.
            if any(r.result_hash and not r.answered for r in records[-length:]):
                count -= 1
            if count >= self.sequence_threshold:
                return [r.tool_name for r in records[-length:]], count
        return None

    def _generate_intervention_message(self, record: ToolCallRecord, count: int) -> str:
        """The note for the model, sharper with every repetition."""
        args_preview = json.dumps(record.arguments, default=str)[:100]
        
        if count <= self.exact_match_threshold:
            return (
                f"NOTICE: You've called '{record.tool_name}' {count} times with the same arguments. "
                f"If this isn't working, try a different approach or explain what you're trying to achieve."
            )
        elif count < self.block_after_threshold:
            return (
                f"WARNING: Tool '{record.tool_name}' has been called {count} times with identical arguments: "
                f"{args_preview}... This appears to be a loop. Please:\n"
                f"1. Check if you're getting the expected result\n"
                f"2. Try a different tool or approach\n"
                f"3. If stuck, explain the issue to the user"
            )
        else:
            # The call did not run
            return (
                f"CRITICAL: Tool '{record.tool_name}' has been called {count} times in a loop; the last call was not run. "
                f"You MUST try a different approach. Consider:\n"
                f"1. Using a different tool\n"
                f"2. Breaking down the task differently\n"
                f"3. Asking the user for clarification"
            )
    
    def _generate_sequence_intervention(self, sequence: List[str]) -> str:
        """The note for a repeated series of calls."""
        seq_str = " → ".join(sequence)
        return (
            f"NOTICE: You're repeating a sequence of tool calls: {seq_str}. "
            f"This pattern suggests you may be stuck. Please step back and reconsider your approach."
        )
