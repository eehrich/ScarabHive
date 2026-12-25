"""The state of one run of the step loop: what lives across its steps, and what one step holds.

What the phases of a step (loop.py drives them) share: LoopState for the run, StepState for a step, StepEnd
for how a step ended early. Nothing of a run may live on the Agent, a singleton that serves concurrent requests.
"""
from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Iterator, List, Optional

from .....llm.structured_output import ResponseFormat, supports_response_format

if TYPE_CHECKING:
    from .....core.cancellation import CancellationToken
    from .....llm.models import ChatMessage, LLMClient
    from .....tools.status import StatusScope
    from ...escalation import StuckEscalator
    from ...loop_detection import ToolCallLoopDetector
    from ..run_phases import ConversationContext


def takes_format(response_format: Optional[ResponseFormat], client: Any) -> bool:
    """Whether *client* may answer a step of a run with *response_format*. Any client, when the
    run has no format or allows the prompt fallback; else only one that puts the field on the
    wire. Asked where the run chooses another model (an escalation, a walk around a blocked
    LLM, a failover), or that choice would end the run over a format another one could take."""
    return (response_format is None or response_format.prompt_fallback
            or supports_response_format(client, response_format))


class StepEnd(enum.Enum):
    """How a step ended before its last phase."""

    #: On to the next step.
    NEXT_STEP = "next_step"
    #: The run is over; its last event is out.
    RUN = "run"


@dataclass(eq=False)
class LoopState:
    """What lives across the steps of one run: the request, the run's LLM, the loop guards."""

    # -- the request, as the run started
    context: ConversationContext
    request_id: str
    session_id: str
    status_coordinator: StatusScope
    status_worker: StatusScope
    llm_override: Optional[LLMClient]
    llm_profile_info_override: Optional[str]
    use_advanced_model: bool
    #: llm_override is the worker tier's model, and the session has the advanced tier off (llm/model_tiers.py):
    #: what the fallback chain is made of.
    on_worker: bool
    advanced_off: bool
    #: The run's structured output, as the schema worker made it; None for a run without one.
    response_format: Optional[ResponseFormat]
    #: The format's description as the note that carries it says it (instruction_text).
    format_note_text: Optional[str]
    tools_schema: List[Dict[str, Any]]
    tool_name_mapping: Dict[str, str]
    max_steps: int
    main_token: CancellationToken
    #: The longest block of an LLM this agent sets; a quota or a refused key
    #: blocks this long at once.
    max_block_seconds: float
    loop_detector: ToolCallLoopDetector
    escalator: StuckEscalator
    escalate_error_streak: int

    # -- the run's LLM: a request-scoped fallback swap replaces it for the rest of the request
    active_llm: LLMClient
    #: The label of the run's base in status lines: the agent's configured profile, or the last
    #: in-run swap of the base. A step that walks around a blocked LLM is labelled by the pick.
    display_profile_info: Optional[str]
    #: The profile a request-scoped fallback swap made this run's base
    #: (active_llm): later steps leave it out of their fallback chain, or the
    #: fallback that fails next would be retried as its own fallback.
    base_profile: Optional[str] = None
    #: How long this run may wait out a network outage (agent_config.network_outage_seconds);
    #: when the current one began (fallback._now) and how often it has waited -- reset by an answer.
    max_outage_seconds: float = 0.0
    outage_started: Optional[float] = None
    #: When the current outage began; outage_started moves on while the network is gone, this does
    #: not -- it bounds the whole wait (network_state.LONGEST_OUTAGE_S).
    outage_began: Optional[float] = None
    outage_waits: int = 0
    #: Fingerprint of the tool list the run's last call sent
    #: (fallback._prepare_llm_call); its answer keeps it as ChatMessage.tools_key.
    tools_key: Optional[str] = None
    #: The tool call whose caller waits for this run (Agent.run_events(pauses_for=...)): the run pauses at its
    #: next step once the person wrote to a run above it. None for a run nobody waits on.
    pauses_for: Optional[str] = None

    # -- safeguards against infinite loops
    consecutive_no_tool_calls: int = 0
    consecutive_empty_responses: int = 0
    consecutive_tool_error_steps: int = 0  # steps whose tool calls all errored (stuck signal)
    prev_step_all_errored: bool = False    # the step right before this one was such a step
    max_consecutive_no_tools: ClassVar[int] = 3
    max_consecutive_empty: ClassVar[int] = 2
    #: Text answers cut off at the output cap in a row, each sent back with a
    #: note (_output_cap_note) -- only where the agent opted in
    #: (agent_config.output_cap_notes): where the text is the product, the
    #: cut-off text is still the reply, and one more round may loop to the cap again.
    consecutive_cut_off: int = 0
    max_cut_off_notes: int = 0
    #: Text answers whose stream broke off without an end signal in a row, each asked again
    #: (answer.py); the next one is delivered as it is.
    consecutive_broken_streams: int = 0
    max_broken_stream_retries: ClassVar[int] = 1
    #: Structured output (response_format): a final answer that does not match is sent back
    #: once. The note that describes the format to a model without the field is looked for
    #: before every call, not remembered: a compaction may have taken it out of the history.
    format_repaired: bool = False

    @property
    def messages(self) -> List[ChatMessage]:
        """The history the steps work on: the context's, which the run's end saves."""
        return self.context.messages

    @messages.setter
    def messages(self, messages: List[ChatMessage]) -> None:
        self.context.messages = messages

    def takes_format(self, client: Any) -> bool:
        """Whether *client* may answer a step of this run (see takes_format)."""
        return takes_format(self.response_format, client)

    def pending_status_events(self) -> Iterator[dict]:
        """The status events waiting in the run's forwarder, taken off it."""
        for event in self.context.status_forwarder.get_pending_events():
            yield event

    def base_label(self) -> str:
        """The profile name of the run's base LLM, as a fallback candidate is labelled."""
        if self.base_profile is not None:
            return self.base_profile
        if self.llm_override is not None and self.llm_profile_info_override:
            return self.llm_profile_info_override.split(":", 1)[0]
        return (self.display_profile_info or "base").split(":", 1)[0]


@dataclass(eq=False)
class StepState:
    """What one step holds: its LLM and fallback chain, the call, the answer and what it led to."""

    step: int
    #: One iteration past the budget: the call that only asks for the answer, after which no
    #: step follows.
    final_call: bool
    #: Set by the phase that ends the step early; None while the step runs on.
    end: Optional[StepEnd] = None

    # -- the step's LLM (step_llm.py)
    current_llm: Any = None
    fallback_profiles: List[str] = field(default_factory=list)
    fallback_taken: set = field(default_factory=set)
    escalated: bool = False
    #: The fallback profile a walk around a blocked LLM picked, else None.
    step_profile: Optional[str] = None
    health_seen: int = 0
    #: Clients this step already asked a second time after an error in the body, each once.
    #: The clients themselves, not id()s: a dropped fallback client's id
    #: can come back on the next one built.
    body_error_retried: list = field(default_factory=list)
    #: Clients this step already asked again after a short wait on a 429 -- once each, like
    #: body_error_retried and for the same reason the clients themselves.
    rate_limit_retried: list = field(default_factory=list)
    #: (seconds, the 429) when the next call of the retry loop waits first and asks the same
    #: client again; None otherwise.
    rate_limit_wait: Optional[tuple] = None
    #: Seconds the next call of the retry loop waits first, a network outage having failed
    #: every LLM of the chain; then the step picks its LLM afresh. None otherwise.
    network_wait: Optional[float] = None
    #: Whether a call of this round of the chain reached a provider (any answer or HTTP status, or a
    #: failure after the request went out); only a round that reached none waits for the network.
    round_reached: bool = False
    #: Whether a call of this round failed before any request could reach a provider (connect, DNS):
    #: the evidence of an outage. A failure that says nothing either way (LLMServerError.reach_unknown)
    #: sets neither; then other runs that found the network gone are the evidence (llm/network_state.py).
    round_unreachable: bool = False
    #: The run's base (active_llm, base_profile, display_profile_info) as the round began: after an
    #: outage the run asks it again, not the chain's last member the round moved the base to.
    round_base: Optional[tuple] = None
    #: When the first call of the round failed (fallback._now): an outage counts from there, not from
    #: the round's start, or a call that streamed for an hour first would have spent the budget.
    round_failed_at: Optional[float] = None
    budget_note: Optional[ChatMessage] = None
    #: The step's model wrote tool steps of its own into the history (step.py, _take_model_steps).
    model_steps: bool = False

    # -- the call and its retries (fallback.py)
    wire_format: Optional[ResponseFormat] = None
    #: The client told to try again after its thinking looped, unwatched. The client, not a flag:
    #: a fallback this step switches to later is watched again.
    reasoning_loop_llm: Any = None
    llm_out: Optional[Dict[str, Any]] = None
    pending_thinking_complete: Optional[dict] = None
    #: Thinking of this step went out and was not taken back (reasoning_reset).
    reasoning_shown: bool = False
    call_started: float = 0.0
    health_asked_at: float = 0.0

    # -- the answer (step.py, answer.py, tool_step.py)
    content: Any = None
    tool_calls: Any = None
    finish_reason: Optional[str] = None
    assistant_msg: Optional[ChatMessage] = None
    #: Of this step alone: read also when the hooks failed, and the metadata of the step
    #: before would ask for a continuation nobody wanted.
    hook_metadata: Dict[str, Any] = field(default_factory=dict)
    content_format: str = "text"
    pending_intervention_msg: Optional[ChatMessage] = None
    #: The answers of the calls loop detection dropped, by their position in the assistant message.
    dropped_calls: Dict[int, ChatMessage] = field(default_factory=dict)
    tool_messages: list = field(default_factory=list)

    def ended(self) -> bool:
        """Whether a phase ended the step (``end`` is set): no further phase of it runs."""
        return self.end is not None


def broken_answer_asked_again(run: LoopState, st: StepState) -> bool:
    """Whether this answer is a fragment of a stream that broke off, to be asked again (answer.py, _text_step).
    Decided from the answer as it came, before the post-LLM hooks, which are told (HookContext.asked_again)."""
    return (st.finish_reason == "incomplete_stream" and not st.tool_calls and bool((st.content or "").strip())
            and not st.final_call and run.consecutive_broken_streams < run.max_broken_stream_retries)
