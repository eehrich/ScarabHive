"""The decide kind: an LLM's choice between the transitions, by criteria or by questions."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import Field, model_validator

from plugins.stategraph.model.code import jsonable
from plugins.stategraph.model.spec import Strict, check_name

from .agent import one_tier, tier_args, usable_answer
from .base import ActivityError, ActivityKind, KindSpec, register
from .support import _end_request, _own_request, param_ref

if TYPE_CHECKING:
    from plugins.stategraph.engine.activity import ActivityRun


# ----------------------------------------------------------------------- decide

class QuestionSpec(Strict):
    type: Literal["noul", "choice", "score"]
    question: Any = Field(description="what to decide (template); sent as the question's instructions")
    criteria: Any = Field(None, description="choice: {option: meaning} (>=2); score: [lowest, ..., highest] (>=2)")


class DecideSpec(KindSpec):
    decide: Literal["noul", "choice", "score", "questions"] = Field(
        description="noul: probability of yes; choice: one option of criteria; score: a point on criteria's "
                    "scale; questions: several named questions in one call")
    input: Any = Field(description="the content to judge (template: text or object, not empty)")
    question: Any = Field(None, description="single question (template)")
    criteria: Any = Field(None, description="single question: its criteria -- choice: {option: meaning}; score: "
                                            "[lowest, ..., highest]", json_schema_extra={"x-yaml": True})
    questions: Optional[dict[str, QuestionSpec]] = Field(None, description="decide: questions -> name: question")
    profile: Optional[str] = Field(
        None, description="decision profile (llm_system.decision_profiles); default: the configured default")
    by: Optional[str] = Field(
        None, description="an agent that decides instead of a decision model: a literal, or {{ params.x }} with an "
                          "enum; it answers in JSON, checked like a schema (confidence and probabilities are null)")
    advanced: bool = Field(False, description="with by: use the agent's advanced model profile: model_tier: advanced")
    model_tier: Optional[Literal["worker", "normal", "advanced"]] = Field(
        None, description="with by: the model tier this call runs on instead of the agent's own "
                          "(agent_config.model_tier)")
    parse_retries: int = Field(1, ge=0, le=5, description="with by: feedback rounds for an unusable answer")

    @model_validator(mode="after")
    def _shape(self) -> "DecideSpec":
        one_tier(self.advanced, self.model_tier)
        if self.model_tier is not None and self.by is None:
            raise ValueError("model_tier: only with by: -- a decision model has no tiers")
        if self.by is not None:
            if self.profile is not None:
                raise ValueError("decide takes a decision profile or an agent (by:), not both")
            if "{{" in self.by and not param_ref(self.by):
                raise ValueError("by: a literal or {{ params.<name> }} with an enum -- a computed name would "
                                 "bypass the configuration check")
        if self.decide == "questions":
            if not self.questions:
                raise ValueError("decide: questions needs questions: {name: {type, question, criteria}}")
            if self.question is not None or self.criteria is not None:
                raise ValueError("decide: questions takes its questions from questions:, not question/criteria")
        else:
            if self.question is None:
                raise ValueError(f"decide: {self.decide} needs question:")
            if self.questions is not None:
                raise ValueError("questions: belongs to decide: questions")
        for name, question in (self.questions or {}).items():
            check_name(name, "question name")
            _check_criteria(question.type, question.criteria, name)
        if self.decide != "questions":
            _check_criteria(self.decide, self.criteria, "question")
        return self


def _check_criteria(kind: str, criteria: Any, name: str) -> None:
    if isinstance(criteria, str) and "{{" in criteria:
        return
    if kind == "choice" and not (isinstance(criteria, dict) and len(criteria) >= 2):
        raise ValueError(f"{name}: a choice needs criteria {{option: meaning}} with at least two options")
    if kind == "score" and not (isinstance(criteria, list) and len(criteria) >= 2):
        raise ValueError(f"{name}: a score needs criteria [lowest, ..., highest] with at least two levels")
    if kind == "noul" and criteria is not None and not isinstance(criteria, dict):
        raise ValueError(f"{name}: a noul's criteria, when given, is a mapping like {{true: ..., false: ...}}")


@register
class DecideKind(ActivityKind):
    key = "decide"
    spends = True
    external = True
    spec_model = DecideSpec
    template_fields = ("question", "criteria", "input", "questions", "by")
    title = "Decision"
    icon = "gauge"
    summary = ("Ask the configured decision model (or a decision profile), or an agent (by:); out = {value, "
               "confidence, probabilities} (confidence/probabilities may be null), or {name: answer} for "
               "decide: questions")

    def label(self, spec: DecideSpec) -> str:
        if spec.decide == "questions":
            text = f"questions: {', '.join(spec.questions or {})}"
        else:
            text = f"{spec.decide}: {spec.question if isinstance(spec.question, str) else ''}"
        return (f"{spec.by} · {text}" if spec.by else text)[:80]

    def references(self, spec: DecideSpec) -> dict[str, str]:
        if spec.by is not None:  # the agent activity's checks: configured, enabled, reaching no machine
            return {"agent_param": param_ref(spec.by) or ""} if "{{" in spec.by else {"agent": spec.by}
        return {"profile": spec.profile} if spec.profile else {}

    def extra_inputs(self, spec: DecideSpec, act: "ActivityRun") -> dict[str, Any]:
        return {"frame_vars": act.frame_vars()} if spec.by is not None else {}

    async def run(self, spec: DecideSpec, act: "ActivityRun") -> Any:
        state = act.plain(act.render(spec.input, "input"))
        if state in (None, "", [], {}):
            # the machine's own content, the same on every try: not a decision that failed (transient, retried)
            raise ActivityError("template_failed", "input is empty: a decision needs content to judge")
        if spec.decide == "questions":
            questions = {name: _question(act, q.type, q.question, q.criteria, f"questions.{name}")
                         for name, q in (spec.questions or {}).items()}
        else:
            questions = {"decision": _question(act, spec.decide, spec.question, spec.criteria, "question")}
        if spec.by is not None:  # the agent's run has its request id
            answers = await _decide_by_agent(act, spec, questions, state)
        else:
            requested = _own_request(act)
            try:
                answers = await act.backend.decide(act, questions=questions, input=state, profile=spec.profile)
            finally:
                _end_request(act, requested)
        return answers if spec.decide == "questions" else answers["decision"]


async def _decide_by_agent(act: "ActivityRun", spec: DecideSpec, questions: dict[str, dict[str, Any]],
                           content: Any) -> dict[str, dict[str, Any]]:
    """The questions as a task for an agent, its answer checked like a schema: the same out as a decision model's,
    without the confidence and the probabilities an agent cannot give."""
    agent = str(act.render(spec.by, "by"))
    # the criteria as a decision model gets them, JSON: an option `1:` or `true:` is "1" / "true" on both paths
    questions = jsonable(questions)
    schema = _decision_schema(questions)  # before the agent runs: criteria a template broke cost no call
    variables = act.frame_vars()
    act.meta["agent"] = agent
    advanced, tier = tier_args(spec)
    text, instance = await act.backend.agent_create(act, agent=agent, task=_decision_task(questions, content),
                                                    advanced=advanced, vars=variables, **tier)
    act.meta["instance_id"] = instance
    answer = await usable_answer(act, agent=agent, instance=instance, text=text, parser=None, schema=schema,
                                 retries=spec.parse_retries, advanced=advanced, variables=variables, tuned=tier)

    def value(name: str, question: dict[str, Any]) -> Any:
        # a decision model's score is the position on the scale, counted from 0: the agent names a level
        return question["criteria"].index(answer[name]) if question["type"] == "score" else answer[name]

    return {name: {"value": value(name, question), "confidence": None, "probabilities": None}
            for name, question in questions.items()}


def _decision_task(questions: dict[str, dict[str, Any]], content: Any) -> str:
    """What the agent is asked: every question with the form of its answer, then the content."""
    lines = ["Decide the following about the content below. Answer with one JSON object and nothing else, "
             "one key per question: {" + ", ".join(f'"{name}": ...' for name in questions) + "}", ""]
    for name, question in questions.items():
        criteria = question.get("criteria")
        lines.append(f'"{name}": {question["instructions"]}')
        if question["type"] == "noul":
            lines.append("  Answer: the probability that the answer is yes, a number from 0 to 1.")
            if isinstance(criteria, dict):
                lines.extend(f"  {key}: {meaning}" for key, meaning in criteria.items())
        elif question["type"] == "choice":
            lines.append("  Answer: exactly one of these options, as written:")
            lines.extend(f"  {json.dumps(option, ensure_ascii=False)}: {meaning}" for option, meaning in criteria.items())
        else:
            lines.append("  Answer: exactly one of these levels, as written (lowest first): "
                         + ", ".join(json.dumps(level, ensure_ascii=False) for level in criteria))
    body = content if isinstance(content, str) else json.dumps(content, ensure_ascii=False, indent=2)
    return "\n".join([*lines, "", "Content:", body])


def _decision_schema(questions: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The answer's schema: a probability for a noul, one of the options or levels (criteria rendered: a template
    can make them) otherwise."""
    def one(name: str, question: dict[str, Any]) -> dict[str, Any]:
        if question["type"] == "noul":
            return {"type": "number", "minimum": 0, "maximum": 1}
        criteria = question.get("criteria")
        shape = dict if question["type"] == "choice" else list
        if not isinstance(criteria, shape) or len(criteria) < 2:
            raise ActivityError("template_failed", f"{name}: the rendered criteria of a {question['type']} are not "
                                                   f"a {'mapping of options' if shape is dict else 'list of levels'}")
        return {"enum": list(criteria)}

    return {"type": "object", "required": list(questions), "additionalProperties": False,
            "properties": {name: one(name, question) for name, question in questions.items()}}


def _question(act: "ActivityRun", kind: str, question: Any, criteria: Any, where: str) -> dict[str, Any]:
    built = {"type": kind, "instructions": act.text(act.render(question, where))}
    if criteria is not None:
        built["criteria"] = act.plain(act.render(criteria, f"{where}.criteria"))
    return built
