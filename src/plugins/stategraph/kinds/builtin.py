"""The built-in activity kinds: agent, tool, decide, call, machine, parallel, map."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextvars
import datetime
import functools
import importlib
import inspect
import json
import math
import re
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

from pydantic import ConfigDict, Field, field_validator, model_validator

from agent_system.servers.agent.components.tool_bindings import form_problem
from plugins.stategraph.model.code import jsonable
from plugins.stategraph.model.spec import check_name
from plugins.stategraph.model.spec import Strict

from .base import ActivityError, ActivityKind, KindSpec, register, vars_object

if TYPE_CHECKING:
    from plugins.stategraph.engine.activity import ActivityRun

_PARAM_REF = re.compile(r"^\{\{\s*params\.([a-z][a-z0-9_]*)\s*\}\}$")


def param_ref(value: Any) -> Optional[str]:
    """``{{ params.x }}`` -> ``x`` (a kind value chosen by a parameter; the validator checks its enum)."""
    match = _PARAM_REF.match(value.strip()) if isinstance(value, str) else None
    return match.group(1) if match else None


# ------------------------------------------------------------------------ agent

class AgentSpec(KindSpec):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    agent: str = Field(description="agent name: a literal, or {{ params.x }} with an enum; any configured agent")
    task: Any = Field(description="the task text (template)")
    schema_: Optional[dict[str, Any]] = Field(
        None, alias="schema", description="JSON schema: the answer is parsed as JSON and validated")
    parse: Optional[str] = Field(
        None, description="a companion function name (or package.module:function), fn(text) -> out; raising "
                          "ValueError sends its message back to the same instance as feedback (parse_retries times)")
    parse_retries: int = Field(1, ge=0, le=5, description="feedback rounds for schema/parse/check failures")
    check: Optional[str] = Field(
        None, description="a companion function name (or package.module:function), fn(out) or fn(sg, out), sync "
                          "or async: raising ValueError sends its message back to the same instance as feedback "
                          "(parse_retries rounds); its sg.tool() calls belong to the answer they check")
    vars: Union[dict[str, Any], str] = Field(
        default_factory=dict, description="agent template vars for this call, over the machine's: a map of "
                                          "templates, or one template that renders to an object of names")
    llm_profile: Optional[str] = Field(
        None, description="the LLM profile this call runs on instead of the agent's own, as --llm does: a literal, or "
                          "{{ params.x }} with an enum; the agent's chain stays its fallback. Not with advanced")
    llm_params: Union[dict[str, Any], str] = Field(
        default_factory=dict, description="LLM params for this call (service_tier, thinking_level, ...) over the "
                                          "agent's own for the model it runs on: a map of templates, or one "
                                          "template that renders to an object; not which model (provider, model, ...)")
    tool_bindings: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="{tool pattern: {parameter: value (template)}}: the call's tool calls are "
                                          "held to these values, and so are the sub-agents it spawns through a SAM")
    advanced: bool = Field(False, description="use the agent's advanced model profile")
    tools: Union[list[str], str, None] = Field(
        None, description="tool patterns (fnmatch, as the allowlist's) this call is narrowed to: a tool call none of "
                          "them matches is refused; never more than the agent's allowlist. A list, or one template "
                          "that renders to one. A continue keeps the narrowing of its create and may narrow further")
    skills: Union[list[str], str, None] = Field(
        None, description="skills (<plugin>/<skill> or a skill's name) this call's instance has on top of its "
                          "configured ones, as if configured always: a list, or one template that renders to one")
    continue_: Optional[str] = Field(
        None, alias="continue", description="instance id (template) of this agent to follow up instead of spawning")

    @field_validator("parse", "check")
    @classmethod
    def _parse(cls, value: Optional[str], info: Any) -> Optional[str]:
        return None if value is None else check_callable_ref(value, info.field_name)

    @field_validator("llm_params")
    @classmethod
    def _llm_params(cls, value: Union[dict[str, Any], str]) -> Union[dict[str, Any], str]:
        problem = llm_params_problem(value) if isinstance(value, dict) else None
        if problem:
            raise ValueError(problem)
        return value

    @field_validator("tool_bindings")
    @classmethod
    def _tool_bindings(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        problem = form_problem(value) if value else None
        if problem:
            raise ValueError(problem)
        return value

    @field_validator("tools", "skills")
    @classmethod
    def _names(cls, value: Union[list[str], str, None], info: Any) -> Union[list[str], str, None]:
        if isinstance(value, str) and "{{" not in value:
            raise ValueError(f"{info.field_name}: a list, or one template ({{{{ ... }}}}) that renders to a list")
        if isinstance(value, list) and not all(isinstance(item, str) and item.strip() for item in value):
            raise ValueError(f"{info.field_name}: every entry is a non-empty text")
        return value

    @model_validator(mode="after")
    def _one_model_choice(self) -> "AgentSpec":
        if self.llm_profile is not None and self.advanced:
            raise ValueError("llm_profile or advanced, not both: each picks the model the call runs on")
        if self.llm_profile is not None and "{{" in self.llm_profile and not param_ref(self.llm_profile):
            raise ValueError("llm_profile: a literal or {{ params.<name> }} with an enum -- a computed name would "
                             "bypass the configuration check")
        return self


#: What a machine may set for one call: how the model answers, and whether its first call follows the configured
#: provider order or the backend the agent's last run ended on -- not which model, where the request goes
#: (base_url, provider_routing: an agent's API key, its provider pin) or what it may do (plugins).
CALL_LLM_PARAMS = frozenset({"service_tier", "thinking_level", "thinking_budget", "include_thoughts", "max_tokens",
                             "temperature", "provider_affinity_minutes"})


def llm_params_problem(params: dict[str, Any]) -> Optional[str]:
    """Why ``params`` cannot be a call's llm_params: a key not in CALL_LLM_PARAMS."""
    wrong = set(params) - CALL_LLM_PARAMS
    return (f"llm_params: {sorted(wrong)} cannot be set for a call, only {sorted(CALL_LLM_PARAMS)}; which model and "
            "where it runs is the agent's configuration") if wrong else None


@register
class AgentKind(ActivityKind):
    key = "agent"
    spends = True
    external = True
    spec_model = AgentSpec
    template_fields = ("agent", "task", "vars", "llm_profile", "llm_params", "tool_bindings", "tools", "skills",
                       "continue")
    title = "Agent"
    icon = "brain"
    summary = ("Run an agent (a new instance, or continue one) with a task; out = its answer (parsed with "
               "schema/parse); activity.instance_id = the instance for a later continue")

    def references(self, spec: AgentSpec) -> dict[str, str]:
        refs: dict[str, str] = {}
        if "{{" not in spec.agent:
            refs["agent"] = spec.agent
        elif param_ref(spec.agent):
            refs["agent_param"] = param_ref(spec.agent) or ""
        if spec.llm_profile is not None:
            if "{{" not in spec.llm_profile:
                refs["llm_profile"] = spec.llm_profile
            elif param_ref(spec.llm_profile):
                refs["llm_profile_param"] = param_ref(spec.llm_profile) or ""
        return refs

    def extra_inputs(self, spec: AgentSpec, act: "ActivityRun") -> dict[str, Any]:
        return {"frame_vars": act.frame_vars()}

    async def run(self, spec: AgentSpec, act: "ActivityRun") -> Any:
        agent = str(act.render(spec.agent, "agent"))
        task = act.text(act.render(spec.task, "task"))
        variables = {**act.frame_vars(), **vars_object(act.render(spec.vars, "vars"), f"{act.path}.vars")}
        llm_params = vars_object(act.render(spec.llm_params, "llm_params"), f"{act.path}.llm_params")
        problem = llm_params_problem(llm_params)  # one template renders its keys only now
        if problem:
            raise ActivityError("config", problem)
        profile = str(act.render(spec.llm_profile, "llm_profile")) if spec.llm_profile else None
        bindings = act.render(spec.tool_bindings, "tool_bindings") if spec.tool_bindings else None
        problem = form_problem(bindings) if bindings else None  # a template may render to what cannot be bound
        if problem:
            raise ActivityError("config", f"{act.path}: {problem}")
        # passed only when set: a backend written before them runs every other machine as it did
        tuned = {key: value for key, value in (("llm_profile", profile), ("llm_params", llm_params),
                                               ("tool_bindings", bindings)) if value}
        if spec.tools is not None:  # [] too: a call that may use no tool
            tuned["tools"] = _texts(act.render(spec.tools, "tools"), f"{act.path}.tools")
        if spec.skills is not None:
            tuned["skills"] = _texts(act.render(spec.skills, "skills"), f"{act.path}.skills")
        act.meta["agent"] = agent
        if spec.continue_:
            instance: Optional[str] = str(act.render(spec.continue_, "continue"))
            text = await act.backend.agent_continue(act, agent=agent, instance_id=instance, message=task,
                                                    advanced=spec.advanced, vars=variables, **tuned)
        else:
            text, instance = await act.backend.agent_create(act, agent=agent, task=task,
                                                            advanced=spec.advanced, vars=variables, **tuned)
        act.meta["instance_id"] = instance
        if spec.schema_ is None and spec.parse is None and spec.check is None:
            return text
        parser = resolve_callable(spec.parse, act, "parse") if spec.parse else None
        checker = resolve_callable(spec.check, act, "check") if spec.check else None
        return await usable_answer(act, agent=agent, instance=instance, text=text, parser=parser,
                                   schema=spec.schema_, retries=spec.parse_retries, advanced=spec.advanced,
                                   variables=variables, checker=checker, tuned=tuned)


def _texts(value: Any, where: str) -> list[str]:
    """A rendered ``tools``/``skills`` value: a list of non-empty texts, or ``config``."""
    if not isinstance(value, list) or not all(isinstance(item, str) and item.strip() for item in value):
        raise ActivityError("config", f"{where}: renders to {value!r}, not a list of names")
    return value


async def usable_answer(act: "ActivityRun", *, agent: str, instance: Optional[str], text: str, parser: Any,
                        schema: Optional[dict[str, Any]], retries: int, advanced: bool,
                        variables: dict[str, Any], checker: Any = None,
                        tuned: Optional[dict[str, Any]] = None) -> Any:
    """An agent's answer parsed (``parser``, else JSON -- the text as it is when neither is asked for), checked
    against ``schema``, then by ``checker``; what fails goes back to the same instance as feedback (on the call's
    ``tuned`` llm_profile/llm_params), ``retries`` times, then fails the activity."""
    for round_ in range(retries + 1):
        value, problem = (text, None) if parser is None and schema is None else parse_answer(text, parser, schema)
        if problem is None and checker is not None:
            problem = await checked(act, checker, value, round_)
        if problem is None:
            return value
        if round_ == retries or not instance:
            kind = "check_failed" if problem.startswith(_CHECK) else "parse_failed" if parser else "schema_invalid"
            answers = f" (after {round_ + 1} answers)" if round_ else ""
            raise ActivityError(kind, f"{agent}: {problem}{answers}", data={"text": text[:4000], "instance_id": instance})
        act.meta["feedback_rounds"] = round_ + 1
        text = await act.backend.agent_continue(
            act, agent=agent, instance_id=instance, advanced=advanced, vars=variables,
            message=f"Your answer could not be used: {problem}\nAnswer again, correcting exactly this."
                    # the form only where the answer missed it: a check's refusal is about its content
                    + (_form(schema) if schema is not None and parser is None and not problem.startswith(_CHECK)
                       else ""),
            **(tuned or {}))
    raise AssertionError("unreachable")


#: How a check's refusal begins, in the feedback and the error.
_CHECK = "the check did not take it: "
#: The most of an activity's schema a feedback round quotes.
FORM_CHARS = 3000


def _form(schema: dict[str, Any]) -> str:
    """The answer's form for a feedback round: the agent never saw the schema -- only its task."""
    text = json.dumps(schema, ensure_ascii=False, default=str)  # YAML gives a date as a date
    if len(text) > FORM_CHARS:
        text = text[:FORM_CHARS] + " ..."
    return f"\nAnswer with one JSON object and nothing else, valid against this JSON schema:\n{text}"


async def checked(act: "ActivityRun", checker: Any, value: Any, round_: int = 0) -> Optional[str]:
    """None when ``checker`` takes the answer, else why not (its ValueError). A first parameter ``sg`` gets the
    read-only scope and ``sg.tool()``, whose calls are keyed by the feedback round and the answer they check: a
    resumed run whose agent answers anew calls them anew instead of replaying another answer's (a divergence), and
    the same answer in a later round calls them again -- what they read may have changed since. A sync function
    runs in the worker threads of ``call``."""
    from plugins.stategraph.model.code import fingerprint

    sg = act.sg_api(prefix=f"check.{round_}.{fingerprint(jsonable(value))[:10]}.") \
        if list(inspect.signature(checker).parameters)[:1] == ["sg"] else None
    head = () if sg is None else (sg,)
    try:
        if inspect.iscoroutinefunction(checker):
            await checker(*head, value)
        else:
            run = functools.partial(contextvars.copy_context().run, _in_thread, checker, *head, value)
            result = await asyncio.get_running_loop().run_in_executor(_CALL_POOL, run)
            if sg is not None:
                sg._unreturned(result)
            if inspect.isawaitable(result):
                await result
    except ValueError as exc:
        return _CHECK + (str(exc) or "no reason given")
    finally:
        if sg is not None:
            sg._close()
    return None


def parse_answer(text: str, parser: Any, schema: Optional[dict[str, Any]]) -> tuple[Any, Optional[str]]:
    """``(value, None)`` or ``(None, problem)``; a parser rejects an answer by raising ValueError."""
    from plugins.stategraph.engine.backend import validate_answer

    try:
        if parser is not None:
            value = parser(text)
        else:
            from agent_system.core.agent_caller import parse_json_value

            value = parse_json_value(text)
    except ValueError as exc:
        return None, str(exc) or "the answer could not be parsed"
    if schema is not None:
        problem = validate_answer(value, schema)
        if problem:
            return None, f"the JSON does not match the required schema: {problem}"
    return value, None


# ------------------------------------------------------------------------- tool

class ToolSpec(KindSpec):
    tool: str = Field(description="flat tool name as agents see it, e.g. json_store_read")
    args: dict[str, Any] = Field(default_factory=dict, description="arguments (templates)")
    error_if: Optional[str] = Field(
        None, description="Python expression over out: true makes the result an error (type tool_failed)")


@register
class ToolKind(ActivityKind):
    key = "tool"
    external = True
    spec_model = ToolSpec
    template_fields = ("tool", "args")
    title = "Tool"
    icon = "wrench"
    summary = "Call a tool directly, no LLM; the runner agent's allowlist decides what is callable"
    code_fields = ("error_if",)
    default_idempotent = False

    def references(self, spec: ToolSpec) -> dict[str, str]:
        if "{{" not in spec.tool:
            return {"tool": spec.tool}
        return {"tool_param": param_ref(spec.tool) or ""} if param_ref(spec.tool) else {}

    async def run(self, spec: ToolSpec, act: "ActivityRun") -> Any:
        tool = str(act.render(spec.tool, "tool"))
        args = act.render(spec.args, "args")
        result = await act.backend.call_tool(act, tool=tool, args=args)
        if spec.error_if and act.evaluate(spec.error_if, "error_if", out=result):
            raise ActivityError("tool_failed", f"{tool}: error_if holds ({spec.error_if})", data=act.plain(result))
        return result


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
    advanced: bool = Field(False, description="with by: use the agent's advanced model profile")
    parse_retries: int = Field(1, ge=0, le=5, description="with by: feedback rounds for an unusable answer")

    @model_validator(mode="after")
    def _shape(self) -> "DecideSpec":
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


def _own_request(act: "ActivityRun") -> tuple[str, Any]:
    """A request id of the activity's own (``<run>_NNN``, in ``meta.request_id``) for what it runs here: the LLM
    calls it makes report under it (the message debugger finds them by it; the run id stays its prefix). A finally
    or close activity's request is protected like an agent's: a terminate does not cut it."""
    from agent_system.tools.status import current_request_id
    from plugins.stategraph.engine.backend import _protect

    request_id = act.request_id()
    act.meta["request_id"] = request_id
    _protect(act, request_id)
    return request_id, current_request_id.set(request_id)


def _end_request(act: "ActivityRun", requested: tuple[str, Any]) -> None:
    from agent_system.tools.status import current_request_id
    from plugins.stategraph.engine.backend import _unprotect

    current_request_id.reset(requested[1])
    _unprotect(act, requested[0])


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
    text, instance = await act.backend.agent_create(act, agent=agent, task=_decision_task(questions, content),
                                                    advanced=spec.advanced, vars=variables)
    act.meta["instance_id"] = instance
    answer = await usable_answer(act, agent=agent, instance=instance, text=text, parser=None, schema=schema,
                                 retries=spec.parse_retries, advanced=spec.advanced, variables=variables)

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


# ------------------------------------------------------------------------- call

class CallSpec(KindSpec):
    call: str = Field(description="a companion function name, or package.module:function")
    args: dict[str, Any] = Field(default_factory=dict, description="keyword arguments (templates)")

    @field_validator("call")
    @classmethod
    def _call(cls, value: str) -> str:
        return check_callable_ref(value, "call")


@register
class CallKind(ActivityKind):
    key = "call"
    spends = True
    spec_model = CallSpec
    template_fields = ("args",)
    title = "Python"
    icon = "terminal"
    summary = ("Call a Python function (sync or async) with rendered keyword arguments; a first parameter "
               "named sg receives the read-only scope and sg.tool() for journaled tool calls; out = its "
               "return value")

    async def run(self, spec: CallSpec, act: "ActivityRun") -> Any:
        """A sync function runs in a worker thread of ``_CALL_POOL``, so the loop -- terminate, timeouts, the lease
        heartbeat -- goes on meanwhile. A thread cannot be stopped: on a timeout or terminate the activity ends at
        once and the thread's late result is dropped, while the thread keeps its worker until it returns. Its
        ``sg`` works there except ``sg.tool()``, which a sync function can only return (it is awaited on the
        loop), not run."""
        from plugins.stategraph.engine.backend import CALL_SPEND, _Spend

        fn = resolve_callable(spec.call, act, "call")
        args = act.render(spec.args, "args")
        params = list(inspect.signature(fn).parameters)
        sg = act.sg_api() if params[:1] == ["sg"] else None
        head = () if sg is None else (sg,)
        # What the LLM calls under it cost (CALL_SPEND): into the activity's meta like an agent's, so the run's
        # spend -- and a resume, which replays the row -- counts it once.
        requested = _own_request(act)  # its LLM calls under a request id of its own (the message debugger)
        meter = _Spend(None)
        metering = CALL_SPEND.set(meter)
        try:
            if inspect.iscoroutinefunction(fn):
                result = fn(*head, **args)
            else:  # the context vars go along (the run's request id and user), as with asyncio.to_thread
                run = functools.partial(contextvars.copy_context().run, _in_thread, fn, *head, **args)
                result = await asyncio.get_running_loop().run_in_executor(_CALL_POOL, run)
                if sg is not None:
                    sg._unreturned(result)
            return await result if inspect.isawaitable(result) else result
        finally:
            _end_request(act, requested)
            CALL_SPEND.reset(metering)
            if meter.tokens["prompt"] or meter.tokens["completion"] or meter.cost or meter.unpriced:
                meter.into(act.meta)  # a failed or stopped call cost too
            if sg is not None:
                sg._close()


def _in_thread(fn: Any, *args: Any, **kwargs: Any) -> Any:
    """``fn`` in a worker thread. A StopIteration it raises never reaches the awaiting future -- asyncio cannot set
    it there, and the run would wait forever -- so it leaves as a coroutine turns it: a RuntimeError."""
    try:
        return fn(*args, **kwargs)
    except StopIteration as exc:
        raise RuntimeError(f"{getattr(fn, '__name__', 'the function')} raised StopIteration") from exc


#: Sync call functions run here, not in the loop's default executor, which the app shares (auth and others): a
#: hung call keeps one of these workers, never one of the app's.
# ponytail: one pool of 8 for every run of the process -- 8 hung calls make every further sync call wait (its
# timeout counts the wait); a pool per run, or a bigger one, if runs starve each other.
_CALL_POOL = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="stategraph-call")

_IDENT = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_MODULE_REF = re.compile(r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")


def check_callable_ref(value: str, what: str) -> str:
    """A companion function name (``build_task``) or ``package.module:function``."""
    if not (_IDENT.match(value) or _MODULE_REF.match(value)):
        raise ValueError(f"{what} must name a companion function (build_task) or package.module:function")
    return value


def resolve_callable(ref: str, act: "ActivityRun", where: str) -> Any:
    if ":" not in ref:
        try:
            return act.namespace.function(ref, f"{act.path}.do.{where}")
        except Exception as exc:
            raise ActivityError("config", str(exc)) from exc
    module_name, _, attr = ref.partition(":")
    try:
        fn = getattr(importlib.import_module(module_name), attr)
    except (ImportError, AttributeError) as exc:
        raise ActivityError("config", f"cannot import {ref}: {exc}") from exc
    if not callable(fn):
        raise ActivityError("config", f"{ref} is not callable")
    return fn


# ------------------------------------------------------------------------- emit

class EmitSpec(KindSpec):
    emit: Any = Field(description="what the run tells about itself (template): a status line for its caller, a "
                                  "message in its session")


@register
class EmitKind(ActivityKind):
    key = "emit"
    spec_model = EmitSpec
    template_fields = ("emit",)
    title = "Emit"
    icon = "message-square"
    summary = ("Tell how far the run is: a status line its caller sees (a machine agent's caller, the chat) and a "
               "message in the run's session; out = the text. Journaled: a replay does not tell it again")

    def label(self, spec: EmitSpec) -> str:
        return str(spec.emit)[:80]

    async def run(self, spec: EmitSpec, act: "ActivityRun") -> Any:
        from plugins.stategraph.engine.backend import tell

        text = act.text(act.render(spec.emit, "emit"))
        await tell(act, text)
        return text


# --------------------------------------------------------------------- callback

#: How long a callback URL holds at most, and by default.
CALLBACK_MAX = 30 * 24 * 3600.0
CALLBACK_DEFAULT = "168h"


class CallbackSpec(KindSpec):
    callback: str = Field(description="the event its URL sends -- one this machine declares (a literal)")
    frame: Optional[str] = Field(None, description="the frame the event goes to (template); default: the one that "
                                                   "takes it")
    expires: Any = Field(CALLBACK_DEFAULT, description="how long the URL holds (a duration, at most 720h)")

    @field_validator("callback")
    @classmethod
    def _event(cls, value: str) -> str:
        return check_name(value, "callback event")

    @field_validator("expires")
    @classmethod
    def _expires(cls, value: Any) -> Any:
        from plugins.stategraph.model.spec import parse_duration

        seconds = parse_duration(value)
        if seconds is None or not 0 < seconds <= CALLBACK_MAX:
            raise ValueError(f"expires: a duration of at most {CALLBACK_MAX / 3600:g}h")
        return value


@register
class CallbackKind(ActivityKind):
    key = "callback"
    spec_model = CallbackSpec
    template_fields = ("frame",)
    title = "Callback URL"
    icon = "link"
    summary = ("A URL that sends one event to this run, once, until it expires -- for a system outside (a mail, a "
               "webhook) to answer a wait; out = {url, event, expires}. POST to it sends the event (a JSON body "
               "{data} its data), GET shows what it would send")

    def label(self, spec: CallbackSpec) -> str:
        return f"URL for {spec.callback}"

    async def run(self, spec: CallbackSpec, act: "ActivityRun") -> Any:
        import hashlib
        import secrets
        import time

        from plugins.stategraph.model.spec import parse_duration

        frame = act.render(spec.frame, "frame") if spec.frame else None
        token = secrets.token_urlsafe(32)
        now = time.time()
        expires = now + float(parse_duration(spec.expires) or 0)
        act.run.store.add_callback(hashlib.sha256(token.encode()).hexdigest(), act.run_id, spec.callback,
                                   str(frame) if frame else None, expires, now=now)
        stamp = datetime.datetime.fromtimestamp(expires, datetime.timezone.utc).isoformat(timespec="seconds")
        # the token in the query: the path stays one that network.remote_paths (exact paths) can list
        return {"url": f"{act.run.callback_base}?token={token}", "event": spec.callback, "expires": stamp}


# ------------------------------------------------------------------ semaphores
# A slot of a semaphore shared by every run of the instance (FEAT-2): acquire takes one -- waiting while all are
# held -- and the frame that took it holds it until a release or its own end (done, failed, cancelled). An activity
# pair rather than a state key: a slot usually spans several states (take a render server, render, upload), and
# the frame bound releases it on every way out, as resources close.

class AcquireSpec(KindSpec):
    acquire: str = Field(description="the semaphore: a name in the instance's semaphores setting (a literal)")
    key: Optional[str] = Field(None, description="template: the capacity counts per key (one run per ticket)")

    @field_validator("acquire")
    @classmethod
    def _name(cls, value: str) -> str:
        return check_name(value, "semaphore")


@register
class AcquireKind(ActivityKind):
    key = "acquire"
    spec_model = AcquireSpec
    template_fields = ("key",)
    waits = True
    external = True  # the slots are shared with every run of the runs.db: a mock-only run mocks it (out = an index)
    title = "Acquire slot"
    icon = "lock"
    summary = ("Take a slot of a semaphore all runs of the instance share (its semaphores setting: name -> "
               "capacity); while every slot is held the run waits (status waiting, no running time); out = the slot "
               "index, 0 up to capacity - 1. Held until release, or until the frame that took it ends")

    def label(self, spec: AcquireSpec) -> str:
        return f"slot of {spec.acquire}"

    def references(self, spec: AcquireSpec) -> dict[str, str]:
        return {"semaphore": spec.acquire}

    def replayed(self, spec: AcquireSpec, act: "ActivityRun", out: Any) -> None:
        # the slot the replayed prefix chose by: a fork's -- or a resume's whose hold was released -- claimed as
        # the oldest holder, so one holding it now keeps it and the run waits for it as it goes live
        if isinstance(out, int):
            act.run.claimed(act.run.store.claim_slot(spec.acquire, out, act.run_id, act.key, act.frame.prefix,
                                                     _semaphore_key(spec, act) or ""))

    def replayed_below(self, key: str, data: dict[str, Any], act: "ActivityRun") -> None:
        inputs, out = data.get("inputs") or {}, data.get("out")
        if isinstance(out, int) and inputs.get("acquire"):
            act.run.claimed(act.run.store.claim_slot(inputs["acquire"], out, act.run_id, key, act.frame.prefix,
                                                     _recorded_key(inputs) or ""))

    async def run(self, spec: AcquireSpec, act: "ActivityRun") -> Any:
        return await act.run.take_slot(act, spec.acquire, _semaphore_key(spec, act) or "")


def _semaphore_key(spec: AcquireSpec | ReleaseSpec, act: "ActivityRun") -> Optional[str]:
    """The acquire's or release's key rendered now (params, ctx); None without one. Rendered before the outcome
    is journaled and part of the input hash, so a replay renders the same key."""
    if spec.key is None:
        return None
    value = act.render(spec.key, "key")
    if isinstance(value, bool) or not isinstance(value, (str, int, float)) or str(value) == "":
        raise ActivityError("template_failed", f"{act.path}.key: a semaphore key must be a non-empty string or "
                                               f"number, not {value!r}")
    return str(value)


def _recorded_key(inputs: dict[str, Any]) -> Optional[str]:
    """The semaphore key a journaled acquire or release rendered (its ``inputs``), as ``_semaphore_key`` gave it."""
    value = inputs.get("key")
    return None if value is None else str(value)


class ReleaseSpec(KindSpec):
    release: str = Field(description="the semaphore whose slot this frame gives back (a literal)")
    key: Optional[str] = Field(None, description="template: only this key's slot (default: every one it holds)")

    @field_validator("release")
    @classmethod
    def _name(cls, value: str) -> str:
        return check_name(value, "semaphore")


@register
class ReleaseKind(ActivityKind):
    key = "release"
    spec_model = ReleaseSpec
    template_fields = ("key",)
    title = "Release slot"
    icon = "unlock"
    summary = ("Give back the slot of a semaphore this frame took (acquire) before the frame ends; out = the slot "
               "index, or null when the frame held none")

    def label(self, spec: ReleaseSpec) -> str:
        return f"slot of {spec.release}"

    def references(self, spec: ReleaseSpec) -> dict[str, str]:
        return {"semaphore": spec.release}

    def replayed(self, spec: ReleaseSpec, act: "ActivityRun", out: Any) -> None:
        act.run.store.release_slots(act.run_id, act.frame.prefix, spec.release,  # what the replay claimed before
                                    sem_key=_semaphore_key(spec, act))

    def replayed_below(self, key: str, data: dict[str, Any], act: "ActivityRun") -> None:
        inputs = data.get("inputs") or {}
        if inputs.get("release"):
            act.run.store.release_slots(act.run_id, act.frame.prefix, inputs["release"],
                                        sem_key=_recorded_key(inputs))

    async def run(self, spec: ReleaseSpec, act: "ActivityRun") -> Any:
        released = act.run.store.release_slots(act.run_id, act.frame.prefix, spec.release,
                                               sem_key=_semaphore_key(spec, act))
        return released[0]["slot"] if released else None


# ---------------------------------------------------------------------- machine

class SubmachineSpec(KindSpec):
    machine: str = Field(description="import alias of the submachine, or a template that renders to a machine id "
                                     "(then implements is required)")
    implements: Optional[str] = Field(
        None, description="the interface the machine must implement (./x.yaml, a machine id, <id>.<name>, an import "
                          "alias): required with a templated machine, which is checked against it at run time")
    params: dict[str, Any] = Field(default_factory=dict, description="parameters (templates)")

    @field_validator("machine")
    @classmethod
    def _machine(cls, value: str) -> str:
        return value if "{{" in value else check_name(value, "submachine reference")

    @model_validator(mode="after")
    def _bound(self) -> "SubmachineSpec":
        if self.dynamic and self.implements is None:
            raise ValueError("a machine chosen at run time ({{ ... }}) needs implements: the interface it is checked "
                             "against -- its params and its output")
        return self

    @property
    def dynamic(self) -> bool:
        return "{{" in self.machine


@register
class MachineKind(ActivityKind):
    key = "machine"
    spec_model = SubmachineSpec
    template_fields = ("machine", "params")
    title = "Submachine"
    icon = "layers"
    summary = ("Run an imported machine -- or one chosen at run time by id, checked against an interface -- with "
               "parameters in its own frame; out = the output of its final state (a failed final raises error "
               "submachine_failed with error.data = that output); a chosen id that renders to null runs nothing")

    def submachine(self, spec: SubmachineSpec) -> Optional[str]:
        return spec.machine

    def label(self, spec: SubmachineSpec) -> str:
        return f"{spec.implements} (chosen at run time)" if spec.dynamic else spec.machine

    async def run(self, spec: SubmachineSpec, act: "ActivityRun") -> Any:
        params = act.render(spec.params, "params")
        if not spec.dynamic:
            return await act.run_submachine(spec.machine, params)
        chosen = act.render(spec.machine, "machine")
        if chosen is None or chosen == "":
            act.meta["machine"] = None  # the slot was empty: the journal says so, and nothing ran
            return None
        if not isinstance(chosen, str):
            raise ActivityError("machine_rejected", f"{act.path}: machine renders to {chosen!r}, not a machine id",
                                data={"machine": jsonable(chosen), "reason": "not a machine id"})
        act.meta["machine"] = chosen
        return await act.run_chosen_machine(chosen, spec.implements or "", params)


# --------------------------------------------------------------------- parallel

class JoinCount(Strict):
    count: int = Field(ge=1, description="how many branches must succeed")


class ParallelSpec(KindSpec):
    parallel: dict[str, dict[str, Any]] = Field(description="branch name -> activity")
    fail: Literal["fast", "collect"] = Field(
        "fast", description="fast: the first failure cancels the rest and is the error; "
                            "collect: out[branch] = {status, out | error}")
    join: Union[Literal["all", "first"], JoinCount] = Field(
        "all", description="all: every branch; first: the first branch that succeeds ends it, the others are "
                           "cancelled -- out = {that branch: out}; {count: n}: the first n that succeed. With first or "
                           "count a failed branch only counts against them: too many raise join_failed")

    @model_validator(mode="after")
    def _join(self) -> "ParallelSpec":
        if self.join != "all":
            if "fail" in self.model_fields_set:
                raise ValueError("fail belongs to join: all -- with first or count a failed branch only counts "
                                 "against the branches still to succeed")
            if self.needed() > len(self.parallel):
                raise ValueError(f"join: count {self.needed()} is more than the {len(self.parallel)} branch(es)")
        return self

    def needed(self) -> int:
        return len(self.parallel) if self.join == "all" else 1 if self.join == "first" else self.join.count

    @field_validator("parallel")
    @classmethod
    def _branches(cls, value: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        if len(value) < 1:
            raise ValueError("parallel needs at least one branch")
        for name in value:
            check_name(name, "branch name")
        return value


@register
class ParallelKind(ActivityKind):
    key = "parallel"
    spec_model = ParallelSpec
    title = "Parallel"
    icon = "git-branch"
    summary = "Run several activities at once and join; out = {branch: out}"
    nested_map = ("parallel",)

    def label(self, spec: ParallelSpec) -> str:
        return ", ".join(spec.parallel)

    async def run(self, spec: ParallelSpec, act: "ActivityRun") -> Any:
        labels = list(spec.parallel)
        children = [(f"b.{label}", spec.parallel[label], None) for label in labels]
        if spec.join != "all":
            return await quorum(act, children, spec.needed())
        results = await join(act, children, spec.fail, concurrency=len(labels))
        return dict(zip(labels, results))


# -------------------------------------------------------------------------- map

class MapSpec(KindSpec):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)

    map: str = Field(description="Python expression giving the list of items")
    as_: str = Field("item", alias="as", description="name of the item variable in each's templates")
    each: dict[str, Any] = Field(description="the activity run per item")
    concurrency: int = Field(1, ge=1, le=64, description="items at once; 1 = strictly in list order")
    fail: Literal["fast", "collect"] = Field("fast", description="as in parallel")
    until: Optional[str] = Field(
        None, description="Python expression over out (and the item, index): the first item in list order it holds "
                          "for ends the map -- out = the results up to it; later items are cancelled or never start")

    @field_validator("as_")
    @classmethod
    def _as(cls, value: str) -> str:
        from plugins.stategraph.model.code import SCOPE_NAMES

        if value in SCOPE_NAMES or value == "index":
            raise ValueError(f"as: {value!r} would shadow a name in scope; pick another item name")
        return check_name(value, "map variable")


@register
class MapKind(ActivityKind):
    key = "map"
    spec_model = MapSpec
    title = "Map"
    icon = "list-todo"
    summary = ("Run one activity per item of a list; out = list of results in item order (with until: up to the "
               "first item it holds for)")
    code_fields = ("map", "until")
    nested_one = ("each",)

    def label(self, spec: MapSpec) -> str:
        return f"for {spec.as_} in {spec.map}"[:80]

    def child_scope_names(self, spec: MapSpec) -> tuple[str, ...]:
        return (spec.as_, "index")

    def extra_inputs(self, spec: MapSpec, act: "ActivityRun") -> dict[str, Any]:
        return {"items": _items(spec, act)}

    async def run(self, spec: MapSpec, act: "ActivityRun") -> Any:
        items = _items(spec, act)

        def until(index: int, out: Any) -> bool:
            return bool(act.evaluate(spec.until, "until", out=out, **{spec.as_: items[index], "index": index}))

        return await join(act, [(f"i.{i}", spec.each, {spec.as_: item, "index": i}) for i, item in enumerate(items)],
                          spec.fail, concurrency=spec.concurrency, until=until if spec.until else None)


def _items(spec: MapSpec, act: "ActivityRun") -> list[Any]:
    """The map's items: a list (a tuple, a generator, a dict's .items() count as one) -- None is no items. A string
    or a dict would run one child per character or key: that is refused."""
    items = act.plain(act.evaluate(spec.map, "map"))
    if items is None:
        return []
    if not isinstance(items, list):
        hint = " (for a dict's entries write .items())" if isinstance(items, dict) else ""
        raise ActivityError("template_failed", f"{act.path}: map must give a list, got {type(items).__name__}{hint}",
                            where=f"{act.path}.do.map")
    return items


async def join(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]],
               fail: str, *, concurrency: int, until: Optional[Any] = None) -> list[Any]:
    """Run children with a concurrency bound; results in child order.

    ``fail: fast`` -- a replayed failure ends the join before anything runs live
    (so replay reproduces the original outcome), and a live failure cancels the
    rest. ``fail: collect`` -- every child runs; a result is {status, out|error}.
    With ``concurrency`` 1 the children run strictly one after another in order.

    ``until(index, out)`` (a map's until): the first child in order whose out it holds for ends the join -- the
    results up to it; the children after it are cancelled at once (within the step that cut them: none of them ends
    after the cut), or never start. By index, not by time: a replay cuts where the recorded run did.

    A cancel ends the children; one that is still replaying replays on into the
    end its journal gives it (docs/stategraph_design.md §3.10), and one the crashed
    run had started that the cancel stopped before it began here replays into its
    end afterwards.
    """
    if fail == "fast":
        for label, _, _ in children:
            error = act.recorded_error(label)
            if error is not None:
                _count_unreplayed(act, children)
                _name_child(error, label)
                await _end_branches(act, [child for child in children if child[0] != label])
                raise error
    gate = asyncio.Semaphore(concurrency)
    results: list[Any] = [None] * len(children)
    begun: set[str] = set()
    failed: list[str] = []  # fail: fast -- a child failed: none begins after it (its slot frees before gather sees it)
    cut: dict[str, Optional[int]] = {"at": None}  # the first index until held for
    past = lambda index: cut["at"] is not None and index > cut["at"]  # noqa: E731

    def held(index: int, result: Any) -> None:
        """until on a child's result: where it holds, the children after it are cut."""
        succeeded = fail == "fast" or result["status"] == "succeeded"
        if until is None or past(index) or not succeeded:
            return
        if until(index, result if fail == "fast" else result["out"]):
            cut["at"] = index
            for later, task in enumerate(tasks):  # only the begun: a task cancelled before its first step never
                # reaches one()'s except and fails the gather -- the rest sees past() when it gets its turn
                if later > index and not task.done() and children[later][0] in begun:
                    task.cancel()

    async def one(index: int, label: str, raw: dict[str, Any], extra: Optional[dict[str, Any]]) -> None:
        try:
            async with gate:
                if past(index) or failed:
                    return  # never started: the cut, or a failed sibling, is before it
                begun.add(label)
                if fail == "fast":
                    try:
                        results[index] = await act.child(label, raw, extra)
                    except ActivityError as exc:
                        _name_child(exc, label)
                        failed.append(label)
                        raise
                else:
                    try:
                        results[index] = {"status": "succeeded", "out": await act.child(label, raw, extra)}
                    except ActivityError as exc:
                        results[index] = {"status": "failed", "error": exc.as_dict()}
                held(index, results[index])
        except asyncio.CancelledError:
            if past(index):
                return  # cut by until: not the join's cancel
            raise

    tasks: list["asyncio.Future[None]"] = []
    tasks.extend(asyncio.ensure_future(one(i, *child)) for i, child in enumerate(children))
    try:
        await asyncio.gather(*tasks)
    except BaseException as exc:
        from plugins.stategraph.engine.activity import ReplayDivergence, RunAbort

        for task in tasks:  # the rest ends; a branch's finally activities run to their end (§3.10)
            if not task.done() and not task.cancelling():
                task.cancel()
        # an abort (step_limit) or a divergence keeps its outcome: a terminate that comes while the rest ends
        # does not replace it -- only a halt does
        keep = isinstance(exc, (RunAbort, ReplayDivergence))
        while True:
            try:
                await asyncio.gather(*tasks, return_exceptions=True)
                await _end_branches(act, [child for child in children if child[0] not in begun])
                break
            except asyncio.CancelledError:
                if not keep or act.run.stopping or act.run.lost:
                    raise
        raise exc
    if cut["at"] is not None:
        await _end_branches(act, [child for child in children if child[0] not in begun])  # cut before they began
        results = results[:cut["at"] + 1]
    # fail: collect -- every child ran to its end, each kept its outcome (its journal row); a resumable failure among
    # them ends the join after all (docs/stategraph_design.md §5.3): a resume runs that child again, the others replay
    stopped = next((r["error"] for r in results if isinstance(r, dict) and r.get("status") == "failed"
                    and (r.get("error") or {}).get("resumable")), None) if fail == "collect" else None
    if stopped is not None:
        raise ActivityError.from_dict(stopped)
    return results


async def quorum(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]],
                 needed: int) -> dict[str, Any]:
    """``join: first | {count}``: every child at once, until ``needed`` succeeded -- {name: out} of those, in child
    order -- or so many failed that ``needed`` cannot: join_failed with every failure. The rest is cancelled; its
    finally and close activities run (§3.10).

    Which children decided is the journal's: the join writes a row as it sees each child end (``joined``: an
    activity's own row keeps the seq it started with), and a replay reads their order first and ends as the
    recorded run did -- the children it did not decide by replay into their ends. Undecided, the recorded ones
    replay and the rest runs live.
    """
    allowed = len(children) - needed  # failures it survives
    won: list[str] = []
    lost: dict[str, ActivityError] = {}

    def order(index: int, label: str) -> tuple[float, int]:  # an end without its row (a kill between the two
        seen = act.run.joined.get(act.child_key(label))       # writes) counts after the ones with theirs
        return (math.inf if seen is None else seen, index)

    ends = sorted((order(index, label), label) for index, (label, _, _) in enumerate(children)
                  if act.child_key(label) in act.run.recorded)
    for _, label in ends:
        error = act.recorded_error(label)
        if error is None:
            won.append(label)
        else:
            lost[label] = error
        if len(won) >= needed or len(lost) > allowed:
            decided = set(won) | set(lost)
            _count_unreplayed(act, children, replayed=set(won) if len(won) >= needed else set())
            await _end_branches(act, [child for child in children if child[0] not in decided])
            if len(won) < needed:
                raise _join_failed(act, needed, lost)
            outs = {label: await act.child(label, raw, extra) for label, raw, extra in children if label in won}
            return {label[2:]: out for label, out in outs.items()}
    won, lost = [], {}
    outs: dict[str, Any] = {}
    begun: set[str] = set()
    fatal: list[BaseException] = []
    over = asyncio.Event()
    finished = {"n": 0}

    def ended(label: str, failed: bool) -> None:
        key = act.child_key(label)
        if key not in act.run.joined:  # once: a replayed child keeps the place it ended at
            act.run.joined[key] = None
            act.run.write("trace", f"{key}:joined", state=act.state, status="joined", data={"child": key, "failed": failed})

    async def one(label: str, raw: dict[str, Any], extra: Optional[dict[str, Any]]) -> None:
        begun.add(label)
        try:
            outs[label] = await act.child(label, raw, extra)
            ended(label, False)
            won.append(label)
            if len(won) >= needed:
                over.set()
        except ActivityError as exc:
            ended(label, True)
            lost[label] = exc
            if len(lost) > allowed:
                over.set()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # an abort (step_limit) or a divergence: it ends the run
            fatal.append(exc)
            over.set()
        finally:
            finished["n"] += 1
            if finished["n"] == len(children):
                over.set()

    tasks = [asyncio.ensure_future(one(*child)) for child in children]
    try:
        await over.wait()
    finally:  # decided, or cancelled from outside: the rest is cut, and a branch's finally runs to its end
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await _end_branches(act, [child for child in children if child[0] not in begun])
    if fatal:
        raise fatal[0]
    if len(won) < needed:
        raise _join_failed(act, needed, lost)
    winners = set(won[:needed])  # the first to end: a later one that ended before the cut does not count
    return {label[2:]: outs[label] for label, _, _ in children if label in winners}


def _join_failed(act: "ActivityRun", needed: int, lost: dict[str, ActivityError]) -> ActivityError:
    stopped = next((error for error in lost.values() if error.extra.get("resumable")), None)
    if stopped is not None:  # one of them ended on a resumable failure: so does the join (§5.3)
        return stopped
    return ActivityError("join_failed", f"{act.path}: {len(lost)} branch(es) failed -- {needed} cannot succeed any more",
                         data={label[2:]: error.as_dict() for label, error in lost.items()})


def _name_child(error: ActivityError, label: str) -> None:
    """``error.branch`` / ``error.index``: the child of THIS join that failed -- set, not defaulted, and the other
    one dropped, so a join nested in a branch or an item leaves no name of its own for the outer state to read."""
    branch = label.startswith("b.")
    error.extra.pop("index" if branch else "branch", None)
    error.extra["branch" if branch else "index"] = label[2:] if branch else int(label[2:])


def _count_unreplayed(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]],
                      replayed: frozenset[str] | set[str] = frozenset()) -> None:
    """A join that ends from the journal does not replay the children that had ended: what they spent counts into
    run.cost all the same, as it did live (``replayed``: the ones it replays, counted by their replay). A child in
    flight is not counted here: _end_branches replays its frame, whose activities count as they replay."""
    for label, _, _ in children:
        key = act.child_key(label)
        if label not in replayed and key in act.run.recorded:
            act.run.count_recorded(key)


async def _end_branches(act: "ActivityRun", children: list[tuple[str, dict[str, Any], Optional[dict[str, Any]]]]) -> None:
    """Branches the crashed run had started that do not run here -- a fail-fast join had cancelled them, or a
    cancel stopped them before they began: each replays into its frame's end, never live, so its finally and
    close activities complete (docs/stategraph_design.md §3.10). A branch the crashed run never started has
    nothing to end. A cancel from outside meanwhile lets the ones that began end; the rest follow, then it
    raises on."""
    ending = [child for child in children if act.child_key(child[0]) in act.run.started]
    act.run.cancelled_below.update(act.child_key(child[0]) for child in ending)  # their endings are bounded
    arrived = False
    while ending and act.run.may_finalize():
        begun: set[str] = set()

        async def one(label: str, raw: dict[str, Any], extra: Optional[dict[str, Any]]) -> None:
            begun.add(label)
            await act.child(label, raw, extra, ending_only=True)

        tasks = [asyncio.ensure_future(one(*child)) for child in ending]
        try:
            await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.CancelledError:
            arrived = True
            await asyncio.gather(*tasks, return_exceptions=True)
        ending = [child for child in ending if child[0] not in begun]
    if arrived:
        raise asyncio.CancelledError()
