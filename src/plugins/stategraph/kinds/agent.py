"""The agent kind -- an agent's answer, parsed and checked -- and the tool kind."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import json
from typing import TYPE_CHECKING, Any, Literal, Optional, Union

from pydantic import ConfigDict, Field, field_validator, model_validator

from agent_system.servers.agent.components.tool_bindings import form_problem
from plugins.stategraph.model.code import jsonable

from .base import ActivityError, ActivityKind, KindSpec, register, vars_object
from .support import _CALL_POOL, _in_thread, check_callable_ref, param_ref, resolve_callable

if TYPE_CHECKING:
    from plugins.stategraph.engine.activity import ActivityRun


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
                          "{{ params.x }} with an enum or of type llm_profile (empty: no choice); the agent's chain "
                          "stays its fallback. Not with advanced")
    llm_params: Union[dict[str, Any], str] = Field(
        default_factory=dict, description="LLM params for this call (service_tier, thinking_level, ...) over the "
                                          "agent's own for the model it runs on: a map of templates, or one "
                                          "template that renders to an object; not which model (provider, model, ...)")
    tool_bindings: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="{tool pattern: {parameter: value (template)}}: the call's tool calls are "
                                          "held to these values, and so are the sub-agents it spawns through a SAM")
    advanced: bool = Field(False, description="use the agent's advanced model profile: model_tier: advanced")
    model_tier: Optional[Literal["worker", "normal", "advanced"]] = Field(
        None, description="the model tier this call runs on instead of the agent's own (agent_config.model_tier); a "
                          "profile that llm_profile's parameter names goes before it")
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
        if self.llm_profile is not None and self.model_tier is not None and "{{" not in self.llm_profile:
            raise ValueError("llm_profile or model_tier, not both: each picks the model the call runs on (a parameter's "
                             "llm_profile may be empty, the tier holds then)")
        one_tier(self.advanced, self.model_tier)
        if self.llm_profile is not None and "{{" in self.llm_profile and not param_ref(self.llm_profile):
            raise ValueError("llm_profile: a literal or {{ params.<name> }} with an enum or of type "
                             "llm_profile -- a computed name would bypass the configuration check")
        return self


def one_tier(advanced: bool, model_tier: Optional[str]) -> None:
    """Refuse a step that names two tiers; ``advanced: true`` is ``model_tier: advanced``."""
    if advanced and model_tier not in (None, "advanced"):
        raise ValueError(f"advanced: true or model_tier: {model_tier}, not both: each names the tier the call runs on")


def tier_args(spec: Any) -> tuple[bool, dict[str, str]]:
    """``(advanced, {"model_tier": ...})`` of a step for the backend, the tier only where it is worker or normal: a
    backend written before it runs every other step as it did."""
    tier = spec.model_tier
    return spec.advanced or tier == "advanced", {"model_tier": tier} if tier in ("worker", "normal") else {}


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
        named = act.render(spec.llm_profile, "llm_profile") if spec.llm_profile else None
        profile = None if named in (None, "") else str(named)  # a parameter of type llm_profile may name none
        advanced, tier = (False, {}) if profile else tier_args(spec)
        bindings = act.render(spec.tool_bindings, "tool_bindings") if spec.tool_bindings else None
        problem = form_problem(bindings) if bindings else None  # a template may render to what cannot be bound
        if problem:
            raise ActivityError("config", f"{act.path}: {problem}")
        # passed only when set: a backend written before them runs every other machine as it did
        tuned = {key: value for key, value in (("llm_profile", profile), ("llm_params", llm_params),
                                               ("tool_bindings", bindings), *tier.items()) if value}
        if spec.tools is not None:  # [] too: a call that may use no tool
            tuned["tools"] = _texts(act.render(spec.tools, "tools"), f"{act.path}.tools")
        if spec.skills is not None:
            tuned["skills"] = _texts(act.render(spec.skills, "skills"), f"{act.path}.skills")
        act.meta["agent"] = agent
        if spec.continue_:
            instance: Optional[str] = str(act.render(spec.continue_, "continue"))
            text = await act.backend.agent_continue(act, agent=agent, instance_id=instance, message=task,
                                                    advanced=advanced, vars=variables, **tuned)
        else:
            text, instance = await act.backend.agent_create(act, agent=agent, task=task,
                                                            advanced=advanced, vars=variables, **tuned)
        act.meta["instance_id"] = instance
        if spec.schema_ is None and spec.parse is None and spec.check is None:
            return text
        parser = resolve_callable(spec.parse, act, "parse") if spec.parse else None
        checker = resolve_callable(spec.check, act, "check") if spec.check else None
        return await usable_answer(act, agent=agent, instance=instance, text=text, parser=parser,
                                   schema=spec.schema_, retries=spec.parse_retries, advanced=advanced,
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
    ``tuned`` llm_profile/llm_params/model_tier), ``retries`` times, then fails the activity."""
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
