"""The system prompt of an agent: the sources it can come from, in their order (PromptRenderer), what a prompt
template can ask for (build_context_values), and the skills appended to it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, TYPE_CHECKING
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
import logging

from agent_system.servers.agent import reply_suggestion
from agent_system.utils.prompt_renderer import PROMPT_ENV, compiled, get_datetime_context, render_prompts

if TYPE_CHECKING:
    from agent_system.config.models import AgentConfig, AgentSystemConfig

logger = logging.getLogger(__name__)


@dataclass
class PromptContext:
    """Context for prompt rendering."""
    agent_name: str
    agent_config: AgentConfig
    system_config: AgentSystemConfig
    available_tools: list[str]
    max_steps: int
    current_step: int  # from 1
    agent_instance: Any
    session_template_vars: Optional[Dict[str, Any]] = None  # they override agent_config's
    # Plugin types with an enabled instance, and the enabled external MCP
    # servers -- the installation, not this agent's allowlist (that is tools).
    plugins: list[str] = field(default_factory=list)
    mcp_servers: list[str] = field(default_factory=list)


def build_context_values(context: PromptContext) -> Dict[str, Any]:
    """What a prompt template can use. It can branch on what is there:

      * ``tools`` -- what this agent may call: server names, tool names and
        ``server.tool`` for external MCP tools. ``has_tool(pattern)`` asks it
        with fnmatch patterns, because tool names carry the instance name
        (``has_tool('*_manage_sub_agent')``, ``has_tool('github.*')``).
      * ``plugins`` -- plugin types installed and switched on, whether this
        agent may use them or not (``'stategraph' in plugins``).
      * ``mcp_servers`` -- external MCP servers switched on.

    None of them may change between two steps: the system prompt is the
    cached prefix. So they come from configuration, never from a live state
    such as a connection.
    """
    tools = context.available_tools

    def has_tool(pattern: str) -> bool:
        return any(fnmatchcase(name, pattern) for name in tools)

    context_vals = {
        "tools": tools,
        "has_tool": has_tool,
        "plugins": context.plugins,
        "mcp_servers": context.mcp_servers,
        "max_steps": context.max_steps,
        "current_step": context.current_step
    }

    if (hasattr(context.system_config, 'context') and
            context.system_config.context.auto_datetime):
        dt_ctx = get_datetime_context(
            context.system_config.context.timezone,
            context.system_config.context.location
        )
        context_vals.update(dt_ctx)

    # Later ones win: the agent's own variables, then the session's
    if context.agent_config.template_vars:
        context_vals.update(context.agent_config.template_vars)

    if context.session_template_vars:
        context_vals.update(context.session_template_vars)

    # ... but not over the fixed ones: the agent's configuration (tool instances, directories) was built with them,
    # and with a session's value the prompt would name tools the agent does not have.
    if getattr(context.agent_config, "fixed_vars", None):
        context_vals.update(context.agent_config.fixed_vars)

    return context_vals


class PromptStrategy(ABC):
    """One source a system prompt can come from."""
    
    @abstractmethod
    def can_handle(self, context: PromptContext) -> bool:
        """Whether the agent has this source."""
        pass
    
    @abstractmethod
    def render(self, context: PromptContext) -> tuple[str, Optional[str]]:
        """(the system prompt, None); an empty prompt leaves it to the next source."""
        pass
    
    def _get_context_values(self, context: PromptContext) -> Dict[str, Any]:
        """``build_context_values``, for a strategy."""
        return build_context_values(context)


class SubclassHookStrategy(PromptStrategy):
    """The agent class makes its own: ``get_custom_system_prompt(context_values)``."""
    
    def can_handle(self, context: PromptContext) -> bool:
        return hasattr(context.agent_instance, 'get_custom_system_prompt')
    
    def render(self, context: PromptContext) -> tuple[str, Optional[str]]:
        context_vals = self._get_context_values(context)
        
        try:
            custom_prompt = context.agent_instance.get_custom_system_prompt(context_vals)
            if custom_prompt:
                logger.debug(
                    "Agent %s using subclass custom system prompt (len=%d)",
                    context.agent_name, len(custom_prompt)
                )
                return custom_prompt, None
        except Exception as e:  # pragma: no cover
            logger.warning(
                "Custom system prompt hook failed for agent %s: %s",
                context.agent_name, e
            )
        
        return "", None


#: (agent, prompt) pairs already reported as not rendering: a prompt is rendered for every model call.
_reported_broken_prompts: set[tuple[str, str]] = set()


class RawPromptStrategy(PromptStrategy):
    """``agent_config.system_prompt``, a Jinja template."""
    
    def can_handle(self, context: PromptContext) -> bool:
        system_prompt_raw = getattr(context.agent_config, 'system_prompt', None)
        return bool(system_prompt_raw)
    
    def render(self, context: PromptContext) -> tuple[str, Optional[str]]:
        system_prompt_raw = context.agent_config.system_prompt
        context_vals = self._get_context_values(context)
        
        logger.debug(
            "Agent %s using in-memory system_prompt (length=%s)",
            context.agent_name, len(system_prompt_raw or '')
        )
        
        try:
            return compiled(PROMPT_ENV, system_prompt_raw).render(**context_vals), None
        except Exception as e:
            # As for a template file: with the default prompt instead, the agent would go on with all its tools and
            # none of its rules.
            key = (context.agent_name, system_prompt_raw)
            if key not in _reported_broken_prompts:
                _reported_broken_prompts.add(key)
                logger.warning("Agent %s: its system_prompt does not render (%s); it is sent unrendered",
                               context.agent_name, e)
            return system_prompt_raw, None


class TemplateFileStrategy(PromptStrategy):
    """``agent_config.system_template``: the whole file is the prompt, a Jinja template."""

    def can_handle(self, context: PromptContext) -> bool:
        system_template_path = getattr(context.agent_config, 'system_template', None)
        return bool(system_template_path)

    def render(self, context: PromptContext) -> tuple[str, Optional[str]]:
        system_template_path = context.agent_config.system_template
        context_vals = self._get_context_values(context)

        logger.debug(
            "Agent %s rendering system_template from path: %s",
            context.agent_name, system_template_path
        )

        # The datetime values are already in context_vals, beneath the
        # template_vars; merging them again here would override a pinned date.
        rendered = render_prompts(system_template_path, context_vals, auto_datetime=False)
        system_prompt = rendered.get("system_prompt", "")
        if not system_prompt.strip():
            logger.warning(
                "Agent %s: system_template '%s' rendered to an empty prompt; "
                "the agent will fall back to the default prompt.",
                context.agent_name, system_template_path)
        return system_prompt, None


class DefaultPromptStrategy(PromptStrategy):
    """The last source: one fixed sentence."""
    
    def can_handle(self, context: PromptContext) -> bool:
        return True
    
    def render(self, context: PromptContext) -> tuple[str, Optional[str]]:
        logger.debug(
            "Agent %s has no prompts config, using default system prompt",
            context.agent_name
        )
        return "You are an assistant agent.", None


#: Missing-skill names already reported, so the error is logged once per agent
#: instead of on every single render (prompts render on every LLM call).
_reported_missing_skills: set[tuple[str, str]] = set()


class PromptRenderer:
    """The system prompt from the first source that gives one -- the class's own, ``system_prompt``,
    ``system_template``, the default -- with the agent's skills appended."""

    def __init__(self):
        self.strategies = [
            SubclassHookStrategy(),
            RawPromptStrategy(),
            TemplateFileStrategy(),
            DefaultPromptStrategy(),
        ]

    def render(self, context: PromptContext) -> tuple[str, Optional[str]]:
        """(the system prompt, None)."""
        system_prompt, tools_prompt = "You are an assistant agent.", None
        for strategy in self.strategies:
            if strategy.can_handle(context):
                result = strategy.render(context)
                if result[0]:
                    system_prompt, tools_prompt = result
                    break

        system_prompt = self._append_skills(system_prompt, context)
        # Static text at the end: the cached prefix stays as it is between calls. A prompt with
        # its own wording of it (it names the tag) is not told twice.
        if reply_suggestion.enabled(context.agent_config) and reply_suggestion.OPEN not in system_prompt:
            system_prompt = f"{system_prompt.rstrip()}\n\n{reply_suggestion.INSTRUCTION}"
        return system_prompt, tools_prompt

    def _append_skills(self, system_prompt: str, context: PromptContext) -> str:
        """The bodies of the ``always`` skills and an index of the ``on_demand`` ones, at the end of the prompt.

        In their configured order, the run's own (``run_events(skills=...)``) after them: the system prompt is the
        cached prefix and has to be the same in every call. Of an ``on_demand`` skill the one-line description: the
        agent fetches the body when it needs it, and has to know that it is there.
        """
        from agent_system.core.request_context import current_run_skills

        skills_cfg = getattr(context.agent_config, "skills", None)
        wanted = list(getattr(skills_cfg, "always", []) or []) if skills_cfg else []
        wanted += [name for name in current_run_skills.get() or () if name not in wanted]
        on_demand = list(getattr(skills_cfg, "on_demand", []) or []) if skills_cfg else []
        if not wanted and not on_demand:
            return system_prompt

        from agent_system.skills.registry import configured_skill_registry

        # Cheap enough for every LLM call: only a change of the configured roots reads the disk.
        registry = configured_skill_registry(context.system_config)
        parts = [system_prompt.rstrip()] if system_prompt.strip() else []

        for name in wanted:
            skill = registry.get(name)
            if skill is None:
                key = (context.agent_name, name)
                if key not in _reported_missing_skills:
                    _reported_missing_skills.add(key)
                    logger.error(
                        "Agent %s: skill '%s' not found — it will be MISSING from the "
                        "prompt. Known skills: %s (scanned: %s)",
                        context.agent_name, name, registry.names() or "none",
                        registry.scanned_dirs or "no dirs",
                    )
                continue
            try:
                # As written, not as a template: a literal {{ ... }} in the instructions would render empty.
                rendered = skill.body().strip()
            except Exception as e:  # a broken skill must not kill the run
                logger.error(
                    "Agent %s: skill '%s' failed to render (%s) — skipped",
                    context.agent_name, name, e,
                )
                continue
            if rendered:
                parts.append(rendered)
                logger.debug(
                    "Agent %s: appended skill '%s' v%s (%d chars)",
                    context.agent_name, skill.name, skill.version, len(rendered),
                )

        index = self._on_demand_index(on_demand, registry, context)
        if index:
            parts.append(index)

        return "\n\n".join(parts)

    def _on_demand_index(self, names, registry, context: PromptContext) -> str:
        """A line per skill the agent can fetch with the tools of the ``skills`` plugin; "" when it has none."""
        lines = []
        for name in names:
            skill = registry.get(name)
            if skill is None:
                key = (context.agent_name, name)
                if key not in _reported_missing_skills:
                    _reported_missing_skills.add(key)
                    logger.error(
                        "Agent %s: on_demand skill '%s' not found — it will be MISSING "
                        "from the index. Known skills: %s (scanned: %s)",
                        context.agent_name, name, registry.names() or "none",
                        registry.scanned_dirs or "no dirs",
                    )
                continue
            if skill.user_only:  # the skills tools do not open it: an entry here would name a closed door
                key = (context.agent_name, name)
                if key not in _reported_missing_skills:
                    _reported_missing_skills.add(key)
                    logger.error("Agent %s: on_demand skill '%s' is for the user to start (disable-model-invocation) "
                                 "— left out of the index.", context.agent_name, name)
                continue
            desc = " ".join((skill.description or "").split()) or "(no description)"
            lines.append(f"- `{skill.name}`: {desc}")

        if not lines:
            return ""
        # The tools carry their instance's name: name the ones this agent has.
        # The type is compared after inheritance (`kb2: {type: kb}`, `kb: {type: skills}`).
        from agent_system.config.settings import get_tool_server_config

        tools = set(context.available_tools)
        servers = getattr(context.system_config.plugins, "servers", None) or {}
        instance = next((name for name in servers if f"{name}_read" in tools
                         and getattr(get_tool_server_config(name, context.system_config), "type", None) == "skills"),
                        None)
        if instance is None:
            key = (context.agent_name, "")
            if key not in _reported_missing_skills:
                _reported_missing_skills.add(key)
                logger.error("Agent %s has on_demand skills but no skills tool to read them "
                             "(allow e.g. skills/*) — the index is left out.", context.agent_name)
            return ""
        return (
            "## Available skills\n\n"
            "Reference material you can load when a task needs it. Read a skill with "
            f"`{instance}_read`; list its bundled files with `{instance}_list`.\n\n"
            + "\n".join(lines)
        )
