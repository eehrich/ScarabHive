"""What the chat talks to: the agent, its LLM profile and thinking level, its tools and skills.

/model and /think switch the client the next turn runs on, /agent the agent
and with it the session, /tools and /skills say what that agent really has,
and /context what its prompt, its tools and the conversation make of the
window. The skills are also what a /word the REPL does not know may run.
repl.py's command table points each command at its handler (_on_<command>).
"""
from __future__ import annotations

import difflib
import logging
import shutil
from typing import TYPE_CHECKING, Any, Optional

from agent_system.chat_actions import (
    context_breakdown,
    live_context_window,
    measured_context,
    one_line as _one_line,
)
from agent_system.chat_commands import group_tools_by_server, runnable_skill_names
from agent_system.plugin_commands import collect_plugin_commands
from agent_system.llm.model_tiers import (
    ADVANCED,
    CHOSEN_TIERS,
    llm_tiers_problem,
    parse_tier_choice,
    tier_label,
)
from ..common import colorize
from . import context, display, interruptible

if TYPE_CHECKING:
    from .context import _ChatContext
    from .display import ChatRenderer
    from .repl import _Repl

logger = logging.getLogger(__name__)


def _build_profile(ctx: "_ChatContext", wanted: str,
                   params: Optional[dict] = None) -> tuple[Any, str]:
    """(client, label) for LLM profile *wanted*; raises if it cannot be built.

    The switch ``--llm`` performs, with *params* (None: the chat's own) applied
    to the new profile. Changes nothing, so an interrupt while it builds leaves
    the chat as it was.
    """
    from ...llm.factory import override_for_profile

    return override_for_profile(getattr(ctx.agent, "system_config", None),
                                getattr(ctx.agent, "agent_config", None),
                                wanted, (ctx.llm_params if params is None else params) or None)


def _set_thinking(ctx: "_ChatContext", payload: str) -> bool:
    """Show or change the thinking level of this chat (/think); True if it changed.

    It goes into the chat's llm_params, which every profile /model switches to
    takes along, as with --llm-params. On the agent's own profile and with no
    params left, the chat runs on the agent's own client again.
    """
    from ...llm.factory import THINKING_LEVELS

    wanted = payload.strip().lower()
    current = ctx.llm_params.get("thinking_level")
    if not wanted:
        print(f"Thinking: {current or 'default'}")
        print(f"  /think {'|'.join(THINKING_LEVELS)} sets it, /think default takes the model's own.")
        return False
    if wanted != "default" and wanted not in THINKING_LEVELS:
        print(f"Unknown thinking level: {wanted}   (one of {', '.join(THINKING_LEVELS)}, or default)")
        return False
    params = dict(ctx.llm_params)
    if wanted == "default":
        params.pop("thinking_level", None)
    else:
        params["thinking_level"] = wanted
    if params == ctx.llm_params:
        print(f"Thinking: already {current or 'default'}.")
        return False
    built = (None, None)
    if params or ctx.llm_profile != context._own_profile(ctx):
        try:
            built = _build_profile(ctx, ctx.llm_profile, params)
        except Exception as e:
            # The old client is still good; a failed switch must not end the chat.
            logger.error("Could not set thinking level %s: %s", wanted, e, exc_info=True)
            display._say(f"Could not set thinking to '{wanted}': {e}")
            return False
    client, label = built
    context._choose_llm(ctx, client, ctx.llm_profile, label, params=params)
    context._note_the_llm(ctx)
    print(f"Thinking: {params.get('thinking_level') or 'default'}   (from the next message on)")
    return True


def _llm_profiles(ctx: "_ChatContext") -> dict:
    """The configured LLM profiles -- one reader for the switch and its Tab."""
    llm_system = getattr(getattr(ctx.agent, "system_config", None), "llm_system", None)
    return dict(getattr(llm_system, "profiles", None) or {})


def _set_tier(ctx: "_ChatContext", tier: str, wanted: str) -> bool:
    """Show or change the model of this chat's sub-agents on *tier* (``/model worker ...``); True if it changed.

    For the sub-agents on their parent's models (agent_config.inherit_parent_llm); the others keep their own.
    """
    if not wanted:
        print(f"{tier.capitalize()} tier: {tier_label(ctx.llm_tiers.get(tier))}")
        print(f"  /model {tier} <profile> [thinking level] sets it, /model {tier} default takes each agent's own"
              + (f", /model {tier} off uses none." if tier == ADVANCED else "."))
        return False
    choice = parse_tier_choice(wanted)
    if choice is not None:
        problem = llm_tiers_problem({tier: choice}, _llm_profiles(ctx))
        if problem:
            print(f"{problem}   (/model lists the profiles)")
            return False
    if choice == ctx.llm_tiers.get(tier):
        print(f"{tier.capitalize()} tier: already {tier_label(choice)}.")
        return False
    ctx.llm_tiers = {**{name: kept for name, kept in ctx.llm_tiers.items() if name != tier},
                     **({} if choice is None else {tier: choice})}
    context._note_the_llm(ctx)
    print(f"{tier.capitalize()} tier: {tier_label(choice)}   (for sub-agents, from the next message on)")
    return True


def _style_text(text: str, code: str, ansi: Optional[bool]) -> str:
    if ansi is True:
        return f"\x1b[{code}m{text}\x1b[0m"
    if ansi is False:
        return text
    return colorize(text, code)


def _switch_model(ctx: "_ChatContext", payload: str, *, ansi: Optional[bool] = None) -> bool:
    """Show or change the LLM profile this chat runs on, or one of its sub-agents' tiers; True if it changed.

    The next turn reads ctx.llm_override, and the choice goes into the
    session metadata so continuing the session later starts on it again
    (session_defaults.load_session_settings reads it back) -- the caller writes
    the record at once.
    """
    use_ansi = getattr(ctx, "_ansi", None) if ansi is None else ansi
    profiles = _llm_profiles(ctx)
    wanted = payload.strip()
    tier, _, rest = wanted.partition(" ")
    if tier.lower() in CHOSEN_TIERS and wanted not in profiles:
        return _set_tier(ctx, tier.lower(), rest.strip())

    if not wanted:
        print(f"{_style_text('LLM:', '1', use_ansi)} {ctx.llm_label()}")
        for tier in CHOSEN_TIERS:
            print(_style_text(f"  sub-agents, {tier} tier: {tier_label(ctx.llm_tiers.get(tier))}", "90", use_ansi))
        if not profiles:
            print(_style_text("  (no profiles configured)", "90", use_ansi))
            return False
        current = ctx.llm_profile
        cols = shutil.get_terminal_size((96, 24)).columns
        name_col = min(max((len(n) for n in profiles), default=12) + 2, 34)
        desc_room = max(cols - name_col - 6, 20)
        for name in sorted(profiles):
            active = name == current
            marker = _style_text("*", "1;32", use_ansi) if active else " "
            pad = " " * max(name_col - len(name), 0)
            shown_name = (_style_text(name, "1;36", use_ansi) if active else name) + pad
            description = getattr(profiles[name], "description", "") or ""
            summary = _one_line(description, desc_room)
            tail = _style_text(summary, "90", use_ansi) if summary else ""
            print(f" {marker} {shown_name} {tail}".rstrip())
        print(_style_text("  /model <profile> switches; it applies to the next message.", "90", use_ansi))
        print(_style_text("  /model worker|advanced <profile> [thinking level] sets a sub-agents' model.", "90", use_ansi))
        return False

    if wanted not in profiles:
        close = difflib.get_close_matches(wanted, sorted(profiles), n=1, cutoff=0.6)
        print(f"Unknown LLM profile: {wanted}"
              + (f"   Did you mean {close[0]}?" if close else ""))
        print("  /model lists them.")
        return False

    try:
        client, label = _build_profile(ctx, wanted)
    except Exception as e:
        # The old client is still good; a failed switch must not end the chat.
        logger.error("Could not switch LLM profile to %s: %s", wanted, e, exc_info=True)
        display._say(f"Could not switch to '{wanted}': {e}")
        print(f"Staying on {ctx.llm_label()}.")
        return False

    context._choose_llm(ctx, client, wanted, label)
    if ctx.last_context:
        ctx.last_context = (ctx.last_context[0], live_context_window(ctx.agent, ctx.llm_override) or None)
    context._note_the_llm(ctx)
    print(f"LLM: {ctx.llm_profile_info}   (from the next message on)")
    return True


def _agent_names(ctx: "_ChatContext") -> list[str]:
    """The agents this configuration defines, as the factory judges them: /agent offers no name it rejects."""
    from ...servers.agent.entry import agent_entry_names

    return agent_entry_names(getattr(ctx.agent, "system_config", None))


def _agent_for(ctx: "_ChatContext", name: str) -> Any:
    """The agent object for *name*, through the one factory (servers/agent/entry.py). Raises NotAnAgent."""
    from ...servers.agent.entry import entry_agent

    config: Any = getattr(ctx.agent, "system_config", None)
    registry: Any = getattr(ctx.agent, "registry", None)
    return entry_agent(name, config, registry, ctx.session_service)


def _switch_agent(ctx: "_ChatContext", payload: str, *, ansi: Optional[bool] = None) -> bool:
    """Show or change the agent this chat talks to; True if it changed.

    A switch always starts a new session, which is the caller's part: continued
    under another agent, this one would run with foreign tools and a foreign
    prompt, and the next save would write the new name over its record.
    """
    use_ansi = getattr(ctx, "_ansi", None) if ansi is None else ansi
    wanted = payload.strip()
    names = _agent_names(ctx)

    if not wanted:
        print(f"{_style_text('Agent:', '1', use_ansi)} {ctx.entry_name}")
        if not names:
            print(_style_text("  (this config defines no agents)", "90", use_ansi))
            return False
        servers = getattr(getattr(getattr(ctx.agent, "system_config", None), "plugins", None), "servers", None) or {}
        cols = shutil.get_terminal_size((96, 24)).columns
        name_col = min(max((len(n) for n in names), default=12) + 2, 32)
        desc_room = max(cols - name_col - 6, 20)
        for name in names:
            active = name == ctx.entry_name
            marker = _style_text("*", "1;32", use_ansi) if active else " "
            pad = " " * max(name_col - len(name), 0)
            shown_name = (_style_text(name, "1;36", use_ansi) if active else name) + pad
            srv = servers.get(name)
            acfg = getattr(srv, "agent_config", None) if srv is not None else None
            profile = getattr(acfg, "default_llm_profile", None) if acfg is not None else None
            desc = getattr(srv, "description", "") or "" if srv is not None else ""
            meta = f"[{profile}] {desc}".strip() if profile else desc
            summary = _one_line(meta, desc_room)
            tail = _style_text(summary, "90", use_ansi) if summary else ""
            print(f" {marker} {shown_name} {tail}".rstrip())
        print(_style_text("  /agent <name> switches; the chat starts a new session for it.", "90", use_ansi))
        return False

    if wanted == ctx.entry_name:
        print(f"Already on {ctx.entry_name}.")
        return False
    if wanted not in names:
        close = difflib.get_close_matches(wanted, names, n=1, cutoff=0.6)
        print(f"Unknown agent: {wanted}"
              + (f"   Did you mean {close[0]}?" if close else ""))
        print("  /agent lists them.")
        return False

    try:
        agent = _agent_for(ctx, wanted)
    except Exception as e:
        logger.error("Could not switch to agent %s: %s", wanted, e, exc_info=True)
        display._say(f"Could not switch to '{wanted}': {e}")
        print(f"Staying on {ctx.entry_name}.")
        return False

    ctx.agent = agent
    ctx.entry_name = wanted
    # A /model choice belongs to the agent it was made for, --llm on the
    # command line included: the new one answers on its own.
    if ctx.llm_override is not None:
        print(f"({ctx.llm_profile_info or ctx.llm_profile} no longer applies -- "
              f"{wanted} answers on its own profile; /model and /think switch it)")
    if ctx.llm_tiers:
        print("(the models chosen for the sub-agents no longer apply; /model worker, /model advanced set them)")
    # Not into the metadata: the session open here is still the old agent's.
    context._choose_llm(ctx, None, context._own_profile(ctx) or ctx.llm_profile, None, params={}, tiers={})
    try:
        ctx.plugin_commands = list(collect_plugin_commands(agent))
    except Exception as e:  # noqa: BLE001 - a broken schema must not end the chat
        logger.error("Could not collect the commands of %s: %s", wanted, e, exc_info=True)
        display._say(f"({wanted} has no plugin commands here: {e})")
        ctx.plugin_commands = []
    return True


async def _show_tools(ctx: "_ChatContext", renderer: ChatRenderer, payload: str) -> None:
    """List the tools the agent really has, grouped by server: from the filtered schema its model is given."""
    lister = getattr(ctx.agent, "_list_usable_tools_with_details", None)
    if lister is None:
        print("This agent cannot report its tools.")
        return
    try:
        tools = await lister({})
    except Exception as e:
        logger.error("Failed to list tools: %s", e, exc_info=True)
        display._say(f"Could not list tools: {e}")
        return
    if not tools:
        print("This agent has no tools (tools.allowed is empty = deny-all).")
        return

    needle = payload.strip().lower()
    if needle:
        tools = [t for t in tools
                 if needle in t.get("name", "").lower()
                 or needle in (t.get("description") or "").lower()]
        if not tools:
            print(f"No tool matches '{payload}'.")
            return

    groups = group_tools_by_server(tools, _server_names(ctx))

    total = sum(len(v) for _, v in groups)
    print(f"{total} tool(s) available to {ctx.entry_name}"
          + (f" matching '{payload}'" if needle else "") + ":")
    cols = renderer._width()
    for server, server_tools in groups:
        # Keeps ANSI "34" for server headings to stay compatible with existing CLI tests that strip \x1b[34m.
        renderer.println(f"{server}", color="34")
        name_col = min(max((len(str(t.get("name") or "?")) for t in server_tools), default=0), 38)
        desc_room = max(cols - name_col - 8, 24)
        for tool in server_tools:
            name = str(tool.get("name") or "?")
            first_line = " ".join((tool.get("description") or "").split())
            if first_line:
                pad = " " * max(name_col - len(name), 0)
                renderer.println(f"  {name}{pad}  -- {_one_line(first_line, desc_room)}", color="90")
            else:
                renderer.println(f"  {name}", color="90")
    renderer.commit()


def _server_names(ctx: "_ChatContext") -> list:
    registry = getattr(ctx.agent, "registry", None)
    try:
        return list(registry.list()) if registry is not None else []
    except Exception:
        logger.debug("Could not read registry server names", exc_info=True)
        return []


def _skill_registry(ctx: "_ChatContext", *, rescan: bool = False):
    """The registry, scanned with the roots the agent's CONFIG resolves to; ``rescan`` looks at the folders again."""
    from agent_system.skills.registry import configured_skill_registry

    return configured_skill_registry(getattr(ctx.agent, "system_config", None), rescan=rescan)


def _available_skills(ctx: "_ChatContext") -> list[str]:
    """Names that can be invoked as /name (runnable_skill_names). Never raises -- it runs per prompt."""
    try:
        names = [skill.name for skill in _skill_registry(ctx).list_skills()]
    except Exception as e:  # noqa: BLE001 - a broken skill dir must not kill the REPL
        logger.debug("Could not list skills: %s", e)
        return []
    return runnable_skill_names(names, getattr(ctx, "plugin_commands", ()))


def _skills_written_since(ctx: "_ChatContext") -> list[str]:
    """_available_skills after another look at the skill folders."""
    try:
        _skill_registry(ctx, rescan=True)
    except Exception as e:  # noqa: BLE001 - as _available_skills
        logger.debug("Could not look for skills: %s", e)
    return _available_skills(ctx)


def _expand_skill(ctx: "_ChatContext", name: str, arguments: str) -> Optional[str]:
    """The message a /skill invocation turns into, or None if it cannot be read."""
    from agent_system.skills import invoke

    try:
        skill = _skill_registry(ctx).get(name)
        if skill is None:
            print(f"Skill '{name}' is no longer available.")
            return None
        return invoke(skill, arguments)
    except (OSError, UnicodeDecodeError) as e:
        # A SKILL.md re-saved in another encoding mid-chat is still listed.
        display._say(f"Could not read skill '{name}': {e}")
        return None


def _show_skills(ctx: "_ChatContext", renderer: ChatRenderer) -> None:
    """What can be run, and which bundles this agent loads: the browser's /skills shows both as well."""
    runnable = _skills_written_since(ctx)
    if runnable:
        renderer.println("you can run (arguments are passed to the skill):", color="36")
        for name in runnable:
            renderer.println(f"  /{name}", color="90")

    agent_config = getattr(ctx.agent, "agent_config", None)
    skills = getattr(agent_config, "skills", None) if agent_config else None
    if not skills:
        print(f"{ctx.entry_name} loads no skills into its prompt.")
        renderer.commit()
        return
    always = list(getattr(skills, "always", None) or (
        skills.get("always") if isinstance(skills, dict) else []) or [])
    on_demand = list(getattr(skills, "on_demand", None) or (
        skills.get("on_demand") if isinstance(skills, dict) else []) or [])
    if always:
        renderer.println("always (in every prompt):", color="36")
        for name in always:
            renderer.println(f"  {name}", color="90")
    if on_demand:
        renderer.println("on demand (description only, body pulled when needed):", color="36")
        for name in on_demand:
            renderer.println(f"  {name}", color="90")
    if not always and not on_demand:
        print(f"{ctx.entry_name} loads no skills into its prompt.")
    renderer.commit()


#: What each part of the window is called on screen.
_CONTEXT_LABELS = {
    "tool_results": "tool results",
    "answers": "answers",
    "questions": "your messages",
    "system_prompt": "system prompt",
    "tools": "tool schemas",
    "other": "other messages",
}


def _context_bar(used: int, window: int, *, unicode_ok: bool) -> tuple[str, str]:
    """Visual fill gauge and ANSI colour code for a context window share."""
    ratio = min(max(used / window, 0.0), 1.0) if window else 0.0
    width = 16
    filled = round(ratio * width)
    bar = ("█" * filled + "░" * (width - filled)) if unicode_ok else ("#" * filled + "." * (width - filled))
    pct = round(used * 100 / window) if window else 0
    color = "31" if pct >= 85 else "33" if pct >= 65 else "32"
    return f"[{bar}]" if not unicode_ok else bar, color


async def _show_context(ctx: "_ChatContext", renderer: ChatRenderer) -> None:
    """What fills the context window of this session.

    Two blocks that are never mixed: what the provider counted on the last
    call, and what the conversation holds now, estimated per kind. A category
    worked out as "measured minus estimated" would look exact and carry the
    error of both.
    """
    messages = context._session_messages(ctx)
    prompt, tools = "", []
    notes = []
    try:
        prompt, tools = await ctx.agent.describe_context_inputs(ctx.session_id)
    except Exception as e:  # noqa: BLE001 - a missing line, not the end of the command
        logger.debug("Could not read the context inputs: %s", e)
        notes.append("  (the system prompt and the tool schemas could not be "
                     "read -- they are missing below)")

    last = measured_context(ctx.agent, ctx.session_id)
    # The window the next call runs against. The measured line brings its own:
    # /model changes the size, and a share against the other one is not true.
    window = live_context_window(ctx.agent, ctx.llm_override)
    breakdown = context_breakdown(messages, system_prompt=prompt, tools=tools)
    unicode_ok = renderer.sym is display._UNICODE_SYMBOLS

    # Through the renderer and committed at the end: a bare print is invisible
    # to the live region's arithmetic, and the next turn paints over it.
    renderer.println(
        f"Context of {ctx.session_id} ({ctx.entry_name} on {ctx.llm_label()}):",
        color="1;36")
    for note in notes:
        renderer.println(note, color="33")
    if last.get("prompt_tokens"):
        measured_window = last.get("window", 0)
        pct = round(last["prompt_tokens"] * 100 / measured_window) if measured_window else 0
        share = f"  ({pct}%)" if measured_window else ""
        bar_text, bar_color = (_context_bar(last["prompt_tokens"], measured_window, unicode_ok=unicode_ok)
                               if measured_window else ("", "90"))
        cached = (f", {last['cached']:,} of them cached"
                  if last.get("cached") else "")
        stale = "   [stale: the context was rewritten since]" if last.get("is_stale") else ""
        renderer.println(
            f"  last call     {last['prompt_tokens']:>8,}"
            + (f" of {measured_window:,}" if measured_window else "") + share
            + cached
            + (f"  {bar_text}" if bar_text else "") + stale,
            color="33" if last.get("is_stale") else bar_color)
    sep = "────" if unicode_ok else "----"
    renderer.println(f"  {sep} and what the conversation holds now, estimated {sep}",
                     color="90")
    _print_context_lines(renderer, breakdown, window, unicode_ok=unicode_ok)
    renderer.commit()


def _print_context_lines(renderer: ChatRenderer, breakdown: dict, window: int,
                         *, unicode_ok: bool = True) -> None:
    """The estimated split, biggest first, and what it adds up to."""
    parts = sorted(breakdown["parts"].items(), key=lambda kv: -kv[1]["tokens"])
    width = max((len(_CONTEXT_LABELS.get(name, name)) for name, _ in parts), default=0)
    for name, part in parts:
        if not part["tokens"]:
            continue
        counted = part["count"]
        unit = ("tool" if counted == 1 else "tools") if name == "tools" else (
            "message" if counted == 1 else "messages")
        detail = f"   {counted} {unit}" if name not in ("system_prompt",) else ""
        renderer.println(
            f"  {_CONTEXT_LABELS.get(name, name):<{width}}  {part['tokens']:>8,}{detail}",
            color="90")
    total = breakdown["total"]
    pct = round(total * 100 / window) if window else 0
    bar_text, bar_color = (_context_bar(total, window, unicode_ok=unicode_ok)
                           if window else ("", None))
    renderer.println(
        f"  {'together':<{width}}  {total:>8,}"
        + (f"   of {window:,}  ({pct}%)  {bar_text}" if window else ""),
        color=bar_color)


def _on_agent(repl: _Repl, payload: str) -> None:
    ctx = repl.ctx
    left = dict(vars(ctx))
    try:
        if _switch_agent(ctx, payload):
            print(f"Agent: {ctx.entry_name}   LLM: {ctx.llm_label()}")
            print(f"New session: {context._open_fresh_session(ctx, repl.editor)}")
    finally:
        # A Ctrl-C before the new session is open takes the switch back whole: left on the old session, the
        # new agent, which knows nothing of it, would write its next save over that conversation.
        if ctx.session_id == left["session_id"]:
            vars(ctx).update(left)


def _on_think(repl: _Repl, payload: str) -> None:
    if _set_thinking(repl.ctx, payload) and not repl.ctx.was_new_session:
        context._save_now(repl.loop, repl.ctx)


def _on_model(repl: _Repl, payload: str) -> None:
    if _switch_model(repl.ctx, payload) and not repl.ctx.was_new_session:
        # At once: the record is what `--session <id>` starts on, and after /exit no turn saves it.
        context._save_now(repl.loop, repl.ctx)


def _on_tools(repl: _Repl, payload: str) -> None:
    interruptible._run_interruptible(repl.loop, _show_tools(repl.ctx, repl.renderer, payload),
                                     "/tools")


def _on_skills(repl: _Repl, payload: str) -> None:
    _show_skills(repl.ctx, repl.renderer)


def _on_context(repl: _Repl, payload: str) -> None:
    interruptible._run_interruptible(repl.loop, _show_context(repl.ctx, repl.renderer),
                                     "/context")
