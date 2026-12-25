"""The validator's SG007 questions answered from the resolved configuration, with the matchers
the runtime itself uses (docs/stategraph_design.md §5.8)."""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable, Optional


@functools.cache
def _control_tools() -> tuple[str, ...]:
    """stategraph's tools that save, run or control machines: all of schema.yaml but the read-only ones."""
    import re

    from plugins.stategraph.server import READ_ONLY_TOOLS

    text = (Path(__file__).resolve().parents[1] / "schema.yaml").read_text(encoding="utf-8")
    return tuple(tool for tool in re.findall(r'name: "\{\{ name \}\}_(\w+)"', text) if tool not in READ_ONLY_TOOLS)


def scope_pattern_problem(agent: str, pattern: str, config: Any) -> Optional[str]:
    """Why an agent activity's ``tools`` pattern can match no tool the agent may call, as far as its configuration
    shows (its tool names are known only once its servers run): a ``server/tool`` pattern whose server no allowlist
    entry reaches, or whose tool name lacks that server's prefix -- tool names carry it (``files/files_read``)."""
    import fnmatch

    if config is None or "/" not in pattern:
        return None
    server_part, _, tool_part = pattern.partition("/")
    tools = getattr(getattr(config, "agent_config", None), "tools", None)
    allowed = [str(entry) for entry in getattr(tools, "allowed", None) or []]
    servers = [entry.partition("/")[0] if "/" in entry else entry for entry in allowed]
    # without a slash an entry names tools too (tool_matches_patterns): a wildcard any server's, a name its own server's
    by_tool = any("/" not in entry and ("*" in entry or entry.startswith(f"{server_part}_")) for entry in allowed)
    if not by_tool and not any(fnmatch.fnmatchcase(server_part, entry) or fnmatch.fnmatchcase(entry, server_part)
                                  for entry in servers):
        return (f"tools: {pattern!r} matches no tool {agent} may call -- its allowlist reaches no server "
                f"{server_part!r} ({', '.join(allowed) or 'nothing allowed'})")
    if not any(ch in pattern for ch in "*?[") and not tool_part.startswith(f"{server_part}_"):
        return (f"tools: {pattern!r} matches no tool -- tool names carry their server's prefix "
                f"({server_part}/{server_part}_{tool_part})")
    return None


def make_config_check(system_config: Any, *, runner: str, own_instance: str,
                      is_agent: Optional[Callable[[str], Optional[bool]]] = None, default_runner: Optional[str] = None,
                      semaphores: Optional[Callable[[], dict[str, Any]]] = None, caller: Optional[str] = None):
    """SG007: can the configuration run what a machine names? Same matchers as the runtime.

    ``caller``: the agent that wrote a dynamic workflow (service.start_workflow). Its machine may then name only the
    agents that agent could start through a SAM of its own, and call only the tools it may call itself -- a
    workflow never reaches further than its author. Without it (every other machine) nothing changes.

    ``runner`` is the runner of a machine whose folder no runner claims (runners.py): a tool question that carries
    the run's root file (``extra["root"]``, as the validator asks it) is checked against the root's runner, one
    without it -- the run time's, whose backend knows its runner -- against ``runner``. ``default_runner``: the
    instance's, when ``runner`` is another: it is a runner too, and no agent to call.

    ``is_agent(name)`` answers from the running registry whether a server is an agent (None: it does not
    know); without it the configuration alone is checked, and a tool server named as an agent fails at run
    time instead. ``semaphores()``: the instance's semaphores as its runs read them (else its configuration's).
    """
    from agent_system.auth.agent_access import agent_allowed, manager_lists
    from agent_system.config.settings import _resolve_server_inheritance, get_tool_server_config
    from agent_system.servers.agent.components.server_resolution import resolve_longest_prefix
    from agent_system.servers.agent.tool_schema_builder import tool_matches_patterns
    from plugins.stategraph.runners import DEFAULT_RUNNER, runner_names, runner_of

    servers = getattr(getattr(system_config, "plugins", None), "servers", None) or {}
    runners = runner_names(system_config, runner) | ({default_runner} if default_runner else set())
    @functools.cache
    def final_type(name: str) -> str:
        try:
            return _resolve_server_inheritance(name, system_config)[0]
        except Exception:
            return str(getattr(servers.get(name), "type", "") or "")

    stategraphs = {own_instance} | {name for name in servers if final_type(name) == "stategraph"}

    sams = sorted(name for name in servers if final_type(name) == "sub_agent_manager")

    def may_start(sam: str, name: str, *, unread: bool) -> bool:
        """Whether the SAM's lists let it start agent ``name``; ``unread`` where they cannot be read -- it did not load
        with them, or runs on with its old ones after a reload that refused them."""
        try:
            return agent_allowed(name, *manager_lists(server(sam)))
        except ValueError:
            return unread

    def may_call(config: Any, tool: str, owner: str) -> bool:
        tools = getattr(getattr(config, "agent_config", None), "tools", None)
        allowed = list(getattr(tools, "allowed", None) or [])
        blocked = list(getattr(tools, "blocked", None) or [])
        return tool_matches_patterns(tool, owner, allowed) and not tool_matches_patterns(tool, owner, blocked)

    def own_reason(name: str) -> Optional[str]:
        """Why agent ``name`` itself would save, start or control machines; None when it would not."""
        if name in runners or any((getattr(server(sg), "runner_agent", None) or DEFAULT_RUNNER) == name
                                  for sg in stategraphs if server(sg) is not None):
            return f"{name!r} is a runner: it hosts runs' tool activities and is no agent to call"
        if final_type(name) == "stategraph_machine":
            return (f"{name!r} runs a machine as an agent: a machine may not start machines -- import that "
                    "machine and use it as a submachine (machine:)")
        config = server(name)
        tool = next((f"{instance}_{tool}" for instance in sorted(stategraphs) for tool in _control_tools()
                     if config is not None and may_call(config, f"{instance}_{tool}", instance)), None)
        return f"agent {name!r} may call {tool}: a machine may not save, run or control machines" if tool else None

    @functools.cache
    def reaching() -> dict[str, str]:
        """Every configured agent that reaches machines, and why: itself, or an agent it can start through a
        SAM it may call -- the whole graph at once, walked back from the ones that reach them themselves."""
        names = sorted(name for name in servers if server(name) is not None)
        why = {name: reason for name in names if (reason := own_reason(name))}
        starters: dict[str, list[tuple[str, str]]] = {}  # spawned -> [(the agent that can start it, through)]
        for sam in (s for s in sams if server(s) is not None):
            callers = [name for name in names if may_call(server(name), f"{sam}_manage_sub_agent", sam)]
            for spawned in (n for n in names if callers and may_start(sam, n, unread=True)):
                starters.setdefault(spawned, []).extend((caller, sam) for caller in callers if caller != spawned)
        queue = sorted(why)
        while queue:
            spawned = queue.pop(0)
            for caller, sam in starters.get(spawned, []):
                if caller not in why:
                    why[caller] = f"agent {caller!r} can start {spawned!r} through {sam} -- {why[spawned]}"
                    queue.append(caller)
        return why

    @functools.cache
    def server(name: str) -> Any:
        try:
            config = get_tool_server_config(name, system_config)
        except Exception:
            return None
        return config if config is not None and getattr(config, "enabled", False) else None

    def runner_refuses(tool: str, prefix: str, name: str) -> Optional[str]:
        """Why runner ``name`` may not call ``tool`` (None: it may): tool activities go through its allowlist."""
        host = server(name)
        if host is None:
            return f"runner agent {name!r} is not configured or not enabled"
        tools = getattr(getattr(host, "agent_config", None), "tools", None)
        allowed = list(getattr(tools, "allowed", None) or [])
        blocked = list(getattr(tools, "blocked", None) or [])
        if not tool_matches_patterns(tool, prefix, allowed) or tool_matches_patterns(tool, prefix, blocked):
            return f"{tool!r} is not in {name}'s tool allowlist"
        return None

    def caller_cannot_start(name: str) -> Optional[str]:
        """Why the workflow's author could not start agent ``name`` itself (None: it could, or no author)."""
        if caller is None:
            return None
        author = server(caller)
        if author is None:
            return f"the workflow's author {caller!r} is not configured or not enabled"
        for sam in sams:
            if (server(sam) is not None and may_call(author, f"{sam}_manage_sub_agent", sam)
                    and may_start(sam, name, unread=False)):
                return None
        return (f"agent {name!r}: {caller} could not start it through a sub-agent manager of its own, so its "
                "workflow may not either")

    def caller_cannot_call(tool: str, prefix: str) -> Optional[str]:
        """Why the workflow's author may not call ``tool`` itself (None: it may, or no author)."""
        if caller is None:
            return None
        author = server(caller)
        if author is None:
            return f"the workflow's author {caller!r} is not configured or not enabled"
        if may_call(author, tool, prefix):
            return None
        return f"tool {tool!r} is not in {caller}'s own tool allowlist, so its workflow may not call it"

    def check(what: str, name: str, extra: dict[str, Any]) -> Optional[str]:
        if what == "vars_from":
            return None if server(name) is not None else f"agent {name!r} is not configured or not enabled"
        if what == "agent":  # the backend runs the registered agent itself; the machine file names it
            config = server(name)
            if config is None:
                return f"agent {name!r} is not configured or not enabled"
            if is_agent is not None and is_agent(name) is False:
                return f"{name!r} is not an agent"
            return reaching().get(name) or caller_cannot_start(name)
        if what == "tool":
            owner, prefix = resolve_longest_prefix(lambda p: p if p in servers else None, name)
            if owner is None:
                return f"tool {name!r}: no configured server owns it (tool names carry the server prefix)"
            if prefix == own_instance or server(prefix) is not None and final_type(prefix) == "stategraph":
                return f"tool {name!r} belongs to stategraph itself: a machine may not save, run or control machines"
            if server(prefix) is not None and final_type(prefix) == "sub_agent_manager":
                return (f"tool {name!r} belongs to the SAM {prefix}: a machine starts agents with an agent activity, "
                        "which the run journals and cancels with itself")
            host, claimed_twice = runner_of(system_config, extra.get("root"), runner)
            if claimed_twice:
                return f"tool {name!r}: {claimed_twice}"
            refused = runner_refuses(name, prefix, host)
            if refused is None:
                return caller_cannot_call(name, prefix)
            return refused if server(host) is None else f"tool {refused} (the runner is the boundary)"
        if what == "offer":  # an agent: block's name: free -- or this machine's own offer, declared at the start
            held = servers.get(name)  # the offer is the machine's, whichever instance (sharing its folder) made it
            same = final_type(name) == "stategraph_machine" and str(getattr(held, "machine", None) or "") == extra.get(
                "machine")
            if held is None or same and getattr(held, "from_machine_file", False):
                return None
            if same:
                return (f"a config entry holds {name!r} for this machine: its settings run, not this block's -- "
                        "remove the entry or name the agent")
            return f"{name!r} is the name of another server ({final_type(name) or 'unknown type'}); name the agent"
        if what == "llm_profile":
            llm = getattr(system_config, "llm_system", None)
            profiles = getattr(llm, "profiles", None) or {}
            return None if name in profiles else (f"LLM profile {name!r} is not configured "
                                                  f"(known: {', '.join(sorted(profiles)) or 'none'})")
        if what == "profile":
            llm = getattr(system_config, "llm_system", None)
            profiles = getattr(llm, "decision_profiles", None) or {}
            if name not in profiles:
                return f"decision profile {name!r} is not configured (known: {', '.join(profiles) or 'none'})"
            return None
        if what == "tool_scope":  # a warning: an agent activity's literal tools pattern that can reach no tool
            return scope_pattern_problem(name, extra["pattern"], server(name))
        if what == "semaphore":  # the acquire and release kinds: the instance's semaphores setting (FEAT-2)
            known = semaphores() if semaphores is not None else semaphores_of(server(own_instance))
            if name not in known:
                return (f"semaphore {name!r} is not in {own_instance}'s semaphores setting (known: "
                        f"{', '.join(sorted(known)) or 'none'}): a run fails there with error 'config'")
            return None
        return None

    return check


def semaphores_of(config: Any) -> dict[str, int]:
    """An instance's ``semaphores`` setting -- ``{name: capacity}`` -- with the entries that are a whole number of
    at least 1; the others are left out (the server names them)."""
    raw = getattr(config, "semaphores", None)
    if not isinstance(raw, dict):
        return {}
    return {str(name): capacity for name, capacity in raw.items()
            if isinstance(capacity, int) and not isinstance(capacity, bool) and capacity >= 1}
