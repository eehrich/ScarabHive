"""An agent's ``fixed_vars`` filled into its configuration.

``agent_config.fixed_vars`` names what the configuration is written with -- the tool instances an agent works through,
a directory -- and every ``{{ name }}`` of them in that agent_config becomes the value when the server is resolved
(``get_tool_server_config``). An agent derived with ``type:`` inherits the text with its placeholders and sets only
the names; its own values are filled in, not the parent's. The resolver fills every layer of the chain with the
values the chain ends with BEFORE it merges them, so a child's ``!coder_okf/*`` meets the parent's
``{{ harness_okf }}/*`` already filled, and a key written out meets the one a placeholder makes.

Only the names ``fixed_vars`` holds are filled in: any other ``{{ ... }}`` stays for whoever renders it later -- a
hook's message template, a tool preload's parameters, rendered per run from the session's variables. ``system_prompt``
is left alone: the prompt renderer reads ``fixed_vars`` itself (over the session's variables, prompt_strategies).
"""
from __future__ import annotations

import re
from typing import Any, Mapping, Optional

from .merging import _deep_merge_dict

#: A variable name a template can write.
NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
#: A Jinja block, with the whitespace a '{{-' or '-}}' takes: '{{- name -}}' is filled in without it.
_BLOCK = re.compile(r"(\s*(?=\{\{-))?(\{\{(.*?)\}\}|\{%(.*?)%\})((?<=-\}\})\s*)?", re.S)
_BARE = re.compile(r"(-?)\s*(" + NAME.pattern + r")\s*(-?)")
#: What in an expression is no variable: a quoted string, an attribute, a filter's name.
_NOT_A_NAME = re.compile(r"'[^']*'|\"[^\"]*\"|[.|]\s*" + NAME.pattern)
#: Fields left as they are: the variables themselves, and the prompt the renderer fills.
_LEFT = ("fixed_vars", "template_vars", "system_prompt")


def fill_fixed_vars(agent_config: dict, values: Optional[Mapping[str, Any]] = None) -> dict:
    """*agent_config* (a dict, as the resolver merges it) with *values* -- its own ``fixed_vars`` when none are
    given -- filled in: a new dict; the same one where there are none. A key that becomes one written literally
    beside it merges under it: what an agent writes out stands over what a placeholder makes."""
    values = agent_config.get("fixed_vars") if values is None else values
    if not values:
        return agent_config

    def block(match: re.Match, value: str) -> str:
        before, whole, expression, statement, after = match.groups()
        bare = _BARE.fullmatch(expression) if expression is not None else None
        if bare and bare.group(2) in values:
            return str(values[bare.group(2)])   # what whitespace a '-' takes is all the match holds around it
        named = set(NAME.findall(_NOT_A_NAME.sub(" ", expression if statement is None else statement)))
        if named & set(values):
            # Nothing renders it later: a session never holds a fixed name, so it would stand as written.
            raise ValueError(f"fixed_vars: {value!r} -- {', '.join(sorted(named & set(values)))} is fixed and filled "
                             "in only as a bare '{{ name }}': no filter, attribute, operator or statement around it")
        return match.group(0)

    def text(value: str) -> str:
        return _BLOCK.sub(lambda match: block(match, value), value)

    def fill(node: Any) -> Any:
        if isinstance(node, str):
            return text(node)
        if isinstance(node, list):
            return [fill(item) for item in node]
        if isinstance(node, dict):
            out: dict = {}
            for key, value in node.items():
                filled = text(key) if isinstance(key, str) else key
                value = fill(value)
                if filled in out:   # a placeholder key and a literal one met: the literal one stands over it
                    made, literal = (out[filled], value) if filled == key else (value, out[filled])
                    value = _deep_merge_dict(made, literal) if isinstance(made, dict) and isinstance(literal, dict) \
                        else literal
                out[filled] = value
            return out
        return node

    return {key: value if key in _LEFT else fill(value) for key, value in agent_config.items()}


def fill_entry(entry: dict, values: Optional[Mapping[str, Any]]) -> dict:
    """A server entry (a dict) with its agent_config filled with *values*; the entry itself without any."""
    agent_config = entry.get("agent_config")
    if not values or not isinstance(agent_config, dict):
        return entry
    return {**entry, "agent_config": fill_fixed_vars(agent_config, values)}


def promote_shadowed(fixed: Optional[Mapping[str, Any]], agent_config: Any) -> Any:
    """*agent_config* (a layer over one whose ``fixed_vars`` are *fixed*) with every ``template_vars`` name *fixed*
    holds moved into its own ``fixed_vars``: a layer that sets such a name means its value -- an agent derived
    before its parent fixed the name wrote it there -- and a template variable would never reach the prompt or the
    configuration, the fixed one stands over it. Its own ``fixed_vars`` stand over what it moves."""
    if not fixed or not isinstance(agent_config, dict) or not isinstance(agent_config.get("template_vars"), dict):
        return agent_config
    own = agent_config["template_vars"]
    moved = {name: value for name, value in own.items() if name in fixed}
    if not moved:
        return agent_config
    return {**agent_config, "template_vars": {name: value for name, value in own.items() if name not in moved},
            "fixed_vars": {**moved, **(agent_config.get("fixed_vars") or {})}}
