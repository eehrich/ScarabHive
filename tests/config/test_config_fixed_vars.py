"""An agent's fixed_vars: filled into every layer of its configuration before inheritance merges them, rendered over a
session's variables, and refused by /vars -- so a derived agent sets only names, and its prompt never names what it
does not have."""
from __future__ import annotations

import pytest
from pydantic import ValidationError

from agent_system.chat_commands import parse_vars, refuse_fixed
from agent_system.config.fixed_vars import fill_fixed_vars
from agent_system.config.models import AgentConfig, AgentSystemConfig, PluginsConfig, ToolServerConfig
from agent_system.config.settings import get_tool_server_config
from agent_system.servers.agent.prompt_strategies import PromptContext, build_context_values


@pytest.fixture(autouse=True)
def clear_caches():
    import agent_system.config.inheritance as inheritance
    inheritance._plugins_cache = None
    yield
    inheritance._plugins_cache = None


def test_only_its_own_names_are_filled_in_values_and_keys():
    filled = fill_fixed_vars({
        "fixed_vars": {"fs": "my_fs", "bundle": "data/okf/my"},
        "template_vars": {"note": "{{ fs }} stays"},
        "system_prompt": "Use {{ fs }}.",
        "tools": {"allowed": ["+{{ fs }}/*", "+{{fs}}_extra/*", "todo/*"]},
        "hooks": {"overrides": {
            "{{ fs }}.changed_files_notice": {"enabled": True},
            "okf.okf_context_injection": {"hook_bundle": "{{ bundle }}"},
            # rendered later, per run, from the session's variables: not ours
            "agent_continuation.evaluate_completion": {"continue_message": "mode {{ run_mode }}"},
            "tool_preload.preload": {"rules": [{"tool": "{{ fs }}_grep_search", "params": {"query": "{keywords}"}}]},
        }},
    })

    assert filled["tools"]["allowed"] == ["+my_fs/*", "+my_fs_extra/*", "todo/*"]
    overrides = filled["hooks"]["overrides"]
    assert overrides["my_fs.changed_files_notice"] == {"enabled": True}
    assert overrides["okf.okf_context_injection"]["hook_bundle"] == "data/okf/my"
    assert overrides["agent_continuation.evaluate_completion"]["continue_message"] == "mode {{ run_mode }}"
    assert overrides["tool_preload.preload"]["rules"] == [{"tool": "my_fs_grep_search", "params": {"query": "{keywords}"}}]
    assert filled["system_prompt"] == "Use {{ fs }}."
    assert filled["template_vars"] == {"note": "{{ fs }} stays"}


def test_a_key_written_out_stands_over_the_one_a_placeholder_makes():
    for overrides in ({"{{ fs }}.notice": {"enabled": True, "depth": 1}, "my_fs.notice": {"enabled": False}},
                      {"my_fs.notice": {"enabled": False}, "{{ fs }}.notice": {"enabled": True, "depth": 1}}):
        filled = fill_fixed_vars({"fixed_vars": {"fs": "my_fs"}, "hooks": {"overrides": overrides}})

        assert filled["hooks"]["overrides"] == {"my_fs.notice": {"enabled": False, "depth": 1}}, overrides


def test_without_fixed_vars_nothing_is_touched():
    config = {"tools": {"allowed": ["+{{ fs }}/*"]}, "template_vars": {"fs": "x"}}

    assert fill_fixed_vars(config) is config


def test_a_derived_agent_sets_only_the_names_and_its_values_fill_the_parents_text():
    config = AgentSystemConfig(plugins=PluginsConfig(
        plugin_dirs=["src/plugins"],
        default_config=ToolServerConfig(type="basic_agent", enabled=False),
        servers={
            "harness": ToolServerConfig(type="basic_agent", enabled=True, agent_config=AgentConfig(
                llm_profile="normal",
                fixed_vars={"fs": "harness_fs", "bundle": "data/okf/harness"},
                tools={"allowed": ["{{ fs }}/*", "todo/*"]},
                hooks={"enabled": True, "overrides": {"okf.okf_context_injection": {"hook_bundle": "{{ bundle }}"}}},
            )),
            "derived": ToolServerConfig(type="harness", enabled=True, agent_config=AgentConfig(
                fixed_vars={"fs": "derived_fs"},
            )),
        }))

    parent = get_tool_server_config("harness", config).agent_config
    child = get_tool_server_config("derived", config).agent_config

    assert parent.tools.allowed == ["harness_fs/*", "todo/*"]
    assert child.tools.allowed == ["derived_fs/*", "todo/*"]
    assert child.fixed_vars == {"fs": "derived_fs", "bundle": "data/okf/harness"}
    assert child.hooks.overrides["okf.okf_context_injection"]["hook_bundle"] == "data/okf/harness"


@pytest.mark.parametrize("value", [["a", "b"], {"a": 1}, None])
def test_a_value_that_does_not_read_as_text_is_refused_at_load(value):
    with pytest.raises(ValidationError, match="fixed_vars.fs"):
        AgentConfig(fixed_vars={"fs": value})


def test_the_prompt_takes_a_fixed_value_over_the_sessions_and_a_template_var_from_the_session():
    agent_config = AgentConfig(fixed_vars={"fs": "my_fs"}, template_vars={"tone": "dry"})
    context = PromptContext(agent_name="a", agent_config=agent_config, system_config=AgentSystemConfig(),
                            available_tools=[], max_steps=1, current_step=0, agent_instance=None,
                            session_template_vars={"fs": "other_fs", "tone": "warm"})

    values = build_context_values(context)

    assert values["fs"] == "my_fs"
    assert values["tone"] == "warm"


def test_vars_refuses_a_fixed_name_and_lets_the_rest_through():
    fixed = {"harness_fs": "coder_fs"}

    refused = refuse_fixed(parse_vars("harness_fs=x lang=de"), fixed)
    unset = refuse_fixed(parse_vars("unset harness_fs"), fixed)
    free = refuse_fixed(parse_vars("lang=de"), fixed)

    assert refused.errors and "harness_fs is fixed" in refused.errors[0] and "coder_fs" in refused.errors[0]
    assert not unset.errors, "a session from before the name was fixed may hold it; dropping it changes nothing"
    assert not free.errors and dict(free.assign) == {"lang": "de"}
    assert not refuse_fixed(parse_vars("harness_fs=x"), None).errors


def _chain(**servers: dict) -> AgentSystemConfig:
    """A configuration of *servers* (name -> entry as a YAML writes it) over a plain default."""
    return AgentSystemConfig(plugins=PluginsConfig(
        plugin_dirs=["src/plugins"], default_config=ToolServerConfig(type="basic_agent", enabled=False),
        servers={name: ToolServerConfig.model_validate({"enabled": True, **entry}) for name, entry in servers.items()}))


HARNESS = {"type": "basic_agent", "agent_config": {
    "fixed_vars": {"fs": "harness_fs", "okf": "harness_okf"},
    "tools": {"allowed": ["{{ fs }}/*", "{{ okf }}/*", "todo/*"]},
    "hooks": {"enabled": True, "overrides": {"{{ okf }}.inject": {"enabled": True, "depth": 2}}},
}}


def test_a_child_removes_an_entry_its_parent_wrote_with_a_placeholder():
    """Inheritance applies a child's '!x' while it merges: against the parent's text unfilled, '!harness_okf/*' would
    meet '{{ okf }}/*', remove nothing, and the fill would bring the instance back. And a key the child writes out
    meets the one the parent's placeholder makes, wherever each was written."""
    config = _chain(harness=HARNESS, derived={"type": "harness", "agent_config": {
        "tools": {"allowed": ["!harness_okf/*"]},
        "hooks": {"overrides": {"harness_okf.inject": {"enabled": False}}},
    }})

    child = get_tool_server_config("derived", config).agent_config

    assert child.tools.allowed == ["harness_fs/*", "todo/*"]
    assert child.hooks.overrides["harness_okf.inject"] == {"enabled": False, "depth": 2}


def test_a_childs_template_var_for_a_name_its_parent_fixes_sets_the_fixed_value():
    """An agent derived before its parent fixed the name wrote it under template_vars; the fixed value would stand
    over it in the prompt, and the configuration would name the parent's instance. And a name the agent fixes is no
    template variable of it, whatever a parent made it: a session never holds it."""
    parent = {"type": "basic_agent", "agent_config": {**HARNESS["agent_config"], "template_vars": {"tone": "dry"}}}
    config = _chain(harness=parent, derived={"type": "harness", "agent_config": {
        "template_vars": {"okf": "my_okf", "lang": "de"},
    }}, fixer={"type": "derived", "agent_config": {"fixed_vars": {"tone": "warm"}}})

    child = get_tool_server_config("derived", config).agent_config
    grandchild = get_tool_server_config("fixer", config).agent_config

    assert child.fixed_vars == {"fs": "harness_fs", "okf": "my_okf"}
    assert child.template_vars == {"tone": "dry", "lang": "de"}
    assert child.tools.allowed == ["harness_fs/*", "my_okf/*", "todo/*"]
    assert "my_okf.inject" in child.hooks.overrides
    assert grandchild.template_vars == {"lang": "de"}


def test_an_overlay_is_a_layer_over_its_agent_that_heirs_inherit():
    """get_tool_server_config's overlays (an eval arm's change): right over the named agent's own entry, so an heir
    inherits it and its own keys stand over it, its fixed_vars fill the text of the whole chain, and 'key: null'
    removes what it inherits."""
    config = _chain(harness={**HARNESS, "agent_config": {**HARNESS["agent_config"], "max_steps": 7}},
                    derived={"type": "harness", "agent_config": {"fixed_vars": {"fs": "derived_fs"},
                                                                 "escalate_rounds": 5}})
    overlays = {"harness": [{"tools": {"allowed": ["!todo/*"]}, "escalate_rounds": 9, "max_steps": None}]}

    named = get_tool_server_config("harness", config, overlays=overlays).agent_config
    heir = get_tool_server_config("derived", config, overlays=overlays).agent_config
    swapped = get_tool_server_config("derived", config,
                                     overlays={"derived": [{"fixed_vars": {"okf": "arm_okf"}}]}).agent_config

    assert named.tools.allowed == ["harness_fs/*", "harness_okf/*"] and named.escalate_rounds == 9
    assert named.max_steps == AgentConfig().max_steps != 7
    assert heir.tools.allowed == ["derived_fs/*", "harness_okf/*"] and heir.escalate_rounds == 5
    assert swapped.tools.allowed == ["derived_fs/*", "arm_okf/*", "todo/*"]
    assert "arm_okf.inject" in swapped.hooks.overrides


def test_whitespace_control_fills_and_a_fixed_name_in_an_expression_is_refused():
    """'{{- fs -}}' is the same name and takes the whitespace around it, as Jinja would. A fixed name in anything but
    the bare form -- a filter, an attribute, an operator, a statement -- nothing would render later (a session never
    holds a fixed name), so it is said instead of left standing. A quoted string, an attribute or a filter that only
    reads like the name is not it."""
    fill = {"fixed_vars": {"fs": "my_fs", "ok": "my_okf"}, "a": "x {{- fs -}} y", "b": "x {{ fs }} y",
            "c": "{{ other|lower }}", "d": "{{ 'fs' }}", "e": "{{ item.fs }}", "f": "{% if other %}{{ fs }}{% endif %}",
            "g": "{{ fs -}} {{- ok }}", "h": "{{ fs }} {{- ok }}", "i": "x {{- other }} y"}
    assert fill_fixed_vars(fill) == {**fill, "a": "xmy_fsy", "b": "x my_fs y", "f": "{% if other %}my_fs{% endif %}",
                                     "g": "my_fsmy_okf", "h": "my_fsmy_okf"}
    for text in ("{{ fs|lower }}", "{{ fs.name }}", "{{fs[0]}}", "{{ fs ~ '_x' }}/*", "{{ 'p_' ~ fs }}/*",
                 "{% if fs %}x{% endif %}"):
        with pytest.raises(ValueError, match="only as a bare"):
            fill_fixed_vars({"fixed_vars": {"fs": "my_fs"}, "a": text})


def test_a_fill_error_in_a_parent_is_said_not_taken_for_a_cycle():
    """Resolving falls back to the entry alone only for a circular chain: an error in the parent's text -- a fixed
    name with a filter -- must not leave the child resolved without its parents, silently."""
    config = _chain(base={"type": "basic_agent", "enabled": False, "agent_config": {
        "fixed_vars": {"fs": "base_fs"}, "max_steps": 77, "tools": {"allowed": ["{{ fs|upper }}/*"]}}},
        child={"type": "base"})

    with pytest.raises(ValueError, match="only as a bare"):
        get_tool_server_config("child", config)


def test_a_cycle_still_falls_back_to_the_entry_and_keeps_its_overlay():
    config = _chain(x={"type": "y", "agent_config": {"max_steps": 5}}, y={"type": "x"})

    resolved = get_tool_server_config("x", config, overlays={"x": [{"max_steps": 99}]})

    assert resolved.agent_config.max_steps == 99


def test_an_overlay_acts_on_what_default_config_gives_too():
    """As an overlay over the resolved agent always did: '+x' adds to the list default_config gives, and an heir of
    the layered agent inherits that."""
    config = AgentSystemConfig(plugins=PluginsConfig(
        plugin_dirs=["src/plugins"],
        default_config=ToolServerConfig.model_validate({"type": "basic_agent", "enabled": False,
                                                        "agent_config": {"tools": {"allowed": ["skills/*"]}}}),
        servers={"agent": ToolServerConfig.model_validate(
                     {"type": "basic_agent", "enabled": True, "agent_config": {"tools": {"allowed": ["+foo/*"]}}}),
                 "heir": ToolServerConfig.model_validate({"type": "agent", "enabled": True})}))
    overlays = {"agent": [{"tools": {"allowed": ["+bar/*"]}}]}

    assert get_tool_server_config("agent", config).agent_config.tools.allowed == ["skills/*", "foo/*"]
    assert get_tool_server_config("agent", config, overlays=overlays).agent_config.tools.allowed == [
        "skills/*", "foo/*", "bar/*"]
    assert get_tool_server_config("heir", config, overlays=overlays).agent_config.tools.allowed == [
        "skills/*", "foo/*", "bar/*"]


def test_a_template_var_the_entry_itself_shadows_with_a_fixed_one_is_warned_of_once(caplog):
    """config/local.yaml setting template_vars.okf_bundle on an agent that fixes it changes nothing any more: said."""
    import agent_system.config.settings as settings
    settings._reported_shadowed.clear()
    config = _chain(agent={"type": "basic_agent", "agent_config": {
        "fixed_vars": {"bundle": "data/okf/a"}, "template_vars": {"bundle": "data/okf/mine", "tone": "dry"}}})

    with caplog.at_level("WARNING", logger=settings.logger.name):
        first = get_tool_server_config("agent", config).agent_config
        get_tool_server_config("agent", config)

    assert first.fixed_vars == {"bundle": "data/okf/a"} and first.template_vars == {"tone": "dry"}
    said = [r.getMessage() for r in caplog.records if "template_vars.bundle" in r.getMessage()]
    assert len(said) == 1 and "set fixed_vars.bundle instead" in said[0], said


@pytest.mark.parametrize("name", ["harness-fs", "1fs", "a b", ""])
def test_a_name_no_template_can_write_is_refused_at_load(name):
    with pytest.raises(ValidationError, match="no variable name"):
        AgentConfig(fixed_vars={name: "x"})
