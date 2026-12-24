"""Guards for the coder harness configuration.

Everything here is a property of *this plugin* that no other test covers and
that a plausible edit would break silently:

* the reviewer and the explorer cannot write -- the point of the design
* both sandboxes see the same tree -- a reviewer that cannot read what the
  coder wrote reviews nothing, and says nothing about it
* every tool a prompt names actually exists and is visible to that agent
* ``semantic_search`` is reachable AND an index is configured to back it
* the knowledge bundle is reachable by the injection hook AND isolated from
  every other agent's bundle -- both failure modes are silent
* the prompts stay free of per-call template variables, so the cached system
  prompt prefix holds

Deliberately NOT re-tested here: that ``coder_sam.allowed_agents`` resolves and
that the LLM profiles exist. ``tests/config/test_config_no_silent_drift.py``
and ``tests/llm/test_llm_factory_integration.py`` already fail on those, and a
second assertion of the same thing is noise that hides the line that matters.

Scope note: the prompt/tool consistency check below would be worth running over
every agent in the repo, not just these four. It is scoped to this plugin
because widening it is a change to other people's prompts, not to this one.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agent_system.config.settings import get_tool_server_config, load_settings
from agent_system.servers.agent.tool_schema_builder import tool_matches_patterns

HARNESS_AGENTS = ["coder", "coder_explorer", "coder_reviewer", "coder_tester"]
TOOL_INSTANCES = ["coder_fs_ro", "coder_fs", "coder_shell", "coder_sam", "coder_okf"]

# Tool references in a prompt look like "<instance>_<tool>". Longest instance
# name first, so "coder_fs_ro_read_file" is not read as instance "coder_fs".
_TOOL_REF = re.compile(r"\b(coder_(?:fs_ro|fs|shell|sam|okf)_[a-z_]+)\b")


@pytest.fixture(scope="module")
def config():
    return load_settings()


def _agent_config(config, name):
    """The config the agent really runs with -- inheritance applied.

    NOT ``config.plugins.servers[name]``: that raw entry still carries the merge
    prefixes ("+coder_fs/*"), and every pattern here is matched against a tool
    name. "+coder_fs/*" matches nothing, so each check below silently read as
    "the agent may not use this tool" and the whole file failed on tools the
    agent has all along.
    """
    server = get_tool_server_config(name, config)
    assert server is not None, f"agent {name} is not configured"
    return server.agent_config


def _rendered_prompt(config, name, tools=()):
    """The system prompt as the agent gets it: its fixed_vars filled in, its has_tool() sections decided by *tools*.
    The template file names the harness instances only as `{{ harness_fs }}` and the like."""
    from agent_system.servers.agent.prompt_strategies import PromptContext, PromptRenderer

    ctx = PromptContext(agent_name=name, agent_config=_agent_config(config, name),
                        system_config=config, available_tools=list(tools), max_steps=300,
                        current_step=0, agent_instance=object())
    rendered, _ = PromptRenderer().render(ctx)
    return rendered


def _rendered_tool_names(config, instance_name):
    """The tools an instance actually exposes, straight from the plugin."""
    from plugins.file_ops.plugin import PLUGIN_FACTORY as FILE_OPS
    from plugins.okf.plugin import PLUGIN_FACTORY as OKF
    from plugins.terminal.plugin import PLUGIN_FACTORY as TERMINAL

    factories = {"file_ops": FILE_OPS, "terminal": TERMINAL, "okf": OKF}
    server_config = config.plugins.servers[instance_name]
    factory = factories[server_config.type]
    server = factory(
        name=instance_name, system_config=config, server_config=server_config
    )
    return {t["function"]["name"] for t in server.get_tools()}


class TestReadOnlyIsEnforced:
    """The reviewer must not be able to become a second author."""

    def test_the_read_only_instance_renders_no_write_tools(self, config):
        tools = _rendered_tool_names(config, "coder_fs_ro")
        writers = {"coder_fs_ro_manage", "coder_fs_ro_replace_string_in_file"}
        assert not (tools & writers), (
            "read_only file_ops still offers write tools -- the reviewer could "
            f"edit the change it is reviewing: {sorted(tools & writers)}"
        )
        # Counter-check: it must still be able to READ, or it is not a
        # reviewer, it is a disabled plugin.
        assert "coder_fs_ro_read_file" in tools

    def test_the_writable_instance_does_offer_them(self, config):
        """Counter-check for the test above: if write tools were missing
        everywhere, the assertion there would pass for the wrong reason."""
        tools = _rendered_tool_names(config, "coder_fs")
        assert "coder_fs_manage" in tools
        assert "coder_fs_replace_string_in_file" in tools

    def test_read_only_flag_is_actually_set(self, config):
        assert getattr(config.plugins.servers["coder_fs_ro"], "read_only") is True
        assert not getattr(config.plugins.servers["coder_fs"], "read_only", False)

    @pytest.mark.parametrize("agent", ["coder_explorer", "coder_reviewer"])
    def test_the_read_only_agents_have_no_writable_file_tools(self, config, agent):
        allowed = _agent_config(config, agent).tools.allowed
        # The instance is the part before the slash, minus any merge prefix.
        reached = {p.lstrip("+!").split("/")[0] for p in allowed}
        assert "coder_fs" not in reached, (
            f"{agent} reaches the writable file_ops instance: {sorted(reached)}"
        )


def test_both_sandboxes_cover_the_same_tree(config):
    """A reviewer that cannot reach what the coder just wrote does not report
    a gap -- it reviews whatever it can reach, which looks like a clean run."""
    rw = getattr(config.plugins.servers["coder_fs"], "allowed_directories")
    ro = getattr(config.plugins.servers["coder_fs_ro"], "allowed_directories")
    assert sorted(rw) == sorted(ro), (
        "coder_fs and coder_fs_ro must see the same directories; "
        f"read/write={sorted(rw)} read-only={sorted(ro)}"
    )


@pytest.mark.parametrize("instance", ["coder_fs", "coder_fs_ro"])
def test_the_search_excludes_keep_file_ops_defaults(config, instance):
    """A configured exclude list REPLACES file_ops' default one. Written
    without the minified-file entries, grep and the index walked
    static/vendor/*.min.js -- single lines of hundreds of kilobytes."""
    from plugins.file_ops.search_globs import _is_excluded
    from plugins.file_ops.textsearch import DEFAULT_EXCLUDES

    patterns = get_tool_server_config(instance, config).search["exclude_patterns"]
    assert not set(DEFAULT_EXCLUDES) - set(patterns)
    for rel in ("static/vendor/mermaid/mermaid.min.js", "static/app.min.css", "dist/app.js.map"):
        assert _is_excluded(rel, rel.rsplit("/", 1)[-1], patterns), rel


def test_an_agent_without_a_shell_is_not_told_to_run_tests(config):
    """The reviewer holds no shell, yet its always-skill told it to run tests:
    an order it can only answer with a call that cannot exist."""
    from agent_system.skills.registry import SkillRegistry

    agent_config = _agent_config(config, "coder_reviewer")
    assert not any(p.lstrip("+!").split("/")[0] == "coder_shell" for p in agent_config.tools.allowed)
    registry = SkillRegistry()
    registry.discover(list(config.skills.skill_dirs or []))
    texts = [Path(agent_config.system_template).read_text(encoding="utf-8")]
    texts += [(Path(registry.get(name).path) / "SKILL.md").read_text(encoding="utf-8")
              for name in agent_config.skills.always]
    assert not [t for t in texts if re.search(r"\brun (the )?tests\b", t, re.IGNORECASE)]


#: Hooks that append a turn whenever their content changes -- and it changes
#: MID-TURN. Enabling one adds a duplicate of the transcript to every later
#: call, and nothing about the run looks wrong. The todo list is not among
#: them on purpose: the coder runs it so the plan of a long run stays in view
#: after the calls that built it scrolled away (appended, never at the head --
#: the todo plugin's test_plugin_todo_duplicate_injection). Nor is the
#: sub-agent hook: with only_run_ends it appends only a background run that
#: ended unread, news the transcript does not hold (guarded below).
_PREFIX_CHURNING_HOOKS = [
    "sequential_thinking.inject_active_sessions",
]


@pytest.mark.parametrize("agent", HARNESS_AGENTS)
@pytest.mark.parametrize("hook", _PREFIX_CHURNING_HOOKS)
def test_no_hook_rewrites_the_cached_prefix_mid_turn(config, agent, hook):
    """Every one of these injects what the agent already has: its own tool
    calls, still in the transcript, with the tool in its allowlist to re-read
    on demand. The trade is paid tokens for a duplicate, so they stay off.

    The OKF injection is deliberately NOT in this list -- it keys on the last
    user message, so it is byte-identical across the calls within a turn."""
    hooks = getattr(_agent_config(config, agent), "hooks", None)
    override = (getattr(hooks, "overrides", None) or {}).get(hook)
    if override is None:
        return  # not configured, and every one of these defaults to off
    enabled = (
        override.get("enabled")
        if isinstance(override, dict)
        else getattr(override, "enabled", None)
    )
    assert enabled is not True, (
        f"{agent} enables {hook}, which appends a new block whenever a thought "
        "or a sub-agent changes, mid-turn -- so every later call in the turn "
        "pays for a duplicate of what the agent already has in its transcript"
    )


@pytest.mark.parametrize("agent", HARNESS_AGENTS)
def test_the_sub_agent_hook_runs_only_on_run_ends(config, agent):
    """The full sub-agent list appends whenever a sub-agent changes, mid-turn,
    like the hooks above; only_run_ends appends just an ending nobody read."""
    hooks = getattr(_agent_config(config, agent), "hooks", None)
    override = (getattr(hooks, "overrides", None) or {}).get("coder_sam.inject_sub_agent_context")
    if not isinstance(override, dict) or override.get("enabled") is not True:
        return
    assert override.get("only_run_ends") is True, (
        f"{agent} runs the sub-agent hook without only_run_ends, so every status "
        "change mid-turn appends a new copy of the list"
    )


class TestKnowledgeBundleIsIsolatedAndReachable:
    """Both failure modes here are silent: a bundle path outside the sandbox
    makes the injection hook return without doing anything, and a sandbox that
    is too wide lets this agent write into another agent's bundle."""

    def test_the_bundle_sandbox_is_not_the_shared_one(self, config):
        roots = getattr(config.plugins.servers["coder_okf"], "allowed_directories")
        shared = getattr(config.plugins.servers["okf"], "allowed_directories")
        assert sorted(roots) != sorted(shared), (
            "coder_okf is sandboxed as widely as the shared okf server, so the "
            "coder can write into every other agent's bundle -- the sysadmin's "
            f"infra runbooks included: {sorted(roots)}"
        )
        # The default bundle and the project bundles' folder side by side: a
        # bundle reads every folder below it, so one inside the other would
        # pour every project into the default injection.
        resolved = [Path(root).resolve() for root in roots]
        nested = [(a, b) for a in resolved for b in resolved if a != b and b in a.parents]
        assert len(roots) == 2 and not nested, (
            f"coder_okf should hold its bundle and the project bundles' folder, "
            f"neither inside the other, got {sorted(roots)}"
        )

    def test_the_shared_okf_server_cannot_reach_the_coders_folders(self, config):
        """The shared server's sandbox (data/okf) contains them: without the
        carve-out every agent holding okf/* writes what the coder is injected."""
        from plugins.okf.server import OkfServer

        shared = OkfServer("okf", config, config.plugins.servers["okf"])
        for root in getattr(config.plugins.servers["coder_okf"], "allowed_directories"):
            with pytest.raises(ValueError, match="outside the allowed OKF directories"):
                shared._resolve_bundle(f"{root}/any")

    def test_the_injected_bundle_resolves_inside_that_sandbox(self, config):
        """The hook logs at debug and returns quietly when the bundle is
        outside its sandbox, so a typo here looks exactly like 'nothing
        learned yet'."""
        override = _agent_config(config, "coder").hooks.overrides[
            "coder_okf.okf_context_injection"
        ]
        hook_bundle = (
            override.get("hook_bundle")
            if isinstance(override, dict)
            else getattr(override, "hook_bundle", None)
        )
        assert hook_bundle, "coder_okf.okf_context_injection has no hook_bundle"

        root = Path(
            getattr(config.plugins.servers["coder_okf"], "allowed_directories")[0]
        ).resolve()
        target = Path(hook_bundle).resolve()
        assert target == root or root in target.parents, (
            f"hook_bundle {hook_bundle!r} is outside coder_okf's sandbox "
            f"({root}); the injection hook would silently inject nothing"
        )

    def test_the_prompt_tells_the_agent_which_bundle_to_pass(self, config):
        """Every okf tool call needs an explicit `bundle`; there is no default,
        so a prompt that never names it buys an error on the first call -- and
        it must be the bundle the injection hook reads, or the agent writes
        where nothing is ever injected from."""
        hook_bundle = _agent_config(config, "coder").hooks.overrides[
            "coder_okf.okf_context_injection"]["hook_bundle"]
        prompt = _rendered_prompt(config, "coder", tools=_rendered_tool_names(config, "coder_okf"))
        assert f"`{hook_bundle}` — **pass as `bundle` to every `coder_okf` call.**" in prompt, (
            f"the rendered coder prompt does not name {hook_bundle!r} as the bundle to pass")


class TestPromptsMatchTheToolset:
    """A prompt that names a tool the agent does not have spends a turn on a
    call that cannot succeed, every single run."""

    @pytest.mark.parametrize("agent", HARNESS_AGENTS)
    def test_every_tool_named_in_the_prompt_exists_and_is_visible(self, config, agent):
        agent_config = _agent_config(config, agent)
        prompt = _rendered_prompt(config, agent)

        problems = []
        for ref in sorted(set(_TOOL_REF.findall(prompt))):
            instance = next(
                (i for i in TOOL_INSTANCES if ref.startswith(f"{i}_")), None
            )
            if instance is None:
                problems.append(f"{ref}: no such tool instance")
                continue
            if config.plugins.servers[instance].type in ("file_ops", "terminal", "okf"):
                if ref not in _rendered_tool_names(config, instance):
                    problems.append(f"{ref}: {instance} exposes no such tool")
                    continue
            visible = tool_matches_patterns(
                ref, instance, agent_config.tools.allowed
            ) and not tool_matches_patterns(
                ref, instance, agent_config.tools.blocked or []
            )
            if not visible:
                problems.append(f"{ref}: not in {agent}'s allowlist")

        assert not problems, f"{agent} prompt names unusable tools: {problems}"

    @pytest.mark.parametrize("agent", HARNESS_AGENTS)
    def test_the_prompt_names_at_least_one_tool(self, config, agent):
        """Counter-check: the test above passes trivially on a prompt that
        mentions no tools at all, which is how it would go quiet if the regex
        ever stopped matching."""
        prompt = _rendered_prompt(config, agent)
        assert _TOOL_REF.findall(prompt), (
            f"{agent}: no tool reference found in the prompt -- either the "
            "prompt stopped naming its tools or _TOOL_REF no longer matches"
        )


class TestSemanticSearchIsReachableAndBacked:
    """A search tool without an index answers SemanticSearchDisabled every
    time, which costs the agent a turn and teaches it the tool is broken.

    Both halves therefore belong in one test: the tool must be visible AND the
    instance behind it must be configured to have an index. Until 18.09.2026
    this file asserted the opposite -- the tool was blocked in all four agents
    because the index was off.
    """

    @pytest.mark.parametrize(
        "agent,instance",
        [
            ("coder", "coder_fs"),
            ("coder_explorer", "coder_fs_ro"),
            ("coder_reviewer", "coder_fs_ro"),
            ("coder_tester", "coder_fs_ro"),
        ],
    )
    def test_semantic_search_is_offered_and_grep_survives(
        self, config, agent, instance
    ):
        tools = _agent_config(config, agent).tools

        def visible(tool_name):
            return tool_matches_patterns(
                tool_name, instance, tools.allowed
            ) and not tool_matches_patterns(tool_name, instance, tools.blocked or [])

        assert visible(f"{instance}_semantic_search"), (
            f"{agent}: semantic_search is not reachable. A block pattern reads "
            "'<instance>/<instance>_semantic_search' -- the tool name already "
            "carries the instance prefix, so the intuitive "
            "'<instance>/semantic_search' matches nothing, silently."
        )
        assert visible(f"{instance}_grep_search")
        assert visible(f"{instance}_read_file")

    #: The tester runs checks, it does not search -- a line about searching in
    #: its prompt would be noise, and noise in a cached prefix is paid for on
    #: every call.
    @pytest.mark.parametrize("agent", ["coder", "coder_explorer", "coder_reviewer"])
    def test_the_prompt_tells_the_agent_that_the_tool_exists(self, config, agent):
        """A tool nobody is told about is a tool nobody uses.

        Measured on 18.09.2026: after the index was rebuilt, not one prompt in
        the repository named semantic_search, and the explorer's prompt laid
        out a search ladder (grep, search_files, list_directory, read_file)
        that did not contain it. The index is built by the first call, so an
        unmentioned tool also means an index that never exists.
        """
        prompt = _rendered_prompt(config, agent)
        assert "semantic_search" in prompt, (
            f"{agent}: its prompt never mentions semantic_search, so the agent "
            "has no reason to call it -- and nothing builds the index")

    def test_the_two_sandboxes_share_one_index_and_one_builder(self, config):
        """Same tree, same collection -- and exactly one instance building it.

        Two builders over the same tree is the same seven minutes twice, and
        because a full rebuild clears the collection first, the two would also
        take turns emptying each other's index.

        The builder is coder_fs because tool servers are built on first use:
        coder_fs_ro only exists once a reviewer or explorer is spawned, so an
        index owned by it is one the main agent may never get.
        """
        rw = get_tool_server_config("coder_fs", config).search
        ro = get_tool_server_config("coder_fs_ro", config).search

        assert rw["enable_semantic_search"] and ro["enable_semantic_search"]
        assert rw["collection_name"] == ro["collection_name"], \
            "the twins must read the same collection, or one of them searches an empty index"
        assert rw.get("index_on_startup", True),             "coder_fs has enable_indexing but index_on_startup off -- then nothing builds"
        builders = [name for name, cfg in (("coder_fs", rw), ("coder_fs_ro", ro))
                    if cfg.get("enable_indexing", True)]
        assert builders == ["coder_fs"], \
            f"exactly the always-present instance builds the index, not {builders}"


@pytest.mark.parametrize("agent", HARNESS_AGENTS)
def test_prompts_carry_no_per_call_template_variables(config, agent):
    """The system prompt is the cached prefix. A variable that changes every
    call (a step counter, a clock) invalidates the cache for everything after
    it, on every turn."""
    prompt = Path(
        _agent_config(config, agent).system_template
    ).read_text(encoding="utf-8")
    volatile = [
        var
        for var in ("current_step", "current_time", "current_datetime")
        if var in prompt
    ]
    assert not volatile, (
        f"{agent} prompt renders per-call variables {volatile}; put anything "
        "that changes per turn into an injection hook, not the template"
    )


# ── Claude Code, where it is installed ─────────────────────────────────────

def _rendered_coder_prompt(config, tools):
    return _rendered_prompt(config, "coder", tools)


def test_the_claude_code_section_is_there_exactly_when_the_tool_is(config):
    """Rendered for a coder that has coding_cli's tools, and not a word of it
    for one without Claude Code -- a section naming a tool the agent lacks
    spends a turn on a call that cannot succeed."""
    with_tool = _rendered_coder_prompt(config, ["coding_cli", "coding_cli_run_task", "coding_cli_get_run"])
    without = _rendered_coder_prompt(config, ["coder_fs", "coder_fs_read_file"])

    assert "## Claude Code" in with_tool and "coding_cli_get_run" in with_tool
    assert "Antigravity" not in with_tool and "agy_cli" not in with_tool
    assert "Claude Code" not in without and "coding_cli" not in without
    assert "Antigravity" not in without and "agy_cli" not in without


def test_the_antigravity_section_is_there_exactly_when_the_tool_is(config):
    """Same guard for Antigravity (agy_cli): rendered only when agy_cli_run_task
    is available, and mentions Claude Code as an equal peer only when both are."""
    only_agy = _rendered_coder_prompt(config, ["agy_cli", "agy_cli_run_task", "agy_cli_get_run"])
    both = _rendered_coder_prompt(
        config,
        ["coding_cli", "coding_cli_run_task", "coding_cli_get_run",
         "agy_cli", "agy_cli_run_task", "agy_cli_get_run"],
    )

    assert "## Antigravity (Gemini 4 Neon)" in only_agy and "agy_cli_get_run" in only_agy
    assert "gemini-4-neon-high" in only_agy
    assert "Claude Code" not in only_agy and "coding_cli" not in only_agy

    assert "## Claude Code" in both and "## Antigravity (Gemini 4 Neon)" in both
    assert "Equal peer alongside Claude Code" in both
    assert "Claude Code or Antigravity" in both


def test_the_coder_is_sent_back_when_its_answer_is_cut_off(config):
    """Measured: three calls in a row lost the tool call writing a whole file
    at the output cap, and the announcement before it ended the run."""
    assert _agent_config(config, "coder").output_cap_notes == 2


def test_the_coder_may_call_claude_code(config):
    allowed = _agent_config(config, "coder").tools.allowed
    for tool in ("coding_cli_run_task", "coding_cli_get_run", "coding_cli_cancel_run"):
        assert tool_matches_patterns(tool, "coding_cli", allowed), tool
    assert config.plugins.servers["coding_cli"].enabled


def test_the_coder_may_call_antigravity_deferred(config):
    for agent_name in ("coder", "coder_ultra"):
        tools = _agent_config(config, agent_name).tools
        for tool in ("agy_cli_run_task", "agy_cli_get_run", "agy_cli_cancel_run"):
            assert tool_matches_patterns(tool, "agy_cli", tools.allowed), (agent_name, tool)
        assert "agy_cli/*" in (tools.deferred or []), agent_name
    assert config.plugins.servers["agy_cli"].enabled


@pytest.mark.parametrize("agent_name", ["coder", "coder_ultra", "coder_tester"])
def test_the_coders_keep_the_claude_cache_an_hour(config, agent_name):
    """A build, a test run or a script outlasts Anthropic's default 5 min: the next call wrote the whole
    prefix again. "long" (1 h on Claude) costs 2x instead of 1.25x on the new tokens of a call only."""
    params = _agent_config(config, agent_name).llm_params or {}
    assert params.get("*", {}).get("prompt_cache_ttl") == "long", agent_name


def test_a_round_of_a_swarm_is_bounded_and_does_not_archive_its_own_workers(config):
    """At the limit of a type the instance archives its oldest, even one at work: with no more room per type than
    runs at once, every round that queues would close instances it may still want to continue."""
    from plugins.sub_agent_manager.server import SubAgentManagerServer

    sam = SubAgentManagerServer("coder_sam", config, get_tool_server_config("coder_sam", config))
    assert 0 < sam.max_concurrent_runs < sam.max_sub_agents_per_type <= sam.max_sub_agents


def test_the_coder_and_its_sub_agents_share_one_set_of_models(config):
    """Each named its own chains. The explorer's and the tester's normal one was the worker model: asked for
    model_tier="normal", they were workers all the same."""
    chains = {agent: (c.llm_profile, c.llm_profile_advanced, c.llm_profile_worker, c.llm_params)
              for agent in HARNESS_AGENTS for c in [_agent_config(config, agent)]}
    assert all(chain == chains["coder"] for chain in chains.values()), chains
    assert len({chain[0] for chain in chains["coder"][:3]}) == 3, chains["coder"]  # a tier each, none standing in


@pytest.mark.parametrize("agent, tier, follows", [
    ("coder", None, True), ("coder_explorer", "worker", True), ("coder_tester", "worker", True),
    ("coder_reviewer", None, True)])
def test_the_searching_and_testing_start_cheap_and_all_follow_the_chat(config, agent, tier, follows):
    """With one set of chains the default tier is all that keeps the explorer and the tester off the dear model."""
    agent_config = _agent_config(config, agent)
    assert (agent_config.model_tier, agent_config.inherit_parent_llm) == (tier, follows)


def test_the_coder_is_told_of_the_fork_its_manager_starts_and_ultra_is_not(config):
    """coder_ultra inherits the prompt, but has its workflows write, one builder at a time."""
    fork = _agent_config(config, "coder").fixed_vars["harness_fork"]
    assert fork in get_tool_server_config("coder_sam", config).allowed_agents
    told = f'agent_type="{fork}"'
    assert told in _rendered_prompt(config, "coder")
    assert told not in _rendered_prompt(config, "coder_ultra", tools=["stategraph_run_workflow"])


def test_the_shared_models_are_no_agent(config):
    assert not config.plugins.servers["coder_models"].enabled


def test_the_shared_window_is_no_larger_than_a_model_of_the_chains_has(config):
    """The window an agent sets counts for its own chains as it stands: past the model's the call is refused
    before the history is compacted."""
    from agent_system.llm.factory import agent_params_for_profile

    agent_config, system = _agent_config(config, "coder"), config.llm_system
    for profile in agent_config.available_llm_profiles:
        has = system.models[system.profiles[profile].model_ref].context_window
        claimed = agent_params_for_profile(agent_config, profile)["context_window"]
        assert has and claimed <= has, (profile, claimed, has)


@pytest.mark.parametrize("agent", ["coder_explorer", "coder_reviewer", "coder_tester"])
def test_a_model_picked_in_the_chat_goes_over_the_configured_one(config, agent):
    """Each was on a model of its own whatever the chat ran on."""
    from agent_system.llm.model_tiers import MODEL_TIERS, tier_profiles

    agent_config = _agent_config(config, agent)
    picked = {tier: {"profile": f"picked-{tier}"} for tier in MODEL_TIERS}
    for tier in MODEL_TIERS:
        assert tier_profiles(agent_config, tier, picked)[0][0] == f"picked-{tier}"


def test_only_the_user_starts_the_swarm_skill(config):
    from agent_system.chat_commands import runnable_skill_names
    from agent_system.skills import configured_skill_registry

    registry = configured_skill_registry(config)
    skill = registry.get("swarm")
    assert skill is not None and skill.user_only
    # what the web chat and the CLI offer and run as /name
    assert "swarm" in runnable_skill_names(s.name for s in registry.list_skills())
    for agent in HARNESS_AGENTS:
        skills = _agent_config(config, agent).skills
        assert "swarm" not in (skills.always + skills.on_demand if skills else [])


@pytest.mark.parametrize("agent_name", ["coder", "coder_ultra"])
def test_a_coder_script_reaches_every_tool_of_its_agent(config, agent_name):
    """One script chains the coder's calls. A narrowing list on the instance left out tools the agent has (a
    script was refused todo); only the agent's allowlist fences it. A call outliving per_call_timeout fails in
    the script, and its clock starts before the shell's: it waits longer than the shell lets a command run, or
    the shell's own timeout answer is cut off. Sent with every call, not deferred: a tool behind tool_search
    was not reached for."""
    tools = _agent_config(config, agent_name).tools
    assert tool_matches_patterns("coder_pipe_run_script", "coder_pipe", tools.allowed), agent_name
    assert "coder_pipe/*" not in (tools.deferred or []), agent_name
    pipe = get_tool_server_config("coder_pipe", config)
    assert pipe.enabled and pipe.type == "tool_script"
    assert not pipe.config.get("allowed_tools") and not pipe.config.get("blocked_tools"), pipe.config
    shell = get_tool_server_config("coder_shell", config)
    assert pipe.config["per_call_timeout"] > shell.limits["max_timeout_seconds"]
    assert pipe.config["timeout"] >= pipe.config["per_call_timeout"]


@pytest.mark.parametrize("agent_name", ["coder", "coder_ultra"])
def test_coder_has_web_search_scrape_and_download_tools(config, agent_name):
    """The coder (and coder_ultra) can search the web, read pages, and download files into the workspace."""
    tools = _agent_config(config, agent_name).tools
    for instance, sample_tool in (
        ("tavily_search", "tavily_search_search"),
        ("duckduckgo_search", "duckduckgo_search_search"),
        ("web_scraper", "web_scraper_scrape"),
        ("web_scraper", "web_scraper_download"),
    ):
        assert tool_matches_patterns(sample_tool, instance, tools.allowed), (agent_name, sample_tool)
        assert f"{instance}/*" in (tools.deferred or []), (agent_name, instance)


def test_one_relative_path_names_one_file_in_the_shell_and_the_file_tools(config):
    """The shell started in data/workspace while coder_fs resolved from the
    repository root: every path the file tools gave the model was one level
    too deep in the shell (12 times in 7 of 9 real coder sessions)."""
    from plugins.file_ops.plugin import PLUGIN_FACTORY as FILE_OPS
    from plugins.terminal.plugin import PLUGIN_FACTORY as TERMINAL

    shell = TERMINAL(name="coder_shell", system_config=config,
                     server_config=config.plugins.servers["coder_shell"])
    files = FILE_OPS(name="coder_fs", system_config=config,
                     server_config=config.plugins.servers["coder_fs"])
    relative = "data/workspace/some_project/app.py"

    assert Path(shell.executor.initial_cwd) / relative == files.validator.validate_path(relative)


def test_the_coders_shell_can_commit_where_it_is_confined(config, monkeypatch):
    """Confined, a shell does not write the workspace's .git unless its config says so -- and the coder commits
    when the user asks, and gives a second writer a worktree."""
    from agent_system.utils import sandbox_bwrap
    from agent_system.utils import process_sandbox
    from plugins.terminal.plugin import PLUGIN_FACTORY as TERMINAL
    from plugins.terminal import server

    monkeypatch.setattr(server, "configured_default", lambda path=None: "auto")
    monkeypatch.setattr(process_sandbox, "_select_backend", lambda: sandbox_bwrap._Bubblewrap("/usr/bin/bwrap"))
    monkeypatch.setattr(process_sandbox, "_host", lambda: "linux")
    monkeypatch.setattr("agent_system.utils.sandbox_bwrap._is_out_of_the_question", lambda: False)
    shell = TERMINAL(name="coder_shell", system_config=config,
                     server_config=get_tool_server_config("coder_shell", config))
    assert (shell.sandbox.mode, shell.sandbox.git_writable) == ("workspace-write", True)


def test_started_in_another_project_both_tools_work_there(config, tmp_path, monkeypatch):
    """Started outside the checkout, coder_fs allowed the person's directory
    while the shell -- and every relative path the file tools took -- stayed in
    the repository: "README.md" was refused, the project reachable only by an
    absolute path the model had to guess."""
    from agent_system import paths
    from plugins.file_ops.plugin import PLUGIN_FACTORY as FILE_OPS
    from plugins.terminal.plugin import PLUGIN_FACTORY as TERMINAL

    project = (tmp_path / "project").resolve()
    project.mkdir()
    monkeypatch.setattr(paths, "_launch_dir", project)
    assert Path.cwd() != project, "fixture: launched where the process runs"

    shell = TERMINAL(name="coder_shell", system_config=config,
                     server_config=config.plugins.servers["coder_shell"])
    files = FILE_OPS(name="coder_fs", system_config=config,
                     server_config=config.plugins.servers["coder_fs"])

    assert Path(shell.executor.initial_cwd) == project
    assert files.validator.validate_path("README.md") == project / "README.md"


# ── The project's AGENTS.md ────────────────────────────────────────────────

@pytest.mark.parametrize("agent", HARNESS_AGENTS)
def test_every_harness_agent_reads_the_projects_agents_md(config, agent):
    """Both ways this fails are silent: an override key that is not the
    registered full name does nothing (startup only logs it), and a root
    outside what the agent's file tools reach makes the hook read nothing.
    Dropping "." from coder_fs -- which its own comment offers -- is the
    second one. And the withdraw hook must run too, or compaction handles the
    note as an old message."""
    from plugins.file_ops.plugin import PLUGIN_FACTORY as FILE_OPS
    from plugins.project_instructions.hooks import choose_root
    from plugins.project_instructions.plugin import PLUGIN_FACTORY as PROJECT_INSTRUCTIONS

    instance = config.plugins.servers["project_instructions"]
    assert instance.enabled and instance.type == "project_instructions"
    overrides = _agent_config(config, agent).hooks.overrides
    # Every hook of the plugin runs for the agent: the one that is off by
    # default is switched on, the one that is on (withdrawing the note before
    # compaction) is not switched off.
    for hook in PROJECT_INSTRUCTIONS(server_config=instance).get_hooks():
        found = overrides.get(f"project_instructions.{hook['name']}") or {}
        assert found.get("enabled", hook["enabled"]) is True, f"{agent}: {hook['name']} does not run"
    override = overrides["project_instructions.inject_project_instructions"]

    allowed = _agent_config(config, agent).tools.allowed
    roots = [root
             for name in ("coder_fs", "coder_fs_ro")
             if tool_matches_patterns(f"{name}_read_file", name, allowed)
             for root in FILE_OPS(name=name, system_config=config,
                                  server_config=config.plugins.servers[name]).file_access_roots()]
    assert roots, f"fixture: {agent} has no file tools"
    root, problem = choose_root(roots, override.get("root") or "")
    assert root is not None, problem


# ── The workspace searched before the first LLM call ───────────────────────

def test_the_coders_preload_rules_reach_its_search_tools(config):
    """Every failure here is silent: an unregistered tool_preload instance
    leaves the override without effect, and a tool the dispatcher refuses is
    only a warning in the log -- the turn just starts unsearched."""
    from plugins.tool_preload.hooks import KEYWORDS_PLACEHOLDER, MESSAGE_PLACEHOLDER

    instance = config.plugins.servers["tool_preload"]
    assert instance.enabled and instance.type == "tool_preload"
    override = _agent_config(config, "coder").hooks.overrides["tool_preload.preload"]
    assert override.get("enabled") is True

    rendered = _rendered_tool_names(config, "coder_fs")
    allowed = _agent_config(config, "coder").tools.allowed
    used = set()
    for rule in override["rules"]:
        re.compile(rule["match"])
        assert rule["tool"] in rendered, f"coder_fs offers no {rule['tool']}"
        assert tool_matches_patterns(rule["tool"], "coder_fs", allowed), (
            f"the coder may not call {rule['tool']}")
        used.update(re.findall(r"\{(\w+)\}", str(rule["params"])))
    assert {KEYWORDS_PLACEHOLDER, MESSAGE_PLACEHOLDER} <= used


@pytest.mark.parametrize("agent_name", ["coder", "coder_ultra"])
def test_a_skill_typed_with_a_task_is_searched_for_the_task(config, agent_name):
    """``/swarm <task>`` reaches the model as the skill's text with the task behind it. The skill alone is longer
    than what the rules see, and its backticks fill every keyword: the turn was searched for the skill's words."""
    from agent_system.skills import configured_skill_registry
    from agent_system.skills.invocation import invoke
    from plugins.tool_preload.hooks import _rule_text, extract_keywords

    override = _agent_config(config, agent_name).hooks.overrides["tool_preload.preload"]
    task = "find every caller of build_client() in src/agent_system"
    message = invoke(configured_skill_registry(config).get("swarm"), task)
    assert message.endswith(task) and "worker" in extract_keywords(message), "fixture: no skill text before the task"
    assert _rule_text(message, override) == task
    assert _rule_text(task, override) == task


def _preloading_agents(config):
    """Every configured agent whose effective config runs tool_preload rules --
    the coder's own and every instance that inherits them."""
    for name in config.plugins.servers:
        server = get_tool_server_config(name, config)
        agent_config = getattr(server, "agent_config", None)
        hooks = getattr(agent_config, "hooks", None)
        override = (getattr(hooks, "overrides", None) or {}).get("tool_preload.preload")
        if isinstance(override, dict) and override.get("enabled") and override.get("rules"):
            yield name, agent_config, override["rules"]


def test_every_agent_with_preload_rules_may_call_their_tools(config):
    """A type: coder instance inherits the coder's rules but not its tools:
    with another allowlist the dispatcher refuses coder_fs_* -- a warning on
    every turn, and the turn starts unsearched."""
    from plugins.file_ops.plugin import PLUGIN_FACTORY as FILE_OPS

    agents = list(_preloading_agents(config))
    assert "coder" in {name for name, _, _ in agents}, "fixture: no rules found"
    # Longest instance name first: "coder_fs_ro_x" belongs to coder_fs_ro.
    instances = sorted(config.plugins.servers, key=len, reverse=True)
    problems = []
    for agent, agent_config, rules in agents:
        for rule in rules:
            tool = rule["tool"]
            instance = next((i for i in instances if tool.startswith(f"{i}_")), None)
            if instance is None:
                problems.append(f"{agent}: {tool} belongs to no instance")
                continue
            tools = agent_config.tools
            if not tool_matches_patterns(tool, instance, tools.allowed) or \
                    tool_matches_patterns(tool, instance, tools.blocked or []):
                problems.append(f"{agent} may not call {tool}")
            server_config = config.plugins.servers[instance]
            if server_config.type == "file_ops":
                offered = {t["function"]["name"] for t in FILE_OPS(
                    name=instance, system_config=config,
                    server_config=server_config).get_tools()}
                if tool not in offered:
                    problems.append(f"{agent}: {instance} offers no {tool}")
                # The tool is offered either way; switched off, every call
                # only answers that it is (server.py: absent means off).
                search = getattr(server_config, "search", None) or {}
                if tool.endswith("_semantic_search") and not search.get("enable_semantic_search"):
                    problems.append(f"{agent}: {instance} has semantic search off")
    assert not problems, problems


async def test_the_changed_files_notice_is_registered_and_on_for_the_coder(config):
    """Through the registration the framework runs: a hooks.overrides key that
    matches no registered hook only logs a warning, and a builder-less
    instance would have nothing to tell -- both look like "nothing changed"."""
    from agent_system.hooks import load_hooks_config
    from agent_system.hooks.plugin_registration import register_plugin_hooks
    from agent_system.hooks.registry import HookRegistry
    from plugins.file_ops.plugin import PLUGIN_FACTORY as FILE_OPS

    server_config = get_tool_server_config("coder_fs", config)
    server = FILE_OPS(name="coder_fs", system_config=config, server_config=server_config)
    registry = HookRegistry()
    registered = await register_plugin_hooks(
        "coder_fs", server, {"hooks": server.get_schema_data()["hooks"]},
        registry=registry, hooks_config=load_hooks_config(config))

    assert "coder_fs.changed_files_notice" in registered
    override = _agent_config(config, "coder").hooks.overrides["coder_fs.changed_files_notice"]
    enabled = override.get("enabled") if isinstance(override, dict) else getattr(override, "enabled", None)
    assert enabled is True
    search = getattr(server_config, "search", None) or {}
    assert search.get("enable_semantic_search") and search.get("enable_indexing", True), \
        "the notice reads the journal of an index coder_fs must build"


def test_the_engineer_compacts_before_the_summarizer_and_uses_the_window(config):
    """The coder runs with a large window: the engineer's thresholds come from it, not
    from the plugin-wide ones that compacted a coding run at a third of it. And both of
    its triggers stay below the summarizer's -- the summarizer folds whole spans into
    a summary, the engineer prunes and archives first."""
    agent_config = _agent_config(config, "coder")
    window = agent_config.llm_params["*"]["context_window"]
    overrides = agent_config.hooks.overrides
    engineer = overrides["context_engineer.engineer_context"]
    summarizer = overrides["context_summarizer.summarize_context"]
    trigger = float((config.plugins.servers["context_summarizer"].config or {})
                    .get("summarization_trigger_percentage", 0.60))
    assert engineer["layer1_threshold"] >= window // 2, "compacts before half the window is used"
    assert engineer["layer3_threshold"] < window * trigger, "the summarizer would fold first"
    assert engineer["max_messages"] < summarizer["max_messages"], "the summarizer would fold first"


# ── a specialised coder: type: coder, its own instances by fixed_vars ──────

def test_a_specialised_coder_names_its_own_instances_everywhere():
    """The point of fixed_vars: a coder derived with `type: coder` sets only the names, and every place the coder's
    configuration and prompt name an instance or a path -- allowlist, deferred tools, hooks, the bundle the hook
    reads, the preloaded searches, the project root, the prompt -- names its own instead. Every name set, each to a
    value of its own, so a place still written out as the coder's shows. The shipped coder, a fresh load: the
    derived entry is added to it alone."""
    import json

    from agent_system.config.models import ToolServerConfig

    names = {"harness_fs": "my_fs", "harness_shell": "my_shell", "harness_pipe": "my_pipe", "harness_okf": "my_okf",
             "okf_bundle": "data/okf/my", "harness_sam": "my_sam", "harness_explorer": "my_explorer",
             "harness_reviewer": "my_reviewer", "harness_tester": "my_tester", "harness_fork": "my_coder",
             "harness_scratch": "data/my/tmp", "harness_project_root": "data/my/root"}
    config = load_settings()
    assert set(names) == set(_agent_config(config, "coder").fixed_vars), "the coder names more or fewer than this sets"
    config.plugins.servers["my_coder"] = ToolServerConfig.model_validate(
        {"type": "coder", "enabled": True, "agent_config": {"fixed_vars": names}})

    agent = _agent_config(config, "my_coder")
    allowed = [pattern.lstrip("+") for pattern in agent.tools.allowed]
    overrides = agent.hooks.overrides
    preloaded = [rule["tool"] for rule in overrides["tool_preload.preload"]["rules"]]
    prompt = _rendered_prompt(config, "my_coder", tools=["my_okf_search"])
    wiring = json.dumps(agent.model_dump(mode="json", exclude={"system_template", "fixed_vars"}))

    assert {"my_fs/*", "my_shell/*", "my_pipe/*", "my_okf/*", "my_sam/*"} <= set(allowed), allowed
    assert "my_okf/*" in agent.tools.deferred
    assert overrides["my_okf.okf_context_injection"]["hook_bundle"] == "data/okf/my"
    assert overrides["project_instructions.inject_project_instructions"]["root"] == "data/my/root"
    assert "my_sam.inject_sub_agent_context" in overrides and "my_fs.changed_files_notice" in overrides
    assert preloaded == ["my_fs_grep_search", "my_fs_semantic_search"]
    assert "`data/okf/my` — **pass as `bundle` to every `my_okf` call.**" in prompt
    assert "my_sam_manage_sub_agent(" in prompt and "`my_reviewer`" in prompt and "`my_fs_semantic_search`" in prompt
    assert 'agent_type="my_coder"' in prompt and 'agent_type="coder"' not in prompt
    assert "{{" not in prompt and "{{" not in wiring, "a placeholder left unfilled"
    coder = re.compile(r"coder_(fs|shell|pipe|okf|sam|explorer|reviewer|tester)|data/okf/coder|\.scratch")
    assert not coder.search(prompt), f"the prompt still names the coder's: {coder.findall(prompt)}"
    assert not coder.search(wiring), f"the configuration still names the coder's: {coder.findall(wiring)}"


def test_the_prompt_tells_of_the_bundle_only_where_the_agent_has_its_tools(config):
    """A coder derived without the bundle (`!coder_okf/*`, as one written before fixed_vars) is told of no bundle and
    no tool of it -- not to pass a bundle to calls it cannot make."""
    with_bundle = _rendered_prompt(config, "coder", tools=["coder_okf_search"])
    without = _rendered_prompt(config, "coder")

    assert "## Knowledge bundle" in with_bundle and "`coder_okf` and others" in with_bundle
    assert "## Knowledge bundle" not in without and "coder_okf" not in without and "data/okf/coder" not in without
    assert "\n\n\n" not in with_bundle.split("## Sub-agents")[0], "a blank line too many around the section"


def test_a_session_variable_does_not_change_what_the_prompt_names(config):
    """A session's value for a fixed name -- typed with /vars, inherited from a caller -- would have the prompt name
    tools the agent does not have; the configuration's value stands."""
    from agent_system.servers.agent.prompt_strategies import PromptContext, PromptRenderer

    ctx = PromptContext(agent_name="coder", agent_config=_agent_config(config, "coder"), system_config=config,
                        available_tools=[], max_steps=300, current_step=0, agent_instance=object(),
                        session_template_vars={"harness_fs": "elsewhere_fs", "okf_bundle": "data/okf/elsewhere"})
    rendered, _ = PromptRenderer().render(ctx)

    assert rendered == _rendered_prompt(config, "coder")
    assert "elsewhere" not in rendered
