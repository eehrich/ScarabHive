# Configuration-Based Agents

An agent in ScarabHive is a YAML entry: a name, a prompt, the LLM profiles it
runs on and the tools it may call. No Python is needed for agents that differ
in prompt, tools, model and limits. An agent that needs its own logic is a
plugin -- see [Plugin Authoring](plugin_authoring.md).

The complete examples load as written; fragments show only the keys in
question. Every field and command was checked against the code.

## Quick start

### 1. The agent

`config/agents/my_analyst.yaml`:

```yaml
plugins:
  servers:
    my_analyst:
      type: basic_agent
      enabled: true                       # the default is false
      description: "Researches a topic on the web and answers with sources."
      self_tool_descriptions:             # server level, not in agent_config
        my_analyst_execute_task: "Research a topic on the web and answer with sources."
      metadata:
        visibility: both                  # the default is private
      agent_config:
        llm_profile: [normal, think]      # a chain: primary, then fallbacks
        max_steps: 20
        system_template: "./prompts/my_analyst.md"   # relative to this YAML file
        template_vars:
          tone: concise
        tools:
          allowed: ["duckduckgo_search/*", "web_scraper/*", "datetime/*"]
        hooks:
          overrides:
            context_engineer.engineer_context: {enabled: true}
```

### 2. The prompt

`config/agents/prompts/my_analyst.md`:

```markdown
You are a research analyst. Keep your answers {{ tone }} and cite every source with its URL.
```

### 3. Check and run it

```bash
validate-agents config/agents/my_analyst.yaml      # the file's schema
agent-cli run --agent my_analyst "Summarise today's news on fusion power"
agent-cli chat --agent my_analyst                  # interactive; /agent lists the agents
agent-run --agent my_analyst "..."
```

`agent-cli` and `agent-run` read the configuration when they start, so a new
agent is there at once. The API (web UI) needs a restart for a new agent.
Without `--agent`, the CLIs and the web UI start `default_agent` from
`config/config.yaml`; without that key, the server `basic_agent` where one is
enabled.

`validate-agents` checks each file on its own: YAML syntax and the fields of
`agent_config`. A misspelt server-level key such as `enabeld`, or a list mixing
`+` with plain entries, passes it. It does not merge the defaults, follow
`type:` inheritance or open the prompt template -- the start does that (see
[Troubleshooting](#troubleshooting)).

## Where agents live and how they load

- **Every agent is a server entry** under `plugins: servers: <name>:`. A
  top-level `agents:` key is not read -- the block is dropped without an error.
- **Files:** `config/config.yaml` includes every `config/agents*/*.yaml` and
  every `src/plugins*/<plugin>/agents/*.yaml`. A file with a YAML syntax error
  is skipped as a whole, with a line in the log.
- **Defaults:** every entry starts from `plugins.default_config` in
  `config/plugins.yaml`: `type: basic_agent`, `enabled: false`,
  `llm_profile: [normal, think]`, `max_steps: 20`,
  `system_template: config/prompts/system_prompt.md`, hooks on.
- **Typos:** `agent_config`, its blocks (`tools`, `hooks`, `timeouts`, `skills`,
  `reasoning_loop`) and `metadata` are strict -- one unknown key in any agent
  stops the whole configuration from loading ("Extra inputs are not permitted").
  At server level an unknown key is taken for a setting of the plugin and passes
  without a word: a misspelt `enabeld: true` leaves the agent off.
- **Changes:** a prompt template is read from disk on every render, so an edit
  applies at once, even to runs in flight. `agent-cli reload` (or
  `POST /admin/reload-config`) gives a running agent its whole new
  `agent_config` -- `llm_profile`, `llm_params`, tools, hooks, timeouts,
  `system_prompt`, `template_vars` included -- and its `description`,
  `metadata` and `self_tool_descriptions`; a model changed in `llm.yaml`
  reaches every agent on that profile. Its LLM client is rebuilt once, in the
  reload; an unchanged profile keeps its client. A run in flight keeps the
  model it started on and reads the rest from its next step on. A profile that does not build
  fails the reload for that agent, which keeps running as it was. A new or
  removed entry, and a changed `type`, need a restart; the answer names them. A
  file that does not load fails the whole reload, and nothing changes.

## Server-level fields

| Field | Default | Meaning |
|-------|---------|---------|
| `type` | `basic_agent` | A plugin type (its folder name) or the name of another agent to inherit from (see [Inheritance](#inheritance-and-list-merging)). An unknown type is skipped at start with a warning. |
| `enabled` | `false` | Whether the agent is built at start -- for the API, sub-agent managers and agents called as tools. `agent-cli --agent` and `/agent` build any entry with an `agent_config` on demand, enabled or not: an agent that works in `agent-cli` can still be missing from the web UI. |
| `description` | -- | One line for people: the web UI's agent picker (`GET /agents`). No model sees it -- a calling agent reads the tool description, set with `self_tool_descriptions`. |
| `metadata` | -- | `visibility`, `min_role`, and free `author`, `version`, `tags`, `category`. Other keys are dropped. |
| `self_tool_descriptions` | -- | Descriptions for the agent's own tools, by full tool name: `<name>_execute_task`, `<name>_list_available_tools`. |
| `agent_config` | from `default_config` | Everything below. |

### `visibility` and `min_role`

- **`visibility`** decides where the agent shows: `ui` (the agent list of the
  web UI and `GET /agents`), `tool` (other agents can call it as the tool
  `<name>_execute_task`), `both`, or `private` -- the default, shown nowhere. A
  sub-agent manager offers every agent that is not `private`. It only hides; it
  does not stop a run by name. See
  [Agent Visibility](agent_visibility.md).
- **`min_role`** (`guest`, `user`, `admin`) decides who may run the agent, on
  every path: HTTP, sub-agent manager, agent called as a tool, state machines,
  wakes. It applies while authentication is on; in `agent-cli` and `agent-run`
  the local operator passes. Give it `admin` for anything with a shell, a coding
  CLI, SSH, code execution, or file access to the checkout or to `config/`.
- `metadata` is merged along `type:`: an agent based on a gated one inherits the
  gate, and `min_role: null` does not lift it -- set a lower role explicitly.

## `agent_config` fields

| Field | Default | Meaning |
|-------|---------|---------|
| `llm_profile` | `[normal, think]` | A profile name or a chain `[primary, fallback, ...]` from `llm_system.profiles`. `[]` is an error. |
| `llm_profile_advanced` | `[]` | A chain of its own for the advanced model (`use_advanced_model`). |
| `llm_profile_worker` | `[]` | A chain of its own for the cheap model of small jobs (see [Model tiers](#model-tiers-worker-normal-advanced)). Empty: a worker run takes `llm_profile`. |
| `model_tier` | -- | `worker`, `normal` or `advanced`: the tier this agent starts on as a sub-agent when its caller names none. Unset: `normal`. Whose models it runs on there is `inherit_parent_llm`. |
| `llm_params` | -- | Request parameters per profile: flat for every profile of the chains, or keyed by profile name (`"*"` for all); the exact key wins. |
| `inherit_parent_llm` | `false` | As a sub-agent, run on its parent's models: those picked in the chat, per tier (see below). Off: it keeps its own, whatever was picked. |
| `fallback_recovery_seconds` | `3600` | Longest block the agent places on a failing LLM. |
| `network_outage_seconds` | `1800` | How long a run waits for the network when no LLM of the chain could be reached at all (the connect timed out or found no route, a name that does not resolve; a refused connection ends the run at once; a coding CLI link that failed without saying why counts neither way), counted from the first failed call of the outage; meanwhile it asks its own model again every 10 s to 2 min. While other runs of the process find the network gone (since the last answer of any run, two or more hosts unreachable), the time does not count (for at most a day, then the budget runs again), and a chain that cannot tell waits too. `0`: the run ends at once. |
| `max_steps` | `20` | Upper bound of tool-calling steps per run. |
| `system_template` | `config/prompts/system_prompt.md` | Prompt file: `.md`, `.txt` or `.markdown`. |
| `system_prompt` | -- | Prompt text inline; it beats `system_template` (see [System prompt](#system-prompt)). |
| `template_vars` | -- | Variables for the prompt, any YAML value. |
| `fixed_vars` | -- | Variables the configuration is written with: filled into this `agent_config` and the prompt, unchangeable by a session (see [Fixed variables](#fixed-variables-fixed_vars)). |
| `skills` | -- | `always: [...]` (bodies appended to the prompt) and `on_demand: [...]` (only an index; the agent reads a body with the `skills` tool, so it needs e.g. `skills/*` in `tools.allowed`, else the index is left out with an error; a skill with `disable-model-invocation: true` is left out too, the user starts it with `/name`). A bare list means `always`. |
| `tools` | deny all | `allowed`, `blocked`, `deferred` (see [Tools](#tools)). |
| `hooks` | `enabled: true` | Per-agent hook switches (see [Hooks](#hooks)). |
| `timeouts` | from `default_config` | Internal safety limits (session lock, LLM polling, tool cleanup); there is no run timeout here. |
| `reply_suggestion` | `false` | The agent closes an answer that waits for its user with the reply they will most likely give, as `<suggested_reply>…</suggested_reply>`. The core takes the tag off before the history, the hooks or any client see the answer and hands the reply on as `reply_suggestion` on the `final` event; the web chat and `agent-cli chat` show it in the empty input, and Tab takes it. The core appends the instruction to the end of the system prompt unless the prompt names the tag itself (an instruction through `simple_prompt_inject` is a message of its own, so the core's is appended too). Only a tag at the very end counts; a structured answer the model is asked for on the wire (`response_format`) is not searched. |

Further knobs -- `loop_detection`, `reasoning_loop`, `auto_escalate_on_stuck`,
`escalate_rounds`, `escalate_max_calls`, `escalate_error_streak`,
`output_cap_notes` -- are documented on `AgentConfig` in
`src/agent_system/config/models/agent.py`; the first two also under
[Stuck Runs](_arch_agent_architecture.md#stuck-runs).

## LLM profiles

An agent names **profiles**, not models. A profile lives under
`llm_system.profiles` (in `config/llm.yaml` or `config/llm_openrouter.yaml`)
and points at a model under `llm_system.models`:

```yaml
llm_system:
  models:
    my-model:
      provider: openai
      model: gpt-4.1-mini
      temperature: 0.7
  profiles:
    my-profile:
      model_ref: my-model
      description: "Small and fast"
```

An entry under `models` alone is not a profile: `llm_profile: my-model` fails
with "Profile 'my-model' not found in LLM system profiles". The shipped
configuration defines profiles such as `normal`, `think`, `turbo`, `chat` and
`code`; which model each one uses is up to your `config/llm.yaml`. A chain that
names an unknown profile is reported at start, and if it is the primary one the
log says the agent will not start.

### Fallbacks

If the LLM of a step fails, the agent continues on the next profile of its
chain:

```yaml
my_agent:
  type: basic_agent
  agent_config:
    llm_profile: [normal, think, turbo]   # primary, then fallbacks
    fallback_recovery_seconds: 1800       # longest block (default 3600)
```

After its own chain, the fallback runs through the other chain
(`llm_profile_advanced`, or the reverse), without repeats. If the run is on a
profile other than its own (API `llm_profile`, `/model`, inherited from the
caller), the primary profile of its own chain is the first fallback.

> `llm_profile_fallbacks` was removed. A chain lives in `llm_profile` itself and
> the advanced model has its own chain in `llm_profile_advanced`; a config that
> still sets `llm_profile_fallbacks` is rejected at load with a migration hint.

**Blocks belong to the LLM, not to the agent.** A 429, an exhausted quota or a
rejected key (401/402/403/404) blocks the LLM for every agent in the process:

1. A 429 blocks for 60 s (or the provider's `retry_after`, if longer), each
   further rejection doubles the pause up to `fallback_recovery_seconds`; an
   exhausted quota and a rejected key block for that long at once.
2. Each step takes the desired LLM (escalation, the choice in the chat,
   config) if it is free, otherwise the first free profile of the chain,
   otherwise the desired one anyway.
3. The first answer from the LLM lifts the block for everyone.
4. 5xx, connection errors and request-shaped errors (400/413/422) block
   nothing -- they only move the current request along the chain.
5. If the chain is exhausted, the error of the last attempt goes to the caller.

Details: [Agent architecture](_arch_agent_architecture.md), section "LLM
fallback and blocks".

### Running on the parent's LLMs (`inherit_parent_llm`)

A sub-agent normally runs on its own chain. Some do the work of their caller
and should run on its model -- a skills or coding helper that would otherwise
be the only part of the job left on the weaker model:

```yaml
skills_agent:
  agent_config:
    inherit_parent_llm: true
```

This switch alone decides whether a pick in the chat reaches a sub-agent. One
tuned to its model -- it has to see, hear or draw -- leaves it off and is never
moved.

1. **Only a switch is passed on.** If the calling run was set to a profile
   other than its own -- `llm_profile` of the API, the model picker in the web
   chat, `--llm` of the CLI, `/model` in the chat, `use_advanced_model` -- the
   sub-agent runs on that profile; on the worker or the advanced tier, on the
   model the session picked for that tier (see
   [Model tiers](#model-tiers-worker-normal-advanced)). A caller on its own
   chain, or with only different parameters on its own primary profile
   (`--llm-params` alone), passes nothing on. Where sub-agents are to share
   their parent's chains too, let both inherit one entry that names them, as the
   coder's do (`coder_models` in `src/plugins/coder/agents/coder.yaml`).
2. **It stays itself.** Its `llm_params` for that profile apply; its chain
   remains the fallback, its primary profile first.
3. **A choice made for exactly this run wins:** an override the sub-agent start
   passes along, or `use_advanced_model` for an agent with an advanced chain.
4. **Further down only if every level wants it.** A grandchild inherits from
   the sub-agent, not from the grandparent run. The models picked for the worker
   and the advanced tier hold for the whole session.
5. **A profile the config does not know** leaves the sub-agent on its chain,
   with a warning in the log.

The profile travels with the run (`agent_system/llm/caller_llm.py`), not
through the sub-agent manager: every plugin that starts an agent inside a tool
call passes it on. A session woken in another process, or a workflow resumed
there, reads what was picked from the session's record. An agent with `type: <other agent>`
inherits the switch; `skills_agent_multimodal` sets it back to `false` because
it needs a model that reads media.

### Model tiers (worker, normal, advanced)

A chat can give its sub-agents other models than its own: cheap ones for small
jobs, a strong one for hard jobs. There are three tiers:

| Tier | The agent's own chain | What a session can pick for it |
|------|-----------------------|--------------------------------|
| `worker` | `llm_profile_worker`, else `llm_profile` | web chat: the tab *Worker sub-agents* of the model dialog; `--worker-llm PROFILE[:LEVEL]`; `/model worker PROFILE [LEVEL]` |
| `normal` | `llm_profile` | the chat's own model: the model picker, `--llm`, `/model PROFILE` |
| `advanced` | `llm_profile_advanced`, else `llm_profile` | the tab *Advanced sub-agents*; `--advanced-llm PROFILE[:LEVEL]`; `/model advanced PROFILE [LEVEL]`; or `off` |

```yaml
code_explorer:
  type: basic_agent
  agent_config:
    llm_profile: [code, code_fallback]
    llm_profile_worker: [small, small_fallback]
    inherit_parent_llm: true  # runs on what the session picked
    model_tier: worker        # and starts on the worker tier
```

Two questions, two settings:

- **Which tier?** The one the caller names, else the agent's `model_tier`, else
  `normal`. The agent a person starts in a chat runs on the normal one, whatever
  its `model_tier` says.
- **Whose model for it?** With `inherit_parent_llm: true` the one the session
  picked for that tier. Where nothing was picked, the agent's own chain; on the
  normal tier first the profile the calling run was switched to, so what an
  advanced run starts is on its model. Without it always the agent's own chain.

1. **`model_tier` is the default only.** It does not make an agent follow the
   session.
2. **The caller can deviate for one job:** `model_tier` of the
   `manage_sub_agent` tool. An instance created with `worker` stays a worker when
   it is continued; `normal` and `advanced` count for that run only.
   `use_advanced_model: true` is another name for `model_tier: advanced`. Where
   the sub-agent manager's guards (`allow_advanced_model` ...) refuse an advanced
   run, it is a normal one.
3. **Order:** an override passed for exactly this run; the session's pick for
   the tier (agents with `inherit_parent_llm`); the agent's own chain of the
   tier; the profile the calling run was switched to (`inherit_parent_llm`
   again); the agent's `llm_profile`. The agent's own chains stay
   the fallback of a picked model, and its `llm_params` for that profile apply.
4. **An advanced run without an advanced model is a normal run.**
5. **`advanced: off`** keeps every run of the session off the advanced models,
   agents without `inherit_parent_llm` included, as a fallback too, and switches
   `auto_escalate_on_stuck` off. A workflow step that names a profile outright
   (`llm_profile`) still runs on it.
   A step can also name its tier (`model_tier: worker | normal | advanced`), or
   leave the choice of a profile to a parameter of `type: llm_profile`.
6. **A workflow keeps to the session too.** Its steps run on what the session
   picked as of the last message that reached the workflow (an event or a
   continue the agent sends for it included). One resumed or forked without a
   message (after a restart, from the panel) reads the session's record; a click
   in the panel on a run still at work leaves its models as they are.
7. The picks are stored with the session, travel with its runs over any depth of
   sub-agents and into workflows, and end when the chat switches to another agent.

Over HTTP they are the field `llm_tiers` of `POST /run` and `POST /events`:
`{"worker": {"profile": "small", "thinking_level": "low"}, "advanced": "off"}`.
The normal tier is `llm_profile` and `llm_params` of the same request.

#### Tiers for an agent a panel starts

A plugin's panel starts an agent that is no chat's: it can name the models of all
three tiers for that agent itself. The agent then runs on its own `model_tier`, on
what was chosen for it, whether or not it sets `inherit_parent_llm`. For a workflow
they hold for the agents of all its steps, each on its own tier or the step's.

- What any other agent starts in turn gets them as a session's pick: it follows
  them with `inherit_parent_llm` only.
- A tier without a choice runs the agent's own chain of it. `{}` chooses nothing,
  but still puts the agent on its `model_tier`.
- An `llm_profile` picked for the run goes before them: the started agent runs on
  it, and it is the normal tier for what the agent starts. `worker` and `advanced`
  stay as chosen.
- The session keeps them: a reply, a woken turn, `agent-cli` and a workflow resumed
  without a message run on them again, until another agent takes the session over.
  A profile that is gone by then is left out, with a line in the log.

In a plugin, `ai_llm_tiers(task_id, target)` of the server names them, for each
project or process if it likes, or `launch(..., llm_tiers=...)`
(`agent_system/plugins/agent_tasks.py`):

```python
def ai_llm_tiers(self, task_id, target):
    return {"worker": {"profile": "small", "thinking_level": "low"},
            "normal": {"profile": "code"}, "advanced": {"profile": "strong"}}
```

Over HTTP they are the field `start_tiers` of `POST /run` and `POST /events`.

## System prompt

**Which prompt wins:** the prompt an agent's own Python class returns from
`get_custom_system_prompt()` (plugin agents only), then `system_prompt`, then
`system_template`, then the built-in default. Since
`default_config` gives every agent a `system_template`, a `system_prompt` --
also one **inherited** from the agent named in `type:` -- silently beats your
template. Check the parent when your template seems ignored.

**Template files** (`system_template`):

- The whole file is the prompt, rendered with Jinja2. Only `.md`, `.txt` and
  `.markdown` are accepted.
- A path starting with `./` or `../` is relative to the YAML file; any other
  path is relative to the project root.
- `{% include "part.md" %}` looks in the template's own folder, then in
  `config/prompts/`.
- `<!-- ... -->` comments, in the template and in its includes, are removed
  before rendering: the place for notes to whoever edits the prompt.
- The file is read on every render.

**Inline prompts** (`system_prompt`) are rendered with Jinja2 too, but keep
their HTML comments (they reach the model) and cannot `{% include %}`.

**When something is wrong:** a missing template file fails the first render
(agents built lazily are checked at start); a template that renders empty logs
a warning and the default prompt is used; a Jinja error sends the unrendered
text with a warning, for a template file and for an inline `system_prompt` (an
`{% include %}` in one is such an error); an undefined variable renders as an
empty string, without a warning.

The bodies of `skills.always` and the index of `skills.on_demand` are appended
after whichever prompt won.

## Template variables

### Built-in variables

| Variable | Content |
|----------|---------|
| `tools` | What this agent may call: server names, tool names, and `server.tool` for tools of external MCP servers |
| `max_steps` | The configured step limit |
| `current_step` | The current step -- **changes every call, see below** |
| `current_date`, `tomorrow_date` | Dates (YYYY-MM-DD) |
| `current_time`, `current_datetime`, `unix_timestamp` | **Change every call, see below** |
| `current_weekday`, `current_month`, `current_year` | Parts of today's date |
| `current_timezone`, `current_location` | From `context.timezone` and `context.location` in `config/config.yaml` |

The date and time variables exist only while `context.auto_datetime` is on.

### What is installed: `tools`, `has_tool()`, `plugins`, `mcp_servers`

| Variable | Content |
|----------|---------|
| `tools` | What **this agent** may call, by its allow and block patterns |
| `has_tool(pattern)` | Asks `tools` with an fnmatch pattern, case-sensitive. Tool names carry the instance name (`coder_sam_manage_sub_agent`), hence `has_tool('*_manage_sub_agent')`, `has_tool('github.*')` |
| `plugins` | Plugin types installed **and** enabled (one instance with `enabled: true`), whether or not this agent may use them |
| `mcp_servers` | External MCP servers with `enabled: true` in `config/mcp_servers.yaml` (when the `mcp_client` plugin runs) |

```jinja
{% if has_tool('*_manage_sub_agent') %}
You hand large subtasks off to sub-agents.
{% else %}
You work alone; split large tasks into steps.
{% endif %}
{% if 'web_scraper' in plugins %}Pages can be read in full.{% endif %}
```

The plugin id is the plugin type: its folder name, the one under `type:` in
`plugins.yaml`. If a type exists in two plugin folders, the first wins and the
start reports it.

`plugins` and `mcp_servers` come from the configuration, never from a live
state: an MCP server that is not connected right now is still listed. `tools`
is fixed for a run; the tools of an MCP server that was not connected when the
run started are missing from it. So `has_tool('github.*')` asks whether the
agent has them now, `'github' in mcp_servers` whether they are meant to be
there.

**Keep the system prompt stable.** It is rendered again before every step and
is the start of the prompt the provider caches; a value that differs between
two calls bills the whole conversation behind it again, on every call. So no
`current_step`, `current_time`, `current_datetime` or `unix_timestamp` in a
system prompt. `tests/config/test_prompts_have_no_ticking_clock.py` checks the
`.md` prompts under `config/` and `src/`; nothing stops one at runtime.
`current_date` changes once a day and is fine; an agent that needs the
exact time has the `datetime` tool.

### Your own variables: `template_vars`

```yaml
agent_config:
  system_template: "./prompts/support.md"
  template_vars:
    product: "ScarabHive"
    languages: [English, German]
    escalation:
      email: "support@example.com"
      hours: "9-17 CET"
```

```markdown
You support users of {{ product }} in {{ languages | join(' and ') }}.
Escalate to {{ escalation.email }} ({{ escalation.hours }}).
```

Any YAML value works: strings, numbers, lists, nested objects. Your variables
beat the built-in ones of the same name, and session variables (below) beat
both.

A new session takes a copy of `template_vars` into its session variables and
saves it with the session. Changing a value in the YAML therefore does not
reach existing sessions -- only new keys do.

### Fixed variables: `fixed_vars`

What an agent's configuration is written with -- the tool instances it works
through, a directory -- goes into `fixed_vars`. Every `{{ name }}` of them in
the `agent_config` is filled in when the agent is resolved, in values and in
keys alike. An agent derived with `type:` then sets only the names that
differ, and its values land in the text its parent wrote:

```yaml
harness:
  type: multi_turn_agent
  agent_config:
    system_template: "./prompts/harness.md"     # may write {{ harness_fs }} too
    fixed_vars:
      harness_fs: harness_fs
      okf_bundle: "data/okf/harness"
    tools:
      allowed: ["+{{ harness_fs }}/*", "+okf/*"]
    hooks:
      overrides:
        "{{ harness_fs }}.changed_files_notice": {enabled: true}
        okf.okf_context_injection: {enabled: true, hook_bundle: "{{ okf_bundle }}"}

project_coder:
  type: harness
  agent_config:
    fixed_vars:
      harness_fs: project_fs                    # an instance of its own, declared beside it
      okf_bundle: "data/okf/project"
```

- Only the names `fixed_vars` holds are filled in. Any other `{{ ... }}`
  stays for whoever renders it later -- a hook's message template, rendered
  per run from the session's variables, keeps working. `system_prompt` and
  the variable blocks themselves are left alone. `{{- name -}}` is the same
  name; a filter or an attribute on a fixed name (`{{ name|lower }}`) fails
  the load, since nothing would render it later.
- Every layer of the chain is filled with the values the chain ends with
  **before** inheritance merges them. So a child's `!project_fs/*` removes the
  parent's `{{ harness_fs }}/*`, and a key the parent writes with a
  placeholder meets the one the child writes out: the one written out stands
  over it.
- A `template_vars` entry for a name a parent fixes sets the fixed value --
  the way an agent derived before its parent fixed the name wrote it. A name
  an agent fixes is no template variable of it.
- The prompt renders them too, **over** the session's variables, and so do
  the hooks that render with the agent's variables; a session never holds
  them -- they are not copied into it, so a sub-agent does not inherit them
  either. `/vars` and `--vars` refuse to set one (unsetting a value a session
  from before still holds is allowed). What wires the agent cannot change
  while it runs, and the prompt cannot name a tool the agent does not have.
- Values are strings, numbers or booleans; anything else fails the load.
- A **skill** is never rendered (its body is inserted verbatim), so it cannot
  use them: a skill names "the file tools", not an instance.

What changes from one run to the next -- a project's directory, its bundle --
is not a fixed variable: a run that must be held to a value gets it as a tool
binding, which the tool enforces and the model cannot change.

## Session variables

Session variables are the per-session layer on top of `template_vars`. They
start as the copy described above and change while the session lives:

- `/vars` in the chat (web and `agent-cli`), and `agent-cli --vars KEY=VALUE`;
- the `set_context` tool of the `task_switch` plugin (`<instance>_set_context`);
- plugins that set them for their session.

A **sub-agent** inherits all variables of the session that starts it; when it
is continued, it gets the caller's current values again, and what it changed
itself survives. A variable that was never set renders as an empty string.

The Session panel of the web UI shows them in its "Context variables" card,
and those of sub-sessions in the "Sub-sessions" tree.

### Phase filtering in a sub-agent manager

A sub-agent manager can narrow the agents it starts to the current phase of a
workflow, read from a session variable:

```yaml
plugins:
  servers:
    project_sam:
      type: sub_agent_manager
      enabled: true
      allowed_agents: [planner, coder, reviewer]
      phase_filtering:
        enabled: true
        phase_variable: workflow_phase     # the session variable to read
        phase_agents:
          planning: [planner]
          build: [coder]
          review: [reviewer]
          _default: []                     # unknown phase: all allowed_agents
```

- The manager reads `phase_variable` from the calling agent's session
  variables, falling back to that agent's `template_vars`. No phase set means no
  narrowing.
- Starting an agent outside the phase is refused with
  `error_type: "phase_blocked"`.
- The tool description still lists all `allowed_agents`, with a note that a
  phase filter is active; the agents of the current phase are named in the
  sub-agent context the manager gives the model, and in its panel.

How to make an agent startable as a sub-agent at all: the
`sub_agent_manager` guide (`src/plugins/sub_agent_manager/sub_agent_manager.guide`).
In short: the agent is enabled, its name is in the manager's `allowed_agents`,
the caller allows the manager (`"project_sam/*"`), its `visibility` is not
`private`, and the caller passes its `min_role`.

## Tools

```yaml
tools:
  allowed:
    - "web_scraper/*"                   # every tool of the server web_scraper
    - "file_ops/file_ops_read_file"     # one tool: the FULL tool name
    - "github.*"                        # tools of the external MCP server github
    - "duckduckgo_search/*"
  blocked:
    - "web_scraper/web_scraper_download"
  deferred:
    - "duckduckgo_search/*"             # allowed above; only its schema waits until loaded
```

- Patterns name **server instances**, not plugin types: a second instance
  (`workspace_file_ops` with `type: file_ops`) has its own tool names and needs
  its own entry. A tool name carries its instance as prefix --
  `file_ops/read_file` matches nothing, `file_ops/file_ops_read_file` does.
- `"*"` allows everything; a bare `server` (no slash) means all its tools.
- `*`, `?` and `[...]` work on both sides of the slash (`*_ops/*_read_file`);
  without a slash the pattern is matched against the tool names of every server
  (`*_read_file`). Upper and lower case count.
- Tools of external MCP servers use the dot form `server.*`; `server/*` does
  not match them.
- An empty `allowed` means **no tools**. `blocked` is applied after `allowed`.
- `deferred` takes the same patterns and changes nothing about what the agent
  may call; it only holds the schemas back until the model loads them with the
  core tool `tool_search`. See [Deferred tools](deferred_tools.md).

`/tools` in the chat shows the tools the agent really has.

## Inheritance and list merging

`type: <other agent>` makes an agent start from that agent's merged
configuration -- prompt, chains, tools, metadata. Lists are **replaced** by
default; prefixes merge:

| Prefix | Behaviour | Example |
|--------|-----------|---------|
| `+item` | Appended to the inherited list | `+media_ops/*` |
| `!pattern` | Removes matching inherited items (an fnmatch pattern; `x/*` also takes the bare `x`) | `!terminal/*` |
| `item` (no prefix) | The list replaces the inherited one | `web_scraper/*` |

From `config/agents/agents.yaml`:

```yaml
skills_agent_multimodal:
  type: skills_agent                # everything skills_agent has ...
  enabled: true
  agent_config:
    llm_profile: [or-gemini-flash, or-gemini-flash-lite, or-claude-sonnet]   # replaced
    inherit_parent_llm: false
    tools:
      allowed:
        - "+media_ops/*"            # ... plus the media tools
```

This works for any list -- `llm_profile`, `blocked`, `allowed_agents` -- and
also against `default_config` for an agent without a parent agent:
`llm_profile: ["+turbo"]` gives `[normal, think, turbo]`.

A list is either merged or a replacement, never both. An enabled agent with
prefixed and unprefixed entries in one list is left out at the start --
`agent-cli`, `agent-run` and the API alike -- and the log names the key and the
entries ("mixes list merge syntax with replacement entries"). It
is almost always a forgotten `+`, and guessing either way would be wrong half
the time.

## Hooks

```yaml
agent_config:
  hooks:
    enabled: true                      # false: no hooks at all for this agent
    overrides:
      context_engineer.engineer_context: {enabled: true}
      context_summarizer.summarize_context: {enabled: false}
```

- Keys are `<instance>.<hook>`. An agent's override beats the hook's own
  default; extra keys in it reach the hook as `context.hook_config`.
- A key that matches no registered hook (a disabled plugin, a typo) is reported
  as a warning at start.
- Timeouts are set only in the global `hooks.overrides` of `plugins.yaml`.

Context handling -- trimming, summarising, engineering the context -- is done
by such hooks, not by an agent field. See [Plugin Hooks](plugin_hooks.md).

## Seeing what loaded

| Where | What |
|-------|------|
| `agent-cli chat`: `/agent` | The agents you can switch to |
| `agent-cli chat`: `/tools` | The tools this agent really has |
| `GET /agents` | Agents with `visibility` `ui` or `both` |
| `GET /agents/{name}/tools`, `GET /agents/{name}/allowed-tools` | Its tools, and its allow patterns |
| `GET /agents/debug/{name}/system-prompt` (admin) | The rendered system prompt |
| `GET /admin/config` (admin) | The loaded configuration, credentials masked (`***`) |

## Troubleshooting

**The agent is missing from the list or the web UI.**
`enabled` is `false` (the default), or misspelt; `visibility` is `private`
(the default); the file is not under an included path, or uses a top-level
`agents:` key; the file has a YAML error (see the log); the API was not
restarted after the agent was added.

**Nothing loads at all.** A validation error in some `agent_config` -- an
unknown key ("Extra inputs are not permitted"), `llm_profile: []`, a
`system_template` that is not `.md`/`.txt`/`.markdown`, invalid `llm_params` --
or a list in an enabled agent that mixes `+`/`!` entries with plain ones. The
error names the agent and the key.

**The agent does not start.** Its primary profile is not under
`llm_system.profiles` (the start log says so), or its `system_template` does
not exist.

**A tool is missing.** The pattern uses the plugin type instead of the
instance name, or a short tool name instead of the full one; MCP tools need
the dot form. Check with `/tools`.

**The template is ignored.** A `system_prompt` wins -- possibly one inherited
through `type:`.

**A sub-agent cannot be started.** See the list under
[Phase filtering](#phase-filtering-in-a-sub-agent-manager): enabled, in
`allowed_agents`, manager allowed by the caller, `visibility` not
`private`, `min_role` met.

## When to write code instead

A YAML agent covers prompt, model, tools, limits and hooks. An agent with its
own `execute_task`, its own tools or state of its own is a plugin with a
`SchemaBasedAgent` subclass; a whole package of agents, prompts and skills
without Python is a config-only plugin. Both: [Plugin Authoring](plugin_authoring.md).

## See also

- [Plugin Authoring](plugin_authoring.md)
- [Plugin Hooks](plugin_hooks.md)
- [Agent Visibility](agent_visibility.md)
- [Deferred tools](deferred_tools.md)
- [Agent architecture](_arch_agent_architecture.md)
