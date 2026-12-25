# Agent Architecture

## Overview

Two base classes for agents:

1. **`Agent`** — the agent itself: LLM calls, tool calls, sessions, hooks.
2. **`SchemaBasedAgent`** — an `Agent` whose tools are declared in the plugin's `schema.yaml`. This is the
   one to build on.

```
ToolServer                    tools/base.py
├─ SchemaBasedToolServer      tools/schema_based.py: a tool server without an LLM
└─ Agent                      servers/agent/server.py: one tool, itself
   └─ SchemaBasedAgent        servers/agent/schema_based.py: the tools of its schema.yaml
      └─ BasicAgent           plugins/basic_agent
```

Most agents need no class of their own: an agent YAML with `type: basic_agent`
([config_based_agents.md](config_based_agents.md)) sets the prompt, the models and the tools. A class is for an agent
whose own tools do more than run a task. How to write the plugin around it, step by step:
[plugin_authoring.md](plugin_authoring.md#agent-based-plugins).

## Base Classes

### `Agent`

`src/agent_system/servers/agent/server.py`, its responsibilities one mixin each in
`src/agent_system/servers/agent/mixins/` (see [Component Structure](#component-structure)): the conversation with the
LLM and its fallback chain, the tool calls, the hooks around both, the session with its history, cancelling.

As a tool, an `Agent` is one tool named after the instance. Its `call()` takes the task from `task`, `query` or
`prompt`, runs the agent on a session of its own below the caller's, and answers with the result.

### `SchemaBasedAgent`

`src/agent_system/servers/agent/schema_based.py`. Its tools are those of the `schema.yaml` beside the module that
defines the class; a call goes to the method of the tool's name without the `{name}_` prefix.

`schema.yaml`:

```yaml
tools:
  - type: function
    function:
      name: "{{ name }}_count_words"
      description: "Count the words of a text for {{ name }}"
      parameters:
        type: object
        properties:
          text:
            type: string
            description: "The text"
        required: ["text"]
        additionalProperties: false
```

`server.py`:

```python
from agent_system.servers.agent.schema_based import SchemaBasedAgent


class WordAgent(SchemaBasedAgent):
    async def count_words(self, params: dict) -> dict:
        """Tool "{name}_count_words"."""
        return {"status": "success", "words": len(params["text"].split())}
```

A tool that runs the agent takes its session from `tool_session()` and reads the run with `collect_outcome()`; the
example is in [plugin_authoring.md](plugin_authoring.md#creating-an-agent-plugin).

## When to Use Each Base Class

| | Base class |
|---|---|
| Another prompt, other models, other tools | none: an agent YAML with `type: basic_agent` |
| Tools that can be written down | `SchemaBasedAgent` |
| Tools known only at run time (one per entry of a remote catalogue) | `Agent`, with `list_tools()` and `call()` overridden |
| Tools, but no LLM loop | `SchemaBasedToolServer`, no agent |

## Implementation Details

### Schema Loading

`SchemaBasedToolServer` and `SchemaBasedAgent` share `SchemaBasedToolMixin` (`tools/schema_mixin.py`), built on
`SchemaBaseMixin` (`core/schema_base_mixin.py`):

- The directory is that of the module the class is defined in.
- `schema.yaml` is rendered as a Jinja template with the values of `get_template_vars()`: `name`, for an agent also
  `llm_profiles` and `has_advanced`. A plugin adds its own by overriding the method.
- The file is read once per instance. `clear_schema_cache()` makes the next access read it again; a config reload does
  that for an agent, whose template can depend on its config.
- A missing or broken `schema.yaml` raises `RuntimeError`.

### Tool Calls

`SchemaBasedToolMixin.call()` finds the method (`_get_method_name()`):

| Tool name | Method |
|---|---|
| `{name}_count_words` | `count_words(params)` |
| `count_words` | `count_words(params)` |
| `{name}` | `execute(params)`; of an agent `Agent.call()`, which runs a task |

A method whose name begins with `_` is no tool. The method may be sync or async and gets the arguments as one dict; the
runtime adds `_session_id`, `_user_id`, `_request_id` and `_status`.

## Plugin Configuration

An instance is an entry under `plugins.servers`; what concerns the agent stands in `agent_config`:

```yaml
plugins:
  servers:
    word_agent:
      type: my_agent          # `name` in plugin.toml
      enabled: true
      description: "Counts words"
      agent_config:
        llm_profile: ["fast", "fallback"]
        tools:
          allowed: ["file_ops/*"]
```

## Testing

An `Agent` needs an `agent_config` and an LLM profile that exists. A fake key is enough as long as the test replaces
the client before a run:

```python
import pytest

from agent_system.config.models import (
    AgentConfig, AgentSystemConfig, LLMModelConfig, LLMProfile, LLMSystemConfig, ToolServerConfig)
from agent_system.tools.base import ToolServerRegistry


@pytest.fixture
def agent():
    system = AgentSystemConfig(llm_system=LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
        profiles={"normal": LLMProfile(model_ref="m")},
        default_profile="normal"))
    entry = ToolServerConfig(type="my_agent", enabled=True, agent_config=AgentConfig(llm_profile="normal"))
    return WordAgent("words", system, entry, ToolServerRegistry())


async def test_the_words_are_counted(agent):
    assert [tool.name for tool in await agent.list_tools()] == ["words_count_words"]
    answer = await agent.call("words_count_words", {"text": "one two"})
    assert answer == {"status": "success", "words": 2}
```

Call the tool by its name through `call()`, not the method: only that covers the schema's name and the routing.

## Troubleshooting

**"Failed to load schema for …"** — no `schema.yaml` beside the module of the class, a Jinja error, or broken YAML; the
message ends with the reason.

**A template variable is empty in the schema** — `get_template_vars()` does not name it; Jinja renders an unknown one as
nothing.

**The model does not see the tool** — the server is not enabled, the agent's `tools.allowed` does not name it (a pattern
that matches nothing is logged once as a warning), `tools.blocked` does, or another server offers a tool of the same
name (logged once; a plugin's tool stays before an external one, otherwise the first).

**"Tool '…' not found"** — the class has no method of the tool's name without the `{name}_` prefix.

---

## LLM Fallback and Blocks

If an LLM fails, the agent continues on the next profile in its chain.
Whether an LLM is **blocked** belongs to the LLM, not to the agent: the
block applies to every agent in the process (`src/agent_system/llm/model_health.py`).

### Configuration

Fallbacks are given as a **chain** directly in `llm_profile` (since 2026-07:
list = `[primary, fallback1, fallback2, ...]`; the removed key
`llm_profile_fallbacks` aborts config loading):

```yaml
my_agent:
  type: basic_agent
  agent_config:
    llm_profile: ["gemini", "openai", "anthropic"]   # primary + fallback chain
    llm_profile_advanced: ["gpt-large", "claude"]    # optional: advanced chain (use_advanced_model / auto-escalation)
    fallback_recovery_seconds: 1800                  # longest block this agent sets (default: 3600)
    network_outage_seconds: 600                      # longest wait for the network when no LLM answers (default: 1800)
```

Full chain semantics (advanced chain, `llm_params`, migration script
`scripts/migrate_llm_profiles.py`): `docs/basic_agent_llm_profiles.md`.

### What Triggers a Block, and What Does Not

| Error | Block on the LLM (for all agents) | This request |
|---|---|---|
| `LLMRateLimitError` (429) | 60 s, doubled on each further failure up to `fallback_recovery_seconds`; the provider's `retry_after` is the lower bound | first **the same client once more after `rate_limit_retry_seconds`** (model entry, default 5 s; once per client and step) — not when a block on the model is running, when the provider's `retry_after` is longer, or when the client already waited and asked again on its own (`LLMRateLimitError.retried`: `openai_httpx`, the OpenAI SDK route); a block set during the wait is honoured. Then the block and the next profile in the chain |
| `LLMQuotaExhaustedError` | immediately `fallback_recovery_seconds` | next profile in the chain |
| HTTP 401/402/403/404 | immediately `fallback_recovery_seconds` | next profile; if the base had failed, it becomes the base of the run |
| 5xx, connection errors, any other 4xx (400/408/409/413/422 …) | none | next profile; if the base had failed, it becomes the base of the run |
| no LLM of the step's chain could be reached at all (the connect timed out or found no route, a name that does not resolve; a refused connection, a read timeout, a broken stream or any HTTP answer is an endpoint that was there and does not count; a coding CLI's run that failed without saying why counts neither way, one that says it did not reach its API counts as the error it names) | none | most likely the network: the step waits (10 s, doubling up to 2 min) and asks again from the base the round started on, as long as `network_outage_seconds` (agent config, default 1800, counted from the first failed call of the outage, calls included; an answer ends it; 0 = the run ends at once) has not passed. While other runs of the process find the network gone -- since the last answer of any run, they could not reach at least two different hosts, the latest within 10 min (`llm/network_state.py`; a run's own failures do not count for itself, so a single run behind a firewall still ends) -- the budget does not run, a chain that cannot tell (coding CLIs) waits as well, and a sub-agent `wait` does not time out; a run's budget stands still for at most a day, then runs again. A cancel ends the wait |
| Error in the response body (HTTP 200 with `error`) | none | first **the same model once** (per model and step; a gateway hiccup rarely hits twice), then the next profile; a content filter (`content_filter`, `content_filter_<native>`) switches immediately, because the same model would block the same text again, as does an error its client marks with `retried` (it has already retried with backoff itself). If the base had failed, the profile becomes the base of the run — not after a content filter: it refused one answer, not the model, so only this step moves and the next asks the base again. The filter's error carries the provider's reason when its client hands one (result key `refusal`: category, explanation, native reason); once the chain is exhausted, the run ends with an `error` event |
| no local file descriptors left (EMFILE) | none | no switch, error |

**A burst is one failure.** A 429 on a call that started before the block
was set does not double it: seven requests in flight when the minute window
closes block for 60 s, not for an hour. If such a straggler arrives only after
the block has expired (the clients retry a 429 themselves before reporting
it), it blocks nothing at all — otherwise it would ruin a probe that the LLM
has just passed as healthy. A `fallback_recovery_seconds` of 0 blocks nothing. **No block shortens a longer one that is still running** — an agent with a
short `fallback_recovery_seconds` does not cut another agent's quota block
down to its own.

The key of an LLM is the client's **(endpoint, key, model)**:
- The endpoint is the `base_url`; a client without one (SDK clients, batch
  client) is its own endpoint, named after its class — a batch quota is not
  the sync quota of the same model.
- The key is a fingerprint of the API key (never the key itself): a rejected
  or exhausted key says nothing about another one.
- Two profiles with the same model at the same URL with the same key are
  one LLM, regardless of which client class they use. Clients without their
  own URL (SDK, batch) are one endpoint per class, regardless of which server
  they reach.

Provider routing is not part of it — a 429 from an OpenRouter backend
also blocks the model for a profile with different routing.

### How a Step Chooses Its LLM

Before each step, **before** the pre-LLM hooks:

1. If the escalation window is open and the advanced LLM is free, the
   step runs on it. If it is blocked, this step counts as not escalated
   (the window stays open) and the procedure continues with 2.
2. The desired LLM is then the request's override (`--llm`, selection in the
   chat), otherwise the base of the run. If that LLM is free, the step runs on
   it.
3. Otherwise it runs on the first free profile in the chain.
4. If none is free, it runs on the desired one anyway — a blocked LLM
   is better than none.

If the call fails, the step tries the remaining profiles in the chain —
free ones first, then blocked ones, each once. The base of the run is included
if the step did not run on it: as the **first** member after a failed
escalation (the advanced model says nothing about the base), as the **last**
after a failed detour around a blocked base. This way the run does not abort
as long as an LLM is left.

An explicit choice is **not** an exception: a blocked LLM stays
blocked, even if it is chosen in the chat. Another, free LLM, on the other
hand, runs immediately — one LLM's block does not hold it up.

If the hooks take long while a block is set or lifted, the step chooses again
afterwards (`model_health.version`). A model switch leaves the reasoning
artifacts in the history: each client sends only what its own model wrote
(`produced_by_another_model` in `utils/reasoning_artifacts.py`, the block's
model on the Responses route, `thinking_model` on Anthropic). A switch back
finds the first model's chain again.

### Lifting a Block

- **A response lifts the block for everyone** — provided the call started after
  the block was set. A response to an older call says nothing about the LLM
  afterwards.
- **After expiry** exactly one request probes the LLM; the others keep
  treating it as blocked until the probe answers (lift) or fails with a
  blocking error (new block: twice as long for a 429, `fallback_recovery_seconds`
  again for quota or a rejected key). If the probe ends without a verdict (5xx,
  abort), the LLM is free for the next request after 120 s;
  asking again from the same request does not extend this period (after
it expires the probe is reassigned to whoever asks first). If the request picks a different LLM after the
  hooks, it returns the probe immediately. This keeps twenty agents from
  running into the same 429 at once.

### Limits

- **Per process.** The job workers of a further plugin root are separate
  processes with their own blocks; what the API blocks does not reach them.
- **All members tried and the call fails:** the error of the last attempt goes
  to the caller (for an error in the response body: an `error` event).

### Status Messages

```json
{
  "type": "progress",
  "message": "Rate limit hit, switching to openai, retry in 60s",
  "meta": {"step": 3, "fallback": "openai", "blocked_seconds": 60.0}
}
```

A step that runs around a blocked LLM reports itself as
`Calling LLM (openai:fallback)`. In the log:

- `LLM <model> blocked for 60s for every agent (rate limit hit, seen by <agent>)`
- `[<agent>] LLM <model> is blocked for 42s more; this step runs on openai`
- `LLM <model> answers again: unblocked for every agent`

---

## Stuck Runs

### Repeated Tool Calls

`servers/agent/loop_detection.py`, one detector per run, set with `agent_config.loop_detection`:

| Key | Default | Effect |
|---|---|---|
| `exact_match_threshold` | 3 | The same call this many times in a row: the model gets a note |
| `block_after_threshold` | 5 | From this many on the call is not run; the model reads the reason in place of a result |
| `sequence_threshold` | 2 | A series of two to four calls repeated this many times: a note |
| `history_size` | 20 | How many calls are compared; made longer when a threshold needs more |
| `enabled` | true | |

What counts is how often the model *asked*. It sees no result before its answer is complete, so identical calls side by
side in one answer (variants of an image) are one question; more than `block_after_threshold` of them in one answer are
not run either. The same tool with other arguments always runs. A tool with `status_query` in its schema repeats only
while its answer stays the same too.

### Repeated Thinking

`servers/agent/reasoning_loop.py`. A reasoning model can go round in circles while it thinks and use up its whole output
limit that way. The detector reads the thinking as it is streamed and measures the share of repeated pieces in a sliding
window. Past `agent_config.reasoning_loop.repetition_threshold` the call is aborted and the same model is asked once
more, unwatched for the rest of the step: nothing is wrong with the model or the request, the sampling was unlucky.

**Why not a limit on time or tokens.** Of about 4,900 stored runs the two longest were healthy: they thought for over
half an hour and then answered correctly.

**The short window** (20,000 characters, every 10,000; pieces of 60 characters, one every 10):

| | Share of repeated pieces |
|---|---|
| worst window of a healthy run | 0.19 |
| the two stuck runs | 0.90 and 0.95 |
| made-up plan, one number varies | 0.39 |
| made-up sections, the title varies | 0.51 |
| long fixed text, short varying end | 0.59 |

The default threshold of 0.5 sits in the gap between the first two rows. The made-up texts show why it must not go down
towards 0.3. It has to be a window: over the whole text so far the healthy first half hides the loop.

The distance between two pieces decides which loops can be seen: pieces match only where their distance is a multiple of
the loop's period. With 1 healthy runs reach 0.55, which leaves no room for a threshold; with 30 the weaker stuck run
falls to 0.69, and a period above some 330 characters can disappear.

**The long window** (200,000 characters, every 50,000). A window sees a period only when it is longer:
the score cannot exceed `(window - period) / window`. Of nine stored loops with periods of 2,000 to 16,500 characters the
short window finds none, the long one seven. It does not replace the short one: a window judges only once it is full, and
the short one has found its loop long before.

Its threshold is not calibrated: only eight healthy runs were long enough to fill it (worst score 0.043). A text from a
template of which a quarter to a third varies scores below 0.5 in the short window and 0.91 in the long one. A false
alarm costs one discarded call per client and step.

**What it does not see.** It gets what a client emits as `thinking_delta`. For OpenAI (Responses) and Gemini that is a
summary of the thinking, a kind of text the threshold was not measured on. A batch request streams nothing, so nothing
is watched there.

---

## Internal Component Architecture (Oct 2025 Refactoring)

The `Agent` class has been refactored into a modular component-based architecture for better maintainability and testability. This section documents the internal components (for developers working on the agent system itself).

### Component Structure

```
src/agent_system/servers/agent/
├── server.py (Agent: constructor, config reload, ToolServer interface; re-exports the module-level API)
├── refusals.py (the error_types a run or a call as a tool is refused with: SESSION_LOCKED, AGENT_ROLE_GATE, ...)
├── mixins/ (Agent's responsibilities, one mixin each)
│   ├── run.py (run_events, the run's entry; _run_events, which drives the three phases; session presence)
│   ├── run_phases.py (Phase 1 _initialize_request_and_conversation, Phase 3 _finalize_request; ConversationContext)
│   ├── llm_loop/ (Phase 2: the step loop, one mixin per part of a step, gathered by LLMLoopMixin)
│   │   ├── loop.py (_execute_llm_loop: the run's setup and its steps; _run_step, the order of a step's phases)
│   │   ├── state.py (LoopState: what lives across the steps; StepState: one step; StepEnd)
│   │   ├── step.py (the phases around the call: open the step, pre-/post-LLM hooks, the answer, an empty answer)
│   │   ├── step_llm.py (which LLM answers the step: pick, re-pick after the hooks, the next fallback)
│   │   ├── fallback.py (the call with its retries: what each error means, blocks, fallback switches)
│   │   ├── llm_call.py (_call_llm_with_streaming: the streaming and the polled path of one call)
│   │   ├── answer.py (an answer without tool calls: continue, or the final answer)
│   │   └── tool_step.py (an answer with tool calls: loop detection, the tools, the history after them)
│   ├── llm_selection.py (fallback, escalation and caller clients; stuck escalator, tool-call loop detector)
│   ├── prompts.py (system prompt rendering; step-budget, output-cap and structured-output notes)
│   ├── usable_tools.py (tool discovery, the LLM schemas, programmatic dispatch_tool_call)
│   ├── live_state.py (cancel, mid-run messages, the per-session live state readers see)
│   ├── persistence.py (tracker and disk saves of a session, checkpoint loop)
│   ├── tool_session.py (the session an agent called as a tool runs on, tool_session_id)
│   └── access.py (role gate metadata.min_role, the user a session is held for)
├── schema_based.py (SchemaBasedAgent - schema.yaml tool loading)
├── components/
│   ├── session_tracking.py (SessionTracker: messages, metadata and late messages of one agent's sessions)
│   ├── session_locks.py (the session lock, a mixin of the tracker: one run or one short write per session)
│   ├── session_tree.py (the sessions of every agent's tracker together: which run below which, who runs one)
│   ├── request_manager.py (request lifecycle & cancellation)
│   ├── hook_integration.py (hook execution at all lifecycle points, LLM transport hooks)
│   ├── tool_integration.py (which plugin and external servers the agent has, external tool schemas)
│   ├── tool_execution.py (the tool calls of one step: checked, parallel, cancellable, streaming)
│   ├── tool_invocation.py (one tool call on its server: plugin or external MCP, its tool message)
│   ├── tool_call_contract.py (runtime params, result conventions, ToolDispatchError)
│   ├── tool_scope.py (the tools a run may call, narrower than the agent's allowlist)
│   ├── tool_bindings.py (parameters a run's tool calls are held to)
│   ├── data_notice.py (what a result says about itself: content from outside, role markers)
│   ├── server_resolution.py (shared server/tool-name resolution building blocks)
│   ├── waiting.py (awaiting a task of the run while its status events go on)
│   └── status_forwarding.py (status event streaming)
├── prompt_strategies.py (prompt rendering, strategy pattern)
├── tool_discovery.py (the servers and external tools an agent may see)
├── tool_schema_builder.py (tool schema generation + the pattern matchers)
├── loop_detection.py (tool-call loop detection, per-request)
├── escalation.py (stuck-triggered auto-escalation to advanced profile)
└── result_utils.py (a run read to its end: collect_outcome, collect_final_result)
```

### Mixins of `Agent`

`Agent` (`server.py`) is `class Agent(RunMixin, RunPhasesMixin, LLMLoopMixin, LLMSelectionMixin,
PromptsMixin, UsableToolsMixin, LiveStateMixin, PersistenceMixin, ToolSessionMixin, AccessMixin,
ToolServer)`. The split is by responsibility, and it is mixins rather than components on purpose:
every method is part of the class's contract -- subclasses override them (stategraph's `MachineAgent`
overrides `run_events` and `call`), plugins call private ones (`BasicAgent` calls
`_list_usable_tools_with_details`, the sub-agent manager `_presence_hold`), tests patch them on the class
or the instance -- and they all work on the instance state `Agent.__init__` sets up. Each method keeps its
name and is found on `Agent` as before; the module-level API (`SESSION_LOCKED`, `refused_before_the_run`,
`tool_session_id`, `TOOL_SESSION_ID_MAX`, `ConversationContext`, `FORMAT_NOTE` ...) is still imported from
`servers/agent/server.py`.

A mixin never imports `server.py` at run time; its methods annotate `self` as `Agent` for the type
checker only, and its docstring names the attributes of `Agent.__init__` it relies on. A module-level
name a mixin looks up is patched in that mixin's module: `status_scope` in `mixins/run.py`,
`_REASONING_PROGRESS_TICK` in `mixins/llm_loop/llm_call.py`.

The step loop (`mixins/llm_loop/`) is a sequence of phases, each a method taking the run's state
(`LoopState`) and the step's (`StepState`). What belongs to the request lives on those state objects,
never on the agent, which serves concurrent requests. A phase that ends a step early sets
`StepState.end` (`StepEnd.NEXT_STEP` or `StepEnd.RUN`), and `_run_step` runs no further phase of it.
The entry points stay `_execute_llm_loop` and `_call_llm_with_streaming`.

### Core Components

#### 1. SessionTracker (`session_tracking.py`)
**Purpose:** Manages session lifecycle and message history of one agent

**Key Methods:**
- `append_user_message(request_id, content)` - Append message to active request; refused until the run has its session
- `append_to_session(session_id, content)` - Append to persisted session
- `drain_appended_messages(request_id, messages)` - Consume pending messages
- `get/set_session_messages(session_id)` - Session history access
- `has_session(session_id)` - Check session existence
- `discard_session(session_id)` - Forget a session; one a run still has goes once that run lets go
- `get_all_session_ids()` - List all sessions
- `acquire_session_lock(session_id, request_id)` / `release_session_lock(...)` - the session lock
  (`session_locks.py`)

**Manages:**
- `_sessions: Dict[str, List[ChatMessage]]` - Session message history
- `_request_to_session: Dict[str, str]` - Request-to-session mapping
- `_active_requests[request_id]["appended"]` - Pending message queue

**One run per session, whichever agent.** Each agent has a tracker of its own, and a session can be run by any of
them. A run asks the trackers of all agents (`session_tree.run_holding`) before it takes the lock in its own:
otherwise two agents would work on one history, and the one that saves last would erase the other's turn. A run
refused for it is told which request has the session. Short writes (an append, a clear) exclude each other and the
runs only within one agent's tracker. The lock holds for one process; the store's ownership covers several.

#### 2. AgentRequestManager (`request_manager.py`)
**Purpose:** Manages active request lifecycle and cancellation

**Key Methods:**
- `cancel_request(request_id)` - Cancel active request
- `is_cancelled(request_id)` - Check cancellation status
- `register_active_request(request_id, request_entry)` - Register new request
- `unregister_active_request(request_id)` - Clean up completed request
- `get_active_requests()` - List active request IDs

**Manages:**
- `_active_requests: Dict[str, Dict]` - Active request registry (shared with SessionTracker)

### Component Coordination

Both components share the same `_active_requests` dictionary reference for consistency:

```python
# In Agent.__init__:
self._request_manager = AgentRequestManager(self.name)
self._session_tracker = SessionTracker(self._request_manager._active_requests)
```

This enables:
- SessionTracker to check if requests are active before appending messages
- Consistent request lifecycle tracking across both components
- No synchronization issues between components

### Usage in Agent Code

**Service Layer (session_service.py):**
```python
# OLD (direct access - removed):
agent._sessions[session_id] = messages
async with agent._request_lock:
    if session_id in agent._sessions:
        del agent._sessions[session_id]

# NEW (component API):
agent._session_tracker.set_session_messages(session_id, messages)
agent._session_tracker.discard_session(session_id)
```

**Request Management:**
```python
# OLD (direct access - removed):
async with agent._request_lock:
    agent._active_requests[request_id]["cancel"].set()

# NEW (component API):
await agent._request_manager.cancel_request(request_id)
if agent._request_manager.is_cancelled(request_id):
    # Handle cancellation
```

### Benefits of Component Architecture

✅ **Encapsulation:** Internal dictionaries not exposed directly  
✅ **Testability:** Components can be tested in isolation  
✅ **Maintainability:** Clear single responsibility per component  
✅ **Extensibility:** Easy to add monitoring/metrics/hooks per component  
✅ **Type Safety:** Component methods provide better type hints than dict access

### For Plugin Developers

**You don't need to know about these internal components!** They're implementation details of the `Agent` base class. Just use the public Agent API:

- `run_events(task, session_id, ...)` - Execute agent task
- `cancel_request(request_id)` - Cancel active request  
- `call(tool, params)` - Run one of the agent's tools

The component architecture is transparent to plugin developers.
