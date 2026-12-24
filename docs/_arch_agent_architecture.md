# Agent Architecture

## Overview

The Agent System provides two base classes for building intelligent agents with MCP (Model Context Protocol) integration:

1. **`Agent`** - Core agent logic for LLM interaction, tool orchestration, and conversation management
2. **`SchemaBasedAgent`** - Extends Agent with automatic `schema.yaml` loading for declarative tool definitions

This architecture follows the **Single Responsibility Principle** and maintains consistency with the existing `SchemaBasedToolServer` pattern used for simpler tools.

## Architecture Diagram

```
ToolServer (base protocol implementation)
│
├─ SchemaBasedToolServer (simple schema-based tools)
│  ├─ DateTimeServer
│  ├─ WebScraperServer
│  ├─ LLMRouterServer
│  └─ ... (other schema-based tools)
│
└─ Agent (core agent logic)
   │
   └─ SchemaBasedAgent (adds schema.yaml loading)
      ├─ BasicAgent
      └─ ... (custom intelligent agents)
```

## Base Classes

### `Agent` - Core Agent Logic

**Location:** `src/agent_system/servers/agent/server.py`, its responsibilities one mixin each in
`src/agent_system/servers/agent/mixins/` (see [Component Structure](#component-structure))

**Purpose:** Provides core functionality for intelligent agents:
- LLM integration (conversation management, streaming)
- Tool orchestration (execution, result handling)
- Hook integration (pre/post message, context optimization)
- Session management (message history, context)
- Error handling and retry logic
- **LLM fallback system** with automatic recovery for rate limits and quota exhaustion

**Use When:**
- Building custom agents with **programmatic tool definitions**
- Tools are dynamic or require runtime configuration
- Complex tool generation logic beyond simple schema files

**Example:**
```python
from agent_system.servers.agent import Agent
from typing import Any, Dict

class CustomAgent(Agent):
    """Agent with programmatically defined tools."""
    
    def get_tools(self) -> list[Dict[str, Any]]:
        """Define tools programmatically."""
        return [
            {
                "name": "custom_tool",
                "description": f"A tool for {self.name}",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "task": {
                            "type": "string",
                            "description": "What the agent should do"
                        }
                    },
                    "required": ["task"]
                }
            }
        ]

    # No handler method: calling any of the agent's tools runs the agent
    # (Agent.call takes the task from `task`, `query` or `prompt`).
```

### `SchemaBasedAgent` - Schema-Based Agent

**Location:** `src/agent_system/servers/agent/schema_based.py`

**Purpose:** Extends Agent with automatic `schema.yaml` loading:
- Loads tool definitions from `schema.yaml` in plugin directory
- Supports Jinja2 template variables (`{{name}}`, etc.)
- Caches loaded schemas for performance
- Follows declarative configuration pattern

**Use When:**
- Building agents with **static, declarative tool definitions**
- Tools don't require runtime generation
- Maintaining consistency with other schema-based plugins
- Simplifying plugin maintenance (tools in YAML, not code)

**Example:**
```python
from agent_system.servers.agent.schema_based import SchemaBasedAgent

class MyAgent(SchemaBasedAgent):
    """Agent with schema.yaml tool definitions."""
    
    # No need to override get_tools() - automatically loaded
    
    async def my_tool(self, arguments: dict) -> str:
        """Handle tool defined in schema.yaml."""
        return f"Result: {arguments['input']}"
```

**Corresponding `schema.yaml`:**
```yaml
tools:
  - name: my_tool
    description: A declarative tool for {{name}}
    inputSchema:
      type: object
      properties:
        input:
          type: string
          description: Tool input
      required: [input]
```

## Pattern Consistency

### SchemaBasedToolServer vs SchemaBasedAgent

Both follow the same pattern but serve different purposes:

| Feature | SchemaBasedToolServer | SchemaBasedAgent |
|---------|---------------------|------------------|
| **Purpose** | Simple tools | Intelligent agents with LLM |
| **Base Class** | `ToolServer` | `Agent` (extends `ToolServer`) |
| **Schema Loading** | `schema.yaml` | `schema.yaml` |
| **Tool Execution** | Direct handlers | Via Agent orchestration |
| **LLM Integration** | No | Yes (core feature) |
| **Use Case** | Utility tools (datetime, scraper) | Agentic workflows (research, coding) |

**Example Comparison:**

```python
# SchemaBasedToolServer - Simple tool
class DateTimeServer(SchemaBasedToolServer):
    async def get_current_time(self, arguments: dict) -> str:
        return datetime.now().isoformat()

# SchemaBasedAgent - Intelligent agent
class ResearchAgent(SchemaBasedAgent):
    async def research(self, arguments: dict) -> str:
        # Agent can use LLM, other tools, hooks, etc.
        context = await self.llm.analyze(arguments['topic'])
        return await self.synthesize_results(context)
```

## When to Use Each Base Class

### Use `Agent` (Core) When:

✅ Tools require **runtime configuration** or dynamic generation  
✅ Complex tool definition logic beyond simple schemas  
✅ Tools depend on agent-specific state or configuration  
✅ Need full control over tool metadata generation  

**Example Scenarios:**
- Tools with dynamically computed descriptions
- Tools that change based on agent configuration
- Tools requiring complex validation logic
- Integration with external tool registries

### Use `SchemaBasedAgent` When:

✅ Tools can be defined **declaratively in YAML**  
✅ Tools are static and don't require runtime generation  
✅ Want to maintain consistency with schema-based plugins  
✅ Simplifying maintenance (non-developers can edit YAML)  

**Example Scenarios:**
- Standard agent tools (research, scraping, analysis)
- Plugins where tools don't change at runtime
- Teams with non-technical contributors editing tools
- Following established plugin patterns

## Implementation Details

### Schema Loading (SchemaBasedToolMixin)

Both `SchemaBasedToolServer` and `SchemaBasedAgent` inherit from `SchemaBasedToolMixin` (built on `SchemaBaseMixin` in `src/agent_system/core/schema_base_mixin.py`), which provides common schema loading functionality:

**Location:** `src/agent_system/tools/schema_mixin.py`

**Features:**
1. **Directory Discovery:** Uses `importlib.util.find_spec()` for robust plugin directory resolution
2. **Schema Loading:** Calls `load_schema_from_dir()` from `plugins.schema_loader`
3. **Template Variables:** Supports `{{name}}` and custom variables via `get_template_vars()`
4. **Caching:** Stores both full schema (`_schema_cache`) and tools (`_tools_cache`)
5. **Generic Call Dispatcher:** Automatically routes tool calls to methods by name
6. **Development Tools:** `clear_schema_cache()`, `get_schema_data()`

**Performance Characteristics:**
- First call: ~10-50ms (file I/O, YAML parsing)
- Subsequent calls: <1ms (cached)
- Template rendering: <1ms per variable

**Architecture:**
```python
# Mixin provides shared functionality
class SchemaBasedToolMixin(SchemaBaseMixin):
    def _init_schema_mixin()        # Initialize caches
    def _get_plugin_directory()      # Robust directory resolution
    def get_template_vars()          # Template variables (overridable)
    def _load_schema()               # Load and cache schema
    def get_tools()                  # Extract tools from schema
    def get_schema_data()            # Access full schema
    def clear_schema_cache()         # Development utility
    def _get_method_name(tool_name)  # Tool → method routing (overridable)
    async def call(tool, params)     # Generic dispatcher

# Used by both:
class SchemaBasedToolServer(SchemaBasedToolMixin, ToolServer):
    pass  # Direct tool name → method mapping

class SchemaBasedAgent(SchemaBasedToolMixin, Agent):
    def _get_method_name(tool_name):
        # Strip agent name prefix: "basic_agent_execute_task" → "execute_task"
        return tool_name.removeprefix(f"{self.name}_")
```

### Automatic Method Routing

The `SchemaBasedToolMixin.call()` dispatcher automatically routes tool calls to methods:

**For SchemaBasedToolServer:**
- Tool: `"search_tweets"` → Method: `search_tweets(params)`
- Direct 1:1 mapping

**For SchemaBasedAgent:**
- Tool: `"basic_agent_execute_task"` → Method: `execute_task(params)`
- Agent name prefix automatically stripped via `_get_method_name()`

**Example:**
```python
# schema.yaml defines tool
tools:
  - name: "{{name}}_execute_task"
    # ...

# Plugin implements method (no "handle_" prefix needed with SchemaBasedToolMixin)
class BasicAgent(SchemaBasedAgent):
    async def execute_task(self, params: dict) -> dict:
        # Automatically called when tool is invoked
        return {"status": "success"}
```

**No Manual Routing Required:**
```python
# ❌ OLD WAY (manual routing - 40 lines of boilerplate)
async def call(self, tool: str, params: dict):
    if tool == f"{self.name}_execute_task":
        return await self.execute_task(params)
    elif tool == f"{self.name}_list_tools":
        return await self.list_tools(params)
    else:
        raise ValueError(f"Unknown tool: {tool}")

# ✅ NEW WAY (automatic routing - 0 boilerplate)
# Just implement the method - SchemaBasedToolMixin.call() handles routing
async def execute_task(self, params: dict):
    return {"status": "success"}
```

## Migration Guide

### Moving from Agent to SchemaBasedAgent

If you have an agent that loads `schema.yaml` manually:

**Before:**
```python
from agent_system.servers.agent import Agent
from agent_system.plugins.schema_loader import load_schema_from_dir
from pathlib import Path
import inspect

class MyAgent(Agent):
    def get_tools(self) -> list[Dict[str, Any]]:
        plugin_dir = Path(inspect.getfile(self.__class__)).parent
        schema = load_schema_from_dir(str(plugin_dir), {"name": self.name})
        return schema.get("tools", [])
```

**After:**
```python
from agent_system.servers.agent.schema_based import SchemaBasedAgent

class MyAgent(SchemaBasedAgent):
    # get_tools() automatically loads schema.yaml
    pass
```

### Moving from SchemaBasedAgent to Agent

If your tools require runtime generation:

**Before:**
```python
from agent_system.servers.agent.schema_based import SchemaBasedAgent

class MyAgent(SchemaBasedAgent):
    pass  # Uses schema.yaml
```

**After:**
```python
from agent_system.servers.agent import Agent

class MyAgent(Agent):
    def get_tools(self) -> list[Dict[str, Any]]:
        # Generate tools programmatically
        tools = []
        for feature in self.config.get("features", []):
            tools.append({
                "name": f"handle_{feature}",
                "description": f"Dynamic tool for {feature}",
                # ...
            })
        return tools
```

## Plugin Configuration

Both agent types use the same plugin configuration:

**`plugin.toml`:**
```toml
[plugin]
name = "my_agent"
version = "1.0.0"
description = "My custom agent"
author = "Your Name"
entrypoint = "plugin:PLUGIN_FACTORY"
type = ["tool-server"]
```

**Plugin configuration in `plugins:` section:**
```yaml
plugins:
  servers:
    research_agent_1:
      type: my_agent
      enabled: true
      model: "gpt-4"
      max_tokens: 2000
```

## Testing

### Testing Agents

Both agent types should be tested similarly:

```python
import pytest
from agent_system.config.models import AgentSystemConfig, ToolServerConfig

@pytest.fixture
def agent(mock_system_config: AgentSystemConfig):
    """Create agent instance for testing."""
    server_config = ToolServerConfig(
        type="my_agent",
        enabled=True,
        config={}
    )
    agent = MyAgent(
        name="test_agent",
        system_config=mock_system_config,
        server_config=server_config,
        registry=None
    )
    return agent

def test_agent_tools(agent: MyAgent):
    """Test agent returns expected tools."""
    tools = agent.get_tools()
    assert len(tools) > 0
    assert tools[0]["name"] == "expected_tool"
```

### Testing Schema Loading

For `SchemaBasedAgent`, verify schema loading:

```python
def test_schema_based_agent_loads_schema(agent: MyAgent):
    """Test schema.yaml is loaded correctly."""
    tools = agent.get_tools()
    assert len(tools) > 0
    
    # First call loads from file
    tools_1 = agent.get_tools()
    
    # Second call uses cache
    tools_2 = agent.get_tools()
    
    assert tools_1 == tools_2

def test_schema_template_variables(agent: MyAgent):
    """Test template variables are replaced."""
    tools = agent.get_tools()
    tool = tools[0]
    
    # Check {{name}} was replaced with agent name
    assert "{{name}}" not in tool["description"]
    assert agent.name in tool["description"]
```

## Best Practices

### 1. Prefer SchemaBasedAgent for Static Tools

Most agents should use `SchemaBasedAgent` for simplicity and consistency:

✅ **DO:**
```python
class ResearchAgent(SchemaBasedAgent):
    """Uses schema.yaml for tool definitions."""
    pass
```

❌ **DON'T:**
```python
class ResearchAgent(Agent):
    def get_tools(self):
        # Manually loading schema.yaml
        return load_schema_from_dir(...)
```

### 2. Document Custom get_tools() Logic

If using `Agent` with custom tool generation, document why:

```python
class DynamicAgent(Agent):
    """Agent with runtime-generated tools.
    
    Uses Agent base class instead of SchemaBasedAgent because:
    - Tools depend on runtime configuration
    - Tool descriptions include dynamic content
    - Tools are generated from external API metadata
    """
    
    def get_tools(self) -> list[Dict[str, Any]]:
        # Complex tool generation...
        pass
```

### 3. Keep schema.yaml Simple

For `SchemaBasedAgent`, keep `schema.yaml` declarative:

✅ **DO:**
```yaml
tools:
  - name: research
    description: Research a topic using {{name}}
    inputSchema:
      type: object
      properties:
        topic:
          type: string
```

❌ **DON'T:**
```yaml
tools:
  # Avoid complex logic that should be in code
  - name: "{{conditional_tool_name}}"  # Runtime conditionals
    description: "{{complex_computed_description}}"  # Complex computations
```

### 4. Test Both Tool Loading and Execution

```python
def test_agent_full_workflow(agent: MyAgent):
    """Test complete agent workflow."""
    # 1. Verify tools load
    tools = agent.get_tools()
    assert len(tools) > 0
    
    # 2. Verify handler exists
    assert hasattr(agent, "my_tool")
    
    # 3. Test execution
    result = await agent.my_tool({"input": "test"})
    assert result is not None
```

## Troubleshooting

### Schema Not Loading

**Problem:** `SchemaBasedAgent.get_tools()` returns empty list

**Solutions:**
1. Verify `schema.yaml` exists in plugin directory
2. Check YAML syntax is valid (use YAML validator)
3. Check logs for schema loading errors
4. Verify plugin directory structure:
   ```
   src/plugins/my_agent/
   ├── server.py
   ├── schema.yaml  ← Must exist
   └── plugin.toml
   ```

### Template Variables Not Replaced

**Problem:** Tool descriptions contain `{{name}}` literally

**Solutions:**
1. Verify `schema_loader.load_schema_from_dir()` receives template context
2. Check template variables are properly formatted: `{{variable}}` not `{variable}`
3. Verify available variables: `name`, `description`, etc.

### Tools Not Found by LLM

**Problem:** LLM claims tool doesn't exist, but `get_tools()` returns it

**Solutions:**
1. Verify tool handler method exists: the tool name without the `{name}_` prefix (`_get_method_name()`)
2. Check method signature: `async def my_tool(self, arguments: dict) -> str`
3. Verify tool name matches exactly (case-sensitive)
4. Check agent is registered in plugin system

## Summary

The Agent System's two-tier architecture provides flexibility while maintaining simplicity:

- **`Agent`** → Full control, programmatic tools, complex logic
- **`SchemaBasedAgent`** → Declarative, YAML-based, simple maintenance

Choose based on your needs:
- **90% of agents** → Use `SchemaBasedAgent` (declarative, simple)
- **10% of agents** → Use `Agent` (dynamic tools, complex logic)

Both integrate seamlessly with the Agent System's LLM, hooks, and plugin infrastructure.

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
├── tool_discovery.py (tool enumeration & discovery-stage filtering)
├── tool_schema_builder.py (tool schema generation + THE shared pattern matchers)
├── loop_detection.py (tool-call loop detection, per-request)
├── escalation.py (stuck-triggered auto-escalation to advanced profile)
└── result_utils.py (result extraction & formatting)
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
- `get_tools()` - Define your agent's tools
- `call(tool, params)` - Handle tool execution

The component architecture is transparent to plugin developers.
