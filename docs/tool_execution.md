# Tool Execution System

Tool execution is a central part of the AgentSystem. It enables agents to use both internal plugin tools and tools of external MCP servers, and to manage their execution.

## Overview

The tool execution system comprises several components:

1. **Tool Discovery** - Detection of available tools
2. **Tool Filtering** - Application of access restrictions
3. **Tool Execution** - Parallel and sequential execution
4. **Status Management** - Status updates during execution
5. **Error Handling** - Handling of errors and aborts

## Architektur

### Main Components

```
┌─────────────────────────────────────────────────────────────┐
│                        Agent Server                          │
│  ┌───────────────────────────────────────────────────────┐  │
│  │         ToolIntegrationManager                         │  │
│  │  - Tool Discovery                                     │  │
│  │  - Schema Building                                    │  │
│  │  - External Server Integration                        │  │
│  └───────────────────────────────────────────────────────┘  │
│  ┌───────────────────────────────────────────────────────┐  │
│  │         ToolExecutionManager                          │  │
│  │  - Parallel Execution                                 │  │
│  │  - Cancellation Support                               │  │
│  │  - Error Handling                                     │  │
│  └───────────────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────────────┘
         │                                    │
         ▼                                    ▼
┌──────────────────┐              ┌──────────────────────┐
│  Plugin Tools    │              │  External Tools  │
│  (Internal)      │              │  (Remote Servers)    │
└──────────────────┘              └──────────────────────┘
```

## Tool Discovery

### 1. Tool Sources

The system collects tools from various sources:

#### Plugin Tools (Internal)
```python
# From the plugin registry
plugin_tools = await tool_integration.plugin_registry.get_all_tools()
```

Examples:
- `todo` - Task list
- `tavily_search` - Web search
- `datetime` - Date and time

#### External MCP Tools
```python
# From external MCP servers (key "external_servers")
all_tools = await tool_integration.list_all_tools()
external_tools = all_tools["external_servers"]
```

Examples:
- `context7.resolve-library-id` - Library ID resolution
- `context7.get-library-docs` - Retrieve documentation
- `memory.create_entities` - Create knowledge graph entities

#### Agent-Owned Tools
```python
# Tools defined by the agent itself
own_tools = agent.get_tools()
```

Examples:
- `basic_agent_execute_task` - Task execution (BasicAgent)
- `sysadmin_agent_execute_task` - SSH-based task execution (SysAdminAgent)

### 2. Tool Schema Generation

Tools are converted into OpenAI-compatible schemas:

```python
async def build_tool_schemas(available_tools: List[str]) -> tuple[List[Dict], Dict[str, str]]:
    """Build OpenAI-compatible tool schemas and name mappings."""
    tools_schema: List[Dict] = []
    tool_name_mapping = {}  # Maps OpenAI names to original names
    
    for tool_name in available_tools:
        if "." in tool_name:
            # External tool: context7.resolve-library-id
            schema = {
                "type": "function",
                "function": {
                    "name": "context7_resolve_library_id",  # OpenAI-compatible
                    "description": "[context7] Resolve library ID",
                    "parameters": {...}
                }
            }
            tool_name_mapping["context7_resolve_library_id"] = "context7.resolve-library-id"
        else:
            # Internal tool
            schema = {...}
    
    return tools_schema, tool_name_mapping
```

### 3. Tool Filtering

Tools are filtered via `agent_config.tools.allowed` and `agent_config.tools.blocked`, in two stages (`servers/agent/tool_schema_builder.py`): during discovery `server_matches_patterns` selects the servers or external dotted tools; after expansion into individual tools the tool filter decides; `blocked` is then applied to the individual tools. Patterns: `*`, `server/*`, `server/tool`, exact name, `ext.*` for external servers, otherwise fnmatch globs. An empty `allowed` list means: nothing allowed. An `allowed` pattern that matches no tool (a typo, a tool named without its instance prefix -- `tally/count` for `tally/tally_count` -- or a server that is not enabled) is logged once per agent and pattern when the agent's tools are first built: a warning with the likely meant name, or an INFO line if its servers are configured but disabled; a pattern for an enabled external MCP server is not judged (it may connect only on demand).

Capitals count in every pattern: in both lists, in a tool scope, a tool binding and an approval rule. One that would match a tool if they did not (`Terminal/*`) is logged once as a warning, with the tool it probably means.

The model calls a tool by its name alone, so of two tools of one name it is offered one: the plugin's before the one of an external server, otherwise the first. The other is logged once as a warning.

#### Example Configuration
```yaml
# config/agents/<name>.yaml
plugins:
  servers:
    research_agent:
      agent_config:
        tools:
          allowed:
            - "tavily_search/*"  # All tavily_search tools
            - "context7.*"     # All tools of the external server context7
          blocked:
            - "context7.dangerous"
```

### 4. Custom Tool Descriptions

Server instances can override the descriptions of their own tools. `self_tool_descriptions` is set on the server entry (not in `agent_config`) and is applied in `ToolServer._apply_custom_tool_descriptions` (`tools/base.py`); entries for non-existent tools are skipped with a warning.

```python
def _apply_custom_tool_descriptions(self, tools_schema: List[dict]) -> None:
    """Apply custom self tool descriptions from tool server configuration."""
    self_tool_descriptions = getattr(self.server_config, 'self_tool_descriptions', None)
    if not self_tool_descriptions:
        return
    for tool_name, new_desc in self_tool_descriptions.items():
        # unknown tool_name -> logger.warning, skip
        ...  # tool_schema["function"]["description"] = new_desc
```

#### Example
```yaml
# config/agents/sysadmin_agent.yaml
plugins:
  servers:
    sysadmin_agent:
      type: multi_turn_agent
      self_tool_descriptions:
        sysadmin_agent_execute_task: >
          Execute administrative tasks on remote systems via SSH.
          This tool has access to production servers and should be
          used with caution.
```

## Tool Execution

Three modules in `servers/agent/components/` share the work:

- `tool_execution.py` -- `ToolExecutionManager`: runs the calls of one step in
  phases (check the calls, pre_tool_call hooks and bindings in call order, start, stream
  status until all are done, post_tool_call hooks and the answers in call
  order), each call under the cancellation system.
- `tool_invocation.py` -- `ToolInvoker`: runs a single call on its server
  (external MCP server, or plugin / config agent / the agent's own tool) and
  turns its answer into the tool message; also the bare call behind
  `Agent.call_tool`.
- `tool_call_contract.py` -- the rules every tool call follows: the runtime
  params (`drop_runtime_params`, `inject_runtime_params`), the result
  conventions (`tool_result_is_error`, `tool_message_never_ran`,
  `pop_multimodal_content`), `ToolDispatchError` and the error messages the
  model reads. `tool_execution` re-exports the names other modules import
  from it.

### 1. The calls of one step

`ToolExecutionManager.execute_tools_streaming` is an async generator. It gets the model's calls, `tool_name_mapping`
(what the model was offered: the name in its tool list -> the server, for an external tool `<server>.<tool>`), the
step, and the request, session and user id, and runs these phases:

1. `_check_calls` -- each call in turn; one that cannot run is answered at once and reaches no hook:
   - The arguments are parsed (`utils.json_utils.parse_tool_arguments`). Broken JSON is not repaired
     (`JSONParseError`).
   - Keys that belong to the framework are dropped (`drop_runtime_params`): every `_` key and, for a tool of this
     process, `request_id`/`requestId`. For an external tool a `request_id` is a parameter of its own and stays.
   - `intercept` may answer the call itself: `tool_search`, and a deferred tool not loaded yet
     (`docs/deferred_tools.md`).
   - A name the model was not offered is answered with `ToolNotFoundError`. That includes the bare name of a server:
     it would reach the server past the patterns written for its tools. If the name can only mean one tool of the
     list, the answer names it.
   - A tool outside the run's scope is refused (`tool_scope.py`).
   - The arguments are brought into the types the tool declares (`utils.params.typed_params`), see below.
2. `_settle_calls_in_call_order` -- one call after the other, before any of them starts: the `pre_tool_call` hooks,
   then the run's bindings (`tool_bindings.py`). The bindings come last, so no hook can ask for another value.
3. `_start_calls` -- each remaining call as a task of its own, under a request id of its own (see
   [Parallel Execution](#parallel-execution)).
4. `_stream_until_done` -- waits for the tasks and passes the run's status events on meanwhile.
5. `_answer_in_call_order` -- the `post_tool_call` hooks, only for calls that started, and the answers sorted into
   the order of the calls (Gemini refuses any other).

It yields:

```python
{"type": "status", "event": {...}}         # while hooks and tools run
{"type": "tool_events", "events": [...]}   # tool_call, tool_result, tool_error, ...
{"type": "complete", "messages": [...]}    # one tool message per call, in call order
```

**Typed arguments.** Models send `"false"` for a boolean and `"5"` for an integer, and the text `"false"` is true in
Python. What has exactly one reading becomes the declared type: text to boolean (the words of `as_bool`), text or a
whole float to integer, text to number, JSON text to a declared array or object -- also inside `properties` and
`items`. Everything else stays as it came, for the tool to judge: a parameter declared as a string or as one of
several types, an undeclared key, a text that does not convert. The framework refuses nothing on that account. It
happens before the `pre_tool_call` hooks, so a guard reads the value the tool gets, and for programmatic calls
(`Agent.dispatch_tool_call`) as well.

### 2. A single call

With a request id a call runs through `_execute_with_cancellation` (see
[Cancellation Support](#cancellation-support)). `ToolInvoker.execute_tool` then only decides where it goes: a dotted
server name is an external tool, anything else a plugin, a config agent or the agent's own tool.

Both paths report a call the same way (`_CallReport` in `tool_invocation.py`): a `tool_call` event, then a
`tool_result` event and the tool message, also when the tool raised.

**Plugin tools** (`execute_plugin_tool`): the server comes from the registry (fallback: the agent's own tool),
`inject_runtime_params` adds the runtime parameters, and the call goes through `call_with_status`, which adds
`_status`. A tool sees, besides the model's arguments and each only if there is a value: `request_id`/`requestId`,
`_request_id`, `_session_id`, `_user_id`, `_agent_name`, `_agent`, `_status` and `_cancellation_token`.

**External tools** (`execute_external_tool`): the server gets the model's arguments and nothing else -- no runtime
parameters, no request id, no status object, no token. The connection knows the call it works for from
`current_external_call` (`core/request_context.py`); its `call_id` is the id its status lines go under.

`_multimodal_content` is taken out of the result on both paths and rides on the tool message as image or audio parts.

### 3. Runs with fewer tools: scope and bindings

A run can be started with less than its agent may do. The allowlist stays the ceiling; both only narrow.

**Scope** (`Agent.run_events(tool_scope=...)`, `components/tool_scope.py`): a list of layers, each a list of tool
patterns. A tool runs only when every layer has a pattern that matches it, so a layer added on top can only take tools
away. **Bindings** (`Agent.run_events(tool_bindings=...)`, `components/tool_bindings.py`): `{pattern: {parameter:
value}}`. Every call of a tool a pattern matches gets those values and may ask for no other. A model fills optional
parameters with an empty or null value; that asks for nothing and gets the bound one. An external MCP tool a pattern
matches does not run, because nothing can be put into its call. A parameter a server takes only from bindings
(`bound_only:`) is described in [Plugin Authoring](plugin_authoring.md#parameters-only-a-runs-caller-sets).

- **Patterns** are the allowlist's (`server/tool`, `server/*`, a wildcard on the full path or the bare name), and the
  bare tool name besides.
- **What the model sees** stays the same: schemas are shared by every session of an agent, for the prompt cache. A
  refused call is answered with the scope or the bound value named, so the model can do it right.
- **They hold every call of the run**, whichever way it comes: the model's tool step, `dispatch_tool_call` (scripts,
  hooks) and a coding CLI as the model, which is handed only the tools the scope lets through.
- **Runs started by the run:** a scope is not passed on. Bindings are passed on to a sub-agent the sub-agent manager
  spawns, which can add its own on top but not change them. A state machine refuses bindings, because its steps run
  agents of their own. An agent called as a tool starts with none: a run that must stay inside its bindings gets no
  such tool in its allowlist.
- **Later runs of the session** must be handed both again; nothing reads them from the session. The sub-agent manager
  keeps an instance's bindings in its metadata for its continues, a stategraph machine both. A run woken in a bound
  session gets none.

## Parallel Execution

### Request ID Management

Every call gets a request id of its own, for tracking and cancellation: `<request id>_001`, `_002`, ... from a counter
of the agent (`Agent.next_internal_tool_request_id`), which keeps counting across the steps of a run. The assistant
message carries them (`ChatMessage.tool_request_ids`), so a viewer who joins later finds the runs a call started.

### Parallel Tasks

The calls run in parallel as tasks. The loop waits with `asyncio.wait(..., timeout=0.05)`, so status events (of a
sub-agent, for example) are streamed while the tools still run. There is no iteration limit. A task that raised or
was cancelled is answered like any other call: a `tool_call` without an answer is refused by the LLM APIs. If the
generator is closed before every call has ended, the remaining tasks are cancelled.

## Status Management

### StatusScope Integration

Tools automatically receive a `StatusScope` object for updates:

```python
async def call_with_status(self, action: str, params: dict[str, Any]):
    """Call tool with automatic StatusScope management."""
    from .status import get_status_bus, status_scope
    
    status_bus = get_status_bus()
    request_id = params.get("request_id") or params.get("requestId")
    
    # Scope name: "<server>.<method>()", e.g. "my_plugin_path_validate" -> "my_plugin.path_validate()"
    method_name = action.replace(f"{self.name}_", "") if action.startswith(f"{self.name}_") else action
    scope_name = f"{self.name}.{method_name}()"
    
    async with status_scope(status_bus, scope_name, request_id=request_id) as status:
        # Inject status object for the plugin to use
        params_with_status = params.copy()
        params_with_status["_status"] = status
        if request_id:
            params_with_status["_request_id"] = request_id
        
        result = await self.call(action, params_with_status)
        # Safety net: if the handler returns an error result without
        # reporting status.error/end itself, call_with_status sends
        # status.error(...) instead of END "completed".
        return result
```

Without an explicit call to `end()`/`error()`, the scope automatically sends `END` ("completed") on exit or, on an exception, `ERROR` ("failed: …").

### Status Updates in Tools

Tools can send status updates:

```python
async def my_tool(self, params: Dict[str, Any]) -> Any:
    """Example tool with status updates."""
    status = params.get("_status")
    
    if status:
        await status.progress("Starting processing...", meta={"step": 1})
    
    # Do work...
    result = await process_data()
    
    if status:
        await status.progress("Processing complete", meta={"step": 2})
    
    return result
```

### Status Events

`StatusScope` only knows `progress()`, `end()` and `error()`. Status events are streamed to the client via the `StatusEventForwarder` (filter: same request ID or prefix `<request_id>_`):

```python
{
    "type": "status",
    "server": "my_plugin.my_tool()",
    "request_id": "abc123_001",
    "message": "Starting processing...",
    "phase": "progress",        # start | progress | end | error
    "level": "info",
    "timestamp": "2026-09-15T10:00:00",
    "meta": {"step": 1}
}
```

## Cancellation Support

### Cancellation Flow

A call runs through `ToolExecutionManager._execute_with_cancellation`:

1. If the run is cancelled already, the call does not start and is answered as cancelled. The run's token lives under
   the root request id (`abc123`), not under the call's (`abc123_001`).
2. The call gets a token of its own (`cancellable_operation`, id `<call id>_<step>`), which the tool sees as
   `_cancellation_token`. Its cleanup time is `timeouts.tool_cleanup_timeout` of the agent (default 30 s).
3. The call runs as a task registered under that id.
4. A cancelled run cancels every token below its id. A tool that watches its token cleans up and answers. The
   `CancellationManager` (`agent_system.core.cancellation`) aborts the task of a tool that has not ended when its own
   cleanup time is up; the shorter `cleanup_timeout` of the run does not cut it off earlier.

A cancelled call is answered with `{"error": "Tool 'x' was cancelled.", "cancelled": true, "forced": false}` (or
`"was force-cancelled."`, `"forced": true`) and the event `tool_cancelled` or `tool_force_cancelled`.

### Cancellation in Tools

`_cancellation_token` is only injected if the tool call has a request ID. Tools can check the status:

```python
async def long_running_tool(self, params: Dict[str, Any]) -> Any:
    """Tool that supports graceful cancellation."""
    token = params.get("_cancellation_token")
    
    for i in range(100):
        # Check if cancelled
        if token and token.is_cancelled:
            logger.info("Tool cancelled, cleaning up...")
            # Perform cleanup, then return the same shape as the framework
            return {"error": "Tool 'long_running_tool' was cancelled.",
                    "cancelled": True, "forced": token.is_forced}
        
        # Do work
        await process_item(i)
    
    return {"processed": 100}
```

No `raise CancellationError(...)` in the tool: the constructor requires `request_id`, and on the plugin path `ToolInvoker.execute_plugin_tool` catches every exception generically — the model would only get `{"error": "<exception text>"}`. If a tool does not react at all, the manager aborts the task after `tool_cleanup_timeout` (default 30s).

## Error Handling

### What the model reads

Every call is answered with one tool message, also one that failed:

| What happened | `content` |
|---|---|
| Arguments are no valid JSON object; the call did not run | `{"error": "Invalid tool arguments for ...", "type": "JSONParseError"}` |
| A name the model was not offered | `{"error": "Unknown tool: ...", "type": "ToolNotFoundError"}` |
| A deferred tool that is not loaded yet | `{"type": "ToolNotLoaded", "error": ...}` |
| Stopped by a `pre_tool_call` hook, the run's scope or its bindings | `{"status": "error", "error": <reason>, "type": "ToolCallBlocked"}` |
| The tool raised | plugin tool: `{"error": <text>}`; external tool: `{"error": "Tool invocation failed: <text>"}` |
| Cancelled | see [Cancellation Flow](#cancellation-flow) |

The first four never ran. `ToolCallBlocked` and `ToolNotLoaded` do not count toward the error streak of
auto-escalation.

### Which results are failures

A tool that returns reports a failure by its result. One rule reads it (`tool_error_of` in `tools/base.py`), for the
status row, the `post_tool_call` hooks (`is_error`), auto-escalation, scripts (`tool_script`) and the web UI
(`resultIsError` in `static/js/chat/tool_details.js`, a copy in its own language):

- `{"status": "error", ...}`
- `{"error": ...}` without a status, unless it says `"success": true`
- `{"success": false, "error": ...}`

An `error` beside another status is about the thing the tool looked at, and `"success": false` without an `error` is
an answer. The status row shows no error for a call the user cancelled (`"cancelled": true`).

### Error Events

Errors are streamed as events:

```python
{
    "type": "tool_error",   # not "error" -- that would make the frontend abort
    "tool": "unknown_tool",
    "error": "Unknown tool: unknown_tool"
}

{
    "type": "tool_force_cancelled",
    "tool": "long_running_tool",
    "request_id": "abc123_001"
}
```

## Content Sanitization

### LLM-Safe Output

Tool results are sanitized before being passed on to the LLM:

```python
from agent_system.llm.text_sanitizer import sanitize_for_llm, sanitize_json_content

# Tool name sanitization
message = ChatMessage(
    role="tool",
    tool_call_id=tc.get("id"),
    name=openai_tool_name,  # success path of plugin tools; error/external paths: sanitize_for_llm(...)
    content=sanitize_json_content(json.dumps(result, ensure_ascii=False, default=str))
)
```

`default=str`: values that are not JSON-serializable (e.g. `set`, `datetime`) arrive at the model as text instead of making the call fail.

### Serialization for Events

Events contain only JSON-serializable data:

```python
# tool_call_contract.py
def make_params_serializable(params: Dict[str, Any]) -> Dict[str, Any]:
    """Create JSON-serializable copy of params."""
    serializable_params = {}
    for key, value in params.items():
        # Skip internal objects (starting with "_")
        if key.startswith('_'):
            continue
        
        # Test if JSON-serializable
        try:
            json.dumps(value)
            serializable_params[key] = value
        except (TypeError, ValueError):
            # Skip non-serializable values
            continue
    
    return serializable_params
```

## Examples

### Example 1: Simple Tool Execution

```python
# LLM calls a tool
tool_calls = [
    {
        "id": "call_abc123",
        "function": {
            "name": "datetime_operations",
            "arguments": '{"operation": "current"}'
        }
    }
]

# Collect the result (tests: shared helper; production consumes the stream)
from tool_execution_test_helpers import execute_tools_collect
messages, events = await execute_tools_collect(tool_execution_manager,
    tool_calls=tool_calls,
    tool_name_mapping={"datetime_operations": "datetime_operations"},
    step=0,
    request_id="req_123"
)

# Result:
# messages = [ChatMessage(role="tool", content='{...}')]
# events = [
#     {"type": "tool_call", "server": "datetime_operations", ...},
#     {"type": "tool_result", "server": "datetime_operations", ...}
# ]
```

### Example 2: Parallel Tool Execution

```python
# LLM calls several tools at once
tool_calls = [
    {"id": "call_1", "function": {"name": "datetime_operations", "arguments": '{"operation": "current"}'}},
    {"id": "call_2", "function": {"name": "tavily_search_web_search", "arguments": '{"query": "Python"}'}},
    {"id": "call_3", "function": {"name": "context7_resolve_library_id", "arguments": '{"libraryName": "fastapi"}'}}
]

# All tools are executed in parallel
messages, events = await execute_tools_collect(tool_execution_manager,
    tool_calls=tool_calls,
    tool_name_mapping={...},
    step=0,
    request_id="req_456"
)

# Each tool call receives a unique ID (agent counter, fresh instance):
# - datetime: req_456_001
# - tavily_search: req_456_002
# - context7: req_456_003
```

### Example 3: External MCP Tool

```python
# LLM calls an external tool
tool_calls = [
    {
        "id": "call_ext",
        "function": {
            "name": "context7_get_library_docs",  # OpenAI-compatible
            "arguments": '{"context7CompatibleLibraryID": "/fastapi/fastapi"}'
        }
    }
]

# Tool name mapping
tool_name_mapping = {
    "context7_get_library_docs": "context7.get-library-docs"  # Original name
}

# Execution via tool integration
messages, events = await execute_tools_collect(tool_execution_manager, ...)

# Internally this calls:
# tool_integration.call_tool(
#     server_name="context7",
#     tool_name="get-library-docs",
#     params={"context7CompatibleLibraryID": "/fastapi/fastapi"},
#     category="external"
# )
```

### Example 4: Tool with Status Updates

```python
# Plugin tool with status support
class MyPlugin(PluginServer):
    async def long_task(self, params: Dict[str, Any]) -> Any:
        status = params.get("_status")
        
        # Start
        if status:
            await status.progress("Starting...", meta={"progress": 0})
        
        # Processing
        for i in range(10):
            await asyncio.sleep(1)
            if status:
                await status.progress(
                    f"Processing step {i+1}/10",
                    meta={"progress": (i+1) * 10}
                )
        
        # Complete (StatusScope has no complete() -- end() closes the scope)
        if status:
            await status.end("Done!", meta={"progress": 100})
        
        return {"result": "success"}

# Client receives status events:
# {"type": "status", "phase": "start", "message": "started", ...}
# {"type": "status", "phase": "progress", "message": "Starting...", "meta": {"progress": 0}}
# {"type": "status", "phase": "progress", "message": "Processing step 1/10", "meta": {"progress": 10}}
# ...
# {"type": "status", "phase": "end", "message": "Done!", "meta": {"progress": 100}}
```

### Example 5: Tool Cancellation

```python
# Client starts a request
response = await agent.run_events(
    task="Long running task",
    request_id="req_789"
)

# Client cancels the request (synchronous; also hits all tokens with prefix "req_789_")
cancellation_manager.cancel_request("req_789")

# Tool checks cancellation
async def my_tool(self, params: Dict[str, Any]) -> Any:
    token = params.get("_cancellation_token")
    
    for i in range(1000):
        if token and token.is_cancelled:
            # Cleanup
            await cleanup()
            return {"error": "Tool 'my_tool' was cancelled.",
                    "cancelled": True, "forced": token.is_forced}
        
        await process_item(i)

# Model receives:
# ChatMessage(
#     role="tool",
#     content='{"error": "Tool \'my_tool\' was cancelled.", "cancelled": true, "forced": false}'
# )
```

## Best Practices

### 1. Tool Design

- **Idempotence**: Tools should be idempotent (repeated calls with the same parameters = same result)
- **Error Handling**: Always return meaningful error messages
- **Status Updates**: Send status updates regularly during long operations
- **Cancellation**: Check the cancellation token during long-running operations

### 2. Parameter Design

- **JSON-serializable**: All parameters must be JSON-serializable
- **Clear names**: Use descriptive parameter names
- **Validation**: Validate parameters early in the tool — the framework converts what is unambiguous ([Typed arguments](#1-the-calls-of-one-step)) and refuses nothing
- **Defaults**: Offer sensible default values

### 3. Performance

- **Parallel Execution**: Use parallel execution where possible
- **Timeouts**: Set timeouts for external calls
- **Caching**: Cache expensive operations
- **Streaming**: Stream large amounts of data instead of loading them completely

### 4. Monitoring

- **Request IDs**: Use request IDs for tracking
- **Logging**: Log important events (start, end, errors)
- **Metrics**: Track execution times and error rates
- **Events**: Emit events for important state changes

## Troubleshooting

### Problem: Tool Not Found

**Symptom**: `"Unknown tool: <tool_name>"`

**Causes**:
1. The model called a name that is not in its tool list, e.g. the bare name of a server
2. Tool was blocked by a filter
3. Tool name mapping is wrong

**Solution**:
```python
# Debug available tools
logger.debug("Tool name mapping: %s", tool_name_mapping)

# Check filter configuration
agent.agent_config.tools  # Allowed/blocked patterns
```

### Problem: Tool Execution Hangs

**Symptom**: Tool no longer responds

**Causes**:
1. Tool is waiting for input/lock
2. Deadlock in async code
3. Missing timeouts

**Solution**:
```python
# Implement timeouts
try:
    result = await asyncio.wait_for(
        server.call(tool_name, params),
        timeout=30.0
    )
except asyncio.TimeoutError:
    raise RuntimeError("Tool execution timeout")

# Check cancellation regularly
for i in range(1000):
    if token and token.is_cancelled:
        return {"error": "Tool 'x' was cancelled.", "cancelled": True, "forced": token.is_forced}
    await process_item(i)
```

### Problem: Status Updates Do Not Arrive

**Symptom**: No status events in the client

**Causes**:
1. `_status` not injected into params
2. `call_with_status()` not used
3. Status bus not configured

**Solution**:
```python
# Always use call_with_status
result = await server.call_with_status(tool_name, params)

# Check the status object in the tool
status = params.get("_status")
if status:
    await status.progress("Update message")
else:
    logger.warning("No status object available")
```

### Problem: Request ID Collisions

**Symptom**: Events are assigned to the wrong requests

**Causes**:
1. Request IDs are not unique
2. Tool-specific suffixes are missing

**Solution**:
```python
# Use the agent counter for unique IDs
tool_request_id = await agent.next_internal_tool_request_id(request_id)

# Or manual suffixes
tool_request_id = f"{request_id}_{step:03d}_{i:03d}"
```

## See Also

- [Plugin Architecture](_arch_plugin_architecture.md) - Plugin system
- [Tool server configuration](configuration.md) - Tool server configuration
- [Cancellation Architecture](cancellation_architecture.md) - Cancellation system
