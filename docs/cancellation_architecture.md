# Cancellation System Architecture

**Status**: Active Design  
**Last Updated**: October 24, 2025  
**Component**: `src/agent_system/servers/agent/server.py` (with its mixins in `servers/agent/mixins/`), `src/agent_system/core/cancellation.py`

---

## Overview

The agent system uses **two independent cancellation mechanisms** that work together to provide both immediate request termination and graceful tool shutdown.

## The Two Systems

### 1. Global CancellationManager (Tool-Level)

**Location**: `src/agent_system/core/cancellation.py`

**Purpose**: Graceful cancellation of tool executions with timeout escalation

**Scope**: Cross-agent - manages cancellation for all tool calls system-wide

**Mechanism**:
- Creates `CancellationToken` objects for each tool execution
- Tools check `token.is_cancelled` during long operations
- Grace period before force-terminating, each token's own: 10 s for a run, 30 s
  for a tool call (`timeouts.tool_cleanup_timeout`). A run whose time is up does
  not cut off a tool call that still has some of its own
- Background monitor task (asyncio) for timeout enforcement

**Usage**:
```python
cancellation_manager = get_cancellation_manager()
token = cancellation_manager.create_token(request_id)

# Tool checks token
async def long_running_tool(params, cancellation_token):
    for chunk in process_data():
        if cancellation_token.is_cancelled:
            return {"cancelled": True}
        # ... continue processing
```

**Use Cases**:
- Cancel specific tool execution (e.g., long-running web scraper)
- Timeout enforcement for unresponsive tools
- Cascading cancellation through agent-to-agent calls

### 2. Per-Agent Event System (Request-Level)

**Location**: `src/agent_system/servers/agent/mixins/live_state.py` (`cancel_request`, `_is_cancelled`), checked by the step loop in `mixins/llm_loop/` (`_begin_step` in `step.py`; a cancel during the LLM call in `fallback.py`)

**Purpose**: Immediate termination of agent's conversation loop

**Scope**: Agent-local - each agent tracks its own active requests via `AgentRequestManager` component

**Mechanism**:
- `AgentRequestManager` stores `asyncio.Event` in `self._active_requests[request_id]["cancel"]`
- Agent checks event at step boundaries in `_run_events()` via `_request_manager.is_cancelled()`
- No grace period - stops at next checkpoint
- Direct event signaling via `event.set()`

**Usage**:
```python
# Agent checks cancellation (via component)
if self._request_manager.is_cancelled(request_id):
    yield {"type": "cancelled", "request_id": request_id}
    return

# Cancel from outside (via component)
await self._request_manager.cancel_request(request_id)
```

**Use Cases**:
- User cancels multi-step agent task from UI
- Immediate stop between LLM steps
- Request timeout from API layer

## How They Coordinate

When `cancel_request(request_id)` is called:

1. **Global system** cancels all matching tool tokens:
   - Main request: `"req_123"`
   - Derived tool requests: `"<request id>_<step:03d>"` (`ToolExecutionManager`,
     `components/tool_execution.py`), e.g. `"req_123_001"`, `"req_123_002"`
   - Uses prefix matching for cascading cancellation

2. **Local system** sets the agent's event flag:
   - Agent checks at step boundaries
   - Breaks out of LLM loop immediately
   - Returns cancellation event to caller

3. **Tools respond gracefully**:
   - Check `CancellationToken.is_cancelled` during execution
   - Clean up resources before returning
   - Report cancellation status

## Cancellation Points

Agent checks cancellation at multiple locations in `_run_events()`:

- **Before each LLM step**: Check event + token
- **Before tool execution**: Prevent starting cancelled tools
- **During LLM calls**: the run itself watches the token while the call is out
  (`llm_loop/llm_call.py`, `_CallWatch`), so a stop also ends a call whose
  client waits for the provider's next bytes. The client is given time to end
  the call itself, as one that watches the `cancellation_token` parameter does:
  only then does it book the call with the usage it has seen. A streaming call
  gets a second (`STREAM_GRACE_S`), a blocking one more than a minute
  (`BLOCKING_GRACE_S`), which a coding CLI needs to stop its own run -- unless
  the cancel is forced (`force=true`, the chat page's stop), which does not
  wait for it. A call still out after that is cancelled, and the run waits up
  to `CLEANUP_WAIT_S` for its cleanup before it saves its history

## Prefix Matching for Cascading

When agent A calls agent B which calls tool C:

```
Request: req_123
├─ Agent A: req_123
├─ Tool call 1 (step 1): req_123_001
│  └─ Agent B, called as a tool: runs under the call's own id req_123_001
│     └─ Its tool call (step 1): req_123_001_001
└─ Tool call 2 (step 2): req_123_002
```

An agent called as a tool does not mint a `_sub` id: it runs under the id the
calling tool step handed it (`Agent.call`), so the prefix rule
(`id == root or id.startswith(root + "_")`) reaches it and everything below.

Cancelling `req_123` cancels **all derived requests** automatically.

## Why Two Systems?

**Could we use only CancellationManager?**
- ❌ No - CancellationManager is for async operations (tools)
- ❌ Agent loop is synchronous between tools (no long-running operation to cancel)
- ❌ Would need to poll token constantly, wasting CPU

**Could we use only per-agent events?**
- ❌ No - Events are local to one agent
- ❌ Can't propagate to tools running in sub-agents
- ❌ Can't implement graceful timeout escalation

**Why not merge them?**
- Different lifetimes (tools vs agent loop)
- Different scopes (global vs local)
- Different mechanisms (polling vs event)
- Different use cases (tool cleanup vs request abort)

## Design Decision

✅ **Keep both systems** - they serve complementary purposes:
- **CancellationManager**: Graceful tool termination across agent boundaries
- **Per-agent events**: Immediate loop control at step boundaries

The dual design provides:
1. Fast response to cancellation requests
2. Graceful tool shutdown with cleanup
3. Cascading cancellation through nested calls
4. Clear separation of concerns

## Future Improvements

Potential unification approach (if needed): the step loop asks the run's
CancellationToken at its boundaries already, before the agent's own event
(`AgentRequestManager.is_cancelled`), and a run stopped before its token existed
has it cancelled as it is made. What is left is to remove the per-agent event
system.
- **Risk**: May introduce subtle timing issues
- **Benefit**: Single cancellation mental model

**Recommendation**: Keep current design unless issues arise. Both systems are well-understood and tested.

---

**Related Files**:
- `src/agent_system/core/cancellation.py` - CancellationManager implementation
- `src/agent_system/servers/agent/mixins/live_state.py` - Agent cancel_request(), _is_cancelled()
- `src/agent_system/servers/agent/mixins/run.py` - Agent _run_events(); the step loop's checks in `mixins/llm_loop/`
- `tests/other/test_cancellation_system.py` - Unit tests
- `tests/app/test_webui_cancellation.py` - Integration tests
