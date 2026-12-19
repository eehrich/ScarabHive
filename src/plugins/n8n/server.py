"""n8n tool server: a policy proxy over n8n's own instance MCP.

n8n ships everything a workflow builder needs in its instance MCP -- node
search, exact parameter definitions, validation, create/update from SDK code,
test runs with pin data (docs/n8n_facts.md M-MCP-H4). This server rebuilds
none of it. It forwards a curated set and lays our policy on top:

* a managed tag: acting tools touch only workflows ScarabHive created,
* blocked node types (shell, files, legacy code) checked on the stored workflow,
* a pin plan: a test pins everything that could act outside the execution --
  the server pins nothing by itself (M-MCP-30),
* the gaps n8n's validators measurably miss (validate.py),
* n8n data wrapped as untrusted, every result capped, one status line per call.

Publishing, archiving and triggering go through the same lock; publishing
takes only the version a successful test run proved (design §3.4)."""

from __future__ import annotations

from .tools_executions import ExecutionTools
from .tools_nodes import NodeTools
from .tools_workflows import WorkflowTools


class N8nServer(NodeTools, WorkflowTools, ExecutionTools):
    """The n8n plugin's tools. Offered only when n8n is configured.

    Layers: base.py (config, client, caps, answer readers); checks.py and watching.py on it;
    tools_nodes.py, tools_workflows.py (on checks) and tools_executions.py (on both).
    """
