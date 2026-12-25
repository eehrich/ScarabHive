"""An agent whose tools are declared in the schema.yaml of its plugin: what an agent plugin builds on."""
from __future__ import annotations

import logging
from typing import Any

from .server import Agent
from ...tools.base import ToolServer
from ...tools.schema_mixin import SchemaBasedToolMixin

logger = logging.getLogger(__name__)


class SchemaBasedAgent(SchemaBasedToolMixin, Agent):
    """The tools of the schema.yaml beside the module that defines the subclass.

    A tool is a method: ``{name}_execute_task`` is ``async def execute_task(self, params)``. The tool named like the
    agent runs a task (``Agent.call``).

    schema.yaml, rendered as a Jinja template with get_template_vars()::

        tools:
          - type: function
            function:
              name: "{{ name }}_execute_task"
              description: "Execute a task"
              parameters:
                type: object
                properties:
                  task: {type: string, description: "The task to execute"}
                required: ["task"]
    """

    def __init__(self, *args, **kwargs):
        """The arguments of ``Agent``."""
        super().__init__(*args, **kwargs)
        self._init_schema_mixin()

    async def call(self, tool: str, params: dict) -> Any:
        """The tool named like the agent runs a task (``Agent.call``), every other one is a method (``ToolServer.call``).

        The role gate covers both: ``<agent>_list_available_tools`` answers what GET /agents/{name}/tools refuses.
        """
        if tool == self.name:
            return await Agent.call(self, tool, params)
        denial = self._tool_call_denial(params)
        if denial:
            return {"status": "error", "error": denial}
        return await ToolServer.call(self, tool, params)

    def get_template_vars(self) -> dict:
        """``name``, and the agent's models: ``llm_profiles``, and ``has_advanced``, whether use_advanced_model can
        reach another model than the default one."""
        vars = super().get_template_vars()

        if hasattr(self, 'agent_config') and self.agent_config:
            ac = self.agent_config
            vars['llm_profiles'] = ac.available_llm_profiles
            vars['has_advanced'] = bool(
                ac.advanced_llm_profile
                and ac.advanced_llm_profile != ac.default_llm_profile)
        else:
            vars['llm_profiles'] = []
            vars['has_advanced'] = False

        return vars

    # The tools of its schema.yaml, as every other tool server lists them; an Agent lists one tool, itself.
    list_tools = ToolServer.list_tools
