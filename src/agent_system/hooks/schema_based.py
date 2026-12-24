"""Base class for hook plugins that declare their hooks in a schema.yaml, as SchemaBasedToolServer does for tools.

```yaml
hooks:
  - name: optimize_context  # also the handler method name on the plugin class
    type: PRE_LLM_CALL
    description: Optimize context before LLM call
    enabled: true
    timeout: 60             # optional; order: {before: [...], after: [...]}

config:
  max_total_tokens: 100000
```

```python
class MyPlugin(SchemaBasedPluginHook):
    async def optimize_context(self, context: HookContext) -> HookResult:
        ...
        return HookResult(success=True, modified=True, context=context)
```
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from agent_system.core.schema_base_mixin import config_defaults_from_schema
from agent_system.plugins.schema_loader import load_schema_from_dir
from agent_system.utils import yaml_io

from .plugin_hook import PluginHook, HookContext, HookResult


class SchemaBasedPluginHook(PluginHook):
    """Reads hooks and config defaults from the schema.yaml in ``plugin_dir``, and calls for each hook the method of
    its name: ``async def <name>(self, context: HookContext) -> HookResult``. A hook without one fails when it runs.
    """

    def __init__(self, plugin_dir: Path | str, server_config: Any = None, name: str | None = None):
        """
        Args:
            plugin_dir: Directory containing schema.yaml
            server_config: The instance's server config; its ``config:`` block lies over the schema's defaults
            name: The instance name, and ``{{ name }}`` in the schema. Without one the plugin goes by the name
                of its folder, and the schema is read as it stands, not as a template.
        """
        self.plugin_dir = Path(plugin_dir)
        self._schema = self._load_schema(name)
        self._hooks = [hook for hook in self._schema.get("hooks") or [] if isinstance(hook, dict)]

        self._config = config_defaults_from_schema(self._schema.get("config"))
        instance_config = getattr(server_config, "config", None)
        if isinstance(instance_config, Mapping):
            self._config.update(instance_config)

        super().__init__(name=name or self.plugin_dir.name, config=self._config)

    def _load_schema(self, name: str | None) -> dict[str, Any]:
        """The plugin's schema.yaml, with ``{{ name }}`` filled in when the instance name is known.

        Raises:
            FileNotFoundError: There is no schema.yaml
            ValueError: It is no mapping
        """
        schema_path = self.plugin_dir / "schema.yaml"
        if not schema_path.exists():
            raise FileNotFoundError(
                f"schema.yaml not found in {self.plugin_dir}. "
                f"SchemaBasedPluginHook requires a schema.yaml file."
            )

        if name is None:
            schema = yaml_io.safe_load(schema_path.read_text(encoding="utf-8"))
        else:
            schema = load_schema_from_dir(self.plugin_dir, {"name": name})
        if not isinstance(schema, dict):
            raise ValueError(f"{schema_path} must contain a mapping")
        return schema

    def get_hooks(self) -> list[dict[str, Any]]:
        """The entries of the schema's ``hooks:`` list."""
        return self._hooks

    def get_config(self) -> dict[str, Any]:
        """The effective config: the schema's defaults with the instance's ``config:`` over them."""
        return self._config

    def get_schema_data(self) -> dict[str, Any]:
        """The whole schema."""
        return self._schema

    def _merge_results(self, results: list[HookResult], context: HookContext) -> HookResult:
        """The result for a call that ran several hooks: the last one's, with ``modified`` and the final *context* if
        any of them changed it.
        """
        if not results:
            return HookResult(success=True, modified=False, context=context)

        any_modified = any(r.modified for r in results)
        final_result = results[-1]

        if any_modified and not final_result.modified:
            return HookResult(
                success=final_result.success,
                modified=True,
                context=context,
                metadata=final_result.metadata,
                error=final_result.error
            )
        return final_result

    def _should_dispatch(self, hook: dict[str, Any], expected_type: str, context: HookContext) -> bool:
        """Whether a schema hook is meant by this call.

        The registry names the hook it runs in ``context.target_hook_name`` and has settled there whether it is on. In a
        direct call without a name every hook of the type runs that the schema does not turn off.
        """
        hook_type = str(hook.get("type")).upper()
        if hook_type != expected_type:
            return False

        target = getattr(context, "target_hook_name", None)
        if target:
            return hook.get("name") == target
        return hook.get("enabled", True)

    async def _run_hooks_of_type(self, hook_type: str, context: HookContext) -> HookResult:
        """Run this plugin's schema hooks of one type in schema order; one merged result.

        A hook that changed the context hands its version to the next.
        """
        results = []
        for hook in self._hooks:
            if not self._should_dispatch(hook, hook_type, context):
                continue
            handler = getattr(self, hook["name"], None)
            if not callable(handler):
                raise AttributeError(f"{type(self).__name__} has no method '{hook['name']}', which its schema.yaml "
                                     "declares as a hook")
            result = await handler(context)
            results.append(result)
            if result.modified and result.context:
                context = result.context
            if context.target_hook_name:
                break  # one hook was asked for: a second entry of its name is no second call

        return self._merge_results(results, context)

    async def on_pre_llm_call(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("PRE_LLM_CALL", context)

    async def on_post_llm_call(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("POST_LLM_CALL", context)

    async def on_pre_tool_call(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("PRE_TOOL_CALL", context)

    async def on_post_tool_call(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("POST_TOOL_CALL", context)

    async def on_session_start(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("SESSION_START", context)

    async def on_session_end(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("SESSION_END", context)

    async def on_llm_progress(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("LLM_PROGRESS", context)

    async def on_pre_llm_request(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("PRE_LLM_REQUEST", context)

    async def on_post_llm_response(self, context: HookContext) -> HookResult:
        return await self._run_hooks_of_type("POST_LLM_RESPONSE", context)
