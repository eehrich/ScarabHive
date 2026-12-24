"""The two places a configuration sets hooks in: the global ``hooks:`` section and an agent's ``hooks.overrides``.

The global overrides are applied when a hook is registered (hooks.plugin_registration), an agent's when it runs.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

from ..utils.deep_copy import deep_copy

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig


class HooksConfig:
    """The global hook settings, as load_hooks_config reads them from the configuration."""
    
    def __init__(
        self,
        enabled: bool = True,
        default_timeout: float = 30.0,
        overrides: Optional[Dict[str, Dict[str, Any]]] = None
    ):
        """Args:
            enabled: False switches every hook off
            default_timeout: Seconds, for a hook that sets no timeout of its own
            overrides: Settings (enabled, timeout, order) per hook ``<instance>.<hook>``, or per ``<instance>`` for
                all of its hooks
        """
        self.enabled = enabled
        self.default_timeout = default_timeout
        self.overrides = overrides or {}


def load_hooks_config(settings: Optional["AgentSystemConfig"] = None) -> HooksConfig:
    """The global hook settings of an already loaded configuration; the defaults without one. Reads no file."""
    if settings is None:
        return HooksConfig()
    section = settings.hooks
    return HooksConfig(
        enabled=section.enabled,
        default_timeout=section.default_timeout,
        # Only what the override sets: a default dumped with it would replace the hook's own value
        overrides={name: override.model_dump(exclude_unset=True)
                   for name, override in section.overrides.items()},
    )


#: Keys of an agent's hook override that the hook system reads itself.
_SYSTEM_KEYS = frozenset({"enabled", "timeout", "order"})


def agent_hook_config(agent: Any, hook_name: str) -> Dict[str, Any]:
    """An agent's own settings for one hook: what its ``hooks.overrides`` say under the hook's full name, without
    the keys the hook system reads itself::

        hooks:
          overrides:
            my_plugin.my_hook:
              enabled: true        # the hook system's
              custom_key: "value"  # returned, and in context.hook_config

    A copy, so a hook that changes it changes nothing in the agent's configuration. Empty without an agent, or for
    one that says nothing about the hook.
    """
    hooks = getattr(getattr(agent, "agent_config", None), "hooks", None)
    override = (getattr(hooks, "overrides", None) or {}).get(hook_name)
    if not isinstance(override, dict):
        return {}
    return deep_copy({key: value for key, value in override.items() if key not in _SYSTEM_KEYS})
