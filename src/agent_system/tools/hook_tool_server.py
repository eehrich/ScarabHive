"""The base class for a plugin that serves tools and hooks at once.

The two bases disagree about their constructors -- ``(name, system_config, server_config)`` for a tool server,
``(name, config)`` for a hook -- so ``ToolServer.__init__`` does not call up the chain, and a plugin that inherits both
by hand easily leaves ``PluginHook.__init__`` out and has no ``self.config``.

The hook config is the schema's ``config:`` defaults with the ``hook_config:`` block of plugins.yaml on top. It is built
at the first read of ``config``: rendering the schema may need state the subclass sets up after ``super().__init__()``.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

from agent_system.core.schema_base_mixin import config_defaults_from_schema
from agent_system.hooks.plugin_hook import PluginHook
from agent_system.utils.params import as_bool

from .schema_based import SchemaBasedToolServer

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class SchemaBasedHookToolServer(SchemaBasedToolServer, PluginHook):
    """A tool server that is also a hook, with both halves initialised.

    Subclasses keep their own ``__init__`` for whatever else they set up and
    call ``super().__init__(name, system_config, server_config)`` once -- not
    the two base initialisers by hand.

    ``config`` and ``enabled`` can still be assigned; a subclass that wants a
    different mapping (context_engineer hands its whole ``config:`` block to
    its compaction strategy) just sets them and the lazy build steps aside.
    """

    # On the class: a subclass that calls SchemaBasedToolServer.__init__ instead of this one's still has a config.
    _hook_config: dict[str, Any] | None = None
    _hook_enabled: bool | None = None
    _hook_config_warned: bool = False

    def __init__(self, name: str, system_config: AgentSystemConfig,
                 server_config: ToolServerConfig):
        # First: the tool half's initialiser may already read `config`.
        self._hook_config = None
        self._hook_enabled = None
        self._hook_config_warned = False
        SchemaBasedToolServer.__init__(self, name, system_config, server_config)

    # -- PluginHook's two attributes, as lazily built properties -------------

    @property
    def config(self) -> dict[str, Any]:
        """The hook's configuration: schema defaults, plugins.yaml on top."""
        if self._hook_config is None:
            try:
                self._hook_config = self._build_hook_config()
            except Exception as exc:
                # A broken schema or `hook_config:` must not fail every LLM call this hook runs in. Not kept, so a
                # repaired file counts without a restart; read again on every call, so the warning is said once.
                if not self._hook_config_warned:
                    self._hook_config_warned = True
                    logger.warning("Hook config for %s unusable (%s) -- running on "
                                   "whatever of it can be read", self.name, exc)
                return self._operator_config()
        return self._hook_config

    @config.setter
    def config(self, value: dict[str, Any] | None) -> None:
        self._hook_config = dict(value or {})

    @property
    def enabled(self) -> bool:
        """Whether this hook runs at all. From the config unless set."""
        if self._hook_enabled is not None:
            return self._hook_enabled
        return as_bool(self.config.get("enabled", True))

    @enabled.setter
    def enabled(self, value: bool) -> None:
        self._hook_enabled = bool(value)

    # -- how the config is built --------------------------------------------

    def _build_hook_config(self) -> dict[str, Any]:
        """Schema defaults, with the ``hook_config`` block of plugins.yaml on top; raises what a broken one raises."""
        config = config_defaults_from_schema(
            (self.get_schema_data() or {}).get("config", {}))
        config.update(getattr(self.server_config, "hook_config", None) or {})
        return config

    def _operator_config(self) -> dict[str, Any]:
        """Only what plugins.yaml says, for a build that failed. Checked: a ``hook_config:`` that is no mapping may be
        why it did."""
        raw = getattr(self.server_config, "hook_config", None)
        return dict(raw) if isinstance(raw, dict) else {}
