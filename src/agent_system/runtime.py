"""The composition root: the one place that turns a config into running servers.

``Runtime`` discovers the plugins, resolves every enabled server into a ``ServerDecl`` -- what is known about it before
it is built: the merged config, its factory, its manifest -- and builds them in config order: construct, register in
both registries, give an agent what it shares. One broken server is logged and left out, the others start.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional

from .config.models import AgentSystemConfig, ToolServerConfig
from .config.settings import get_tool_server_config
from .tools.base import ToolServerRegistry

logger = logging.getLogger(__name__)

VISIBILITIES = ("ui", "tool", "both", "private")


def _in_test_cwd() -> bool:
    """Whether a test runs in a directory of its own: a server that fails to build raises there instead of being logged
    and left out. The variable is pytest's; the directory name alone also matches ``.../releases/latest``."""
    return "test" in str(Path.cwd()) and "PYTEST_CURRENT_TEST" in os.environ


@dataclass(frozen=True)
class ServerView:
    """What a walk over the registry (the agent list, the tool filter of each request) may ask about a server without
    building it: from the instance where there is one, else from the declaration (``Runtime.view``).

    A server without the two flags is visible: only agents carry them. The sub-agent manager reads them itself, with
    the opposite default.
    """

    name: str
    is_agent: bool
    tool_public: bool
    tool_visible: bool
    #: Whether the answer came from an instance, not from a declaration.
    built: bool
    #: The lowest role that may run this agent (``AgentMetadata.min_role``, auth/agent_access.py). None: no gate, and
    #: always for a server that is no agent.
    min_role: Optional[str] = None


@dataclass
class ServerDecl:
    """What is known about a configured server before anything is built."""

    name: str
    type: str
    server_config: ToolServerConfig
    factory: Optional[Callable[..., Any]] = None      # None: the direct "agent" type
    plugin_metadata: Optional[dict] = field(default=None, repr=False)
    #: The plugin type that offered this server (``Runtime.declare``) -- None for one a config file names.
    offered_by: Optional[str] = None

    @property
    def is_declared_agent(self) -> bool:
        """True when this declaration builds an Agent for sure: the direct ``type: agent``. A plugin factory may return
        an agent or a plain server."""
        return self.factory is None and self.type == "agent"

    @property
    def lazy(self) -> bool:
        """``lazy = true`` in the plugin's manifest: the type builds an Agent, and its constructor takes config and an
        LLM client only -- no I/O, no thread, no socket -- so it may be built on first use instead of at the start.
        ``materialize`` refuses a type that says so and builds something else."""
        return (self.plugin_metadata or {}).get("lazy") is True

    @property
    def visibility(self) -> str:
        """ui | tool | both | private: the entry's own metadata, else the plugin manifest's, else private."""
        metadata = self.server_config.metadata
        # Named, not defaulted: any metadata block (a min_role, an author) would hide the manifest's otherwise.
        if metadata and "visibility" in metadata.model_fields_set:
            return metadata.visibility
        if self.plugin_metadata:
            declared = self.plugin_metadata.get("visibility")
            if declared in VISIBILITIES:
                return declared
        return "private"

    def apply_to(self, instance: Any, registry: ToolServerRegistry) -> None:
        """What an agent a plugin built is given: the shared registry and the two flags of its visibility.
        Anything that is no Agent is left alone."""
        from .servers.agent.server import Agent

        if not isinstance(instance, Agent):
            return
        instance.registry = registry
        visibility = self.visibility
        instance._tool_public = visibility in ("ui", "both")
        instance._tool_visible = visibility in ("tool", "both")
        logger.debug("Agent '%s' visibility: %s", self.name, visibility)


class Runtime:
    """Config in, running servers out -- and the declarations in between."""

    #: The runtime whose start() ran last in this process: the servers the
    #: process actually runs (read by the system status).
    last_started: Optional["Runtime"] = None

    def __init__(self, config: AgentSystemConfig, *,
                 registry: Optional[ToolServerRegistry] = None,
                 session_service: Any = None):
        self.config = config
        self.registry = registry if registry is not None else ToolServerRegistry()
        self._session_service = session_service
        self._decls: dict[str, ServerDecl] = {}
        self._plugins: dict[str, Callable[..., Any]] = {}
        #: Config files the load left out and servers that did not start (unresolved config, unknown type, a failed
        #: build), one line each: what a status page shows, the start only logs them.
        self.problems: list[str] = list(config.skipped_files.values())
        #: The plugins whose module did not load in this runtime's discovery: name -> why (System panel).
        self.load_failures: dict[str, str] = {}
        #: validate()'s findings from the last start(): config errors of lazy
        #: agents, which may still run (degraded) or fail again as a problem.
        self.config_findings: list[str] = []
        self._declare_all()
        self.registry.bind(self)  # its describe() asks this runtime

    def _declare_all(self) -> None:
        if not self.config.plugins:
            logger.warning("No plugins configuration found, skipping bootstrap")
            return

        configured = self.config.plugins.plugin_dirs or []
        dirs = [Path(p) for p in configured if p]
        from .plugins import discover_all_plugins
        self._plugins = discover_all_plugins(dirs=dirs if dirs else None, failures=self.load_failures)

        if self._plugins:
            logger.info("Discovered plugins: %s", ", ".join(sorted(self._plugins.keys())))
        else:
            logger.debug("No external plugins discovered")

        for name, server in self.config.plugins.servers.items():
            if not server.enabled:
                continue
            try:
                merged = get_tool_server_config(name, self.config)
            except Exception as e:  # one entry's error (a list mixing syntaxes, a fill) skips it alone
                logger.error("Tool server config for server '%s' does not resolve, skipping: %s", name, e)
                self.problems.append(f"server '{name}': config does not resolve: {e}")
                continue
            if not merged:
                logger.warning("Failed to resolve tool server config for server '%s', skipping", name)
                self.problems.append(f"server '{name}': config could not be resolved")
                continue
            logger.debug(f"Bootstrap server '{name}': type={merged.type}, enabled={merged.enabled}")

            factory = self._plugins.get(merged.type)
            if factory is not None:
                metadata = getattr(factory, "_plugin_metadata", None)
                if metadata:
                    logger.info("Using plugin '%s' (version=%s) for server '%s': %s",
                                merged.type, metadata.get("version") or "",
                                name, metadata.get("description") or metadata.get("summary") or "")
            elif merged.type != "agent":
                cause = self.load_failures.get(merged.type)
                logger.warning("Unknown server type '%s' for server '%s'%s", merged.type, name,
                               f" -- its plugin did not load: {cause}" if cause else "")
                self.problems.append(f"server '{name}': unknown type '{merged.type}'"
                                     + (f" -- its plugin did not load: {cause}" if cause else ""))
                continue

            self._decls[name] = ServerDecl(
                name=name, type=merged.type, server_config=merged, factory=factory,
                plugin_metadata=getattr(factory, "_plugin_metadata", None),
            )
        self._declare_offered()
        self._check_required_plugins(dirs)

    def _check_required_plugins(self, dirs: list[Path]) -> None:
        """Report a declared server whose plugin imports another one (``plugins = [...]`` in its manifest) that is not
        installed, which would fail when a lazy import first runs. Installed, not enabled: a library like llm_common
        never runs, and a plugin's client may work without its server. The server is built all the same."""
        from .plugins.discovery import default_plugin_dirs
        from .plugins.plugin_manifest import MANIFEST_TOML, plugin_requirements

        installed = set(self._plugins)
        for root in dirs or default_plugin_dirs():
            if root.is_dir():
                installed.update(d.name for d in root.iterdir() if (d / MANIFEST_TOML).is_file())
        for name, decl in self._decls.items():
            for needed in plugin_requirements(decl.plugin_metadata or {}):
                if needed not in installed:
                    logger.warning("Server '%s' (plugin '%s') needs plugin '%s', which is not installed",
                                   name, decl.type, needed)
                    self.problems.append(f"server '{name}': needs plugin '{needed}', which is not installed")

    def _declare_offered(self) -> None:
        """Declare the servers plugin types offer beyond the config: a factory with ``offered_servers(config) -> {name:
        entry}`` (stategraph_machine: the machines whose file has an ``agent:`` block)."""
        for type_name, factory in sorted(self._plugins.items()):
            offer = getattr(factory, "offered_servers", None)
            if offer is None:
                continue
            try:
                offered = dict(offer(self.config) or {})
            except Exception as e:  # a broken offer costs its servers, not the start
                logger.warning("Plugin '%s' could not offer its servers: %s", type_name, e, exc_info=True)
                self.problems.append(f"plugin '{type_name}': offered_servers failed: {e}")
                continue
            for name, entry in offered.items():
                try:
                    self.declare(name, entry, offered_by=type_name)
                except ValueError as e:
                    logger.warning("Plugin '%s' offers server '%s': %s", type_name, name, e)
                    self.problems.append(f"server '{name}' offered by '{type_name}': {e}")

    def declare(self, name: str, entry: dict, *, offered_by: str) -> ServerDecl:
        """Declare a server no config file names, from its config ``entry`` (what ``plugins.servers`` would hold). It
        enters ``config.plugins.servers`` too, for the lookups by name. start() builds it; after a start,
        ``materialize(name)`` does. Raises ValueError for a name that is taken and an entry that does not resolve."""
        servers = self.config.plugins.servers
        if name in servers or name in self._decls:
            raise ValueError("the name is taken by a configured server")
        try:
            servers[name] = ToolServerConfig.model_validate(entry)
            merged = get_tool_server_config(name, self.config)
            factory = self._plugins.get(merged.type) if merged is not None else None
            if factory is None:
                raise ValueError(f"unknown type '{getattr(merged, 'type', None)}'")
        except Exception as e:
            servers.pop(name, None)
            raise ValueError(f"not declared: {e}") from e
        decl = self._decls[name] = ServerDecl(
            name=name, type=merged.type, server_config=merged, factory=factory,
            plugin_metadata=getattr(factory, "_plugin_metadata", None), offered_by=offered_by)
        logger.info("Declared server '%s' (type %s), offered by plugin '%s'", name, merged.type, offered_by)
        return decl

    def carry_offered(self, config: AgentSystemConfig) -> None:
        """Put the servers plugins offered at the start into *config*, read afresh by a reload, which knows only its
        files -- as their plugin offers them now, so an edited ``agent:`` block of a machine reaches its running agent.
        A name no longer offered, or an offer that fails, keeps the entry it runs on; a new one waits for a start."""
        servers = config.plugins.servers if config.plugins else None
        if servers is None:
            return
        offers: dict[str, dict] = {}
        for type_name in {decl.offered_by for decl in self._decls.values() if decl.offered_by is not None}:
            offer = getattr(self._plugins.get(type_name), "offered_servers", None)
            try:
                offers[type_name] = dict(offer(config) or {}) if offer is not None else {}
            except Exception as e:  # the running entries stay
                logger.warning("Plugin '%s' could not offer its servers on reload: %s", type_name, e, exc_info=True)
                offers[type_name] = {}
        for name, decl in self._decls.items():
            if decl.offered_by is None or name in servers or name not in self.config.plugins.servers:
                continue
            entry = offers.get(decl.offered_by, {}).get(name)
            try:
                if entry is not None:
                    # The entry it runs on from now: what a later failing offer falls back to, not the start's.
                    self.config.plugins.servers[name] = ToolServerConfig.model_validate(entry)
                servers[name] = self.config.plugins.servers[name]
            except Exception as e:
                logger.warning("Server '%s' offered by '%s' does not validate on reload, keeps its entry: %s",
                               name, decl.offered_by, e)
                servers[name] = self.config.plugins.servers[name]

    def declarations(self) -> dict[str, ServerDecl]:
        return dict(self._decls)

    def describe(self, name: str) -> Optional[ServerDecl]:
        """What is known about a server without building it."""
        return self._decls.get(name)

    def view(self, name: str) -> Optional[ServerView]:
        """Whether *name* is an agent, who sees it and who may run it: from the instance if it is built, else from the
        declaration. None where the declaration cannot answer; the caller then asks the instance.

        Only a lazy declaration can: it promises an Agent, and its visibility is what the instance gets. Of any other
        type nobody knows without building it whether it is an agent, and a plain tool server has no visibility: its
        declaration reads "private", which would take it out of every agent's tool list. A start that builds the lazy
        ones only on demand is planned; today all are built.
        """
        instance = self.registry._servers.get(name)
        if instance is not None:
            from .servers.agent.server import Agent
            is_agent = isinstance(instance, Agent)
            return ServerView(
                name=name,
                is_agent=is_agent,
                tool_public=bool(getattr(instance, "_tool_public", True)),
                tool_visible=bool(getattr(instance, "_tool_visible", True)),
                built=True,
                # a config reload refreshes the instance's (Agent.reload_config)
                min_role=instance.min_role if is_agent else None,
            )

        decl = self._decls.get(name)
        if decl is None or not decl.lazy:
            return None
        visibility = decl.visibility
        metadata = decl.server_config.metadata
        return ServerView(
            name=name,
            is_agent=True,
            tool_public=visibility in ("ui", "both"),
            tool_visible=visibility in ("tool", "both"),
            built=False,
            min_role=metadata.min_role if metadata else None,
        )

    def validate(self) -> list[str]:
        """What is wrong with the agents a lazy declaration promises, found without building them and logged as errors:
        a missing ``agent_config``, a primary profile whose ``model_ref`` no model entry has, a ``system_template``
        without a file. The rest the config load has judged.

        Lazy ones only: every other declaration carries an inherited ``agent_config`` too, a file server included,
        whose unused LLM profile is no error. An agent of another type names its broken LLM config in ``Agent.__init__``.

        Raises nothing: an agent without a usable LLM is built all the same.
        """
        findings: list[str] = []
        for name, decl in self._decls.items():
            if not decl.lazy:
                continue
            findings.extend(self._findings_for(name, decl))
        return findings

    def _findings_for(self, name: str, decl: ServerDecl) -> list[str]:
        agent_config = decl.server_config.agent_config
        if agent_config is None:
            # the only finding that takes the server down: Agent.__init__ raises on it
            return [self._report(name, "has no agent_config")]

        from .llm.factory import resolve_llm_config_for_agent

        findings = []
        try:
            resolve_llm_config_for_agent(self.config, agent_config)
        except Exception as e:
            findings.append(self._report(name, f"LLM config does not resolve: {e}"))

        # an agent with a system_prompt never opens its template (PromptRenderer)
        template = agent_config.system_template
        if template and not agent_config.system_prompt and not Path(template).is_file():
            findings.append(self._report(name, f"system_template '{template}' does not exist"))
        return findings

    @staticmethod
    def _report(name: str, problem: str) -> str:
        finding = f"agent '{name}': {problem}"
        logger.error("Lazy agent validation -- %s", finding)
        return finding

    def start(self) -> "Runtime":
        """Build every declared server, in config order."""
        from .plugins.tool_adapter import plugin_tool_registry

        Runtime.last_started = self
        plugin_tool_registry.plugin_factories.update(self._plugins)  # what its register_plugin builds from
        self.config_findings = self.validate()
        for name in list(self._decls):
            self._build_logged(name)
        try:
            logger.info("Registered tool servers: %s", ", ".join(self.registry.list()))
        except Exception:
            logger.debug("Could not list registered servers after bootstrap")
        return self

    def _build_logged(self, name: str) -> Any:
        """Build *name*; a failure is logged and kept as a problem, so one broken server does not take the process with
        it. In a test's directory it is raised as well."""
        decl = self._decls[name]
        try:
            return self.materialize(name)
        except Exception as e:
            if decl.factory is not None:
                logger.exception("Failed to instantiate plugin '%s' for server '%s': %s",
                                 decl.type, name, e)
            else:
                logger.exception("Failed to instantiate agent '%s': %s", name, e)
            self.problems.append(f"server '{name}': failed to start: {e}")
            if _in_test_cwd():
                raise
            return None

    def materialize(self, name: str) -> Any:
        """The one build path: construct, register in both registries, give an agent what it shares. A name that is
        registered already is handed back as it is. Raises KeyError for a name nobody declared."""
        existing = self.registry._servers.get(name)
        if existing is not None:
            return existing

        decl = self._decls.get(name)
        if decl is None:
            raise KeyError(name)

        instance = self._construct(decl)
        if decl.lazy:
            # The manifest promised an Agent, and view() answered by it. Refused though it would work: a wrong `lazy`
            # has to show at the first start, not when a server is first built on demand.
            from .servers.agent.server import Agent
            if not isinstance(instance, Agent):
                raise TypeError(
                    f"server '{name}': type '{decl.type}' declares lazy = true in its "
                    f"manifest but built a {type(instance).__name__}, not an Agent")
        self.registry.register(name, instance)

        if decl.factory is not None:
            # A direct ``type: agent`` is no plugin's server: it stays out of the plugin registry and keeps the
            # flags Agent.__init__ sets, both False -- neither listed nor offered as a tool, whatever its
            # metadata says.
            from .plugins.tool_adapter import plugin_tool_registry
            plugin_tool_registry.register_existing_plugin_instance(
                name, instance, self.config, decl.server_config)

            decl.apply_to(instance, self.registry)
        if self._session_service is not None:
            from .servers.agent.server import Agent
            if isinstance(instance, Agent):
                instance._session_service = self._session_service
        return instance

    def _construct(self, decl: ServerDecl) -> Any:
        if decl.factory is not None:
            # An agent's factory takes the shared registry as well: its __init__ needs it (plugins/factory_utils).
            if getattr(decl.factory, "_accepts_registry", False):
                return decl.factory(decl.name, self.config, decl.server_config, registry=self.registry)
            return decl.factory(decl.name, self.config, decl.server_config)

        from .servers.agent.server import Agent
        return Agent(decl.name, self.config, decl.server_config, self.registry)


def configure_process_singletons(config: AgentSystemConfig) -> None:
    """Process-wide setup, once and before any server is built: configuring the cancellation manager replaces it, and
    what was registered in the old one could no longer be cancelled."""
    from .core.cancellation import configure_cancellation_manager
    cancellation = getattr(getattr(config, "logging", None), "cancellation", None)
    if cancellation:
        configure_cancellation_manager(
            cleanup_timeout=cancellation.cleanup_timeout,
            monitor_interval=cancellation.monitor_interval,
        )
