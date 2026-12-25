"""The FastAPI application: ``build_app`` and ``run()``.

``build_app`` calls the steps above it in an order that matters (logging, the
signing key, the tool servers, the guards around the routes); ``_lifespan``
starts what needs a running loop and takes it down again. The app's own routes
live in ``api/*_routes.py`` and share an ``AppContext`` (api/app_context.py)
that build_app stores on ``app.state.context``; the API's shared services are
in ``app_state``.
"""
from __future__ import annotations

import asyncio
from concurrent.futures import ThreadPoolExecutor
import logging
import os
import secrets
import sys
import time
import types
import uuid
from datetime import datetime
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

import uvicorn
from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from . import app_state
from .api import (
    agent_routes,
    chat_routes,
    event_routes,
    hook_routes,
    page_routes,
    run_control_routes,
    run_event_routes,
    run_routes,
    tool_routes,
)
from .api.app_context import AppContext
from .api.endpoints import router as api_router
from .ui.resources import STATIC_DIR, revalidated
from .ui.routes import router as ui_router
from .core.cancellation import SHUTDOWN, SHUTDOWN_FORCE_SECONDS, get_cancellation_manager, shutdown_window
from .core.session_presence import presence_for
from .tools.base import ToolServerRegistry
from .utils import memory_profiling, profiling
from .utils.logging import setup_role_logging, unblock_console
from .tools.integration import initialize_tools, shutdown_tools
from .llm.batch.initialization import init_batch_system, shutdown_batch_system

# Import services
from .run_events import run_event_store
from .services import ConfigService, ToolServerService
from .services.background_job_manager import get_background_job_manager
from .services.session_archive import SessionArchive

logger = logging.getLogger(__name__)


def __getattr__(name: str) -> Any:
    """The API's shared services under the names they had here (app_state.LEGACY_APP_NAMES).

    For code outside this repository that still reads them from this module;
    everything here reads ``app_state``. Read-only: see _AppModule.
    """
    legacy = app_state.LEGACY_APP_NAMES.get(name)
    if legacy is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(app_state, legacy)


class _AppModule(types.ModuleType):
    """This module, refusing to have the old names of the shared services set or deleted.

    A write could not reach anyone: every reader reads ``app_state``, so
    ``monkeypatch.setattr(app, "_session_service", x)`` would patch nothing, and
    the attribute it leaves behind would shadow ``__getattr__`` for the rest of
    the process. It fails loudly instead, naming where the service lives now.
    """

    def __setattr__(self, name: str, value: Any) -> None:
        self._refuse(name)
        super().__setattr__(name, value)

    def __delattr__(self, name: str) -> None:
        self._refuse(name)
        super().__delattr__(name)

    @staticmethod
    def _refuse(name: str) -> None:
        legacy = app_state.LEGACY_APP_NAMES.get(name)
        if legacy is not None:
            raise AttributeError(
                f"agent_system.app.{name} is read-only: the service lives in "
                f"agent_system.app_state.{legacy} -- set it there")


sys.modules[__name__].__class__ = _AppModule


# Security: Track request_id -> user_id mapping for status stream authorization.
# Owner is core.request_context (usable from agent layer without upward import);
# re-exported here under the historical name for existing importers.
from .core.request_context import (  # noqa: E402
    request_user_map as _request_user_map,  # noqa: F401 - re-export for tests/importers
)

# The routes moved to api/*_routes.py; these names are still imported from here.
from .api.chat_routes import MAX_CHAT_LINE  # noqa: E402,F401
from .api.run_start import (  # noqa: E402,F401
    asks_a_person as _asks_a_person,
    validate_client_request_id as _validate_client_request_id,
)
from .api.session_writes import resolve_agent_for_request  # noqa: E402,F401


#: Workers in the asyncio default executor, which every `asyncio.to_thread` and `run_in_executor(None, ...)` in this
#: process shares. Not Python's default, min(32, cpu_count + 4): that is sized for CPU-bound work, and these threads
#: almost all wait for I/O -- on two cores the hooks would queue for one of six workers until they time out.
ASYNC_EXECUTOR_MAX_WORKERS = 32


def _build_default_executor() -> ThreadPoolExecutor:
    """The process-wide executor for off-loop blocking work."""
    return ThreadPoolExecutor(
        max_workers=ASYNC_EXECUTOR_MAX_WORKERS,
        thread_name_prefix="app_asyncio",
    )


# Lives in llm.capabilities so the command-line entry points share it without
# importing FastAPI; imported here for this module and its tests.
from .llm.capabilities import capability_model_name  # noqa: E402,F401


async def _stop_runs_at(stop: asyncio.Event) -> None:
    """Once ``stop`` is set (app_state.shutdown_event, set as the stop signal arrives): cancel every run with the
    reason SHUTDOWN. Each ends at its next step while uvicorn still waits for the open requests -- a /run waiting for
    its answer gets it -- and its caller resumes it rather than count it cancelled."""
    await stop.wait()
    cancellation = get_cancellation_manager()
    # first: a run starting in between is not missed by the cancel below. Forced soon: a tool call that does not
    # look at its token is cut within shutdown_window, while uvicorn still waits for the request it answers.
    cancellation.cancel_new(SHUTDOWN, force_within=SHUTDOWN_FORCE_SECONDS)
    cancellation.cancel_all(SHUTDOWN, force_within=SHUTDOWN_FORCE_SECONDS)


def _build_entry_agent(entry_name: Optional[str], config, registry, session_service):
    """The API's entry agent: servers.agent.entry.entry_agent -- the registered
    one, or a build from its MERGED server config -- and, when the name is no
    agent here or there is none, one from plugins.default_config: the API cannot
    exit over a config mistake the way the command line does.
    """
    from .servers.agent.server import Agent as CoreAgent
    from .servers.agent.entry import NotAnAgent, entry_agent

    try:
        return entry_agent(entry_name, config, registry, session_service)
    except NotAnAgent as e:
        logger.warning(
            "%s\nThe API runs a generic entry agent from plugins.default_config; default_agent in the config names "
            "the one to run.", e)
    entry_name = entry_name or "agent"
    # Read from the config that was passed in, not from the module-global
    # ConfigService: that global belongs to whichever build_app ran last.
    server_cfg = config.plugins.default_config if config.plugins else None

    if not (server_cfg and server_cfg.agent_config):
        from .config.models import ToolServerConfig, AgentConfig, ToolConfig
        logger.warning(
            "plugins.default_config has no agent_config: the generic agent runs on llm_profile 'normal', without tools")
        server_cfg = ToolServerConfig(type="agent", enabled=True,
                            agent_config=AgentConfig(llm_profile="normal", tools=ToolConfig()))

    agent = CoreAgent(entry_name, config, server_cfg, registry, session_service=session_service)
    if entry_name in registry.list():
        # Only reachable when the name is taken by something that is not an
        # Agent -- registering here would drop that server out of the registry
        # for the rest of the process.
        logger.error(
            "Entry agent '%s' collides with a registered %s -- keeping the registered server",
            entry_name, type(registry.get(entry_name)).__name__
        )
    else:
        registry.register(entry_name, agent)
    return agent


def _default_config_path() -> str:
    """The config the API loads when none is passed: AGENT_CONFIG_PATH, else the
    project's config/config.yaml -- the variable agent-cli and agent-run honour too."""
    from .paths import default_config_path

    return str(default_config_path())


def _gated_agent_names(config) -> list[str]:
    """The enabled servers whose MERGED config declares a role gate (metadata.min_role), sorted.

    Merged, because the gate is inherited along the ``type:`` chain like the
    rest of the metadata: an agent that sets nothing itself can still carry one.
    """
    from .config.settings import get_tool_server_config

    names = []
    for name, server in ((config.plugins.servers or {}).items() if config.plugins else ()):
        if not server.enabled:
            continue
        try:
            merged = get_tool_server_config(name, config)
        except Exception:  # noqa: BLE001 - a start-up warning must not stop the start
            continue
        if merged is not None and merged.metadata is not None and merged.metadata.min_role is not None:
            names.append(name)
    return sorted(names)


def _early_logging() -> None:
    """Log to the console and logs/api.log until the config is read, so that an error in it reaches the file.

    Relative to the working directory, as setup_role_logging resolves it. Where that cannot be written to
    (a service unit without WorkingDirectory) the console is enough: the config may not ask for a file at all.
    """
    handlers: list[logging.Handler] = [logging.StreamHandler()]
    log_file = Path("logs") / "api.log"
    try:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        handlers.insert(0, logging.FileHandler(str(log_file), encoding="utf-8"))
    except OSError:
        pass
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",  # Match Uvicorn format
        handlers=handlers,
        force=True  # Override any existing config
    )


def _banner(*lines: str) -> None:
    logger.info("═" * 80)
    for line in lines:
        logger.info("║  %s", line)
    logger.info("═" * 80)


def _announce_start(config, cfg_path: str) -> None:
    """Say in the log what starts, and which part of the config is empty."""
    _banner(f"AgentSystem API Server STARTING - {datetime.now():%Y-%m-%d %H:%M:%S}",
            f"Version: {config.version}", f"Config: {cfg_path}")
    if not config.llm_system:
        logger.warning("No llm_system configuration loaded")
    plugins = len(config.plugins.servers) if config.plugins else 0
    remote = len(config.external_servers.remote_servers) if config.external_servers else 0
    if plugins or remote:
        logger.debug("tool system loaded with %d plugins and %d remote servers", plugins, remote)
    else:
        logger.warning("No plugins or mcp_servers configuration loaded")


def _session_archive(config) -> SessionArchive:
    """Where old conversation trees move to; the panel reaches it whether or not the sweep is enabled."""
    async def busy_sessions() -> set[str]:
        """Sessions this process runs right now -- never archive one of those."""
        return set(await get_background_job_manager().active_sessions())

    settings = config.session_archive
    return SessionArchive(
        app_state.session_manager,
        archive_path=settings.archive_path,
        retention_days=settings.retention_days,
        sweep_interval_hours=settings.sweep_interval_hours,
        first_sweep_delay_seconds=settings.first_sweep_delay_seconds,
        max_trees_per_sweep=settings.max_trees_per_sweep,
        presence=presence_for(config),
        busy_sessions=busy_sessions,
        backup_retention_days=settings.backup_retention_days,
        archive=settings.enabled,
    )


async def _start_tools(app: FastAPI, config) -> None:
    """Start the tool servers and mount what the plugins serve. A failure does not stop the API: it goes to the
    log and to ``app_state.tools_error``, which GET /tools/status and the System panel show."""
    app_state.tools_error = None
    try:
        await init_batch_system(config, custom_logger=logger)

        tool_integration = await initialize_tools(config, app)
        tool_integration.servers_bootstrapped = True   # an app built after this one takes them over (_wire_registry)
        app_state.tool_integration = tool_integration
        app_state.tool_server_service = ToolServerService(tool_integration, config)
        from .tools import integration as _tools_mod
        _tools_mod.tool_integration = tool_integration
        logger.info("tool integration and services initialized for API")

        from .plugins.web_adapter import plugin_web_registry
        plugin_web_registry.apply_to_app(app, auth_config=config.auth)
        logger.info("Plugin web capabilities applied to app with security enforcement")
    except Exception as e:
        app_state.tools_error = f"Starting the tools failed: {str(e) or type(e).__name__}"
        logger.exception("Failed to initialize tool integration for API: %s", e)


async def _start_background(app: FastAPI, config) -> list[asyncio.Task]:
    """What works beside the requests; returns the tasks that the shutdown cancels."""
    tasks = []
    archive = app.state.session_archive
    if config.session_archive.enabled or config.session_archive.backup_retention_days > 0:
        tasks.append(asyncio.create_task(archive.sweep_loop()))
        logger.info("SessionArchive sweep loop started: every %.1f h, first in %.0f s",
                    archive.sweep_interval_hours, archive.first_sweep_delay_seconds)
    if config.logging.enabled and config.logging.retention_days > 0:
        from .utils.log_retention import retention_loop
        tasks.append(asyncio.create_task(retention_loop(config.logging.retention_days)))
        logger.info("Log retention started: lines are kept %d days", config.logging.retention_days)
    # Finished jobs keep only how their run ended once COMPLETED_JOB_TTL is past.
    await get_background_job_manager().start_cleanup_task()
    return tasks


async def _start_profilers() -> None:
    if profiling.PROFILING_ENABLED:
        await profiling.start_profiling()
    if memory_profiling.MEMORY_PROFILING_ENABLED:
        if not profiling.PROFILING_ENABLED:
            profiling.setup_profiling_logger()
        await memory_profiling.start_memory_profiling()


async def _stop_profilers() -> None:
    if profiling.PROFILING_ENABLED:
        await profiling.stop_profiling()
    if memory_profiling.MEMORY_PROFILING_ENABLED:
        await memory_profiling.stop_memory_profiling()


async def _shut_down(app: FastAPI, stop_runs: asyncio.Task, background: list[asyncio.Task],
                     closing_woken: list[asyncio.Future] = ()) -> None:
    """Take down what the start built, the tools last. A step that fails is logged and the next one runs: plugin
    processes that nobody stops outlive the server."""
    _banner("AgentSystem API Server SHUTTING DOWN")
    jobs = get_background_job_manager()

    async def end_streams_and_cancel_runs():
        app_state.shutdown_event.set()
        await stop_runs  # the runs cancelled with SHUTDOWN, also where no signal set the event
        await asyncio.sleep(0.1)  # the streams notice and exit

    async def let_the_runs_end():
        # The cancelled runs end at their next step: let them, before their tools go -- at most until the force of
        # the stop's cancel has cut what they left running.
        window = shutdown_window(get_cancellation_manager().monitor_interval)
        still = await jobs.settle(window)
        if still:
            logger.warning("%d run(s) still running after the stop; shutting down under them", still)
        pending_woken = [t for t in closing_woken if not t.done()]
        if pending_woken:
            _, left = await asyncio.wait(pending_woken, timeout=min(window, 5.0))
            for task in left:
                task.cancel()
            if left:   # bounded: a run that swallows its cancel must not keep the tools from being stopped
                _, stuck = await asyncio.wait(left, timeout=2.0)
                if stuck:
                    logger.warning("%d woken run(s) still running after their cancel; shutting down under them",
                                   len(stuck))

    async def stop_background():
        for task in background:
            task.cancel()
        await asyncio.gather(*background, return_exceptions=True)

    async def stop_batch_system():
        await shutdown_batch_system(custom_logger=logger)

    for step in (end_streams_and_cancel_runs, let_the_runs_end, jobs.stop_cleanup_task, stop_background,
                 app.state.session_archive.stop, _stop_profilers, stop_batch_system, shutdown_tools):
        try:
            await step()
        except Exception:  # noqa: BLE001 - the steps after it still have to run
            logger.exception("Shutdown: %s failed; going on", getattr(step, "__name__", step))
    _banner("AgentSystem API Server STOPPED")


@asynccontextmanager
async def _lifespan(app: FastAPI, config):
    """Start what needs the running loop, serve, and take it down again."""
    from .services import lifecycle
    from .utils import sandbox_core

    lifecycle.disarm_exit_deadline()
    sandbox_core.warn_tmpdir_if_below_dev()
    app_state.app_start_time = time.time()
    # This start's id, before any request is answered: a caller that watches a run tells by it that the process
    # answering is not the one that took the run (the pid stays the same across a restart that execs itself).
    app_state.boot_id = uuid.uuid4().hex
    # The commit this process starts from: the System panel compares it
    # with the checked-out one to say a restart would deploy newer code.
    from .services.system_status import record_start
    await asyncio.to_thread(record_start)

    asyncio.get_running_loop().set_default_executor(_build_default_executor())

    app_state.shutdown_event = asyncio.Event()
    stop_runs = asyncio.ensure_future(_stop_runs_at(app_state.shutdown_event))
    from .api import woken_runs

    try:
        # A session this API wakes runs its woken turn here, as a job the chat can follow and stop
        # (api/woken_runs.py). Before the plugins: one rings as it starts; its turn waits for ready() below.
        woken_runs.install(app)

        # Here, in a thread: opened by its first use it would hold up the loop for as long as another process
        # writes to its file. The first use tries again if this fails.
        try:
            await asyncio.to_thread(run_event_store)
        except Exception:
            logger.warning("The run events could not be opened", exc_info=True)

        await _start_tools(app, config)

        # Accounts deleted where the plugins were not built (agent-cli users delete): the plugins,
        # built now, remove what they hold for them (services/user_data.py).
        from .services.user_data import finish_pending_removals
        try:
            finished = await finish_pending_removals()
            if finished:
                logger.info("Removed the plugin data of %d deleted users", finished)
        except Exception:  # noqa: BLE001 - the app starts all the same; the ledger stays for the next start
            logger.warning("Removing the plugin data of deleted users failed", exc_info=True)

        background = await _start_background(app, config)
        woken_runs.ready()
        _banner("AgentSystem API Server READY - accepting connections")
        await _start_profilers()

        # The shutdown event is set as the stop signal arrives, not only in the shutdown below: uvicorn runs that
        # after it waited for the open connections, and a browser's run-events stream ends only on this event.
        # Here, last: uvicorn listens only once the startup is done, so no stream is open before.
        from .services.lifecycle import announce_stop
        undo_announce_stop = announce_stop(app_state.shutdown_event)
    except BaseException:
        closing_woken = woken_runs.close()  # a start that fails ends the app as well: cancel waiting turns & release holds
        if closing_woken:
            await asyncio.gather(*closing_woken, return_exceptions=True)
        stop_runs.cancel()
        raise

    closing_woken: list[asyncio.Future] = []
    yield_failed = False
    try:
        yield
    except BaseException:
        yield_failed = True
        stop_runs.cancel()
        raise
    finally:
        undo_announce_stop()  # the signal handlers as they were, also when the app ends by an error
        closing_woken = woken_runs.close()  # nobody woken from here on, in this process or in one of its own
        if yield_failed and closing_woken:
            for t in closing_woken:
                t.cancel()
            await asyncio.wait(closing_woken, timeout=2.0)
        if yield_failed and app_state.shutdown_event.is_set():
            lifecycle.arm_exit_deadline()
    signalled = app_state.shutdown_event.is_set()  # by announce_stop: the process is going down
    try:
        await _shut_down(app, stop_runs, background, closing_woken)
    finally:
        # An app that ended without a stop signal (a test's lifespan, an app started again in the same process):
        # a run that starts from here is not cancelled as it starts. After a signal the process is going down,
        # and asyncio.run still cancels every task left: code that swallows that cancel and calls again must
        # not start a fresh run.
        if not signalled:
            get_cancellation_manager().cancel_new(None)
        else:
            lifecycle.arm_exit_deadline()


def _wire_registry(config) -> tuple[ToolServerRegistry, Any]:
    """The registry with the plugin servers built, and the entry agent in it."""
    from .servers.agent.server import Agent

    registry = ToolServerRegistry()
    built = app_state.tool_integration
    if built and built.servers_bootstrapped:
        # An earlier app of this process built the servers: take them over, the agents with this app's session service.
        for name in built.plugin_registry.list_servers():
            server = getattr(built.plugin_registry.get_server(name), "plugin_server", None)
            if server is None:
                continue
            if isinstance(server, Agent):
                server._session_service = app_state.session_service
            registry.register(name, server)
    else:
        registry = app_state.initialization_service.bootstrap_and_inject(registry=registry, inject_sessions=True)
        if built:
            built.servers_bootstrapped = True

    # The registered agent, rewired to this registry and session service
    # (bootstrap built it without one), or a build. No server overrides are
    # applied on top: the Runtime built it from the MERGED server config,
    # which is where those overrides come from.
    from .config.settings import default_agent_name
    agent = _build_entry_agent(default_agent_name(config), config, registry, app_state.session_service)

    # A cancel walks every agent that may own the request, and falls back to the entry agent.
    get_background_job_manager().set_agent_registry(registry=registry, default_agent=agent)
    return registry, agent


def _warn_open_gates(config) -> None:
    """The agent role gate (metadata.min_role) compares account roles; with auth off there are none, and every
    gate stays open. Said once, at start."""
    gated_agents = _gated_agent_names(config)
    if gated_agents:
        logger.warning(
            "auth is disabled: the role gate (metadata.min_role) of %d agent(s) is not "
            "enforced, anyone who reaches the API may run them: %s",
            len(gated_agents), ", ".join(gated_agents))


def _first_admin(db, auth) -> None:
    """Create the default admin in a store without users."""
    if db.list_users(limit=1):
        return
    from pydantic import ValidationError

    from .auth.models import UserCreate, UserRole, validation_reasons

    try:
        password = auth.default_admin_password or secrets.token_urlsafe(16)
        db.create_user(UserCreate(
            username=auth.default_admin_username,
            email=auth.default_admin_email,
            password=password,
            full_name="Default Administrator",
            role=UserRole.ADMIN,
            is_active=True
        ))
        # The password goes to the console (docker compose logs) only, never through the logger:
        # logs/api.log would keep it readable, and a log level above WARNING would drop it unseen.
        logger.warning("Default admin %r created; its password is shown on the console, once",
                       auth.default_admin_username)
        print(f"\nDefault admin created -- save these credentials, the log file does not hold them:\n"
              f"  Username: {auth.default_admin_username}\n"
              f"  Password: {password}\n", file=sys.stderr, flush=True)
    except Exception as e:
        # a configured password the model refuses would stand in pydantic's own text
        reason = validation_reasons(e) if isinstance(e, ValidationError) else e
        logger.error(f"Failed to create default admin user: {reason}")


def _include_routes(app: FastAPI) -> None:
    """The app's own routes. FastAPI matches in order: /agents/{name}/... comes before /agents/debug/{name}/...."""
    # The session routes take an optional user: with auth off a request acts as
    # "anonymous", the user its runs are made as. The shell's session list reads
    # them either way, so they are mounted either way. /{id}/messages and
    # /{id}/restore still want a signed-in user and answer 401 with auth off.
    from .api.session_endpoints import session_router
    app.include_router(session_router)
    app.include_router(page_routes.health_router)
    app.include_router(agent_routes.router)
    app.include_router(run_routes.router)
    app.include_router(event_routes.router)
    app.include_router(run_control_routes.router)
    app.include_router(page_routes.router)
    app.include_router(tool_routes.router)
    app.include_router(chat_routes.router)
    app.include_router(hook_routes.router)
    app.include_router(run_event_routes.router)
    app.include_router(page_routes.favicon_router)


def build_app(config_path: Optional[str] = None) -> FastAPI:
    """Build and configure the FastAPI application."""
    cfg_path = config_path or _default_config_path()
    _early_logging()
    app_state.config_service = ConfigService()
    config = app_state.config_service.load_config(config_path=cfg_path)
    unblock_console()  # a console that stops reading must not stop the server
    _announce_start(config, cfg_path)

    # get_batch_queue_manager() creates the manager on first use, from this config
    from .llm.factory import set_batch_config
    set_batch_config(config)
    if config.status:
        from .tools.status import status_bus
        status_bus.default_queue_maxsize = config.status.queue_maxsize

    from .services.initialization_service import InitializationService
    app_state.initialization_service = InitializationService(config)
    app_state.session_manager = app_state.initialization_service.session_manager
    app_state.session_service = app_state.initialization_service.session_service
    app_state.session_archive = _session_archive(config)
    # A person may be at this process: its turns are told as runs (who works, on which step, below whom).
    from .core.turn_runs import report_turns
    report_turns()

    app = FastAPI(title="Agent System", lifespan=lambda app: _lifespan(app, config))
    app.state.session_manager = app_state.session_manager
    app.state.session_archive = app_state.session_archive

    # Initialize security enforcer (always created, respects auth.enabled)
    from .auth.enforcement import EndpointSecurityEnforcer
    _security_enforcer = EndpointSecurityEnforcer(config.auth)
    logger.info(f"Security enforcer initialized: auth.enabled={config.auth.enabled}, "
                f"anonymous_access={config.auth.anonymous_access.enabled}")

    # Mount static files. disable_cache: asked for again before each use -- the plugins'
    # static files follow the same rule (PluginWebRegistry.apply_to_app reads it here)
    app.state.revalidate_static = config.network.disable_cache
    if STATIC_DIR.exists():
        static_files = StaticFiles(directory=str(STATIC_DIR))
        app.mount("/static", revalidated(static_files) if app.state.revalidate_static else static_files, name="static")

    env_level = os.getenv("AGENT_LOG_LEVEL")
    if env_level:
        logger.info("Overriding log level from environment: %s", env_level)
        config.logging.level = env_level
    log_file = setup_role_logging(config.logging, "api")
    if log_file:
        logger.info("Logging initialized, file=%s", log_file)

    # The JWT signing key, before any tool server starts -- a key the server
    # refuses (auth.security.check_secret_key) stops it here, not after the
    # whole bootstrap, which a service manager repeats on every restart --
    # and after the role logging, so a published key's error reaches logs/api.log.
    from .auth.security import check_auth_enabled
    check_auth_enabled(bool(config.auth and config.auth.enabled))
    if config.auth and config.auth.enabled:
        from .auth.security import set_jwt_config

        set_jwt_config(
            secret_key=config.auth.secret_key,
            algorithm=config.auth.algorithm,
            expire_minutes=config.auth.access_token_expire_minutes,
            refresh_expire_days=config.auth.refresh_token_expire_days,
            reject_default_key=config.auth.reject_default_secret_key,
            session_max_days=config.auth.session_max_days,
        )

    registry, agent = _wire_registry(config)
    app_state.app_registry = app_state.registry = registry

    app.state.agent = agent
    app.state.tool_registry = registry
    app.state.config = config
    # The Runtime that built the registry: it knows every DECLARED server, not
    # just the built ones, and is the only place that builds one.
    app.state.runtime = app_state.initialization_service.runtime
    # For the deliberate config reload (POST /admin/reload-config, `agent-cli
    # reload`): the service + path let the endpoint re-parse the on-disk config.
    app.state.config_service = app_state.config_service
    app.state.config_path = cfg_path
    # The auth this process enforces -- the enforcer and the middleware were built
    # from it, and a reload (which replaces app.state.config) does not rebuild
    # them. Routers outside this function judge the agent role gate by it.
    app.state.auth_config = config.auth
    # What the app's own routes (api/*_routes.py) share -- this config, the entry
    # agent and the enforcer above -- reached through Depends(app_context).
    app.state.context = AppContext(app=app, config=config, agent=agent, config_path=cfg_path,
                                   security_enforcer=_security_enforcer)
    if not config.auth.enabled:
        _warn_open_gates(config)

    app.include_router(api_router)
    app.include_router(ui_router)
    # /debug/health and /debug/memory always, /debug/profile while AGENT_ENABLE_PROFILING=1
    from .api.debug_endpoints import router as debug_router
    app.include_router(debug_router)
    if profiling.PROFILING_ENABLED:
        profiling.add_profiling_middleware(app)

    # Initialize authentication system if enabled
    if config.auth and config.auth.enabled:
        logger.info("Multi-user authentication enabled, initializing auth system...")

        # Setup auth database and configuration
        from .auth.database import setup_database, user_db_path

        # Setup database -- at the path every other reader of the store resolves
        # (user_db_path): Path("") would have made an empty setting ".".
        db_path = user_db_path(config.auth.database_path)
        db = setup_database(db_path)
        logger.info(f"User database initialized at: {db_path}")

        _first_admin(db, config.auth)

        # Include auth and admin routers
        from .api.auth_endpoints import router as auth_router
        from .api.admin_endpoints import router as admin_router

        app.include_router(auth_router)
        app.include_router(admin_router)

        logger.info("Authentication system initialized successfully")
    else:
        logger.info("Multi-user authentication is disabled")

    from .auth.middleware.setup import install_request_guards
    install_request_guards(app, config.auth)

    _include_routes(app)

    # Last, so outermost: a remote client meets it before any other layer.
    from .auth.remote_paths import install as install_remote_path_guard
    install_remote_path_guard(app, config.network)

    return app


def run() -> None:
    """Run the FastAPI server with proper configuration."""
    from . import own_console
    if own_console.needed():  # Windows: off the terminal's console first, or a stuck one freezes the server
        raise SystemExit(own_console.relaunch_restarting("agent_system.app:run", []))

    # Set UTF-8 environment for Windows compatibility
    os.environ.setdefault('PYTHONUTF8', '1')
    os.environ.setdefault('PYTHONIOENCODING', 'utf-8')

    # Build the application (loads config internally)
    app_obj = build_app()

    # Get config from global ConfigService (already loaded in build_app)
    config = app_state.config_service.get_config()

    # Get server configuration
    host = os.getenv("HOST") or config.network.host or "127.0.0.1"
    port_env = os.getenv("PORT")
    port = int(port_env) if port_env else int(getattr(config.network, "port", 8000))

    # Configure log level. Allow AGENT_LOG_LEVEL to override for the running
    # uvicorn process as well so console logging can be forced without editing
    # config.yaml.
    uvicorn_log_level = (os.getenv("AGENT_LOG_LEVEL") or (config.logging.level if config.logging.enabled else "info")).lower()

    # Run the server - uvicorn handles SIGINT/SIGTERM gracefully by default
    logger.info("Starting FastAPI server on %s:%s", host, port)

    from .config.models.system import CancellationConfig
    from .services import lifecycle
    lifecycle.mark_managed()  # started here: an admin's "restart" ends in finish() below, which starts it anew
    # How long uvicorn waits for the open requests after the stop signal: as long as the runs it cancels take to end
    # (a /run waiting for its answer gets it), and no longer -- an open stream does not hold up a stop. The settle of
    # the detached runs after it is bounded by the same window (and finds them ended, cancelled at the same signal),
    # so with the default monitor round an admin restart's shutdown_tools has at least half of its
    # 2 x lifecycle.GRACE_SECONDS left before the forced exit.
    cancel_config = getattr(config.logging, "cancellation", None) or CancellationConfig()
    uvicorn.run(
        app_obj,
        host=host,
        port=port,
        log_level=uvicorn_log_level,
        access_log=config.logging.enabled,
        timeout_graceful_shutdown=shutdown_window(cancel_config.monitor_interval),
        use_colors=False,
        log_config=None  # Disable uvicorn's logging config to preserve our setup
    )
    lifecycle.finish()


if __name__ == "__main__":
    # python -m agent_system.app runs this file as __main__, a second copy of the module beside the
    # agent_system.app the rest of the code imports: start the server the way agent-api does instead.
    from agent_system.own_console import api
    api()
