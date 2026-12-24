"""Start and stop of the batch system, and its one queue manager.

Every entry point (API server, agent-cli, agent-run) does the same:

    from agent_system.llm.batch.initialization import init_batch_system, shutdown_batch_system
    
    await init_batch_system(config)
    # ... run your application ...
    await shutdown_batch_system()
"""

from __future__ import annotations

import functools
import inspect
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from ..tls import network_ssl_verify
from .job_tracker import BatchJobTracker, get_job_tracker, set_job_tracker

if TYPE_CHECKING:
    from agent_system.config.models import AgentSystemConfig
    from .queue_manager import BatchQueueManager

logger = logging.getLogger(__name__)

# The one batch queue manager of the process. llm.factory asks for it here as well: clients wrapped
# around a second one would wait for a manager that nobody starts.
_batch_queue_manager: Optional["BatchQueueManager"] = None
_batch_manager_config: Optional["AgentSystemConfig"] = None  # config for lazy creation


def set_batch_queue_manager(manager: Optional["BatchQueueManager"]) -> None:
    """Set (or clear, with None) the global batch queue manager."""
    global _batch_queue_manager
    _batch_queue_manager = manager
    if manager:
        logger.info("Batch queue manager registered globally")


def set_batch_config(config: "AgentSystemConfig") -> None:
    """Store the config `get_batch_queue_manager` creates the manager from."""
    global _batch_manager_config
    _batch_manager_config = config


def get_batch_queue_manager() -> Optional["BatchQueueManager"]:
    """The global batch queue manager -- created (not started) on first use
    when set_batch_config gave a config that enables batch."""
    if _batch_queue_manager is None and _batch_manager_config is not None:
        providers = _batch_models_by_provider(_batch_manager_config, logger)
        if providers:
            set_batch_queue_manager(_create_batch_queue_manager(_batch_manager_config))
    return _batch_queue_manager


def _batch_models_by_provider(config: "AgentSystemConfig", log: logging.Logger) -> Dict[str, List[Any]]:
    """The entries of the models with provider='batch', by their batch_provider and in config order.
    Empty when batch cannot run at all: no batch section, no enabled provider, no such model."""
    batch_config = config.llm_system.batch if config.llm_system else None
    if not batch_config or not any(p.enabled for p in batch_config.providers.values()):
        log.debug("No batch provider enabled, no batch queue manager")
        return {}
    
    by_provider: Dict[str, List[Any]] = {}
    for model_name, model_config in config.llm_system.models.items():
        if model_config.provider != "batch":
            continue
        if not model_config.batch_provider:
            log.warning("Model %s has provider='batch' but no batch_provider", model_name)
            continue
        by_provider.setdefault(model_config.batch_provider, []).append(model_config)
    return by_provider


def _create_batch_queue_manager(config: "AgentSystemConfig") -> "BatchQueueManager":
    """A new, unstarted manager, and the job tracker for its storage path."""
    from .queue_manager import BatchQueueManager
    
    batch_config = config.llm_system.batch
    storage_path = Path(batch_config.storage_path)
    set_job_tracker(BatchJobTracker(storage_path))
    return BatchQueueManager(batch_system_config=batch_config, storage_path=storage_path)


async def init_batch_system(
    config: "AgentSystemConfig",
    custom_logger: Optional[logging.Logger] = None,
) -> Optional["BatchQueueManager"]:
    """Start the batch system when the config has models with provider='batch'.
    
    Starts the global queue manager -- the one the factory already wrapped
    clients around, or a new one --, registers the batch client of every
    provider in use. The manager settles in the background what ended processes
    left running there (`BatchQueueManager.settle_left_jobs`).
    
    Returns:
        The running manager; None when batch is not in use, or could not
        start (logged: the process goes on without it)
    """
    log = custom_logger or logger
    
    providers = _batch_models_by_provider(config, log)
    if not providers:
        return None
    
    try:
        manager = get_batch_queue_manager()
        if manager is None:
            manager = _create_batch_queue_manager(config)
            set_batch_queue_manager(manager)
        if manager._running:
            log.debug("Batch queue manager already running")
            return manager
        if get_job_tracker() is None:
            set_job_tracker(BatchJobTracker(manager.storage_path))
        
        await _register_batch_clients(manager, providers, log, network_ssl_verify(config))
        await manager.start()
        log.info("Batch queue manager started (providers: %s)", list(providers))
        return manager
                    
    except Exception as e:
        log.error("Failed to initialize batch queue manager: %s", e, exc_info=True)
        return None


def _ssl_option(factory: Any, ssl_verify: Optional[bool]) -> Dict[str, Any]:
    """``ssl_verify`` for a factory that takes it: a plugin's ``factory(cfg)`` is a valid one."""
    parameters = inspect.signature(factory).parameters.values()
    takes = any(p.name == "ssl_verify" or p.kind is p.VAR_KEYWORD for p in parameters)
    return {"ssl_verify": ssl_verify} if takes else {}


def _build_batch_client(backend_factory: Any, model_configs: list, ssl_verify: Optional[bool] = None) -> Any:
    """The backend, built from the first of its models' entries, knowing all of them.

    One backend serves every model with its batch_provider, and the line it writes for a request
    takes that model's settings (whether it takes images, its reasoning setup).
    """
    client = backend_factory(model_configs[0], **_ssl_option(backend_factory, ssl_verify))
    if client is not None:
        # By the API model id a request carries; the first entry naming one wins.
        client.model_configs = {}
        for cfg in model_configs:
            client.model_configs.setdefault(cfg.model, cfg)
    return client


async def _register_batch_clients(
    queue_manager: "BatchQueueManager",
    providers: Dict[str, List[Any]],
    log: logging.Logger,
    ssl_verify: Optional[bool] = None,
) -> None:
    """Register the batch client of each provider in use, to be built on first use.
    
    The backends live in the LLM plugins (``provides_batch`` in their plugin.toml). A factory returns
    None when it finds no API key, in the entry or in the environment.
    """
    from agent_system.llm import registry

    for batch_provider, model_configs in providers.items():
        try:
            backend_factory = registry.get_batch_backend(batch_provider)
            if backend_factory is None:
                log.warning(f"Unknown batch provider: {batch_provider}")
                continue
            # The plugin is resolved now, so an unknown or broken provider shows at the start; only
            # the client -- SDK import, HTTP client, API key -- waits for its first use.
            queue_manager.register_batch_client_factory(
                batch_provider, functools.partial(_build_batch_client, backend_factory, model_configs, ssl_verify))
        except Exception as e:
            log.error(f"Failed to register batch client for {batch_provider}: {e}")


async def shutdown_batch_system(
    custom_logger: Optional[logging.Logger] = None,
) -> None:
    """Stop the queue manager (`BatchQueueManager.stop`); what is still tracked is for the next start."""
    log = custom_logger or logger
    
    if _batch_queue_manager:
        try:
            await _batch_queue_manager.stop()
            set_batch_queue_manager(None)
        except Exception as e:
            log.error(f"Error stopping batch queue manager: {e}")
    set_job_tracker(None)
