"""The start of the batch system against the shapes the config can have.

`llm_system.batch.providers` is a dict (the provider vocabulary belongs to the
plugins). Some callers of `init_batch_system` have no exception handler: raised
there, a mistake about that shape takes the whole bootstrap down.
"""
from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest

REPO_ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))

from agent_system.config.models import (
    AgentSystemConfig, BatchProviderConfig, BatchSystemConfig, LLMModelConfig,
    LLMSystemConfig,
)
from agent_system.llm.batch import initialization
from agent_system.llm.batch.job_tracker import set_job_tracker


@pytest.fixture(autouse=True)
def _no_manager_left_behind(monkeypatch):
    """init_batch_system takes the global manager when there is one: each test starts without."""
    monkeypatch.setattr(initialization, "_batch_queue_manager", None)
    monkeypatch.setattr(initialization, "_batch_manager_config", None)
    yield
    set_job_tracker(None)


def _config(tmp_path, *, with_batch_model=True, **providers):
    models = {"plain": LLMModelConfig(provider="ollama", model="q")}
    if with_batch_model:
        models["batched"] = LLMModelConfig(
            provider="batch", model="m", batch_provider="gemini")
    return AgentSystemConfig(llm_system=LLMSystemConfig(
        models=models,
        batch=BatchSystemConfig(storage_path=str(tmp_path),
                                providers=providers),
    ))


class TestTheStartSurvivesTheConfigShape:
    @pytest.mark.asyncio
    async def test_init_batch_system_runs(self, tmp_path):
        with patch.object(initialization, "_register_batch_clients", AsyncMock()), \
             patch("agent_system.llm.batch.queue_manager.BatchQueueManager.start",
                   AsyncMock()):
            manager = await initialization.init_batch_system(
                _config(tmp_path, gemini=BatchProviderConfig(
                    enabled=True, cancel_on_startup=False)))
        assert manager is not None

    @pytest.mark.asyncio
    async def test_no_enabled_provider_is_not_a_crash(self, tmp_path):
        assert await initialization.init_batch_system(
            _config(tmp_path, gemini=BatchProviderConfig(enabled=False))) is None

    @pytest.mark.asyncio
    async def test_no_providers_configured_is_not_a_crash(self, tmp_path):
        """A config that names no provider disables batch — the honest
        reading, and it must not raise on the way there."""
        assert await initialization.init_batch_system(_config(tmp_path)) is None


@pytest.mark.asyncio
@pytest.mark.parametrize("takes", ["ssl_verify", "keywords", "entry only"])
async def test_the_backend_gets_the_networks_ssl_verify(tmp_path, monkeypatch, takes):
    """A plugin whose factory takes the model entry alone is built as before."""
    from unittest.mock import MagicMock

    from agent_system.config.models.system import NetworkConfig
    from agent_system.llm import registry

    built = []

    def with_ssl_verify(cfg, ssl_verify=None):
        built.append((cfg.model, ssl_verify))
        return MagicMock(close=AsyncMock())

    def with_keywords(cfg, **kwargs):
        return with_ssl_verify(cfg, **kwargs)

    def with_entry_only(cfg):
        built.append((cfg.model,))
        return MagicMock(close=AsyncMock())

    factories = {"ssl_verify": with_ssl_verify, "keywords": with_keywords, "entry only": with_entry_only}
    monkeypatch.setattr(registry, "get_batch_backend", lambda name: factories[takes])
    config = _config(tmp_path, gemini=BatchProviderConfig(enabled=True))
    config.network = NetworkConfig(ssl_verify=False)
    manager = await initialization.init_batch_system(config)
    try:
        assert manager.has_batch_client("gemini")
    finally:
        await initialization.shutdown_batch_system()

    assert built == ([("m",)] if takes == "entry only" else [("m", False)])
