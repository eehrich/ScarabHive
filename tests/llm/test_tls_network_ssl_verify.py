"""``network.ssl_verify`` is read through one helper, by the LLM clients and by the plugins that make HTTP calls."""
import asyncio
import ssl
from types import SimpleNamespace

import httpx
import pytest

from agent_system.config.models import AgentSystemConfig, NetworkConfig
from agent_system.llm import registry
from agent_system.llm.factory import create_llm_from_profile
from agent_system.llm.models import LLMServerError
from agent_system.llm.tls import network_ssl_verify


def test_the_network_setting_is_read():
    config = AgentSystemConfig()
    config.network.ssl_verify = False
    assert network_ssl_verify(config) is False
    config.network.ssl_verify = True
    assert network_ssl_verify(config) is True


def test_no_network_section_is_the_default():
    assert network_ssl_verify(SimpleNamespace()) is True
    assert network_ssl_verify(SimpleNamespace(network=None), default=False) is False


def test_the_plugins_follow_it():
    from unittest.mock import MagicMock

    from plugins.weather.server import WeatherServer
    from plugins.web_scraper.server import WebScraperServer

    config = AgentSystemConfig()
    config.network.ssl_verify = False
    server_config = MagicMock(proxies=None)
    assert WeatherServer("weather", config, server_config).ssl_verify is False
    assert WebScraperServer("web", config, server_config).ssl_verify is False


def test_a_config_that_does_not_name_it_verifies():
    assert network_ssl_verify(AgentSystemConfig()) is True
    assert network_ssl_verify(AgentSystemConfig(network={"port": 9000})) is True
    assert network_ssl_verify(AgentSystemConfig(network={"ssl_verify": False})) is False


@pytest.mark.parametrize("network, checked", [
    ({}, True), ({"network": {"port": 9000}}, True), ({"network": {"ssl_verify": False}}, False),
], ids=["no section", "section without the key", "switched off"])
async def test_a_chat_client_checks_certificates_unless_the_config_says_no(monkeypatch, network, checked):
    """These clients carry the provider keys: only a config that asks for it may send them unchecked."""
    from plugins.llm_common import transport

    contexts = []

    def no_network(url, timeout, verify):
        contexts.append(verify)
        raise RuntimeError("no network in this test")
    monkeypatch.setattr(registry, "build_client", registry._orig_build_client)
    config = AgentSystemConfig(**network, llm_system={
        "models": {"m": {"provider": "openai_httpx", "model": "x/y", "api_key": "sk-test"}},
        "profiles": {"p": {"model_ref": "m"}}})

    monkeypatch.setattr(transport, "http_client", no_network)
    with pytest.raises(LLMServerError, match="no network in this test"):
        await create_llm_from_profile(config, "p").chat_tools([{"role": "user", "content": "hi"}], [])

    [context] = contexts
    assert (context.verify_mode is ssl.CERT_REQUIRED, context.check_hostname) == (checked, checked)


@pytest.mark.parametrize("ssl_verify, mode", [(True, ssl.CERT_REQUIRED), (False, ssl.CERT_NONE)])
def test_the_reload_command_checks_its_server_as_the_config_says(monkeypatch, ssl_verify, mode):
    """The owner's own server behind a certificate of its own: the switch that lets everything else in counts here."""
    from agent_system.cli_utils.commands import reload

    real_client, contexts = httpx.AsyncClient, []

    def client(*, verify, timeout):
        contexts.append(verify)
        return real_client(transport=httpx.MockTransport(lambda request: httpx.Response(200, json={"report": {}})))
    monkeypatch.setattr(httpx, "AsyncClient", client)
    monkeypatch.setattr(reload, "run_async", asyncio.run)
    args = SimpleNamespace(reload_url="https://server.example", reload_api_key=None, timeout=1, out_format="json")
    reload.run_reload_command(args, SimpleNamespace(network=NetworkConfig(ssl_verify=ssl_verify)))
    assert [context.verify_mode for context in contexts] == [mode]
