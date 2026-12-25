"""Which key goes to which endpoint, for the chat clients and the batch backend."""
import pytest

from agent_system.config.models import LLMModelConfig
from plugins.llm_gemini import provider

CHAT = pytest.mark.parametrize("name", ["gemini", "gemini_sdk"])


@pytest.fixture(autouse=True)
def keys(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "google-key")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)


def _entry(name="gemini", **kwargs):
    return LLMModelConfig(provider=name, model="m", **kwargs)


@CHAT
def test_the_variable_s_key_goes_to_google(name):
    client = provider.PROVIDERS[name](_entry(name))
    assert (client.api_key, client.base_url) == ("google-key", "https://generativelanguage.googleapis.com/v1beta")


@pytest.mark.parametrize("sdk_client", [
    lambda: provider.build_gemini_sdk(_entry("gemini_sdk"))._client,
    lambda: provider.make_batch_backend(_entry())._sdk_client,
], ids=["chat", "batch"])
def test_the_sdk_s_own_variable_does_not_send_it_elsewhere(monkeypatch, sdk_client):
    monkeypatch.setenv("GOOGLE_GEMINI_BASE_URL", "http://gateway.example")
    options = sdk_client()._api_client._http_options
    assert (options.base_url, options.api_version) == ("https://generativelanguage.googleapis.com/", "v1beta")


@CHAT
@pytest.mark.parametrize("base_url", ["https://gateway.example/v1beta", "http://generativelanguage.googleapis.com/v1beta"])
def test_it_goes_nowhere_else(name, base_url):
    with pytest.raises(ValueError, match="set `api_key:`"):
        provider.PROVIDERS[name](_entry(name, base_url=base_url, api_key=" "))
    client = provider.PROVIDERS[name](_entry(name, base_url=base_url, api_key="own"))
    assert (client.api_key, client.base_url) == ("own", base_url)


@CHAT
def test_one_no_header_can_carry_is_refused_by_name_alone(monkeypatch, name):
    monkeypatch.setenv("GEMINI_API_KEY", "google-\nkey")
    with pytest.raises(ValueError, match="GEMINI_API_KEY") as refusal:
        provider.PROVIDERS[name](_entry(name))
    assert "google-" not in str(refusal.value)


def test_a_batch_is_asked_at_google_only(caplog):
    assert provider.make_batch_backend(_entry()).api_key == "google-key"
    assert provider.make_batch_backend(_entry(base_url="https://gateway.example/v1beta", api_key="own")) is None
    assert "not at the entry's base_url" in caplog.text


def test_no_key_is_no_batch_backend(monkeypatch, caplog):
    monkeypatch.delenv("GEMINI_API_KEY")
    assert provider.make_batch_backend(_entry()) is None
    assert "GEMINI_API_KEY or GOOGLE_API_KEY is required" in caplog.text


def test_gemini_sdk_allows_vertex_adc_without_api_key(monkeypatch):
    from types import SimpleNamespace
    from plugins.llm_gemini import gemini_sdk_client, gemini_sdk_common

    seen = {}

    def fake_http_options(**kwargs):
        seen["http_options"] = kwargs
        return kwargs

    def fake_client(**kwargs):
        seen["client"] = kwargs
        return SimpleNamespace(**kwargs)

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("GOOGLE_GENAI_USE_VERTEXAI", " true ")
    monkeypatch.setenv("GOOGLE_CLOUD_PROJECT", "demo-proj")
    monkeypatch.setenv("GOOGLE_CLOUD_LOCATION", "us-central1")
    monkeypatch.setattr(gemini_sdk_common, "types", SimpleNamespace(HttpOptions=fake_http_options))
    monkeypatch.setattr(gemini_sdk_client, "genai", SimpleNamespace(Client=fake_client))
    client = provider.build_gemini_sdk(_entry("gemini_sdk"))
    assert client.api_key == ""
    _ = client._client
    assert seen["client"]["api_key"] is None
    assert seen["http_options"]["base_url"] is None
