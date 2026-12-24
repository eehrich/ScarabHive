"""Tests for the ElevenLabs TTS client: wire shape, clone once, a lost clone made again."""
from __future__ import annotations

import asyncio
import json
from unittest.mock import AsyncMock, patch

import httpx
import pytest

from agent_system.config.models import TTSModelConfig
from agent_system.llm.tts import TTSVoice
from plugins.llm_common.agentless import RequestFailed
from plugins.llm_elevenlabs.elevenlabs_tts_client import ElevenLabsTTSClient, build_elevenlabs

SAMPLE = b"RIFF" + b"\x00" * 64


def _client(tmp_path, **kwargs) -> ElevenLabsTTSClient:
    defaults = dict(model="eleven_v4", api_key="xi-test", max_retries=0,
                    clone_cache=tmp_path / "clones.json")
    defaults.update(kwargs)
    return ElevenLabsTTSClient(**defaults)


def _response(status=200, content=b"\x00\x00" * 100, body=None):
    request = httpx.Request("POST", "https://api.elevenlabs.io")
    if body is not None:
        return httpx.Response(status, json=body, request=request)
    return httpx.Response(status, content=content, request=request)


class _Server:
    """Fake ElevenLabs: hands out voice ids for clones, knows which ids exist."""

    def __init__(self, known=()):
        self.calls: list[tuple[str, dict]] = []
        self.known = set(known)
        self.made = 0
        self.upload_seconds = 0.0
        self.speak_seconds = 0.0

    async def post(self, client, url, **kwargs):
        self.calls.append((url, kwargs))
        if url.endswith("/v1/voices/add"):
            await asyncio.sleep(self.upload_seconds)     # room for a second run to look meanwhile
            self.made += 1
            voice_id = f"clone{self.made}"
            self.known.add(voice_id)
            return _response(body={"voice_id": voice_id})
        voice_id = url.split("/v1/text-to-speech/")[1].split("?")[0]
        await asyncio.sleep(self.speak_seconds)
        return _response() if voice_id in self.known else _response(404, b'{"detail":"voice_not_found"}')

    def patch(self):
        server = self

        async def fake_post(self, url, **kwargs):
            return await server.post(self, url, **kwargs)
        return patch.object(httpx.AsyncClient, "post", fake_post)


@pytest.mark.asyncio
async def test_wire_shape_voice_id_pcm_model_and_key(tmp_path):
    server = _Server(known={"abc"})
    with server.patch():
        result = await _client(tmp_path).synthesize("Hallo /kvɔʁk/", voice=TTSVoice(name="abc"))
    url, kwargs = server.calls[0]
    assert url == "https://api.elevenlabs.io/v1/text-to-speech/abc?output_format=pcm_24000"
    assert kwargs["json"] == {"text": "Hallo /kvɔʁk/", "model_id": "eleven_v4"}
    assert kwargs["headers"] == {"xi-api-key": "xi-test"}
    assert (result.sample_rate, result.channels, result.sample_width) == (24000, 1, 2)
    assert result.audio_data == b"\x00\x00" * 100


@pytest.mark.asyncio
async def test_voice_settings_of_the_model_entry_go_with_every_request(tmp_path):
    from agent_system.config.models import TTSModelConfig
    from agent_system.llm import registry
    client = registry.build_tts_client(TTSModelConfig(
        provider="elevenlabs", model="eleven_v4", api_key="xi-test",
        voice_settings={"stability": 0.65}))
    client.clone_cache = tmp_path / "clones.json"
    server = _Server(known={"abc"})
    with server.patch():
        await client.synthesize("Hallo", voice=TTSVoice(name="abc"))
    assert server.calls[0][1]["json"]["voice_settings"] == {"stability": 0.65}


@pytest.mark.asyncio
async def test_a_clone_is_uploaded_once_across_clients(tmp_path):
    server = _Server()
    voice = TTSVoice(name="clone:alex", reference_audio=SAMPLE)
    with server.patch():
        await _client(tmp_path).synthesize("Eins.", voice=voice)
        await _client(tmp_path).synthesize("Zwei.", voice=voice)   # a new client per scene
    adds = [u for u, _ in server.calls if u.endswith("/v1/voices/add")]
    spoken = [u for u, _ in server.calls if "/text-to-speech/" in u]
    assert len(adds) == 1
    upload = next(k for u, k in server.calls if u.endswith("/v1/voices/add"))
    assert upload["files"]["files"] == ("reference.wav", SAMPLE, "audio/wav")
    assert all("/text-to-speech/clone1?" in u for u in spoken) and len(spoken) == 2
    assert list(json.loads((tmp_path / "clones.json").read_text()).values()) == ["clone1"]


@pytest.mark.asyncio
async def test_a_clone_gone_from_the_account_is_made_again(tmp_path):
    server = _Server()
    voice = TTSVoice(name="clone:alex", reference_audio=SAMPLE)
    with server.patch():
        await _client(tmp_path).synthesize("Eins.", voice=voice)
        server.known.discard("clone1")                               # deleted by hand
        result = await _client(tmp_path).synthesize("Zwei.", voice=voice)
    assert server.made == 2
    assert result.metadata["voice_id"] == "clone2"
    assert list(json.loads((tmp_path / "clones.json").read_text()).values()) == ["clone2"]


@pytest.mark.asyncio
async def test_a_missing_preset_voice_is_an_error_not_a_reclone(tmp_path):
    server = _Server()
    with server.patch(), pytest.raises(httpx.HTTPStatusError):
        await _client(tmp_path).synthesize("Eins.", voice=TTSVoice(name="nope"))
    assert server.made == 0


def test_no_voice_at_all_fails_before_any_request(tmp_path):
    with pytest.raises(ValueError, match="voice id"):
        _client(tmp_path).check_voice(None)


def test_only_v4_takes_inline_ipa(tmp_path):
    assert _client(tmp_path).supports_inline_ipa is True
    assert _client(tmp_path, model="eleven_multilingual_v2").supports_inline_ipa is False


@pytest.mark.asyncio
async def test_a_404_that_is_not_voice_not_found_never_clones_again(tmp_path):
    server = _Server()
    voice = TTSVoice(name="clone:alex", reference_audio=SAMPLE)
    with server.patch():
        await _client(tmp_path).synthesize("Eins.", voice=voice)

    async def broken_path(client, url, **kwargs):           # e.g. a proxy answering 404
        server.calls.append((url, kwargs))
        if url.endswith("/v1/voices/add"):
            server.made += 1
            return _response(body={"voice_id": f"clone{server.made}"})
        return _response(404, b"Not Found")
    server.post = broken_path
    with server.patch(), pytest.raises(httpx.HTTPStatusError):
        await _client(tmp_path).synthesize("Zwei.", voice=voice)
    assert server.made == 1


@pytest.mark.asyncio
async def test_another_account_gets_its_own_clone(tmp_path):
    server = _Server()
    voice = TTSVoice(name="clone:alex", reference_audio=SAMPLE)
    with server.patch():
        await _client(tmp_path).synthesize("Eins.", voice=voice)
        await _client(tmp_path, api_key="xi-other").synthesize("Zwei.", voice=voice)
        await _client(tmp_path).synthesize("Drei.", voice=voice)
    assert server.made == 2
    assert sorted(json.loads((tmp_path / "clones.json").read_text()).values()) == ["clone1", "clone2"]


@pytest.mark.asyncio
async def test_two_runs_cloning_the_same_new_voice_make_one_clone(tmp_path):
    server = _Server()
    server.upload_seconds = 0.2
    voice = TTSVoice(name="clone:alex", reference_audio=SAMPLE)
    with server.patch():
        results = await asyncio.gather(_client(tmp_path).synthesize("Eins.", voice=voice),
                                       _client(tmp_path).synthesize("Zwei.", voice=voice))
    assert server.made == 1
    assert [r.metadata["voice_id"] for r in results] == ["clone1", "clone1"]


@pytest.mark.asyncio
async def test_two_runs_finding_the_clone_gone_make_one_new_clone(tmp_path):
    server = _Server()
    voice = TTSVoice(name="clone:alex", reference_audio=SAMPLE)
    with server.patch():
        await _client(tmp_path).synthesize("Eins.", voice=voice)
        server.known.discard("clone1")                               # deleted by hand
        server.speak_seconds = 0.2                                   # both runs meet the 404
        results = await asyncio.gather(_client(tmp_path).synthesize("Zwei.", voice=voice),
                                       _client(tmp_path).synthesize("Drei.", voice=voice))
    assert server.made == 2
    assert [r.metadata["voice_id"] for r in results] == ["clone2", "clone2"]
    assert list(json.loads((tmp_path / "clones.json").read_text()).values()) == ["clone2"]


def test_the_clone_cache_does_not_follow_the_working_directory(tmp_path, monkeypatch):
    from plugins.llm_elevenlabs.elevenlabs_tts_client import _clone_cache_file
    here = _clone_cache_file()
    monkeypatch.chdir(tmp_path)                      # a script started elsewhere
    assert _clone_cache_file() == here
    assert here.is_absolute()


def _certificate_failure() -> httpx.ConnectError:
    """A certificate that failed verification, as httpcore raises it from the handshake."""
    import ssl

    cert = ssl.SSLCertVerificationError(1, "[SSL: CERTIFICATE_VERIFY_FAILED] certificate verify failed")
    try:
        raise httpx.ConnectError(str(cert)) from cert
    except httpx.ConnectError as wrapped:
        return wrapped


def _speaking(*failures):
    """httpx.AsyncClient.post failing with ``failures`` first, then speaking; and the calls it saw."""
    calls = []

    async def fake_post(self, url, **kwargs):
        calls.append(url)
        if len(calls) <= len(failures):
            raise failures[len(calls) - 1]
        return _response()
    return patch.object(httpx.AsyncClient, "post", fake_post), calls


@pytest.mark.asyncio
async def test_a_bad_record_mac_is_tried_again(tmp_path, monkeypatch):
    """httpcore passes an ssl.SSLError on an open connection through raw, no httpx error."""
    import ssl

    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: real_sleep(0))
    patched, calls = _speaking(ssl.SSLError(1, "bad record mac"))
    with patched:
        result = await _client(tmp_path, max_retries=2).synthesize("Eins.", voice=TTSVoice(name="abc"))
    assert result.audio_data and len(calls) == 2


@pytest.mark.asyncio
async def test_a_failed_certificate_is_not_tried_again(tmp_path):
    patched, calls = _speaking(_certificate_failure())
    with patched, pytest.raises(RequestFailed, match="ConnectError: .*certificate verify failed"):
        await _client(tmp_path, max_retries=2).synthesize("Eins.", voice=TTSVoice(name="abc"))
    assert len(calls) == 1


def _account(history):
    """Fake GET: the subscription and the request history of the account."""
    seen = []

    async def fake_get(self, url, **kwargs):
        seen.append((url, kwargs["headers"]["xi-api-key"]))
        body = ({"history": history} if url.endswith("/v1/history")
                else {"character_limit": 100000, "character_count": 2500})
        return httpx.Response(200, json=body, request=httpx.Request("GET", url))
    return fake_get, seen


def _item(model, text, billed, start=0):
    return {"model_id": model, "text": None, "dialogue": [{"text": text}],
            "character_count_change_from": start, "character_count_change_to": start + billed}


def test_credits_left_without_history_counts_one_credit_per_character(tmp_path):
    fake_get, seen = _account([])
    with patch.object(httpx.AsyncClient, "get", fake_get):
        assert asyncio.run(_client(tmp_path).credits_left()) == 97500
    assert ("https://api.elevenlabs.io/v1/user/subscription", "xi-test") in seen


def test_credits_left_divides_by_the_rate_this_model_was_billed(tmp_path):
    # eleven_v4 billed half a credit per character; another model's dearer
    # requests in the same history must not count.
    history = [_item("eleven_multilingual_v2", "z" * 4000, 4000),
               _item("eleven_v4", "x" * 1500, 750), _item("eleven_v4", "y" * 1000, 500)]
    fake_get, _ = _account(history)
    with patch.object(httpx.AsyncClient, "get", fake_get):
        assert asyncio.run(_client(tmp_path).credits_left()) == 195000


def test_credits_left_takes_the_newest_rate_when_a_price_changes(tmp_path):
    # Newest first: the price went back to 1.0; the older half-price items
    # must not lift the result above what the account can pay.
    history = [_item("eleven_v4", "n" * 2500, 2500)] + [_item("eleven_v4", "o" * 4000, 2000)] * 20
    fake_get, _ = _account(history)
    with patch.object(httpx.AsyncClient, "get", fake_get):
        assert asyncio.run(_client(tmp_path).credits_left()) == 97500


def test_credits_left_skips_items_that_took_no_credits(tmp_path):
    history = [_item("eleven_v4", "f" * 3000, 0), _item("eleven_v4", "x" * 3000, 1500)]
    fake_get, _ = _account(history)
    with patch.object(httpx.AsyncClient, "get", fake_get):
        assert asyncio.run(_client(tmp_path).credits_left()) == 195000


def test_credits_left_counts_one_to_one_when_the_history_does_not_answer(tmp_path):
    async def fake_get(self, url, **kwargs):
        if url.endswith("/v1/history"):
            return httpx.Response(503, text="down", request=httpx.Request("GET", url))
        return httpx.Response(200, json={"character_limit": 100000, "character_count": 2500},
                              request=httpx.Request("GET", url))
    with patch.object(httpx.AsyncClient, "get", fake_get):
        assert asyncio.run(_client(tmp_path).credits_left()) == 97500


def test_credits_left_ignores_a_history_too_short_to_measure(tmp_path):
    fake_get, _ = _account([_item("eleven_v4", "Kapitel 1", 4)])
    with patch.object(httpx.AsyncClient, "get", fake_get):
        assert asyncio.run(_client(tmp_path).credits_left()) == 97500


def test_credits_left_raises_when_the_account_does_not_answer(tmp_path):
    async def fake_get(self, url, **kwargs):
        return httpx.Response(401, json={"detail": "invalid key"}, request=httpx.Request("GET", url))
    with patch.object(httpx.AsyncClient, "get", fake_get), pytest.raises(httpx.HTTPStatusError):
        asyncio.run(_client(tmp_path).credits_left())


def test_the_key_from_the_environment_goes_to_elevenlabs_only(monkeypatch):
    monkeypatch.setenv("ELEVENLABS_API_KEY", "secret")
    entry = {"provider": "elevenlabs", "model": "eleven_v4", "voice": "abc"}
    assert build_elevenlabs(TTSModelConfig(**entry)).api_key == "secret"
    assert build_elevenlabs(TTSModelConfig(**entry, base_url="https://api.us.elevenlabs.io")).api_key == "secret"
    with pytest.raises(ValueError, match="no environment variable is configured"):
        build_elevenlabs(TTSModelConfig(**entry, base_url="https://proxy.example"))
    monkeypatch.setenv("OPENAI_API_KEY", "for the local chat server")
    assert build_elevenlabs(TTSModelConfig(**entry, base_url="http://127.0.0.1:8080")).api_key == ""


async def test_a_cache_that_cannot_be_read_costs_no_voice_slot(tmp_path, monkeypatch):
    """Written back without its entries, it would make every other clone again."""
    client = _client(tmp_path)
    client.clone_cache.write_text('{"other": "voice"}', encoding="utf-8")

    def locked(path):
        raise PermissionError("held by a scanner")
    monkeypatch.setattr("plugins.llm_elevenlabs.elevenlabs_tts_client.read_json_retrying", locked)
    server = _Server()
    with server.patch(), pytest.raises(PermissionError):
        await client.synthesize("Eins.", voice=TTSVoice(name="egon", reference_audio=SAMPLE))
    assert json.loads(client.clone_cache.read_text(encoding="utf-8")) == {"other": "voice"}
    assert server.calls == []


@pytest.mark.parametrize("first, uploads", [(429, 2), (503, 2), (502, 1), (httpx.ConnectError("no route"), 2),
                                            (httpx.ReadTimeout("no answer"), 1)])
async def test_an_upload_is_repeated_only_when_it_surely_made_no_voice(tmp_path, monkeypatch, first, uploads):
    sent = []

    async def post(self, url, **kwargs):
        if url.endswith("/v1/voices/add"):
            sent.append(kwargs["data"]["name"])
            if len(sent) == 1 and isinstance(first, Exception):
                raise first
            return _response(first) if len(sent) == 1 else _response(body={"voice_id": "v1"})
        return _response()
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    real_sleep = asyncio.sleep
    monkeypatch.setattr(asyncio, "sleep", lambda delay: real_sleep(0))
    speak = _client(tmp_path, max_retries=1).synthesize("Eins.", voice=TTSVoice(name="egon", reference_audio=SAMPLE))
    if uploads == 1:
        with pytest.raises(RuntimeError, match="502|ReadTimeout: no answer"):
            await speak
    else:
        assert (await speak).metadata["voice_id"] == "v1"
    assert len(sent) == uploads


async def test_a_voice_id_stays_one_part_of_the_address(tmp_path):
    patched, calls = _speaking()
    with patched:
        await _client(tmp_path).synthesize("Eins.", voice=TTSVoice(name="../voices/add?x=1#"))
    assert calls == ["https://api.elevenlabs.io/v1/text-to-speech/..%2Fvoices%2Fadd%3Fx%3D1%23?output_format=pcm_24000"]


async def test_an_upload_reaches_the_hooks_without_the_sample(tmp_path, monkeypatch):
    monkeypatch.setattr("plugins.llm_common.speech.notify_tts_request", starts := AsyncMock())
    monkeypatch.setattr("plugins.llm_common.speech.notify_tts_response", ends := AsyncMock())
    with _Server().patch():
        await _client(tmp_path).synthesize("Eins.", voice=TTSVoice(name="egon", reference_audio=SAMPLE))
    upload, speech = [call.kwargs for call in starts.await_args_list]
    assert upload["url"].endswith("/v1/voices/add") and upload["payload"]["reference_bytes"] == len(SAMPLE)
    assert not any(isinstance(value, bytes) for value in upload["payload"].values())
    assert [call.kwargs["url"] for call in ends.await_args_list] == [upload["url"], speech["url"]]
