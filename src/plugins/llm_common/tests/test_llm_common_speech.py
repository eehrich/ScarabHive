"""The shared speech request: what is audio, how long a busy provider is waited for, what the hooks hear."""
from __future__ import annotations

import asyncio
import ssl
from unittest.mock import AsyncMock

import httpx
import pytest

from agent_system.llm.tts import TTSResult
from plugins.llm_common import speech
from plugins.llm_common.agentless import RequestFailed
from plugins.llm_common.speech import HttpSpeechClient, require_pcm


class _Client(HttpSpeechClient):
    provider = "test_speech"
    default_base_url = "http://provider.test/"

    async def synthesize(self, text, **kwargs):
        return await self._speak(
            f"{self.base_url}/speak", {"text": text}, {"x-key": self.api_key}, {"input_chars": len(text)},
            lambda response: TTSResult(
                audio_data=require_pcm(response.content, response.headers.get("content-type", "")),
                sample_rate=24000, sample_width=2, channels=1, model=self.model, voice_name="v"))


@pytest.fixture
def hooks(monkeypatch):
    """The reports of the end."""
    monkeypatch.setattr(speech, "notify_tts_request", AsyncMock())
    monkeypatch.setattr(speech, "notify_tts_response", ends := AsyncMock())
    return ends


def _answer(monkeypatch, *answers):
    answers = iter(answers)

    async def post(self, url, **kwargs):
        response = next(answers)
        response.request = httpx.Request("POST", url)
        return response
    monkeypatch.setattr(httpx.AsyncClient, "post", post)


async def test_a_busy_provider_is_waited_for_as_long_as_it_asks(monkeypatch, hooks):
    _answer(monkeypatch, httpx.Response(429, headers={"retry-after": "9"}), httpx.Response(200, content=b"\0" * 48000))
    monkeypatch.setattr(asyncio, "sleep", waited := AsyncMock())
    result = await _Client("m", "k").synthesize("Hallo")
    waited.assert_awaited_once_with(9.0)
    assert result.duration_seconds == 1.0
    assert hooks.await_args.kwargs["audio_seconds"] == 1.0 and hooks.await_args.kwargs["audio_bytes_len"] == 48000


@pytest.mark.parametrize("answer, error, says", [
    (httpx.Response(302, content=b"<html>moved</html>", headers={"location": "/x"}), httpx.HTTPStatusError, "HTTP 302"),
    (httpx.Response(200, content=b""), RequestFailed, "no audio in the answer"),
    (httpx.Response(200, json={"error": "voice is busy"}), RequestFailed, "no PCM audio.*voice is busy"),
    (httpx.Response(200, content=b"ID3\x04", headers={"content-type": "application/octet-stream"}), RequestFailed,
     "no PCM audio"),
    (httpx.Response(200, content=b"\xff\xfb\x90", headers={"content-type": "audio/MPEG"}), RequestFailed,
     "of audio/MPEG"),
    (httpx.Response(404, text="voice_not_found"), httpx.HTTPStatusError, "HTTP 404: voice_not_found"),
])
async def test_what_is_no_audio_is_an_error(monkeypatch, hooks, answer, error, says):
    _answer(monkeypatch, answer)
    with pytest.raises(error, match=says) as raised:
        await _Client("m", "k").synthesize("Hallo")
    assert says.split(".*")[0] in hooks.await_args.kwargs["error"]
    if error is httpx.HTTPStatusError:
        assert raised.value.response is answer


@pytest.mark.parametrize("content_type, first_sample", [
    ("audio/pcm;rate=24000", b"\x00\x00"), ("audio/mpeg", b"\x00\x00"), (None, b"\x00\x00"),
    ("audio/L16", b"\xff\xfb"),  # a quiet sample that reads like the start of an MP3 frame
])
async def test_pcm_is_audio_whatever_its_label(monkeypatch, hooks, content_type, first_sample):
    sound = first_sample + b"\x01\x00" * 100
    headers = {"content-type": content_type} if content_type else {}
    _answer(monkeypatch, httpx.Response(200, content=sound, headers=headers))
    assert (await _Client("m", "k").synthesize("Hallo")).audio_data == sound


async def test_a_timeout_says_who_did_not_answer(monkeypatch, hooks):
    async def post(self, url, **kwargs):
        raise httpx.ReadTimeout("")
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    with pytest.raises(RequestFailed, match=r"test_speech \(m\): ReadTimeout"):
        await _Client("m", "k", max_retries=0).synthesize("Hallo")


async def test_the_entry_s_timeout_and_tls_setting_reach_the_connection(monkeypatch, hooks):
    connections = []
    connect = httpx.AsyncClient.__init__

    def init(self, **kwargs):
        connections.append(kwargs)
        connect(self, **kwargs)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    _answer(monkeypatch, httpx.Response(200, content=b"\0\0"))
    await _Client("m", "k", request_timeout=42, ssl_verify=False).synthesize("Hallo")
    [connection] = connections
    assert connection["timeout"] == 42 and connection["verify"].verify_mode == ssl.CERT_NONE


async def test_a_run_that_is_stopped_reports_its_request(monkeypatch, hooks):
    started = asyncio.Event()

    async def hang(self, url, **kwargs):
        started.set()
        await asyncio.Event().wait()
    monkeypatch.setattr(httpx.AsyncClient, "post", hang)
    running = asyncio.ensure_future(_Client("m", "k").synthesize("Hallo"))
    await started.wait()
    running.cancel()
    with pytest.raises(asyncio.CancelledError):
        await running
    assert hooks.await_count == 1 and hooks.await_args.kwargs["finish_reason"] == "error"
