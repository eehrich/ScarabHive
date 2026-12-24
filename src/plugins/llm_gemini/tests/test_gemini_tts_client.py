"""Gemini speech: what is asked for, which answers are audio, and what the hooks hear of it."""
from __future__ import annotations

import base64

import httpx
import pytest

from agent_system.config.models import TTSModelConfig
from agent_system.llm.tts import TTSSpeaker, TTSVoice
from plugins.llm_common.agentless import RequestFailed
from plugins.llm_gemini.gemini_tts_client import GeminiTTSClient, build_gemini_tts

PCM = b"\x01\x00" * 24000  # one second


def _sound(pcm=PCM):
    return {"inlineData": {"mimeType": "audio/L16;codec=pcm;rate=24000", "data": base64.b64encode(pcm).decode()}}


def _answer(*parts, finish_reason="STOP", **more):
    return {"candidates": [{"content": {"parts": list(parts)}, "finishReason": finish_reason}], **more}


@pytest.fixture
def google(monkeypatch):
    """The endpoint: ``google.body`` is its answer, ``google.requests`` what it was asked."""
    class Google:
        body = _answer(_sound())
        requests: list = []

    async def post(self, url, **kwargs):
        Google.requests.append({"url": url, **kwargs})
        return httpx.Response(200, json=Google.body, request=httpx.Request("POST", url))
    Google.requests = []
    monkeypatch.setattr(httpx.AsyncClient, "post", post)
    return Google


@pytest.fixture
def hooks(monkeypatch):
    """The contexts the global hook registry gets."""
    class Registry:
        seen: list = []

        async def execute_hooks(self, hook_type, context):
            self.seen.append(context)
    registry = Registry()
    registry.seen = []
    monkeypatch.setattr("agent_system.hooks.get_hook_registry", lambda: registry)
    return registry.seen


def _client(**kwargs):
    return GeminiTTSClient("gemini-tts", "key", **kwargs)


async def test_one_voice(google):
    result = await _client().synthesize("Der Wald lag still.", voice=TTSVoice(name="Puck"), seed=7,
                                        system_instruction="Stil: ruhig")
    assert (result.audio_data, result.voice_name, result.duration_seconds) == (PCM, "Puck", 1.0)
    [request] = google.requests
    assert request["url"].endswith("/v1beta/models/gemini-tts:generateContent")
    assert request["headers"] == {"x-goog-api-key": "key"}
    assert request["json"] == {
        "contents": [{"role": "user", "parts": [{"text": "Stil: ruhig\n\nDer Wald lag still."}]}],
        "generationConfig": {"responseModalities": ["AUDIO"], "seed": 7,
                             "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": "Puck"}}}}}


@pytest.mark.parametrize("configured, spoken", [("Algenib", "Algenib"), (None, "Kore")])
async def test_without_a_voice_the_entrys_or_the_default_speaks(google, configured, spoken):
    result = await _client(default_voice=configured).synthesize("Hallo")
    assert result.voice_name == spoken
    voice = google.requests[0]["json"]["generationConfig"]["speechConfig"]["voiceConfig"]
    assert voice["prebuiltVoiceConfig"]["voiceName"] == spoken


def _speakers(*names):
    return [TTSSpeaker(name=name, voice=TTSVoice(name=voice)) for name, voice in names]


async def test_a_dialogue(google):
    result = await _client().synthesize_multi_speaker(
        "Joe: Hello!\nJane: Hi!", speakers=_speakers(("Joe", "Kore"), ("Jane", "Puck")))
    assert result.voice_name == "Joe=Kore, Jane=Puck"
    config = google.requests[0]["json"]["generationConfig"]["speechConfig"]["multiSpeakerVoiceConfig"]
    assert [(s["speaker"], s["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"])
            for s in config["speakerVoiceConfigs"]] == [("Joe", "Kore"), ("Jane", "Puck")]


async def test_what_gemini_cannot_speak_is_refused_before_a_request(google):
    clone = TTSVoice(name="clone", reference_audio=b"")  # empty, but a sample all the same
    with pytest.raises(ValueError, match="cannot clone"):
        await _client().synthesize("Hallo", voice=clone)
    with pytest.raises(ValueError, match="cannot clone"):
        await _client().synthesize_multi_speaker("A: hi", speakers=[TTSSpeaker(name="A", voice=clone)])
    with pytest.raises(ValueError, match="at most 2"):
        await _client().synthesize_multi_speaker("x", speakers=_speakers(("A", "Kore"), ("B", "Puck"), ("C", "Leda")))
    with pytest.raises(ValueError, match="At least one"):
        await _client().synthesize_multi_speaker("x", speakers=[])
    assert google.requests == []


async def test_sound_in_several_parts_is_one_recording(google):
    google.body = _answer({"text": "Here you go."}, _sound(b"\x01\x00"), _sound(b"\x02\x00"))
    assert (await _client().synthesize("Hallo")).audio_data == b"\x01\x00\x02\x00"


USAGE = {"usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 20, "thoughtsTokenCount": 5,
                           "totalTokenCount": 35, "cachedContentTokenCount": 4}}
BILLED = {"prompt_tokens": 10, "completion_tokens": 25, "total_tokens": 35,
          "prompt_tokens_details": {"cached_tokens": 4}, "completion_tokens_details": {"reasoning_tokens": 5}}


@pytest.mark.parametrize("body, says", [
    (_answer(_sound(), finish_reason="MAX_TOKENS", **USAGE), "cut off.*MAX_TOKENS"),
    (_answer({"text": "I cannot say that."}, finish_reason="OTHER", **USAGE), "no audio.*OTHER"),
    ({"candidates": [], **USAGE}, "no candidate"),
    ({"promptFeedback": {"blockReason": "SAFETY"}, **USAGE}, "prompt blocked: SAFETY"),
])
async def test_what_is_not_the_whole_text_spoken_is_an_error_that_was_billed(google, hooks, body, says):
    google.body = body
    with pytest.raises(RequestFailed, match=says):
        await _client().synthesize("Hallo")
    start, end = hooks
    assert end.llm_usage == BILLED and says.split(".*")[0] in end.llm_error


async def test_the_hooks_see_the_text_the_voice_and_the_cost(google, hooks):
    google.body = _answer(_sound(), **USAGE)
    await _client().synthesize("Hallo", voice=TTSVoice(name="Puck"))
    start, end = hooks
    assert start.llm_provider == end.llm_provider == "gemini_tts"
    assert start.llm_request_payload["contents"] == "Hallo" and start.llm_request_payload["voice"] == "Puck"
    assert end.llm_usage == BILLED and end.llm_response_data["audio_seconds"] == 1.0


async def test_a_model_may_be_named_as_the_api_lists_it(google):
    await GeminiTTSClient("models/gemini-tts", "key").synthesize("Eins.")
    assert google.requests[0]["url"].endswith("/v1beta/models/gemini-tts:generateContent")


async def test_a_container_is_no_raw_audio(google):
    google.body = _answer(_sound(b"RIFF\x00\x00\x00\x00WAVE"))
    with pytest.raises(RequestFailed, match="no PCM audio"):
        await _client().synthesize("Eins.")


def test_the_model_entry_reaches_the_client(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", " secret\n")
    client = build_gemini_tts(TTSModelConfig(
        provider="gemini_tts", model="gemini-3.1-flash-tts-preview", voice="Algenib", max_retries=1,
        request_timeout=90), ssl_verify=False)
    assert (client.model, client.default_voice, client.max_retries, client.request_timeout, client._ssl_verify,
            client.api_key) == ("gemini-3.1-flash-tts-preview", "Algenib", 1, 90, False, "secret")
    for elsewhere in ("https://proxy.example/v1beta", "http://generativelanguage.googleapis.com/v1beta"):
        with pytest.raises(ValueError, match="not the official"):
            build_gemini_tts(TTSModelConfig(provider="gemini_tts", model="m", base_url=elsewhere))


def test_narrator_directions_reach_the_model():
    assert GeminiTTSClient.supports_style_prompt is True
