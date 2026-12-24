"""Speech over Gemini's ``models/{model}:generateContent``: raw PCM, 24 kHz, 16 bit, mono."""

from __future__ import annotations

import base64
from typing import Any, Optional, TYPE_CHECKING

import httpx

from agent_system.llm.tts import TTSClient, TTSResult, TTSSpeaker, TTSVoice
from plugins.llm_common.agentless import RequestFailed, json_object
from plugins.llm_common.speech import HttpSpeechClient, require_pcm

from .gemini_rest import DEFAULT_BASE_URL, answer_parts, generate_url, inline_data, resolve_gemini_key
from .gemini_stream import extract_usage_from_metadata

if TYPE_CHECKING:
    from agent_system.config.models import TTSModelConfig

DEFAULT_MODEL = "gemini-2.5-flash-preview-tts"
DEFAULT_VOICE = "Kore"
MAX_SPEAKERS = 2


def _voice(name: str) -> dict[str, Any]:
    return {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": name}}}


class GeminiTTSClient(HttpSpeechClient):
    provider = "gemini_tts"
    default_base_url = DEFAULT_BASE_URL

    async def synthesize(
        self,
        text: str,
        *,
        voice: Optional[TTSVoice] = None,
        language: Optional[str] = None,
        system_instruction: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> TTSResult:
        """Speak *text* with one voice. The model hears the language by itself; *language* is not sent."""
        self.check_voice(voice)
        name = (voice.name if voice else None) or self.default_voice or DEFAULT_VOICE
        if system_instruction:  # as part of the text: the field for it answers 500 on these models
            text = f"{system_instruction}\n\n{text}"
        return await self._request(text, _voice(name), name, {
            "voice": name, "seed": seed, "language": language, "speakers": "single",
            "system_instruction_chars": len(system_instruction or "")}, seed)

    async def synthesize_multi_speaker(
        self,
        text: str,
        *,
        speakers: list[TTSSpeaker],
        language: Optional[str] = None,
    ) -> TTSResult:
        """Speak a transcript that names its *speakers*."""
        for speaker in speakers:
            self.check_voice(speaker.voice)
        if len(speakers) > MAX_SPEAKERS:
            raise ValueError(f"Gemini TTS supports at most {MAX_SPEAKERS} speakers.")
        if not speakers:
            raise ValueError("At least one speaker is required.")
        names = ", ".join(f"{speaker.name}={speaker.voice.name}" for speaker in speakers)
        speech_config = {"multiSpeakerVoiceConfig": {"speakerVoiceConfigs": [
            {"speaker": speaker.name, **_voice(speaker.voice.name)} for speaker in speakers]}}
        return await self._request(text, speech_config, names, {
            "voices": names, "language": language, "speakers": f"multi:{len(speakers)}"})

    async def _request(self, text: str, speech_config: dict[str, Any], voice_name: str, shown: dict[str, Any],
                       seed: Optional[int] = None) -> TTSResult:
        config: dict[str, Any] = {"responseModalities": ["AUDIO"], "speechConfig": speech_config}
        if seed is not None:
            config["seed"] = seed
        return await self._speak(
            generate_url(self.base_url, self.model),
            {"contents": [{"role": "user", "parts": [{"text": text}]}], "generationConfig": config},
            {"x-goog-api-key": self.api_key},
            {"model": self.model, "contents": text, "contents_chars": len(text), **shown},
            lambda response: self._to_result(response, voice_name))

    def _to_result(self, response: httpx.Response, voice_name: str) -> TTSResult:
        usage = None
        try:
            data = json_object(response)
            usage = extract_usage_from_metadata(data.get("usageMetadata")) or None
            parts, finish_reason = answer_parts(data)
            audio = b"".join(base64.b64decode(sound) for part in parts if (sound := inline_data(part)))
            if not audio:
                raise ValueError(f"no audio in the answer (finish reason {finish_reason})")
            require_pcm(audio, "")
            if finish_reason not in (None, "STOP"):  # the rest of the text was never spoken
                raise ValueError(f"the audio is cut off (finish reason {finish_reason})")
        except ValueError as error:
            raise RequestFailed(f"{self.provider} ({self.model}): {error}", usage) from error
        return TTSResult(audio_data=audio, sample_rate=24000, sample_width=2, channels=1, model=self.model,
                         voice_name=voice_name, metadata={"usage": usage} if usage else {})


#: For reference and for callers that let a user choose.
GEMINI_TTS_VOICES: list[str] = [
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda",
    "Orus", "Aoede", "Callirrhoe", "Autonoe", "Enceladus", "Iapetus",
    "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi",
    "Laomedeia", "Achernar", "Alnilam", "Schedar", "Gacrux", "Pulcherrima",
    "Achird", "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
]


def build_gemini_tts(cfg: "TTSModelConfig", ssl_verify: Optional[bool] = None) -> TTSClient:
    """Factory for the registry (manifest key ``provides_tts``)."""
    api_key, base_url = resolve_gemini_key(cfg.api_key, cfg.base_url, GeminiTTSClient.provider)
    return GeminiTTSClient(
        model=cfg.model or DEFAULT_MODEL, api_key=api_key, base_url=base_url, default_voice=cfg.voice,
        request_timeout=cfg.request_timeout, max_retries=cfg.max_retries, ssl_verify=ssl_verify)
