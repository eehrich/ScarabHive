"""Speech over the OpenAI-compatible ``POST {base_url}/audio/speech``: api.openai.com, and OpenRouter with
every speech model behind it. The answer is the audio itself.

Voice cloning is OpenRouter's ``input_references``: the sample travels in every request as a base64
data URI, with its transcript. A model without cloning is refused there with a 404.
"""

from __future__ import annotations

import base64
import logging
import re
from typing import Any, Optional, TYPE_CHECKING

import httpx

from agent_system.llm.tts import TTSClient, TTSResult, TTSVoice
from plugins.llm_common.api_keys import resolve_api_key
from plugins.llm_common.speech import HttpSpeechClient, require_pcm

if TYPE_CHECKING:
    from agent_system.config.models import TTSModelConfig

logger = logging.getLogger(__name__)

#: OpenAI's PCM is 24 kHz, 16 bit, mono; used where the answer names no rate.
DEFAULT_SAMPLE_RATE = 24000
#: OpenRouter refuses more than 20 MiB of base64.
MAX_REFERENCE_BYTES = 15 * 1024 * 1024


def _audio_mime(data: bytes) -> str:
    """Container from the magic bytes — the data URI has to name one.

    Unknown containers are an error, not "audio/wav": a mislabelled sample
    fails at the provider with a message that points nowhere.
    """
    if data.startswith(b"RIFF"):
        return "audio/wav"
    if data.startswith(b"fLaC"):
        return "audio/flac"
    if data.startswith(b"OggS"):
        return "audio/ogg"
    if data.startswith(b"FORM"):
        return "audio/aiff"
    if data[4:8] == b"ftyp":
        return "audio/mp4"
    # MPEG audio frame sync: 11 set bits (covers Layer III with/without CRC,
    # MPEG-1/2/2.5), or an ID3v2 tag in front of it.
    if data.startswith(b"ID3") or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "audio/mpeg"
    raise ValueError(
        f"Reference audio has an unrecognised container (starts with "
        f"{data[:4]!r}); use WAV, FLAC, OGG, AIFF, MP4/M4A or MP3")


class OpenAISpeechTTSClient(HttpSpeechClient):
    provider = "openai_speech"
    default_base_url = "https://openrouter.ai/api/v1"
    supports_voice_cloning = True
    supports_style_prompt = False

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._unsupported_warned = False

    def check_voice(self, voice: Optional[TTSVoice]) -> None:
        """Also a voice or a sample there must be, and the sample one OpenRouter takes."""
        super().check_voice(voice)
        reference = voice.reference_audio if voice else None
        if reference is None:
            if not ((voice.name if voice else None) or self.default_voice):
                raise ValueError(
                    f"The speech API requires a voice: pass TTSVoice or set "
                    f"`voice:` on the TTS model entry (model={self.model})")
            return
        if not reference:
            raise ValueError(
                f"Reference audio is empty (0 bytes) for voice {voice.name!r} "
                f"(model={self.model})")
        if len(reference) > MAX_REFERENCE_BYTES:
            raise ValueError(
                f"Reference audio is {len(reference) / 2**20:.1f} MiB, the "
                f"speech API accepts at most 15 MiB — use a shorter clip "
                f"(model={self.model})")
        _audio_mime(reference)

    async def synthesize(
        self,
        text: str,
        *,
        voice: Optional[TTSVoice] = None,
        language: Optional[str] = None,
        system_instruction: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> TTSResult:
        self.check_voice(voice)
        reference = voice.reference_audio if voice else None
        voice_name = (voice.name if voice else None) or (
            self.default_voice if reference is None else "cloned-voice")
        if (system_instruction or language or seed is not None) and not self._unsupported_warned:
            self._unsupported_warned = True
            logger.warning("system_instruction/language/seed have no request field on the speech API and are "
                           "ignored (model=%s)", self.model)

        # Raw PCM: what TTSResult carries, without a decoder.
        payload: dict = {"model": self.model, "input": text, "response_format": "pcm"}
        shown = {**payload, "voice": voice_name, "input_chars": len(text)}
        if reference is None:
            payload["voice"] = voice_name
        else:  # and no `voice`: the sample is the voice
            sample = f"data:{_audio_mime(reference)};base64,{base64.b64encode(reference).decode()}"
            payload["input_references"] = [{"type": "input_audio", "input_audio": {"data": sample}}]
            if voice.reference_text:
                payload["input_references"].append({"type": "text", "text": voice.reference_text})
            shown["reference_bytes"] = len(reference)
        return await self._speak(
            f"{self.base_url}/audio/speech", payload, {"Authorization": f"Bearer {self.api_key}"}, shown,
            lambda response: self._to_result(response, voice_name))

    def _to_result(self, response: httpx.Response, voice_name: str) -> TTSResult:
        content_type = response.headers.get("content-type", "")  # "audio/pcm;rate=24000;channels=1"
        rate = re.search(r"(?<![a-z])rate=(\d+)", content_type)
        channels = re.search(r"channels=(\d+)", content_type)
        return TTSResult(
            audio_data=require_pcm(response.content, content_type),
            sample_rate=int(rate.group(1)) if rate else DEFAULT_SAMPLE_RATE,
            sample_width=2,
            channels=int(channels.group(1)) if channels else 1,
            model=self.model,
            voice_name=voice_name,
            metadata={"content_type": content_type},
        )


def build_openai_speech(cfg: "TTSModelConfig", ssl_verify: Optional[bool] = None) -> TTSClient:
    """Factory for the registry (manifest key ``provides_tts``)."""
    api_key, base_url = resolve_api_key(
        cfg.api_key, cfg.base_url,
        default_base_url=OpenAISpeechTTSClient.default_base_url, provider=OpenAISpeechTTSClient.provider)
    return OpenAISpeechTTSClient(
        model=cfg.model, api_key=api_key, base_url=base_url, default_voice=cfg.voice,
        request_timeout=cfg.request_timeout, max_retries=cfg.max_retries, ssl_verify=ssl_verify)
