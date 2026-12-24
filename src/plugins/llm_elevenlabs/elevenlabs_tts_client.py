"""Speech over ElevenLabs' ``POST {base_url}/v1/text-to-speech/{voice_id}``; the answer is raw PCM.

A voice is an id of the account (``TTSVoice.name`` or the model entry's ``voice``). A sample
(``TTSVoice.reference_audio``) becomes an Instant Voice Clone, which takes one of the account's voice
slots: it is uploaded once and its id kept in a cache file, keyed by account and sample.
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Optional, TYPE_CHECKING
from urllib.parse import quote

import httpx
from filelock import AsyncFileLock

from agent_system.llm.tls import httpx_verify
from agent_system.llm.tts import TTSClient, TTSResult, TTSVoice
from agent_system.paths import PROJECT_ROOT, data_path
from agent_system.utils.io import atomic_write_json, read_json_retrying
from plugins.llm_common.agentless import json_object, refusal
from plugins.llm_common.api_keys import resolve_api_key
from plugins.llm_common.network_errors import NEVER_SENT
from plugins.llm_common.speech import HttpSpeechClient, require_pcm

if TYPE_CHECKING:
    from agent_system.config.models import TTSModelConfig

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "eleven_v4"
OUTPUT_FORMAT = "pcm_24000"  # 16 bit, mono; every plan has it, 44.1 kHz needs a dearer one
SAMPLE_RATE = 24000


def _upload_name(data: bytes) -> tuple[str, str]:
    """(file name, content type) of a sample -- the upload names its container."""
    if data.startswith(b"RIFF"):
        return "reference.wav", "audio/wav"
    if data.startswith(b"fLaC"):
        return "reference.flac", "audio/flac"
    if data.startswith(b"OggS"):
        return "reference.ogg", "audio/ogg"
    if data.startswith(b"ID3") or (len(data) > 1 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0):
        return "reference.mp3", "audio/mpeg"
    raise ValueError(f"Reference audio has an unrecognised container (starts with {data[:4]!r}); "
                     f"use WAV, FLAC, OGG or MP3")


#: Characters of history a rate is read from; fewer say too little.
MIN_RATE_SAMPLE = 2000


def _billed_rate(history: list[dict], model: str) -> float:
    """Credits per character over the newest billed items of ``model`` (*history* comes newest first).

    No more items than ``MIN_RATE_SAMPLE`` needs: an average over older ones would keep a price that has
    ended. 1.0 when there are too few.
    """
    chars = credits = 0
    for item in history:
        if item.get("model_id") != model:
            continue
        text = item.get("text") or "".join(d.get("text") or "" for d in item.get("dialogue") or [])
        before, after = item.get("character_count_change_from"), item.get("character_count_change_to")
        # An item that took no credits says nothing about the price.
        if not text or before is None or after is None or after <= before:
            continue
        chars += len(text)
        credits += after - before
        if chars >= MIN_RATE_SAMPLE:
            return credits / chars
    return 1.0


def _clone_cache_file() -> Path:
    """Anchored on the project: a run started elsewhere would not find the clones and make its own."""
    return PROJECT_ROOT / data_path("cache", "elevenlabs_clones.json")


class ElevenLabsTTSClient(HttpSpeechClient):
    provider = "elevenlabs"
    default_base_url = "https://api.elevenlabs.io"
    supports_voice_cloning = True
    #: v4 takes its direction inline, as audio tags in the text.
    supports_style_prompt = False
    supports_voice_settings = True
    #: Every request is spoken as a new start, so one long piece reads calmer than many short ones.
    max_input_chars = 5000

    def __init__(self, *args: Any, clone_cache: Optional[Path] = None,
                 voice_settings: Optional[dict] = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.clone_cache = clone_cache or _clone_cache_file()
        #: None: the voice's own settings at the account.
        self.voice_settings = voice_settings
        #: Whether the model reads IPA between slashes inside a text.
        self.supports_inline_ipa = self.model.startswith("eleven_v4")

    def check_voice(self, voice: Optional[TTSVoice]) -> None:
        super().check_voice(voice)
        if voice is not None and voice.reference_audio is not None:
            if not voice.reference_audio:
                raise ValueError(f"Reference audio is empty (0 bytes) for voice {voice.name!r}")
            _upload_name(voice.reference_audio)
            return
        if not ((voice.name if voice else None) or self.default_voice):
            raise ValueError(
                f"ElevenLabs needs a voice id of the account: pass TTSVoice(name=<id>), "
                f"a clone, or set `voice:` on the TTS model entry (model={self.model})")

    def _key_header(self) -> dict[str, str]:
        return {"xi-api-key": self.api_key} if self.api_key else {}  # a local endpoint may have none

    # -- clones ------------------------------------------------------------

    def _cache_key(self, voice: TTSVoice) -> str:
        """Sample AND account: a clone id is only valid in the account that made it."""
        account = hashlib.sha256(self.api_key.encode()).hexdigest()[:12]
        return f"{account}:{hashlib.sha256(voice.reference_audio).hexdigest()}"

    def _clones(self) -> dict[str, str]:
        """The ids by cache key. A file that cannot be read now is an error: written back without
        its entries, it would cost a new slot for each of them."""
        try:
            clones = read_json_retrying(self.clone_cache)
        except FileNotFoundError:
            return {}
        except ValueError as error:
            logger.warning("ElevenLabs: %s holds no JSON (%s) -- its clones are made again", self.clone_cache, error)
            return {}
        return clones if isinstance(clones, dict) else {}

    async def _clone_id(self, voice: TTSVoice, gone: Optional[str] = None) -> str:
        """The account's voice id for this sample; uploads it the first time.

        Look-up, upload and store run under one lock across processes, or two runs with the same new voice
        would each take a slot. ``gone`` is an id the account no longer has; a cached one that differs is
        the clone another run has made meanwhile.
        """
        key = self._cache_key(voice)
        self.clone_cache.parent.mkdir(parents=True, exist_ok=True)
        async with AsyncFileLock(f"{self.clone_cache}.lock"):
            clones = self._clones()
            if clones.get(key) and clones[key] != gone:
                return clones[key]
            clones[key] = await self._upload_clone(voice, key)
            atomic_write_json(self.clone_cache, clones)
            return clones[key]

    async def _upload_clone(self, voice: TTSVoice, key: str) -> str:
        url = f"{self.base_url}/v1/voices/add"
        file_name, content_type = _upload_name(voice.reference_audio)
        data = {"name": f"{voice.name} ({key.split(':')[1][:8]})",
                "description": "clone made by the elevenlabs TTS client",
                "remove_background_noise": "false"}
        shown = {**data, "reference_bytes": len(voice.reference_audio)}
        async with self._agentless(url, shown) as request:
            response = await self._post(
                request, data=data, files={"files": (file_name, voice.reference_audio, content_type)},
                headers=self._key_header(),
                # after any other failure the voice may exist already
                statuses=frozenset({429, 503}), errors=NEVER_SENT)
            if not response.is_success:
                raise RuntimeError(f"ElevenLabs voice clone failed: {refusal(response)}")
            try:
                voice_id = json_object(response).get("voice_id")
            except ValueError as error:
                raise RuntimeError(f"ElevenLabs voice clone {error}") from error
            if not voice_id:
                raise RuntimeError(f"ElevenLabs voice clone answered without voice_id: {response.text[:300]}")
            await request.end()
        logger.info("ElevenLabs: cloned %r as voice %s", voice.name, voice_id)
        return voice_id

    # -- synthesis ---------------------------------------------------------

    async def credits_left(self) -> Optional[int]:
        """Characters this model may still speak: the credits left in this billing period over what one
        character costs. The rate is read from the account's own recent requests -- ``GET /v1/models``
        names one that is not what is billed."""
        headers = self._key_header()
        async with httpx.AsyncClient(timeout=self.request_timeout,
                                     verify=httpx_verify(self._ssl_verify)) as client:
            response = await client.get(f"{self.base_url}/v1/user/subscription", headers=headers)
            response.raise_for_status()
            body = response.json()
            history = await client.get(f"{self.base_url}/v1/history", headers=headers,
                                       params={"page_size": 100})
        credits = int(body["character_limit"]) - int(body["character_count"])
        rate = _billed_rate(history.json().get("history", []) if history.is_success else [], self.model)
        return int(credits / rate)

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
        cloned = voice is not None and voice.reference_audio is not None
        lost: Optional[str] = None
        for fresh_clone in (False, True):
            voice_id = await self._clone_id(voice, lost) if cloned else (
                (voice.name if voice else None) or self.default_voice)
            try:
                return await self._synthesize(text, voice_id, voice.name if cloned else voice_id)
            except httpx.HTTPStatusError as exc:
                # Any other 404 would clone again for every text and take a slot each time.
                gone = exc.response.status_code == 404 and "voice_not_found" in exc.response.text
                if not (cloned and gone and not fresh_clone):
                    raise
                logger.warning("ElevenLabs: cached clone %s is gone -- cloning again", voice_id)
                lost = voice_id
        raise AssertionError("unreachable")

    async def _synthesize(self, text: str, voice_id: str, label: str) -> TTSResult:
        payload: dict = {"text": text, "model_id": self.model}
        if self.voice_settings:
            payload["voice_settings"] = self.voice_settings
        return await self._speak(
            f"{self.base_url}/v1/text-to-speech/{quote(voice_id, safe='')}?output_format={OUTPUT_FORMAT}", payload,
            self._key_header(), {**payload, "voice": label, "input_chars": len(text)},
            lambda response: TTSResult(
                audio_data=require_pcm(response.content, response.headers.get("content-type", "")),
                sample_rate=SAMPLE_RATE, sample_width=2, channels=1, model=self.model, voice_name=label,
                metadata={"voice_id": voice_id}))


def build_elevenlabs(cfg: "TTSModelConfig", ssl_verify: Optional[bool] = None) -> TTSClient:
    """Factory for the registry (manifest key ``provides_tts``)."""
    api_key, base_url = resolve_api_key(
        cfg.api_key, cfg.base_url, default_base_url=ElevenLabsTTSClient.default_base_url,
        provider=ElevenLabsTTSClient.provider, local_fallback=False)
    return ElevenLabsTTSClient(
        model=cfg.model or DEFAULT_MODEL, api_key=api_key, base_url=base_url, default_voice=cfg.voice,
        request_timeout=cfg.request_timeout, max_retries=cfg.max_retries, ssl_verify=ssl_verify,
        voice_settings=cfg.voice_settings)
