"""Google Gemini TTS client (official google-genai SDK).

Moved out of agent_system/llm/tts.py (2026-08-26): provider wire code
lives with its plugin, and this was the last SDK import in core llm/.
Registered for the TTS registry seam via TTS_PROVIDERS below and
`provides_tts = ["gemini_tts"]` in this plugin's manifest.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional, TYPE_CHECKING

from agent_system.llm.tts import (
    TTSClient, TTSResult, TTSSpeaker, TTSVoice,
    notify_tts_request, notify_tts_response,
)

if TYPE_CHECKING:
    from agent_system.config.models import TTSModelConfig

logger = logging.getLogger(__name__)


class GeminiTTSClient(TTSClient):
    """Google Gemini TTS client using the official google-genai SDK.
    
    Supported models:
        - gemini-2.5-flash-preview-tts  (fast, cost-effective)
        - gemini-2.5-pro-preview-tts    (higher quality)
    
    Output format: 24 kHz, 16-bit, mono PCM.
    Context window limit: 32k tokens.
    """

    # Gemini TTS output is always 24kHz 16-bit mono PCM
    SAMPLE_RATE = 24000
    SAMPLE_WIDTH = 2
    CHANNELS = 1
    DEFAULT_VOICE = "Kore"

    def __init__(
        self,
        model: str = "gemini-2.5-flash-preview-tts",
        api_key: Optional[str] = None,
        request_timeout: int = 300,
        max_retries: int = 3,
        default_voice: Optional[str] = None,
    ) -> None:
        """Initialise the Gemini TTS client.
        
        Args:
            model: Gemini TTS model name.
            api_key: Google AI API key. Falls back to GEMINI_API_KEY / GOOGLE_API_KEY env vars.
            request_timeout: Request timeout in seconds.
            max_retries: Max retry attempts on transient errors.
        """
        import os

        self.model = model
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise ValueError(
                "API key required for Gemini TTS. Set api_key parameter, "
                "or GEMINI_API_KEY / GOOGLE_API_KEY environment variable."
            )
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        # Review finding: TTSModelConfig.voice used to be silently ignored on
        # this provider — the model entry's default voice now applies here too.
        self.default_voice = default_voice or self.DEFAULT_VOICE

        from google import genai as _genai
        from google.genai import types as _types
        # Without http_options the SDK passes timeout=None down to httpx —
        # i.e. NO timeout at all, and a hanging connection stalls the whole
        # scene forever (the log line below promised a timeout that did not
        # exist). HttpOptions.timeout is in MILLISECONDS.
        self._client = _genai.Client(
            api_key=self.api_key,
            http_options=_types.HttpOptions(
                timeout=int(self.request_timeout * 1000)),
        )

        logger.info(
            "Initialized GeminiTTSClient model=%s timeout=%ss retries=%s",
            self.model, self.request_timeout, self.max_retries,
        )

    # ----- public API --------------------------------------------------------

    async def synthesize(
        self,
        text: str,
        *,
        voice: Optional[TTSVoice] = None,
        language: Optional[str] = None,
        system_instruction: Optional[str] = None,
        seed: Optional[int] = None,
    ) -> TTSResult:
        """Single-speaker TTS via Gemini."""
        from google.genai import types

        self.check_voice(voice)
        voice_name = voice.name if voice else self.default_voice

        speech_config = types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(
                    voice_name=voice_name,
                )
            )
        )

        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=speech_config,
            seed=seed,
        )

        # Gemini TTS models don't support system_instruction in config
        # (causes 500 INTERNAL). Prepend it to the text as a prompt prefix.
        if system_instruction:
            text = f"{system_instruction}\n\n{text}"

        audio_data = await self._generate(
            text,
            config,
            hook_meta={
                "voice": voice_name,
                "seed": seed,
                "language": language,
                "system_instruction_chars": len(system_instruction) if system_instruction else 0,
                "speakers": "single",
            },
        )

        return TTSResult(
            audio_data=audio_data,
            sample_rate=self.SAMPLE_RATE,
            sample_width=self.SAMPLE_WIDTH,
            channels=self.CHANNELS,
            model=self.model,
            voice_name=voice_name,
        )

    async def synthesize_multi_speaker(
        self,
        text: str,
        *,
        speakers: list[TTSSpeaker],
        language: Optional[str] = None,
    ) -> TTSResult:
        """Multi-speaker TTS via Gemini (max 2 speakers)."""
        for sp in speakers:
            self.check_voice(sp.voice)
        from google.genai import types

        if len(speakers) > 2:
            raise ValueError("Gemini TTS supports at most 2 speakers.")
        if not speakers:
            raise ValueError("At least one speaker is required.")

        speaker_voice_configs = [
            types.SpeakerVoiceConfig(
                speaker=sp.name,
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(
                        voice_name=sp.voice.name,
                    )
                ),
            )
            for sp in speakers
        ]

        speech_config = types.SpeechConfig(
            multi_speaker_voice_config=types.MultiSpeakerVoiceConfig(
                speaker_voice_configs=speaker_voice_configs,
            )
        )

        config = types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=speech_config,
        )

        voice_names = ", ".join(f"{s.name}={s.voice.name}" for s in speakers)
        audio_data = await self._generate(
            text,
            config,
            hook_meta={
                "voices": voice_names,
                "language": language,
                "speakers": f"multi:{len(speakers)}",
            },
        )

        return TTSResult(
            audio_data=audio_data,
            sample_rate=self.SAMPLE_RATE,
            sample_width=self.SAMPLE_WIDTH,
            channels=self.CHANNELS,
            model=self.model,
            voice_name=voice_names,
        )

    # ----- internal ----------------------------------------------------------

    async def _generate(
        self,
        text: str,
        config: Any,
        *,
        hook_meta: Optional[Dict[str, Any]] = None,
    ) -> bytes:
        """Call the Gemini generate_content API and extract audio bytes.

        Runs the synchronous SDK call in a thread executor to stay async.
        Retries on transient server errors with exponential backoff.

        Emits PRE_LLM_REQUEST / POST_LLM_RESPONSE hook events so the message
        debugger (and any other hook consumer) sees the TTS call.

        Args:
            text: The (possibly system-prompt-prefixed) input text.
            config: GenerateContentConfig passed to the SDK.
            hook_meta: Extra request metadata for the debugger payload —
                voice, seed, language, speakers, etc. Not used by the SDK.
        """
        import asyncio
        import time as _time

        from google.genai.errors import ServerError, APIError

        from plugins.llm_common.network_errors import NETWORK_ERRORS, is_permanent_network_error

        url = f"google-genai://{self.model}:generate_content"
        # Send full text (not preview) so the debugger has the complete prompt.
        # 7-10 kB per scene is fine for the SQLite debugger DB; the raw audio
        # response is what would blow it up, and we never put that in payloads.
        request_payload: Dict[str, Any] = {
            "model": self.model,
            "contents": text,
            "contents_chars": len(text),
            "modalities": ["AUDIO"],
        }
        if hook_meta:
            request_payload.update(hook_meta)
        await self._notify_tts_pre_request(url, request_payload)

        last_error: Optional[Exception] = None
        _start = _time.time()

        # max_retries is a RETRY count, so attempts = retries + 1 — same
        # semantics as the speech client. It used to be `range(max_retries)`,
        # which made the config value `max_retries: 0` (explicitly allowed,
        # ge=0, and meaning "no retries" everywhere else) synthesize NOTHING:
        # zero API calls, guaranteed failure.
        attempts = self.max_retries + 1
        for attempt in range(attempts):
            try:
                response = await asyncio.to_thread(
                    self._client.models.generate_content,
                    model=self.model,
                    contents=text,
                    config=config,
                )

                # Extract audio bytes from response
                if (
                    not response.candidates
                    or not response.candidates[0].content
                    or not response.candidates[0].content.parts
                ):
                    raise RuntimeError(
                        f"Gemini TTS returned empty response for model={self.model}"
                    )

                part = response.candidates[0].content.parts[0]
                if not hasattr(part, "inline_data") or part.inline_data is None:
                    raise RuntimeError(
                        f"Gemini TTS response has no inline_data (model={self.model})"
                    )

                audio_bytes = part.inline_data.data
                if not audio_bytes:
                    raise RuntimeError("Gemini TTS returned zero-length audio data")

                duration = len(audio_bytes) / (
                    self.SAMPLE_RATE * self.SAMPLE_WIDTH * self.CHANNELS
                )
                logger.info(
                    "Gemini TTS generated %.1fs audio (%d bytes) model=%s",
                    duration, len(audio_bytes), self.model,
                )
                await self._notify_tts_post_response(
                    url=url,
                    duration_ms=(_time.time() - _start) * 1000,
                    audio_seconds=duration,
                    audio_bytes_len=len(audio_bytes),
                    usage=_usage_from(response),
                )
                return audio_bytes

            except (ServerError, *NETWORK_ERRORS) as exc:
                # 5xx server errors — and transport failures (connect reset,
                # read timeout, DNS blip), which the SDK does NOT wrap in
                # APIError: those used to hit the catch-all below and abort
                # the whole scene on a single network hiccup, discarding every
                # segment already synthesized.
                if is_permanent_network_error(exc):
                    await self._notify_tts_post_response(
                        url=url,
                        duration_ms=(_time.time() - _start) * 1000,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    raise
                last_error = exc
                await self._retry_pause(
                    attempt, attempts, url, _start, exc,
                    f"{type(exc).__name__}: {exc}")

            except APIError as exc:
                # 429 rate limit is also retryable
                if getattr(exc, "code", 0) == 429:
                    last_error = exc
                    await self._retry_pause(
                        attempt, attempts, url, _start, exc, f"429: {exc}")
                else:
                    await self._notify_tts_post_response(
                        url=url,
                        duration_ms=(_time.time() - _start) * 1000,
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    raise

            except Exception as exc:
                # Non-retryable error
                logger.error("Gemini TTS error: %s", exc)
                await self._notify_tts_post_response(
                    url=url,
                    duration_ms=(_time.time() - _start) * 1000,
                    error=f"{type(exc).__name__}: {exc}",
                )
                raise

        await self._notify_tts_post_response(
            url=url,
            duration_ms=(_time.time() - _start) * 1000,
            error=f"Failed after {attempts} attempts: {last_error!r}",
        )
        raise RuntimeError(
            f"Gemini TTS failed after {attempts} attempts: {last_error}"
        ) from last_error

    async def _retry_pause(self, attempt: int, attempts: int, url: str,
                           start: float, exc: Exception, label: str) -> None:
        """Log the retry, tell the hooks, and back off — unless that was the
        last attempt: sleeping up to 30s after the FINAL failure only delays
        the exception the caller is already going to get."""
        import asyncio
        import time as _time

        remaining = attempts - attempt - 1
        logger.warning(
            "Gemini TTS transient error (attempt %d/%d): %s%s",
            attempt + 1, attempts, exc,
            "" if not remaining else f" — retrying in {min(2 ** attempt * 2, 30)}s")
        if not remaining:
            # No hook notification and no backoff after the LAST attempt: the
            # terminal POST follows immediately in _generate, so reporting
            # here as well gives the debugger two responses for one call —
            # the second labelled "[RETRY n/n]" for a retry that never
            # happens, with the attempt's latency counted twice.
            return
        await self._notify_tts_post_response(
            url=url,
            duration_ms=(_time.time() - start) * 1000,
            error=f"[RETRY {attempt + 1}/{attempts}] {label}",
            finish_reason="retry",
        )
        await asyncio.sleep(min(2 ** attempt * 2, 30))

    async def _notify_tts_pre_request(self, url: str, payload: Dict[str, Any]) -> None:
        await notify_tts_request(
            provider="gemini_tts", model=self.model, url=url, payload=payload)

    async def _notify_tts_post_response(self, **kwargs) -> None:
        await notify_tts_response(
            provider="gemini_tts", model=self.model, **kwargs)


def _usage_from(response: Any) -> Optional[dict]:
    """Token counts for a synthesis, if the SDK reported any.

    A Gemini synthesis answers with the same ``usage_metadata`` a chat call
    does — the numbers were here all along and this client dropped them, so
    the spend showed up in no live total. Read off ATTRIBUTES, the way
    gemini_batch.py reads the same SDK object (gemini_client.py reads a dict
    because it parses raw REST JSON), and translated to the canonical names on
    the way out: pricing.normalize_usage reads ``promptTokenCount`` but NOT
    the SDK's snake_case spelling, so handing the attributes over unchanged
    would count every synthesis as ZERO tokens — which in a cost table is
    indistinguishable from free.

    A number is a number whether the SDK hands back an int or a float: the
    narrower check rejected floats, and rejecting them means returning None,
    which is the very "silently free" outcome this function exists to end.
    Booleans are not numbers here, though ``isinstance(True, int)`` says
    otherwise, and neither is whatever a mock answers.

    Nothing in here may fail the synthesis. The audio is already downloaded
    when this runs, and bookkeeping that discards it is worse than
    bookkeeping that is missing.
    """
    try:
        # No early return for a missing usage_metadata: `getattr(None, name,
        # None)` is None, so the "nothing readable" check below already
        # answers that case -- and a branch no test can tell from its absence
        # is not a guard, it is a second place to keep correct.
        meta = getattr(response, "usage_metadata", None)

        def _count(name: str) -> Optional[int]:
            value = getattr(meta, name, None)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return None
            return int(value)

        prompt = _count("prompt_token_count")
        completion = _count("candidates_token_count")
        total = _count("total_token_count")
        cached = _count("cached_content_token_count")
        if prompt is None and completion is None and total is None:
            return None
        usage = {"prompt_tokens": prompt or 0, "completion_tokens": completion or 0}
        if cached:
            # Cache reads are billed at a fraction of a fresh prompt token, and
            # pricing.normalize_usage looks for them under this exact nesting.
            # Dropped, a cached synthesis was priced as if every prompt token
            # had been read fresh -- the one direction that overstates spend.
            # gemini_batch.py and gemini_stream.py read the same field off the
            # same SDK object; only this reader did not.
            usage["prompt_tokens_details"] = {"cached_tokens": cached}
        if total is not None:
            # Carried because it is the authoritative number: thinking tokens
            # are billed as output and appear in the total without appearing
            # in candidates_token_count, and the consumer falls back to
            # prompt + completion when this is absent.
            usage["total_tokens"] = total
        return usage
    except Exception as e:  # noqa: BLE001 - see the docstring
        logger.warning("Gemini TTS: could not read usage_metadata (%s: %s) — "
                       "this synthesis is not booked", type(e).__name__, e)
        return None


# Available Gemini TTS voices for reference / validation
GEMINI_TTS_VOICES: list[str] = [
    "Zephyr", "Puck", "Charon", "Kore", "Fenrir", "Leda",
    "Orus", "Aoede", "Callirrhoe", "Autonoe", "Enceladus", "Iapetus",
    "Umbriel", "Algieba", "Despina", "Erinome", "Algenib", "Rasalgethi",
    "Laomedeia", "Achernar", "Alnilam", "Schedar", "Gacrux", "Pulcherrima",
    "Achird", "Zubenelgenubi", "Vindemiatrix", "Sadachbia", "Sadaltager", "Sulafat",
]


def build_gemini_tts(cfg: "TTSModelConfig") -> TTSClient:
    """Factory for the registry: body of the former make_tts_client branch."""
    return GeminiTTSClient(
        model=cfg.model or "gemini-2.5-flash-preview-tts",
        api_key=cfg.api_key,
        request_timeout=cfg.request_timeout,
        max_retries=cfg.max_retries,
        default_voice=cfg.voice,
    )
