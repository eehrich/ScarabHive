"""What the HTTP speech clients share: the one request, and what counts as no audio."""
from __future__ import annotations

import re
from typing import Any, Callable, Mapping, Optional

import httpx

from agent_system.llm.tts import TTSClient, TTSResult, notify_tts_request, notify_tts_response

from .agentless import AgentlessRequest, RequestFailed, named, refusal
from .network_errors import NETWORK_ERRORS

__all__ = ["HttpSpeechClient", "require_pcm"]

_NOT_AUDIO = re.compile(r"application/(?:[\w.-]+\+)?json|text/", re.IGNORECASE)
#: How the containers of other formats begin.
_CONTAINERS = (b"ID3", b"RIFF", b"OggS", b"fLaC")


def require_pcm(data: bytes, content_type: str) -> bytes:
    """*data*, unless it is no raw PCM: an error page or an MP3 would end up in the recording as noise.

    A label alone refuses no audio, since gateways pass on the wrong one.
    """
    if not data:
        raise ValueError("no audio in the answer")
    mpeg_frame = "mpeg" in content_type.lower() and len(data) > 1 and data[0] == 0xFF and data[1] & 0xE0 == 0xE0
    if mpeg_frame or data.startswith(_CONTAINERS) or _NOT_AUDIO.match(content_type):
        raise ValueError(f"no PCM audio: {len(data)} bytes of {content_type or 'unnamed content'} ({data[:200]!r})")
    return data


class HttpSpeechClient(TTSClient):
    """A speech model behind one JSON POST that answers with the audio itself."""

    #: The name in the manifest's ``provides_tts``; the hooks book a call under it.
    provider: str
    default_base_url: str

    def __init__(self, model: str, api_key: str, base_url: Optional[str] = None, default_voice: Optional[str] = None,
                 request_timeout: int = 300, max_retries: int = 3, ssl_verify: Optional[bool] = None) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.default_voice = default_voice
        self.request_timeout = request_timeout
        self.max_retries = max_retries
        self._ssl_verify = ssl_verify

    def _agentless(self, url: str, shown: dict[str, Any]) -> AgentlessRequest:
        return AgentlessRequest(self.provider, self.model, url, shown, notify_tts_request, notify_tts_response)

    async def _post(self, request: AgentlessRequest, **content: Any) -> httpx.Response:
        """What the provider answers; a network error, often without a text of its own, says who failed."""
        try:
            return await request.post(timeout=self.request_timeout, ssl_verify=self._ssl_verify,
                                      retries=self.max_retries, **content)
        except NETWORK_ERRORS as error:
            raise RequestFailed(f"{self.provider} ({self.model}): {named(error)}") from error

    async def _speak(self, url: str, body: dict[str, Any], headers: Mapping[str, str], shown: dict[str, Any],
                     result: Callable[[httpx.Response], TTSResult]) -> TTSResult:
        """POST *body*, make the *result* of the answer (``ValueError`` when it holds none); the hooks see *shown*.

        A provider that says what the audio cost leaves it in the result's ``metadata["usage"]``.
        """
        async with self._agentless(url, shown) as request:
            response = await self._post(request, json=body, headers=headers)
            if not response.is_success:
                raise httpx.HTTPStatusError(f"{self.provider} ({self.model}): {refusal(response)}",
                                            request=response.request, response=response)
            try:
                audio = result(response)
            except ValueError as error:
                raise RequestFailed(f"{self.provider} ({self.model}): {error}") from error
            await request.end(audio_seconds=audio.duration_seconds, audio_bytes_len=len(audio.audio_data),
                              usage=audio.metadata.get("usage"))
            return audio
