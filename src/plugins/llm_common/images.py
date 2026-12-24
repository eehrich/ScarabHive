"""What the HTTP image clients share: the one request, its errors, and the images decoded from its answer.

A client brings its wire: how a request is written (``_wire``) and how an answer is read (``_read``).
"""
from __future__ import annotations

import asyncio
import base64
from typing import Any, Optional, Self, Sequence

import httpx

from agent_system.llm.image import (
    GeneratedImage, ImageClient, ImageInput, ImageResult, detect_image_mime, image_dimensions,
    notify_image_request, notify_image_response,
)

from .agentless import AgentlessRequest, RequestFailed, json_object, named, refusal
from .http_status import RETRYABLE_STATUS
from .network_errors import NETWORK_ERRORS, NEVER_SENT

__all__ = ["HttpImageClient", "decode_image"]

MAX_IMAGE_BYTES = 50 * 1024 * 1024
_MAX_B64_CHARS = ((MAX_IMAGE_BYTES + 2) // 3) * 4
#: With room for line breaks (one per 64 to 76 characters), not for a body of white space.
_MAX_RAW_B64_CHARS = _MAX_B64_CHARS + _MAX_B64_CHARS // 32 + 64
#: Without the gateway timeouts: the image behind one may have been made, and billed.
_FAILED_UNPAID = RETRYABLE_STATUS - {504, 524}
_TOO_LARGE = f"generated image exceeds the {MAX_IMAGE_BYTES // (1024 * 1024)} MiB limit"


def decode_image(text: str) -> GeneratedImage:
    """The image a provider sent as base64; ``ValueError`` when it is none or too large."""
    if len(text) > _MAX_RAW_B64_CHARS:
        raise ValueError(_TOO_LARGE)
    compact = "".join(text.split())
    if not compact:
        raise ValueError("empty base64 image payload")
    if len(compact) > _MAX_B64_CHARS:
        raise ValueError(_TOO_LARGE)
    try:
        raw = base64.b64decode(compact, validate=True)
    except ValueError as error:
        raise ValueError(f"invalid base64 image payload: {error}") from error
    if len(raw) > MAX_IMAGE_BYTES:
        raise ValueError(_TOO_LARGE)
    width, height = image_dimensions(raw)
    return GeneratedImage(data=raw, mime_type=detect_image_mime(raw), width=width, height=height)


class HttpImageClient(ImageClient):
    """An image model behind one JSON POST."""

    #: The name in the manifest's ``provides_image``; the hooks book a call under it.
    provider: str
    default_base_url: str

    supports_reference_images = True
    max_reference_images = 14
    supports_aspect_ratio = True
    supports_image_size = True
    supports_seed = True

    def __init__(self, model: str, api_key: str, base_url: Optional[str] = None,
                 default_aspect_ratio: Optional[str] = None, default_image_size: Optional[str] = None,
                 request_timeout: int = 180, max_retries: int = 3, ssl_verify: Optional[bool] = None) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = (base_url or self.default_base_url).rstrip("/")
        self.default_aspect_ratio = default_aspect_ratio
        self.default_image_size = default_image_size
        self.request_timeout = request_timeout
        self.max_retries = max(0, int(max_retries))
        self._ssl_verify = ssl_verify

    @classmethod
    def from_config(cls, cfg: Any, api_key: str, base_url: str, ssl_verify: Optional[bool]) -> Self:
        """The client of an ``ImageModelConfig``, its key and endpoint resolved by the provider's factory."""
        return cls(model=cfg.model, api_key=api_key, base_url=base_url, default_aspect_ratio=cfg.aspect_ratio,
                   default_image_size=cfg.image_size, request_timeout=cfg.request_timeout,
                   max_retries=cfg.max_retries, ssl_verify=ssl_verify)

    def _wire(self, prompt: str, references: list[tuple[ImageInput, str]], aspect_ratio: Optional[str],
              image_size: Optional[str], seed: Optional[int]) -> tuple[str, dict[str, str], dict[str, Any]]:
        """``(url, headers, body)`` of the request. Runs in a thread: references are encoded here."""
        raise NotImplementedError

    def _read(self, data: dict[str, Any]) -> tuple[list[GeneratedImage], str, Optional[str]]:
        """``(images, text, finish reason)`` of an answer; ``ValueError`` says why there is no image."""
        raise NotImplementedError

    def _usage(self, data: dict[str, Any]) -> Optional[dict[str, Any]]:
        raise NotImplementedError

    @staticmethod
    def _require_images(images: list[GeneratedImage], texts: list[str], finish_reason: Optional[str]) -> None:
        """Say why there is none: a model that declines answers in words, or in its finish reason."""
        if not images:
            reason = f" (finish reason {finish_reason})" if finish_reason else ""
            said = f": {' '.join(texts)[:200]}" if texts else ""
            raise ValueError(f"the model returned no image{reason}{said}")

    async def generate(self, prompt: str, *, reference_images: Optional[Sequence[ImageInput]] = None,
                       aspect_ratio: Optional[str] = None, image_size: Optional[str] = None,
                       seed: Optional[int] = None, n: int = 1, cancellation_token: Any = None) -> ImageResult:
        references = self.check_request(prompt, reference_images=reference_images, aspect_ratio=aspect_ratio,
                                        image_size=image_size, seed=seed, n=n)
        aspect_ratio = aspect_ratio or self.default_aspect_ratio
        image_size = image_size or self.default_image_size
        url, headers, body = await asyncio.to_thread(
            self._wire, prompt, references, aspect_ratio, image_size, seed)
        shown = {
            "model": self.model, "prompt": prompt, "aspect_ratio": aspect_ratio, "image_size": image_size,
            "seed": seed,
            # never the bytes: the debugger would store megabytes per request
            "reference_images": [{"mime_type": mime, "bytes": len(ref.data), "label": ref.label}
                                 for ref, mime in references],
        }
        timeout = httpx.Timeout(connect=15.0, read=float(self.request_timeout), write=60.0, pool=10.0)
        async with AgentlessRequest(self.provider, self.model, url, shown,
                                    notify_image_request, notify_image_response) as request:
            try:
                response = await request.post(
                    json=body, headers=headers, timeout=timeout, ssl_verify=self._ssl_verify,
                    retries=self.max_retries, cancellation_token=cancellation_token,
                    statuses=_FAILED_UNPAID, errors=NEVER_SENT)
            except NETWORK_ERRORS as error:
                hint = (" (increase request_timeout rather than retrying a timed-out generation)"
                        if isinstance(error, httpx.ReadTimeout) else "")
                raise self._failed(named(error) + hint) from error
            if not response.is_success:
                raise self._failed(refusal(response))
            usage = None
            try:
                data = json_object(response)
                usage = self._usage(data)
                images, text, finish_reason = await asyncio.to_thread(self._read, data)
            except ValueError as error:
                raise self._failed(str(error), usage) from error
            await request.end(image_count=len(images), image_bytes_len=sum(len(im.data) for im in images),
                              dimensions=[(im.width, im.height) for im in images],
                              usage=usage, finish_reason=finish_reason)
        return ImageResult(images=images, model=self.model, text=text, usage=usage,
                           metadata={"finish_reason": finish_reason, "provider": self.provider})

    def _failed(self, why: str, usage: Optional[dict[str, Any]] = None) -> RequestFailed:
        return RequestFailed(f"{self.provider} ({self.model}): {why}", usage)
