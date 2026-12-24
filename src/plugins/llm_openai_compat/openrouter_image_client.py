"""Images over OpenRouter's ``/chat/completions``.

Asked for with ``modalities: ["image", "text"]`` and ``image_config``; they come back as base64
data URIs in ``choices[0].message.images`` or among the content parts, with the billed ``usage.cost``.
"""
from __future__ import annotations

import base64
import re
from typing import Any, Optional, TYPE_CHECKING

from agent_system.llm.image import GeneratedImage, ImageInput
from plugins.llm_common.api_keys import resolve_api_key
from plugins.llm_common.images import HttpImageClient, decode_image

if TYPE_CHECKING:
    from agent_system.config.models import ImageModelConfig

_DATA_URI = re.compile(r"\s*data:image/(?:png|jpeg|webp|gif);base64\s*,", re.IGNORECASE)


class OpenRouterImageClient(HttpImageClient):
    provider = "openrouter_image"
    default_base_url = "https://openrouter.ai/api/v1"

    def _wire(self, prompt: str, references: list[tuple[ImageInput, str]], aspect_ratio: Optional[str],
              image_size: Optional[str], seed: Optional[int]) -> tuple[str, dict[str, str], dict[str, Any]]:
        content: Any = prompt
        if references:
            content = [{"type": "image_url", "image_url": {
                "url": f"data:{mime};base64,{base64.b64encode(ref.data).decode('ascii')}"}}
                for ref, mime in references]
            content.append({"type": "text", "text": prompt})
        body: dict[str, Any] = {"model": self.model, "modalities": ["image", "text"],
                                "messages": [{"role": "user", "content": content}]}
        config = {"aspect_ratio": aspect_ratio, "image_size": image_size}
        if config := {name: value for name, value in config.items() if value}:
            body["image_config"] = config
        if seed is not None:
            body["seed"] = seed
        return f"{self.base_url}/chat/completions", {"Authorization": f"Bearer {self.api_key}"}, body

    def _usage(self, data: dict[str, Any]) -> Optional[dict[str, Any]]:
        usage = data.get("usage")
        return usage if isinstance(usage, dict) else None

    def _read(self, data: dict[str, Any]) -> tuple[list[GeneratedImage], str, Optional[str]]:
        choices = data.get("choices")
        choice = choices[0] if isinstance(choices, list) and choices and isinstance(choices[0], dict) else {}
        if error := data.get("error") or choice.get("error"):
            raise ValueError(f"API error: {error.get('message') or error if isinstance(error, dict) else error}")
        message = choice.get("message")
        if not isinstance(message, dict):  # null where a filter stopped the image: the reason is said below
            message = {}
        content, extra = message.get("content"), message.get("images")
        parts = [{"type": "text", "text": content}] if isinstance(content, str) else content
        images, texts = [], []
        for part in [*(extra if isinstance(extra, list) else ()), *(parts if isinstance(parts, list) else ())]:
            if not isinstance(part, dict):
                continue
            if url := _image_url(part):
                images.append(_decode_data_uri(url))
            elif part.get("type") == "text" and isinstance(part.get("text"), str) and part["text"].strip():
                texts.append(part["text"].strip())
        finish_reason = choice.get("finish_reason")
        self._require_images(images, texts, finish_reason)
        return images, "\n".join(texts), finish_reason


def _image_url(part: dict[str, Any]) -> Optional[str]:
    image = part.get("image_url")
    if isinstance(image, dict):
        image = image.get("url")
    elif image is None and part.get("type") == "image_url":
        image = part.get("url")
    return image if isinstance(image, str) else None


def _decode_data_uri(url: str) -> GeneratedImage:
    """Data URIs only: an address a model names is not fetched."""
    head = _DATA_URI.match(url)
    if head is None:
        raise ValueError(f"unsupported image URL (expected a base64 data URI of PNG, JPEG, WebP or GIF, "
                         f"got {url.lstrip()[:40]!r})")
    return decode_image(url[head.end():])


def build_openrouter_image(cfg: "ImageModelConfig", ssl_verify: Optional[bool] = None) -> OpenRouterImageClient:
    """Factory for the registry (manifest key ``provides_image``)."""
    api_key, base_url = resolve_api_key(
        cfg.api_key, cfg.base_url,
        default_base_url=OpenRouterImageClient.default_base_url, provider=OpenRouterImageClient.provider)
    return OpenRouterImageClient.from_config(cfg, api_key, base_url, ssl_verify)
