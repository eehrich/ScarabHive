"""Images over Gemini's native ``models/{model}:generateContent``, from a text or from reference images."""
from __future__ import annotations

import base64
from typing import Any, Optional, TYPE_CHECKING

from agent_system.llm.image import GeneratedImage, ImageInput
from plugins.llm_common.images import HttpImageClient, decode_image

from .gemini_rest import DEFAULT_BASE_URL, answer_parts, generate_url, inline_data, resolve_gemini_key
from .gemini_stream import extract_usage_from_metadata

if TYPE_CHECKING:
    from agent_system.config.models import ImageModelConfig


class GeminiImageClient(HttpImageClient):
    provider = "gemini_image"
    default_base_url = DEFAULT_BASE_URL

    def _wire(self, prompt: str, references: list[tuple[ImageInput, str]], aspect_ratio: Optional[str],
              image_size: Optional[str], seed: Optional[int]) -> tuple[str, dict[str, str], dict[str, Any]]:
        parts: list[dict[str, Any]] = [
            {"inlineData": {"mimeType": mime, "data": base64.b64encode(ref.data).decode("ascii")}}
            for ref, mime in references]
        parts.append({"text": prompt})
        config: dict[str, Any] = {"responseModalities": ["TEXT", "IMAGE"]}
        image_config = {"aspectRatio": aspect_ratio, "imageSize": image_size}
        if image_config := {name: value for name, value in image_config.items() if value}:
            config["imageConfig"] = image_config
        if seed is not None:
            config["seed"] = seed
        return (generate_url(self.base_url, self.model), {"x-goog-api-key": self.api_key},
                {"contents": [{"role": "user", "parts": parts}], "generationConfig": config})

    def _usage(self, data: dict[str, Any]) -> Optional[dict[str, Any]]:
        return extract_usage_from_metadata(data.get("usageMetadata")) or None

    def _read(self, data: dict[str, Any]) -> tuple[list[GeneratedImage], str, Optional[str]]:
        parts, finish_reason = answer_parts(data)
        images, texts = [], []
        for part in parts:
            if image := inline_data(part):
                images.append(decode_image(image))
            elif isinstance(part.get("text"), str) and part["text"].strip():
                texts.append(part["text"].strip())
        self._require_images(images, texts, finish_reason)
        return images, "\n".join(texts), finish_reason


def build_gemini_image(cfg: "ImageModelConfig", ssl_verify: Optional[bool] = None) -> GeminiImageClient:
    """Factory for the registry (manifest key ``provides_image``)."""
    api_key, base_url = resolve_gemini_key(cfg.api_key, cfg.base_url, GeminiImageClient.provider)
    return GeminiImageClient.from_config(cfg, api_key, base_url, ssl_verify)
