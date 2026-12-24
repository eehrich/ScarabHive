"""Images from a provider's base64, and what the shared image request does with an answer without one."""
from __future__ import annotations

import base64
import io
import ssl
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from agent_system.config.models import ImageModelConfig
from plugins.llm_common import images
from plugins.llm_common.agentless import RequestFailed
from plugins.llm_common.images import HttpImageClient, decode_image


def _png(size=(4, 4)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (10, 20, 30)).save(buffer, format="PNG")
    return buffer.getvalue()


def test_line_breaks_in_the_base64_are_no_error():
    encoded = base64.b64encode(_png((6, 3))).decode()
    image = decode_image("\n".join(encoded[i:i + 16] for i in range(0, len(encoded), 16)))
    assert image.data == _png((6, 3))
    assert (image.mime_type, image.width, image.height) == ("image/png", 6, 3)


@pytest.mark.parametrize("text, why", [
    (" \n", "empty"),
    ("no base64!", "invalid base64"),
    (base64.b64encode(b"<svg/>").decode(), "Unrecognised image container"),
])
def test_what_is_no_image_is_refused(text, why):
    with pytest.raises(ValueError, match=why):
        decode_image(text)


def test_an_image_too_large_is_refused_before_it_is_decoded(monkeypatch):
    encoded = base64.b64encode(_png()).decode()
    monkeypatch.setattr(images, "_MAX_B64_CHARS", len(encoded) - 1)
    monkeypatch.setattr(images.base64, "b64decode", lambda *args, **kwargs: pytest.fail("decoded"))
    with pytest.raises(ValueError, match="exceeds"):
        decode_image(encoded)
    monkeypatch.setattr(images, "_MAX_RAW_B64_CHARS", 10)
    with pytest.raises(ValueError, match="exceeds"):
        decode_image(" " * 11)


class _Client(HttpImageClient):
    provider = "test_image"
    default_base_url = "http://provider.test/"

    def _wire(self, prompt, references, aspect_ratio, image_size, seed):
        return self.base_url, {}, {"prompt": prompt}

    def _usage(self, data):
        return data.get("usage")

    def _read(self, data):
        self._require_images([], [data["text"]], "SAFETY")


@pytest.fixture
def hooks(monkeypatch):
    """The reports of the end."""
    monkeypatch.setattr(images, "notify_image_request", AsyncMock())
    monkeypatch.setattr(images, "notify_image_response", ends := AsyncMock())
    return ends


async def test_an_answer_without_an_image_says_why_and_what_it_cost(monkeypatch, hooks):
    async def answer(self, url, **kwargs):
        return httpx.Response(200, json={"text": "I cannot draw that.", "usage": {"cost": 0.25}})
    monkeypatch.setattr(httpx.AsyncClient, "post", answer)
    with pytest.raises(RequestFailed, match=r"no image \(finish reason SAFETY\): I cannot draw that\.") as raised:
        await _Client("m", "k").generate("a fish")
    assert raised.value.usage == {"cost": 0.25}
    assert hooks.await_args.kwargs["usage"] == {"cost": 0.25}


@pytest.mark.parametrize("error, attempts", [
    (httpx.ConnectError("refused"), 3),                     # nothing was sent, nothing generated
    (httpx.ReadTimeout("too slow"), 1),                     # generated and billed, maybe
    (ssl.SSLError(1, "bad record mac"), 1),
    (httpx.DecodingError("bad gzip"), 1),
    (httpx.Response(503, text="overloaded"), 3),
    (httpx.Response(504, text="the origin took too long"), 1),
    (httpx.Response(524, text="the origin took too long"), 1),
])
async def test_a_paid_request_is_not_repeated_once_the_image_may_exist(monkeypatch, hooks, error, attempts):
    sent = []

    async def fail(self, url, **kwargs):
        sent.append(url)
        if isinstance(error, httpx.Response):
            return error
        raise error
    monkeypatch.setattr(httpx.AsyncClient, "post", fail)
    monkeypatch.setattr("asyncio.sleep", AsyncMock())
    says = str(error.status_code) if isinstance(error, httpx.Response) else type(error).__name__
    with pytest.raises(RequestFailed, match=says):
        await _Client("m", "k", max_retries=2).generate("a fish")
    assert len(sent) == attempts


async def test_the_entry_s_settings_reach_the_connection_and_the_wire(monkeypatch, hooks):
    connections, asked = [], []
    connect = httpx.AsyncClient.__init__

    def init(self, **kwargs):
        connections.append(kwargs)
        connect(self, **kwargs)

    async def answer(self, url, **kwargs):
        return httpx.Response(200, json={"text": "no"})

    class Client(_Client):
        def _wire(self, prompt, references, aspect_ratio, image_size, seed):
            asked.append((aspect_ratio, image_size))
            return super()._wire(prompt, references, aspect_ratio, image_size, seed)
    monkeypatch.setattr(httpx.AsyncClient, "__init__", init)
    monkeypatch.setattr(httpx.AsyncClient, "post", answer)
    entry = ImageModelConfig(provider="test_image", model="m", aspect_ratio="16:9", image_size="2K",
                             request_timeout=42, max_retries=1)
    client = Client.from_config(entry, "k", "http://provider.test", False)
    with pytest.raises(RequestFailed):
        await client.generate("a fish")
    assert asked == [("16:9", "2K")] and client.max_retries == 1
    [connection] = connections
    assert connection["timeout"].read == 42 and connection["verify"].verify_mode == ssl.CERT_NONE
