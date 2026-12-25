"""A request over Gemini's size limit loses the attachments of its oldest turns, and only those."""
import base64
import io

import pytest
from PIL import Image

from agent_system.llm.models import ChatMessage
from plugins.llm_gemini import gemini_request_size
from plugins.llm_gemini.gemini_client import GeminiClient
from plugins.llm_gemini.gemini_request_size import within_the_limit


@pytest.fixture(autouse=True)
def limits(monkeypatch):
    monkeypatch.setattr(gemini_request_size, "_MAX_BYTES", 1000)
    monkeypatch.setattr(gemini_request_size, "_STEP_BYTES", 200)


def _turn(*parts) -> dict:
    return {"role": "user", "parts": [{"text": part} if isinstance(part, str) else
                                      {"inlineData": {"mimeType": "image/png", "data": "x" * part}} for part in parts]}


def _kept(contents: list) -> list:
    return [[len(part["inlineData"]["data"]) if "inlineData" in part else part["text"][:14] for part in content["parts"]]
            for content in contents]


@pytest.mark.parametrize("turns,kept", [
    ([_turn(400), _turn(300), _turn(300)], [[400], [300], [300]]),
    ([_turn("q", 300), _turn(100, 300), _turn(300), _turn(100)], [["q", "[Image removed"], [100, 300], [300], [100]]),
    ([_turn(100), _turn(200), _turn(400), _turn(400)], [["[Image removed"], ["[Image removed"], [400], [400]]),
    ([_turn(50), _turn("t" * 300), _turn(400), _turn(400)], [["[Image removed"], ["t" * 14], [400], [400]]),
    ([_turn(900), _turn(900)], [[900], [900]]),
    ([{"role": "tool", "parts": [{"functionResponse": {"response": {"result": "r" * 900}}}, *_turn(200)["parts"]]},
      _turn(1), _turn(1)], [["[Image removed"], [1], [1]])], ids=[
    "at the limit", "a whole step", "the oldest first", "texts stay", "the latest stay", "a large answer counts"])
def test_the_oldest_attachments_go_first(turns, kept):
    if turns[0]["role"] == "tool":
        result = within_the_limit(turns)
        assert "functionResponse" in result[0]["parts"].pop(0)
        assert _kept(result) == kept
        return
    before = _kept(turns)
    assert _kept(within_the_limit(turns)) == kept
    assert _kept(turns) == before, "the given contents were changed"


def test_every_request_is_kept_within_it():
    def turn(role: str, width: int) -> ChatMessage:
        file = io.BytesIO()
        Image.effect_noise((width, 24), 64).save(file, "PNG")
        png = base64.b64encode(file.getvalue()).decode()
        return ChatMessage(role=role, content=[{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png}"}}])

    asked = [turn("user", 32), ChatMessage(role="assistant", content="a"), turn("user", 8)]
    first, _, last = GeminiClient(model="m", api_key="k").request_body(asked, [])["contents"]
    assert "Image removed" in first["parts"][0]["text"] and "inlineData" in last["parts"][0]


def test_what_is_left_out_changes_once_per_step():
    """Between two steps each request begins like the one before, or no cache would hold."""
    turns = [_turn(50) for _ in range(40)]
    left_out = [sum(parts != [50] for parts in _kept(within_the_limit(turns[:count]))) for count in range(21, 41)]
    assert left_out == [4] * 4 + [8] * 4 + [12] * 4 + [16] * 4 + [20] * 4
