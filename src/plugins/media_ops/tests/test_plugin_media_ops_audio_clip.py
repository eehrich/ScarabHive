"""media_ops load: audio comes as a part, at no more than 16 kHz, with its channels.

Why: a few whole renders in one conversation pushed a request over the context engineer's byte limit, the
older ones were evicted, and the model loaded them again -- a loop. A part keeps each load small.

Real files through the real server and real ffmpeg (skipped without it); the clip is read back with the
stdlib wave module, so rate, channels and length are measured, not taken from the answer.
"""
from __future__ import annotations

import shutil
import struct
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent_system.config.models import ToolServerConfig
from plugins.media_ops import server as server_module
from plugins.media_ops.server import MediaOpsServer

needs_ffmpeg = pytest.mark.skipif(not (shutil.which("ffmpeg") and shutil.which("ffprobe")),
                                  reason="ffmpeg/ffprobe not installed")


def _wav(path: Path, rate: int, channels: int, seconds: float) -> Path:
    frames = int(rate * seconds)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(channels)
        w.setsampwidth(2)
        w.setframerate(rate)
        # left and right differ, so a downmix would show
        w.writeframes(b"".join(struct.pack("<" + "h" * channels, *([1000, -1000][:channels]))
                               for _ in range(frames)))
    return path


def _measure(path: str) -> tuple[int, int, float]:
    with wave.open(path, "rb") as w:
        return w.getframerate(), w.getnchannels(), w.getnframes() / w.getframerate()


@pytest.fixture
def media_root(tmp_path: Path, monkeypatch) -> Path:
    root = tmp_path / "media"
    root.mkdir()
    clips = tmp_path / "data"
    monkeypatch.setattr(server_module, "data_path", lambda *parts: clips.joinpath(*parts))
    return root


@pytest.fixture
def server(media_root: Path) -> MediaOpsServer:
    cfg = ToolServerConfig(type="media_ops", enabled=True, config={
        "allowed_directories": [str(media_root)], "audio_clip_seconds": 2})
    return MediaOpsServer("media_ops", SimpleNamespace(), cfg)


@needs_ffmpeg
async def test_without_start_and_duration_only_the_first_part_comes_at_16khz_in_stereo(server, media_root):
    src = _wav(media_root / "song.wav", 22050, 2, 5)
    res = await server.call("media_ops_load", {"path": str(src)})
    assert res["status"] == "success", res
    attached = res["_multimodal_content"][0]["path"]
    assert attached != str(src)
    rate, channels, seconds = _measure(attached)
    assert (rate, channels) == (16000, 2)
    assert seconds == pytest.approx(2, abs=0.05)
    assert res["clip"] == {"source": "song.wav", "start": 0, "end": 2, "total_seconds": 5}
    assert "start=2" in res["message"]


@needs_ffmpeg
async def test_start_and_duration_pick_the_part_and_stop_at_the_end(server, media_root):
    src = _wav(media_root / "song.wav", 22050, 2, 5)
    res = await server.call("media_ops_load", {"path": str(src), "start": 4, "duration": 10})
    assert res["status"] == "success", res
    assert _measure(res["path"])[2] == pytest.approx(1, abs=0.05)
    assert res["clip"]["end"] == 5
    assert "start=" not in res["message"], "nothing follows the end of the file"

    again = await server.call("media_ops_load", {"path": str(src), "start": 4, "duration": 10})
    assert again["path"] == res["path"], "the same part must come back under the same path"


@needs_ffmpeg
async def test_a_short_file_at_a_low_rate_goes_in_as_it_is(server, media_root):
    src = _wav(media_root / "blip.wav", 8000, 1, 1)
    res = await server.call("media_ops_load", {"path": str(src)})
    assert res["status"] == "success", res
    assert res["path"] == str(src.resolve())


@needs_ffmpeg
async def test_a_low_rate_part_is_not_upsampled(server, media_root):
    src = _wav(media_root / "long.wav", 8000, 1, 5)
    res = await server.call("media_ops_load", {"path": str(src)})
    assert _measure(res["path"])[0] == 8000


@needs_ffmpeg
@pytest.mark.parametrize("args", [{"start": 9}, {"start": -1}, {"duration": 0}, {"start": "2"}])
async def test_a_part_outside_the_file_or_not_a_number_is_refused(server, media_root, args):
    src = _wav(media_root / "song.wav", 22050, 2, 5)
    res = await server.call("media_ops_load", {"path": str(src), **args})
    assert res["error_type"] == "ValidationError", res


async def test_start_on_an_image_is_refused(server, media_root):
    from PIL import Image
    img = media_root / "a.png"
    Image.new("RGB", (4, 4)).save(img)
    res = await server.call("media_ops_load", {"path": str(img), "start": 1})
    assert res["error_type"] == "ValidationError", res


async def test_without_ffmpeg_the_whole_file_goes_in_and_a_part_is_refused(server, media_root, monkeypatch):
    monkeypatch.setattr(server_module.shutil, "which", lambda name: None)
    src = _wav(media_root / "song.wav", 22050, 2, 1)
    res = await server.call("media_ops_load", {"path": str(src)})
    assert res["status"] == "success", res
    assert res["path"] == str(src.resolve())
    assert "clip" not in res

    part = await server.call("media_ops_load", {"path": str(src), "start": 0.5})
    assert part["error_type"] == "ProcessingError", part


@needs_ffmpeg
async def test_the_same_part_loaded_at_once_succeeds_for_every_call_and_leaves_no_temp_file(server, media_root):
    import asyncio
    src = _wav(media_root / "song.wav", 22050, 2, 5)
    results = await asyncio.gather(*(server.call("media_ops_load", {"path": str(src)}) for _ in range(4)))
    assert [r["status"] for r in results] == ["success"] * 4, results
    clips = Path(results[0]["path"]).parent
    assert [p.name for p in clips.iterdir() if ".part." in p.name] == []


@needs_ffmpeg
async def test_a_part_over_the_size_limit_is_refused_with_the_duration_that_fits_before_it_is_cut(
        media_root, tmp_path):
    cfg = ToolServerConfig(type="media_ops", enabled=True, config={
        "allowed_directories": [str(media_root)], "max_file_size_mb": 0.1})
    srv = MediaOpsServer("media_ops", SimpleNamespace(), cfg)
    src = _wav(media_root / "song.wav", 22050, 2, 5)  # 5 s at 16 kHz stereo is ~0.3 MB
    res = await srv.call("media_ops_load", {"path": str(src)})
    assert res["status"] == "error" and res["error_type"] == "ValidationError", res
    assert "at most 1 s" in res["error"]
    assert not (tmp_path / "data").exists(), "the part was cut although it was refused"


def test_the_load_description_names_the_configured_part_length_and_rate(media_root):
    cfg = ToolServerConfig(type="media_ops", enabled=True, config={
        "allowed_directories": [str(media_root)], "audio_clip_seconds": 30, "audio_sample_rate": 11025})
    tools = MediaOpsServer("media_ops", SimpleNamespace(), cfg).get_tools()
    text = next(str(t) for t in tools if "media_ops_load" in str(t))
    assert "11.025 kHz" in text and "first 30 s" in text and "(default 30)" in text, text
