"""An output over the attachment limit is not reported as in front of the model."""
from pathlib import Path

from agent_system.utils import multimodal_media


def test_attach_problem_names_size_and_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(multimodal_media, "DEFAULT_MAX_AUDIO_SIZE_MB", 0.001)
    big = tmp_path / "long.wav"
    big.write_bytes(b"x" * 4096)
    small = tmp_path / "short.wav"
    small.write_bytes(b"x" * 10)
    assert "over the" in multimodal_media.attach_problem(big, "audio")
    assert multimodal_media.attach_problem(small, "audio") is None
    assert "cannot be read" in multimodal_media.attach_problem(Path(tmp_path / "missing.png"), "image")


def test_a_too_large_load_is_named_and_not_attached(tmp_path, monkeypatch):
    from plugins.comfyui import outputs, server as module

    monkeypatch.setattr(outputs, "attach_problem", lambda path, kind: "too big" if "big" in str(path) else None)
    big, ok = tmp_path / "big.png", tmp_path / "ok.png"
    big.write_bytes(b"x")
    ok.write_bytes(b"x")
    server = object.__new__(module.ComfyUIServer)  # _add_loaded reads no instance state
    loaded, multimodal = [], []
    for path in (big, ok):
        server._add_loaded(path, "image", "Loaded image", loaded, multimodal)
    assert [m["path"] for m in multimodal] == [str(ok)]
    assert loaded[0]["not_attached"] == "too big"


def test_a_too_large_output_is_named_and_not_attached(tmp_path, monkeypatch):
    from plugins.comfyui import outputs, server as module

    monkeypatch.setattr(outputs, "attach_problem", lambda path, kind: "too big" if "big" in str(path) else None)
    server = object.__new__(module.ComfyUIServer)  # reads no instance state
    big = {"full_path": str(tmp_path / "big.png"), "filename": "big.png"}
    ok = {"full_path": str(tmp_path / "ok.png"), "filename": "ok.png"}

    multimodal = server._build_multimodal_content({"images": [big, ok]})

    assert [m["path"] for m in multimodal] == [ok["full_path"]]
    assert big["not_attached"] == "too big" and "not_attached" not in ok
