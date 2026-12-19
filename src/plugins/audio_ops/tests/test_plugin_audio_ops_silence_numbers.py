"""silencedetect prints negative starts (encoder priming) and exponents.

"[\\d.]+" skipped "-0.0013" and read "1e-05" as "1"; the index pairing of
starts and ends then shifted every later segment.
"""
import asyncio
import json
import re
import subprocess

import pytest

from plugins.audio_ops.silence import SILENCE_NUMBER

STDERR = ("[silencedetect @ 0x1] silence_start: -0.0013\n"
          "[silencedetect @ 0x1] silence_end: 1.5 | silence_duration: 1e-05\n"
          "[silencedetect @ 0x1] silence_start: 3.25\n")


def test_every_start_is_read():
    assert re.findall(rf"silence_start: {SILENCE_NUMBER}", STDERR) == ["-0.0013", "3.25"]


def test_an_exponent_is_read_whole():
    assert re.findall(rf"silence_duration: {SILENCE_NUMBER}", STDERR) == ["1e-05"]


# The server tools and the CLI share parse_silences / keep_segments. The CLI's
# own copy had drifted: it kept the negative start and its --json list dropped
# the silence that runs to the end of the file.

def test_cli_json_starts_at_zero_and_keeps_the_open_silence(sample_wav_cli, capsys):
    import argparse
    import plugins.audio_ops.__main__ as cli
    detect = argparse.Namespace(file=sample_wav_cli, threshold=-40, min_duration=0.5, json=True)
    assert asyncio.run(cli.cmd_detect_silence(detect)) == 0
    listed = json.loads(capsys.readouterr().out.split("JSON:")[1])
    assert [s["start"] for s in listed] == [0.0, 3.25]
    assert listed[1]["end"] == 5.0


def test_compress_without_a_duration_does_not_cut_the_tail(sample_wav_cli, monkeypatch, capsys):
    """total 0 dropped every second after the last long silence."""
    import argparse
    import plugins.audio_ops.__main__ as cli

    def no_probe(cmd, *args, **kwargs):
        if cmd[0] == "ffprobe":
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="silence_start: 1.0\nsilence_end: 4.0\n")
    monkeypatch.setattr(subprocess, "run", no_probe)
    compress = argparse.Namespace(source=sample_wav_cli, dest="out.wav", max_silence=1.0, threshold=-40, bitrate=192)
    assert asyncio.run(cli.cmd_compress_silence(compress)) == 1
    assert "duration" in capsys.readouterr().err


@pytest.fixture
def sample_wav_cli(tmp_path, monkeypatch):
    import plugins.audio_ops.__main__ as cli
    monkeypatch.setattr(cli, "_workdir_override", tmp_path)
    storage = cli.get_storage_path()
    storage.mkdir(parents=True, exist_ok=True)
    (storage / "a.wav").write_bytes(b"RIFF")

    def fake_run(cmd, *args, **kwargs):
        out = '{"format": {"duration": "5.0"}}' if cmd[0] == "ffprobe" else ""
        return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=STDERR)
    monkeypatch.setattr(subprocess, "run", fake_run)
    return "a.wav"


@pytest.mark.parametrize("stderr", ["", "silence_start: 1.0\nsilence_end: 1.5\n"])
def test_compress_that_only_copies_needs_no_ffprobe(sample_wav_cli, monkeypatch, stderr):
    """No silence, or none longer than max_silence: the file is copied, ffprobe missing must not fail it."""
    import argparse
    import plugins.audio_ops.__main__ as cli

    def no_ffprobe(cmd, *args, **kwargs):
        if cmd[0] == "ffprobe":
            raise FileNotFoundError("ffprobe")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr=stderr)
    monkeypatch.setattr(subprocess, "run", no_ffprobe)
    compress = argparse.Namespace(source=sample_wav_cli, dest="out.wav", max_silence=1.0, threshold=-40, bitrate=192)
    assert asyncio.run(cli.cmd_compress_silence(compress)) == 0
