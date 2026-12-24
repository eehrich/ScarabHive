"""ffmpeg and pydub: bounded processes, safe writes, the duration probe."""

from __future__ import annotations

import builtins
import contextvars
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

from agent_system.utils.proctree import end_tree, popen

from .errors import AudioOpsError

# Supported audio formats
SUPPORTED_FORMATS = {".flac", ".mp3", ".wav"}
# Temp files export_audio writes next to a destination; list skips them.
TEMP_PREFIX = ".audio_ops_"



# pydub starts ffmpeg itself (decoding MP3/FLAC, encoding) and waits without a
# limit. Its Popen is swapped for one whose communicate() takes the timeout of
# the calling context: only this plugin's worker threads set one, so every
# other pydub user in the process keeps pydub's own behaviour.
_PYDUB_TIMEOUT: contextvars.ContextVar[float | None] = contextvars.ContextVar("audio_ops_pydub_timeout", default=None)


def _timed_popen(*args: Any, **kwargs: Any) -> Any:
    # subprocess.Popen is looked up per call and wrapped, not subclassed:
    # whoever replaced it (a test harness) still gets the timeout applied.
    limit = _PYDUB_TIMEOUT.get()
    process = subprocess.Popen(*args, **kwargs) if limit is None else popen(*args, **kwargs)
    if limit is not None:
        communicate = process.communicate

        def bounded(input: Any = None, timeout: float | None = None) -> Any:
            try:
                return communicate(input, timeout if timeout is not None else limit)
            except subprocess.TimeoutExpired:
                end_tree(process)
                communicate()
                raise

        process.communicate = bounded
    return process


class _PydubSubprocess:
    """Stands in for the subprocess module inside pydub.audio_segment."""
    Popen = staticmethod(_timed_popen)

    def __getattr__(self, name: str) -> Any:
        return getattr(subprocess, name)


def _bound_pydub() -> None:
    import pydub.audio_segment
    import pydub.utils
    pydub.audio_segment.subprocess = _PydubSubprocess()  # type: ignore[assignment]
    pydub.utils.Popen = _timed_popen  # type: ignore[assignment]


def _codec_args(fmt: str, mp3_bitrate: int = 192) -> builtins.list[str]:
    """ffmpeg output arguments per destination format."""
    return {
        "flac": ["-c:a", "flac"],
        "mp3": ["-c:a", "libmp3lame", "-b:a", f"{mp3_bitrate}k"],
        "wav": [],  # ffmpeg writes PCM for .wav
    }[fmt]


def _replace(source: Path, dest: Path) -> None:
    """os.replace, retried briefly on Windows, where a destination another
    process holds open for a moment (a reader, a virus scanner) refuses."""
    for attempt in range(5):
        try:
            os.replace(source, dest)
            return
        except PermissionError:
            if os.name != "nt" or attempt == 4:
                raise
            time.sleep(0.1)


def export_audio(audio: Any, dest_path: Path, fmt: str, run: Any) -> None:
    """Write ``audio`` to dest_path; ``run(cmd)`` runs ffmpeg (CompletedProcess).

    pydub's own MP3/FLAC export truncates the destination first and leaves
    its temp files behind when ffmpeg is stopped -- with dest == source that
    destroyed the source. So pydub only writes WAV (no ffmpeg) to a temp file
    next to dest, ffmpeg encodes into a second one, and dest is replaced only
    by a finished file. Used by the server and by the audio-ops CLI.
    """
    import tempfile
    fmt = fmt.lower()
    made = []
    try:
        for suffix in (".wav", f".{fmt}"):
            fd, name = tempfile.mkstemp(prefix=TEMP_PREFIX, suffix=suffix, dir=dest_path.parent)
            os.close(fd)
            made.append(Path(name))
        tmp_wav, tmp_dest = made
        audio.export(str(tmp_wav), format="wav").close()  # pydub returns the open file
        if fmt == "wav":
            tmp_dest = tmp_wav
        else:
            encoded = run(["ffmpeg", "-y", "-i", str(tmp_wav), *_codec_args(fmt), str(tmp_dest)])
            if encoded.returncode != 0:
                raise AudioOpsError(f"ffmpeg failed: {encoded.stderr[-500:]}", error_type="ProcessingError")
        _replace(tmp_dest, dest_path)
    finally:
        for name in made:
            name.unlink(missing_ok=True)


def encode_into(dest_path: Path, cmd: builtins.list[str], run: Any) -> subprocess.CompletedProcess:
    """Run the ffmpeg ``cmd`` (output path left out) into a temp file next to
    dest_path; dest is replaced only when ffmpeg succeeded. Writing dest
    directly left a half-written file after a timeout or a failure."""
    import tempfile
    fd, name = tempfile.mkstemp(prefix=TEMP_PREFIX, suffix=dest_path.suffix, dir=dest_path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        done = run([*cmd, str(tmp)])
        if done.returncode == 0:
            _replace(tmp, dest_path)
        return done
    finally:
        tmp.unlink(missing_ok=True)



def probe_duration(path: Path, run) -> float | None:
    """The file's duration from ffprobe, None when it cannot say."""
    result = run(["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", str(path)])
    if result.returncode != 0:
        return None
    duration = json.loads(result.stdout).get("format", {}).get("duration")
    return float(duration) if duration is not None else None
