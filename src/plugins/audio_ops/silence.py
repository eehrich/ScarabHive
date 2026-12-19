"""Reading ffmpeg's silencedetect output and planning what compress_silence keeps."""

from __future__ import annotations

import re

#: A number as ffmpeg's silencedetect prints it: also negative (encoder
#: priming, "silence_start: -0.0013") and with an exponent ("1e-05"). The old
#: "[\d.]+" skipped those, and the index pairing of starts and ends shifted
#: every later segment.
SILENCE_NUMBER = r"(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"


def _silence_fields(stderr: str, field: str) -> list[str]:
    return re.findall(rf"silence_{field}: {SILENCE_NUMBER}", stderr)


def open_silence(stderr: str) -> bool:
    """Whether the last silence silencedetect printed runs to the end of the file."""
    return len(_silence_fields(stderr, "start")) > len(_silence_fields(stderr, "end"))


def parse_silences(stderr: str, file_end: float | None) -> list[tuple[float, float, float]]:
    """(start, end, duration) of each silence silencedetect printed. A start
    below 0 (encoder priming, "-0.0013") counts from 0; a silence still open at
    the end of the file ends at *file_end*, and is left out without one."""
    starts, ends = _silence_fields(stderr, "start"), _silence_fields(stderr, "end")
    durations = _silence_fields(stderr, "duration")
    silences = []
    for i, raw in enumerate(starts):
        start = max(0.0, float(raw))
        if i < len(ends):
            end = float(ends[i])
            duration = float(durations[i]) if i < len(durations) else end - start
        elif file_end is None:
            continue
        else:
            end, duration = file_end, file_end - start
        silences.append((start, end, duration))
    return silences


def needs_duration(stderr: str, max_silence: float) -> bool:
    """Whether compressing needs the file's duration: a silence runs to the end,
    or one is longer than *max_silence* (else the file is only copied)."""
    return open_silence(stderr) or any(end - start > max_silence
                                       for start, end, _ in parse_silences(stderr, None))


def keep_segments(silences: list[tuple[float, float, float]], max_silence: float,
                  total: float) -> list[tuple[float, float]]:
    """The (start, end) stretches to keep when each of *silences* (the ones
    longer than *max_silence*) shrinks to *max_silence*: half stays on either side."""
    keep, segments, pos = max_silence / 2.0, [], 0.0
    for start, end, _ in silences:
        if start + keep > pos:
            segments.append((pos, start + keep))
        pos = end - keep
    if pos < total:
        segments.append((pos, total))
    return segments


def concat_filter(segments: list[tuple[float, float]]) -> str | None:
    """The filtergraph that cuts *segments* out of input 0 and joins them as
    [out]; None when no segment has a length."""
    parts = [f"[0:a]atrim=start={start:.3f}:end={end:.3f},asetpts=PTS-STARTPTS[s{i}]"
             for i, (start, end) in enumerate((s, e) for s, e in segments if e > s)]
    if not parts:
        return None
    labels = "".join(f"[s{i}]" for i in range(len(parts)))
    return ";".join(parts) + f";{labels}concat=n={len(parts)}:v=0:a=1[out]"
