"""Mix factors and volume envelopes: validation, interpolation, applying them to samples."""

from __future__ import annotations

import builtins
import logging
import math
from typing import TYPE_CHECKING, Any

from .errors import AudioOpsError

if TYPE_CHECKING:
    import numpy as np

logger = logging.getLogger(__name__)


def int32_to_int24_bytes(samples: "np.ndarray") -> bytes:
    """Pack an int32 sample array into 3-byte little-endian PCM.

    pydub supports sample_width=3 (24-bit PCM), but numpy has no native
    int24 dtype. We drop the high byte of each little-endian int32 sample
    to produce the packed 24-bit representation pydub round-trips.
    """
    import numpy as np
    if samples.dtype != np.int32:
        samples = samples.astype(np.int32)
    raw = samples.tobytes()
    # Build a uint8 view and strip every 4th byte (the high byte).
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 4)
    return arr[:, :3].tobytes()


def validate_mix_envelope(envelope: Any) -> builtins.list[dict[str, float]]:
    """Validate and normalize envelope parameter.
    
    Args:
        envelope: List of {time, factor} points
        
    Returns:
        Validated and sorted envelope list
        
    Raises:
        AudioOpsError: If envelope is invalid
    """
    if not isinstance(envelope, builtins.list):
        raise AudioOpsError(
            "envelope must be a list of {time, factor} points",
            error_type="ValidationError",
            details={"envelope_type": type(envelope).__name__}
        )
    
    if len(envelope) < 2:
        raise AudioOpsError(
            "envelope must have at least 2 points",
            error_type="ValidationError",
            details={"point_count": len(envelope)}
        )
    
    validated = []
    for i, point in enumerate(envelope):
        if not isinstance(point, dict):
            raise AudioOpsError(
                f"envelope point {i} must be an object with 'time' and 'factor'",
                error_type="ValidationError",
                details={"point_index": i, "point_type": type(point).__name__}
            )
        
        if "time" not in point:
            raise AudioOpsError(
                f"envelope point {i} missing 'time' property",
                error_type="ValidationError",
                details={"point_index": i, "point": point}
            )
        
        if "factor" not in point:
            raise AudioOpsError(
                f"envelope point {i} missing 'factor' property",
                error_type="ValidationError",
                details={"point_index": i, "point": point}
            )
        
        try:
            time_val = float(point["time"])
            factor_val = float(point["factor"])
        except (ValueError, TypeError) as e:
            raise AudioOpsError(
                f"envelope point {i}: time and factor must be numbers",
                error_type="ValidationError",
                details={"point_index": i, "point": point, "error": str(e)}
            )
        
        if time_val < 0:
            raise AudioOpsError(
                f"envelope point {i}: time cannot be negative ({time_val})",
                error_type="ValidationError",
                details={"point_index": i, "time": time_val}
            )
        
        if not 0.0 <= factor_val <= 1.0:
            raise AudioOpsError(
                f"envelope point {i}: factor must be 0.0-1.0, got {factor_val}",
                error_type="ValidationError",
                details={"point_index": i, "factor": factor_val}
            )
        
        validated.append({"time": time_val, "factor": factor_val})
    
    # Sort by time
    validated.sort(key=lambda p: p["time"])
    
    return validated


def interpolate_factor(envelope: builtins.list[dict[str, float]], time_sec: float) -> float:
    """Get interpolated mix factor at a given time.
    
    Args:
        envelope: Sorted list of {time, factor} points
        time_sec: Time position in seconds
        
    Returns:
        Interpolated factor value (0.0-1.0)
    """
    # Before first point: use first point's factor
    if time_sec <= envelope[0]["time"]:
        return envelope[0]["factor"]
    
    # After last point: use last point's factor
    if time_sec >= envelope[-1]["time"]:
        return envelope[-1]["factor"]
    
    # Find surrounding points and interpolate
    for i in range(len(envelope) - 1):
        p1 = envelope[i]
        p2 = envelope[i + 1]
        
        if p1["time"] <= time_sec <= p2["time"]:
            # Linear interpolation
            if p2["time"] == p1["time"]:
                return p1["factor"]
            
            t = (time_sec - p1["time"]) / (p2["time"] - p1["time"])
            return p1["factor"] + t * (p2["factor"] - p1["factor"])
    
    # Fallback (shouldn't reach here)
    return envelope[-1]["factor"]


def mix_with_factor(audio1, audio2, mix_factor: float):
    """Mix two audio segments with a static factor.
    
    Args:
        audio1: First AudioSegment
        audio2: Second AudioSegment
        mix_factor: Balance (0.0=file1 only, 1.0=file2 only)
        
    Returns:
        Mixed AudioSegment
    """
    
    vol1 = 1.0 - mix_factor
    vol2 = mix_factor
    
    # Apply volume adjustments (dB)
    # For vol=0, we effectively mute by applying -120dB
    if vol1 > 0:
        db1 = 20 * math.log10(vol1)
        audio1 = audio1 + db1
    else:
        audio1 = audio1 - 120  # Effectively mute
    
    if vol2 > 0:
        db2 = 20 * math.log10(vol2)
        audio2 = audio2 + db2
    else:
        audio2 = audio2 - 120  # Effectively mute
    
    # Overlay (mix) the two audio tracks
    return audio1.overlay(audio2)


def mix_with_envelope(audio1, audio2, envelope: builtins.list[dict[str, float]], total_ms: int):
    """Mix two audio segments with a dynamic envelope.

    Vectorised via numpy: builds a per-sample factor envelope and applies
    `out = a1 * (1-f) + a2 * f` over the whole buffer at once. Avoids the
    O(N) Python loop over 10ms chunks (millions of iterations for
    hours-long audio).

    Args:
        audio1: First AudioSegment
        audio2: Second AudioSegment
        envelope: List of {time, factor} points
        total_ms: Total duration in milliseconds

    Returns:
        Mixed AudioSegment
    """
    import numpy as np

    # Same rate, channels and width for both, as overlay() does: the raw
    # sample arrays are mixed index by index below.
    audio1, audio2 = audio1._sync(audio1, audio2)

    # Both segments are pre-padded to the same length by the caller.
    # Take format metadata from audio1 (audio2 is overlaid onto it).
    sample_rate = audio1.frame_rate
    channels = audio1.channels
    sample_width = audio1.sample_width

    # Pull interleaved PCM into numpy arrays. AudioSegment.get_array_of_samples()
    # already matches sample_width (int8/int16/int32).
    a1 = np.array(audio1.get_array_of_samples(), dtype=np.int32)
    a2 = np.array(audio2.get_array_of_samples(), dtype=np.int32)

    # Defensive length align (overlay tolerates mismatch; we just truncate).
    n = min(a1.shape[0], a2.shape[0])
    a1 = a1[:n]
    a2 = a2[:n]

    # Number of frames (samples per channel).
    frame_count = n // channels

    # Build per-frame factor envelope via vectorised linear interpolation
    # over the envelope control points.
    frame_times = np.arange(frame_count, dtype=np.float64) / float(sample_rate)
    env_times = np.array([p["time"] for p in envelope], dtype=np.float64)
    env_factors = np.array([p["factor"] for p in envelope], dtype=np.float64)
    # np.interp clamps to first/last value outside the range - matches
    # interpolate_factor semantics.
    factors = np.interp(frame_times, env_times, env_factors)

    # Expand to per-sample (repeat each frame factor across channels).
    if channels > 1:
        factors = np.repeat(factors, channels)

    vol1 = (1.0 - factors).astype(np.float32)
    vol2 = factors.astype(np.float32)

    # Mix and clip to the sample range for the given width.
    max_val = (1 << (8 * sample_width - 1)) - 1
    min_val = -(1 << (8 * sample_width - 1))

    mixed = a1.astype(np.float32) * vol1 + a2.astype(np.float32) * vol2
    np.clip(mixed, min_val, max_val, out=mixed)

    # Cast back to the segment's PCM byte format. pydub supports 1/2/4
    # natively (np.int8/int16/int32). 24-bit (sample_width=3) has no
    # numpy dtype — we pack int32 samples into 3 bytes manually so
    # 24-bit masters survive the round-trip instead of silently being
    # written as int16-mangled bytes.
    if sample_width == 1:
        out_bytes = mixed.astype(np.int8).tobytes()
    elif sample_width == 2:
        out_bytes = mixed.astype(np.int16).tobytes()
    elif sample_width == 3:
        out_bytes = int32_to_int24_bytes(mixed.astype(np.int32))
    elif sample_width == 4:
        out_bytes = mixed.astype(np.int32).tobytes()
    else:
        # Unknown width — keep prior behaviour but log so we hear about it.
        logger.warning("Unexpected sample_width=%s in mix_with_envelope", sample_width)
        out_bytes = mixed.astype(np.int16).tobytes()

    return audio1._spawn(out_bytes)


def validate_volume_envelope(envelope: Any) -> builtins.list[dict[str, float]]:
    """Validate and normalize volume envelope parameter.
    
    Args:
        envelope: List of {time, gain_db} points
        
    Returns:
        Validated and sorted envelope list
        
    Raises:
        AudioOpsError: If envelope is invalid
    """
    if not isinstance(envelope, builtins.list):
        raise AudioOpsError(
            "envelope must be a list of {time, gain_db} points",
            error_type="ValidationError",
            details={"envelope_type": type(envelope).__name__}
        )
    
    if len(envelope) < 2:
        raise AudioOpsError(
            "envelope must have at least 2 points",
            error_type="ValidationError",
            details={"point_count": len(envelope)}
        )
    
    validated = []
    for i, point in enumerate(envelope):
        if not isinstance(point, dict):
            raise AudioOpsError(
                f"envelope point {i} must be an object with 'time' and 'gain_db'",
                error_type="ValidationError",
                details={"point_index": i, "point_type": type(point).__name__}
            )
        
        if "time" not in point:
            raise AudioOpsError(
                f"envelope point {i} missing 'time' property",
                error_type="ValidationError",
                details={"point_index": i, "point": point}
            )
        
        if "gain_db" not in point:
            raise AudioOpsError(
                f"envelope point {i} missing 'gain_db' property",
                error_type="ValidationError",
                details={"point_index": i, "point": point}
            )
        
        try:
            time_val = float(point["time"])
            gain_val = float(point["gain_db"])
        except (ValueError, TypeError) as e:
            raise AudioOpsError(
                f"envelope point {i}: time and gain_db must be numbers",
                error_type="ValidationError",
                details={"point_index": i, "point": point, "error": str(e)}
            )
        
        if time_val < 0:
            raise AudioOpsError(
                f"envelope point {i}: time cannot be negative ({time_val})",
                error_type="ValidationError",
                details={"point_index": i, "time": time_val}
            )
        
        # Reasonable gain range
        if not -60.0 <= gain_val <= 24.0:
            raise AudioOpsError(
                f"envelope point {i}: gain_db should be -60 to +24, got {gain_val}",
                error_type="ValidationError",
                details={"point_index": i, "gain_db": gain_val}
            )
        
        validated.append({"time": time_val, "gain_db": gain_val})
    
    # Sort by time
    validated.sort(key=lambda p: p["time"])
    
    return validated


def interpolate_gain(envelope: builtins.list[dict[str, float]], time_sec: float) -> float:
    """Get interpolated gain at a given time.
    
    Args:
        envelope: Sorted list of {time, gain_db} points
        time_sec: Time position in seconds
        
    Returns:
        Interpolated gain value in dB
    """
    # Before first point: use first point's gain
    if time_sec <= envelope[0]["time"]:
        return envelope[0]["gain_db"]
    
    # After last point: use last point's gain
    if time_sec >= envelope[-1]["time"]:
        return envelope[-1]["gain_db"]
    
    # Find surrounding points and interpolate
    for i in range(len(envelope) - 1):
        p1 = envelope[i]
        p2 = envelope[i + 1]
        
        if p1["time"] <= time_sec <= p2["time"]:
            # Linear interpolation
            if p2["time"] == p1["time"]:
                return p1["gain_db"]
            
            t = (time_sec - p1["time"]) / (p2["time"] - p1["time"])
            return p1["gain_db"] + t * (p2["gain_db"] - p1["gain_db"])
    
    # Fallback
    return envelope[-1]["gain_db"]


def apply_volume_envelope(audio, envelope: builtins.list[dict[str, float]]):
    """Apply dynamic volume envelope to audio.

    Vectorised via numpy: builds a per-sample gain envelope (converted from
    dB to linear factor) and applies it in one multiplication. Avoids the
    O(N) Python loop over 10ms chunks (millions of iterations for
    hours-long audio).

    Args:
        audio: AudioSegment
        envelope: List of {time, gain_db} points

    Returns:
        Processed AudioSegment
    """
    import numpy as np

    sample_rate = audio.frame_rate
    channels = audio.channels
    sample_width = audio.sample_width

    samples = np.array(audio.get_array_of_samples(), dtype=np.int32)
    n = samples.shape[0]
    frame_count = n // channels

    # Build per-frame gain (dB) via vectorised interpolation, then convert
    # to linear amplitude factor. np.interp clamps outside the range - same
    # behaviour as interpolate_gain.
    frame_times = np.arange(frame_count, dtype=np.float64) / float(sample_rate)
    env_times = np.array([p["time"] for p in envelope], dtype=np.float64)
    env_gains_db = np.array([p["gain_db"] for p in envelope], dtype=np.float64)
    gains_db = np.interp(frame_times, env_times, env_gains_db)
    gains = np.power(10.0, gains_db / 20.0).astype(np.float32)

    if channels > 1:
        gains = np.repeat(gains, channels)

    max_val = (1 << (8 * sample_width - 1)) - 1
    min_val = -(1 << (8 * sample_width - 1))

    processed = samples.astype(np.float32) * gains
    np.clip(processed, min_val, max_val, out=processed)

    # Cast back to the segment's PCM byte format — see mix_with_envelope
    # for the same 24-bit handling.
    if sample_width == 1:
        out_bytes = processed.astype(np.int8).tobytes()
    elif sample_width == 2:
        out_bytes = processed.astype(np.int16).tobytes()
    elif sample_width == 3:
        out_bytes = int32_to_int24_bytes(processed.astype(np.int32))
    elif sample_width == 4:
        out_bytes = processed.astype(np.int32).tobytes()
    else:
        logger.warning("Unexpected sample_width=%s in apply_volume_envelope", sample_width)
        out_bytes = processed.astype(np.int16).tobytes()

    return audio._spawn(out_bytes)
