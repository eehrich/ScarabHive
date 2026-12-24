"""Tools that mix two files and change the volume, statically or along an envelope: mix, volume."""

from __future__ import annotations

import asyncio
import builtins
import logging
from typing import Any

from agent_system.utils.params import bool_param
from agent_system.utils.proctree import in_thread

from . import envelope as envelopes
from .base import AudioOpsBase
from .errors import AudioOpsError

logger = logging.getLogger(__name__)


class MixTools(AudioOpsBase):
    """Tools that mix two files and change the volume, statically or along an envelope: mix, volume."""

    async def mix(self, params: dict[str, Any]) -> dict[str, Any]:
        """Mix two audio files together with a configurable factor or envelope.
        
        The mix_factor controls the volume balance (static):
        - 0.0 = 100% file1, 0% file2
        - 0.5 = 50% file1, 50% file2 (equal mix)
        - 1.0 = 0% file1, 100% file2
        
        Alternatively, use envelope for dynamic mixing over time:
        - List of {"time": <seconds>, "factor": <0.0-1.0>} points
        - Linear interpolation between points
        - First point should be at time=0, values before are clamped
        - Values after last point use the last point's factor
        
        If files have different durations, the shorter file is padded with silence.
        
        Args:
            params: Tool parameters:
                - file1: First audio filename
                - file2: Second audio filename
                - dest_file: Output filename
                - mix_factor: Static balance between files (0.0-1.0, default: 0.5)
                - envelope: List of {time, factor} points for dynamic mixing
            
        Returns:
            Dict with operation result
        """
        status = params.get("_status")
        
        try:
            file1 = params.get("file1")
            file2 = params.get("file2")
            dest_file = params.get("dest_file")
            mix_factor = params.get("mix_factor")
            envelope = params.get("envelope")
            
            # Validate required parameters
            if not file1:
                raise AudioOpsError("file1 is required", "ValidationError")
            if not file2:
                raise AudioOpsError("file2 is required", "ValidationError")
            if not dest_file:
                raise AudioOpsError("dest_file is required", "ValidationError")
            
            # Validate mix_factor OR envelope (not both)
            use_envelope = envelope is not None
            
            if use_envelope and mix_factor is not None:
                raise AudioOpsError(
                    "Cannot specify both mix_factor and envelope. Use one or the other.",
                    error_type="ValidationError",
                    details={"mix_factor": mix_factor, "envelope": "provided"}
                )
            
            # Type-checked variables for later use
            validated_envelope: builtins.list[dict[str, float]] | None = None
            validated_factor: float = 0.5
            
            if use_envelope:
                # Validate envelope
                validated_envelope = envelopes.validate_mix_envelope(envelope)
            else:
                # Use static mix_factor (default 0.5)
                if mix_factor is None:
                    validated_factor = 0.5
                else:
                    try:
                        validated_factor = float(mix_factor)
                    except (ValueError, TypeError):
                        raise AudioOpsError(
                            "mix_factor must be a number",
                            error_type="ValidationError",
                            details={"mix_factor": mix_factor}
                        )
                
                if not 0.0 <= validated_factor <= 1.0:
                    raise AudioOpsError(
                        f"mix_factor must be between 0.0 and 1.0, got {validated_factor}",
                        error_type="ValidationError",
                        details={"mix_factor": validated_factor}
                    )
            
            # Validate paths (with session isolation if configured)
            session_id = params.get("_session_id")
            file1_path = self._validate_path(file1, session_id)
            file2_path = self._validate_path(file2, session_id)
            dest_path = self._validate_path(dest_file, session_id, ensure_parent=True)
            
            if not file1_path.exists():
                raise AudioOpsError(
                    f"File not found: {file1}",
                    error_type="FileNotFoundError",
                    details={"file": file1}
                )
            if not file2_path.exists():
                raise AudioOpsError(
                    f"File not found: {file2}",
                    error_type="FileNotFoundError",
                    details={"file": file2}
                )
            
            # Validate destination format
            dest_format = self._validate_format(dest_path)
            
            if status:
                await status.progress(f"Loading audio files: {file1}, {file2}")
            
            # Load both audio files
            audio1 = await self._load_audio(file1_path)
            audio2 = await self._load_audio(file2_path)
            
            duration1_sec = len(audio1) / 1000.0
            duration2_sec = len(audio2) / 1000.0
            
            # Normalize lengths by padding the shorter one with silence
            from pydub import AudioSegment
            if len(audio1) < len(audio2):
                padding = AudioSegment.silent(
                    duration=len(audio2) - len(audio1),
                    frame_rate=audio1.frame_rate
                )
                audio1 = audio1 + padding
            elif len(audio2) < len(audio1):
                padding = AudioSegment.silent(
                    duration=len(audio1) - len(audio2),
                    frame_rate=audio2.frame_rate
                )
                audio2 = audio2 + padding
            
            total_duration_ms = len(audio1)
            
            if use_envelope and validated_envelope is not None:
                if status:
                    await status.progress(f"Mixing with {len(validated_envelope)}-point envelope")
                # The mix is CPU work on the whole PCM: off the event loop
                mixed_result = await asyncio.to_thread(
                    envelopes.mix_with_envelope, audio1, audio2, validated_envelope, total_duration_ms)
            else:
                if status:
                    await status.progress(f"Mixing with factor {validated_factor}")
                mixed_result = await asyncio.to_thread(
                    envelopes.mix_with_factor, audio1, audio2, validated_factor)
            
            # Export
            await in_thread(self._export, mixed_result, dest_path, dest_format)
            
            result_duration = len(mixed_result) / 1000.0
            
            # Build response
            response: dict[str, Any] = {
                "status": "success",
                "file1": file1,
                "file2": file2,
                "destination": dest_file,
                "file1_duration_seconds": round(duration1_sec, 2),
                "file2_duration_seconds": round(duration2_sec, 2),
                "result_duration_seconds": round(result_duration, 2),
                "format": dest_format
            }
            
            if use_envelope and validated_envelope is not None:
                response["envelope"] = validated_envelope
                response["envelope_points"] = len(validated_envelope)
            else:
                response["mix_factor"] = validated_factor
            
            if status:
                mode_desc = f"{len(validated_envelope)}-point envelope" if (use_envelope and validated_envelope) else f"factor {validated_factor}"
                await status.end(
                    f"Created {dest_file} ({result_duration:.2f}s) - mixed with {mode_desc}",
                    meta={
                        "file1": file1,
                        "file2": file2,
                        "destination": dest_file,
                        "duration": result_duration
                    }
                )
            
            return response
            
        except AudioOpsError as e:
            if status:
                await status.error(str(e), meta={"error_type": e.error_type, **e.details})
            return {
                "status": "error",
                "error": str(e),
                "error_type": e.error_type,
                "details": e.details
            }
        except Exception as e:
            logger.error(f"Unexpected error in mix: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def volume(self, params: dict[str, Any]) -> dict[str, Any]:
        """Adjust volume of an audio file with static gain or dynamic envelope.
        
        Option 1 - Static gain_db:
        - Positive values increase volume (e.g., +6 dB doubles perceived loudness)
        - Negative values decrease volume (e.g., -6 dB halves perceived loudness)
        - 0 = no change
        
        Option 2 - Dynamic envelope:
        - List of {"time": <seconds>, "gain_db": <decibels>} points
        - Linear interpolation between points
        - First point should be at time=0
        
        Args:
            params: Tool parameters:
                - source_file: Input audio filename
                - dest_file: Output filename
                - gain_db: Static volume adjustment in decibels
                - envelope: List of {time, gain_db} points for dynamic volume
                - normalize: If true, normalize to 0 dB peak after processing
            
        Returns:
            Dict with operation result
        """
        status = params.get("_status")
        
        try:
            source_file = params.get("source_file")
            dest_file = params.get("dest_file")
            gain_db = params.get("gain_db")
            envelope = params.get("envelope")
            try:
                normalize = bool_param(params, "normalize")  # "false" as text is a true value in Python
            except ValueError as e:
                raise AudioOpsError(str(e), error_type="ValidationError")

            # Validate required parameters
            if not source_file:
                raise AudioOpsError("source_file is required", "ValidationError")
            if not dest_file:
                raise AudioOpsError("dest_file is required", "ValidationError")
            
            # Validate gain_db OR envelope (not both)
            use_envelope = envelope is not None
            use_gain = gain_db is not None
            
            if use_envelope and use_gain:
                raise AudioOpsError(
                    "Cannot specify both gain_db and envelope. Use one or the other.",
                    error_type="ValidationError",
                    details={"gain_db": gain_db, "envelope": "provided"}
                )
            
            # Allow normalize without gain_db or envelope
            if not use_envelope and not use_gain and not normalize:
                raise AudioOpsError(
                    "Either gain_db, envelope, or normalize must be provided",
                    error_type="ValidationError"
                )
            
            # Type-checked variables
            validated_envelope: builtins.list[dict[str, float]] | None = None
            validated_gain: float = 0.0
            
            if use_envelope:
                validated_envelope = envelopes.validate_volume_envelope(envelope)
            elif use_gain:
                # Use static gain_db
                try:
                    validated_gain = float(gain_db)
                except (ValueError, TypeError):
                    raise AudioOpsError(
                        "gain_db must be a number",
                        error_type="ValidationError",
                        details={"gain_db": gain_db}
                    )
                
                # Reasonable range check (-60 dB to +24 dB)
                if not -60.0 <= validated_gain <= 24.0:
                    raise AudioOpsError(
                        f"gain_db should be between -60 and +24 dB, got {validated_gain}",
                        error_type="ValidationError",
                        details={"gain_db": validated_gain}
                    )
            # else: Only normalize, no gain adjustment (validated_gain = 0.0)
            
            # Validate paths (with session isolation if configured)
            session_id = params.get("_session_id")
            source_path = self._validate_path(source_file, session_id)
            dest_path = self._validate_path(dest_file, session_id, ensure_parent=True)
            
            if not source_path.exists():
                raise AudioOpsError(
                    f"File not found: {source_file}",
                    error_type="FileNotFoundError",
                    details={"file": source_file}
                )
            
            # Validate destination format
            dest_format = self._validate_format(dest_path)
            
            if status:
                await status.progress(f"Loading: {source_file}")
            
            # Load audio
            audio = await self._load_audio(source_path)

            if use_envelope and validated_envelope is not None:
                if status:
                    await status.progress(f"Applying {len(validated_envelope)}-point volume envelope")
                result = await asyncio.to_thread(envelopes.apply_volume_envelope, audio, validated_envelope)
            elif use_gain:
                if status:
                    await status.progress(f"Applying {validated_gain:+.1f} dB gain")
                result = audio + validated_gain
            else:
                # Only normalize, no gain adjustment
                if status:
                    await status.progress("No gain adjustment, only normalization")
                result = audio
            
            # Optional normalization
            if normalize:
                if status:
                    await status.progress("Normalizing to 0 dB peak")
                # Calculate peak and adjust
                peak_amplitude = result.max_dBFS
                if peak_amplitude < 0:
                    result = result - peak_amplitude  # Boost to 0 dB peak
            
            # Export
            await in_thread(self._export, result, dest_path, dest_format)
            
            result_duration = len(result) / 1000.0
            
            # Build response
            response: dict[str, Any] = {
                "status": "success",
                "source": source_file,
                "destination": dest_file,
                "duration_seconds": round(result_duration, 2),
                "format": dest_format,
                "normalized": normalize
            }
            
            if use_envelope and validated_envelope is not None:
                response["envelope"] = validated_envelope
                response["envelope_points"] = len(validated_envelope)
            elif use_gain:
                response["gain_db"] = validated_gain
            # else: only normalize, no gain details to include
            
            if status:
                if use_envelope and validated_envelope:
                    mode_desc = f"{len(validated_envelope)}-point envelope"
                elif use_gain:
                    mode_desc = f"{validated_gain:+.1f} dB"
                else:
                    mode_desc = "normalization only"
                await status.end(
                    f"Created {dest_file} - volume adjusted by {mode_desc}",
                    meta={
                        "source": source_file,
                        "destination": dest_file,
                        "duration": result_duration
                    }
                )
            
            return response
            
        except AudioOpsError as e:
            if status:
                await status.error(str(e), meta={"error_type": e.error_type, **e.details})
            return {
                "status": "error",
                "error": str(e),
                "error_type": e.error_type,
                "details": e.details
            }
        except Exception as e:
            logger.error(f"Unexpected error in volume: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
