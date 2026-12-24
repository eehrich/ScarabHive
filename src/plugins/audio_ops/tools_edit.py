"""Tools that cut, join, generate and describe audio files: cut, merge, create, info."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

from agent_system.utils.proctree import in_thread

from .base import AudioOpsBase
from .errors import AudioOpsError, _seconds
from .ffmpeg import _bound_pydub

logger = logging.getLogger(__name__)


class EditTools(AudioOpsBase):
    """Tools that cut, join, generate and describe audio files: cut, merge, create, info."""

    async def cut(self, params: dict[str, Any]) -> dict[str, Any]:
        """Cut audio: extract or remove a segment.
        
        Args:
            params: Tool parameters:
                - source_file: Source audio filename
                - dest_file: Destination filename
                - start_time: Start position in seconds
                - end_time: End position in seconds
                - mode: 'extract' (copy segment) or 'remove' (delete segment, keep rest)
            
        Returns:
            Dict with operation result
        """
        status = params.get("_status")
        
        try:
            source_file = params.get("source_file")
            dest_file = params.get("dest_file")
            start_time = params.get("start_time")
            end_time = params.get("end_time")
            mode = params.get("mode", "extract")
            
            # Validate required parameters
            if not source_file:
                raise AudioOpsError("source_file is required", "ValidationError")
            if not dest_file:
                raise AudioOpsError("dest_file is required", "ValidationError")
            if start_time is None:
                raise AudioOpsError("start_time is required", "ValidationError")
            if end_time is None:
                raise AudioOpsError("end_time is required", "ValidationError")
            
            # Validate mode
            if mode not in ("extract", "remove"):
                raise AudioOpsError(
                    f"Invalid mode: {mode}. Must be 'extract' or 'remove'",
                    error_type="ValidationError",
                    details={"mode": mode, "valid_modes": ["extract", "remove"]}
                )
            
            # Validate time values
            start_time = _seconds(start_time, "start_time")
            end_time = _seconds(end_time, "end_time")
            
            if start_time < 0:
                raise AudioOpsError(
                    f"start_time cannot be negative: {start_time}",
                    error_type="ValidationError",
                    details={"start_time": start_time}
                )
            
            if end_time <= start_time:
                raise AudioOpsError(
                    f"end_time ({end_time}s) must be greater than start_time ({start_time}s)",
                    error_type="ValidationError",
                    details={"start_time": start_time, "end_time": end_time}
                )
            
            # Validate paths (with session isolation if configured)
            session_id = params.get("_session_id")
            source_path = self._validate_path(source_file, session_id)
            dest_path = self._validate_path(dest_file, session_id, ensure_parent=True)
            
            # Validate destination format
            dest_format = self._validate_format(dest_path)
            
            if status:
                await status.progress(f"Loading: {source_file}")
            
            # Load audio
            audio = await self._load_audio(source_path)
            duration_sec = len(audio) / 1000.0
            
            # Validate time range against duration
            if start_time >= duration_sec:
                raise AudioOpsError(
                    f"start_time ({start_time}s) exceeds file duration ({duration_sec:.2f}s)",
                    error_type="TimeRangeError",
                    details={"start_time": start_time, "duration": duration_sec}
                )
            
            if end_time > duration_sec:
                raise AudioOpsError(
                    f"end_time ({end_time}s) exceeds file duration ({duration_sec:.2f}s)",
                    error_type="TimeRangeError",
                    details={"end_time": end_time, "duration": duration_sec}
                )
            
            # Cut segment (pydub uses milliseconds)
            start_ms = int(start_time * 1000)
            end_ms = int(end_time * 1000)
            
            if mode == "extract":
                # Extract: copy the segment between start and end
                if status:
                    await status.progress(f"Extracting: {start_time}s to {end_time}s")
                result_audio = audio[start_ms:end_ms]
                operation_desc = f"Extracted {start_time}s-{end_time}s"
            else:
                # Remove: keep everything except the segment
                if status:
                    await status.progress(f"Removing: {start_time}s to {end_time}s")
                before = audio[:start_ms]
                after = audio[end_ms:]
                result_audio = before + after
                operation_desc = f"Removed {start_time}s-{end_time}s"
            
            # Export
            await in_thread(self._export, result_audio, dest_path, dest_format)
            
            result_duration = len(result_audio) / 1000.0
            
            if status:
                await status.end(f"Created {dest_file} ({result_duration:.2f}s) - {operation_desc}", meta={
                    "source": source_file,
                    "destination": dest_file,
                    "duration": result_duration,
                    "mode": mode
                })
            
            return {
                "status": "success",
                "mode": mode,
                "source": source_file,
                "destination": dest_file,
                "start_time": start_time,
                "end_time": end_time,
                "source_duration_seconds": round(duration_sec, 2),
                "result_duration_seconds": round(result_duration, 2),
                "format": dest_format,
                "operation": operation_desc
            }
            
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
            logger.error(f"Unexpected error in cut: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def merge(self, params: dict[str, Any]) -> dict[str, Any]:
        """Merge multiple audio files into one.
        
        Args:
            params: Tool parameters:
                - source_files: List of audio filenames to merge (in order)
                - dest_file: Output filename
                - crossfade_ms: Crossfade duration in milliseconds (default: 0)
            
        Returns:
            Dict with operation result
        """
        status = params.get("_status")
        
        try:
            source_files = params.get("source_files")
            dest_file = params.get("dest_file")
            crossfade_ms = params.get("crossfade_ms", 0)
            
            # Validate required parameters
            if not source_files:
                raise AudioOpsError("source_files is required", "ValidationError")
            if not isinstance(source_files, list):
                raise AudioOpsError("source_files must be a list", "ValidationError")
            if len(source_files) < 2:
                raise AudioOpsError("source_files must contain at least 2 files", "ValidationError")
            if not dest_file:
                raise AudioOpsError("dest_file is required", "ValidationError")
            
            # Validate crossfade
            try:
                crossfade_ms = int(crossfade_ms)
                if crossfade_ms < 0:
                    raise ValueError("negative")
            except (ValueError, TypeError):
                raise AudioOpsError(
                    "crossfade_ms must be a non-negative integer",
                    error_type="ValidationError",
                    details={"crossfade_ms": crossfade_ms}
                )
            
            # Validate destination path and format (with session isolation if configured)
            session_id = params.get("_session_id")
            dest_path = self._validate_path(dest_file, session_id, ensure_parent=True)
            dest_format = self._validate_format(dest_path)
            
            if status:
                await status.progress(f"Loading {len(source_files)} audio files...")
            
            # Load all audio files
            segments = []
            total_source_duration = 0.0
            expected_ms = 0  # the result's length, crossfades as applied below
            for i, filename in enumerate(source_files):
                source_path = self._validate_path(filename, session_id)
                if not source_path.exists():
                    raise AudioOpsError(
                        f"Source file not found: {filename}",
                        error_type="FileNotFoundError",
                        details={"file": filename, "index": i}
                    )
                audio = await self._load_audio(source_path)
                expected_ms += len(audio) - min(crossfade_ms, expected_ms, len(audio))
                self._check_length(expected_ms / 1000.0)
                segments.append(audio)
                total_source_duration += len(audio) / 1000.0
                
                if status:
                    await status.progress(f"Loaded {i+1}/{len(source_files)}: {filename}")
            
            if status:
                await status.progress("Merging audio segments...")
            
            # Merge segments
            if crossfade_ms > 0:
                # Merge with crossfade
                result = segments[0]
                for i, segment in enumerate(segments[1:], 1):
                    # Ensure crossfade doesn't exceed segment length
                    actual_crossfade = min(crossfade_ms, len(result), len(segment))
                    result = result.append(segment, crossfade=actual_crossfade)
                    if status:
                        await status.progress(f"Merged {i+1}/{len(segments)} segments")
            else:
                # Simple concatenation (faster). In a worker thread: pydub's
                # `+` copies the growing result per segment, and on the event
                # loop every session waited for it.
                from pydub import AudioSegment

                def concatenate():
                    return sum(segments, AudioSegment.empty())

                result = await asyncio.to_thread(concatenate)
            
            # Export
            await in_thread(self._export, result, dest_path, dest_format)
            
            result_duration = len(result) / 1000.0
            
            if status:
                await status.end(
                    f"Created {dest_file} ({result_duration:.2f}s) from {len(source_files)} files",
                    meta={
                        "source_files": source_files,
                        "destination": dest_file,
                        "duration": result_duration
                    }
                )
            
            return {
                "status": "success",
                "source_files": source_files,
                "source_count": len(source_files),
                "destination": dest_file,
                "total_source_duration_seconds": round(total_source_duration, 2),
                "result_duration_seconds": round(result_duration, 2),
                "crossfade_ms": crossfade_ms,
                "format": dest_format
            }
            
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
            logger.error(f"Unexpected error in merge: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def create(self, params: dict[str, Any]) -> dict[str, Any]:
        """Create a silent audio file with specified duration.
        
        Args:
            params: Tool parameters:
                - dest_file: Destination filename with extension
                - duration_ms: Duration in milliseconds
                - sample_rate: Sample rate in Hz (default: 44100)
                - channels: Number of channels (1=mono, 2=stereo, default: 2)
            
        Returns:
            Dict with operation result
        """
        status = params.get("_status")
        
        try:
            from pydub import AudioSegment
            _bound_pydub()

            dest_file = params.get("dest_file")
            duration_ms = params.get("duration_ms")
            sample_rate = params.get("sample_rate", 44100)
            channels = params.get("channels", 2)
            
            # Validate required parameters
            if not dest_file:
                raise AudioOpsError("dest_file is required", "ValidationError")
            if duration_ms is None:
                raise AudioOpsError("duration_ms is required", "ValidationError")
            
            # Validate duration
            try:
                duration_ms = int(duration_ms)
            except (ValueError, TypeError):
                raise AudioOpsError(
                    f"duration_ms must be an integer, got: {type(duration_ms).__name__}",
                    error_type="ValidationError",
                    details={"duration_ms": duration_ms}
                )
            
            if duration_ms <= 0:
                raise AudioOpsError(
                    f"duration_ms must be positive, got: {duration_ms}",
                    error_type="ValidationError",
                    details={"duration_ms": duration_ms}
                )
            self._check_length(duration_ms / 1000.0)
            
            # Validate sample_rate
            try:
                sample_rate = int(sample_rate)
            except (ValueError, TypeError):
                raise AudioOpsError(
                    f"sample_rate must be an integer, got: {type(sample_rate).__name__}",
                    error_type="ValidationError",
                    details={"sample_rate": sample_rate}
                )
            
            if sample_rate not in (8000, 16000, 22050, 24000, 44100, 48000, 96000):
                raise AudioOpsError(
                    f"Invalid sample_rate: {sample_rate}. Common values: 8000, 16000, 22050, 24000, 44100, 48000, 96000",
                    error_type="ValidationError",
                    details={"sample_rate": sample_rate}
                )
            
            # Validate channels
            try:
                channels = int(channels)
            except (ValueError, TypeError):
                raise AudioOpsError(
                    f"channels must be an integer, got: {type(channels).__name__}",
                    error_type="ValidationError",
                    details={"channels": channels}
                )
            
            if channels not in (1, 2):
                raise AudioOpsError(
                    f"Invalid channels: {channels}. Must be 1 (mono) or 2 (stereo)",
                    error_type="ValidationError",
                    details={"channels": channels}
                )
            
            # Validate destination path and format (with session isolation if configured)
            session_id = params.get("_session_id")
            dest_path = self._validate_path(dest_file, session_id, ensure_parent=True)
            dest_format = self._validate_format(dest_path)
            
            if status:
                await status.progress(f"Creating {duration_ms}ms silent audio ({channels}ch @ {sample_rate}Hz)")
            
            # Create silent audio
            silent_audio = AudioSegment.silent(
                duration=duration_ms,
                frame_rate=sample_rate
            )
            
            # Set channel count
            if channels == 1:
                silent_audio = silent_audio.set_channels(1)
            else:
                silent_audio = silent_audio.set_channels(2)
            
            # Export
            await in_thread(self._export, silent_audio, dest_path, dest_format)
            
            duration_sec = duration_ms / 1000.0
            
            if status:
                await status.end(
                    f"Created {dest_file} ({duration_sec:.2f}s) - {channels}ch @ {sample_rate}Hz",
                    meta={
                        "file": dest_file,
                        "duration_seconds": duration_sec,
                        "format": dest_format,
                        "channels": channels,
                        "sample_rate": sample_rate
                    }
                )
            
            return {
                "status": "success",
                "destination": dest_file,
                "duration_seconds": round(duration_sec, 2),
                "duration_ms": duration_ms,
                "format": dest_format,
                "channels": channels,
                "sample_rate": sample_rate
            }
            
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
            logger.error(f"Unexpected error in create: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def info(self, params: dict[str, Any]) -> dict[str, Any]:
        """Get audio file metadata.
        
        Args:
            params: Tool parameters with file
            
        Returns:
            Dict with audio metadata
        """
        status = params.get("_status")
        
        try:
            filename = params.get("file")
            
            if not filename:
                raise AudioOpsError("file parameter is required", "ValidationError")
            
            # Validate path (with session isolation if configured)
            session_id = params.get("_session_id")
            filepath = self._validate_path(filename, session_id)
            
            if not filepath.exists():
                raise AudioOpsError(
                    f"File not found: {filename}",
                    error_type="FileNotFoundError",
                    details={"file": filename, "storage_path": str(self.storage_path)}
                )
            
            if status:
                await status.progress(f"Reading: {filename}")
            
            audio = await self._load_audio(filepath)
            
            result = {
                "status": "success",
                "file": filename,
                "duration_seconds": round(len(audio) / 1000.0, 2),
                "format": self._validate_format(filepath),
                "channels": audio.channels,
                "sample_rate": audio.frame_rate,
                "sample_width_bytes": audio.sample_width,
                "size_bytes": filepath.stat().st_size
            }
            
            if status:
                await status.end(f"{filename}: {result['duration_seconds']}s, {result['channels']}ch, {result['sample_rate']}Hz")
            
            return result
            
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
            logger.error(f"Unexpected error in info: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }
