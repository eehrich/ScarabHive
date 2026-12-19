"""Tools that find silences and shorten the long ones: detect_silence, compress_silence."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from .base import AudioOpsBase
from .errors import AudioOpsError
from .ffmpeg import _codec_args, encode_into, probe_duration
from .silence import concat_filter, keep_segments, needs_duration, open_silence, parse_silences

logger = logging.getLogger(__name__)


class SilenceTools(AudioOpsBase):
    """Tools that find silences and shorten the long ones: detect_silence, compress_silence."""

    async def detect_silence(self, params: dict[str, Any]) -> dict[str, Any]:
        """Detect silent segments in audio file.
        
        Uses ffmpeg silencedetect filter to find segments below threshold.
        
        Args:
            params: Tool parameters from LLM
            
        Returns:
            Dict with status and list of silence segments
        """
        
        status = params.get("_status")
        source_file = params.get("source_file")

        # Session ID for path resolution
        session_id = params.get("_session_id")

        try:
            # SECURITY: these values are interpolated into the ffmpeg '-af'
            # filter string. ffmpeg filtergraph syntax uses commas/semicolons
            # to chain filters (e.g. amovie=/etc/passwd reads arbitrary files),
            # so a non-numeric value would inject filters. Coerce to numbers -
            # the MCP arg schema is not enforced at this boundary. Raised inside
            # the try so the handler's except AudioOpsError returns a clean
            # error response.
            try:
                threshold_db = float(params.get("threshold_db", -40))
                min_duration = float(params.get("min_duration", 0.3))
            except (TypeError, ValueError):
                raise AudioOpsError(
                    "threshold_db and min_duration must be numeric",
                    error_type="ValueError"
                )

            if status:
                await status.progress("Detecting silence...")

            # Validate and resolve path
            source_path = self._validate_path(source_file, session_id)

            if not source_path.exists():
                raise AudioOpsError(
                    f"Source file not found: {source_file}",
                    error_type="FileNotFoundError"
                )
            self._check_input_size(source_path)

            # Run ffmpeg silencedetect
            detect_cmd = [
                "ffmpeg", "-i", str(source_path),
                "-af", f"silencedetect=noise={threshold_db}dB:d={min_duration}",
                "-f", "null", "-"
            ]
            
            result = await asyncio.to_thread(self._run, detect_cmd)

            # Check ffmpeg succeeded - otherwise an empty match list would
            # incorrectly report "no silences" for a broken/unreadable file.
            if result.returncode != 0:
                raise AudioOpsError(
                    f"ffmpeg silencedetect failed: {result.stderr[:500]}",
                    error_type="ProcessingError",
                    details={"returncode": result.returncode, "source_file": source_file}
                )

            file_end = (await asyncio.to_thread(probe_duration, source_path, self._run)
                        if open_silence(result.stderr) else None)
            silences = [{"start": start, "end": end, "duration": duration}
                        for start, end, duration in parse_silences(result.stderr, file_end)]
            
            if status:
                await status.end(
                    f"{len(silences)} silence segment(s) -- {Path(source_file).name}")

            return {
                "status": "success",
                "silence_count": len(silences),
                "silences": silences,
                "threshold_db": threshold_db,
                "min_duration": min_duration,
                "source_file": source_file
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
            logger.exception(f"Unexpected error detecting silence in {source_file}")
            if status:
                await status.error(str(e), meta={"error_type": "UnexpectedError"})
            return {
                "status": "error",
                "error": str(e),
                "error_type": "UnexpectedError"
            }

    async def compress_silence(self, params: dict[str, Any]) -> dict[str, Any]:
        """Compress long silences to maximum duration.
        
        Finds silence segments exceeding max_duration and trims them,
        keeping half at start and half at end of each segment.
        
        Args:
            params: Tool parameters from LLM
            
        Returns:
            Dict with status and compression statistics
        """
        
        status = params.get("_status")
        source_file = params.get("source_file")
        dest_file = params.get("dest_file")

        # Session ID for path resolution
        session_id = params.get("_session_id")

        try:
            # SECURITY: threshold_db and mp3_bitrate are interpolated into
            # ffmpeg filter/codec arguments; coerce to numbers to prevent
            # filtergraph injection (see detect_silence). max_silence is only
            # used in numeric comparisons but coerce it too. Raised inside the
            # try so the handler's except AudioOpsError returns a clean error.
            try:
                max_silence = float(params.get("max_silence", 1.0))
                threshold_db = float(params.get("threshold_db", -40))
                mp3_bitrate = int(params.get("mp3_bitrate", 192))
            except (TypeError, ValueError):
                raise AudioOpsError(
                    "max_silence, threshold_db and mp3_bitrate must be numeric",
                    error_type="ValueError"
                )

            if max_silence <= 0:
                raise AudioOpsError(
                    f"max_silence must be positive, got: {max_silence}",
                    error_type="ValidationError",
                    details={"max_silence": max_silence}
                )

            if status:
                await status.progress("Analyzing silence...")

            # Validate and resolve paths
            source_path = self._validate_path(source_file, session_id)
            dest_path = self._validate_path(dest_file, session_id, ensure_parent=True)
            
            if not source_path.exists():
                raise AudioOpsError(
                    f"Source file not found: {source_file}",
                    error_type="FileNotFoundError"
                )
            self._check_input_size(source_path)

            dest_format = self._validate_format(dest_path)
            codec_args = _codec_args(dest_format, mp3_bitrate)
            
            # Step 1: Detect silences with low threshold to find ALL silences
            min_detect_duration = 0.3
            detect_cmd = [
                "ffmpeg", "-i", str(source_path),
                "-af", f"silencedetect=noise={threshold_db}dB:d={min_detect_duration}",
                "-f", "null", "-"
            ]
            
            result = await asyncio.to_thread(self._run, detect_cmd)

            # Check ffmpeg succeeded - otherwise an empty match list would
            # incorrectly report "no silences" for a broken/unreadable file.
            if result.returncode != 0:
                raise AudioOpsError(
                    f"ffmpeg silencedetect failed: {result.stderr[:500]}",
                    error_type="ProcessingError",
                    details={"returncode": result.returncode, "source_file": source_file}
                )

            # The duration only when it is needed: a silence to the end or one to compress.
            total_duration = (await asyncio.to_thread(probe_duration, source_path, self._run)
                              if needs_duration(result.stderr, max_silence) else None)
            silences = parse_silences(result.stderr, total_duration)

            if not silences:
                # No silences found, just copy file
                if status:
                    await status.progress("No silences detected, copying file...")
                copied = await asyncio.to_thread(encode_into, dest_path, [
                    "ffmpeg", "-y", "-i", str(source_path), *codec_args
                ], self._run)
                if copied.returncode != 0:
                    raise AudioOpsError(f"ffmpeg failed: {copied.stderr[-500:]}", error_type="ProcessingError")

                if status:
                    await status.end(
                        f"No silences in {Path(source_file).name}, "
                        f"copied to {Path(dest_file).name}")
                return {
                    "status": "success",
                    "compressed_count": 0,
                    "time_saved": 0.0,
                    "source_file": source_file,
                    "dest_file": dest_file
                }
            
            silences_to_compress = [s for s in silences if s[1] - s[0] > max_silence]
            
            if not silences_to_compress:
                # No silences exceed threshold, copy file
                if status:
                    await status.progress("No silences exceed max duration, copying file...")
                copied = await asyncio.to_thread(encode_into, dest_path, [
                    "ffmpeg", "-y", "-i", str(source_path), *codec_args
                ], self._run)
                if copied.returncode != 0:
                    raise AudioOpsError(f"ffmpeg failed: {copied.stderr[-500:]}", error_type="ProcessingError")

                if status:
                    await status.end(
                        f"No silence over {max_silence}s in {Path(source_file).name}, "
                        f"copied to {Path(dest_file).name}")
                return {
                    "status": "success",
                    "compressed_count": 0,
                    "time_saved": 0.0,
                    "source_file": source_file,
                    "dest_file": dest_file
                }
            
            if status:
                await status.progress(f"Compressing {len(silences_to_compress)} silence segments...")
            
            if total_duration is None:
                # Without it the audio after the last long silence would be cut off.
                raise AudioOpsError("ffprobe could not read the duration", error_type="ProcessingError")
            segments = keep_segments(silences_to_compress, max_silence, total_duration)
            filter_complex = concat_filter(segments)
            if filter_complex is None:
                raise AudioOpsError(
                    "No valid segments to extract",
                    error_type="ProcessingError"
                )
            self._check_length(sum(end - start for start, end in segments if end > start))
            
            # Run ffmpeg
            ffmpeg_cmd = [
                "ffmpeg", "-y", "-i", str(source_path),
                "-filter_complex", filter_complex,
                "-map", "[out]",
            ]
            
            ffmpeg_cmd.extend(codec_args)
            result = await asyncio.to_thread(encode_into, dest_path, ffmpeg_cmd, self._run)
            
            if result.returncode != 0:
                raise AudioOpsError(
                    f"ffmpeg failed: {result.stderr[:500]}",
                    error_type="ProcessingError"
                )
            
            new_duration = await asyncio.to_thread(probe_duration, dest_path, self._run) or 0.0
            
            time_saved = total_duration - new_duration
            
            if status:
                await status.end(
                    f"Compressed {len(silences_to_compress)} silences, saved {time_saved:.1f}s "
                    f"({total_duration:.1f}s -> {new_duration:.1f}s)"
                )

            return {
                "status": "success",
                "compressed_count": len(silences_to_compress),
                "time_saved": time_saved,
                "original_duration": total_duration,
                "new_duration": new_duration,
                "source_file": source_file,
                "dest_file": dest_file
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
            logger.exception(f"Unexpected error compressing silence in {source_file}")
            if status:
                await status.error(str(e), meta={"error_type": "UnexpectedError"})
            return {
                "status": "error",
                "error": str(e),
                "error_type": "UnexpectedError"
            }
