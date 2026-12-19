"""Tools that list the stored audio files and load one for the model: list, load."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from agent_system.utils.multimodal_tool_content import DEFAULT_MAX_AUDIO_SIZE_MB

from .base import AudioOpsBase
from .errors import AudioOpsError, _seconds
from .ffmpeg import SUPPORTED_FORMATS, TEMP_PREFIX

logger = logging.getLogger(__name__)


class LibraryTools(AudioOpsBase):
    """Tools that list the stored audio files and load one for the model: list, load."""

    async def list(self, params: dict[str, Any]) -> dict[str, Any]:
        """List audio files in storage directory.
        
        Args:
            params: Tool parameters with optional pattern
            
        Returns:
            Dict with file listing
        """
        status = params.get("_status")
        
        try:
            pattern = params.get("pattern")
            
            # Resolve storage path (with session isolation if configured)
            session_id = params.get("_session_id")
            effective_storage = self._resolve_storage_path(session_id)
            
            if status:
                await status.progress(f"Scanning: {effective_storage}")
            
            files = []
            
            if pattern:
                # Reject path-traversal in the user-supplied glob (Path.glob
                # honours '..' segments and can escape the storage root).
                if ".." in Path(pattern).parts:
                    raise AudioOpsError(
                        f"Invalid pattern: {pattern}. Path traversal not allowed.",
                        error_type="SecurityError",
                        details={"pattern": pattern, "reason": "path_traversal_attempt"}
                    )
                # Use glob pattern
                matching_files = list(effective_storage.glob(pattern))
            else:
                # List all supported audio files
                matching_files = []
                for ext in SUPPORTED_FORMATS:
                    matching_files.extend(effective_storage.glob(f"*{ext}"))
            
            for filepath in sorted(matching_files):
                if filepath.name.startswith(TEMP_PREFIX):
                    continue
                if filepath.is_file() and filepath.suffix.lower() in SUPPORTED_FORMATS:
                    # The path inside the storage folder: a file a pattern found
                    # in a subfolder must be named so the other tools find it.
                    name = filepath.relative_to(effective_storage).as_posix()
                    try:
                        audio = await self._load_audio(filepath)
                        files.append({
                            "name": name,
                            "size_bytes": filepath.stat().st_size,
                            "duration_seconds": round(len(audio) / 1000.0, 2),
                            "format": filepath.suffix[1:].lower()
                        })
                    except Exception as e:
                        # Include file but note it couldn't be read
                        try:
                            size_bytes = filepath.stat().st_size
                        except OSError:
                            continue  # gone meanwhile
                        files.append({
                            "name": name,
                            "size_bytes": size_bytes,
                            "error": f"Cannot read: {str(e)}"
                        })
            
            if status:
                unreadable = sum(1 for f in files if "error" in f)
                await status.end(
                    f"{len(files)} audio file(s)"
                    + (f", {unreadable} unreadable" if unreadable else "")
                    + f" -- {Path(effective_storage).name}")
            
            return {
                "status": "success",
                "storage_path": str(effective_storage),
                "files": files,
                "total_count": len(files)
            }
            
        except AudioOpsError as e:
            if status:
                await status.error(str(e), meta={"error_type": e.error_type, **e.details})
            return {
                "status": "error",
                "error": str(e),
                "error_type": e.error_type,
                "details": e.details,
            }
        except Exception as e:
            logger.error(f"Unexpected error in list: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    async def load(self, params: dict[str, Any]) -> dict[str, Any]:
        """Load audio file for LLM analysis.
        
        Optionally loads only a segment (start_time to end_time).
        Returns multimodal content that the LLM can analyze.
        
        Args:
            params: Tool parameters:
                - file: Audio filename to load
                - start_time: Start position in seconds (optional)
                - end_time: End position in seconds (optional)
            
        Returns:
            Dict with file info and _multimodal_content for LLM
        """
        status = params.get("_status")
        
        try:
            filename = params.get("file")
            start_time = params.get("start_time")
            end_time = params.get("end_time")
            
            if not filename:
                raise AudioOpsError("file is required", "ValidationError")
            
            # Validate path and load audio (with session isolation if configured)
            session_id = params.get("_session_id")
            filepath = self._validate_path(filename, session_id)
            if not filepath.exists():
                raise AudioOpsError(
                    f"File not found: {filename}",
                    error_type="FileNotFoundError",
                    details={"file": filename}
                )
            
            if status:
                await status.progress(f"Loading: {filename}")
            
            audio = await self._load_audio(filepath)
            duration_sec = len(audio) / 1000.0
            
            # Handle segment extraction if start/end provided
            segment_info = None
            output_path = filepath  # Default: use original file
            
            if start_time is not None or end_time is not None:
                # Validate time range
                actual_start = _seconds(start_time, "start_time") if start_time is not None else 0.0
                actual_end = _seconds(end_time, "end_time") if end_time is not None else duration_sec
                
                if actual_start < 0:
                    raise AudioOpsError(
                        "start_time cannot be negative",
                        error_type="ValidationError",
                        details={"start_time": actual_start}
                    )
                if actual_start > duration_sec:
                    raise AudioOpsError(
                        f"start_time ({actual_start}s) exceeds duration ({duration_sec:.2f}s)",
                        error_type="TimeRangeError",
                        details={"start_time": actual_start, "duration": duration_sec}
                    )
                if actual_end <= actual_start:
                    raise AudioOpsError(
                        "end_time must be greater than start_time",
                        error_type="ValidationError",
                        details={"start_time": actual_start, "end_time": actual_end}
                    )
                
                # Clamp end to duration
                actual_end = min(actual_end, duration_sec)
                
                if status:
                    await status.progress(f"Extracting segment: {actual_start}s to {actual_end}s")
                
                # Extract segment
                start_ms = int(actual_start * 1000)
                end_ms = int(actual_end * 1000)
                segment = audio[start_ms:end_ms]
                segment_duration = len(segment) / 1000.0
                
                # Save segment to temp file for multimodal content (in session-isolated dir).
                # Use NamedTemporaryFile(delete=False) so concurrent load() calls
                # for the same (file, start, end) tuple don't race on the same path
                # (one could be unlinked downstream while another is mid-use).
                # The file must outlive this call - the caller consumes
                # _multimodal_content asynchronously - so we keep delete=False
                # and do not unlink here.
                import tempfile
                effective_storage = self._resolve_storage_path(session_id)
                effective_storage.mkdir(parents=True, exist_ok=True)
                tmp = tempfile.NamedTemporaryFile(
                    # TEMP_PREFIX: hidden from list(), which showed every
                    # segment as a user file. Not deleted: each LLM request
                    # encodes the attachment from this path again, for as long
                    # as the session's history names it.
                    prefix=f"{TEMP_PREFIX}segment_{filepath.stem}_{start_ms}_{end_ms}_",
                    suffix=".wav",
                    dir=str(effective_storage),
                    delete=False,
                )
                tmp.close()
                segment_path = Path(tmp.name)
                (await asyncio.to_thread(self._pydub, segment.export, str(segment_path), format="wav")).close()  # pydub returns the open file
                output_path = segment_path
                
                segment_info = {
                    "start_time": actual_start,
                    "end_time": actual_end,
                    "segment_duration_seconds": round(segment_duration, 2)
                }
            
            # The attachment is encoded per request by multimodal_tool_content,
            # which silently drops audio above its limit: refuse it here instead
            # of answering success for a file the model never hears.
            size_mb = output_path.stat().st_size / (1024 * 1024)
            if size_mb > DEFAULT_MAX_AUDIO_SIZE_MB:
                if segment_info:
                    output_path.unlink(missing_ok=True)
                raise AudioOpsError(
                    f"Audio is too large for the context: {size_mb:.1f} MB "
                    f"(limit {DEFAULT_MAX_AUDIO_SIZE_MB:g} MB). Load a shorter segment.",
                    error_type="FileTooLarge",
                    details={"file": filename, "size_mb": round(size_mb, 1)}
                )

            # Build multimodal content for LLM
            mime_type = self._get_mime_type(output_path)
            
            multimodal_content = [{
                "type": "audio",
                "path": str(output_path),
                "mime_type": mime_type,
                "description": f"Audio file: {filename}" + (
                    f" (segment {segment_info['start_time']}s-{segment_info['end_time']}s)"
                    if segment_info else ""
                )
            }]
            
            if status:
                detail = (
                    f"{segment_info['segment_duration_seconds']}s segment "
                    f"{segment_info['start_time']}s-{segment_info['end_time']}s "
                    f"of {duration_sec:.1f}s" if segment_info else f"{duration_sec:.1f}s")
                await status.end(f"Loaded {detail}, {mime_type} -- {str(filename)[:60]}")
            
            result: dict[str, Any] = {
                "status": "success",
                "file": filename,
                "duration_seconds": round(duration_sec, 2),
                "format": filepath.suffix[1:].lower(),
                "mime_type": mime_type,
                "_multimodal_content": multimodal_content
            }
            
            if segment_info:
                result["segment"] = segment_info
            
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
            logger.error(f"Unexpected error in load: {e}", exc_info=True)
            if status:
                await status.error(f"Unexpected error: {e}")
            return {
                "status": "error",
                "error": str(e),
                "error_type": type(e).__name__
            }

    def _get_mime_type(self, filepath: Path) -> str:
        """Get MIME type for audio file."""
        ext = filepath.suffix.lower()
        mime_map = {
            ".wav": "audio/wav",
            ".mp3": "audio/mpeg",
            ".flac": "audio/flac",
            ".ogg": "audio/ogg",
            ".m4a": "audio/mp4",
            ".aac": "audio/aac",
        }
        return mime_map.get(ext, "audio/unknown")
