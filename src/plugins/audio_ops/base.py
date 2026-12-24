"""What every audio_ops tool shares: the storage sandbox, the limits, ffmpeg and pydub runs, loading and exporting."""

from __future__ import annotations

import builtins
import logging
import math
import os
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from agent_system.paths import data_path
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.path_sandbox import remote_outside
from agent_system.utils.proctree import in_thread, run_bounded

from .errors import AudioOpsError
from .ffmpeg import _PYDUB_TIMEOUT, SUPPORTED_FORMATS, _bound_pydub, export_audio

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


# Server settings: an invalid value (missing, not a positive number) means the default.
DEFAULTS = {"max_duration_seconds": 3600, "max_input_mb": 200, "ffmpeg_timeout_seconds": 300}


def _setting(server_config: Any, key: str) -> float:
    value = getattr(server_config, key, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
        return DEFAULTS[key]
    return value


class AudioOpsBase(SchemaBasedToolServer):
    """What every audio_ops tool shares: the storage sandbox, the limits, ffmpeg and pydub runs, loading and exporting."""

    def __init__(
        self,
        name: str,
        system_config: "AgentSystemConfig",
        server_config: "ToolServerConfig"
    ) -> None:
        """Initialize audio operations server.
        
        Args:
            name: Plugin instance name
            system_config: System-wide configuration
            server_config: Plugin-specific configuration
        """
        super().__init__(name, system_config, server_config)
        
        # Storage path configuration - supports {session_id} template for session isolation
        self._storage_path_template = str(getattr(server_config, 'storage_path', None) or data_path("audio_ops"))
        # Base storage path (without session_id substitution) for cleanup and fallback
        self._storage_path_base = Path(self._storage_path_template.replace("{session_id}", "").rstrip("/\\"))
        # Don't create directory on init - only when needed for write operations
        # Legacy: self.storage_path for backward compatibility (uses base path)
        self.storage_path = self._storage_path_base
        self.max_duration_seconds = _setting(server_config, "max_duration_seconds")
        self.max_input_mb = _setting(server_config, "max_input_mb")
        self.ffmpeg_timeout_seconds = _setting(server_config, "ffmpeg_timeout_seconds")
        
        logger.info(f"AudioOpsServer initialized: storage_path={self.storage_path}")

    def _resolve_storage_path(self, session_id: str | None = None) -> Path:
        """Resolve storage path, substituting {session_id} if present in template.
        
        This enables session-based isolation of audio files. When multiple agents
        run concurrently, each gets its own subdirectory to avoid file conflicts.
        
        Args:
            session_id: Session ID to substitute into the path template.
                       If None and template contains {session_id}, returns base path.
        
        Returns:
            Resolved Path object with {session_id} substituted if applicable.
            
        Example:
            Template: "data/audio/temp/{session_id}"
            Session ID: "abc123"
            Result: Path("data/audio/temp/abc123")
        """
        if "{session_id}" not in self._storage_path_template:
            # No template - return base path
            return self._storage_path_base
        
        if not session_id:
            # Template exists but no session_id provided - use base path
            logger.debug("storage_path template contains {session_id} but no session_id provided, using base path")
            return self._storage_path_base
        
        # Substitute session_id into template
        resolved_path = Path(self._storage_path_template.replace("{session_id}", session_id))
        # Don't create directory here - will be created when needed for write operations
        return resolved_path

    def _validate_path(self, filename: str, session_id: str | None = None, ensure_parent: bool = False) -> Path:
        """Validate and resolve file path within storage directory.
        
        Args:
            filename: Filename to validate
            session_id: Optional session ID for session-isolated storage paths
            ensure_parent: If True, create parent directories (for write operations)
            
        Returns:
            Resolved Path object
            
        Raises:
            AudioOpsError: If path is invalid or outside storage
        """
        if not filename:
            raise AudioOpsError(
                "Filename cannot be empty",
                error_type="ValidationError",
                details={"reason": "empty_filename"}
            )
        
        # Resolve effective storage path (with session isolation if configured)
        effective_storage = self._resolve_storage_path(session_id)
        
        # Normalize path separators
        filename = filename.replace("\\", "/")
        
        # If filename contains the storage path, strip it to get just the filename
        # This handles cases where ComfyUI returns full paths like "data/audio/temp/file.flac"
        # Check both base storage path and effective storage path
        for storage in [effective_storage, self._storage_path_base]:
            storage_str = str(storage).replace("\\", "/")
            if filename.startswith(storage_str + "/"):
                filename = filename[len(storage_str) + 1:]
                break
            elif filename.startswith(storage_str):
                filename = filename[len(storage_str):]
                if filename.startswith("/"):
                    filename = filename[1:]
                break
        
        # IMPORTANT: If filename starts with the session_id folder, strip it
        # This handles cases where the agent passes "session_id/file.flac" but we already
        # resolved the storage path to include the session_id
        if session_id and filename.startswith(session_id + "/"):
            filename = filename[len(session_id) + 1:]
        elif session_id and filename.startswith(session_id):
            filename = filename[len(session_id):]
            if filename.startswith("/"):
                filename = filename[1:]
        
        # If it's still a path (contains /), extract just the filename for safety
        # This handles edge cases where paths don't match exactly
        if "/" in filename:
            # Check if the path starts with our storage path components
            filename_path = Path(filename)
            storage_parts = effective_storage.parts
            filename_parts = filename_path.parts
            
            # Find where the actual filename starts (after storage path overlap)
            overlap_len = 0
            for i, part in enumerate(filename_parts):
                if i < len(storage_parts) and part == storage_parts[i]:
                    overlap_len = i + 1
                elif i < len(storage_parts):
                    break
            
            # The root alone is no overlap: every absolute path on the storage's drive shares it, and
            # /etc/passwd read as <storage>/etc/passwd instead of being refused.
            if overlap_len > (1 if filename_path.anchor else 0):
                # Strip the overlapping storage path parts
                filename = str(Path(*filename_parts[overlap_len:]))
        
        # Prevent path traversal
        if ".." in Path(filename).parts:
            raise AudioOpsError(
                f"Invalid filename: {filename}. Path traversal not allowed.",
                error_type="SecurityError",
                details={"file": filename, "reason": "path_traversal_attempt"}
            )
        
        candidate = effective_storage / filename
        # A host or device path (\\host\share) is refused on its text alone:
        # resolve() opens it, and Windows signs in to that host with the user's
        # NTLM credentials before containment could refuse it.
        if remote_outside(str(candidate), Path.cwd(), (Path(os.path.abspath(effective_storage)),)):
            raise AudioOpsError(
                f"File must be within storage directory: {filename}",
                error_type="SecurityError",
                details={"file": filename, "storage_path": str(effective_storage)}
            )
        resolved = candidate.resolve()
        
        # Ensure still within storage path
        try:
            resolved.relative_to(effective_storage.resolve())
        except ValueError:
            raise AudioOpsError(
                f"File must be within storage directory: {filename}",
                error_type="SecurityError",
                details={"file": filename, "storage_path": str(effective_storage)}
            )
        
        # Create parent directories if requested (for write operations)
        if ensure_parent:
            resolved.parent.mkdir(parents=True, exist_ok=True)
        
        return resolved

    def _validate_format(self, filepath: Path) -> str:
        """Validate audio format by extension.
        
        Args:
            filepath: Path to check
            
        Returns:
            Format string (e.g., 'wav', 'mp3', 'flac')
            
        Raises:
            AudioOpsError: If format not supported
        """
        ext = filepath.suffix.lower()
        if ext not in SUPPORTED_FORMATS:
            raise AudioOpsError(
                f"Unsupported audio format: {ext}. Supported: {', '.join(SUPPORTED_FORMATS)}",
                error_type="FormatError",
                details={"extension": ext, "supported": list(SUPPORTED_FORMATS)}
            )
        return ext[1:]  # Remove leading dot

    def _check_length(self, seconds: float) -> None:
        """Refuse a result longer than max_duration_seconds, before it is built."""
        if seconds > self.max_duration_seconds:
            raise AudioOpsError(
                f"Result would be {seconds:.0f} s long (limit {self.max_duration_seconds:g} s)",
                error_type="TooLong",
                details={"seconds": round(seconds, 2), "limit": self.max_duration_seconds}
            )

    def _check_input_size(self, filepath: Path) -> None:
        """Refuse an input above max_input_mb, before it is decoded."""
        try:
            size_mb = filepath.stat().st_size / (1024 * 1024)
        except FileNotFoundError:
            raise AudioOpsError(
                f"Audio file not found: {filepath.name}",
                error_type="FileNotFoundError",
                details={"file": filepath.name}
            )
        if size_mb > self.max_input_mb:
            raise AudioOpsError(
                f"Input file is too large: {size_mb:.1f} MB (limit {self.max_input_mb:g} MB): {filepath.name}",
                error_type="FileTooLarge",
                details={"file": filepath.name, "size_mb": round(size_mb, 1)}
            )

    def _timeout_error(self, what: str) -> AudioOpsError:
        return AudioOpsError(
            f"{what} timed out after {self.ffmpeg_timeout_seconds:g} s",
            error_type="Timeout",
            details={"timeout_seconds": self.ffmpeg_timeout_seconds}
        )

    def _pydub(self, func: Any, *args: Any, **kwargs: Any) -> Any:
        """Run a pydub call (worker thread) with ffmpeg bounded by the timeout."""
        token = _PYDUB_TIMEOUT.set(self.ffmpeg_timeout_seconds)
        try:
            return func(*args, **kwargs)
        except subprocess.TimeoutExpired:
            raise self._timeout_error("ffmpeg")
        finally:
            _PYDUB_TIMEOUT.reset(token)

    def _run(self, cmd: builtins.list[str]) -> subprocess.CompletedProcess:
        """ffmpeg/ffprobe (worker thread), ended at the timeout and held to the memory limit."""
        try:
            return run_bounded(cmd, timeout=self.ffmpeg_timeout_seconds)
        except subprocess.TimeoutExpired:
            raise self._timeout_error(cmd[0])

    def _export(self, audio: Any, dest_path: Path, fmt: str) -> None:
        """Write ``audio`` to dest_path (worker thread), ffmpeg under the timeout."""
        export_audio(audio, dest_path, fmt, self._run)

    async def _load_audio(self, filepath: Path):
        """Load audio file using pydub.

        Async: the whole-file decode (AudioSegment.from_file) is offloaded to a
        worker thread so it never blocks the shared event loop. Callers must
        ``await`` this.

        Args:
            filepath: Path to audio file

        Returns:
            AudioSegment object

        Raises:
            AudioOpsError: If file cannot be loaded
        """
        try:
            from pydub import AudioSegment
        except ImportError:
            raise AudioOpsError(
                "pydub library not installed. Run: pip install pydub",
                error_type="DependencyError",
                details={"missing": "pydub"}
            )
        _bound_pydub()

        fmt = self._validate_format(filepath)
        self._check_input_size(filepath)

        try:
            # Decoding stops after the limit: a small file of long silence
            # must not expand to gigabytes of PCM before any check could run.
            audio = await in_thread(self._pydub, AudioSegment.from_file, str(filepath), format=fmt,
                                    duration=self.max_duration_seconds + 1)
        except AudioOpsError:
            raise
        except FileNotFoundError:
            raise AudioOpsError(
                f"Audio file not found: {filepath.name}",
                error_type="FileNotFoundError",
                details={"file": filepath.name, "storage_path": str(self.storage_path)}
            )
        except Exception as e:
            raise AudioOpsError(
                f"Failed to load audio file: {filepath.name}. {str(e)}",
                error_type="AudioLoadError",
                details={"file": filepath.name, "error": str(e)}
            )
        if len(audio) > self.max_duration_seconds * 1000:
            raise AudioOpsError(
                f"Input is longer than {self.max_duration_seconds:g} s (limit): {filepath.name}",
                error_type="TooLong",
                details={"file": filepath.name, "limit": self.max_duration_seconds}
            )
        return audio
