"""Tests for the audio_ops plugin.

Test coverage:
- Path validation (traversal attacks, missing files)
- Format validation (supported vs unsupported)
- Cut operation (time ranges, edge cases)
- Info retrieval
- List operation (patterns, empty dirs)
"""
from __future__ import annotations

import os
import subprocess
import sys
import threading
import warnings
import pytest
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, AsyncMock

if TYPE_CHECKING:
    from plugins.audio_ops.server import AudioOpsServer

# Suppress audioop deprecation warning for pydub (Python 3.12+)
warnings.filterwarnings("ignore", category=DeprecationWarning, module="pydub")

# Check if pydub is available. Only pydub's own absence skips: an installed pydub that does not import (audioop on
# Python 3.13+ without audioop-lts) is a broken installation, and skipped it looked like a missing optional package.
try:
    from pydub import AudioSegment
    HAS_PYDUB = True
except ModuleNotFoundError as missing:
    if missing.name != "pydub":
        raise
    HAS_PYDUB = False
    AudioSegment = None

pytestmark = pytest.mark.skipif(not HAS_PYDUB, reason="pydub not installed")


def _ffmpeg_is(monkeypatch, run):
    """*run* in ffmpeg's place, for the server (run_bounded) and for the CLI (subprocess.run)."""
    from plugins.audio_ops import base
    monkeypatch.setattr(base, "run_bounded", run)
    monkeypatch.setattr(subprocess, "run", run)


@pytest.fixture
def temp_storage(tmp_path: Path) -> Path:
    """Create temporary storage directory."""
    storage = tmp_path / "audio_ops"
    storage.mkdir()
    return storage


@pytest.fixture
def mock_system_config() -> MagicMock:
    """Mock AgentSystemConfig."""
    config = MagicMock()
    config.debug = False
    return config


@pytest.fixture
def mock_server_config(temp_storage: Path) -> MagicMock:
    """Mock ToolServerConfig with storage_path."""
    config = MagicMock()
    config.storage_path = str(temp_storage)
    return config


@pytest.fixture
def mock_status() -> MagicMock:
    """Mock status scope."""
    status = MagicMock()
    status.progress = AsyncMock()
    status.end = AsyncMock()
    status.error = AsyncMock()
    return status


@pytest.fixture
def server(mock_system_config: MagicMock, mock_server_config: MagicMock) -> "AudioOpsServer":
    """Create AudioOpsServer instance."""
    from plugins.audio_ops.server import AudioOpsServer
    return AudioOpsServer("audio_ops", mock_system_config, mock_server_config)


@pytest.fixture
def sample_wav(temp_storage: Path) -> Path:
    """Create a sample WAV file for testing."""
    if not HAS_PYDUB:
        pytest.skip("pydub not available")
    
    # Create 5 second silent audio
    audio = AudioSegment.silent(duration=5000, frame_rate=44100)
    filepath = temp_storage / "test.wav"
    audio.export(str(filepath), format="wav")
    return filepath


@pytest.fixture
def sample_mp3(temp_storage: Path) -> Path:
    """Create a sample MP3 file for testing."""
    if not HAS_PYDUB:
        pytest.skip("pydub not available")
    
    # Create 10 second silent audio
    audio = AudioSegment.silent(duration=10000, frame_rate=44100)
    filepath = temp_storage / "test.mp3"
    audio.export(str(filepath), format="mp3")
    return filepath


class TestPathValidation:
    """Test path validation and security."""
    
    @pytest.mark.asyncio
    async def test_path_traversal_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Path traversal attempts should be rejected."""
        result = await server.info({
            "file": "../../../etc/passwd",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "SecurityError"
    
    @pytest.mark.asyncio
    async def test_absolute_path_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Absolute paths should be rejected."""
        result = await server.info({
            "file": "/etc/passwd",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "SecurityError"

    @pytest.mark.asyncio
    async def test_an_absolute_path_sharing_only_the_storage_root_is_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """The overlap with the storage path that gets stripped is never the file system root alone: every
        absolute path shares that one, and /srv/x.wav (C:\\srv\\x.wav) read as <storage>/srv/x.wav."""
        outside = Path(temp_storage.anchor) / "srv" / "x.wav"
        (temp_storage / "srv").mkdir()
        AudioSegment.silent(duration=100).export(str(temp_storage / "srv" / "x.wav"), format="wav")  # found re-rooted
        result = await server.info({
            "file": str(outside),
            "_status": mock_status,
        })

        assert result["status"] == "error"
        assert result["error_type"] == "SecurityError", result
    
    @pytest.mark.asyncio
    async def test_missing_file(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Missing files should return file_not_found error."""
        result = await server.info({
            "file": "nonexistent.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "FileNotFoundError"
    
    @pytest.mark.asyncio
    async def test_path_with_storage_prefix_normalized(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, temp_storage: Path
    ) -> None:
        """Paths containing the storage path prefix should be normalized to just filename.
        
        This handles the case where ComfyUI returns full paths like 'data/audio/temp/file.wav'
        and audio_ops needs to strip the storage path prefix.
        """
        # Create full path string as ComfyUI would return it
        full_path = f"{temp_storage}/{sample_wav.name}"
        
        result = await server.info({
            "file": full_path,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "wav"
    
    @pytest.mark.asyncio
    async def test_path_with_windows_separators_normalized(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, temp_storage: Path
    ) -> None:
        """Windows-style paths should be normalized to forward slashes."""
        # Create Windows-style path string
        full_path = f"{temp_storage}\\{sample_wav.name}".replace("/", "\\")
        
        result = await server.info({
            "file": full_path,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "wav"
    
    @pytest.mark.asyncio
    async def test_filename_only_still_works(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Just the filename (without path) should still work."""
        result = await server.info({
            "file": sample_wav.name,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "wav"


class TestFormatValidation:
    """Test audio format validation."""
    
    @pytest.mark.asyncio
    async def test_unsupported_format_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Unsupported formats should be rejected."""
        # Create a dummy .txt file
        txt_file = temp_storage / "test.txt"
        txt_file.write_text("not audio")
        
        result = await server.info({
            "file": "test.txt",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "FormatError"
    
    @pytest.mark.asyncio
    async def test_wav_format_accepted(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """WAV format should be accepted."""
        result = await server.info({
            "file": sample_wav.name,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "wav"
    
    @pytest.mark.asyncio
    async def test_mp3_format_accepted(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_mp3: Path
    ) -> None:
        """MP3 format should be accepted."""
        result = await server.info({
            "file": sample_mp3.name,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "mp3"


class TestInfoTool:
    """Test the info tool."""
    
    @pytest.mark.asyncio
    async def test_info_returns_metadata(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Info should return audio metadata."""
        result = await server.info({
            "file": sample_wav.name,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert "duration_seconds" in result
        assert "channels" in result
        assert "sample_rate" in result
        assert "sample_width_bytes" in result
        assert "size_bytes" in result
        
        # Check values are reasonable
        assert result["duration_seconds"] == pytest.approx(5.0, rel=0.1)
        assert result["channels"] >= 1
        assert result["sample_rate"] > 0


class TestCreateTool:
    """Test the create tool."""
    
    @pytest.mark.asyncio
    async def test_create_basic(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Create should generate a silent audio file."""
        result = await server.create({
            "dest_file": "silence.wav",
            "duration_ms": 1000,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["destination"] == "silence.wav"
        assert result["duration_seconds"] == 1.0
        assert result["duration_ms"] == 1000
        assert result["format"] == "wav"
        assert result["channels"] == 2  # Default
        assert result["sample_rate"] == 44100  # Default
        
        # Verify file exists
        output_path = temp_storage / "silence.wav"
        assert output_path.exists()
        
        # Verify it's actually silent audio
        from pydub import AudioSegment
        audio = AudioSegment.from_file(str(output_path))
        assert len(audio) == pytest.approx(1000, abs=10)  # ~1000ms
    
    @pytest.mark.asyncio
    async def test_create_custom_settings(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Create with custom sample rate and channels should work."""
        result = await server.create({
            "dest_file": "mono_48k.wav",
            "duration_ms": 500,
            "sample_rate": 48000,
            "channels": 1,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["channels"] == 1
        assert result["sample_rate"] == 48000
        assert result["duration_ms"] == 500
        
        # Verify file properties
        output_path = temp_storage / "mono_48k.wav"
        from pydub import AudioSegment
        audio = AudioSegment.from_file(str(output_path))
        assert audio.channels == 1
        assert audio.frame_rate == 48000
    
    @pytest.mark.asyncio
    async def test_create_different_formats(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Create should support different output formats."""
        formats = ["silence.wav", "silence.mp3", "silence.flac"]
        
        for filename in formats:
            result = await server.create({
                "dest_file": filename,
                "duration_ms": 100,
                "_status": mock_status,
            })
            
            assert result["status"] == "success"
            assert (temp_storage / filename).exists()
    
    @pytest.mark.asyncio
    async def test_create_missing_dest_file(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Create should reject missing dest_file."""
        result = await server.create({
            "duration_ms": 1000,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "dest_file is required" in result["error"]
    
    @pytest.mark.asyncio
    async def test_create_missing_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Create should reject missing duration_ms."""
        result = await server.create({
            "dest_file": "test.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "duration_ms is required" in result["error"]
    
    @pytest.mark.asyncio
    async def test_create_negative_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Create should reject negative duration."""
        result = await server.create({
            "dest_file": "test.wav",
            "duration_ms": -500,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "must be positive" in result["error"]
    
    @pytest.mark.asyncio
    async def test_create_zero_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Create should reject zero duration."""
        result = await server.create({
            "dest_file": "test.wav",
            "duration_ms": 0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "must be positive" in result["error"]
    
    @pytest.mark.asyncio
    async def test_create_invalid_sample_rate(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Create should reject invalid sample rates."""
        result = await server.create({
            "dest_file": "test.wav",
            "duration_ms": 1000,
            "sample_rate": 12345,  # Invalid
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "Invalid sample_rate" in result["error"]
    
    @pytest.mark.asyncio
    async def test_create_invalid_channels(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Create should reject invalid channel counts."""
        result = await server.create({
            "dest_file": "test.wav",
            "duration_ms": 1000,
            "channels": 5,  # Invalid
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "Invalid channels" in result["error"]
    
    @pytest.mark.asyncio
    async def test_create_long_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Create should handle longer durations."""
        result = await server.create({
            "dest_file": "long_silence.wav",
            "duration_ms": 30000,  # 30 seconds
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["duration_seconds"] == 30.0
        
        output_path = temp_storage / "long_silence.wav"
        from pydub import AudioSegment
        audio = AudioSegment.from_file(str(output_path))
        assert len(audio) == pytest.approx(30000, abs=50)


class TestCutTool:
    """Test the cut tool."""
    
    @pytest.mark.asyncio
    async def test_cut_basic(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, temp_storage: Path
    ) -> None:
        """Basic cut operation should work."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.wav",
            "start_time": 1.0,
            "end_time": 3.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["mode"] == "extract"
        assert result["result_duration_seconds"] == pytest.approx(2.0, rel=0.1)
        
        # Verify output file exists
        output_path = temp_storage / "output.wav"
        assert output_path.exists()
    
    @pytest.mark.asyncio
    async def test_cut_extract_mode_explicit(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, temp_storage: Path
    ) -> None:
        """Extract mode should copy the segment."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "extracted.wav",
            "start_time": 1.0,
            "end_time": 4.0,
            "mode": "extract",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["mode"] == "extract"
        # Source is 5s, we extract 3s (1s to 4s)
        assert result["result_duration_seconds"] == pytest.approx(3.0, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_cut_remove_mode(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, temp_storage: Path
    ) -> None:
        """Remove mode should delete the segment and keep the rest."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "trimmed.wav",
            "start_time": 1.0,
            "end_time": 3.0,
            "mode": "remove",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["mode"] == "remove"
        # Source is 5s, we remove 2s (1s to 3s), result should be 3s
        assert result["source_duration_seconds"] == pytest.approx(5.0, rel=0.1)
        assert result["result_duration_seconds"] == pytest.approx(3.0, rel=0.1)
        
        # Verify output file exists
        output_path = temp_storage / "trimmed.wav"
        assert output_path.exists()
    
    @pytest.mark.asyncio
    async def test_cut_invalid_mode_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Invalid mode should be rejected."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.wav",
            "start_time": 1.0,
            "end_time": 3.0,
            "mode": "invalid",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_cut_format_conversion(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, temp_storage: Path
    ) -> None:
        """Cut should support format conversion."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.mp3",
            "start_time": 0.0,
            "end_time": 2.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        
        output_path = temp_storage / "output.mp3"
        assert output_path.exists()
    
    @pytest.mark.asyncio
    async def test_cut_negative_start_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Negative start time should be rejected."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.wav",
            "start_time": -1.0,
            "end_time": 2.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_cut_end_before_start_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """End time before start should be rejected."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.wav",
            "start_time": 3.0,
            "end_time": 1.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_cut_start_exceeds_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Start time beyond duration should be rejected."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.wav",
            "start_time": 100.0,  # Way beyond 5s duration
            "end_time": 101.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "TimeRangeError"
    
    @pytest.mark.asyncio
    async def test_cut_end_exceeds_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """End time beyond duration should be rejected."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.wav",
            "start_time": 1.0,
            "end_time": 100.0,  # Way beyond 5s duration
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "TimeRangeError"
    
    @pytest.mark.asyncio
    async def test_cut_missing_source(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Cut with missing source should fail."""
        result = await server.cut({
            "source_file": "nonexistent.wav",
            "dest_file": "output.wav",
            "start_time": 0.0,
            "end_time": 1.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "FileNotFoundError"


class TestListTool:
    """Test the list tool."""
    
    @pytest.mark.asyncio
    async def test_list_empty_directory(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """List on empty directory should return empty list."""
        result = await server.list({
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["files"] == []
    
    @pytest.mark.asyncio
    async def test_list_with_files(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, sample_mp3: Path
    ) -> None:
        """List should find audio files."""
        result = await server.list({
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert len(result["files"]) == 2
        
        filenames = [f["name"] for f in result["files"]]
        assert sample_wav.name in filenames
        assert sample_mp3.name in filenames
    
    @pytest.mark.asyncio
    async def test_list_with_pattern(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, sample_mp3: Path
    ) -> None:
        """List with pattern should filter files."""
        result = await server.list({
            "pattern": "*.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        
        filenames = [f["name"] for f in result["files"]]
        assert sample_wav.name in filenames
        assert sample_mp3.name not in filenames
    
    @pytest.mark.asyncio
    async def test_list_includes_metadata(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """List should include file metadata."""
        result = await server.list({
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert len(result["files"]) >= 1
        
        file_info = result["files"][0]
        assert "name" in file_info
        assert "duration_seconds" in file_info
        assert "size_bytes" in file_info


class TestStatusMessages:
    """Test that status scope messages are sent correctly."""
    
    @pytest.mark.asyncio
    async def test_info_sends_progress(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Info should send progress message."""
        await server.info({
            "file": sample_wav.name,
            "_status": mock_status,
        })
        
        mock_status.progress.assert_called()
    
    @pytest.mark.asyncio
    async def test_cut_sends_progress(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Cut should send progress messages."""
        await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "output.wav",
            "start_time": 0.0,
            "end_time": 2.0,
            "_status": mock_status,
        })
        
        # Should have multiple progress calls
        assert mock_status.progress.call_count >= 1
    
    @pytest.mark.asyncio
    async def test_error_sends_error_status(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Errors should send error status."""
        await server.info({
            "file": "nonexistent.wav",
            "_status": mock_status,
        })
        
        mock_status.error.assert_called()


class TestMergeTool:
    """Tests for merge tool."""
    
    @pytest.mark.asyncio
    async def test_merge_two_files(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Merging two files should concatenate them."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create two source files
        audio1 = AudioSegment.silent(duration=2000)  # 2 seconds
        audio2 = AudioSegment.silent(duration=3000)  # 3 seconds
        
        file1 = temp_storage / "part1.wav"
        file2 = temp_storage / "part2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.merge({
            "source_files": ["part1.wav", "part2.wav"],
            "dest_file": "merged.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["source_count"] == 2
        # Combined duration should be ~5 seconds
        assert result["result_duration_seconds"] == pytest.approx(5.0, rel=0.1)
        
        # Verify output file exists
        output = temp_storage / "merged.wav"
        assert output.exists()
    
    @pytest.mark.asyncio
    async def test_merge_multiple_files(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Merging multiple files should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create three source files
        files = []
        for i in range(3):
            audio = AudioSegment.silent(duration=1000)  # 1 second each
            filepath = temp_storage / f"segment{i}.wav"
            audio.export(str(filepath), format="wav")
            files.append(f"segment{i}.wav")
        
        result = await server.merge({
            "source_files": files,
            "dest_file": "all_merged.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["source_count"] == 3
        assert result["result_duration_seconds"] == pytest.approx(3.0, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_merge_with_crossfade(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Merging with crossfade should reduce total duration."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create two source files
        audio1 = AudioSegment.silent(duration=2000)  # 2 seconds
        audio2 = AudioSegment.silent(duration=2000)  # 2 seconds
        
        file1 = temp_storage / "fade1.wav"
        file2 = temp_storage / "fade2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.merge({
            "source_files": ["fade1.wav", "fade2.wav"],
            "dest_file": "crossfaded.wav",
            "crossfade_ms": 500,  # 500ms crossfade
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["source_count"] == 2
        # Duration should be less than 4 seconds due to crossfade
        # Expected: 2 + 2 - 0.5 = 3.5 seconds
        assert result["result_duration_seconds"] == pytest.approx(3.5, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_merge_single_file_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Merging single file should be rejected (need at least 2)."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=2000)
        filepath = temp_storage / "single.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.merge({
            "source_files": ["single.wav"],
            "dest_file": "single_merged.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "at least 2" in result["error"]
    
    @pytest.mark.asyncio
    async def test_merge_empty_list_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Merging empty list should fail."""
        result = await server.merge({
            "source_files": [],
            "dest_file": "empty.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "source_files" in result["error"].lower() or "empty" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_merge_nonexistent_file_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Merging nonexistent file should fail."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create one valid file
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "exists.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.merge({
            "source_files": ["exists.wav", "does_not_exist.wav"],
            "dest_file": "merged.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert "not found" in result["error"].lower() or "does_not_exist" in result["error"]
    
    @pytest.mark.asyncio
    async def test_merge_different_formats(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Merging different formats should work (pydub handles conversion)."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create wav and mp3 files
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "source.wav"
        file2 = temp_storage / "source.mp3"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="mp3")
        
        result = await server.merge({
            "source_files": ["source.wav", "source.mp3"],
            "dest_file": "mixed_formats.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["source_count"] == 2


class TestLoadTool:
    """Tests for load tool."""
    
    @pytest.mark.asyncio
    async def test_load_full_file(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Loading full file should return multimodal content."""
        result = await server.load({
            "file": sample_wav.name,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["file"] == sample_wav.name
        assert result["duration_seconds"] == pytest.approx(5.0, rel=0.1)
        assert result["format"] == "wav"
        assert "_multimodal_content" in result
        
        multimodal = result["_multimodal_content"]
        assert len(multimodal) == 1
        assert multimodal[0]["type"] == "audio"
        assert multimodal[0]["mime_type"] == "audio/wav"
    
    @pytest.mark.asyncio
    async def test_load_segment(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path, temp_storage: Path
    ) -> None:
        """Loading a segment should extract and return it."""
        result = await server.load({
            "file": sample_wav.name,
            "start_time": 1.0,
            "end_time": 3.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["file"] == sample_wav.name
        assert "segment" in result
        assert result["segment"]["start_time"] == 1.0
        assert result["segment"]["end_time"] == 3.0
        assert result["segment"]["segment_duration_seconds"] == pytest.approx(2.0, rel=0.1)
        
        # Multimodal should point to segment file
        multimodal = result["_multimodal_content"]
        assert ".audio_ops_segment_" in multimodal[0]["path"]
        # ... and the piece is no user file: list() showed every one
        listed = await server.list({"_status": mock_status})
        assert not any("segment" in str(entry) for entry in listed.get("files", [])), listed
    
    @pytest.mark.asyncio
    async def test_load_with_only_start_time(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Loading with only start time should load from start to end."""
        result = await server.load({
            "file": sample_wav.name,
            "start_time": 2.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["segment"]["start_time"] == 2.0
        assert result["segment"]["end_time"] == pytest.approx(5.0, rel=0.1)  # Full duration
        assert result["segment"]["segment_duration_seconds"] == pytest.approx(3.0, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_load_with_only_end_time(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Loading with only end time should load from 0 to end."""
        result = await server.load({
            "file": sample_wav.name,
            "end_time": 2.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["segment"]["start_time"] == 0.0
        assert result["segment"]["end_time"] == 2.0
        assert result["segment"]["segment_duration_seconds"] == pytest.approx(2.0, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_load_nonexistent_file(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Loading nonexistent file should fail."""
        result = await server.load({
            "file": "does_not_exist.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "FileNotFoundError"
    
    @pytest.mark.asyncio
    async def test_load_invalid_time_range(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Loading with end before start should fail."""
        result = await server.load({
            "file": sample_wav.name,
            "start_time": 3.0,
            "end_time": 1.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_load_start_beyond_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Loading with start beyond duration should fail."""
        result = await server.load({
            "file": sample_wav.name,
            "start_time": 100.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "TimeRangeError"
    
    @pytest.mark.asyncio
    async def test_load_mp3(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_mp3: Path
    ) -> None:
        """Loading MP3 should work and return correct mime type."""
        result = await server.load({
            "file": sample_mp3.name,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "mp3"
        assert result["mime_type"] == "audio/mpeg"


class TestEdgeCases:
    """Test edge cases and boundary conditions."""
    
    @pytest.mark.asyncio
    async def test_cut_exact_duration(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Cut with exact duration bounds should work."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "full_copy.wav",
            "start_time": 0.0,
            "end_time": 5.0,  # Exact duration
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["result_duration_seconds"] == pytest.approx(5.0, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_cut_very_small_segment(
        self, server: "AudioOpsServer", mock_status: MagicMock, sample_wav: Path
    ) -> None:
        """Cutting very small segment should work."""
        result = await server.cut({
            "source_file": sample_wav.name,
            "dest_file": "tiny.wav",
            "start_time": 1.0,
            "end_time": 1.1,  # 0.1 second
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["result_duration_seconds"] == pytest.approx(0.1, rel=0.2)
    
    @pytest.mark.asyncio
    async def test_special_characters_in_filename(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Files with spaces should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create file with space in name
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "test file.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.info({
            "file": "test file.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"


class TestMixTool:
    """Tests for mix tool."""
    
    @pytest.mark.asyncio
    async def test_mix_equal_balance(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mixing two files with default factor (0.5) should produce equal mix."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create two source files of same duration
        audio1 = AudioSegment.silent(duration=3000)  # 3 seconds
        audio2 = AudioSegment.silent(duration=3000)  # 3 seconds
        
        file1 = temp_storage / "track1.wav"
        file2 = temp_storage / "track2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "track1.wav",
            "file2": "track2.wav",
            "dest_file": "mixed.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["mix_factor"] == 0.5
        assert result["result_duration_seconds"] == pytest.approx(3.0, rel=0.1)
        
        # Verify output file exists
        output = temp_storage / "mixed.wav"
        assert output.exists()
    
    @pytest.mark.asyncio
    async def test_mix_custom_factor(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mixing with custom factor should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=2000)
        audio2 = AudioSegment.silent(duration=2000)
        
        file1 = temp_storage / "base.wav"
        file2 = temp_storage / "overlay.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "base.wav",
            "file2": "overlay.wav",
            "dest_file": "custom_mix.wav",
            "mix_factor": 0.3,  # 70% file1, 30% file2
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["mix_factor"] == 0.3
    
    @pytest.mark.asyncio
    async def test_mix_factor_zero(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix factor 0.0 should output only file1."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=2000)
        audio2 = AudioSegment.silent(duration=2000)
        
        file1 = temp_storage / "only1.wav"
        file2 = temp_storage / "muted.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "only1.wav",
            "file2": "muted.wav",
            "dest_file": "factor_zero.wav",
            "mix_factor": 0.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["mix_factor"] == 0.0
    
    @pytest.mark.asyncio
    async def test_mix_factor_one(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix factor 1.0 should output only file2."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=2000)
        audio2 = AudioSegment.silent(duration=2000)
        
        file1 = temp_storage / "muted1.wav"
        file2 = temp_storage / "only2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "muted1.wav",
            "file2": "only2.wav",
            "dest_file": "factor_one.wav",
            "mix_factor": 1.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["mix_factor"] == 1.0
    
    @pytest.mark.asyncio
    async def test_mix_different_durations(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mixing files with different durations should pad shorter one."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=5000)  # 5 seconds
        audio2 = AudioSegment.silent(duration=3000)  # 3 seconds
        
        file1 = temp_storage / "longer.wav"
        file2 = temp_storage / "shorter.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "longer.wav",
            "file2": "shorter.wav",
            "dest_file": "diff_duration.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        # Result should match longer file's duration
        assert result["result_duration_seconds"] == pytest.approx(5.0, rel=0.1)
        assert result["file1_duration_seconds"] == pytest.approx(5.0, rel=0.1)
        assert result["file2_duration_seconds"] == pytest.approx(3.0, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_mix_different_formats(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mixing WAV and MP3 should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=2000)
        audio2 = AudioSegment.silent(duration=2000)
        
        file1 = temp_storage / "source.wav"
        file2 = temp_storage / "source.mp3"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="mp3")
        
        result = await server.mix({
            "file1": "source.wav",
            "file2": "source.mp3",
            "dest_file": "mixed_formats.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
    
    @pytest.mark.asyncio
    async def test_mix_format_conversion(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix output can be different format than inputs."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "in1.wav"
        file2 = temp_storage / "in2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "in1.wav",
            "file2": "in2.wav",
            "dest_file": "output.mp3",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "mp3"
        
        output = temp_storage / "output.mp3"
        assert output.exists()
    
    @pytest.mark.asyncio
    async def test_mix_missing_file1(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix with missing file1 should fail."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create only file2
        audio2 = AudioSegment.silent(duration=1000)
        file2 = temp_storage / "exists.wav"
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "nonexistent.wav",
            "file2": "exists.wav",
            "dest_file": "mixed.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "FileNotFoundError"
    
    @pytest.mark.asyncio
    async def test_mix_missing_file2(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix with missing file2 should fail."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create only file1
        audio1 = AudioSegment.silent(duration=1000)
        file1 = temp_storage / "exists.wav"
        audio1.export(str(file1), format="wav")
        
        result = await server.mix({
            "file1": "exists.wav",
            "file2": "nonexistent.wav",
            "dest_file": "mixed.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "FileNotFoundError"
    
    @pytest.mark.asyncio
    async def test_mix_invalid_factor_negative(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix factor below 0 should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "f1.wav"
        file2 = temp_storage / "f2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "f1.wav",
            "file2": "f2.wav",
            "dest_file": "mixed.wav",
            "mix_factor": -0.5,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_mix_invalid_factor_above_one(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix factor above 1.0 should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "a1.wav"
        file2 = temp_storage / "a2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "a1.wav",
            "file2": "a2.wav",
            "dest_file": "mixed.wav",
            "mix_factor": 1.5,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_mix_invalid_factor_string(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix factor as non-numeric string should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "x1.wav"
        file2 = temp_storage / "x2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "x1.wav",
            "file2": "x2.wav",
            "dest_file": "mixed.wav",
            "mix_factor": "invalid",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_mix_missing_required_params(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Mix without required parameters should fail."""
        # Missing file1
        result = await server.mix({
            "file2": "file.wav",
            "dest_file": "out.wav",
            "_status": mock_status,
        })
        assert result["status"] == "error"
        assert "file1" in result["error"].lower()
        
        # Missing file2
        result = await server.mix({
            "file1": "file.wav",
            "dest_file": "out.wav",
            "_status": mock_status,
        })
        assert result["status"] == "error"
        assert "file2" in result["error"].lower()
        
        # Missing dest_file
        result = await server.mix({
            "file1": "file1.wav",
            "file2": "file2.wav",
            "_status": mock_status,
        })
        assert result["status"] == "error"
        assert "dest_file" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_mix_sends_status_updates(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Mix should send status progress and end messages."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "s1.wav"
        file2 = temp_storage / "s2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        await server.mix({
            "file1": "s1.wav",
            "file2": "s2.wav",
            "dest_file": "status_test.wav",
            "_status": mock_status,
        })
        
        # Should have progress and end calls
        assert mock_status.progress.call_count >= 1
        mock_status.end.assert_called_once()


class TestMixEnvelope:
    """Tests for mix tool with envelope (dynamic mixing curve)."""
    
    @pytest.mark.asyncio
    async def test_mix_envelope_basic(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Basic envelope mixing should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=3000)  # 3 seconds
        audio2 = AudioSegment.silent(duration=3000)
        
        file1 = temp_storage / "env1.wav"
        file2 = temp_storage / "env2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        # Simple crossfade envelope
        envelope = [
            {"time": 0.0, "factor": 0.0},   # Start with file1
            {"time": 3.0, "factor": 1.0}    # End with file2
        ]
        
        result = await server.mix({
            "file1": "env1.wav",
            "file2": "env2.wav",
            "dest_file": "envelope_mix.wav",
            "envelope": envelope,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert "envelope" in result
        assert result["envelope_points"] == 2
        assert result["result_duration_seconds"] == pytest.approx(3.0, rel=0.1)
    
    @pytest.mark.asyncio
    async def test_mix_envelope_multi_point(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Multi-point envelope for complex transitions."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=5000)  # 5 seconds
        audio2 = AudioSegment.silent(duration=5000)
        
        file1 = temp_storage / "multi1.wav"
        file2 = temp_storage / "multi2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        # Complex envelope: file1 -> file2 -> file1
        envelope = [
            {"time": 0.0, "factor": 0.0},   # file1 only
            {"time": 2.0, "factor": 1.0},   # file2 only
            {"time": 3.0, "factor": 1.0},   # stay on file2
            {"time": 5.0, "factor": 0.0}    # back to file1
        ]
        
        result = await server.mix({
            "file1": "multi1.wav",
            "file2": "multi2.wav",
            "dest_file": "multi_point.wav",
            "envelope": envelope,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["envelope_points"] == 4
    
    @pytest.mark.asyncio
    async def test_mix_envelope_unsorted_points(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope points should be sorted automatically."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=2000)
        audio2 = AudioSegment.silent(duration=2000)
        
        file1 = temp_storage / "unsort1.wav"
        file2 = temp_storage / "unsort2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        # Points not in time order
        envelope = [
            {"time": 2.0, "factor": 1.0},
            {"time": 0.0, "factor": 0.0},
            {"time": 1.0, "factor": 0.5}
        ]
        
        result = await server.mix({
            "file1": "unsort1.wav",
            "file2": "unsort2.wav",
            "dest_file": "sorted.wav",
            "envelope": envelope,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        # Verify envelope was sorted
        assert result["envelope"][0]["time"] == 0.0
        assert result["envelope"][1]["time"] == 1.0
        assert result["envelope"][2]["time"] == 2.0
    
    @pytest.mark.asyncio
    async def test_mix_envelope_single_point_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope with less than 2 points should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "single1.wav"
        file2 = temp_storage / "single2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "single1.wav",
            "file2": "single2.wav",
            "dest_file": "single.wav",
            "envelope": [{"time": 0.0, "factor": 0.5}],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
        assert "at least 2" in result["error"]
    
    @pytest.mark.asyncio
    async def test_mix_envelope_empty_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Empty envelope should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "empty1.wav"
        file2 = temp_storage / "empty2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "empty1.wav",
            "file2": "empty2.wav",
            "dest_file": "empty.wav",
            "envelope": [],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_mix_envelope_invalid_factor(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope with invalid factor should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "badfac1.wav"
        file2 = temp_storage / "badfac2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        # Factor out of range
        result = await server.mix({
            "file1": "badfac1.wav",
            "file2": "badfac2.wav",
            "dest_file": "badfac.wav",
            "envelope": [
                {"time": 0.0, "factor": 0.0},
                {"time": 1.0, "factor": 1.5}  # Invalid: > 1.0
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_mix_envelope_negative_time(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope with negative time should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "negtime1.wav"
        file2 = temp_storage / "negtime2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "negtime1.wav",
            "file2": "negtime2.wav",
            "dest_file": "negtime.wav",
            "envelope": [
                {"time": -1.0, "factor": 0.0},  # Invalid: negative
                {"time": 1.0, "factor": 1.0}
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_mix_envelope_missing_time(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope point missing 'time' should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "notime1.wav"
        file2 = temp_storage / "notime2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "notime1.wav",
            "file2": "notime2.wav",
            "dest_file": "notime.wav",
            "envelope": [
                {"factor": 0.0},  # Missing time
                {"time": 1.0, "factor": 1.0}
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
        assert "time" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_mix_envelope_missing_factor(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope point missing 'factor' should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "nofac1.wav"
        file2 = temp_storage / "nofac2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "nofac1.wav",
            "file2": "nofac2.wav",
            "dest_file": "nofac.wav",
            "envelope": [
                {"time": 0.0},  # Missing factor
                {"time": 1.0, "factor": 1.0}
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
        assert "factor" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_mix_envelope_and_factor_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Specifying both envelope and mix_factor should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "both1.wav"
        file2 = temp_storage / "both2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "both1.wav",
            "file2": "both2.wav",
            "dest_file": "both.wav",
            "mix_factor": 0.5,
            "envelope": [
                {"time": 0.0, "factor": 0.0},
                {"time": 1.0, "factor": 1.0}
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
        assert "both" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_mix_envelope_not_list_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope that is not a list should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=1000)
        audio2 = AudioSegment.silent(duration=1000)
        
        file1 = temp_storage / "notlist1.wav"
        file2 = temp_storage / "notlist2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        result = await server.mix({
            "file1": "notlist1.wav",
            "file2": "notlist2.wav",
            "dest_file": "notlist.wav",
            "envelope": {"time": 0.0, "factor": 0.5},  # Dict instead of list
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_mix_envelope_different_durations(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope with different duration files should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio1 = AudioSegment.silent(duration=4000)  # 4 seconds
        audio2 = AudioSegment.silent(duration=2000)  # 2 seconds
        
        file1 = temp_storage / "diff1.wav"
        file2 = temp_storage / "diff2.wav"
        audio1.export(str(file1), format="wav")
        audio2.export(str(file2), format="wav")
        
        envelope = [
            {"time": 0.0, "factor": 0.0},
            {"time": 2.0, "factor": 0.5},
            {"time": 4.0, "factor": 1.0}
        ]
        
        result = await server.mix({
            "file1": "diff1.wav",
            "file2": "diff2.wav",
            "dest_file": "diff_dur.wav",
            "envelope": envelope,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        # Result duration should match longer file
        assert result["result_duration_seconds"] == pytest.approx(4.0, rel=0.1)


class TestVolumeTool:
    """Tests for volume adjustment tool."""
    
    @pytest.mark.asyncio
    async def test_volume_gain_positive(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Positive gain should increase volume."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=2000)
        filepath = temp_storage / "source.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "source.wav",
            "dest_file": "louder.wav",
            "gain_db": 6.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["gain_db"] == 6.0
        assert (temp_storage / "louder.wav").exists()
    
    @pytest.mark.asyncio
    async def test_volume_gain_negative(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Negative gain should decrease volume."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=2000)
        filepath = temp_storage / "source.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "source.wav",
            "dest_file": "quieter.wav",
            "gain_db": -12.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["gain_db"] == -12.0
    
    @pytest.mark.asyncio
    async def test_volume_gain_zero(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Zero gain should make no change."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "unchanged.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "unchanged.wav",
            "dest_file": "same.wav",
            "gain_db": 0.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["gain_db"] == 0.0
    
    @pytest.mark.asyncio
    async def test_volume_with_normalize(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Normalize option should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=2000)
        filepath = temp_storage / "norm_source.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "norm_source.wav",
            "dest_file": "normalized.wav",
            "gain_db": -6.0,
            "normalize": True,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["normalized"] is True
    
    @pytest.mark.asyncio
    async def test_volume_format_conversion(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Volume tool should support format conversion."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "convert.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "convert.wav",
            "dest_file": "converted.mp3",
            "gain_db": 3.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["format"] == "mp3"
        assert (temp_storage / "converted.mp3").exists()
    
    @pytest.mark.asyncio
    async def test_volume_missing_source(
        self, server: "AudioOpsServer", mock_status: MagicMock
    ) -> None:
        """Missing source file should fail."""
        result = await server.volume({
            "source_file": "nonexistent.wav",
            "dest_file": "output.wav",
            "gain_db": 0.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "FileNotFoundError"
    
    @pytest.mark.asyncio
    async def test_volume_missing_gain_and_envelope(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Must provide either gain_db, envelope, or normalize."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "nogain.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "nogain.wav",
            "dest_file": "output.wav",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_volume_normalize_only(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Normalize without gain_db should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create audio with -6 dB peak
        audio = AudioSegment.silent(duration=1000)
        audio = audio - 6.0  # Lower by 6 dB
        filepath = temp_storage / "quiet.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "quiet.wav",
            "dest_file": "normalized.wav",
            "normalize": True,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["normalized"] is True
        assert "gain_db" not in result  # No gain was applied
        
        # Verify output file exists
        output_path = temp_storage / "normalized.wav"
        assert output_path.exists()
    
    @pytest.mark.asyncio
    async def test_volume_gain_out_of_range_high(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Gain above +24 dB should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "highgain.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "highgain.wav",
            "dest_file": "output.wav",
            "gain_db": 30.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_volume_gain_out_of_range_low(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Gain below -60 dB should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "lowgain.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "lowgain.wav",
            "dest_file": "output.wav",
            "gain_db": -70.0,
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_volume_gain_invalid_type(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Non-numeric gain should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "badgain.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "badgain.wav",
            "dest_file": "output.wav",
            "gain_db": "loud",
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"


class TestVolumeEnvelope:
    """Tests for volume tool with envelope."""
    
    @pytest.mark.asyncio
    async def test_volume_envelope_basic(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Basic volume envelope should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=3000)
        filepath = temp_storage / "env_source.wav"
        audio.export(str(filepath), format="wav")
        
        # Fade out envelope
        envelope = [
            {"time": 0.0, "gain_db": 0.0},
            {"time": 3.0, "gain_db": -40.0}
        ]
        
        result = await server.volume({
            "source_file": "env_source.wav",
            "dest_file": "faded.wav",
            "envelope": envelope,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert "envelope" in result
        assert result["envelope_points"] == 2
    
    @pytest.mark.asyncio
    async def test_volume_envelope_multi_point(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Multi-point volume envelope for complex automation."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=5000)
        filepath = temp_storage / "multi_env.wav"
        audio.export(str(filepath), format="wav")
        
        # Duck and recover
        envelope = [
            {"time": 0.0, "gain_db": 0.0},
            {"time": 1.0, "gain_db": -20.0},  # Duck
            {"time": 3.0, "gain_db": -20.0},  # Hold
            {"time": 4.0, "gain_db": 0.0}     # Recover
        ]
        
        result = await server.volume({
            "source_file": "multi_env.wav",
            "dest_file": "ducked.wav",
            "envelope": envelope,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["envelope_points"] == 4
    
    @pytest.mark.asyncio
    async def test_volume_envelope_with_normalize(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope with normalization should work."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=2000)
        filepath = temp_storage / "env_norm.wav"
        audio.export(str(filepath), format="wav")
        
        envelope = [
            {"time": 0.0, "gain_db": -6.0},
            {"time": 2.0, "gain_db": 6.0}
        ]
        
        result = await server.volume({
            "source_file": "env_norm.wav",
            "dest_file": "env_normalized.wav",
            "envelope": envelope,
            "normalize": True,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert result["normalized"] is True
    
    @pytest.mark.asyncio
    async def test_volume_envelope_single_point_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope with less than 2 points should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "single_env.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "single_env.wav",
            "dest_file": "output.wav",
            "envelope": [{"time": 0.0, "gain_db": 0.0}],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
        assert "at least 2" in result["error"]
    
    @pytest.mark.asyncio
    async def test_volume_envelope_invalid_gain(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope with gain out of range should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "bad_env.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "bad_env.wav",
            "dest_file": "output.wav",
            "envelope": [
                {"time": 0.0, "gain_db": 0.0},
                {"time": 1.0, "gain_db": 50.0}  # Too high
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
    
    @pytest.mark.asyncio
    async def test_volume_envelope_missing_gain_db(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope point missing gain_db should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "missing_gain.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "missing_gain.wav",
            "dest_file": "output.wav",
            "envelope": [
                {"time": 0.0},  # Missing gain_db
                {"time": 1.0, "gain_db": 0.0}
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
        assert "gain_db" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_volume_envelope_and_gain_rejected(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Specifying both envelope and gain_db should be rejected."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=1000)
        filepath = temp_storage / "both_vol.wav"
        audio.export(str(filepath), format="wav")
        
        result = await server.volume({
            "source_file": "both_vol.wav",
            "dest_file": "output.wav",
            "gain_db": 6.0,
            "envelope": [
                {"time": 0.0, "gain_db": 0.0},
                {"time": 1.0, "gain_db": 6.0}
            ],
            "_status": mock_status,
        })
        
        assert result["status"] == "error"
        assert result["error_type"] == "ValidationError"
        assert "both" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_volume_envelope_unsorted_points(
        self, server: "AudioOpsServer", mock_status: MagicMock, temp_storage: Path
    ) -> None:
        """Envelope points should be sorted automatically."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        audio = AudioSegment.silent(duration=2000)
        filepath = temp_storage / "unsorted_vol.wav"
        audio.export(str(filepath), format="wav")
        
        # Points not in time order
        envelope = [
            {"time": 2.0, "gain_db": 0.0},
            {"time": 0.0, "gain_db": -12.0},
            {"time": 1.0, "gain_db": -6.0}
        ]
        
        result = await server.volume({
            "source_file": "unsorted_vol.wav",
            "dest_file": "sorted_vol.wav",
            "envelope": envelope,
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        # Verify envelope was sorted
        assert result["envelope"][0]["time"] == 0.0
        assert result["envelope"][1]["time"] == 1.0
        assert result["envelope"][2]["time"] == 2.0


# =============================================================================
# Session Isolation Tests
# =============================================================================

class TestSessionIsolation:
    """Tests for session-based directory isolation via {session_id} template."""
    
    @pytest.fixture
    def mock_system_config(self) -> MagicMock:
        """Mock AgentSystemConfig."""
        return MagicMock()
    
    @pytest.fixture
    def mock_server_config_with_template(self, tmp_path: Path) -> MagicMock:
        """Mock ToolServerConfig with {session_id} template in storage_path."""
        config = MagicMock()
        # Use {session_id} template
        config.storage_path = str(tmp_path / "audio" / "{session_id}")
        return config
    
    @pytest.fixture
    def mock_server_config_without_template(self, tmp_path: Path) -> MagicMock:
        """Mock ToolServerConfig without template (traditional static path)."""
        config = MagicMock()
        config.storage_path = str(tmp_path / "audio")  # No {session_id}
        return config
    
    @pytest.fixture
    def server_with_template(
        self, mock_system_config: MagicMock, mock_server_config_with_template: MagicMock
    ) -> "AudioOpsServer":
        """Create AudioOpsServer with session template."""
        from plugins.audio_ops.server import AudioOpsServer
        return AudioOpsServer("audio_ops", mock_system_config, mock_server_config_with_template)
    
    @pytest.fixture
    def server_without_template(
        self, mock_system_config: MagicMock, mock_server_config_without_template: MagicMock
    ) -> "AudioOpsServer":
        """Create AudioOpsServer without session template."""
        from plugins.audio_ops.server import AudioOpsServer
        return AudioOpsServer("audio_ops", mock_system_config, mock_server_config_without_template)
    
    def test_resolve_storage_path_with_session_id(
        self, server_with_template: "AudioOpsServer", tmp_path: Path
    ) -> None:
        """Test that {session_id} is resolved to session-specific directory."""
        # Resolve with session ID
        resolved = server_with_template._resolve_storage_path("session_abc123")
        
        expected = tmp_path / "audio" / "session_abc123"
        assert resolved == expected
        # Note: Directory is NOT auto-created anymore (lazy creation on write)
    
    def test_resolve_storage_path_without_session_id_falls_back(
        self, server_with_template: "AudioOpsServer", tmp_path: Path
    ) -> None:
        """Test that missing session_id falls back to base path."""
        # Resolve without session ID
        resolved = server_with_template._resolve_storage_path(None)
        
        # Should return base path (without {session_id})
        expected = tmp_path / "audio"
        assert resolved == expected
    
    def test_resolve_storage_path_no_template(
        self, server_without_template: "AudioOpsServer", tmp_path: Path
    ) -> None:
        """Test that paths without template are returned unchanged."""
        # Resolve with or without session ID - should be same
        resolved_with = server_without_template._resolve_storage_path("session_abc123")
        resolved_without = server_without_template._resolve_storage_path(None)
        
        expected = tmp_path / "audio"
        assert resolved_with == expected
        assert resolved_without == expected
    
    def test_multiple_sessions_get_isolated_directories(
        self, server_with_template: "AudioOpsServer", tmp_path: Path
    ) -> None:
        """Test that different sessions get different directories."""
        # Two different sessions
        dir1 = server_with_template._resolve_storage_path("session_001")
        dir2 = server_with_template._resolve_storage_path("session_002")
        
        # Should be different directories
        assert dir1 != dir2
        assert dir1.name == "session_001"
        assert dir2.name == "session_002"
        
        # Note: Directories are NOT auto-created anymore (lazy creation on write)
        # They will be created when _validate_path is called with ensure_parent=True
    
    @pytest.mark.asyncio
    async def test_validate_path_uses_session_isolation(
        self, server_with_template: "AudioOpsServer", tmp_path: Path, mock_status: MagicMock
    ) -> None:
        """Test that _validate_path uses session-specific directory."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        session_id = "test_session"
        session_dir = tmp_path / "audio" / session_id
        session_dir.mkdir(parents=True, exist_ok=True)
        
        # Create a test file in the session directory
        audio = AudioSegment.silent(duration=1000)
        test_file = session_dir / "test.wav"
        audio.export(str(test_file), format="wav")
        
        # _validate_path should resolve to the session directory
        resolved = server_with_template._validate_path("test.wav", session_id)
        assert resolved == test_file
    
    @pytest.mark.asyncio
    async def test_list_uses_session_directory(
        self, server_with_template: "AudioOpsServer", tmp_path: Path, mock_status: MagicMock
    ) -> None:
        """Test that list operation uses session-specific directory."""
        if not HAS_PYDUB:
            pytest.skip("pydub not available")
        
        # Create files in two different session directories
        session1_dir = tmp_path / "audio" / "session_001"
        session2_dir = tmp_path / "audio" / "session_002"
        session1_dir.mkdir(parents=True, exist_ok=True)
        session2_dir.mkdir(parents=True, exist_ok=True)
        
        audio = AudioSegment.silent(duration=1000)
        (session1_dir / "file_a.wav").write_bytes(b"fake audio 1")
        audio.export(str(session1_dir / "session1_file.wav"), format="wav")
        audio.export(str(session2_dir / "session2_file.wav"), format="wav")
        
        # List with session_001 should only see session1's files
        result = await server_with_template.list({
            "_session_id": "session_001",
            "_status": mock_status,
        })
        
        assert result["status"] == "success"
        assert str(session1_dir) in result["storage_path"]
        # Should find session1_file.wav
        file_names = [f["name"] for f in result["files"]]
        assert "session1_file.wav" in file_names
        # Should NOT find session2_file.wav (belongs to a different session)
        assert "session2_file.wav" not in file_names


class TestEventLoopOffload:
    """PB16: the blocking pydub decode/encode and ffmpeg subprocesses must run
    OFF the event loop (the AudioOpsServer is a process-wide singleton, so any
    inline blocking call freezes every other session).
    """

    @pytest.mark.asyncio
    async def test_decode_runs_off_event_loop(self, server, sample_wav, mock_status, monkeypatch):
        main_ident = threading.get_ident()
        seen = {}
        real = AudioSegment.from_file

        def spy(*args, **kwargs):
            seen["ident"] = threading.get_ident()
            return real(*args, **kwargs)

        monkeypatch.setattr(AudioSegment, "from_file", staticmethod(spy))

        result = await server.cut({
            "source_file": sample_wav.name, "dest_file": "off1.wav",
            "start_time": 1.0, "end_time": 2.0, "_status": mock_status,
        })
        assert result["status"] == "success"
        assert seen.get("ident") is not None, "from_file was never called"
        assert seen["ident"] != main_ident, "decode ran on the event-loop thread"

    @pytest.mark.asyncio
    async def test_encode_export_runs_off_event_loop(self, server, sample_wav, mock_status, monkeypatch):
        main_ident = threading.get_ident()
        seen = {}
        real = AudioSegment.export

        def spy(self, *args, **kwargs):
            seen["ident"] = threading.get_ident()
            return real(self, *args, **kwargs)

        monkeypatch.setattr(AudioSegment, "export", spy)

        result = await server.cut({
            "source_file": sample_wav.name, "dest_file": "off2.wav",
            "start_time": 1.0, "end_time": 2.0, "_status": mock_status,
        })
        assert result["status"] == "success"
        assert seen.get("ident") is not None, "export was never called"
        assert seen["ident"] != main_ident, "encode/export ran on the event-loop thread"

    @pytest.mark.asyncio
    async def test_ffmpeg_subprocess_runs_off_event_loop(self, server, sample_wav, mock_status, monkeypatch):
        # Robust to ffmpeg being absent: the spy records the thread id before
        # delegating, so we prove the offload even if the binary is missing.
        main_ident = threading.get_ident()
        seen = {}
        real = subprocess.run

        def spy(*args, **kwargs):
            seen["ident"] = threading.get_ident()
            return real(*args, **kwargs)

        _ffmpeg_is(monkeypatch, spy)

        try:
            await server.detect_silence({
                "source_file": sample_wav.name,
                "_status": mock_status,
            })
        except Exception:
            pass  # ffmpeg may be unavailable; we only assert the offload below

        assert seen.get("ident") is not None, "subprocess.run was never reached"
        assert seen["ident"] != main_ident, "ffmpeg subprocess ran on the event-loop thread"


class TestGuideFindings:
    """Bugs found while writing audio_ops.guide."""

    @pytest.mark.asyncio
    async def test_unc_path_is_refused_before_it_is_resolved(self, server, monkeypatch):
        # resolve() of \\host\share makes Windows sign in to that host.
        import os
        touched = []
        real_resolve, real_realpath = Path.resolve, os.path.realpath

        def spy_resolve(self, *a, **k):
            touched.append(str(self))
            return real_resolve(self, *a, **k)

        def spy_realpath(p, *a, **k):
            touched.append(str(p))
            return real_realpath(p, *a, **k)

        monkeypatch.setattr(Path, "resolve", spy_resolve)
        monkeypatch.setattr(os.path, "realpath", spy_realpath)
        for name in (r"\\evilhost\share\x.wav", "//evilhost/share/x.wav", r"\\?\UNC\evilhost\share\x.wav"):
            result = await server.info({"file": name})
            assert result["error_type"] == "SecurityError", name
        assert not [t for t in touched if "evilhost" in t]

    @pytest.mark.asyncio
    async def test_load_refuses_audio_the_request_would_drop(self, server, sample_wav, temp_storage, monkeypatch):
        import plugins.audio_ops.tools_library as library  # load() reads the limit there
        monkeypatch.setattr(library, "DEFAULT_MAX_AUDIO_SIZE_MB", 0.1)
        result = await server.load({"file": sample_wav.name})
        assert result["error_type"] == "FileTooLarge"
        result = await server.load({"file": sample_wav.name, "start_time": 0, "end_time": 4})
        assert result["error_type"] == "FileTooLarge"
        assert not list(temp_storage.glob(".audio_ops_segment_*"))

    @pytest.mark.asyncio
    async def test_dots_inside_a_name_are_not_traversal(self, server, sample_wav, temp_storage):
        sample_wav.rename(temp_storage / "take..2.wav")
        assert (await server.info({"file": "take..2.wav"}))["status"] == "success"
        assert (await server.list({"pattern": "take..*"}))["total_count"] == 1
        assert (await server.info({"file": "../take..2.wav"}))["error_type"] == "SecurityError"

    @pytest.mark.asyncio
    async def test_written_file_is_not_left_open(self, server, sample_wav, temp_storage):
        # pydub's export() returns the open file; on Windows it blocks deletion.
        result = await server.cut({"source_file": sample_wav.name, "dest_file": "part.wav",
                                   "start_time": 0, "end_time": 1})
        assert result["status"] == "success"
        (temp_storage / "part.wav").unlink()

    @pytest.mark.asyncio
    async def test_envelope_mix_syncs_rate_and_channels(self, server, temp_storage):
        from pydub.generators import Sine
        voice = Sine(440).to_audio_segment(duration=2000).set_frame_rate(24000).set_channels(1)
        music = Sine(220).to_audio_segment(duration=2000).set_frame_rate(44100).set_channels(2)
        voice.export(str(temp_storage / "voice.wav"), format="wav")
        music.export(str(temp_storage / "music.wav"), format="wav")
        result = await server.mix({
            "file1": "music.wav", "file2": "voice.wav", "dest_file": "out.wav",
            "envelope": [{"time": 0, "factor": 1}, {"time": 2, "factor": 1}],
        })
        assert result["status"] == "success"
        out = AudioSegment.from_file(str(temp_storage / "out.wav"))
        assert abs(len(out) - 2000) < 20

    @staticmethod
    def _fake_ffmpeg(monkeypatch, stderr):
        commands = []

        def fake_run(cmd, *args, **kwargs):
            commands.append(cmd)
            out = '{"format": {"duration": "5.0"}}' if cmd[0] == "ffprobe" else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=stderr)

        _ffmpeg_is(monkeypatch, fake_run)
        return commands

    @pytest.mark.asyncio
    async def test_compress_silence_encodes_for_the_dest_format(self, server, sample_wav, monkeypatch):
        commands = self._fake_ffmpeg(monkeypatch, "silence_start: 1.0\nsilence_end: 4.0 | silence_duration: 3.0\n")
        result = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "out.wav"})
        assert result["status"] == "success"
        assert "libmp3lame" not in commands[-2]  # the encode; the last call probes the result

        commands = self._fake_ffmpeg(monkeypatch, "")  # no silence: the file is re-encoded, not stream-copied
        result = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "out.mp3"})
        assert result["status"] == "success"
        assert "copy" not in commands[-1] and "libmp3lame" in commands[-1]

        result = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "out.txt"})
        assert result["error_type"] == "FormatError"

    @pytest.mark.asyncio
    async def test_compress_silence_without_a_duration_does_not_cut_the_tail(self, server, sample_wav, monkeypatch):
        def no_probe(cmd, *args, **kwargs):
            if cmd[0] == "ffprobe":
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
            return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="silence_start: 1.0\nsilence_end: 4.0\n")
        _ffmpeg_is(monkeypatch, no_probe)
        result = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "out.wav"})
        assert result["status"] == "error" and "duration" in result["error"]

    @pytest.mark.asyncio
    async def test_cli_compress_silence_writes_pcm_to_wav(self, sample_wav, temp_storage, monkeypatch):
        import argparse
        import plugins.audio_ops.__main__ as cli
        monkeypatch.setattr(cli, "_workdir_override", temp_storage)
        commands = self._fake_ffmpeg(monkeypatch, "silence_start: 1.0\nsilence_end: 4.0 | silence_duration: 3.0\n")
        args = argparse.Namespace(source=sample_wav.name, dest="out.wav", max_silence=1.0, threshold=-40, bitrate=192)
        await cli.cmd_compress_silence(args)
        encodes = [c for c in commands if c[0] == "ffmpeg" and "-filter_complex" in c]
        assert encodes and "libmp3lame" not in encodes[0]

    @pytest.mark.asyncio
    async def test_cli_reports_a_failing_ffmpeg(self, sample_wav, temp_storage, monkeypatch):
        import argparse
        import plugins.audio_ops.__main__ as cli
        monkeypatch.setattr(cli, "_workdir_override", temp_storage)
        monkeypatch.setattr(subprocess, "run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 1, stdout="", stderr="Invalid data"))
        detect = argparse.Namespace(file=sample_wav.name, threshold=-40, min_duration=0.5, json=True)
        assert await cli.cmd_detect_silence(detect) == 1
        compress = argparse.Namespace(source=sample_wav.name, dest="out.wav", max_silence=1.0, threshold=-40, bitrate=192)
        assert await cli.cmd_compress_silence(compress) == 1


def _limited_server(storage: Path, **settings) -> "AudioOpsServer":
    from plugins.audio_ops.server import AudioOpsServer
    config = MagicMock()
    config.storage_path = str(storage)
    for key in ("max_duration_seconds", "max_input_mb", "ffmpeg_timeout_seconds"):
        setattr(config, key, settings.get(key))
    return AudioOpsServer("audio_ops", MagicMock(), config)


def _pydub_starts_a_sleeper(storage: Path, monkeypatch) -> list:
    """Every program started is a sleeper instead, listed in the result; ``x.mp3`` is there to be decoded."""
    (storage / "x.mp3").write_bytes(b"ID3")
    real, started = subprocess.Popen, []

    def sleeper(cmd, *args, **options):
        started.append(real([sys.executable, "-c", "import time; time.sleep(60)"], *args, **options))
        return started[-1]

    monkeypatch.setattr(subprocess, "Popen", sleeper)
    return started


def _fake_run(monkeypatch, stderr="", returncode=0):
    commands = []

    def fake_run(cmd, *args, **kwargs):
        commands.append(cmd)
        out = '{"format": {"duration": "5.0"}}' if cmd[0] == "ffprobe" else ""
        return subprocess.CompletedProcess(cmd, returncode, stdout=out, stderr=stderr)

    _ffmpeg_is(monkeypatch, fake_run)
    return commands


class TestLimits:
    """max_duration_seconds, max_input_mb and ffmpeg_timeout_seconds (5 s sample_wav)."""

    def test_invalid_settings_mean_the_defaults(self, temp_storage):
        for bad in (None, "300", -1, 0, True, float("nan")):
            server = _limited_server(temp_storage, max_duration_seconds=bad, max_input_mb=bad, ffmpeg_timeout_seconds=bad)
            assert (server.max_duration_seconds, server.max_input_mb, server.ffmpeg_timeout_seconds) == (3600, 200, 300), bad
        server = _limited_server(temp_storage, max_duration_seconds=10, max_input_mb=1.5, ffmpeg_timeout_seconds=7)
        assert (server.max_duration_seconds, server.max_input_mb, server.ffmpeg_timeout_seconds) == (10, 1.5, 7)

    @pytest.mark.asyncio
    async def test_create_refuses_a_longer_result(self, temp_storage):
        server = _limited_server(temp_storage, max_duration_seconds=3)
        result = await server.create({"dest_file": "long.wav", "duration_ms": 4000})
        assert result["error_type"] == "TooLong"
        assert not (temp_storage / "long.wav").exists()
        assert (await server.create({"dest_file": "ok.wav", "duration_ms": 3000}))["status"] == "success"

    @pytest.mark.asyncio
    async def test_input_longer_than_the_limit_is_refused_and_decoded_only_to_it(self, temp_storage, sample_wav, monkeypatch):
        # A small FLAC of long silence would decode to far more PCM than its size.
        AudioSegment.silent(duration=5000, frame_rate=8000).export(str(temp_storage / "quiet.flac"), format="flac")
        real = AudioSegment.from_file
        durations = []

        def spy(*args, **kwargs):
            durations.append(kwargs.get("duration"))
            return real(*args, **kwargs)

        monkeypatch.setattr(AudioSegment, "from_file", spy)
        server = _limited_server(temp_storage, max_duration_seconds=3)
        for name in ("quiet.flac", sample_wav.name):
            assert (await server.info({"file": name}))["error_type"] == "TooLong", name
        cut = await server.cut({"source_file": sample_wav.name, "dest_file": "c.wav", "start_time": 0, "end_time": 1})
        assert cut["error_type"] == "TooLong" and not (temp_storage / "c.wav").exists()
        assert durations and set(durations) == {4}  # the limit plus one second
        server = _limited_server(temp_storage, max_duration_seconds=5)
        assert (await server.info({"file": sample_wav.name}))["status"] == "success"

    @pytest.mark.asyncio
    async def test_merge_stops_decoding_once_the_result_is_too_long(self, temp_storage, sample_wav, monkeypatch):
        server = _limited_server(temp_storage, max_duration_seconds=8)
        real = server._load_audio
        loaded = []

        async def counting(path):
            loaded.append(path)
            return await real(path)

        monkeypatch.setattr(server, "_load_audio", counting)
        result = await server.merge({"source_files": [sample_wav.name] * 3, "dest_file": "m.wav"})
        assert result["error_type"] == "TooLong" and len(loaded) == 2
        assert not (temp_storage / "m.wav").exists()
        # crossfades count: 5 + 5 - 4.5 = 5.5 s, within 6
        server = _limited_server(temp_storage, max_duration_seconds=6)
        result = await server.merge({"source_files": [sample_wav.name] * 2, "dest_file": "m.wav", "crossfade_ms": 4500})
        assert result["status"] == "success"

    @pytest.mark.asyncio
    async def test_encode_timeout_keeps_the_old_file_and_leaves_no_temp_files(self, temp_storage, sample_wav, monkeypatch):
        dest = temp_storage / "old.mp3"
        dest.write_bytes(b"previous take")

        def run_times_out(cmd, *args, **kwargs):
            raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))

        class PopenTimesOut:  # pydub's own encode, should it still run ffmpeg
            pid = -1

            def __init__(self, args, *rest, **kwargs):
                self.args, self.returncode = args, 0

            def communicate(self, input=None, timeout=None):
                if timeout is not None:
                    raise subprocess.TimeoutExpired(self.args, timeout)
                return b"", b""

            def kill(self):
                pass

        _ffmpeg_is(monkeypatch, run_times_out)
        monkeypatch.setattr(subprocess, "Popen", PopenTimesOut)
        server = _limited_server(temp_storage, ffmpeg_timeout_seconds=7)
        result = await server.volume({"source_file": sample_wav.name, "dest_file": "old.mp3", "gain_db": 3})
        assert result["error_type"] == "Timeout"
        assert dest.read_bytes() == b"previous take"
        assert sorted(p.name for p in temp_storage.iterdir()) == ["old.mp3", sample_wav.name]

    @pytest.mark.asyncio
    async def test_compress_silence_refuses_a_longer_result(self, temp_storage, sample_wav, monkeypatch):
        commands = _fake_run(monkeypatch, "silence_start: 1.0\nsilence_end: 4.0 | silence_duration: 3.0\n")
        server = _limited_server(temp_storage, max_duration_seconds=2)
        result = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "c.wav"})
        assert result["error_type"] == "TooLong"  # 1.5 s + 1.5 s kept
        assert not [c for c in commands if "-filter_complex" in c]

    @pytest.mark.asyncio
    async def test_input_above_the_limit_is_not_decoded(self, temp_storage, sample_wav, monkeypatch):
        decoded = []
        monkeypatch.setattr(AudioSegment, "from_file", lambda *a, **k: decoded.append(a))
        server = _limited_server(temp_storage, max_input_mb=0.1)  # sample_wav is 0.4 MB
        result = await server.info({"file": sample_wav.name})
        assert result["error_type"] == "FileTooLarge" and not decoded

    @pytest.mark.asyncio
    async def test_input_above_the_limit_never_reaches_ffmpeg(self, temp_storage, sample_wav, monkeypatch):
        commands = _fake_run(monkeypatch)
        server = _limited_server(temp_storage, max_input_mb=0.1)
        detect = await server.detect_silence({"source_file": sample_wav.name})
        compress = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "c.wav"})
        assert [detect["error_type"], compress["error_type"]] == ["FileTooLarge", "FileTooLarge"]
        assert commands == []

    @pytest.mark.asyncio
    async def test_ffmpeg_gets_the_timeout_and_its_expiry_is_an_error(self, temp_storage, sample_wav, monkeypatch):
        def fake_run(cmd, *args, **kwargs):
            raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

        _ffmpeg_is(monkeypatch, fake_run)
        server = _limited_server(temp_storage, ffmpeg_timeout_seconds=7)
        result = await server.detect_silence({"source_file": sample_wav.name})
        assert result["error_type"] == "Timeout" and "7 s" in result["error"]

    @pytest.mark.asyncio
    async def test_failed_copy_is_an_error(self, temp_storage, sample_wav, monkeypatch):
        _fake_run(monkeypatch, returncode=0)
        real = subprocess.run

        def copy_fails(cmd, *args, **kwargs):
            done = real(cmd, *args, **kwargs)
            return subprocess.CompletedProcess(cmd, 1 if "-filter_complex" not in cmd and "null" not in cmd else 0,
                                               stdout=done.stdout, stderr="disk full")

        _ffmpeg_is(monkeypatch, copy_fails)
        server = _limited_server(temp_storage)
        result = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "c.mp3"})
        assert result["error_type"] == "ProcessingError"

    @pytest.mark.asyncio
    async def test_pydub_ffmpeg_gets_the_timeout(self, temp_storage, monkeypatch):
        import time
        from plugins.audio_ops.ffmpeg import _PYDUB_TIMEOUT
        started, began = _pydub_starts_a_sleeper(temp_storage, monkeypatch), time.monotonic()
        server = _limited_server(temp_storage, ffmpeg_timeout_seconds=1)
        result = await server.info({"file": "x.mp3"})
        assert result["error_type"] == "Timeout", result
        assert started[0].returncode is not None and time.monotonic() - began < 40, "ffmpeg ran on"
        assert _PYDUB_TIMEOUT.get() is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("through", ["pydub", "the server"])
    async def test_a_cancelled_call_ends_ffmpeg(self, temp_storage, sample_wav, monkeypatch, through):
        """The thread that waits for it cannot be cancelled; without an end it waits ffmpeg_timeout_seconds."""
        import asyncio
        started = _pydub_starts_a_sleeper(temp_storage, monkeypatch)
        server = _limited_server(temp_storage)
        call = asyncio.ensure_future(server.info({"file": "x.mp3"}) if through == "pydub"
                                     else server.detect_silence({"source_file": sample_wav.name}))
        while not started:
            await asyncio.sleep(0.05)
        call.cancel()
        with pytest.raises(asyncio.CancelledError):
            await call
        started[0].wait(timeout=10)

    def test_only_this_plugin_s_pydub_runs_are_held(self, monkeypatch):
        from plugins.audio_ops import ffmpeg
        held = []
        monkeypatch.setattr(ffmpeg, "popen", lambda *a, **k: held.append(a) or MagicMock())
        monkeypatch.setattr(subprocess, "Popen", MagicMock())
        token = ffmpeg._PYDUB_TIMEOUT.set(5)
        try:
            ffmpeg._timed_popen(["ffmpeg"])
        finally:
            ffmpeg._PYDUB_TIMEOUT.reset(token)
        ffmpeg._timed_popen(["ffmpeg"])  # another user of pydub in this process
        assert held == [(["ffmpeg"],)]


class TestWriteAndListRobustness:
    """CLI writes through export_audio; replace retry on Windows; list and temps."""

    @pytest.mark.asyncio
    async def test_cli_failed_encode_keeps_the_old_file(self, sample_wav, temp_storage, monkeypatch):
        import argparse
        import plugins.audio_ops.__main__ as cli
        dest = temp_storage / "old.mp3"
        dest.write_bytes(b"previous take")
        commands = []

        def run(cmd, *args, **kwargs):
            commands.append(cmd)
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="encoder failed")

        class PopenFails:  # pydub's own encode, should it still run ffmpeg
            def __init__(self, args, *rest, **kwargs):
                self.args, self.returncode = args, 1

            def communicate(self, input=None, timeout=None):
                return b"", b"encoder failed"

        monkeypatch.setattr(cli, "_workdir_override", temp_storage)
        _ffmpeg_is(monkeypatch, run)
        monkeypatch.setattr(subprocess, "Popen", PopenFails)
        args = argparse.Namespace(source=sample_wav.name, dest="old.mp3", gain=3.0, normalize=False)
        assert await cli.cmd_volume(args) == 1
        assert dest.read_bytes() == b"previous take"
        assert sorted(p.name for p in temp_storage.iterdir()) == ["old.mp3", sample_wav.name]
        assert commands and "192k" in commands[0]

    @pytest.mark.skipif(os.name != "nt", reason="the retry is Windows-only")
    @pytest.mark.asyncio
    async def test_replace_is_retried_while_the_destination_is_held(self, server, temp_storage, monkeypatch):
        import plugins.audio_ops.ffmpeg as server_module  # _replace lives there
        real_replace, attempts = os.replace, []

        def held(src, dst):
            attempts.append(dst)
            if len(attempts) < 3:
                raise PermissionError(5, "Access is denied")
            return real_replace(src, dst)

        monkeypatch.setattr(server_module.os, "replace", held)
        monkeypatch.setattr(server_module.time, "sleep", lambda s: None)
        result = await server.create({"dest_file": "s.wav", "duration_ms": 100})
        assert result["status"] == "success" and len(attempts) == 3

        attempts.clear()
        def always_held(src, dst):
            attempts.append(dst)
            raise PermissionError(5, "Access is denied")

        monkeypatch.setattr(server_module.os, "replace", always_held)
        result = await server.create({"dest_file": "t.wav", "duration_ms": 100})
        assert result["status"] == "error" and len(attempts) == 5

    @pytest.mark.asyncio
    async def test_list_skips_export_temps_and_files_that_vanish(self, server, sample_wav, temp_storage, monkeypatch):
        import shutil
        shutil.copy(sample_wav, temp_storage / ".audio_ops_abc123.wav")
        shutil.copy(sample_wav, temp_storage / "gone.wav")
        real = server._load_audio

        async def vanishing(path):
            if path.name == "gone.wav":
                path.unlink()
                raise FileNotFoundError(path)
            return await real(path)

        monkeypatch.setattr(server, "_load_audio", vanishing)
        result = await server.list({})
        assert result["status"] == "success", result
        assert [f["name"] for f in result["files"]] == [sample_wav.name]


class TestDocAuditFindings:
    """Bugs found checking the guide against the code (15.10.2026)."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key, value", [("start_time", "soon"), ("end_time", "nan"), ("start_time", [1])])
    async def test_load_refuses_a_time_that_is_no_number_by_its_name(self, server, sample_wav, key, value):
        result = await server.load({"file": sample_wav.name, key: value})
        assert result["status"] == "error" and result["error_type"] == "ValidationError", result
        assert result["error"].startswith(f"{key} must be a number of seconds"), result

    @pytest.mark.asyncio
    @pytest.mark.parametrize("key, value", [("start_time", "nan"), ("end_time", "nan"), ("end_time", "later")])
    async def test_cut_refuses_a_time_that_is_no_number_by_its_name(self, server, sample_wav, key, value):
        params = {"source_file": sample_wav.name, "dest_file": "cut.wav", "start_time": 0.1, "end_time": 0.2}
        result = await server.cut({**params, key: value})
        assert result["status"] == "error" and result["error_type"] == "ValidationError", result
        assert result["error"].startswith(f"{key} must be a number of seconds"), result

    @pytest.mark.asyncio
    async def test_list_names_a_file_in_a_subfolder_by_its_path(self, server, sample_wav, temp_storage):
        import shutil
        (temp_storage / "voices").mkdir()
        shutil.copy(sample_wav, temp_storage / "voices" / "take1.wav")
        result = await server.list({"pattern": "voices/*.wav"})
        assert [f["name"] for f in result["files"]] == ["voices/take1.wav"]
        assert (await server.info({"file": result["files"][0]["name"]}))["status"] == "success"

    @pytest.mark.asyncio
    async def test_volume_reads_normalize_false_as_text_as_false(self, server, sample_wav):
        params = {"source_file": sample_wav.name, "dest_file": "out.wav"}
        result = await server.volume({**params, "normalize": "false"})
        assert result["error_type"] == "ValidationError", result  # nothing left to do
        result = await server.volume({**params, "normalize": "maybe"})
        assert result["error_type"] == "ValidationError" and "normalize" in result["error"]
        result = await server.volume({**params, "normalize": "true"})
        assert result["status"] == "success" and result["normalized"] is True

    @pytest.mark.asyncio
    async def test_compress_silence_keeps_the_old_file_when_ffmpeg_dies_mid_write(self, temp_storage, sample_wav, monkeypatch):
        dest = temp_storage / "old.wav"
        dest.write_bytes(b"previous take")

        def fake_run(cmd, *args, **kwargs):
            if "-filter_complex" in cmd:
                Path(cmd[-1]).write_bytes(b"half")  # ffmpeg had begun writing its output
                raise subprocess.TimeoutExpired(cmd, kwargs.get("timeout"))
            out = '{"format": {"duration": "5.0"}}' if cmd[0] == "ffprobe" else ""
            stderr = "silence_start: 1.0\nsilence_end: 4.0 | silence_duration: 3.0\n" if "null" in cmd else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=stderr)

        _ffmpeg_is(monkeypatch, fake_run)
        server = _limited_server(temp_storage)
        result = await server.compress_silence({"source_file": sample_wav.name, "dest_file": "old.wav"})
        assert result["error_type"] == "Timeout"
        assert dest.read_bytes() == b"previous take"
        assert sorted(p.name for p in temp_storage.iterdir()) == ["old.wav", sample_wav.name]

    @pytest.mark.asyncio
    async def test_cli_compress_silence_keeps_the_old_file_when_ffmpeg_fails_mid_write(self, sample_wav, temp_storage, monkeypatch):
        import argparse
        import plugins.audio_ops.__main__ as cli
        monkeypatch.setattr(cli, "_workdir_override", temp_storage)
        dest = temp_storage / "old.wav"
        dest.write_bytes(b"previous take")

        def fake_run(cmd, *args, **kwargs):
            if "-filter_complex" in cmd:
                Path(cmd[-1]).write_bytes(b"half")
                return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="No space left on device")
            out = '{"format": {"duration": "5.0"}}' if cmd[0] == "ffprobe" else ""
            stderr = "silence_start: 1.0\nsilence_end: 4.0 | silence_duration: 3.0\n" if "null" in cmd else ""
            return subprocess.CompletedProcess(cmd, 0, stdout=out, stderr=stderr)

        _ffmpeg_is(monkeypatch, fake_run)
        args = argparse.Namespace(source=sample_wav.name, dest="old.wav", max_silence=1.0, threshold=-40, bitrate=192)
        assert await cli.cmd_compress_silence(args) == 1
        assert dest.read_bytes() == b"previous take"
        assert sorted(p.name for p in temp_storage.iterdir()) == ["old.wav", sample_wav.name]


SILENCE_STDERR = ("silence_start: -0.0013\nsilence_end: 2.5 | silence_duration: 1e-05\n"
                  "silence_start: 3.25\nsilence_end: 9.0 | silence_duration: 5.75\n")


@pytest.mark.asyncio
async def test_detect_silence_reads_what_ffmpeg_prints(server, sample_wav, mock_status, monkeypatch):
    """A negative start was skipped, and the index pairing shifted every later segment."""
    monkeypatch.setattr(server, "_run", lambda cmd, *a, **k: subprocess.CompletedProcess(cmd, 0, "", SILENCE_STDERR))

    result = await server.detect_silence({"source_file": sample_wav.name, "_status": mock_status})

    assert result["silences"] == [{"start": 0.0, "end": 2.5, "duration": 1e-05},
                                  {"start": 3.25, "end": 9.0, "duration": 5.75}]


@pytest.mark.asyncio
async def test_compress_silence_reads_what_ffmpeg_prints(server, sample_wav, mock_status, monkeypatch):
    commands = []

    def run(cmd, *a, **k):
        commands.append(" ".join(map(str, cmd)))
        return subprocess.CompletedProcess(cmd, 0, '{"format": {"duration": "10"}}', SILENCE_STDERR)

    monkeypatch.setattr(server, "_run", run)

    await server.compress_silence({"source_file": sample_wav.name, "dest_file": "out.wav", "max_silence": 1.0,
                                   "_status": mock_status})

    cut = next(command for command in commands if "filter_complex" in command)
    assert "atrim=start=0.000:end=0.500" in cut, "the first silence starts at 0, not at -0.0013"
    assert "atrim=start=2.000:end=3.750" in cut, "the second silence pairs with its own end"
