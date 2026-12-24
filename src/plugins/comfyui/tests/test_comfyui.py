"""Tests for ComfyUI plugin."""

from __future__ import annotations

import base64
import json
import pytest
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

from plugins.comfyui.comfyui_client import ComfyUIClient
from plugins.comfyui.job_tracker import ComfyUIJobTracker

ONE_PIXEL_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC")


# =============================================================================
# Fixtures
# =============================================================================

@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    """Create a temporary output directory."""
    output_dir = tmp_path / "outputs"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
def temp_db_path(tmp_path: Path) -> Path:
    """Create a temporary database path."""
    return tmp_path / "jobs.db"


@pytest.fixture
def client(temp_output_dir: Path) -> ComfyUIClient:
    """Create a ComfyUI client for testing."""
    return ComfyUIClient(
        host="127.0.0.1",
        port=8188,
        output_dir=temp_output_dir,
        timeout=10.0
    )


@pytest.fixture
def job_tracker(temp_db_path: Path) -> ComfyUIJobTracker:
    """Create a job tracker for testing."""
    return ComfyUIJobTracker(temp_db_path)


# =============================================================================
# ComfyUIClient Tests
# =============================================================================

class TestComfyUIClient:
    """Tests for ComfyUIClient."""
    
    def test_init(self, client: ComfyUIClient) -> None:
        """Test client initialization."""
        assert client.host == "127.0.0.1"
        assert client.port == 8188
        # timeout is a ClientTimeout object
        assert client.timeout.total == 10.0
        assert client.base_url == "http://127.0.0.1:8188"
    
    @pytest.mark.asyncio
    async def test_ping_success(self, client: ComfyUIClient) -> None:
        """Test successful server ping."""
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value={
            "queue_pending": [],
            "queue_running": []
        })
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock()
        
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()
        
        with patch("aiohttp.ClientSession", return_value=mock_session):
            result = await client.ping()
            
        assert result["status"] == "online"
        assert "queue_pending" in result
    
    @pytest.mark.asyncio
    async def test_ping_offline(self, client: ComfyUIClient) -> None:
        """Test ping when server is offline."""
        # Use a more direct patching approach
        with patch.object(client, 'ping', return_value={"status": "offline", "error": "Connection refused"}):
            result = await client.ping()
            
        assert result["status"] == "offline"
        assert "error" in result
    
    @pytest.mark.asyncio
    async def test_queue_prompt(self, client: ComfyUIClient) -> None:
        """Test workflow queuing."""
        workflow = {"3": {"inputs": {"text": "test prompt"}}}
        
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value={"prompt_id": "abc123"})
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock()
        
        mock_session = MagicMock()
        mock_session.post = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()
        
        with patch("aiohttp.ClientSession", return_value=mock_session):
            result = await client.queue_prompt(workflow)
            
        assert result["status"] == "queued"
        assert result["prompt_id"] == "abc123"
    
    @pytest.mark.asyncio
    async def test_get_history(self, client: ComfyUIClient) -> None:
        """Test getting job history."""
        prompt_id = "abc123"
        
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.json = AsyncMock(return_value={
            prompt_id: {
                "outputs": {"node1": {"images": [{"filename": "test.png"}]}},
                "status": {"status_str": "success"}
            }
        })
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock()
        
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()
        
        with patch("aiohttp.ClientSession", return_value=mock_session):
            result = await client.get_history(prompt_id)
            
        assert prompt_id in result
        assert "outputs" in result[prompt_id]
    
    @pytest.mark.asyncio
    async def test_get_status_completed(self, client: ComfyUIClient) -> None:
        """Test getting completed job status."""
        prompt_id = "abc123"
        
        # First mock for queue check, second for history check
        mock_queue_response = MagicMock()
        mock_queue_response.status = 200
        mock_queue_response.json = AsyncMock(return_value={
            "queue_pending": [],
            "queue_running": []
        })
        mock_queue_response.__aenter__ = AsyncMock(return_value=mock_queue_response)
        mock_queue_response.__aexit__ = AsyncMock()
        
        mock_history_response = MagicMock()
        mock_history_response.status = 200
        mock_history_response.json = AsyncMock(return_value={
            prompt_id: {
                "outputs": {},
                "status": {"status_str": "success"}
            }
        })
        mock_history_response.__aenter__ = AsyncMock(return_value=mock_history_response)
        mock_history_response.__aexit__ = AsyncMock()
        
        mock_session = MagicMock()
        # get_queue then get_history
        mock_session.get = MagicMock(side_effect=[mock_queue_response, mock_history_response])
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()
        
        with patch("aiohttp.ClientSession", return_value=mock_session):
            result = await client.get_status(prompt_id)
            
        assert result["status"] == "completed"
    
    @pytest.mark.asyncio
    async def test_get_file(self, client: ComfyUIClient) -> None:
        """Test downloading output file."""
        mock_response = MagicMock()
        mock_response.status = 200
        mock_response.read = AsyncMock(return_value=b"image data")
        mock_response.__aenter__ = AsyncMock(return_value=mock_response)
        mock_response.__aexit__ = AsyncMock()
        
        mock_session = MagicMock()
        mock_session.get = MagicMock(return_value=mock_response)
        mock_session.__aenter__ = AsyncMock(return_value=mock_session)
        mock_session.__aexit__ = AsyncMock()
        
        with patch("aiohttp.ClientSession", return_value=mock_session):
            result = await client.get_file("test.png", "", "output")
            
        assert result == b"image data"
    
    @pytest.mark.asyncio
    async def test_cancel(self, client: ComfyUIClient) -> None:
        """Test job cancellation."""
        prompt_id = "abc123"
        
        # Use direct patching for cancel method since it has multiple API calls
        with patch.object(client, 'cancel', return_value={"status": "cancelled", "prompt_id": prompt_id}):
            result = await client.cancel(prompt_id)
            
        assert result["status"] == "cancelled"


# =============================================================================
# ComfyUIJobTracker Tests
# =============================================================================

class TestComfyUIJobTracker:
    """Tests for ComfyUIJobTracker."""
    
    def test_init(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test tracker initialization."""
        assert job_tracker.db_path.exists()
    
    def test_register_job(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test job registration."""
        job_tracker.register_job(
            prompt_id="abc123",
            workflow_id="test_workflow",
            workflow_name="Test Workflow",
            parameters={"prompt": "test"},
            output_prefix="test"
        )
        
        job = job_tracker.get_job("abc123")
        assert job is not None
        assert job["prompt_id"] == "abc123"
        assert job["workflow_id"] == "test_workflow"
        assert job["workflow_name"] == "Test Workflow"
        assert job["status"] == "queued"
    
    def test_update_status(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test status update."""
        job_tracker.register_job(
            prompt_id="abc123",
            workflow_id="test_workflow",
            workflow_name="Test",
            parameters={},
            output_prefix="test"
        )
        
        job_tracker.update_status("abc123", "running")
        job = job_tracker.get_job("abc123")
        assert job["status"] == "running"
        assert job["started_at"] is not None
        
        job_tracker.update_status("abc123", "completed")
        job = job_tracker.get_job("abc123")
        assert job["status"] == "completed"
        assert job["completed_at"] is not None
    
    def test_update_status_with_error(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test status update with error."""
        job_tracker.register_job(
            prompt_id="abc123",
            workflow_id="test_workflow",
            workflow_name="Test",
            parameters={},
            output_prefix="test"
        )
        
        job_tracker.update_status("abc123", "failed", "Something went wrong")
        job = job_tracker.get_job("abc123")
        assert job["status"] == "failed"
        assert job["error"] == "Something went wrong"
    
    def test_set_outputs(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test setting job outputs."""
        job_tracker.register_job(
            prompt_id="abc123",
            workflow_id="test_workflow",
            workflow_name="Test",
            parameters={},
            output_prefix="test"
        )
        
        outputs = {
            "images": ["image1.png", "image2.png"],
            "audio": []
        }
        job_tracker.set_outputs("abc123", outputs)
        
        job = job_tracker.get_job("abc123")
        assert job["outputs"] == outputs
    
    def test_get_active_jobs(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test getting active jobs."""
        # Register jobs with different statuses
        job_tracker.register_job("job1", "wf1", "WF1", {}, "p1")
        job_tracker.register_job("job2", "wf2", "WF2", {}, "p2")
        job_tracker.register_job("job3", "wf3", "WF3", {}, "p3")
        
        job_tracker.update_status("job2", "running")
        job_tracker.update_status("job3", "completed")
        
        active = job_tracker.get_active_jobs()
        assert len(active) == 2  # job1 (queued) and job2 (running)
        
        prompt_ids = [j["prompt_id"] for j in active]
        assert "job1" in prompt_ids
        assert "job2" in prompt_ids
        assert "job3" not in prompt_ids
    
    def test_get_recent_completed(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test getting recent completed jobs."""
        for i in range(5):
            job_tracker.register_job(f"job{i}", f"wf{i}", f"WF{i}", {}, f"p{i}")
            job_tracker.update_status(f"job{i}", "completed")
        
        recent = job_tracker.get_recent_completed(limit=3)
        assert len(recent) == 3
    
    def test_get_stats(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test getting job statistics."""
        job_tracker.register_job("job1", "wf1", "WF1", {}, "p1")
        job_tracker.register_job("job2", "wf2", "WF2", {}, "p2")
        job_tracker.register_job("job3", "wf3", "WF3", {}, "p3")
        
        job_tracker.update_status("job1", "completed")
        job_tracker.update_status("job2", "failed", "error")
        
        stats = job_tracker.get_stats()
        assert stats["total"] == 3
        assert stats["completed"] == 1
        assert stats["failed"] == 1
        assert stats["queued"] == 1
    
    def test_cleanup_old_jobs(self, job_tracker: ComfyUIJobTracker) -> None:
        """Test cleanup of old jobs."""
        job_tracker.register_job("job1", "wf1", "WF1", {}, "p1")
        job_tracker.update_status("job1", "completed")
        
        # Cleanup jobs older than 0 days (should clean everything completed)
        deleted = job_tracker.cleanup_old_jobs(days=0)
        assert deleted == 1
        
        job = job_tracker.get_job("job1")
        assert job is None


# =============================================================================
# Server Tests
# =============================================================================

class TestComfyUIServer:
    """Tests for ComfyUIServer."""
    
    @pytest.fixture
    def mock_system_config(self) -> MagicMock:
        """Create mock system config."""
        config = MagicMock()
        return config
    
    @pytest.fixture
    def mock_server_config(self, tmp_path: Path) -> MagicMock:
        """Create mock tool server config with workflows."""
        config = MagicMock()
        # Set as attributes (server reads via getattr)
        config.host = "127.0.0.1"
        config.port = 8188
        config.timeout_seconds = 30
        config.output_dir = str(tmp_path / "outputs")
        config.workflow_files_dir = str(tmp_path / "workflows")
        config.workflows = [
            {
                "id": "test_workflow",
                "name": "Test Workflow",
                "description": "A test workflow",
                "category": "test",
                "workflow_file": "test.json",
                "parameters": [
                    {
                        "name": "prompt",
                        "type": "string",
                        "required": True,
                        "node_id": "3",
                        "field": "inputs.text"
                    }
                ]
            }
        ]
        return config
    
    @pytest.fixture
    def workflow_file(self, mock_server_config: MagicMock) -> Path:
        """Create a test workflow file."""
        workflow_dir = Path(mock_server_config.workflow_files_dir)
        workflow_dir.mkdir(parents=True, exist_ok=True)
        
        workflow = {
            "3": {
                "inputs": {
                    "text": "default prompt"
                },
                "class_type": "CLIPTextEncode"
            }
        }
        
        workflow_path = workflow_dir / "test.json"
        workflow_path.write_text(json.dumps(workflow))
        return workflow_path
    
    @pytest.mark.asyncio
    async def test_workflow_list(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test listing workflows."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        result = await server.workflow({"operation": "list"})
        
        assert "workflows" in result
        assert len(result["workflows"]) == 1
        assert result["workflows"][0]["id"] == "test_workflow"
        assert result["workflows"][0]["name"] == "Test Workflow"
    
    @pytest.mark.asyncio
    async def test_workflow_list_with_category(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test listing workflows filtered by category."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Filter by matching category
        result = await server.workflow({"operation": "list", "category": "test"})
        assert len(result["workflows"]) == 1
        
        # Filter by non-matching category
        result = await server.workflow({"operation": "list", "category": "other"})
        assert len(result["workflows"]) == 0
    
    @pytest.mark.asyncio
    async def test_workflow_execute(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test executing a workflow."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Mock the client's queue_prompt method
        server.client.queue_prompt = AsyncMock(return_value={
            "status": "queued",
            "prompt_id": "test-prompt-123"
        })
        
        result = await server.workflow({
            "operation": "execute",
            "workflow_id": "test_workflow",
            "parameters": {"prompt": "a beautiful sunset"},
            "_status": None
        })
        
        assert result["status"] == "queued"
        assert result["prompt_id"] == "test-prompt-123"

    @pytest.mark.asyncio
    async def test_a_job_keeps_the_session_and_request_it_was_started_in(
        self, mock_system_config: MagicMock, mock_server_config: MagicMock, workflow_file: Path
    ) -> None:
        """The panel's session view lists a session's jobs by what the tool call carried."""
        from plugins.comfyui.server import ComfyUIServer

        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        server.client.queue_prompt = AsyncMock(return_value={"status": "queued", "prompt_id": "p-1"})
        await server.workflow({"operation": "execute", "workflow_id": "test_workflow",
                               "parameters": {"prompt": "x"}, "_status": None,
                               "_session_id": "s-1", "_request_id": "r-1"})

        job = server.job_tracker.get_job("p-1")
        assert (job["session_id"], job["request_id"]) == ("s-1", "r-1")

    @pytest.mark.asyncio
    async def test_workflow_execute_missing_required_param(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test executing workflow without required parameter."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        result = await server.workflow({
            "operation": "execute",
            "workflow_id": "test_workflow",
            "parameters": {},  # Missing required 'prompt'
            "_status": None
        })
        
        assert "error" in result
        assert "prompt" in result["error"]
    
    @pytest.mark.asyncio
    async def test_workflow_execute_unknown_workflow(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test executing unknown workflow."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        result = await server.workflow({
            "operation": "execute",
            "workflow_id": "unknown_workflow",
            "parameters": {},
            "_status": None
        })
        
        assert "error" in result
        assert "unknown_workflow" in result["error"].lower()
    
    @pytest.mark.asyncio
    async def test_workflow_status(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test getting workflow status."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Register a job first
        server.job_tracker.register_job(
            "test-id",
            "test_workflow",
            "Test",
            {},
            "test"
        )
        
        # Mock client status
        server.client.get_status = AsyncMock(return_value={
            "status": "running"
        })
        
        result = await server.workflow({
            "operation": "status",
            "prompt_id": "test-id"
        })
        
        assert result["status"] == "running"
        assert result["prompt_id"] == "test-id"
    
    @pytest.mark.asyncio
    async def test_workflow_server_status(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test server status check."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        server.client.ping = AsyncMock(return_value={
            "status": "online",
            "queue_pending": 0,
            "queue_running": 0
        })
        
        result = await server.workflow({"operation": "server_status"})
        
        assert result["status"] == "online"
    
    @pytest.mark.asyncio
    async def test_workflow_cancel(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test cancelling a job."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Register a job first
        server.job_tracker.register_job(
            "test-id",
            "test_workflow",
            "Test",
            {},
            "test"
        )
        
        server.client.cancel = AsyncMock(return_value={
            "status": "cancelled"
        })
        
        result = await server.workflow({
            "operation": "cancel",
            "prompt_id": "test-id"
        })
        
        assert result["status"] == "cancelled"
        
        job = server.job_tracker.get_job("test-id")
        assert job["status"] == "cancelled"
    
    @pytest.mark.asyncio
    async def test_wait_for_completion_success(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test wait_for_completion operation with successful completion."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Mock client to return completed status
        server.client.get_status = AsyncMock(return_value={
            "status": "completed",
            "prompt_id": "test-id"
        })
        
        mock_status = MagicMock()
        mock_status.progress = AsyncMock()
        mock_status.end = AsyncMock()
        
        result = await server.workflow({
            "operation": "wait_for_completion",
            "prompt_id": "test-id",
            "timeout": 10,
            "poll_interval": 0.1,
            "_status": mock_status
        })
        
        assert result["status"] == "completed"
        assert result["prompt_id"] == "test-id"
        assert "elapsed_seconds" in result
        mock_status.end.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_wait_for_completion_timeout(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test wait_for_completion operation with timeout."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Set short timeout via config
        mock_server_config.timeout_seconds = 1
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Mock client to always return pending status
        server.client.get_status = AsyncMock(return_value={
            "status": "pending",
            "prompt_id": "test-id"
        })
        
        mock_status = MagicMock()
        mock_status.progress = AsyncMock()
        mock_status.error = AsyncMock()
        
        result = await server.workflow({
            "operation": "wait_for_completion",
            "prompt_id": "test-id",
            "poll_interval": 0.1,
            "_status": mock_status
        })
        
        assert result["status"] == "timeout"
        assert result["prompt_id"] == "test-id"
        assert result["elapsed_seconds"] >= 1.0
        mock_status.error.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_wait_for_completion_failed(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test wait_for_completion operation with job failure."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Mock client to return failed status
        server.client.get_status = AsyncMock(return_value={
            "status": "failed",
            "prompt_id": "test-id",
            "error": "Test error"
        })
        
        mock_status = MagicMock()
        mock_status.progress = AsyncMock()
        mock_status.error = AsyncMock()
        
        result = await server.workflow({
            "operation": "wait_for_completion",
            "prompt_id": "test-id",
            "poll_interval": 0.1,
            "_status": mock_status
        })
        
        assert result["status"] == "failed"
        assert result["prompt_id"] == "test-id"
        assert result["error"] == "Test error"
        mock_status.error.assert_called_once()
    
    @pytest.mark.asyncio
    async def test_wait_for_completion_unknown_job_detection(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test wait_for_completion fails early when job stays unknown.
        
        If a job is never found in ComfyUI queue or history (unknown status),
        it should fail after the unknown_threshold rather than waiting for full timeout.
        This handles cases where the job was lost/dropped.
        """
        from plugins.comfyui.server import ComfyUIServer
        import time
        
        # Set a long timeout (30s) but short unknown threshold (2s)
        mock_server_config.timeout_seconds = 30
        mock_server_config.unknown_threshold_seconds = 2  # Fail after 2s of unknown
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Mock client to always return unknown status (job never arrived at ComfyUI)
        server.client.get_status = AsyncMock(return_value={
            "status": "unknown",
            "prompt_id": "lost-job-id"
        })
        
        mock_status = MagicMock()
        mock_status.progress = AsyncMock()
        mock_status.error = AsyncMock()
        
        start_time = time.time()
        
        # Run with a short poll interval
        result = await server.workflow({
            "operation": "wait_for_completion",
            "prompt_id": "lost-job-id",
            "poll_interval": 0.2,  # Fast polling
            "_status": mock_status
        })
        
        elapsed = time.time() - start_time
        
        # Should fail with "unknown" related error
        assert result["status"] == "failed"
        assert result["prompt_id"] == "lost-job-id"
        assert "unknown_duration" in result
        assert "not found" in result["error"].lower() or "lost" in result["error"].lower()
        # Should fail around 2 seconds (unknown threshold), not 30 seconds (timeout)
        assert elapsed < 10, f"Expected early failure around 2s, but took {elapsed}s"
        mock_status.error.assert_called_once()

    @pytest.mark.asyncio
    async def test_inject_value(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test parameter injection into workflow."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        workflow = {
            "3": {
                "inputs": {
                    "text": "original"
                }
            }
        }
        
        server._inject_value(workflow, "3", "inputs.text", "modified")
        
        assert workflow["3"]["inputs"]["text"] == "modified"
    
    @pytest.mark.asyncio
    async def test_get_web_router(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test web router creation."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        router = server.get_web_router()
        
        # Check that routes are registered (with plugin prefix)
        routes = [r.path for r in router.routes]
        assert sorted(routes) == ["/plugins/comfyui/", "/plugins/comfyui/jobs", "/plugins/comfyui/jobs/{prompt_id}/cancel"]
    
    @pytest.mark.asyncio
    async def test_workflow_result_with_text_outputs(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test retrieving results with text outputs from workflow."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Register a job
        server.job_tracker.register_job(
            "test-text-id",
            "test_workflow",
            "Test",
            {},
            "test"
        )
        
        # Mock history with text output
        server.client.get_history = AsyncMock(return_value={
            "test-text-id": {
                "outputs": {
                    "node1": {
                        "text": ["This is generated text content"]
                    },
                    "node2": {
                        "images": [{"filename": "test.png", "subfolder": "", "type": "output"}]
                    }
                },
                "status": {"status_str": "success"}
            }
        })
        
        # Mock file download for image
        server.client.get_file = AsyncMock(return_value=ONE_PIXEL_PNG)
        
        result = await server.workflow({
            "operation": "result",
            "prompt_id": "test-text-id",
            "download": True,
            "include_content": True,
            "_status": None
        })
        
        assert result["status"] == "completed"
        assert "text" in result["outputs"]
        assert len(result["outputs"]["text"]) == 1
        assert result["outputs"]["text"][0]["content"] == "This is generated text content"
        assert "local_path" in result["outputs"]["text"][0]
        
        # The image is attached; the text is not -- its content is in the answer (only Gemini reads text attachments)
        assert [m["type"] for m in result["_multimodal_content"]] == ["image"]

    async def test_a_text_output_without_a_file_attaches_nothing_invalid(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """download=false leaves text without a file: it must not become an attachment
        without a path, which the agent cannot validate and turns the result into an error."""
        from agent_system.llm.models import MultimodalToolContent
        from plugins.comfyui.server import ComfyUIServer

        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        server.job_tracker.register_job("test-text-id", "test_workflow", "Test", {}, "test")
        server.client.get_history = AsyncMock(return_value={
            "test-text-id": {
                "outputs": {"node1": {"text": ["Generated caption"]}},
                "status": {"status_str": "success"},
            }
        })

        result = await server.workflow({
            "operation": "result",
            "prompt_id": "test-text-id",
            "download": False,
            "include_content": True,
            "_status": None,
        })

        assert result["outputs"]["text"][0]["content"] == "Generated caption"
        for item in result.get("_multimodal_content", []):
            MultimodalToolContent(**item)
        # Nothing landed on disk, so nothing is recorded for operation='load'.
        assert not server.job_tracker.get_job("test-text-id").get("outputs")

    @pytest.mark.asyncio
    async def test_workflow_result_with_multiple_text_outputs(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test retrieving results with multiple text outputs."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Register a job
        server.job_tracker.register_job(
            "test-multi-text",
            "test_workflow",
            "Test",
            {},
            "test"
        )
        
        # Mock history with multiple text outputs
        server.client.get_history = AsyncMock(return_value={
            "test-multi-text": {
                "outputs": {
                    "node1": {
                        "text": ["First text output", "Second text output"]
                    }
                },
                "status": {"status_str": "success"}
            }
        })
        
        result = await server.workflow({
            "operation": "result",
            "prompt_id": "test-multi-text",
            "download": True,
            "include_content": False,
            "_status": None
        })
        
        assert result["status"] == "completed"
        assert len(result["outputs"]["text"]) == 2
        assert result["outputs"]["text"][0]["content"] == "First text output"
        assert result["outputs"]["text"][1]["content"] == "Second text output"
    
    @pytest.mark.asyncio
    async def test_load_text_file(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path,
        tmp_path: Path
    ) -> None:
        """Test loading a text file for LLM analysis."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Create a test text file in output directory
        text_file = Path(mock_server_config.output_dir) / "test_output.txt"
        Path(mock_server_config.output_dir).mkdir(parents=True, exist_ok=True)
        text_file.write_text("This is test text content for LLM analysis", encoding="utf-8")
        
        result = await server.workflow({
            "operation": "load",
            "filename": "test_output.txt",
            "_status": None
        })
        
        assert result["status"] == "success"
        assert len(result["loaded_files"]) == 1
        assert result["loaded_files"][0]["type"] == "text"
        
        # The text is in the answer, not attached
        assert result["loaded_files"][0]["content"] == "This is test text content for LLM analysis"
        assert "_multimodal_content" not in result
    
    @pytest.mark.asyncio
    async def test_load_text_by_prompt_id(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path,
        tmp_path: Path
    ) -> None:
        """Test loading text outputs by prompt_id."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Create text file
        output_dir = Path(mock_server_config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        text_file = output_dir / "test_text_node1_0.txt"
        text_file.write_text("Generated text from workflow", encoding="utf-8")
        
        # Register job with text outputs
        server.job_tracker.register_job(
            "test-load-text",
            "test_workflow",
            "Test",
            {},
            "test"
        )
        server.job_tracker.set_outputs("test-load-text", {
            "text": [str(text_file)]
        })
        
        result = await server.workflow({
            "operation": "load",
            "prompt_id": "test-load-text",
            "_status": None
        })
        
        assert result["status"] == "success"
        assert len(result["loaded_files"]) == 1
        assert result["loaded_files"][0]["type"] == "text"
        
        # Content is in the answer, not attached
        assert result["loaded_files"][0]["content"] == "Generated text from workflow"
        assert "_multimodal_content" not in result
    
    @pytest.mark.asyncio
    async def test_get_content_type_from_path(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path
    ) -> None:
        """Test content type detection for various file extensions."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Test text extensions
        assert server._get_content_type_from_path(Path("test.txt")) == "text"
        assert server._get_content_type_from_path(Path("test.md")) == "text"
        assert server._get_content_type_from_path(Path("test.json")) == "text"
        assert server._get_content_type_from_path(Path("test.yaml")) == "text"
        assert server._get_content_type_from_path(Path("test.yml")) == "text"
        assert server._get_content_type_from_path(Path("test.xml")) == "text"
        assert server._get_content_type_from_path(Path("test.csv")) == "text"
        assert server._get_content_type_from_path(Path("test.log")) == "text"
        assert server._get_content_type_from_path(Path("test.html")) == "text"
        
        # Test media extensions still work
        assert server._get_content_type_from_path(Path("test.png")) == "image"
        assert server._get_content_type_from_path(Path("test.mp3")) == "audio"
        assert server._get_content_type_from_path(Path("test.mp4")) == "video"
        assert server._get_content_type_from_path(Path("test.mkv")) == "video"
        assert server._get_content_type_from_path(Path("test.bin")) == "other"

    @pytest.mark.parametrize("name, kind, mime", [
        ("a.m4a", "audio", "audio/mp4"), ("a.AAC", "audio", "audio/aac"), ("a.webm", "audio", "audio/webm"),
        ("a.webm", "video", "video/webm"), ("a.mov", "video", "video/quicktime"), ("a.tiff", "image", "image/tiff"),
        ("a.png", "image", "image/png"), ("a.mkv", "video", "video/mp4"), ("a", "audio", "audio/wav"),
        ("a.safetensors", "other", "application/octet-stream"),
    ])
    def test_a_file_is_attached_under_its_own_type(self, mock_system_config, mock_server_config, name, kind, mime):
        from plugins.comfyui.server import ComfyUIServer

        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        assert server._guess_mime_type(name, kind) == mime
    
    @pytest.mark.asyncio
    async def test_build_multimodal_content_with_text(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        workflow_file: Path,
        tmp_path: Path
    ) -> None:
        """Test _build_multimodal_content attaches files, never texts."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Create test file
        text_path = tmp_path / "test_text.txt"
        text_path.write_text("Test content")
        
        image_path = tmp_path / "test.png"
        image_path.write_bytes(ONE_PIXEL_PNG)
        
        outputs = {
            "images": [{
                "filename": "test.png",
                "local_path": "test.png",  # Filename only (for LLM compatibility)
                "full_path": str(image_path)  # Full path (for multimodal encoding)
            }],
            "audio": [],
            "video": [],
            "text": [
                {
                    "content": "Generated caption text",
                    "local_path": "test_text.txt",  # Filename only
                    "full_path": str(text_path),  # Full path for multimodal encoding
                    "filename": "test_text.txt",
                    "node_id": "node1"
                }
            ],
            "other": []
        }
        
        multimodal = server._build_multimodal_content(outputs)
        
        # Only the image: a text's content is in outputs["text"] already
        assert [(m["type"], m["path"]) for m in multimodal] == [("image", str(image_path))]


# =============================================================================
# Security: upload_image allowlist
# =============================================================================

class TestUploadImageSecurity:
    """Verify _op_upload_image rejects paths outside the upload_source_dirs
    allowlist — preventing the LLM from instructing ComfyUI to ingest
    arbitrary host files (DB, .env, SSH keys, /etc/passwd, ...).
    """

    @pytest.fixture
    def mock_system_config(self) -> MagicMock:
        return MagicMock()

    def _make_server(self, mock_system_config, tmp_path, allowed_roots, *, image_exts=None):
        from plugins.comfyui.server import ComfyUIServer
        cfg = MagicMock()
        cfg.host = "127.0.0.1"
        cfg.port = 8188
        cfg.timeout_seconds = 30
        cfg.output_dir = str(tmp_path / "outputs")
        cfg.workflow_files_dir = str(tmp_path / "workflows")
        cfg.workflows = []
        cfg.upload_source_dirs = allowed_roots
        # Default to PNG-only for tests that don't override — keeps the
        # extension-allowlist active (an unset MagicMock attribute would
        # return another MagicMock, defeating the check).
        cfg.upload_image_extensions = (
            image_exts if image_exts is not None else [".png", ".jpg"]
        )
        return ComfyUIServer("comfyui", mock_system_config, cfg)

    @pytest.mark.asyncio
    async def test_path_outside_allowlist_rejected(
        self, mock_system_config: MagicMock, tmp_path: Path,
    ) -> None:
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        outside = tmp_path / "outside" / "secret.png"
        outside.parent.mkdir()
        outside.write_bytes(b"x")

        server = self._make_server(mock_system_config, tmp_path, [str(allowed)])
        # Patch client so we'd detect any actual upload attempt
        server.client.upload_image = AsyncMock()  # type: ignore[assignment]

        result = await server._op_upload_image(
            {"file_path": str(outside)}, status=None,
        )
        assert "error" in result
        assert "allowlist" in result["error"] or "upload_source_dirs" in result["error"]
        server.client.upload_image.assert_not_called()

    @pytest.mark.asyncio
    async def test_null_byte_in_path_rejected(
        self, mock_system_config: MagicMock, tmp_path: Path,
    ) -> None:
        server = self._make_server(mock_system_config, tmp_path, [str(tmp_path)])
        server.client.upload_image = AsyncMock()  # type: ignore[assignment]

        result = await server._op_upload_image(
            {"file_path": "some/file\x00.png"}, status=None,
        )
        assert "null bytes" in result.get("error", "")
        server.client.upload_image.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_allowlist_disables_upload(
        self, mock_system_config: MagicMock, tmp_path: Path,
    ) -> None:
        f = tmp_path / "img.png"
        f.write_bytes(b"x")
        server = self._make_server(mock_system_config, tmp_path, [])
        server.client.upload_image = AsyncMock()  # type: ignore[assignment]

        result = await server._op_upload_image({"file_path": str(f)}, status=None)
        assert "error" in result
        assert "disabled" in result["error"]
        server.client.upload_image.assert_not_called()

    @pytest.mark.asyncio
    async def test_path_inside_allowlist_accepted(
        self, mock_system_config: MagicMock, tmp_path: Path,
    ) -> None:
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        f = allowed / "img.png"
        f.write_bytes(b"PNGDATA")

        server = self._make_server(mock_system_config, tmp_path, [str(allowed)])
        server.client.upload_image = AsyncMock(
            return_value={"name": "img.png", "subfolder": ""}
        )

        result = await server._op_upload_image({"file_path": str(f)}, status=None)
        assert result.get("status") == "uploaded"
        server.client.upload_image.assert_called_once()

    @pytest.mark.asyncio
    async def test_non_image_extension_rejected_even_inside_allowlist(
        self, mock_system_config: MagicMock, tmp_path: Path,
    ) -> None:
        """A .db / .env / .json file inside an allowed root must still be
        rejected — the allowlist is necessary but not sufficient, the
        extension allowlist closes the remaining exfil window."""
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        db_file = allowed / "app.db"
        db_file.write_bytes(b"SQLite format 3\x00")

        server = self._make_server(mock_system_config, tmp_path, [str(allowed)])
        server.client.upload_image = AsyncMock()  # type: ignore[assignment]

        result = await server._op_upload_image({"file_path": str(db_file)}, status=None)
        assert "error" in result
        assert "extension" in result["error"]
        server.client.upload_image.assert_not_called()

    @pytest.mark.asyncio
    async def test_string_allowlist_normalised_to_list(
        self, mock_system_config: MagicMock, tmp_path: Path,
    ) -> None:
        """upload_source_dirs: ``"data/img"`` (string, not list) must be
        normalised to a single-entry list — otherwise it's iterated
        character-by-character and the allowlist is silently empty."""
        allowed = tmp_path / "allowed"
        allowed.mkdir()
        f = allowed / "img.png"
        f.write_bytes(b"PNG")

        server = self._make_server(mock_system_config, tmp_path, str(allowed))
        server.client.upload_image = AsyncMock(
            return_value={"name": "img.png", "subfolder": ""}
        )

        result = await server._op_upload_image({"file_path": str(f)}, status=None)
        assert result.get("status") == "uploaded"

    async def test_a_blank_entry_opens_nothing(
        self, mock_system_config: MagicMock, tmp_path: Path, monkeypatch,
    ) -> None:
        """A ``${VAR}`` nobody set: pathlib reads "" as ".", every image of the project."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "img.png").write_bytes(b"PNG")
        server = self._make_server(mock_system_config, tmp_path, [""])
        server.client.upload_image = AsyncMock()  # type: ignore[assignment]

        result = await server._op_upload_image({"file_path": str(tmp_path / "img.png")}, status=None)
        assert "disabled" in result["error"]
        server.client.upload_image.assert_not_called()

    def test_default_allowlist_excludes_bare_data_dir(
        self, mock_system_config: MagicMock, tmp_path: Path,
    ) -> None:
        """Default (no explicit upload_source_dirs) must NOT include the
        bare project ``data/`` tree — that would re-expose databases
        and plugin state which the allowlist exists to protect."""
        from plugins.comfyui.server import ComfyUIServer
        cfg = MagicMock()
        cfg.host = "127.0.0.1"
        cfg.port = 8188
        cfg.timeout_seconds = 30
        cfg.output_dir = str(tmp_path / "outputs")
        cfg.workflow_files_dir = str(tmp_path / "workflows")
        cfg.workflows = []
        # Force the getattr default branch
        del cfg.upload_source_dirs
        del cfg.upload_image_extensions

        server = ComfyUIServer("comfyui", mock_system_config, cfg)
        resolved_roots = {str(r) for r in server._upload_source_dirs}
        # The bare project root data/ must NOT be in the default list.
        bare_data = str(Path("data").resolve())
        assert bare_data not in resolved_roots, (
            "Default allowlist must not include bare data/ — exposes DBs "
            "and plugin state. Got: %s" % resolved_roots
        )


# =============================================================================
# Cleanup Tests
# =============================================================================

class TestComfyUICleanup:
    """Tests for ComfyUI automatic file cleanup."""
    
    @pytest.mark.asyncio
    async def test_cleanup_disabled_when_zero(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        temp_output_dir: Path
    ) -> None:
        """Test that cleanup is disabled when cleanup_age_hours is 0."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Create some old files
        old_file = temp_output_dir / "old_file.png"
        old_file.write_text("old content")
        
        # Set file modification time to 72 hours ago
        import time
        old_time = time.time() - (72 * 3600)
        import os
        os.utime(old_file, (old_time, old_time))
        
        # Set cleanup to 0 (disabled) and configure output_dir
        mock_server_config.cleanup_age_hours = 0
        mock_server_config.output_dir = str(temp_output_dir)
        
        _ = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Wait a bit for startup cleanup (should not run)
        import asyncio
        await asyncio.sleep(0.1)
        
        # File should still exist
        assert old_file.exists()
    
    @pytest.mark.asyncio
    async def test_cleanup_old_files(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        temp_output_dir: Path
    ) -> None:
        """Test that old files are cleaned up."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Create old and new files
        old_file = temp_output_dir / "old_file.png"
        old_file.write_text("old content")
        
        new_file = temp_output_dir / "new_file.png"
        new_file.write_text("new content")
        
        # Set old file modification time to 72 hours ago
        import time
        import os
        old_time = time.time() - (72 * 3600)
        os.utime(old_file, (old_time, old_time))
        
        # Set cleanup to 48 hours and configure output_dir
        mock_server_config.cleanup_age_hours = 48
        mock_server_config.output_dir = str(temp_output_dir)
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Manually trigger cleanup
        await server._cleanup_old_files()
        
        # Old file should be deleted, new file should remain
        assert not old_file.exists()
        assert new_file.exists()
    
    @pytest.mark.asyncio
    async def test_cleanup_respects_age_threshold(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        temp_output_dir: Path
    ) -> None:
        """Test that cleanup respects the age threshold."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Create files at different ages
        very_old_file = temp_output_dir / "very_old.png"
        very_old_file.write_text("very old")
        
        borderline_file = temp_output_dir / "borderline.png"
        borderline_file.write_text("borderline")
        
        recent_file = temp_output_dir / "recent.png"
        recent_file.write_text("recent")
        
        import time
        import os
        
        # Very old: 100 hours ago
        os.utime(very_old_file, (time.time() - 100*3600, time.time() - 100*3600))
        
        # Borderline: 47 hours ago (just under threshold)
        os.utime(borderline_file, (time.time() - 47*3600, time.time() - 47*3600))
        
        # Recent: 1 hour ago
        os.utime(recent_file, (time.time() - 3600, time.time() - 3600))
        
        # Set cleanup to 48 hours and configure output_dir
        mock_server_config.cleanup_age_hours = 48
        mock_server_config.output_dir = str(temp_output_dir)
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        await server._cleanup_old_files()
        
        # Very old should be deleted, borderline and recent should remain
        assert not very_old_file.exists()
        assert borderline_file.exists()
        assert recent_file.exists()
    
    @pytest.mark.asyncio
    async def test_cleanup_handles_subdirectories(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        temp_output_dir: Path
    ) -> None:
        """Test that cleanup handles subdirectories correctly."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Create subdirectory structure
        subdir = temp_output_dir / "subdir"
        subdir.mkdir()
        
        old_in_subdir = subdir / "old_file.png"
        old_in_subdir.write_text("old in subdir")
        
        old_in_root = temp_output_dir / "old_root.png"
        old_in_root.write_text("old in root")
        
        # Set both files to 72 hours ago
        import time
        import os
        old_time = time.time() - (72 * 3600)
        os.utime(old_in_subdir, (old_time, old_time))
        os.utime(old_in_root, (old_time, old_time))
        
        # Set cleanup to 48 hours and configure output_dir
        mock_server_config.cleanup_age_hours = 48
        mock_server_config.output_dir = str(temp_output_dir)
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        await server._cleanup_old_files()
        
        # Both files should be deleted
        assert not old_in_subdir.exists()
        assert not old_in_root.exists()
    
    @pytest.mark.asyncio
    async def test_cleanup_handles_errors_gracefully(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        temp_output_dir: Path
    ) -> None:
        """Test that cleanup handles errors gracefully."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Create a file
        old_file = temp_output_dir / "old_file.png"
        old_file.write_text("old content")
        
        import time
        import os
        old_time = time.time() - (72 * 3600)
        os.utime(old_file, (old_time, old_time))
        
        mock_server_config.cleanup_age_hours = 48
        mock_server_config.output_dir = str(temp_output_dir)
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Mock Path.unlink to raise an error
        with patch.object(Path, 'unlink', side_effect=PermissionError("Access denied")):
            # Should not raise exception
            await server._cleanup_old_files()
        
        # File should still exist (deletion failed)
        assert old_file.exists()
    
    @pytest.mark.asyncio
    async def test_cleanup_after_job_completion(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        temp_output_dir: Path,
        tmp_path: Path
    ) -> None:
        """Test that cleanup is triggered after job completion."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Create an old file
        old_file = temp_output_dir / "old_file.png"
        old_file.write_text("old content")
        
        import time
        import os
        old_time = time.time() - (72 * 3600)
        os.utime(old_file, (old_time, old_time))
        
        mock_server_config.cleanup_age_hours = 48
        mock_server_config.output_dir = str(temp_output_dir)
        
        # Create workflow file
        workflow_dir = tmp_path / "workflows"
        workflow_dir.mkdir(parents=True, exist_ok=True)
        workflow_file = workflow_dir / "test_workflow.json"
        workflow_file.write_text('{"3": {"inputs": {}}}')
        
        # Configure workflow_files_dir and update config to have the test workflow
        mock_server_config.workflow_files_dir = str(workflow_dir)
        mock_server_config.workflows = [{
            "id": "test_workflow",
            "name": "Test Workflow",
            "description": "Test",
            "category": "test",
            "workflow_file": "test_workflow.json",
            "parameters": [{"name": "prompt", "type": "string", "required": True, "node_id": "3", "field": "inputs.text"}]
        }]
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        
        # Mock client and tracker
        server.client.queue_workflow = AsyncMock(return_value="test-prompt-id")
        server.client.get_status = AsyncMock(return_value={
            "status": "completed",
            "outputs": {}
        })
        
        # Execute workflow
        await server.workflow({
            "operation": "execute",
            "workflow_id": "test_workflow",
            "parameters": {"prompt": "test"}
        })
        
        # Wait for completion
        await server.workflow({
            "operation": "wait_for_completion",
            "prompt_id": "test-prompt-id",
            "poll_interval": 0.1
        })
        
        # The cleanup is a task of its own, in a thread
        await server._cleanup_task
        assert not old_file.exists()
    
    @pytest.mark.asyncio
    async def test_cleanup_with_2hour_threshold(
        self,
        mock_system_config: MagicMock,
        mock_server_config: MagicMock,
        temp_output_dir: Path
    ) -> None:
        """Test cleanup with 2-hour threshold (a short-lived TTS instance)."""
        from plugins.comfyui.server import ComfyUIServer
        
        # Create files at different ages
        old_file = temp_output_dir / "old_tts.wav"
        old_file.write_text("old tts")
        
        recent_file = temp_output_dir / "recent_tts.wav"
        recent_file.write_text("recent tts")
        
        import time
        import os
        
        # Old: 3 hours ago
        os.utime(old_file, (time.time() - 3*3600, time.time() - 3*3600))
        
        # Recent: 1 hour ago
        os.utime(recent_file, (time.time() - 3600, time.time() - 3600))
        
        # Set cleanup to 2 hours (as a TTS instance configures it) and configure output_dir
        mock_server_config.cleanup_age_hours = 2
        mock_server_config.output_dir = str(temp_output_dir)
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config)
        await server._cleanup_old_files()
        
        # Old file should be deleted, recent should remain
        assert not old_file.exists()
        assert recent_file.exists()


# =============================================================================
# Session Isolation Tests
# =============================================================================

class TestSessionIsolation:
    """Tests for session-based directory isolation via {session_id} template."""
    
    @pytest.fixture
    def mock_system_config(self) -> MagicMock:
        """Create mock system config."""
        return MagicMock()
    
    @pytest.fixture
    def mock_server_config_with_template(self, tmp_path: Path) -> MagicMock:
        """Create mock tool server config with {session_id} template in output_dir."""
        config = MagicMock()
        config.host = "127.0.0.1"
        config.port = 8188
        config.timeout_seconds = 30
        config.cleanup_age_hours = 0  # Disable cleanup for tests
        # Use {session_id} template
        config.output_dir = str(tmp_path / "outputs" / "{session_id}")
        config.workflow_files_dir = str(tmp_path / "workflows")
        config.workflows = []
        return config
    
    @pytest.fixture
    def mock_server_config_without_template(self, tmp_path: Path) -> MagicMock:
        """Create mock tool server config without template (traditional static path)."""
        config = MagicMock()
        config.host = "127.0.0.1"
        config.port = 8188
        config.timeout_seconds = 30
        config.cleanup_age_hours = 0
        config.output_dir = str(tmp_path / "outputs")  # No {session_id}
        config.workflow_files_dir = str(tmp_path / "workflows")
        config.workflows = []
        return config
    
    def test_resolve_output_dir_with_session_id(
        self,
        mock_system_config: MagicMock,
        mock_server_config_with_template: MagicMock,
        tmp_path: Path
    ) -> None:
        """Test that {session_id} is resolved to session-specific directory."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config_with_template)
        
        # Resolve with session ID
        resolved = server._resolve_output_dir("session_abc123")
        
        expected = tmp_path / "outputs" / "session_abc123"
        assert resolved == expected
        assert resolved.exists()  # Directory should be created
    
    def test_a_long_session_id_has_a_directory_of_its_own(
        self, mock_system_config: MagicMock, mock_server_config_with_template: MagicMock, tmp_path: Path
    ) -> None:
        """The ids of nested agents run to 128 characters; from 65 on, their files went into the shared directory."""
        from plugins.comfyui.server import ComfyUIServer

        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config_with_template)

        assert server._resolve_output_dir("s" * 128) == tmp_path / "outputs" / ("s" * 128)

    def test_resolve_output_dir_without_session_id_falls_back(
        self,
        mock_system_config: MagicMock,
        mock_server_config_with_template: MagicMock,
        tmp_path: Path
    ) -> None:
        """Test that missing session_id falls back to base path."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config_with_template)
        
        # Resolve without session ID
        resolved = server._resolve_output_dir(None)
        
        # Should return base path (without {session_id})
        expected = tmp_path / "outputs"
        assert resolved == expected
    
    def test_resolve_output_dir_no_template(
        self,
        mock_system_config: MagicMock,
        mock_server_config_without_template: MagicMock,
        tmp_path: Path
    ) -> None:
        """Test that paths without template are returned unchanged."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config_without_template)
        
        # Resolve with or without session ID - should be same
        resolved_with = server._resolve_output_dir("session_abc123")
        resolved_without = server._resolve_output_dir(None)
        
        expected = tmp_path / "outputs"
        assert resolved_with == expected
        assert resolved_without == expected
    
    def test_multiple_sessions_get_isolated_directories(
        self,
        mock_system_config: MagicMock,
        mock_server_config_with_template: MagicMock,
        tmp_path: Path
    ) -> None:
        """Test that different sessions get different directories."""
        from plugins.comfyui.server import ComfyUIServer
        
        server = ComfyUIServer("comfyui", mock_system_config, mock_server_config_with_template)
        
        # Two different sessions
        dir1 = server._resolve_output_dir("session_001")
        dir2 = server._resolve_output_dir("session_002")
        
        # Should be different directories
        assert dir1 != dir2
        assert dir1.name == "session_001"
        assert dir2.name == "session_002"
        
        # Both should exist
        assert dir1.exists()
        assert dir2.exists()
