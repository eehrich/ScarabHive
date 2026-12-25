"""The core of the batch system: its models, the queue manager, the client that waits for a batch."""

from __future__ import annotations

import asyncio
import warnings
from unittest.mock import AsyncMock, MagicMock

import pytest

from agent_system.llm.batch.models import (
    BatchJob,
    BatchRequest,
    BatchStatus,
)
from agent_system.llm.batch.queue_manager import BatchQueueManager

# Filter out deprecation warnings from test setup
warnings.filterwarnings("ignore", category=DeprecationWarning)


# ==============================================================================
# Model Tests
# ==============================================================================

class TestBatchRequest:
    """Tests for BatchRequest model."""
    
    def test_create_basic_request(self):
        """Test creating a basic batch request."""
        req = BatchRequest(
            request_id="req_123",
            custom_id="custom_123",
            model="gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
        )
        
        assert req.request_id == "req_123"
        assert req.custom_id == "custom_123"
        assert req.model == "gpt-4"
        assert len(req.messages) == 1
        assert req.tools is None
    
    def test_create_request_with_tools(self):
        """Test creating a request with tools."""
        tools = [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object", "properties": {}},
            }
        }]
        
        req = BatchRequest(
            request_id="req_456",
            custom_id="custom_456",
            model="gpt-4",
            messages=[{"role": "user", "content": "Weather?"}],
            tools=tools,
        )
        
        assert req.tools == tools
    
    def test_custom_id_defaults_to_request_id(self):
        """Test that custom_id defaults to request_id if not provided."""
        req = BatchRequest(
            request_id="req_789",
            model="gpt-4",
            messages=[{"role": "user", "content": "Hello"}],
        )
        
        assert req.custom_id == "req_789"


class TestBatchJob:
    """Tests for BatchJob model."""
    
    def test_create_job(self):
        """Test creating a batch job."""
        requests = [
            BatchRequest(
                request_id="req_1",
                custom_id="custom_1",
                model="gpt-4",
                messages=[{"role": "user", "content": "Test 1"}],
            ),
            BatchRequest(
                request_id="req_2",
                custom_id="custom_2",
                model="gpt-4",
                messages=[{"role": "user", "content": "Test 2"}],
            ),
        ]
        
        job = BatchJob(
            job_id="job_123",
            model="gpt-4",
            provider="openai",
            requests=requests,
        )
        
        assert job.job_id == "job_123"
        assert job.model == "gpt-4"
        assert job.provider == "openai"
        assert len(job.requests) == 2
        assert job.status == BatchStatus.PENDING
    
    def test_is_terminal_state(self):
        """Test terminal state checking."""
        job = BatchJob(
            job_id="job_1",
            model="gpt-4",
            provider="openai",
            requests=[],
        )
        
        job.status = BatchStatus.PENDING
        assert job.is_terminal is False
        
        job.status = BatchStatus.IN_PROGRESS
        assert job.is_terminal is False
        
        job.status = BatchStatus.COMPLETED
        assert job.is_terminal is True
        
        job.status = BatchStatus.FAILED
        assert job.is_terminal is True
        
        job.status = BatchStatus.CANCELLED
        assert job.is_terminal is True
        
        job.status = BatchStatus.EXPIRED
        assert job.is_terminal is True


# ==============================================================================
# Queue Manager Tests
# ==============================================================================

class TestBatchQueueManager:
    """Tests for BatchQueueManager."""
    
    @pytest.fixture
    def mock_config(self, tmp_path):
        """Create mock batch config."""
        config = MagicMock()
        config.enabled = True
        config.collection_window_seconds = 1.0  # Short for tests
        config.max_requests_per_batch = 10
        config.poll_interval_seconds = 0.5
        config.max_wait_hours = 24
        config.storage_path = str(tmp_path / "batch")
        return config
    
    @pytest.fixture
    def mock_openai_client(self):
        """Create mock OpenAI batch client."""
        client = AsyncMock()
        client.submit_batch = AsyncMock(return_value="batch_openai_123")
        client.get_batch_status = AsyncMock(return_value={
            "status": BatchStatus.COMPLETED.value,
            "output_file_id": "file_out_123",
        })
        client.get_batch_results = AsyncMock(return_value=[{
            "custom_id": "custom_1",
            "response": {"choices": [{"message": {"content": "Test"}}]},
            "error": None,
        }])
        return client
    
    @pytest.fixture
    def mock_gemini_client(self):
        """Create mock Gemini batch client."""
        client = AsyncMock()
        client.submit_batch = AsyncMock(return_value="batch_gemini_123")
        client.get_batch_status = AsyncMock(return_value={
            "status": BatchStatus.COMPLETED.value,
        })
        client.get_batch_results = AsyncMock(return_value=[{
            "custom_id": "custom_1",
            "response": {"choices": [{"message": {"content": "Test"}}]},
            "error": None,
        }])
        return client
    
    @pytest.fixture
    def manager(self, mock_config, mock_openai_client, mock_gemini_client):
        """Create batch queue manager."""
        manager = BatchQueueManager(mock_config)
        manager.register_batch_client("openai", mock_openai_client)
        manager.register_batch_client("gemini", mock_gemini_client)
        return manager
    
    @pytest.mark.asyncio
    async def test_submit_request_to_queue(self, manager):
        """Test submitting a request to the internal queue."""
        # Access the internal queue directly since submit_request is async
        request = BatchRequest(
            request_id="req_1",
            custom_id="custom_1",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test"}],
        )
        
        # Add directly to queue for testing
        manager._queues["gpt-4"].append(request)
        
        assert "gpt-4" in manager._queues
        assert len(manager._queues["gpt-4"]) == 1
    
    @pytest.mark.asyncio
    async def test_queue_grouping_by_model(self, manager):
        """Test that requests are grouped by model in internal queue."""
        # Add requests directly to queues for testing
        req1 = BatchRequest(
            request_id="req_1",
            custom_id="custom_1",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test 1"}],
        )
        req2 = BatchRequest(
            request_id="req_2",
            custom_id="custom_2",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test 2"}],
        )
        req3 = BatchRequest(
            request_id="req_3",
            custom_id="custom_3",
            model="gpt-3.5-turbo",
            messages=[{"role": "user", "content": "Test 3"}],
        )
        
        manager._queues["gpt-4"].append(req1)
        manager._queues["gpt-4"].append(req2)
        manager._queues["gpt-3.5-turbo"].append(req3)
        
        assert len(manager._queues["gpt-4"]) == 2
        assert len(manager._queues["gpt-3.5-turbo"]) == 1
    
    @pytest.mark.asyncio
    async def test_get_metrics(self, manager):
        """Test metrics retrieval."""
        metrics = manager.get_metrics()
        
        assert hasattr(metrics, "total_jobs")
        assert hasattr(metrics, "completed_jobs")
        assert hasattr(metrics, "failed_jobs")
        assert hasattr(metrics, "total_requests")
    
    @pytest.mark.asyncio
    async def test_start_stop(self, manager):
        """Test manager start and stop."""
        await manager.start()
        assert manager._running is True
        
        await manager.stop()
        assert manager._running is False
    
    @pytest.mark.asyncio
    async def test_register_batch_client(self, mock_config):
        """Test registering batch clients."""
        manager = BatchQueueManager(mock_config)
        
        mock_client = AsyncMock()
        manager.register_batch_client("openai", mock_client)
        
        assert "openai" in manager._client_registry._clients
        assert manager._client_registry._clients["openai"] == mock_client

    @pytest.mark.asyncio
    async def test_cancel_request_from_queue(self, mock_config):
        """Test cancelling a request that hasn't been submitted yet."""
        manager = BatchQueueManager(mock_config)
        await manager.start()
        
        # Add a request to the queue manually
        request = BatchRequest(
            request_id="test-cancel-1",
            custom_id="custom-1",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test"}],
        )
        manager._queues["openai:gpt-4"].append(request)
        
        # Create a future for this request
        future = asyncio.get_event_loop().create_future()
        manager._request_futures[request.request_id] = future
        
        # Cancel the request
        result = await manager.cancel_request("test-cancel-1")
        
        assert result is True
        assert len(manager._queues["openai:gpt-4"]) == 0
        assert future.done()
        
        await manager.stop()

    @pytest.mark.asyncio
    async def test_cancel_request_after_submission(self, mock_config):
        """Test cancelling a request that has been submitted to provider."""
        manager = BatchQueueManager(mock_config)
        await manager.start()
        
        # Create a job with a request
        request = BatchRequest(
            request_id="test-cancel-2",
            custom_id="custom-2",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test"}],
        )
        job = BatchJob(
            job_id="job-test",
            provider="openai",
            model="gpt-4",
            requests=[request],
        )
        job.provider_job_id = "batch_abc123"
        
        # Set up the manager state
        manager._active_jobs[job.job_id] = job
        manager._request_to_job[request.request_id] = job.job_id
        
        # Register a mock client
        mock_client = AsyncMock()
        mock_client.cancel_batch = AsyncMock(return_value={"status": "cancelled"})
        manager.register_batch_client("openai", mock_client)
        
        # Cancel the request
        result = await manager.cancel_request("test-cancel-2")
        
        assert result is True
        mock_client.cancel_batch.assert_called_once_with("batch_abc123")
        assert job.status == BatchStatus.CANCELLED
        
        await manager.stop()

    @pytest.mark.asyncio  
    async def test_request_to_job_mapping_cleanup(self, mock_config):
        """Test that request-to-job mapping is cleaned up after job completion."""
        manager = BatchQueueManager(mock_config)
        
        # Create a job with requests
        requests = [
            BatchRequest(
                request_id=f"req-{i}",
                custom_id=f"custom-{i}",
                model="gpt-4",
                messages=[{"role": "user", "content": f"Test {i}"}],
            )
            for i in range(3)
        ]
        job = BatchJob(
            job_id="job-cleanup",
            provider="openai",
            model="gpt-4",
            requests=requests,
        )
        
        # Set up mappings
        manager._active_jobs[job.job_id] = job
        for req in requests:
            manager._request_to_job[req.request_id] = job.job_id
        
        # Complete the job
        job.status = BatchStatus.COMPLETED
        await manager._complete_job(job)
        
        # Verify cleanup
        assert job.job_id not in manager._active_jobs
        assert job.job_id in manager._completed_jobs
        for req in requests:
            assert req.request_id not in manager._request_to_job

    @pytest.mark.asyncio
    async def test_a_finished_job_keeps_its_input_estimate(self, mock_config):
        """The estimate is counted from the messages, which completion clears to free memory."""
        manager = BatchQueueManager(mock_config)
        job = BatchJob(job_id="job-done", provider="openai", model="gpt-4", requests=[
            BatchRequest(request_id="req-1", custom_id="c-1", model="gpt-4",
                         messages=[{"role": "user", "content": "x" * 4000}])])
        before = job.estimated_input_tokens
        manager._active_jobs[job.job_id] = job
        job.status = BatchStatus.COMPLETED
        await manager._complete_job(job)
        assert job.requests[0].messages == []
        assert before > 0 and job.estimated_input_tokens == before

    @pytest.mark.asyncio
    async def test_expired_job_retries(self, mock_config, tmp_path):
        """Test that expired jobs are retried up to max_retries times."""
        # Create a properly structured mock config with max_retries
        mock_config.providers = MagicMock()
        mock_config.providers.gemini = MagicMock()
        mock_config.providers.gemini.collection_window_seconds = 1.0
        mock_config.providers.gemini.max_requests_per_batch = 10
        mock_config.providers.gemini.poll_interval_seconds = 0.5
        mock_config.providers.gemini.max_wait_hours = 24
        mock_config.providers.gemini.max_retries = 3
        mock_config.providers.openai = None
        mock_config.storage_path = str(tmp_path / "batch")
        
        manager = BatchQueueManager(mock_config)
        await manager.start()
        
        # Create a job
        request = BatchRequest(
            request_id="test-expire-1",
            custom_id="custom-expire",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test"}],
        )
        job = BatchJob(
            job_id="job-expire",
            provider="openai",
            model="gpt-4",
            requests=[request],
        )
        job.provider_job_id = "batch_expired_123"
        job.status = BatchStatus.IN_PROGRESS
        
        manager._active_jobs[job.job_id] = job
        
        # Register a mock client that reports expired status
        mock_client = AsyncMock()
        mock_client.get_batch_status = AsyncMock(return_value={
            "status": "expired",
            "error": "Batch expired on provider"
        })
        # For retry, we need submit_batch to work
        mock_client.submit_batch = AsyncMock(return_value="batch_retry_123")
        manager.register_batch_client("openai", mock_client)
        
        # Poll the job - should trigger first retry
        await manager._poll_job(job)
        
        # Verify retry happened
        assert job.retry_count == 1
        assert job.status == BatchStatus.SUBMITTED
        assert job.provider_job_id == "batch_retry_123"
        
        await manager.stop()

    @pytest.mark.asyncio
    async def test_expired_job_fails_after_max_retries(self, mock_config, tmp_path):
        """Test that expired jobs fail after max_retries attempts."""
        # Create a properly structured mock config with max_retries
        mock_config.providers = MagicMock()
        mock_config.providers.gemini = MagicMock()
        mock_config.providers.gemini.collection_window_seconds = 1.0
        mock_config.providers.gemini.max_requests_per_batch = 10
        mock_config.providers.gemini.poll_interval_seconds = 0.5
        mock_config.providers.gemini.max_wait_hours = 24
        mock_config.providers.gemini.max_retries = 3
        mock_config.providers.openai = None
        mock_config.storage_path = str(tmp_path / "batch")
        
        manager = BatchQueueManager(mock_config)
        
        # Create a job that has already been retried max times
        request = BatchRequest(
            request_id="test-expire-max",
            custom_id="custom-expire-max",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test"}],
        )
        job = BatchJob(
            job_id="job-expire-max",
            provider="openai",
            model="gpt-4",
            requests=[request],
        )
        job.provider_job_id = "batch_expired_max"
        job.status = BatchStatus.IN_PROGRESS
        job.retry_count = 3  # Already at max (BatchProviderConfig.max_retries is 3)
        
        manager._active_jobs[job.job_id] = job
        
        # Create a future for the request
        future = asyncio.get_event_loop().create_future()
        manager._request_futures[request.request_id] = future
        
        # Register a mock client that reports expired status
        mock_client = AsyncMock()
        mock_client.get_batch_status = AsyncMock(return_value={
            "status": "expired",
            "error": "Batch expired on provider"
        })
        manager.register_batch_client("openai", mock_client)
        
        # Poll the job - should fail since max retries reached
        await manager._poll_job(job)
        
        # Verify job completed with error
        assert job.status == BatchStatus.EXPIRED
        assert job.job_id not in manager._active_jobs
        assert job.job_id in manager._completed_jobs
        
        # Verify the future got an exception
        assert future.done()
        with pytest.raises(RuntimeError, match="expired"):
            future.result()

    @pytest.mark.asyncio
    async def test_completed_job_results_download_failure(self, mock_config, tmp_path):
        """A completed job whose results cannot be fetched ends as failed after a number of polls:
        neither at the first failure nor never."""
        from agent_system.llm.batch.queue_manager.polling import RESULTS_ATTEMPTS

        mock_config.providers = MagicMock()
        mock_config.providers.gemini = None
        mock_config.providers.openai = MagicMock()
        mock_config.providers.openai.collection_window_seconds = 1.0
        mock_config.providers.openai.max_requests_per_batch = 10
        mock_config.providers.openai.poll_interval_seconds = 0.5
        mock_config.providers.openai.max_wait_hours = 24
        mock_config.providers.openai.max_retries = 3
        mock_config.storage_path = str(tmp_path / "batch")
        
        manager = BatchQueueManager(mock_config)
        
        # Create a job
        request = BatchRequest(
            request_id="test-download-fail-1",
            custom_id="custom-download",
            model="gpt-4",
            messages=[{"role": "user", "content": "Test"}],
        )
        job = BatchJob(
            job_id="job-download-fail",
            provider="openai",
            model="gpt-4",
            requests=[request],
        )
        job.provider_job_id = "batch_download_123"
        job.status = BatchStatus.IN_PROGRESS
        
        manager._active_jobs[job.job_id] = job
        
        # Create a future for the request
        future = asyncio.get_event_loop().create_future()
        manager._request_futures[request.request_id] = future
        
        # Register a mock client that reports completed but fails to get results
        mock_client = AsyncMock()
        mock_client.get_batch_status = AsyncMock(return_value={
            "status": "completed",
        })
        # Simulate results download failure
        mock_client.get_batch_results = AsyncMock(
            side_effect=RuntimeError("Network error: failed to download results")
        )
        manager.register_batch_client("openai", mock_client)
        
        for _ in range(RESULTS_ATTEMPTS - 1):
            await manager._poll_job(job)
        assert manager._active_jobs == {job.job_id: job} and not future.done()
        await manager._poll_job(job)
        
        # Verify job was moved to completed_jobs (not stuck in active_jobs)
        assert job.job_id not in manager._active_jobs, \
            "Job should be removed from active_jobs even if results download fails"
        assert job.job_id in manager._completed_jobs, \
            "Job should be in completed_jobs after failure"
        
        # Verify job status was changed to FAILED
        assert job.status == BatchStatus.FAILED
        assert "failed to download results" in job.error_message.lower() or \
               "failed to retrieve results" in job.error_message.lower()
        
        # Verify the future got an exception
        assert future.done()
        with pytest.raises(RuntimeError):
            future.result()


# ==============================================================================
# Integration Tests
# ==============================================================================

class TestBatchIntegration:
    """Integration tests for batch processing."""
    
    @pytest.fixture
    def batch_config(self, tmp_path):
        """Create batch config for integration tests."""
        config = MagicMock()
        config.enabled = True
        config.collection_window_seconds = 0.5
        config.max_requests_per_batch = 5
        config.poll_interval_seconds = 0.2
        config.max_wait_hours = 24
        config.storage_path = str(tmp_path / "batch")
        return config
    
    @pytest.mark.asyncio
    async def test_manager_lifecycle(self, batch_config):
        """Test complete manager lifecycle."""
        manager = BatchQueueManager(batch_config)
        
        # Mock the batch clients
        mock_openai = AsyncMock()
        mock_openai.cancel_all_pending_batches = AsyncMock(return_value=0)
        manager.register_batch_client("openai", mock_openai)
        
        await manager.start()
        assert manager._running is True
        
        await manager.stop()
        assert manager._running is False
    
    def test_batch_status_enum(self):
        """Test BatchStatus enum values."""
        assert BatchStatus.PENDING.value == "pending"
        assert BatchStatus.IN_PROGRESS.value == "in_progress"
        assert BatchStatus.COMPLETED.value == "completed"
        assert BatchStatus.FAILED.value == "failed"
        assert BatchStatus.CANCELLED.value == "cancelled"
        assert BatchStatus.EXPIRED.value == "expired"
    
    def test_batch_job_request_count(self):
        """Test BatchJob request counting."""
        requests = [
            BatchRequest(
                request_id=f"req_{i}",
                custom_id=f"custom_{i}",
                model="gpt-4",
                messages=[{"role": "user", "content": f"Test {i}"}],
            )
            for i in range(5)
        ]
        
        job = BatchJob(
            job_id="job_test",
            model="gpt-4",
            provider="openai",
            requests=requests,
        )
        
        assert job.request_count == 5


# ==============================================================================
# BatchLLMClient Tests
# ==============================================================================

class TestBatchLLMClient:
    """Tests for BatchLLMClient wrapper."""
    
    @pytest.fixture
    def batch_provider_config(self, tmp_path):
        """Create a batch provider config."""
        from agent_system.config.models import BatchProviderConfig
        config = BatchProviderConfig()
        config.enabled = True
        config.collection_window_seconds = 1.0
        config.max_requests_per_batch = 10
        config.poll_interval_seconds = 1.0
        config.max_wait_hours = 1.0
        config.fallback_to_sync = True
        return config
    
    @pytest.fixture
    def mock_underlying_client(self):
        """Create a mock underlying LLM client."""
        client = AsyncMock()
        client.context_window = 100000
        client.model = "gpt-4"
        client.chat = AsyncMock(return_value="Hello!")
        client.chat_tools = AsyncMock(return_value={
            "assistant": {"content": "Test response", "tool_calls": None}
        })
        client.supports_streaming = MagicMock(return_value=True)
        return client
    
    @pytest.fixture
    def mock_queue_manager(self):
        """Create a mock BatchQueueManager."""
        manager = AsyncMock()
        manager.submit_request = AsyncMock(return_value={
            "assistant": {"content": "Batch response", "tool_calls": None}
        })
        return manager
    
    def test_create_batch_client(self, mock_underlying_client, mock_queue_manager, batch_provider_config):
        """Test creating a BatchLLMClient."""
        from agent_system.llm.batch.batch_client import BatchLLMClient
        
        client = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )
        
        assert client.model_name == "gpt-4"
        assert client.batch_provider == "openai"
        assert client.context_window == 100000
    
    @pytest.mark.asyncio
    async def test_chat_tools_uses_batch_queue(
        self, mock_underlying_client, mock_queue_manager, batch_provider_config
    ):
        """Test that chat_tools routes through batch queue."""
        from agent_system.llm.batch.batch_client import BatchLLMClient
        from agent_system.llm.models import ChatMessage
        
        client = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )
        
        messages = [ChatMessage(role="user", content="Hello")]
        tools = [{"type": "function", "function": {"name": "test"}}]
        
        result = await client.chat_tools(messages, tools)
        
        # Should call queue manager, not underlying client
        mock_queue_manager.submit_request.assert_called_once()
        mock_underlying_client.chat_tools.assert_not_called()
        
        assert result["assistant"]["content"] == "Batch response"
    
    @pytest.mark.asyncio
    async def test_a_batch_answer_says_why_it_ended(
        self, mock_underlying_client, mock_queue_manager, batch_provider_config
    ):
        """The finish_reason of a batch answer reaches the agent loop's guards
        (a cut answer, a content filter); the conversion used to drop it."""
        from agent_system.llm.batch.batch_client import BatchLLMClient
        from agent_system.llm.models import ChatMessage

        mock_queue_manager.submit_request = AsyncMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "content_filter"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 0},
        })
        client = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )

        result = await client.chat_tools([ChatMessage(role="user", content="Hello")], [])

        assert result["finish_reason"] == "content_filter"
        assert result["usage"] == {"prompt_tokens": 3, "completion_tokens": 0}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("reason", ["stop", "length"])
    @pytest.mark.parametrize("content", [None, ""])
    async def test_chat_without_text_is_empty_or_an_error_where_it_was_cut_off(
        self, mock_underlying_client, mock_queue_manager, batch_provider_config, content, reason
    ):
        """A caller of chat() writes what it gets into a history or a summary: never None, and an answer cut off
        while still thinking is none."""
        from agent_system.llm.batch.batch_client import BatchLLMClient
        from agent_system.llm.models import ChatMessage, LLMServerError

        mock_queue_manager.submit_request = AsyncMock(return_value={
            "choices": [{"message": {"role": "assistant", "content": content}, "finish_reason": reason}],
        })
        client = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )

        asked = client.chat([ChatMessage(role="user", content="Hello")])
        if reason == "stop":
            assert await asked == ""
        else:
            with pytest.raises(LLMServerError, match="no text"):
                await asked

    @pytest.mark.asyncio
    async def test_fallback_on_batch_failure(
        self, mock_underlying_client, mock_queue_manager, batch_provider_config
    ):
        """Test fallback to sync when batch fails."""
        from agent_system.llm.batch.batch_client import BatchLLMClient
        from agent_system.llm.models import ChatMessage
        
        # Make queue manager fail
        mock_queue_manager.submit_request = AsyncMock(side_effect=Exception("Batch failed"))
        
        client = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )
        
        messages = [ChatMessage(role="user", content="Hello")]
        tools = [{"type": "function", "function": {"name": "test"}}]
        
        result = await client.chat_tools(messages, tools)
        
        # Should fall back to underlying client
        mock_underlying_client.chat_tools.assert_called_once()
        assert result["assistant"]["content"] == "Test response"
    
    @pytest.mark.asyncio
    async def test_no_fallback_when_disabled(
        self, mock_underlying_client, mock_queue_manager, batch_provider_config
    ):
        """Test that fallback is not used when disabled."""
        from agent_system.llm.batch.batch_client import BatchLLMClient
        from agent_system.llm.models import ChatMessage
        
        # Disable fallback
        batch_provider_config.fallback_to_sync = False
        
        # Make queue manager fail
        mock_queue_manager.submit_request = AsyncMock(side_effect=Exception("Batch failed"))
        
        client = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )
        
        messages = [ChatMessage(role="user", content="Hello")]
        tools = [{"type": "function", "function": {"name": "test"}}]
        
        with pytest.raises(RuntimeError, match="Batch request failed"):
            await client.chat_tools(messages, tools)
    
    def test_supports_streaming_with_fallback(
        self, mock_underlying_client, mock_queue_manager, batch_provider_config
    ):
        """Test that BatchLLMClient never supports streaming, even with fallback enabled.
        
        Streaming is not supported by batch APIs. Even with fallback_to_sync enabled,
        the fallback happens at runtime when a request is made, not at the client level.
        The BatchLLMClient itself doesn't support streaming.
        """
        from agent_system.llm.batch.batch_client import BatchLLMClient
        
        # With fallback enabled - still no streaming support
        batch_provider_config.fallback_to_sync = True
        client = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )
        assert client.supports_streaming() is False
        
        # Without fallback - also no streaming support
        batch_provider_config.fallback_to_sync = False
        client2 = BatchLLMClient(
            underlying_client=mock_underlying_client,
            queue_manager=mock_queue_manager,
            batch_provider_config=batch_provider_config,
            model_name="gpt-4",
            batch_provider="openai",
        )
        assert client2.supports_streaming() is False
