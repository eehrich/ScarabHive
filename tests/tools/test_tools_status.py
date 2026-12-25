import asyncio
from datetime import datetime

from agent_system.tools.base import _STATUS_MESSAGE_LIMIT
from agent_system.tools.status import StatusBus, StatusEvent, StatusPhase, publish_status, status_bus, status_scope


class TestStatusEvent:
    def test_status_event_creation(self):
        """Test StatusEvent dataclass creation."""
        timestamp = datetime.now()
        event = StatusEvent(
            server="test_server",
            request_id="req_123",
            message="Test message",
            timestamp=timestamp,
            level="info"
        )

        assert event.server == "test_server"
        assert event.request_id == "req_123"
        assert event.message == "Test message"
        assert event.timestamp == timestamp
        assert event.level == "info"


class TestStatusBus:
    def test_subscribe_without_filters(self):
        """Test subscribing without filters receives all events."""
        bus = StatusBus()

        # Subscribe without filters
        queue = asyncio.run(bus.subscribe())
        assert len(bus._queue_handlers) == 1

        # Publish event with clean API
        event = StatusEvent(
            server="server1",
            request_id="req1", 
            message="message"
        )
        asyncio.run(bus.publish(event))

        # Should receive the event
        received = asyncio.run(queue.get())
        assert received == event
        assert queue.empty()


class TestHowAScopeEnds:
    """What the row of a call says at its end, whoever ended it."""

    @staticmethod
    async def _end_of(bus, block):
        """Runs *block* in a scope as a task of its own; the last event."""
        queue = await bus.subscribe()
        running = asyncio.create_task(block(status_scope(bus, "probe", "r1")))
        await asyncio.wait({running}, timeout=0.05)
        if not running.done():
            running.cancel()
            await asyncio.wait({running}, timeout=10)
        running.cancelled() or running.exception()
        events = [queue.get_nowait() for _ in range(queue.qsize())]
        assert [e.phase for e in events][0] is StatusPhase.START and len(events) == 2
        return events[-1]

    async def test_a_cancelled_call_has_not_failed(self):
        async def waits(scope):
            async with scope:
                await asyncio.sleep(60)

        end = await self._end_of(StatusBus(), waits)
        assert (end.phase, end.message) == (StatusPhase.END, "cancelled")

    async def test_a_stream_its_reader_closed_has_not_failed(self):
        async def closed_early(scope):
            async def lines():
                async with scope:
                    yield 1
                    yield 2

            stream = lines()
            assert await anext(stream) == 1
            await stream.aclose()

        end = await self._end_of(StatusBus(), closed_early)
        assert (end.phase, end.message) == (StatusPhase.END, "cancelled")

    async def test_the_text_of_an_exception_is_cut_like_a_returned_error(self):
        async def fails(scope):
            async with scope:
                raise RuntimeError("refused " + "x" * 5000)

        end = await self._end_of(StatusBus(), fails)
        assert end.phase is StatusPhase.ERROR and end.message.startswith("failed: refused xx")
        assert len(end.message) <= _STATUS_MESSAGE_LIMIT and end.message.endswith("...")
        assert end.meta == {"error_type": "RuntimeError"}


class TestPublishStatus:
    def test_publish_status_creates_event(self):
        """Test that publish_status creates and publishes a StatusEvent."""
        # Check that sequence counter increases after publish
        original_sequence = status_bus.sequence_counter
        
        # Publish status
        asyncio.run(publish_status("test_server", "test message", "req_123"))
        
        # Check that sequence counter increased
        assert status_bus.sequence_counter > original_sequence
