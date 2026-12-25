"""What the tools and agents of a run are doing: status events, the bus that hands them to its readers, and the scope a
call reports in.

Each reader has a queue of its own. A full one loses its oldest event, so a slow reader costs the others nothing.
"""

import logging
import time
from typing import List, Optional, Dict, Any
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
import asyncio
from contextvars import ContextVar

from ..core.status_ids import parse_request_id_hierarchy
from ..utils.text import shorten
from .base import _STATUS_MESSAGE_LIMIT

logger = logging.getLogger(__name__)


class StatusPhase(Enum):
    START = "start"
    PROGRESS = "progress" 
    END = "end"
    ERROR = "error"


@dataclass
class StatusEvent:
    server: str
    request_id: Optional[str]
    message: str
    timestamp: datetime = field(default_factory=datetime.now)
    phase: StatusPhase = StatusPhase.PROGRESS
    sequence: int = 0  # Will be assigned by bus if 0
    level: str = "info"  # info, warning, error
    meta: Optional[Dict[str, Any]] = None
    # Its place under the run, read from the request id by StatusBus.publish
    parent_id: Optional[str] = None
    depth_level: int = 0

    def to_dict(self) -> dict:
        return {
            "server": self.server,
            "request_id": self.request_id,
            "message": self.message,
            "timestamp": self.timestamp.isoformat(),
            "phase": self.phase.value,  # Convert enum to string
            "level": self.level,
            "sequence": self.sequence,
            "meta": self.meta,
            "tree": {
                "parent_id": self.parent_id,
                "depth_level": self.depth_level
            }
        }


class StatusHandler:
    """Base class for status event handlers"""
    
    async def process(self, event: StatusEvent) -> None:
        """Process a status event - must be implemented by subclasses"""
        raise NotImplementedError


class SSEStatusHandler(StatusHandler):
    """Handler that forwards status events to SSE streams"""
    
    def __init__(self, sse_queue):
        self.sse_queue = sse_queue
    
    async def process(self, event: StatusEvent) -> None:
        """Forward event to SSE queue"""
        try:
            await self.sse_queue.put({
                "type": "status",
                "server": event.server,
                "message": event.message,
                "request_id": event.request_id,
                "phase": event.phase.value,
                "sequence": event.sequence,
                "meta": event.meta,
                "tree": {
                    "parent_id": event.parent_id,
                    "depth_level": event.depth_level
                }
            })
        except Exception as e:
            logger.error(f"Failed to forward status to SSE: {e}")


class LogStatusHandler(StatusHandler):
    """Handler that logs status events"""
    
    async def process(self, event: StatusEvent) -> None:
        """Log the status event"""
        logger.debug(f"Status: {event.server} [{event.phase.value}] {event.message}")


class QueueStatusHandler(StatusHandler):
    """Handler that forwards status events to an asyncio queue for subscribers"""

    def __init__(self, queue: asyncio.Queue):
        self.queue = queue
        self._dropped = 0
        self._last_warning = 0.0

    async def process(self, event: StatusEvent) -> None:
        """Put the event into the queue; a full one loses its oldest, so that a slow reader costs no memory and
        holds up nobody."""
        if self.queue.full():
            oldest = self.queue.get_nowait()
            self._dropped += 1
            now = time.monotonic()
            if self._dropped % 50 == 1 or now - self._last_warning > 10.0:
                self._last_warning = now
                logger.warning("Status queue full - dropped %d events so far (latest: server=%s, phase=%s, request_id=%s)."
                               " Client may be disconnected or slow.",
                               self._dropped, oldest.server, oldest.phase.value, oldest.request_id)
        self.queue.put_nowait(event)


class FilteredQueueStatusHandler(QueueStatusHandler):
    """Queue handler with optional server and request_id filtering"""

    def __init__(self, queue: asyncio.Queue, server_filter: Optional[str] = None,
                 request_id_filter: Optional[str] = None):
        super().__init__(queue)
        self.server_filter = server_filter
        self.request_id_filter = request_id_filter

    async def process(self, event: StatusEvent) -> None:
        """Forward event to queue if it matches filters"""
        if self.server_filter and event.server != self.server_filter:
            return
        if self.request_id_filter and event.request_id != self.request_id_filter:
            return
        await super().process(event)


class StatusBus:
    """Numbers the events and hands each to every handler."""
    
    def __init__(self, default_queue_maxsize: int = 1000):
        self.handlers: List[StatusHandler] = []
        self.sequence_counter = 0
        self._queue_handlers: Dict[asyncio.Queue, StatusHandler] = {}
        
        self.default_queue_maxsize = default_queue_maxsize
        
        self.publish_attempted = 0
        self.delivered = 0
    
    def add_handler(self, handler: StatusHandler) -> None:
        """Add a status handler"""
        self.handlers.append(handler)
        
    def remove_handler(self, handler: StatusHandler) -> None:
        """Remove a status handler"""
        if handler in self.handlers:
            self.handlers.remove(handler)
    
    async def publish(self, event: StatusEvent) -> None:
        """Number the event and hand it to every handler; one that fails is logged and costs the others nothing."""
        self.publish_attempted += 1
        if event.sequence == 0:
            self.sequence_counter += 1
            event.sequence = self.sequence_counter
        if event.request_id:
            place = parse_request_id_hierarchy(event.request_id)
            event.parent_id, event.depth_level = place["parent_id"], place["depth"]

        for handler in self.handlers.copy():  # a copy: a reader may unsubscribe while one of them waits
            try:
                await handler.process(event)
                self.delivered += 1
            except Exception as e:
                logger.error(f"Handler {handler.__class__.__name__} failed: {e}")
    
    def get_status_metrics(self) -> dict:
        """Get status bus metrics"""
        # Who forwards events: a LogStatusHandler only logs
        subscribers_count = len([h for h in self.handlers if not isinstance(h, LogStatusHandler)])
        
        return {
            "handlers_count": len(self.handlers),
            "sequence_counter": self.sequence_counter,
            "handler_types": [h.__class__.__name__ for h in self.handlers],
            "subscribers": subscribers_count,
            "publish_attempted": self.publish_attempted,
            "delivered": self.delivered,
        }
    
    async def subscribe(self, server: Optional[str] = None, 
                  request_id: Optional[str] = None,
                  maxsize: Optional[int] = None) -> asyncio.Queue:
        """Subscribe to status events with optional filtering
        
        Args:
            server: Only receive events from this server (optional)
            request_id: Only receive events with this request_id (optional)
            maxsize: Maximum queue size. If None, uses default_queue_maxsize from config.
                    Prevents memory exhaustion with slow consumers. When full, oldest events
                    are dropped.
            
        Returns:
            Queue that will receive filtered StatusEvent objects
        """
        queue_maxsize = maxsize if maxsize is not None else self.default_queue_maxsize
        queue: asyncio.Queue = asyncio.Queue(maxsize=queue_maxsize)
        handler = FilteredQueueStatusHandler(queue, server, request_id)
        self.add_handler(handler)
        self._queue_handlers[queue] = handler
        return queue
    
    def unsubscribe(self, queue: asyncio.Queue) -> None:
        """Unsubscribe from status events by removing the queue's handler"""
        if queue in self._queue_handlers:
            handler = self._queue_handlers[queue]
            self.remove_handler(handler)
            del self._queue_handlers[queue]


# Global status bus instance
status_bus = StatusBus()

# ContextVar to hold the current request id for automatic propagation
current_request_id: ContextVar[Optional[str]] = ContextVar('current_request_id', default=None)


def get_status_bus() -> StatusBus:
    """Get the global status bus instance"""
    return status_bus


def get_status_metrics() -> Dict[str, Any]:
    """Get metrics about the status system"""
    return status_bus.get_status_metrics()


async def publish_status(server: str, message: str, request_id: Optional[str] = None, 
                        phase: StatusPhase = StatusPhase.PROGRESS, level: str = "info",
                        meta: Optional[Dict[str, Any]] = None) -> None:
    """Publish a status event with guaranteed delivery."""
    # Auto-escalate level based on phase
    if phase == StatusPhase.ERROR and level == "info":
        level = "error"
    
    # If no request_id provided, try to read from ContextVar for implicit propagation
    if not request_id:
        try:
            rid = current_request_id.get()
            if rid:
                request_id = rid
        except Exception:
            # ignore context var errors
            pass

    # Create StatusEvent and let bus.publish handle sequencing
    event = StatusEvent(
        server=server,
        request_id=request_id,
        message=message,
        phase=phase,
        sequence=0,  # Bus will assign sequence
        level=level,
        meta=meta
    )
    await status_bus.publish(event)


class StatusScope:
    """Context manager for automatic START/END status pairing with step and progress tracking"""
    
    def __init__(self, bus: StatusBus, server: str, request_id: Optional[str] = None, start_msg: Optional[str] = None, end_msg: Optional[str] = None):
        self.bus = bus
        self.server = server
        # If no request_id provided, try to read from ContextVar for implicit propagation
        if not request_id:
            try:
                rid = current_request_id.get()
                if rid:
                    request_id = rid
            except Exception:
                # ignore context var errors
                pass
        self.request_id = request_id
        self.ended = False
        self.start_msg = start_msg or "started"
        self.end_msg = end_msg or "completed"
        
    async def _publish(self, phase: StatusPhase, message: str, meta: Optional[Dict[str, Any]] = None,
                       level: str = "info", failure: Optional[str] = None) -> None:
        """Publish one event of this scope. A publishing failure never breaks
        the operation that reports it: logged as *failure* when given, else
        dropped silently."""
        try:
            await self.bus.publish(StatusEvent(
                server=self.server,
                request_id=self.request_id,
                message=message,
                phase=phase,
                level=level,
                meta=meta
            ))
        except Exception as e:
            if failure is not None:
                logger.warning(f"{failure}: {e}")

    async def __aenter__(self):
        await self._publish(StatusPhase.START, self.start_msg,
                            failure="Failed to publish status START event")
        self.ended = False
        return self
        
    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self.ended:
            return
        self.ended = True
        if exc_type is None or issubclass(exc_type, (asyncio.CancelledError, GeneratorExit)):
            # A call that was stopped has not failed: GeneratorExit is a stream its reader closed.
            await self._publish(StatusPhase.END, self.end_msg if exc_type is None else "cancelled",
                                failure="Failed to publish status END event")
            return
        # Cut like the error a tool returns (_error_result_message): the row is one line
        message = f"failed: {str(exc_val).strip() or f'{exc_type.__name__} occurred'}"
        await self._publish(StatusPhase.ERROR, shorten(message, _STATUS_MESSAGE_LIMIT, ellipsis="..."),
                            meta={"error_type": exc_type.__name__}, level="error",
                            failure="Failed to publish status END event")
    
    async def progress(self, message: str, meta: Optional[Dict[str, Any]] = None) -> None:
        """Report a step or progress in the process"""
        await self._publish(StatusPhase.PROGRESS, message, meta)
    
    async def end(self, message: str = "completed", meta: Optional[Dict[str, Any]] = None) -> None:
        """Manually end the scope with a custom message"""
        if not self.ended:
            self.ended = True
            await self._publish(StatusPhase.END, message, meta)
        
    async def error(self, message: str, meta: Optional[Dict[str, Any]] = None) -> None:
        """Report an error in the process"""
        self.ended = True
        await self._publish(StatusPhase.ERROR, message, meta, level="error")


def status_scope(bus: StatusBus, name: str, request_id: Optional[str] = None, start_msg: Optional[str] = None,
                 end_msg: Optional[str] = None) -> StatusScope:
    """The scope of one operation, shown under *name*: its start, its steps and how it ended.

        async with status_scope(status_bus, "my_agent", request_id=req_id) as status:
            await status.progress("Processing data", meta={"step": 1})

    It ends as completed, as failed when the block raises, as cancelled when it is stopped, unless the block said
    ``status.end(...)`` or ``status.error(...)`` itself.
    """
    return StatusScope(bus, name, request_id, start_msg=start_msg, end_msg=end_msg)
