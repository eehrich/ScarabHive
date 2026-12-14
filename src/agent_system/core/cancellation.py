"""
Cancellation System for Agent Tools
Provides graceful and forced cancellation for tool execution.
"""
import asyncio
import inspect
import logging
import time
from typing import Dict, Set, Optional, Callable
from contextlib import asynccontextmanager

from .request_context import in_request_tree

logger = logging.getLogger(__name__)

#: The reason of a cancel because the process stops (a restart, a deploy), not because somebody stopped the run: a
#: run cancelled for it is not over, and whoever started it resumes it once the process is back (cancel_all).
SHUTDOWN = "shutdown"

#: After the stop's cancel (cancel_all with force_within), the seconds before what a run still runs is force-cancelled,
#: whatever its cleanup timeout (10 s for a run, 30 s for a tool call). A run ends at its next step, a model call on its
#: token at once: this is for a tool call that does not look at its token -- it is cut, answers "force-cancelled", and
#: its run ends at the step after. Long enough for a cooperative stop (a sub-agent's last save), short enough that the
#: server's whole wait for its open requests (shutdown_window) stays where it was before (5 s).
SHUTDOWN_FORCE_SECONDS = 3.0


def shutdown_window(monitor_interval: float) -> float:
    """Seconds from the stop's cancel until every run has ended: SHUTDOWN_FORCE_SECONDS, the monitor round that finds
    the deadline passed (``monitor_interval``), and a second for a forced run to reach its next step and answer. The
    server waits this long for its open requests (a /run waiting for its answer) and for its detached runs."""
    return SHUTDOWN_FORCE_SECONDS + monitor_interval + 1.0


class CancellationToken:
    """Token that tools can check for cancellation signals."""
    
    def __init__(self, request_id: str, cleanup_timeout: float = 10.0):
        self.request_id = request_id
        self.cleanup_timeout = cleanup_timeout
        self._cancelled = asyncio.Event()
        self._forced = asyncio.Event()
        self._cleanup_callbacks: Set[Callable] = set()
        self._cancel_time: Optional[float] = None
        self._reason: Optional[str] = None
    
    @property
    def is_cancelled(self) -> bool:
        """Check if cancellation was requested."""
        return self._cancelled.is_set()

    @property
    def reason(self) -> Optional[str]:
        """Why it was cancelled (``SHUTDOWN``), or None: a plain cancel, or none yet."""
        return self._reason
    
    @property
    def is_forced(self) -> bool:
        """Check if forced termination is active."""
        return self._forced.is_set()
    
    def cancel(self, reason: Optional[str] = None) -> None:
        """Request graceful cancellation. ``reason``: why (``SHUTDOWN``); the first cancel's stays."""
        if not self._cancelled.is_set():
            self._cancel_time = time.time()
            self._reason = reason
            self._cancelled.set()
            logger.info("Graceful cancellation requested for %s%s", self.request_id,
                        f" ({reason})" if reason else "")
        else:
            logger.info("Cancellation already requested for %s", self.request_id)
    
    def force(self) -> None:
        """Force immediate termination."""
        self._forced.set()
        logger.warning("Forced termination for %s", self.request_id)
    
    async def wait_for_cancellation(self) -> None:
        """Wait for cancellation signal."""
        await self._cancelled.wait()
    
    def add_cleanup_callback(self, callback: Callable) -> None:
        """Add cleanup function to call on cancellation."""
        self._cleanup_callbacks.add(callback)
    
    def remove_cleanup_callback(self, callback: Callable) -> None:
        """Remove cleanup function."""
        self._cleanup_callbacks.discard(callback)
    
    async def cleanup(self) -> None:
        """Execute all cleanup callbacks."""
        for callback in self._cleanup_callbacks:
            try:
                result = callback()
                if inspect.isawaitable(result):
                    await result
            except Exception as e:
                logger.error("Cleanup callback failed: %s", e)
    
    def hurry(self, seconds: float) -> None:
        """Be force-cancelled at most ``seconds`` from now, however long its cleanup timeout (a cancelled token)."""
        if self._cancel_time is not None:
            self.cleanup_timeout = min(self.cleanup_timeout, time.time() - self._cancel_time + seconds)

    def should_force(self) -> bool:
        """Check if cleanup timeout exceeded and forced termination needed."""
        if not self._cancel_time:
            return False
        return (time.time() - self._cancel_time) > self.cleanup_timeout

    def child(self, request_id: str) -> "CancellationToken":
        """A token for one call under this one: it sees this token's cancel
        and force, and its own cancel stays its own."""
        return _ChildToken(self, request_id)


class _ChildToken(CancellationToken):
    def __init__(self, parent: CancellationToken, request_id: str):
        super().__init__(request_id, parent.cleanup_timeout)
        self._parent = parent

    @property
    def is_cancelled(self) -> bool:
        return self._cancelled.is_set() or self._parent.is_cancelled

    @property
    def reason(self) -> Optional[str]:
        return self._reason if self._cancelled.is_set() else self._parent.reason

    @property
    def is_forced(self) -> bool:
        return self._forced.is_set() or self._parent.is_forced

    async def wait_for_cancellation(self) -> None:
        waits = [asyncio.ensure_future(self._cancelled.wait()),
                 asyncio.ensure_future(self._parent.wait_for_cancellation())]
        try:
            await asyncio.wait(waits, return_when=asyncio.FIRST_COMPLETED)
        finally:
            for w in waits:
                w.cancel()


class CancellationManager:
    """Manages cancellation tokens and enforces timeouts."""
    
    def __init__(self, default_cleanup_timeout: float = 10.0, monitor_interval: float = 1.0):
        self.default_cleanup_timeout = default_cleanup_timeout
        self.monitor_interval = monitor_interval
        self._tokens: Dict[str, CancellationToken] = {}
        self._tasks: Dict[str, asyncio.Task] = {}
        self._protected: Set[str] = set()  # cleanup requests no cascade cancels (protect)
        # a run's request -> its session; per session, work that outlives its run (on_session_cancel)
        self._request_sessions: Dict[str, str] = {}
        self._session_listeners: Dict[str, Dict[str, Callable[[], None]]] = {}
        self._monitor_task: Optional[asyncio.Task] = None
        self._shutdown = asyncio.Event()
        # cancel_new: the reason every new token is made cancelled with, and how soon it is forced (None: its own)
        self._new_cancelled: Optional[tuple[str, Optional[float]]] = None

    def create_token(self, request_id: str, cleanup_timeout: Optional[float] = None, *,
                     session_id: Optional[str] = None) -> CancellationToken:
        """Create a new cancellation token; ``session_id``: the session it is a run of (on_session_cancel)."""
        timeout = cleanup_timeout or self.default_cleanup_timeout
        token = CancellationToken(request_id, timeout)
        if self._new_cancelled is not None:
            reason, force_within = self._new_cancelled
            token.cancel(reason)
            if force_within is not None:
                token.hurry(force_within)
        self._tokens[request_id] = token
        if session_id:
            self._request_sessions[request_id] = session_id
        
        # Start monitor if not running
        if not self._monitor_task or self._monitor_task.done():
            self._monitor_task = asyncio.create_task(self._monitor_timeouts())
        
        return token
    
    def get_token(self, request_id: str) -> Optional[CancellationToken]:
        """Get existing token."""
        return self._tokens.get(request_id)
    
    def on_session_cancel(self, session_id: str, key: str, callback: Callable[[], None]) -> None:
        """Call ``callback`` once when any run of ``session_id`` is cancelled: for work that outlives the run
        that started it, which the request prefix does not reach."""
        self._session_listeners.setdefault(session_id, {})[key] = callback

    def drop_session_cancel(self, session_id: str, key: str) -> None:
        listeners = self._session_listeners.get(session_id)
        if listeners is not None:
            listeners.pop(key, None)
            if not listeners:
                del self._session_listeners[session_id]

    def has_session_work(self, session_id: str) -> bool:
        return session_id in self._session_listeners

    def _cancelled(self, token_id: str, token: CancellationToken, reason: Optional[str] = None) -> None:
        token.cancel(reason)
        self._tell_session(token_id)

    def _tell_session(self, token_id: str) -> None:
        session_id = self._request_sessions.get(token_id)
        if session_id is not None:
            self.cancel_session(session_id)

    def cancel_all(self, reason: str, *, force_within: Optional[float] = None) -> int:
        """Cancel every token not cancelled yet, with ``reason`` -- the process stops (``SHUTDOWN``): each run ends
        at its next step, as on a cancel, and its caller reads the reason. Protected requests too: no cleanup
        outlives the process. ``force_within``: every token, one cancelled before too, is force-cancelled at most
        that many seconds from now (hurry). How many it cancelled."""
        live = [(token_id, token) for token_id, token in list(self._tokens.items()) if not token.is_cancelled]
        # Every token carries the reason before any session listener runs: one stops a sub-agent with a plain
        # cancel_request (the sub-agent manager's stop), which reached a token still waiting its turn here first.
        for _token_id, token in live:
            token.cancel(reason)
        for token_id, _token in live:
            self._tell_session(token_id)
        if force_within is not None:
            for token in list(self._tokens.values()):
                token.hurry(force_within)
        if live:
            logger.info("Cancelled %d request(s): %s", len(live), reason)
        return len(live)

    def cancel_new(self, reason: Optional[str], *, force_within: Optional[float] = None) -> None:
        """From now on every token is made cancelled with ``reason`` (None: no longer), forced within
        ``force_within`` seconds -- the process stops: a run that starts after cancel_all (a call retried, a
        sub-agent started before its caller read its own cancel) ends before its first step instead of making its
        first model call."""
        self._new_cancelled = (reason, force_within) if reason is not None else None

    def cancel_session(self, session_id: str) -> None:
        """Stop the work bound to ``session_id``; each callback dropped before called, as it may cancel its
        way back here."""
        for key, callback in list(self._session_listeners.get(session_id, {}).items()):
            self.drop_session_cancel(session_id, key)
            try:
                callback()
            except Exception:  # noqa: BLE001 - one failing must not keep the others from the cancel
                logger.warning("Session cancel listener %s of %s failed", key, session_id, exc_info=True)

    def cancel_request(self, request_id: str) -> bool:
        """Request cancellation of a specific request and all its sub-requests."""
        cancelled_count = 0
        
        # First, try exact match
        token = self._tokens.get(request_id)
        if token and not self._is_protected(request_id):
            self._cancelled(request_id, token)
            cancelled_count += 1
        
        # Then, find all tokens with request_id as prefix (for tool-specific request IDs like "abc123_001")
        cancelled_count += self.cancel_sub_requests(request_id)
        
        if cancelled_count > 0:
            logger.info("Cancelled %d request(s) with ID prefix '%s'", cancelled_count, request_id)
            return True
        
        logger.warning("No cancellation tokens found for request ID '%s'", request_id)
        return False
    
    def protect(self, request_id: str) -> None:
        """Keep ``request_id`` and its sub-requests out of every cascade -- cancel_request of an id above it,
        cancel_sub_requests: cleanup work that must run to its end while the requests around it are cancelled.
        The timeout monitor's forced cancel of a cancelled prefix still reaches it."""
        self._protected.add(request_id)

    def unprotect(self, request_id: str) -> None:
        self._protected.discard(request_id)

    def _is_protected(self, token_id: str) -> bool:
        return any(in_request_tree(token_id, kept) for kept in self._protected)

    def cancel_sub_requests(self, request_id: str) -> int:
        """Cancel the sub-requests of a request (ids ``<request_id>_...``), not the request itself.

        Its own token stays uncancelled, so the timeout monitor never force-cancels its whole prefix --
        sub-requests it starts afterwards (cleanup work) are not cut. Nor are protected ones (``protect``).
        """
        cancelled_count = 0
        for token_id, token in list(self._tokens.items()):
            if token_id.startswith(request_id + "_") and not self._is_protected(token_id):
                self._cancelled(token_id, token)
                cancelled_count += 1
        return cancelled_count

    def register_task(self, request_id: str, task: asyncio.Task) -> None:
        """Register a task for potential forced cancellation."""
        self._tasks[request_id] = task
    
    def cancel_tasks_by_prefix(self, request_id_prefix: str) -> int:
        """Cancel all tasks with the given request ID prefix."""
        cancelled_count = 0
        
        for task_id, task in list(self._tasks.items()):
            if in_request_tree(task_id, request_id_prefix):
                if not task.done():
                    task.cancel()
                    cancelled_count += 1
                    logger.info("Force cancelled task for %s", task_id)
        
        return cancelled_count
    
    def unregister_request(self, request_id: str) -> None:
        """Clean up after request completion."""
        self._tokens.pop(request_id, None)
        self._tasks.pop(request_id, None)
        self._request_sessions.pop(request_id, None)
    
    async def _monitor_timeouts(self) -> None:
        """Monitor for cleanup timeouts and force cancellation."""
        while not self._shutdown.is_set():
            try:
                for request_id, token in list(self._tokens.items()):
                    if token.should_force() and not token.is_forced:
                        token.force()
                        
                        # Force cancel all tasks with this prefix (main and tool-specific)
                        cancelled = self.cancel_tasks_by_prefix(request_id)
                        if cancelled:
                            logger.warning("Force cancelled %d task(s) for %s", cancelled, request_id)
                
                # Check at configured interval
                await asyncio.sleep(self.monitor_interval)
            except Exception as e:
                logger.error("Error in cancellation monitor: %s", e)
                await asyncio.sleep(self.monitor_interval)
    
    async def shutdown(self) -> None:
        """Shutdown the cancellation manager."""
        self._shutdown.set()
        if self._monitor_task:
            self._monitor_task.cancel()
            try:
                await self._monitor_task
            except asyncio.CancelledError:
                pass


# Global cancellation manager instance
_cancellation_manager: Optional[CancellationManager] = None


def get_cancellation_manager() -> CancellationManager:
    """Get the global cancellation manager."""
    global _cancellation_manager
    if _cancellation_manager is None:
        _cancellation_manager = CancellationManager()
    return _cancellation_manager


def configure_cancellation_manager(cleanup_timeout: float = 10.0, monitor_interval: float = 1.0) -> None:
    """Configure the global cancellation manager with custom timeouts.

    Call once at process bootstrap (bootstrap_servers). Idempotent for
    unchanged values: replacing the manager orphans every token/task
    registered in the old instance (their cancellation silently stops
    working), so a re-call with identical settings must NOT swap it —
    historically this ran in every Agent.__init__ and did exactly that.
    """
    global _cancellation_manager

    if _cancellation_manager is not None:
        # Same settings → keep the live manager and all its registered tokens.
        if (_cancellation_manager.default_cleanup_timeout == cleanup_timeout
                and _cancellation_manager.monitor_interval == monitor_interval):
            return
        # Changed settings → shut the old manager down gracefully first.
        # Loud warning when live tokens exist: replacing the manager orphans
        # them (their cancellation silently stops firing) — if this appears in
        # logs outside process bootstrap, something reconfigures too late.
        live_tokens = len(getattr(_cancellation_manager, "_tokens", {}))
        if live_tokens:
            logger.warning(
                "Replacing cancellation manager with %d live token(s) — their "
                "cancellation will no longer fire (reconfigure after bootstrap?)",
                live_tokens)
        import asyncio
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # Schedule shutdown for later if we're in an event loop
                loop.create_task(_cancellation_manager.shutdown())
        except Exception:
            pass  # Ignore shutdown errors during reconfiguration

    # Create new manager with updated configuration
    _cancellation_manager = CancellationManager(
        default_cleanup_timeout=cleanup_timeout,
        monitor_interval=monitor_interval
    )
    logger.info("Configured cancellation manager: cleanup_timeout=%.1fs, monitor_interval=%.1fs",
                cleanup_timeout, monitor_interval)


@asynccontextmanager
async def cancellable_operation(request_id: str, cleanup_timeout: float = 10.0):
    """Context manager for cancellable operations."""
    manager = get_cancellation_manager()
    token = manager.create_token(request_id, cleanup_timeout)
    
    try:
        yield token
    finally:
        # Run cleanup if cancelled
        if token.is_cancelled:
            await token.cleanup()
        manager.unregister_request(request_id)


class CancellationError(Exception):
    """Raised when operation is cancelled."""
    
    def __init__(self, request_id: str, forced: bool = False):
        self.request_id = request_id
        self.forced = forced
        msg = f"Operation {request_id} was {'force ' if forced else ''}cancelled"
        super().__init__(msg)