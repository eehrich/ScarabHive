"""The requests an agent is working on, and stopping one.

A stop goes two ways: the CancellationManager's tokens, which the tools and the runs below watch, and the request's own
event, which the step loop asks (docs/cancellation_architecture.md).
"""
from __future__ import annotations

import logging
import time
from typing import Dict, List, Optional, Any

from ....core.cancellation import get_cancellation_manager
from ....core.request_context import in_request_tree, run_at_work, run_done


logger = logging.getLogger(__name__)


class AgentRequestManager:
    """One agent's active requests. Its SessionTracker reads the same dict."""

    def __init__(self, agent_name: str):
        self._agent_name = agent_name
        
        # request id -> its entry (register_active_request)
        self._active_requests: Dict[str, Dict[str, Any]] = {}

    async def cancel_request(self, request_id: str) -> bool:
        """Cancel a request and everything below it. False when nothing of it was there to cancel."""
        logger.info("Cancelling request %s for agent %s", request_id, self._agent_name)
        
        cancellation_manager = get_cancellation_manager()
        tool_cancelled = cancellation_manager.cancel_request(request_id)
        
        # Its tasks are left to the timeout monitor: each gets its cleanup time first
        has_tasks = any(in_request_tree(task_id, request_id) for task_id in cancellation_manager._tasks)

        cancel = self._active_requests.get(request_id, {}).get("cancel")
        if cancel is not None:
            cancel.set()
        else:
            logger.debug("Request %s not found in active requests (already completed or cleaned up)", request_id)
        
        return tool_cancelled or cancel is not None or has_tasks

    def is_cancelled(self, request_id: Optional[str]) -> bool:
        """Whether the request was cancelled, by its token or by its own event; False for None."""
        if request_id:
            cancellation_manager = get_cancellation_manager()
            token = cancellation_manager.get_token(request_id)
            if token and token.is_cancelled:
                logger.debug("Request %s is cancelled (cancellation token)", request_id)
                return True
            elif token:
                logger.debug("Request %s has token but not cancelled", request_id)
            else:
                logger.debug("Request %s has no cancellation token", request_id)
                
            cancel = self._active_requests.get(request_id, {}).get("cancel")
            return cancel is not None and bool(cancel.is_set())
        return False

    def register_active_request(self, request_id: str, request_entry: Dict[str, Any]) -> None:
        """Take the request in. ``request_entry``: 'cancel' (an asyncio.Event), and 'appended' (a list) once the
        request takes messages; its start time is added."""
        request_entry['start_time'] = time.time()
        if request_id not in self._active_requests:
            run_at_work(request_id)  # its owner stays known while it runs, its caller's turn ended or not
        self._active_requests[request_id] = request_entry

    def unregister_active_request(self, request_id: str) -> None:
        if self._active_requests.pop(request_id, None) is not None:
            run_done(request_id)

    def get_active_requests(self) -> List[str]:
        return list(self._active_requests.keys())

    def get_active_requests_info(self) -> List[Dict[str, Any]]:
        """Per active request: request_id, start_time (epoch seconds), duration_seconds, is_cancelled."""
        now = time.time()
        result = []
        for request_id, entry in self._active_requests.items():
            start_time = entry.get('start_time', now)
            duration_seconds = now - start_time
            result.append({
                'request_id': request_id,
                'start_time': start_time,
                'duration_seconds': round(duration_seconds, 1),
                'is_cancelled': 'cancel' in entry and entry['cancel'].is_set()
            })
        return result
