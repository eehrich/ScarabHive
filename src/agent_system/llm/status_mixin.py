"""Status reporting for LLM clients: progress lines for the status system of the agent that calls them."""

from __future__ import annotations

import logging
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from ..tools.status import StatusScope

logger = logging.getLogger(__name__)


class LLMStatusMixin:
    """Mixin that provides status reporting for LLM clients.
    
    Usage:
        class MyLLMClient(LLMClient, LLMStatusMixin):
            async def chat_tools(self, messages, tools, cancellation_token=None, status_scope=None):
                await self.report_status(status_scope, f"Calling {self.model}")
                # ... do work ...
                await self.report_status(status_scope, f"Response from {self.model}")
    """
    
    #: A message is not sent twice in a row.
    _last_status_message: Optional[str] = None
    
    async def report_status(
        self,
        status_scope: Optional["StatusScope"],
        message: str,
        force: bool = False
    ) -> None:
        """Send *message* unless there is no scope or it is the last one again (*force* sends it anyway)."""
        if status_scope is None:
            return
            
        if not force and message == self._last_status_message:
            return
            
        self._last_status_message = message
        
        try:
            await status_scope.progress(message)
        except Exception as e:
            # Never let status reporting break the LLM call
            logger.debug(f"Failed to report LLM status: {e}")
    
    def reset_status_tracking(self) -> None:
        """Reset status tracking for a new request."""
        self._last_status_message = None
