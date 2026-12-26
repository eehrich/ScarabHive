"""What every sequential_thinking part shares: configuration and the sessions of thoughts, found per conversation, cleaned up by age and size."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any

from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.id import short_id
from agent_system.utils.params import as_bool

from .models import SessionState

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


class ThinkingBase(SchemaBasedToolServer):
    """What every sequential_thinking part shares: configuration and the sessions of thoughts, found per conversation, cleaned up by age and size."""

    #: Said once when the last session is gone, so an older block stops showing it.
    NOTHING_OPEN = "## Sequential Thinking\n\nNo active thinking session."

    def __init__(self, name: str, system_config: AgentSystemConfig, server_config: ToolServerConfig) -> None:
        """
        Initialize Sequential Thinking server.

        Args:
            name: Plugin instance name
            system_config: System-wide configuration
            server_config: Plugin-specific configuration
        """
        super().__init__(name, system_config, server_config)

        # Configuration
        self.max_history_size = int(getattr(server_config, 'max_history_size', 100))
        self.session_ttl_seconds = int(getattr(server_config, 'session_ttl_seconds', 3600))
        self.enable_branching = as_bool(getattr(server_config, 'enable_branching', True))
        self.enable_revisions = as_bool(getattr(server_config, 'enable_revisions', True))
        self.max_summary_thoughts = int(getattr(server_config, 'max_summary_thoughts', 10))

        # Session storage (in-memory)
        self._sessions: dict[str, SessionState] = {}

        # Mapping: agent_session_id → list of sequential_thinking_session_ids
        # This allows the hook to find active thinking sessions for a given conversation
        self._agent_session_mapping: dict[str, list[str]] = {}

        # Idempotency: idempotency_key → event_id (prevents duplicate entries on retry)
        self._idempotency_cache: dict[str, str] = {}

        logger.info(
            f"Sequential Thinking server '{name}' initialized - "
            f"max_history={self.max_history_size}, ttl={self.session_ttl_seconds}s, "
            f"branching={self.enable_branching}, revisions={self.enable_revisions}"
        )

    def get_template_vars(self) -> dict[str, Any]:
        """Provide custom template variables for schema rendering."""
        return {
            "name": self.name,
            "max_history_size": self.max_history_size,
            "session_ttl_seconds": self.session_ttl_seconds,
            "enable_branching": self.enable_branching,
            "enable_revisions": self.enable_revisions,
            "max_summary_thoughts": self.max_summary_thoughts,
        }

    def _find_session(self, session_id: str | None, agent_session_id: str | None) -> SessionState | None:
        """The session _get_or_create_session would return, if it exists -- without
        creating it, mapping it or refreshing its last_accessed."""
        if session_id:
            return self._sessions.get(session_id)
        valid = [self._sessions[sid] for sid in self._agent_session_mapping.get(agent_session_id, [])
                 if sid in self._sessions] if agent_session_id else []
        return max(valid, key=lambda s: s.last_accessed) if valid else None

    def _get_or_create_session(self, session_id: str | None, agent_session_id: str | None = None) -> SessionState:
        """Get existing session or create new one.

        Args:
            session_id: Sequential thinking session ID (10-char hex)
            agent_session_id: Agent conversation session ID (for hook lookup)

        Returns:
            SessionState: Existing or new session

        Behavior:
            - If session_id provided → use that specific session
            - If no session_id but agent_session_id → reuse most recent session for that agent
            - If neither provided → create completely new session
        """
        # If explicit session_id provided, use/get that specific session
        if session_id:
            if session_id in self._sessions:
                session = self._sessions[session_id]
                session.last_accessed = datetime.now()

                # Update agent session mapping if provided
                if agent_session_id and session_id not in self._agent_session_mapping.get(agent_session_id, []):
                    if agent_session_id not in self._agent_session_mapping:
                        self._agent_session_mapping[agent_session_id] = []
                    self._agent_session_mapping[agent_session_id].append(session_id)

                return session
            else:
                # Requested session doesn't exist - create new session with this explicit ID
                # Don't fall through to agent_session_id lookup
                new_id = session_id
                session = SessionState(
                    session_id=new_id,
                    created_at=datetime.now(),
                    last_accessed=datetime.now(),
                    max_history_size=self.max_history_size
                )
                self._sessions[new_id] = session

                # Add to agent session mapping if provided
                if agent_session_id:
                    if agent_session_id not in self._agent_session_mapping:
                        self._agent_session_mapping[agent_session_id] = []
                    if new_id not in self._agent_session_mapping[agent_session_id]:
                        self._agent_session_mapping[agent_session_id].append(new_id)
                    logger.debug(f"Mapped agent session {agent_session_id} → thinking session {new_id}")

                logger.info(f"Created new thinking session with explicit ID: {new_id}")
                return session

        # No explicit session_id - check for existing session via agent_session_id
        if agent_session_id and agent_session_id in self._agent_session_mapping:
            # Get most recent thinking session for this agent
            thinking_session_ids = self._agent_session_mapping[agent_session_id]
            valid_sessions = [
                self._sessions[sid] for sid in thinking_session_ids
                if sid in self._sessions
            ]
            if valid_sessions:
                # Return most recently accessed session
                session = max(valid_sessions, key=lambda s: s.last_accessed)
                session.last_accessed = datetime.now()
                logger.debug(f"Reusing thinking session {session.session_id} for agent session {agent_session_id}")
                return session

        # Create new session
        new_id = session_id or short_id(10)
        session = SessionState(
            session_id=new_id,
            created_at=datetime.now(),
            last_accessed=datetime.now(),
            max_history_size=self.max_history_size
        )
        self._sessions[new_id] = session

        # Add to agent session mapping if provided
        if agent_session_id:
            if agent_session_id not in self._agent_session_mapping:
                self._agent_session_mapping[agent_session_id] = []
            if new_id not in self._agent_session_mapping[agent_session_id]:
                self._agent_session_mapping[agent_session_id].append(new_id)
            logger.debug(f"Mapped agent session {agent_session_id} → thinking session {new_id}")

        logger.info(f"Created new thinking session: {new_id}")
        return session

    def _cleanup_old_sessions(self) -> None:
        """Remove expired sessions based on TTL."""
        now = datetime.now()
        expired = [
            sid for sid, session in self._sessions.items()
            if (now - session.last_accessed) > timedelta(seconds=self.session_ttl_seconds)
        ]
        for sid in expired:
            del self._sessions[sid]
            logger.info(f"Cleaned up expired session: {sid}")
        if expired:
            self._forget_removed_state()

    def _forget_removed_state(self) -> None:
        """Drop the mapping entries and idempotency keys of what is gone.

        Both only ever grew: clear_history left the mapping of a cleared
        session behind, and no path removed an idempotency key at all, so a
        long-running process kept one entry per key it had ever seen.
        """
        for agent_sid, thinking_sids in list(self._agent_session_mapping.items()):
            thinking_sids[:] = [sid for sid in thinking_sids if sid in self._sessions]
            if not thinking_sids:
                del self._agent_session_mapping[agent_sid]
        live = {t.event_id for s in self._sessions.values() for t in s.thoughts}
        self._idempotency_cache = {
            key: event_id for key, event_id in self._idempotency_cache.items()
            if event_id in live
        }

    def _enforce_memory_limit(self, session: SessionState) -> None:
        """Enforce memory limit by removing oldest thoughts if needed."""
        if len(session.thoughts) > session.max_history_size:
            excess = len(session.thoughts) - session.max_history_size
            # Remove oldest thoughts (keep recent ones)
            dropped_thoughts = session.thoughts[:excess]
            dropped = {t.event_id for t in dropped_thoughts}
            session.thoughts = session.thoughts[excess:]
            # The branches hold the same thoughts; untrimmed they kept every
            # thought ever written, so the limit bounded nothing.
            for branch in session.branches.values():
                branch.thoughts = [t for t in branch.thoughts if t.event_id not in dropped]
            # Only the keys of the dropped thoughts, found through the thought
            # itself: this runs on every call of a full session, so no sweep
            # over the whole cache or all sessions here.
            for t in dropped_thoughts:
                key = t.metadata.get("idempotency_key")
                if key is not None and self._idempotency_cache.get(key) == t.event_id:
                    del self._idempotency_cache[key]
            logger.warning(
                f"Memory limit reached for session {session.session_id}, "
                f"removed {excess} oldest thoughts"
            )
