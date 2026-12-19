"""The todo data model: task status and priority, a task, a session's collection, the errors."""

import logging
from datetime import UTC, datetime
from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, field_serializer

logger = logging.getLogger(__name__)


class TaskStatus(str, Enum):
    """Task lifecycle states"""
    NOT_STARTED = "not-started"
    IN_PROGRESS = "in-progress"
    COMPLETED = "completed"
    BLOCKED = "blocked"
    CANCELLED = "cancelled"


class TaskPriority(str, Enum):
    """Task priority levels"""
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class Task(BaseModel):
    """Core task data structure"""

    # Identity
    task_id: str = Field(..., description="Unique task identifier")
    title: str = Field(..., min_length=1, max_length=200, description="Task title")

    # Status & Progress
    status: TaskStatus = Field(default=TaskStatus.NOT_STARTED)
    progress: int = Field(default=0, ge=0, le=100, description="Completion %")

    # Priority
    priority: TaskPriority = Field(default=TaskPriority.MEDIUM)

    # Description
    description: Optional[str] = Field(default=None, max_length=2000)
    tags: List[str] = Field(default_factory=list)

    # Dependencies
    depends_on: List[str] = Field(default_factory=list, description="Blocking task IDs")
    blocks: List[str] = Field(default_factory=list, description="Tasks blocked by this")

    # Integration
    session_id: Optional[str] = Field(default=None)
    agent_name: Optional[str] = Field(default=None)

    # Timestamps
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    started_at: Optional[datetime] = Field(default=None)
    completed_at: Optional[datetime] = Field(default=None)

    # Notes
    notes: List[str] = Field(default_factory=list)

    # Metadata (system-managed, non-user-facing data)
    metadata: Dict[str, str] = Field(default_factory=dict)

    @field_serializer('created_at', 'updated_at', 'started_at', 'completed_at')
    def serialize_datetime(self, dt: Optional[datetime], _info) -> Optional[str]:
        """Serialize datetime to ISO format with 'Z' suffix for UTC."""
        if dt is None:
            return None
        # Replace '+00:00' with 'Z' for cleaner UTC timestamps
        return dt.isoformat().replace('+00:00', 'Z')


class TaskCollection(BaseModel):
    """Session-scoped task collection"""

    session_id: str
    tasks: Dict[str, Task] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: Dict[str, str] = Field(default_factory=dict)

    @field_serializer('created_at', 'updated_at')
    def serialize_datetime(self, dt: datetime, _info) -> str:
        """Serialize datetime to ISO format with 'Z' suffix for UTC."""
        return dt.isoformat().replace('+00:00', 'Z')


class TodoError(Exception):
    """Base exception for TODO plugin errors"""
    pass


class ValidationError(TodoError):
    """Task data validation failed"""
    pass


class DependencyError(TodoError):
    """Dependency constraint violated"""
    pass


class StorageError(TodoError):
    """Persistence layer error"""
    pass
