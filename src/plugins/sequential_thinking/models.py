"""The thinking data model: a thought, a branch, a session, and the readers of model arguments."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, overload

from agent_system.utils.params import as_int

logger = logging.getLogger(__name__)


@overload
def _as_whole(value: Any, name: str, default: int) -> int: ...
@overload
def _as_whole(value: Any, name: str, default: None = None) -> int | None: ...
def _as_whole(value: Any, name: str, default: int | None = None) -> int | None:
    """A whole number from an int, a whole float or its text; else ValueError."""
    if value is None:
        return default
    number = as_int(value, None)
    if number is None:
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return number


def _as_flag(value: Any, default: bool, name: str) -> bool:
    """A bool from a bool, 0/1 or the text true/false; else ValueError."""
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.strip().lower() in ("true", "false"):
        return value.strip().lower() == "true"
    raise ValueError(f"{name} must be true or false, got {value!r}")


@dataclass
class Thought:
    """Single thought in reasoning chain."""

    event_id: str  # Unique UUID for this entry
    number: int
    content: str
    timestamp: datetime
    branch_id: str
    is_revision: bool = False
    revises_thought: int | None = None
    revision_history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class Branch:
    """Branch in thought tree for exploring alternatives."""

    branch_id: str
    parent_branch: str | None
    branched_from_thought: int
    created_at: datetime
    thoughts: list[Thought] = field(default_factory=list)
    active: bool = True


@dataclass
class SessionState:
    """State for a single sequential thinking session."""

    session_id: str
    created_at: datetime
    last_accessed: datetime
    thoughts: list[Thought] = field(default_factory=list)
    current_branch: str = "main"
    branches: dict[str, Branch] = field(default_factory=dict)
    total_thoughts_estimate: int = 1
    actual_thoughts: int = 0
    # Highest number a NEW thought got. A revision keeps the number it
    # revises, so it must not advance this -- actual_thoughts counts it.
    last_number: int = 0
    max_history_size: int = 100

    def __post_init__(self) -> None:
        """Initialize main branch if not exists."""
        if "main" not in self.branches:
            self.branches["main"] = Branch(
                branch_id="main",
                parent_branch=None,
                branched_from_thought=0,
                created_at=self.created_at
            )


@dataclass(frozen=True)
class ThoughtArgs:
    """The arguments of one thinking call, parsed."""

    thought: Any
    next_thought_needed: bool
    thought_number: int
    total_thoughts: int
    session_id: Any
    is_revision: bool
    revises_thought: int | None
    branch_from_thought: int | None
    branch_id: Any
    needs_more_thoughts: bool
    idempotency_key: Any


def _read_thought_args(params: dict[str, Any]) -> ThoughtArgs:
    """Read a call's arguments in snake_case or camelCase. Numbers and flags are
    parsed, not cast: int() cut 2.5 to 2 and took True as 1, and the string
    "false" was a true flag."""
    def arg(name: str, camel: str) -> Any:
        return params.get(name, params.get(camel))

    return ThoughtArgs(
        thought=params.get("thought", ""),
        next_thought_needed=_as_flag(arg("next_thought_needed", "nextThoughtNeeded"), True,
                                     "next_thought_needed"),
        thought_number=_as_whole(arg("thought_number", "thoughtNumber"), "thought_number", 1),
        total_thoughts=_as_whole(arg("total_thoughts", "totalThoughts"), "total_thoughts", 5),
        session_id=arg("session_id", "sessionId"),
        is_revision=_as_flag(arg("is_revision", "isRevision"), False, "is_revision"),
        revises_thought=_as_whole(arg("revises_thought", "revisesThought"), "revises_thought"),
        branch_from_thought=_as_whole(arg("branch_from_thought", "branchFromThought"),
                                      "branch_from_thought"),
        branch_id=arg("branch_id", "branchId"),
        needs_more_thoughts=_as_flag(arg("needs_more_thoughts", "needsMoreThoughts"), False,
                                     "needs_more_thoughts"),
        idempotency_key=arg("idempotency_key", "idempotencyKey"),
    )


async def _tell(status: Any, method: str, message: str) -> None:
    """Report on the call's status scope when there is one (direct test calls have none)."""
    if status:
        await getattr(status, method)(message)
