"""Adding thoughts and branches to a session, and the branch tree."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any

from agent_system.utils.id import short_id

from .base import ThinkingBase
from .models import Branch, SessionState, Thought

logger = logging.getLogger(__name__)


class ThoughtOps(ThinkingBase):
    """Adding thoughts and branches to a session, and the branch tree."""

    def _create_branch(
        self,
        session: SessionState,
        branch_id: str,
        branch_from_thought: int
    ) -> Branch:
        """Create new branch from existing thought."""
        if branch_id in session.branches:
            raise ValueError(f"Branch '{branch_id}' already exists")

        # Find the thought we're branching from to determine parent branch
        source_thought = None
        for t in session.thoughts:
            if t.number == branch_from_thought:
                source_thought = t
                break

        if source_thought is None:
            raise ValueError(f"Thought #{branch_from_thought} not found")

        # Parent branch is the branch of the thought we're branching from
        parent_branch_id = source_thought.branch_id

        branch = Branch(
            branch_id=branch_id,
            parent_branch=parent_branch_id,
            branched_from_thought=branch_from_thought,
            created_at=datetime.now()
        )
        session.branches[branch_id] = branch
        session.current_branch = branch_id
        logger.info(
            f"Created branch '{branch_id}' from thought {branch_from_thought} "
            f"(parent: '{parent_branch_id}')"
        )
        return branch

    def _add_thought(
        self,
        session: SessionState,
        thought_content: str,
        thought_number: int,
        is_revision: bool = False,
        revises_thought: int | None = None
    ) -> Thought:
        """Add thought to current branch (or to original branch if revision)."""
        # Generate unique event ID
        event_id = short_id()

        # Determine target branch for this thought
        target_branch_id = session.current_branch

        # Handle revision - find original thought and use its branch
        if is_revision and revises_thought is not None:
            # Find most recent version of the thought being revised (across all branches)
            latest_version = None
            for t in reversed(session.thoughts):
                if t.number == revises_thought:
                    latest_version = t
                    break

            if latest_version:
                # Revision goes to the same branch as the original thought
                target_branch_id = latest_version.branch_id
                logger.debug(
                    f"Revision of thought #{revises_thought} assigned to original branch '{target_branch_id}'"
                )

        target_branch = session.branches[target_branch_id]

        thought = Thought(
            event_id=event_id,
            number=thought_number,
            content=thought_content,
            timestamp=datetime.now(),
            branch_id=target_branch_id,
            is_revision=is_revision,
            revises_thought=revises_thought
        )

        # Build revision history if revising
        if is_revision and revises_thought is not None:
            latest_version = None
            for t in reversed(session.thoughts):
                if t.number == revises_thought:
                    latest_version = t
                    break

            if latest_version:
                # Copy existing revision history and add this version
                thought.revision_history = latest_version.revision_history.copy()
                thought.revision_history.append({
                    "event_id": latest_version.event_id,
                    "timestamp": latest_version.timestamp.isoformat(),
                    "content": latest_version.content,
                    "branch_id": latest_version.branch_id
                })

        target_branch.thoughts.append(thought)
        session.thoughts.append(thought)
        session.actual_thoughts += 1

        return thought

    def _get_branch_tree(self, session: SessionState) -> dict[str, Any]:
        """Get branch tree visualization."""
        tree = {}
        for branch_id, branch in session.branches.items():
            branch_info = {
                "branched_from": branch.branched_from_thought,
                "thoughts_count": len(branch.thoughts),
                "active": branch.active,
                "created_at": branch.created_at.isoformat()
            }
            # Only include parent if it's not None (avoid null values for Gemini compatibility)
            if branch.parent_branch is not None:
                branch_info["parent"] = branch.parent_branch
            
            tree[branch_id] = branch_info
        return tree
