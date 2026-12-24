"""The tools: think (execute), clear the history, summarize."""

from __future__ import annotations

import logging
from typing import Any

from agent_system.utils.params import as_bool

from .models import SessionState, ThoughtArgs, _as_whole, _read_thought_args, _tell
from .thoughts import ThoughtOps

logger = logging.getLogger(__name__)


class ThinkingTools(ThoughtOps):
    """The tools: think (execute), clear the history, summarize."""

    async def execute(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Main tool entry point - called when tool name matches server name ({{name}}).

        Main tool for sequential thinking - generates chain of thought.

        Tool name: {{ name }} → e.g., 'sequential_thinking'
        Method is called directly (no prefix to strip since tool name = plugin name).
        """
        # Initialize status early to avoid UnboundLocalError in exception handler
        status = None
        try:
            # Cleanup old sessions first
            self._cleanup_old_sessions()
            args = _read_thought_args(params)
            # Get status context (optional for direct test calls)
            status = params.get("_status")
            # Get agent session ID if available (for hook mapping)
            agent_session_id = params.get("_session_id")

            cached = await self._cached_answer(args, status)
            if cached is not None:
                return cached

            # The checks run against the session as it is, WITHOUT creating it
            # or touching it: a refused call used to leave an empty session
            # behind, which the hook then showed as the conversation's active one.
            refusal = self._refusal(args, agent_session_id)
            if refusal:
                await _tell(status, "error", refusal)
                return {"status": "error", "error": refusal}

            # All checks passed: only now is the session created or touched.
            session = self._get_or_create_session(args.session_id, agent_session_id)
            number = await self._place_thought(session, args, status)
            warnings = await self._update_estimate(session, args, status)
            return await self._thought_answer(session, args, number, warnings, status)

        except Exception as e:
            logger.info(f"Error in sequentialthinking: {e}")
            # Try to get status for error reporting, but don't fail if not available
            await _tell(status, "error", f"Failed to add thought: {str(e)}")
            return {"status": "error", "error": str(e)}

    async def _cached_answer(self, args: ThoughtArgs, status: Any) -> dict[str, Any] | None:
        """The answer of an earlier call with the same idempotency key, or None."""
        key = args.idempotency_key
        if not key or key not in self._idempotency_cache:
            return None
        cached_event_id = self._idempotency_cache[key]
        # The end fired here before, i.e. BEFORE the cached thought was
        # found. On a miss the code falls through and writes a NEW
        # thought whose real end is then dropped (StatusScope.ended).
        for s in self._sessions.values():
            for t in s.thoughts:
                if t.event_id == cached_event_id:
                    await _tell(status, "end",
                                f"Idempotent hit: thought #{t.number} in session "
                                f"{s.session_id} ({len(s.thoughts)} thoughts, "
                                f"key={key[:8]}...)")
                    return {
                        "status": "success",
                        "session_id": s.session_id,
                        "event_id": t.event_id,
                        "current_thought_number": t.number,
                        "client_thought_number": args.thought_number,
                        "recorded_thoughts_count": len(s.thoughts),
                        "total_thoughts_estimate": s.total_thoughts_estimate,
                        "next_thought_needed": args.next_thought_needed,
                        "progress": f"Thought {s.last_number}/{max(s.last_number, s.total_thoughts_estimate)}",
                        "branch": s.current_branch,
                        "thought_history": [],  # Minimal response for cached
                        "warnings": ["Idempotent request - returned cached result"]
                    }
        return None

    def _refusal(self, args: ThoughtArgs, agent_session_id: Any) -> str | None:
        """Why this thought cannot be taken: first the arguments alone, then against the
        session as it is, found but not created."""
        if args.thought_number < 1:
            return "thought_number must be >= 1"
        if args.total_thoughts < 1:
            return "total_thoughts must be >= 1"
        if not args.thought.strip():
            return "thought content cannot be empty"
        existing = self._find_session(args.session_id, agent_session_id)
        known_thoughts = existing.thoughts if existing else []
        known_branches = set(existing.branches) if existing else {"main"}
        if args.is_revision:
            if args.revises_thought is None:
                return "revises_thought is required when is_revision=true"
            if args.revises_thought < 1:
                return "revises_thought must be >= 1"
            if not any(t.number == args.revises_thought for t in known_thoughts):
                logger.info(f"Thought #{args.revises_thought} not found in session {args.session_id}")
                return f"Thought #{args.revises_thought} not found in session"
        # Check feature flags
        if args.is_revision and not self.enable_revisions:
            return "Revisions are disabled"
        if args.branch_id and not self.enable_branching:
            return "Branching is disabled"
        creates_branch = (args.branch_from_thought is not None and args.branch_id
                          and args.branch_id not in known_branches)
        if creates_branch and not any(t.number == args.branch_from_thought for t in known_thoughts):
            return f"Thought #{args.branch_from_thought} not found"
        if args.branch_id and args.branch_from_thought is None and args.branch_id not in known_branches:
            return f"Branch '{args.branch_id}' not found"
        return None

    async def _place_thought(self, session: SessionState, args: ThoughtArgs, status: Any) -> int:
        """Switch or create the branch, add the thought; its server-assigned number."""
        # Server-assigned thought number: a revision keeps the number it
        # revises; a new thought gets the next one. Counting from
        # actual_thoughts (which includes revisions) left a gap after
        # every revision.
        revises = args.revises_thought if args.is_revision else None
        number = revises if revises is not None else session.last_number + 1

        branch_id = args.branch_id
        if args.branch_from_thought is not None and branch_id:
            if branch_id in session.branches:
                # Silently switch to existing branch instead of erroring
                logger.debug(
                    "Branch '%s' already exists in session %s — switching to it",
                    branch_id, args.session_id,
                )
                session.current_branch = branch_id
            else:
                await _tell(status, "progress",
                            f"Creating branch '{branch_id}' from thought {args.branch_from_thought}")
                self._create_branch(session, branch_id, args.branch_from_thought)
        elif branch_id:
            # Switching to an existing branch (checked above)
            session.current_branch = branch_id

        if revises is not None:
            await _tell(status, "progress", f"Revising thought {revises} with new insights")

        # Add thought with server-assigned number (ensures no gaps)
        self._add_thought(session, args.thought, number, args.is_revision, args.revises_thought)
        if not args.is_revision:
            session.last_number = number
        return number

    async def _update_estimate(self, session: SessionState, args: ThoughtArgs, status: Any) -> list[str]:
        """Move the estimate, clamp it, bound the history; the warnings for the answer."""
        warnings = []
        total_thoughts = args.total_thoughts
        # The last condition: an estimate held constant, as the schema asks,
        # equals the stored one and skipped the clamp once it was overtaken.
        if (args.needs_more_thoughts or total_thoughts != session.total_thoughts_estimate
                or total_thoughts < session.last_number):
            old_estimate = session.total_thoughts_estimate

            # Auto-clamp: the estimate must not be below the thoughts so far
            # (revisions do not count: they repeat a step, not add one)
            if total_thoughts < session.last_number:
                warnings.append(
                    f"total_thoughts ({total_thoughts}) < recorded thoughts "
                    f"({session.last_number}), adjusted to {session.last_number}"
                )
                total_thoughts = session.last_number
                # Use the already-parsed local (old_estimate), NOT
                # params['total_thoughts']: callers may send camelCase
                # 'totalThoughts', so the subscript raised KeyError here -
                # AFTER the thought was already persisted and the counter
                # advanced, leaving the caller told 'error' while the state
                # had actually changed.
                logger.info(
                    f"Auto-clamped total_thoughts from {old_estimate} "
                    f"to {total_thoughts} for session {session.session_id}"
                )

            # Warn if needs_more_thoughts but estimate not increased
            if args.needs_more_thoughts and total_thoughts <= old_estimate:
                warnings.append(
                    f"needs_more_thoughts=true but estimate not increased "
                    f"({total_thoughts} <= {old_estimate})"
                )

            session.total_thoughts_estimate = total_thoughts

            if args.needs_more_thoughts:
                await _tell(status, "progress",
                            f"Adjusting complexity: {old_estimate} → {total_thoughts} thoughts")

        self._enforce_memory_limit(session)

        usage_pct = (len(session.thoughts) / session.max_history_size) * 100
        if usage_pct > 80:
            warnings.append(
                f"Memory usage: {usage_pct:.0f}% "
                f"({len(session.thoughts)}/{session.max_history_size})"
            )
            # No level= here: StatusScope.progress() takes (message, meta)
            # only, and the extra kwarg raised TypeError -- so from thought
            # 81 on, every call to this tool reported a failure although
            # the thought had already been persisted.
            await _tell(status, "progress",
                        f"Memory usage: {len(session.thoughts)}/{session.max_history_size} "
                        f"thoughts ({usage_pct:.0f}%)")
        return warnings

    async def _thought_answer(self, session: SessionState, args: ThoughtArgs, number: int,
                              warnings: list[str], status: Any) -> dict[str, Any]:
        """Record the idempotency key, build the answer, end the status."""
        # Consistent progress display: never show X/Y with X > Y
        effective_total = max(session.last_number, session.total_thoughts_estimate)
        current_thought = session.thoughts[-1]

        if args.idempotency_key:
            key = args.idempotency_key
            self._idempotency_cache[key] = current_thought.event_id
            current_thought.metadata["idempotency_key"] = key
            logger.debug(f"Cached idempotency_key={key[:8]}... → event_id={current_thought.event_id[:8]}...")

        result = {
            "status": "success",
            "session_id": session.session_id,
            "event_id": current_thought.event_id,  # UUID for this entry
            "current_thought_number": number,  # Return server number
            "client_thought_number": args.thought_number,  # Also return client's number for reference
            "recorded_thoughts_count": len(session.thoughts),  # Total recorded thoughts
            "total_thoughts_estimate": session.total_thoughts_estimate,
            "next_thought_needed": args.next_thought_needed,
            "progress": f"Thought {session.last_number}/{effective_total}",
            "branch": session.current_branch,
            "thought_history": [
                {
                    k: v for k, v in {
                        "event_id": t.event_id,
                        "number": t.number,
                        "content": t.content[:200] + "..." if len(t.content) > 200 else t.content,
                        "branch": t.branch_id,
                        "is_revision": t.is_revision,
                        "revises_thought": t.revises_thought,  # May be None
                        "timestamp": t.timestamp.isoformat()
                    }.items() if v is not None  # Filter out None values
                }
                for t in session.thoughts[-self.max_summary_thoughts:]
            ]
        }

        # Add optional fields only if they have values (avoid None)
        if warnings:
            result["warnings"] = warnings

        if self.enable_branching:
            branch_tree = self._get_branch_tree(session)
            if branch_tree:
                result["branch_summary"] = branch_tree

        complete_msg = "✓ Complete" if not args.next_thought_needed else "Continue reasoning..."
        # The number of this entry, and the thoughts so far (revisions excluded)
        await _tell(status, "end",
                    f"Thought #{number} added ({session.last_number}/{effective_total}). {complete_msg}")
        return result

    async def clear_history(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Clear thought history for a session or all sessions.

        Tool method - automatically called by generic dispatcher.
        """
        try:
            session_id = params.get("session_id")
            status = params.get("_status")

            # Helper to safely call status methods when status is available
            async def safe_status_call(method_name: str, *args, **kwargs):
                if status:
                    method = getattr(status, method_name)
                    await method(*args, **kwargs)

            if session_id:
                # Clear specific session
                if session_id not in self._sessions:
                    await safe_status_call("error", f"Session {session_id} not found")
                    return {
                        "status": "error",
                        "error": f"Session {session_id} not found"
                    }

                session = self._sessions[session_id]
                thought_count = len(session.thoughts)

                await safe_status_call(
                    "progress",
                    f"Clearing session {session_id} ({thought_count} thoughts)"
                )

                del self._sessions[session_id]
                self._forget_removed_state()

                await safe_status_call(
                    "end", f"Cleared session {session_id} ({thought_count} thoughts)")

                return {
                    "status": "success",
                    "cleared_sessions": 1,
                    "message": f"Cleared session {session_id} ({thought_count} thoughts)"
                }
            else:
                # "All" is all of the calling conversation's sessions. The
                # store is shared by every agent and user of the process, and
                # the tool used to wipe the sessions of all of them.
                agent_session_id = params.get("_session_id")
                if agent_session_id:
                    doomed = [sid for sid in self._agent_session_mapping.get(agent_session_id, [])
                              if sid in self._sessions]
                else:
                    # No conversation (a direct call, the CLI): only sessions
                    # that belong to none -- never another conversation's.
                    owned = {sid for sids in self._agent_session_mapping.values() for sid in sids}
                    doomed = [sid for sid in self._sessions if sid not in owned]
                session_count = len(doomed)

                await safe_status_call("progress", f"Clearing {session_count} session(s)")

                for sid in doomed:
                    del self._sessions[sid]
                self._forget_removed_state()

                await safe_status_call("end", f"Cleared {session_count} session(s)")

                return {
                    "status": "success",
                    "cleared_sessions": session_count,
                    "message": f"Cleared all {session_count} sessions"
                }

        except Exception as e:
            logger.info(f"Error in clear_history: {e}")
            if status:
                await safe_status_call("error", f"Failed to clear history: {str(e)}")
            return {"status": "error", "error": str(e)}

    async def get_summary(self, params: dict[str, Any]) -> dict[str, Any]:
        """
        Get summary of current thinking session.

        Tool name: {{ name }}_get_summary → e.g., 'sequential_thinking_get_summary'
        Method called after dispatcher strips prefix → 'get_summary'
        """
        status = params.get("_status")

        # Helper to safely call status methods when status is available
        async def safe_status_call(method_name: str, *args, **kwargs):
            if status:
                method = getattr(status, method_name)
                await method(*args, **kwargs)

        try:
            # Read AFTER status, and explicitly: params["session_id"] raised
            # KeyError while `status` was still unbound, so the except block
            # below reported an UnboundLocalError instead of the real reason.
            self._cleanup_old_sessions()  # an expired session is gone for the summary too
            session_id = params.get("session_id")
            if not session_id:
                await safe_status_call("error", "session_id is required")
                return {"status": "error", "error": "session_id is required"}
            max_thoughts = _as_whole(params.get("max_thoughts"), "max_thoughts",
                                     self.max_summary_thoughts)
            include_branches = as_bool(params.get("include_branches"), True, strict=True, name="include_branches")

            if session_id not in self._sessions:
                await safe_status_call("error", f"Session {session_id} not found")
                return {
                    "status": "error",
                    "error": f"Session {session_id} not found"
                }

            session = self._sessions[session_id]

            await safe_status_call(
                "progress",
                f"Generating summary for session {session_id} "
                f"({len(session.thoughts)} thoughts, {len(session.branches)} branches)"
            )

            # Get recent thoughts
            recent_thoughts = session.thoughts[-max_thoughts:] if max_thoughts > 0 else session.thoughts

            summary = {
                "status": "success",
                "session_id": session.session_id,
                "total_thoughts": len(session.thoughts),
                "current_branch": session.current_branch,
                "thoughts": [
                    {
                        k: v for k, v in {
                            "event_id": t.event_id,
                            "number": t.number,
                            "content": t.content,
                            "timestamp": t.timestamp.isoformat(),
                            "branch": t.branch_id,
                            "is_revision": t.is_revision,
                            "revises_thought": t.revises_thought,  # May be None
                            "revision_count": len(t.revision_history)
                        }.items() if v is not None  # Filter out None values
                    }
                    for t in recent_thoughts
                ],
                "created_at": session.created_at.isoformat(),
                "last_accessed": session.last_accessed.isoformat()
            }
            
            # Add branches only if requested and available
            if include_branches:
                branch_tree = self._get_branch_tree(session)
                if branch_tree:
                    summary["branches"] = branch_tree

            await safe_status_call(
                "end",
                f"Summary generated: {len(recent_thoughts)} thoughts, "
                f"{len(session.branches)} branches"
            )

            return summary

        except Exception as e:
            logger.info(f"Error in get_thought_summary: {e}")
            if status:
                await safe_status_call("error", f"Failed to generate summary: {str(e)}")
            return {"status": "error", "error": str(e)}

    # =========================================================================
    # Hook Implementation: System Prompt Injection
    # =========================================================================
