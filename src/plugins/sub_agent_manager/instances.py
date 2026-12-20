"""Sub-agent instance listing, orphan healing, lookup, info, status derivation, and archiving."""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any

from agent_system.servers.agent.components.data_notice import outside_content_in
from agent_system.services.session_store import SessionNotFoundError

from . import constants, transcript
from . import manager as sam_manager
from .common import NEVER_BEGAN, WAITS_FOR_ITS_TURN, _count_reads, _left_mid_run, _log_failure

if TYPE_CHECKING:
    from .manager import SubAgentManager
    from .server import SubAgentManagerServer

logger = logging.getLogger(__name__)


class SubAgentInstances:
    """List, info, delete/archive, ownership lookup, sibling hints, and live status derivation."""

    async def _heal_orphaned_instance(
        self: SubAgentManagerServer,
        manager: SubAgentManager,
        parent_session_id: str,
        instance_id: str,
        metadata: dict[str, Any],
        user_id: str,
        *,
        include_completed: bool,
    ) -> tuple[dict[str, Any], str, bool]:
        """Persist ``interrupted`` for a crashed run via optimistic CAS, or re-read if a live ending beat us.

        Returns ``(metadata, sub_status, should_skip)``.
        """
        logger.warning(
            f"Sub-agent {instance_id} has status='{metadata['status']}' in DB but no active task. "
            f"Marking as 'interrupted' (likely server restart or crash)."
        )
        healed = await manager.update_sub_session_metadata(
            parent_session_id=parent_session_id,
            sub_session_id=instance_id,
            # Only over what it judged: the list was read before the loop, and a run
            # that ended since -- its ending written, then its slot let go -- reads as
            # a crash on that copy. Healed anyway, a clean ending said "crashed".
            expect={key: metadata.get(key) for key in ("status", "last_used", "activity_updated_at")},
            status="interrupted",
            completed_at=datetime.now(UTC).isoformat(),
            error=(NEVER_BEGAN if metadata.get("current_activity") == WAITS_FOR_ITS_TURN
                   else "Server restarted or crashed while sub-agent was running"),
            # Clear stale activity to prevent WebUI from displaying RUNNING forever.
            current_activity=None,
            activity_updated_at=None,
        )
        if healed:
            return {**metadata, "current_activity": None, "activity_updated_at": None}, "interrupted", False
        try:
            fresh = await manager.list_sub_sessions(parent_session_id, include_completed=True)
        except Exception as error:  # the heal was quiet about a failure, so is this
            logger.warning(f"Could not re-read sub-agent {instance_id}: {error}")
            fresh = []
        metadata = next((m for m in fresh if m.get("instance_id") == instance_id), metadata)
        if not include_completed and metadata.get("status") == "archived":
            return metadata, "archived", True
        sub_status = await self._shown_status(metadata, lambda: user_id)
        return metadata, sub_status, False

    async def _count_activity_reads(self: SubAgentManagerServer, manager: SubAgentManager, user_id: str,
                                    instance_id: str) -> None:
        """A running sub-agent's activity is its tools' status lines, which can quote what it read (a page's
        title): counted for the run `list` hands it to, as its answer is (_count_reads). A background job of this
        process knows its reads; a blocking run's land in the caller's run as they happen (data_notice). ponytail:
        a run in another process is read from its stored transcript, one checkpoint behind."""
        job = self._async_jobs.get(instance_id)
        if job is not None and job.get("_reads") is not None:
            _count_reads(job["_reads"].sources)
            return
        try:
            data = await manager._session_service.session_manager.load_session(user_id, instance_id)
        except Exception as error:  # the list is answered without it, as before
            logger.debug(f"No transcript of {instance_id} to count its reads: {error}")
            return
        messages = data.get("messages") if isinstance(data, dict) else None
        _count_reads(outside_content_in(messages if isinstance(messages, list) else []))

    async def _handle_list(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'list' operation - list all sub-agents.

        Only shows sub-agents created by this plugin instance (filtered by creator_plugin).
        """
        status = params.get("_status")
        try:
            parent_session_id = params.get("_session_id")
            if not parent_session_id:
                raise ValueError("No session context available")

            include_completed = params.get("include_completed", False)
            session_service = self._extract_session_service(params)
            registry = params.get("_registry")  # Optional - won't fail if missing
            manager = self._get_manager(session_service, registry)

            # List sub-sessions - filter by this plugin instance. A run that failed or was
            # cancelled is listed too: its instance is still there to continue, and a caller that
            # did not end it itself learns of it nowhere else. Archived ones only on request.
            sub_sessions = [
                metadata for metadata in await manager.list_sub_sessions(
                    parent_session_id=parent_session_id,
                    include_completed=True,
                    creator_plugin=self.name  # Only show sub-agents created by THIS instance
                )
                if include_completed or metadata.get("status") != "archived"
            ]

            session_manager = session_service.session_manager
            user_id = manager._extract_user_id(parent_session_id, params)
            # From the parent's sub-index, as the panel counts: it loaded every transcript for it.
            counts = await sam_manager.message_counts(session_manager, user_id, parent_session_id)

            instances = []
            for metadata in sub_sessions:
                instance_id = metadata["instance_id"]
                sub_status = await self._shown_status(metadata, lambda: user_id)

                # A run left behind by a process that died: said once, here, and written, so the
                # stale activity stops reading as a run under way (the panel shows what is stored).
                if sub_status == "interrupted" and metadata["status"] != "interrupted":
                    metadata, sub_status, skip = await self._heal_orphaned_instance(
                        manager, parent_session_id, instance_id, metadata, user_id,
                        include_completed=include_completed,
                    )
                    if skip:
                        continue

                actual_message_count = counts.get(instance_id)
                if actual_message_count is None:  # no row: a sub-session older than its index, or a failed update
                    try:
                        actual_message_count = len(
                            (await session_manager.load_session(user_id, instance_id)).get("messages", []))
                    except Exception:
                        actual_message_count = metadata.get("message_count", 0)

                if metadata.get("current_activity"):
                    await self._count_activity_reads(manager, user_id, instance_id)

                instances.append({
                    "instance_id": instance_id,
                    "agent_type": metadata["agent_type"],
                    "status": sub_status,
                    "created_at": metadata["created_at"],
                    "last_used": metadata["last_used"],
                    "task_summary": metadata["task_summary"],
                    "current_activity": metadata.get("current_activity"),
                    "activity_updated_at": metadata.get("activity_updated_at"),
                    "message_count": actual_message_count
                })

            count = len(instances)
            if status:
                if count == 0:
                    await status.end("No sub-agents found")
                elif count == 1:
                    await status.end(f"Listed 1 sub-agent: {instances[0]['instance_id']}")
                else:
                    agent_ids = ", ".join(inst["instance_id"] for inst in instances[:3])
                    suffix = f", +{count-3} more" if count > 3 else ""
                    await status.end(f"Listed {count} sub-agents: {agent_ids}{suffix}")

            return {
                "instances": instances,
                "count": len(instances)
            }

        except Exception as e:
            logger.exception(f"Error in list_sub_agents: {e}")
            if status:
                await status.error(f"Failed to list sub-agents: {e}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def _archive_single_instance(
        self: SubAgentManagerServer,
        manager: SubAgentManager,
        user_id: str,
        parent_session_id: str,
        sub_id: str,
    ) -> dict[str, Any]:
        """Validate ownership and archive one sub-agent instance, returning its per-item result dict."""
        try:
            # The lookup continue and info make: an id of another session or user, or none
            # a session can have, is not found -- and was a bare ValueError from the panel.
            try:
                sub_session_data = await self._callers_sub_session(
                    manager, user_id, parent_session_id, sub_id)
            except sam_manager.CallerMistake as mistake:
                return {"instance_id": sub_id, "status": "error", "error": str(mistake)}

            agent_type = sub_session_data.get("agent_name", "unknown")

            written = await manager.update_sub_session_metadata(
                parent_session_id=parent_session_id,
                sub_session_id=sub_id,
                status="archived",
                archived_at=datetime.now(UTC).isoformat(),
                ending_unread=None,  # the caller's own: it is done with the ending
            )
            if not written:
                # It gives up quietly (parent unreadable, no sub_agents metadata, id not
                # among them) and raises nothing, so without this the caller is told
                # "archived" about an instance that is still active, still counted and
                # still pollable -- and its result has been dropped underneath it.
                return {
                    "instance_id": sub_id,
                    "status": "error",
                    "error": f"Sub-agent '{sub_id}' could not be archived",
                }

            await self._archive_job(sub_id)
            return {"instance_id": sub_id, "status": "archived", "agent_type": agent_type}
        except Exception as e:
            return {"instance_id": sub_id, "status": "error", "error": str(e)}

    async def _handle_delete(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'delete' operation - archive sub-agent(s).

        Supports both single instance_id and multiple instance_ids (array).
        """
        status = params.get("_status") if params else None

        if not params:
            if status:
                await status.error("Delete: params is None")
            return {"status": "error", "error": "Invalid parameters (None)"}

        try:
            instance_id = params.get("instance_id")
            instance_ids = params.get("instance_ids", [])
            if isinstance(instance_ids, str):  # one id, not a list of its characters
                instance_ids = [instance_ids]

            ids_to_delete: list[str] = []
            if instance_id:
                ids_to_delete.append(instance_id)
            if instance_ids:
                ids_to_delete.extend(instance_ids)

            # Deduplicate while preserving order
            ids_to_delete = list(dict.fromkeys(ids_to_delete))

            if not ids_to_delete:
                if status:
                    await status.error("Delete: 'instance_id' or 'instance_ids' is required")
                return {"status": "error", "error": "Missing required parameter: 'instance_id' or 'instance_ids'"}

            parent_session_id = params.get("_session_id")
            if not parent_session_id:
                raise ValueError("No session context available")

            registry = params.get("_registry")  # Optional
            session_service = self._extract_session_service(params)
            manager = self._get_manager(session_service, registry)
            user_id = manager._extract_user_id(parent_session_id, params)

            if status and len(ids_to_delete) > 1:
                await status.progress(f"Archiving {len(ids_to_delete)} sub-agents...")

            results: list[dict[str, Any]] = []
            archived_count = 0
            for sub_id in ids_to_delete:
                item = await self._archive_single_instance(manager, user_id, parent_session_id, sub_id)
                results.append(item)
                if item["status"] == "archived":
                    archived_count += 1

            if len(ids_to_delete) == 1:
                result = results[0]
                if result["status"] == "archived":
                    if status:
                        await status.end(f"Archived sub-agent {result['instance_id']} (type: {result.get('agent_type', 'unknown')})")
                    return {
                        "instance_id": result["instance_id"],
                        "status": "archived",
                        "message": f"Sub-agent '{result['instance_id']}' archived successfully"
                    }
                if status:
                    await status.error(result.get("error", "Unknown error"))
                return result

            failed_count = len(ids_to_delete) - archived_count
            if status:
                if failed_count == 0:
                    await status.end(f"Archived {archived_count} sub-agents")
                else:
                    await status.end(f"Archived {archived_count}/{len(ids_to_delete)} sub-agents ({failed_count} failed)")

            return {
                "status": "completed",
                "archived_count": archived_count,
                "failed_count": failed_count,
                "total": len(ids_to_delete),
                "results": results
            }

        except Exception as e:
            logger.exception(f"Error in delete_sub_agent: {e}")
            if status:
                await status.error(f"Failed to delete sub-agent: {e}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def _known_instance_hint(self: SubAgentManagerServer, manager: SubAgentManager,
                                   parent_session_id: str) -> str:
        """A one-line hint for a 'not found' error: what instance_id would have worked.

        Built after production hit this on 2026-09-16: a coordinator asked for
        info on an instance_id it had assembled itself from another instance's
        label and a third one's numeric suffix -- neither expired nor
        mistyped, just never issued. A bare "not found" gives a guessing agent
        nothing to correct itself with; naming the real siblings does.
        """
        try:
            known = await manager.list_sub_sessions(parent_session_id, include_completed=True)
        except Exception:
            return "Could not look up this session's sub-agents either."
        if not known:
            return "This session has no sub-agents at all -- 'create' one first."
        # The most recently used first, as `list_sub_sessions` sorts them, and not all of them: a
        # long coordinator session has hundreds, and every one of them went into the model's context.
        ids = [m["instance_id"] for m in known if m.get("instance_id")]
        named = ", ".join(ids[:constants.HINT_IDS]) + (
            f" and {len(ids) - constants.HINT_IDS} more ('list' with include_completed names them)"
            if len(ids) > constants.HINT_IDS else "")
        return f"This session's sub-agents are: {named}. Use the instance_id exactly as returned, never assembled from a label and a guessed number."

    async def _callers_sub_session(self: SubAgentManagerServer, manager: SubAgentManager, user_id: str,
                                   parent_session_id: str, instance_id: str) -> dict[str, Any]:
        """The session of the caller's sub-agent `instance_id`. CallerMistake for an id that names
        none: one never issued, one of another session, or one no session id can be -- a label or a
        quoted id, which `load_session` refuses as a bare ValueError, as it does a corrupt file."""
        session_manager = manager._session_service.session_manager
        sub_session_data = None
        try:
            session_manager._validate_session_id(instance_id)
        except ValueError:
            pass  # no session is called that
        else:
            try:
                sub_session_data = await session_manager.load_session(user_id, instance_id)
            except (FileNotFoundError, SessionNotFoundError):
                pass
        if sub_session_data is None:
            raise sam_manager.CallerMistake(
                f"Sub-agent '{instance_id}' not found. "
                f"{await self._known_instance_hint(manager, parent_session_id)}"
            )
        parent_link = sub_session_data.get("parent_session", {}).get("session_id")
        if parent_link != parent_session_id:
            raise sam_manager.CallerMistake(
                f"Sub-agent '{instance_id}' does not belong to current session "
                f"(actual_parent={parent_link}, caller={parent_session_id})"
            )
        return sub_session_data

    async def _handle_info(self: SubAgentManagerServer, params: dict[str, Any]) -> dict[str, Any]:
        """Handle 'info' operation - read a sub-agent's transcript, paged.

        Mirrors a file-reading tool's offset/limit model rather than a fixed
        snapshot: most calls just want the tail (the default -- omit
        'offset'), but a coordinator that needs to audit or resume precise
        context has to be able to page through the FULL transcript, not be
        stuck with a six-message, 200-character peephole. See 'window' in the
        response to know whether there is more to page through.
        """
        status = params.get("_status") if params else None

        if not params:
            if status:
                await status.error("Info: params is None")
            return {"status": "error", "error": "Invalid parameters (None)"}

        try:
            parent_session_id = params.get("_session_id")
            if not parent_session_id:
                raise ValueError("No session context available")

            instance_id = params.get("instance_id")
            if not instance_id:
                if status:
                    await status.error("Info: 'instance_id' is required")
                return {"status": "error", "error": "Missing required parameter: 'instance_id'"}

            session_service = self._extract_session_service(params)
            registry = params.get("_registry")
            manager = self._get_manager(session_service, registry)
            user_id = manager._extract_user_id(parent_session_id, params)
            session_manager = manager._session_service.session_manager

            sub_session_data = await self._callers_sub_session(manager, user_id, parent_session_id, instance_id)

            messages = sub_session_data.get("messages", [])
            total = len(messages)
            # what it read is in what it says, whichever page of it this hands over (transcript.stored_result)
            _count_reads(outside_content_in(messages))
            agent_type = sub_session_data.get("agent_name")

            parent_data = await session_manager.load_session(user_id, parent_session_id)
            metadata = parent_data.get("metadata", {}).get("sub_agents", {}).get(instance_id, {})

            window_messages, window_meta = transcript.paginate_messages(
                messages,
                params,
                default_limit=self.info_default_limit,
                max_limit=self.info_max_limit,
                default_max_chars=self.info_default_max_chars,
            )

            if status:
                await status.end(
                    f"Retrieved info for {instance_id} (type: {agent_type}, "
                    f"showing {window_meta['returned']} of {total} messages)"
                )

            return {
                "instance_id": instance_id,
                "agent_type": agent_type,
                # what it is doing, as `list` says it -- stored, a running and an idle one are both "active"
                "status": await self._shown_status({**metadata, "instance_id": instance_id}, lambda: user_id)
                if metadata else "unknown",
                "created_at": metadata.get("created_at"),
                "last_used": metadata.get("last_used"),
                "message_count": total,
                "task_summary": metadata.get("task_summary"),
                "model_tier": metadata.get("model_tier"),
                "ran_on": metadata.get("ran_on"),
                "messages": window_messages,
                "window": window_meta,
            }

        except Exception as e:
            _log_failure(logger, "get_sub_agent_info", e)
            if status:
                await status.error(f"Failed to get sub-agent info: {e}")
            return {
                "status": "error",
                "error": str(e)
            }

    async def _shown_status(self: SubAgentManagerServer, metadata: dict[str, Any], user_id: Callable[[], str],
                            *, ask_runs: bool = True) -> str:
        """running, idle, or how the last run ended -- a sub-agent's state as the model and the
        injected list name it.

        Stored, an open instance is "active" whether a run is under way or not: a clean ending
        stores it too, so the word says nothing a caller can act on. A run is what tells the two
        apart -- one of this process, or the lock a run holds beside its session in any other,
        from before its first activity to after its last. An activity with neither behind it was
        left by a process that died mid-run.

        The injected list asks this before every LLM call: the lock is a probe of one file, and
        `user_id` is found only when one is asked (it scans the session directories).

        `ask_runs` False answers from the entry alone: the panel's rule for an entry whose sub-session
        is not the viewer's (web_endpoints.own_sub_sessions).
        """
        stored = metadata.get("status")
        if stored not in ("active", "running", "pending"):
            return stored or "unknown"
        instance_id = metadata.get("instance_id", "")
        if ask_runs and (self.is_agent_running(instance_id)
                         or await self._runs_in_another_process(instance_id, user_id())):
            return "running"
        if stored == "active" and not _left_mid_run(metadata):
            return "idle"
        return "interrupted"
