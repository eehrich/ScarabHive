"""What a client does to a run in flight, or to a session beside the runs.

Ask a run's status, cancel it, append a message to it (or, once it is over, to
its session), append to a session no run has, and create a session id. A request
id is all most of these are given, so each first makes sure the caller owns the
run it reaches (``_refuse_foreign_request``). Starting a run is in run_routes and
event_routes; the session writes are in session_writes.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from agent_system import app_state
from agent_system.api.app_context import AppContext, app_context, parse_json_object, registry_of
from agent_system.api.run_start import text_field
from agent_system.api.session_http import session_id_or_400
from agent_system.api.session_writes import (
    append_and_persist,
    resolve_agent_for_request,
    session_owner_agent,
)
from agent_system.auth.session_access import viewer
from agent_system.core.request_context import get_request_user, request_user_map
from agent_system.services.background_job_manager import JobStatus, get_background_job_manager
from agent_system.utils.id import short_id

logger = logging.getLogger(__name__)

router = APIRouter()

#: No id is longer: a caller's has 64 characters at most, and a sub-run's adds a few per level. Every id above the
#: one given is looked up, so an endless one would hold the event loop.
MAX_REQUEST_ID = 512


async def _refuse_foreign_request(request_id: str, current_user: Any, *, reaches_below: bool = False) -> bool:
    """403 unless every run the request id reaches is the caller's own, or the caller is an admin.

    A request id is all these endpoints are given. Without this, anyone signed in
    who learned one could read another user's run, stop it, or put words into it --
    which the run then acts on with its owner's tools.

    An id may be nobody's and still be somebody's run: a sub-run is named by its
    caller's id and `_…`, and forgotten by the owner map when its caller's turn ends,
    while it may work on -- so the owner is that of the nearest known run at or above
    the id. A cancel (``reaches_below``) stops every run whose id extends the one
    given, so there every known run below it counts too. A request nobody is known to
    own (a restart forgot it) is left alone here; False says so, for a caller that reaches a run of this
    process through it all the same (append_event).
    """
    if len(request_id) > MAX_REQUEST_ID:
        raise HTTPException(status_code=400, detail="invalid request_id: too long")
    if current_user is None or getattr(current_user, "role", None) == "admin":
        return True
    job_manager = get_background_job_manager()
    owners = set()
    above = request_id
    while above:
        job = await job_manager.get_job(above)
        owner = job.user_id if job is not None else get_request_user(above, default=None)
        if owner is not None:
            owners.add(owner)
            break
        above = above.rpartition("_")[0]
    if reaches_below:
        below = f"{request_id}_"
        owners.update(user for rid, user in list(request_user_map.items()) if rid.startswith(below))
        owners.update(job["user_id"] for job in await job_manager.get_all_jobs(include_completed=True)
                      if job["request_id"].startswith(below))
    if owners - {current_user.username}:
        raise HTTPException(status_code=403, detail="Access denied to this request")
    return bool(owners)


def _runs(agent: Any, request_id: str) -> bool:
    """Whether ``agent`` runs ``request_id`` in this process now."""
    try:
        return request_id in agent._request_manager.get_active_requests()
    except Exception:  # noqa: BLE001 -- an agent without a request manager runs nothing here
        return False


@router.get("/api/requests/{request_id}/status")
async def get_request_status(request_id: str, request: Request, ctx: AppContext = Depends(app_context)):
    """Get the status of a request for reconnection purposes.

    Used by the WebUI before it follows a run again after a reload: GET /events
    with an id the job manager no longer holds would start a new run. Returns
    whether the request is still running or completed. Every answer carries this start's ``boot_id``: a caller
    that took the run from an earlier one sees that the process was restarted under it.
    """
    await _refuse_foreign_request(request_id, await ctx.enforce_endpoint_security(request))
    job_manager = get_background_job_manager()
    job = await job_manager.get_job(request_id)
    # A finished run whose caller waited for it (POST /run) answers as if there had been no job: that caller had
    # the answer, and "completed" with the job's keys is what the reconcile of a job queue takes as proof that a
    # long run is done.
    if job and job.mirror and job.status != JobStatus.RUNNING:
        job = None
    if job:
        answer = {
            "request_id": request_id,
            "boot_id": app_state.boot_id,
            "status": job.status.value,
            "completed": job.status != JobStatus.RUNNING,
            "error": job.error_message,
            "sse_clients": job.sse_client_count,
            "events_buffered": len(job.events),
            # When the run began (epoch s): a caller taking it over counts its work from here
            "started_at": job.created_at,
            # When it ended (epoch s), None while it runs: a caller that watches it can be given time to see it
            "completed_at": job.completed_at,
        }
        if job.result is not None and job.status != JobStatus.RUNNING:
            answer["result"] = job.result   # the body POST /run would have answered with
        return answer

    # Without a job: the entry agent, then every other one. A run reported unknown while it works is one a job
    # queue starts a second time.
    is_active = await ctx.agent._session_tracker.is_request_active(request_id)
    if not is_active:
        is_active = await job_manager.is_request_active_anywhere(request_id)

    if is_active:
        return {
            "request_id": request_id,
            "boot_id": app_state.boot_id,
            "status": "running",
            "completed": False
        }

    # Never "completed": this process does not know the run (it was restarted under it, say), and a job queue
    # takes "completed" for success. "unknown" leaves its row to be resumed, and the web UI lets the run go.
    return {
        "request_id": request_id,
        "boot_id": app_state.boot_id,
        "status": "unknown",
        "completed": False,
        "reason": "no_active_run",
        "error": "Request not found — the server may have restarted while this run was active",
    }


@router.post("/api/requests/{request_id}/cancel")
async def cancel_request(request_id: str, request: Request, force: bool = Query(default=False),
                         ctx: AppContext = Depends(app_context)):
    """Cancel an active request by its ID.

    Delegates to ``BackgroundJobManager.cancel_job`` which is the
    single source of truth for cancellation, as the admin endpoint
    ``/admin/active-sessions/{rid}/cancel`` does.

    Args:
        request_id: The request ID to cancel
        force: If True, force-cancel after 5s if agent doesn't respond to graceful cancel
    """
    logger = logging.getLogger(__name__)
    logger.info(
        "Cancel request received for request_id=%s (force=%s)",
        request_id, force,
    )
    await _refuse_foreign_request(request_id, await ctx.enforce_endpoint_security(request), reaches_below=True)
    success = await get_background_job_manager().cancel_job(
        request_id, force_timeout=5.0 if force else 0.0,
    )
    if success:
        return {"status": "cancelled", "request_id": request_id}
    return {
        "status": "not_found",
        "request_id": request_id,
        "message": "Request not found or already completed",
    }


async def _session_owner_agent(ctx: AppContext, request: Request, sid: str, user_id: str) -> Any:
    """session_owner_agent, else the entry agent: a session whose agent is gone."""
    return await session_owner_agent(request, sid, user_id) or ctx.agent


async def _content_from(request: Request) -> str:
    """The message an append carries."""
    content = text_field(await parse_json_object(request), "content")
    if not content:
        raise HTTPException(status_code=400, detail="Missing 'content' in body")
    return content


async def _append_to_session(ctx: AppContext, request: Request, session_id: str, current_user: Any, content: str,
                             force: bool) -> dict:
    """Append to a session of the caller's and answer it, for both append routes."""
    session_id_or_400(session_id)
    logger.debug("Appending to session %s: %.120s", session_id, content)
    user_id = viewer(current_user)
    try:
        owner_agent = await _session_owner_agent(ctx, request, session_id, user_id)
        # Ownership check before mutating someone else's session (IDOR) -- against the tracker the append
        # writes, not the entry agent's (a session without an owner on disk passes there for anybody).
        await ctx.verify_session_owner(session_id, current_user, owner_agent._session_tracker)
        appended = await append_and_persist(owner_agent, session_id, content, user_id, force, entry_agent=ctx.agent)
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Failed to append to session %s: %s", session_id, e)
        raise HTTPException(status_code=500, detail=str(e))
    if not appended:
        raise HTTPException(status_code=404, detail="Session not found")
    return {"status": "appended", "session_id": session_id}


@router.post("/events/{request_id}/append")
async def append_event(
    request_id: str,
    request: Request,
    session_id: Optional[str] = Query(default=None),
    fallback: str = Query(default="session"),
    force: bool = Query(default=False),
    ctx: AppContext = Depends(app_context),
):
    """Append a user message to an existing active request or session.

    If `session_id` query parameter is provided, append directly to session.
    Body: { "content": "the user message" }

    `fallback` controls what happens when the request is not active anymore:
    - "session" (default): append to the request's persisted session (the
      message is stored but only answered by the next run).
    - "none": return 404 so the caller can start a new request instead.

    Note: When appending to a session (not an active request), the session is
    persisted to disk automatically.
    """
    current_user = await ctx.enforce_endpoint_security(request)
    user_id = viewer(current_user)
    content = await _content_from(request)
    if session_id:
        return await _append_to_session(ctx, request, session_id, current_user, content, force)

    # Mid-run appends must reach the agent instance that owns the run:
    # runs started with agent_name execute on that agent, not on the
    # default agent this endpoint is bound to.
    target_agent = await resolve_agent_for_request(
        request_id, get_background_job_manager(), registry_of(request), ctx.agent
    )
    if not await _refuse_foreign_request(request_id, current_user) and _runs(target_agent, request_id):
        # A run of this process nobody is known to own: a sub-agent's, whose caller's turn has ended and taken the
        # owner map's entries with it, works on. Its session says whose it is.
        sid = target_agent._session_tracker.get_session_for_request(request_id)
        if not sid:
            raise HTTPException(status_code=403, detail="Access denied to this request")
        await ctx.verify_session_owner(sid, current_user, target_agent._session_tracker)

    logger.debug("Append request received for request_id=%s (agent=%s): %.120s",
                 request_id, target_agent.name, content)
    try:
        appended = await target_agent.append_user_message(request_id, content)
    except HTTPException:
        # Let agent-level HTTPExceptions bubble up
        raise
    except Exception as e:
        logger.exception("Unexpected error in append_user_message for %s: %s", request_id, e)
        raise HTTPException(status_code=500, detail=str(e))

    if appended:
        # Active request - will be persisted when request completes
        return {"status": "appended", "request_id": request_id}

    if fallback == "none":
        # Caller handles the finished-run case itself (e.g. starts a new
        # request) instead of parking the message in the session unanswered.
        raise HTTPException(status_code=404, detail="Request not active")

    # If request not found/finished, try to append into the persisted session for this request
    sid = target_agent._session_tracker.get_session_for_request(request_id)
    if sid:
        await ctx.verify_session_owner(sid, current_user, target_agent._session_tracker)
        logger.debug("Request %s already finished; appending to session %s", request_id, sid)
        if await append_and_persist(target_agent, sid, content, user_id, force, entry_agent=ctx.agent):
            return {"status": "appended", "session_id": sid}

    raise HTTPException(status_code=404, detail="Request not found or already completed")


@router.post("/sessions")
async def create_session(request: Request, ctx: AppContext = Depends(app_context)):
    """Create a new session id for multi-turn conversations.

    Signed in like its neighbours, and the session is the caller's from the
    start: an empty session in the entry agent's tracker with no owner passed
    every ownership check (verify_session_owner) for anybody who learned its id.
    """
    current_user = await ctx.enforce_endpoint_security(request)
    sid = short_id()
    # Pre-create empty session in agent using the component API
    tracker = ctx.agent._session_tracker
    tracker.set_session_messages(sid, [])
    tracker.set_session_metadata(sid, {**(tracker.get_session_metadata(sid) or {}),
                                       "user_id": viewer(current_user)})
    return {"session_id": sid}


@router.post("/sessions/{session_id}/append")
async def append_to_session_endpoint(session_id: str, request: Request,
                                     force: bool = Query(default=False),
                                     ctx: AppContext = Depends(app_context)):
    """Append a user message directly to a session (no active request required).

    This endpoint adds a user message to an existing session and persists it to disk.
    """
    current_user = await ctx.enforce_endpoint_security(request)
    return await _append_to_session(ctx, request, session_id, current_user, await _content_from(request), force)
