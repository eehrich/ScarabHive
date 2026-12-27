"""GET/POST /events: a run streamed as SSE through a background job, and reconnects to it.

The run is a BackgroundJob (services/background_job_manager.py): it goes on when its client leaves, and a client
that lost the stream reattaches by request id and reads on from the job's buffer. What a run is, from the request
to its last save, is in run_start, shared with POST /run.
"""
from __future__ import annotations

import logging
import time
from contextlib import aclosing
from typing import AsyncIterator, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from agent_system import app_state
from agent_system.api.app_context import AppContext, app_context, parse_json_object
from agent_system.api.run_start import (
    RunAsked,
    asked_from,
    follow_lines,
    job_lines,
    run_for,
    sse_data,
    sse_response,
    validate_client_request_id,
)
from agent_system.auth.cross_site import any_page_can_send
from agent_system.auth.session_access import viewer
from agent_system.core.request_context import register_request_user
from agent_system.servers.agent.components.status_forwarding import RunSaid, of_a_run_kept_nowhere, said_by
from agent_system.services.background_job_manager import BackgroundJob, JobStatus, get_background_job_manager
from agent_system.utils.id import short_id

logger = logging.getLogger(__name__)

router = APIRouter()


def _seen(request: Request) -> int:
    """``catch_up=skip&seen=N``: the client has just loaded this session, and that load told it the run had sent N
    events by then. What they say is in the messages it shows, so it reads on from event N; 0 replays the buffer."""
    if request.query_params.get("catch_up") != "skip":
        return 0
    try:
        return max(0, int(request.query_params.get("seen", "")))
    except ValueError:
        return 0


def _passed_over(buffered: list, emitted: int, cursor: int) -> list[str]:
    """The lines a skip to ``cursor`` passes over that no message holds yet: the tool calls of a run under this one
    that no session keeps (a coding CLI as the model) -- without them its box starts empty again."""
    return [sse_data(event) for event in buffered[:max(0, cursor - (emitted - len(buffered)))]
            if of_a_run_kept_nowhere(event)]


async def _followed_sub_run(ctx: AppContext, said: RunSaid, session_id: Optional[str], cursor: int) -> AsyncIterator[str]:
    """A sub-agent's run, which has no job: what it says is kept, and followed from there."""
    yield ":ok\n\n"
    yield sse_data({"type": "reconnect", "request_id": said.run_id, "session_id": session_id,
                    "agent_name": said.agent or None, "status": "completed" if said.ended else "running",
                    "message": "Following a sub-agent's run"})
    for line in _passed_over(*said.since(0), cursor):
        yield line
    async with aclosing(follow_lines(ctx, said, cursor)) as lines:
        async for line in lines:
            yield line


async def _rejoined(ctx: AppContext, job: BackgroundJob, cursor: int) -> AsyncIterator[str]:
    """A job for a client that comes back to it."""
    yield ":ok\n\n"
    told = {
        "type": "reconnect",
        "request_id": job.request_id,
        "session_id": job.actual_session_id or job.session_id,
        "agent_name": job.agent_name,
        "llm_profile": job.llm_profile,
        "llm_params": job.llm_params,
        "llm_tiers": job.llm_tiers,
        "status": job.status.value,
        "task": job.task_description,
        "created_at": job.created_at,
        "message": f"Reconnected to running job (started {int(time.time() - job.created_at)}s ago)",
    }
    if job.last_status_message:
        told["last_status"] = job.last_status_message
    yield sse_data(told)
    for line in _passed_over(*job.events_from(0), cursor):
        yield line
    async with aclosing(job_lines(ctx, job, cursor)) as lines:
        async for line in lines:
            yield line


async def _own_stream(ctx: AppContext, job: BackgroundJob) -> AsyncIterator[str]:
    yield ":ok\n\n"
    async with aclosing(job_lines(ctx, job)) as lines:
        async for line in lines:
            yield line


async def _one_line(line: str) -> AsyncIterator[str]:
    yield line


async def _handle_events(ctx: AppContext, request: Request, asked: RunAsked):
    """GET and POST /events: join the run under the request id, or start one.

    ``asked.rerun_ended``: a job under the id that broke off (failed, or ended without an answer, not cancelled) is
    run again under that id, as the same agent, instead of replaying its end; every other job is joined as without it.
    """
    request_id, a_task = asked.request_id, bool(asked.task.strip())
    current_user = await ctx.enforce_endpoint_security(request)
    ctx.validate_llm_access(current_user, is_llm_request=True, follows=not a_task)
    user_id = viewer(current_user)

    job = await get_background_job_manager().get_job(request_id) if request_id else None
    if job is not None:
        if job.user_id != user_id:
            raise HTTPException(status_code=403, detail="Access denied to this request")
        if not (asked.rerun_ended and job.broke_off):
            logger.info("Client reconnecting to job %s", request_id)
            if job.status == JobStatus.RUNNING:     # its end lets go of the entry
                register_request_user(job.request_id, user_id)
            return sse_response(_rejoined(ctx, job, _seen(request)))
        # Its end is kept until the process ends: joined, a dispatcher's retry would only replay the failure
        logger.info("Running job %s again: it broke off (%s)", request_id, job.status.value)
        asked.agent_name = job.agent_name
    elif not a_task and (said := said_by(request_id)) is not None:
        # Only when asked to follow (no task): a new run under the id of one at work is refused below (409)
        if said.user_id != user_id:
            raise HTTPException(status_code=403, detail="Access denied to this request")
        session_id = said.session_id or asked.session_id
        logger.info("Client following sub-run %s of session %s", request_id, session_id)
        return sse_response(_followed_sub_run(ctx, said, session_id, _seen(request)))

    # No task, no run. The chat's reconnect URL carries none, and for an id whose
    # job is gone by then (a restart) it would start an empty turn in the session.
    if not a_task:
        if request_id:
            raise HTTPException(status_code=404, detail=f"No running job under request_id {request_id}")
        raise HTTPException(status_code=400, detail="Missing 'task'")
    request_id = await validate_client_request_id(request_id) if request_id else short_id()
    if app_state.shutdown_event and app_state.shutdown_event.is_set():
        return sse_response(_one_line(":server_shutdown\n\n"))

    run = run_for(ctx, asked, current_user, request_id)
    logger.info("SSE /events: new run, task=%s, request_id=%s, session_id=%s, agent=%s, llm_profile=%s, user_id=%s",
                asked.task, request_id, run.session_id, run.agent.name, asked.llm_profile or "default", user_id)
    await run.open()
    try:
        await run.claim(asked.force)
        await run.begin()
    except HTTPException as refused:    # the chat reads it in the stream
        return sse_response(_one_line(sse_data({"type": "error", "request_id": request_id, "error": refused.detail})))
    run.job.task_description = asked.task
    return sse_response(_own_stream(ctx, run.job))


@router.get("/events")
async def events_get(
    request: Request,
    task: str,
    session_id: Optional[str] = Query(default=None),
    agent: Optional[str] = Query(default=None, alias="agent"),
    agent_name: Optional[str] = Query(default=None),
    llm_profile: Optional[str] = Query(default=None),
    request_id: Optional[str] = Query(default=None),
    force: bool = Query(default=False),
    session_title: Optional[str] = Query(default=None),
    attended: bool = Query(default=False),
    rerun_ended: bool = Query(default=False),
    ctx: AppContext = Depends(app_context),
):
    """Stream agent events for a task (GET).

    Query parameters:
    - task: The task to execute
    - session_id: Optional session ID for conversation continuity
    - agent or agent_name: Optional agent to use
    - llm_profile: Optional LLM profile override
    - session_title: Optional title for the session, written with its first save
    - request_id: Optional request ID — reconnects if it matches a
      running job, otherwise the new run is keyed under it (parity
      with POST /run; the guards of validate_client_request_id apply)
    - attended: the client shows the run's questions to the person who
      started it (tool_approval asks there); default false
    - rerun_ended: a job under request_id that broke off (failed, or ended
      without an answer, not cancelled) runs again instead of replaying its
      end; default false

    A browser only follows a run this way (empty task) and starts one with
    POST /events: a GET with a task that it sends itself, or that the sign-in
    cookie authenticates, is answered 405. An API client with a Bearer token
    or an X-API-Key may start a run by GET too; for long task texts, prefer
    POST to avoid URL length limits.
    """
    if task.strip() and any_page_can_send(request.scope):
        raise HTTPException(status_code=405, headers={"Allow": "POST"},
                            detail="GET /events follows a run; start one with POST /events")
    # Prioritize 'agent' parameter over 'agent_name' for backwards compatibility
    effective_agent_name = agent or agent_name
    return await _handle_events(ctx, request, asked_from({
        "task": task, "session_id": session_id, "agent_name": effective_agent_name, "llm_profile": llm_profile,
        "request_id": request_id, "force": force, "session_title": session_title, "attended": attended,
        "rerun_ended": rerun_ended}, ctx))


@router.post("/events")
async def events_post(request: Request, ctx: AppContext = Depends(app_context)):
    """Stream agent events for a task (POST).

    Accepts JSON body with fields:
    - task: The task to execute (required)
    - session_id: Optional session ID for conversation continuity
    - agent_name (or agent): Optional agent to use
    - llm_profile: Optional LLM profile override
    - llm_params: Optional object, what the chat set for the model (CHAT_LLM_PARAMS)
    - llm_tiers: Optional object, the models of the sub-agents' tiers (llm/model_tiers.py):
      {"worker": {"profile", "thinking_level"?}, "advanced": the same or "off"}
    - start_tiers: Optional object like it, "normal" too: the models chosen for the agent itself, which runs
      on its own model_tier then (StartTiers); the session keeps them
    - session_title: Optional title for the session, written with its first save
    - request_id: Optional request ID — reconnects if it matches a
      running job, otherwise the new run is keyed under it (parity
      with POST /run; the guards of validate_client_request_id apply)
    - attended: true when the client shows the run's questions to the
      person who started it (tool_approval asks there); default false
    - force: true runs a session another process holds; default false
    - rerun_ended: true runs a job under request_id that broke off again
      instead of replaying its end; default false

    This endpoint avoids URL length limits that affect GET /events
    when sending long task texts.
    """
    body = await parse_json_object(request)
    if not body.get("task"):
        raise HTTPException(status_code=400, detail="Missing 'task' in request body")
    return await _handle_events(
        ctx, request, asked_from({**body, "agent_name": body.get("agent_name") or body.get("agent")}, ctx))
