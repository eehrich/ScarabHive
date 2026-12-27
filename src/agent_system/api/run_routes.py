"""POST /run: a run answered as one JSON result -- or, carrying files, streamed as SSE.

Either way the run is a job (run_start.ApiRun) that a page can follow and that goes on when its client leaves.
Without files the caller waits for the answer, or takes it from the request's status later (``detach``); with
files, which are built into the message first, it reads the job's events.
"""
from __future__ import annotations

import asyncio
import logging
import shutil
import tempfile
from contextlib import aclosing
from pathlib import Path
from typing import Any, AsyncIterator, Optional

from fastapi import APIRouter, Depends, Header, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from starlette.datastructures import UploadFile  # Use starlette's UploadFile for isinstance checks

from agent_system import app_state
from agent_system.api.app_context import AppContext, app_context, parse_json_object
from agent_system.api.run_start import (
    ApiRun,
    asked_from,
    job_lines,
    run_for,
    sse_data,
    sse_response,
    validate_client_request_id,
)
from agent_system.servers.agent.result_utils import RunOutcome
from agent_system.services.background_job_manager import JobStatus
from agent_system.utils.id import short_id

logger = logging.getLogger(__name__)

router = APIRouter()


async def _with_its_answer(run: ApiRun) -> AsyncIterator[dict]:
    """A detached run's events. Its answer -- the body the waiting /run sends -- is in the job (``job.result``)
    before that ends: the status endpoint hands it to whoever polls."""
    try:
        async with aclosing(run.events()) as events:
            async for event in events:
                yield event
    except Exception as exc:  # noqa: BLE001 - the caller is gone: its answer is the only report
        # Not the run's own failure, which is in its outcome: ``server_error`` tells a caller that would have got
        # a 500, and may try again.
        logger.exception("[RUN] detached run %s failed", run.request_id)
        why = f"{type(exc).__name__}: {exc}"
        run.job.result = {"status": "error", "calls": [], "errors": [why], "server_error": why}
    finally:
        if run.job.result is None:
            run.job.result = run.outcome.as_result(run.task)


def _uploads_from(form: Any) -> list[tuple[str, UploadFile]]:
    """The files of a form with their kind, told by the name alone; 400 for one no model is given -- run without it,
    the model would answer about a file it never saw. A file input left empty sends a part without name and content."""
    from agent_system.utils.multimodal_processor import detect_file_type

    uploads = []
    for part in form.getlist("files"):
        if not isinstance(part, UploadFile) or not (part.filename or part.size):
            continue
        kind = detect_file_type(part.filename or "")
        if kind == "unknown":
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {part.filename or 'a file without a name'} -- images, audio and "
                       f"text files work.")
        uploads.append((kind, part))
    return uploads


def _message_from(task: str, uploads: list[tuple[str, UploadFile]], llm_override: Any, agent: Any) -> Any:
    """The task with the uploads in it, checked against the model this run uses. For a thread: it writes, scales and
    encodes megabytes. The message holds the contents, so no file outlives this call."""
    from agent_system.utils.multimodal_processor import message_with_attachments

    kinds: dict[str, list[str]] = {}
    # On Windows a virus scanner may still hold a file: that is no reason to lose the message
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as directory:
        for number, (kind, upload) in enumerate(uploads):
            # The name is the client's: its last part only, so it cannot leave the directory -- and a directory for
            # each, since two files may share a name (every screenshot pasted into a browser is image.png).
            path = Path(directory) / str(number) / Path(upload.filename or "").name
            path.parent.mkdir()
            with path.open("wb") as target:
                shutil.copyfileobj(upload.file, target)
            kinds.setdefault(kind, []).append(str(path))
        return message_with_attachments(task, kinds, llm_override, agent)


@router.post("/run")
async def run_agent(
    request: Request,
    traceparent: Optional[str] = Header(default=None),
    session_id: Optional[str] = Query(default=None),
    agent_name: Optional[str] = Query(default=None),
    llm_profile: Optional[str] = Query(default=None),
    session_title: Optional[str] = Query(default=None),
    force: bool = Query(default=False),
    ctx: AppContext = Depends(app_context),
):
    """Run an agent and answer with its result -- or, with files, stream its events.

    The fields come as JSON (``{"task": "..."}``) or, with repeated ``files`` parts, as multipart/form-data;
    ``session_id``, ``agent_name``, ``llm_profile``, ``session_title`` and ``force`` may also stand in the query,
    where they win, and ``task`` and ``request_id`` as a fallback:
    - task: what the agent is asked; required without files
    - session_id: the session to continue; without one the run makes its own
    - agent_name, llm_profile: instead of the entry agent and the agent's own profile
    - llm_params, llm_tiers: what a chat set for its model and its sub-agents' (as on POST /events; JSON text in a form)
    - start_tiers: the models chosen for the agent this starts, by tier (worker, normal, advanced; model_tiers.StartTiers)
    - session_title: names a session the run creates
    - request_id: the id the run is known by (status, cancel, append); 409 while one runs under it
    - force: run a session another process holds
    - detach (without files): answer 202 with the request_id at once; the result comes with the request's status
    - attended (with files): the client shows the run's questions to the person who started it
    """
    current_user = await ctx.enforce_endpoint_security(request)
    ctx.validate_llm_access(current_user, is_llm_request=True)

    uploads: list[tuple[str, UploadFile]] = []
    content_type = request.headers.get('content-type', '')
    if content_type.startswith('application/json'):
        sent = await parse_json_object(request)
    elif content_type.startswith('multipart/form-data'):
        try:
            sent = await request.form()
        except Exception:
            # Malformed multipart body is a client error, not a 500
            raise HTTPException(
                status_code=400,
                detail="Invalid multipart form data: could not be parsed"
            )
        uploads = _uploads_from(sent)
    else:
        sent = {}
    query = request.query_params
    asked = asked_from({
        **sent,
        "task": sent.get("task") or query.get("task"),
        "request_id": sent.get("request_id") or query.get("request_id"),
        "session_id": session_id or sent.get("session_id"),
        "agent_name": agent_name or sent.get("agent_name"),
        "llm_profile": llm_profile or sent.get("llm_profile"),
        "session_title": session_title or sent.get("session_title"),
        "force": force or sent.get("force"),
    }, ctx)
    if not uploads and not asked.task.strip():
        raise HTTPException(status_code=400, detail="Missing 'task' in request")

    # A caller that keeps its own record of the run (a job queue) names it: its status and cancel calls ask for that id
    request_id = await validate_client_request_id(asked.request_id) if asked.request_id else short_id()
    run = run_for(ctx, asked, current_user, request_id)
    logger.info("/run invoked, task=%s, files=%d, request_id=%s, session_id=%s, agent=%s, llm_profile=%s, user=%s",
                asked.task, len(uploads), request_id, run.session_id, run.agent.name,
                asked.llm_profile or "default", run.user_id)

    if uploads:
        from agent_system.utils.multimodal_processor import AttachmentRejected

        try:
            run.task = await asyncio.to_thread(_message_from, asked.task, uploads, run.llm_override, run.agent)
        except AttachmentRejected as e:
            await run.close_llm()
            # A file that failed to process carries its cause; that one may
            # be a server fault (a codec, a bug) and keeps its traceback.
            logger.warning("Attachments refused: %s", e, exc_info=e.__cause__ is not None)
            raise HTTPException(status_code=400, detail=str(e))
        except BaseException:
            await run.close_llm()
            raise
        await run.open()
        try:
            await run.claim(asked.force)
            await run.begin()
        except HTTPException as refused:
            return sse_response(_refusal(refused.detail))
        return sse_response(_named_stream(ctx, run))

    run.outcome = RunOutcome()
    run.attended = False    # its caller reads an answer, no questions
    await run.open()
    await run.claim(asked.force)
    if asked.detach:
        await run.begin(lambda: _with_its_answer(run))
        # boot_id: the start that took the run -- its status names another once the process was restarted
        return JSONResponse(status_code=202, content={
            "request_id": request_id, "session_id": run.session_id, "status": "running",
            "boot_id": app_state.boot_id})
    await run.begin(mirror=True)
    await run.ended()
    if run.job.status is JobStatus.FAILED:  # not the run's own failure, which is in its outcome
        raise HTTPException(status_code=500, detail=run.job.error_message)
    return run.outcome.as_result(asked.task)


async def _refusal(why: str) -> AsyncIterator[str]:
    yield ":ok\n\n"
    yield f"event: error\n{sse_data({'type': 'error', 'message': why})}"


async def _named_stream(ctx: AppContext, run: ApiRun) -> AsyncIterator[str]:
    yield ":ok\n\n"
    async with aclosing(job_lines(ctx, run.job, named=True)) as lines:
        async for line in lines:
            yield line
