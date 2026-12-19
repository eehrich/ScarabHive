"""The workflow tool and its run operations: list, execute, status, wait for completion."""

from __future__ import annotations

import asyncio
import json
import logging
from typing import Any

from agent_system.utils.params import bool_param

from .base import bad_prefix
from .outputs import OutputOps
from .uploads import UploadOps

logger = logging.getLogger(__name__)


class RunOps(OutputOps, UploadOps):
    """The workflow tool and its run operations: list, execute, status, wait for completion."""

    async def workflow(self, params: dict[str, Any]) -> dict[str, Any]:
        """Main workflow management tool.
        
        Operations:
        - list: Show all configured workflows
        - execute: Run a workflow with parameters
        - status: Check execution status of a job
        - result: Get output files from completed job
        - load: Load previously generated media for LLM analysis
        - server_status: Check if ComfyUI server is online
        - queue: View current queue
        - cancel: Cancel a running/queued job
        
        Args:
            params: Tool parameters including operation and args
            
        Returns:
            Dict with operation result
        """
        # Lazy startup sync on first tool call
        await self._startup_sync()
        
        status = params.get("_status")
        operation = params.get("operation")
        
        if not operation:
            if status:
                await status.error("Operation parameter is required")
            return {"error": "operation is required"}
        
        # ===== LIST =====
        if operation == "list":
            result = await self._op_list(params)
            if status:
                count = result.get("count", 0)
                await status.end(f"Listed {count} available workflow(s)")
            return result
        
        # ===== EXECUTE =====
        elif operation == "execute":
            return await self._op_execute(params, status)
        
        # ===== STATUS =====
        elif operation == "status":
            result = await self._op_status(params)
            if status:
                # Three cases, and only the presence of "status" separates
                # them: a missing prompt_id and a dead connection come back as
                # {"error": ...} with NO status (the .get() default turned both
                # into a green END "Job status: unknown"), while a job that
                # really failed carries status "failed" AND an error -- keying
                # on "error" alone would have called that one "unavailable".
                prompt_id = params.get("prompt_id")
                job_status = result.get("status")
                # "unknown" with an error: the server could not be asked, not a job it does not know
                if job_status is None or (job_status == "unknown" and result.get("error")):
                    await status.error(
                        f"Job status unavailable: {result.get('error', 'unknown reason')}")
                elif job_status == "failed":
                    await status.error(f"Job {prompt_id} failed: {result.get('error')}")
                else:
                    await status.end(f"Job {prompt_id}: {job_status}")
            return result
        
        # ===== RESULT =====
        elif operation == "result":
            return await self._op_result(params, status)
        
        # ===== WAIT_FOR_COMPLETION =====
        elif operation == "wait_for_completion":
            return await self._op_wait_for_completion(params, status)
        
        # ===== SERVER_STATUS =====
        elif operation == "server_status":
            result = await self.client.ping()
            if status:
                is_online = result.get("status") == "online"
                await status.end(f"ComfyUI server is {'online' if is_online else 'offline'}")
            return result
        
        # ===== QUEUE =====
        elif operation == "queue":
            queue_data = await self.client.get_queue()
            # get_queue() reports an unreachable server as {"error": ...} —
            # counting its (absent) lists would turn that into a healthy,
            # empty queue and hand the caller status: success.
            if "error" in queue_data:
                if status:
                    await status.error(f"Queue unavailable: {queue_data['error']}")
                return {"status": "error", "error": queue_data["error"]}
            result = {
                "status": "success",
                "pending": len(queue_data.get("queue_pending", [])),
                "running": len(queue_data.get("queue_running", [])),
                "queue": queue_data
            }
            if status:
                pending = result["pending"]
                running = result["running"]
                await status.end(f"Queue status: {running} running, {pending} pending")
            return result
        
        # ===== CANCEL =====
        elif operation == "cancel":
            prompt_id = params.get("prompt_id")
            if not prompt_id:
                if status:
                    await status.error("Prompt ID is required for cancel operation")
                return {"error": "prompt_id is required"}

            result = await self._cancel_job(prompt_id)
            cancelled = result.get("status") in ("cancelled", "already_finished")
            if status:
                # The guard above already knows cancel can fail — the status
                # line said "Job cancelled" regardless, so a refused interrupt
                # read as a success while the job kept rendering.
                if cancelled:
                    await status.end(f"Job {prompt_id}: {result.get('status')}")
                else:
                    await status.error(
                        f"Job {prompt_id} not cancelled: "
                        f"{result.get('error') or result.get('status') or 'unknown reason'}")
            return result
        
        # ===== LOAD =====
        elif operation == "load":
            return await self._op_load(params, status)

        # ===== UPLOAD_IMAGE =====
        elif operation == "upload_image":
            return await self._op_upload_image(params, status)
        
        if status:
            await status.error(f"Unknown operation: {operation}")
        return {"error": f"Unknown operation: {operation}"}

    async def _op_list(self, params: dict[str, Any]) -> dict[str, Any]:
        """List available workflows."""
        category = params.get("category")
        workflows = []
        
        for wf_id, wf_config in self.workflows.items():
            if category and wf_config.get("category", "general") != category:  # the category list shows
                continue
            
            workflows.append({
                "id": wf_id,
                "name": wf_config.get("name", wf_id),
                "description": wf_config.get("description", ""),
                "category": wf_config.get("category", "general"),
                "parameters": [
                    {
                        "name": p["name"],
                        "type": p.get("type", "string"),
                        "required": p.get("required", False),
                        "default": p.get("default"),
                        "description": p.get("description", "")
                    }
                    for p in wf_config.get("parameters", [])
                ]
            })
        
        return {"workflows": workflows, "count": len(workflows)}

    async def _op_execute(self, params: dict[str, Any], status: Any) -> dict[str, Any]:
        """Execute a workflow."""
        workflow_id = params.get("workflow_id")
        if not workflow_id:
            if status:
                await status.error("workflow_id is required")
            return {"error": "workflow_id is required"}
        
        if workflow_id not in self.workflows:
            if status:
                await status.error(f"Unknown workflow: {workflow_id}")
            return {
                "error": f"Unknown workflow: {workflow_id}",
                "available": list(self.workflows.keys())
            }
        
        wf_config = self.workflows[workflow_id]
        workflow_file = self.workflow_files_dir / wf_config.get("workflow_file", f"{workflow_id}.json")
        
        # Check if workflow file exists
        if not workflow_file.exists():
            if status:
                await status.error(f"Workflow file not found: {workflow_file}")
            return {
                "error": f"Workflow file not found: {workflow_file}",
                "hint": "Export workflow from ComfyUI using 'Save (API Format)'"
            }
        
        # Load workflow JSON
        try:
            with open(workflow_file, "r", encoding="utf-8") as f:
                workflow_json = json.load(f)
        except Exception as e:
            if status:
                await status.error(f"Failed to load workflow: {e}")
            return {"error": f"Failed to load workflow: {e}"}
        
        # Inject parameters — accept JSON string (LLM callers, per schema)
        # or dict (internal/test callers). String is schema-declared because
        # Gemini's constrained decoder collapses on freeform objects
        # (additionalProperties: true) — emitting JSON-as-string sidesteps
        # MALFORMED_FUNCTION_CALL.
        user_params = params.get("parameters", {})
        if isinstance(user_params, str):
            try:
                user_params = json.loads(user_params) if user_params.strip() else {}
            except json.JSONDecodeError as e:
                if status:
                    await status.error(f"parameters is not valid JSON: {e}")
                return {"error": f"parameters is not valid JSON: {e}"}
        if not isinstance(user_params, dict):
            if status:
                await status.error("parameters must be a JSON object or JSON string")
            return {"error": "parameters must be a JSON object or JSON string"}
        # Pick the execution server BEFORE parameter injection: LoadImage
        # auto-uploads must land on the server that will run this workflow
        # (a manual upload_image goes to the primary — desyncs on multi-server).
        session_id = params.get("_session_id")
        exec_output_dir = self._resolve_output_dir(session_id)
        exec_client = await self._pick_client(exec_output_dir)

        for param_def in wf_config.get("parameters", []):
            param_name = param_def["name"]
            node_id = param_def.get("node_id")
            field_path = param_def.get("field", "")

            # Get value: user-provided or default
            if param_name in user_params:
                value = user_params[param_name]
            elif param_def.get("required"):
                if status:
                    await status.error(f"Required parameter missing: {param_name}")
                return {"error": f"Required parameter missing: {param_name}"}
            else:
                value = param_def.get("default")

            # Inject into workflow
            if node_id and field_path and value is not None:
                # LoadImage inputs read ComfyUI's INPUT folder only. When the
                # value resolves to a local file (fresh outputs are downloaded
                # locally), upload it to the execution server and inject the
                # server-side name — no manual upload_image round-trip needed.
                target_node = workflow_json.get(node_id) or {}
                if (isinstance(value, str) and field_path == "inputs.image"
                        and str(target_node.get("class_type", "")).startswith("LoadImage")):
                    uploaded = await self._ensure_image_on_server(value, exec_client, status)
                    if uploaded:
                        value = uploaded
                self._inject_value(workflow_json, node_id, field_path, value)

        if status:
            await status.progress(f"Executing workflow: {wf_config.get('name', workflow_id)}")

        queue_result = await exec_client.queue_prompt(workflow_json)

        if "error" in queue_result:
            error_payload: dict[str, Any] = {"error": queue_result["error"]}
            if queue_result.get("node_errors"):
                error_payload["node_errors"] = queue_result["node_errors"]
                # LoadImage validation failure: tell the agent HOW to fix the
                # call instead of letting it retry the same request blind.
                node_err_text = json.dumps(queue_result["node_errors"], ensure_ascii=False)
                if "Invalid image file" in node_err_text:
                    error_payload["hint"] = (
                        "The referenced image is not in ComfyUI's input folder and "
                        "could not be resolved to a local file. Pass the LOCAL path "
                        "of the image (e.g. the output_path from wait_for_completion) "
                        "as the image parameter — it will be uploaded automatically."
                    )
            if status:
                await status.error(f"Failed to queue workflow: {queue_result['error']}")
            return error_payload

        prompt_id = queue_result.get("prompt_id")
        if not prompt_id:
            if status:
                await status.error("No prompt_id returned from ComfyUI")
            return {"error": "No prompt_id returned from ComfyUI"}

        # Register job in tracker (store which server handled it)
        self.job_tracker.register_job(
            prompt_id=prompt_id,
            workflow_id=workflow_id,
            workflow_name=wf_config.get("name", workflow_id),
            parameters=user_params,
            output_prefix=params.get("output_prefix", "comfy"),
            server_url=exec_client.base_url,
            session_id=params.get("_session_id"),
            request_id=params.get("_request_id"),
        )
        
        if status:
            wf_name = wf_config.get("name", workflow_id)
            await status.end(f"Queued '{wf_name}'")
        
        return {
            "status": "queued",
            "prompt_id": prompt_id,
            "workflow_id": workflow_id,
            "workflow_name": wf_config.get("name", workflow_id),
            "message": f"Job queued. Check status with operation='status', prompt_id='{prompt_id}'"
        }

    def _inject_value(
        self,
        workflow: dict[str, Any],
        node_id: str,
        field_path: str,
        value: Any
    ) -> None:
        """Inject a value into the workflow at the specified path.
        
        Args:
            workflow: Workflow dict to modify
            node_id: Node ID in the workflow
            field_path: Dot-separated path (e.g., "inputs.text")
            value: Value to inject
        """
        if node_id not in workflow:
            logger.warning("Node %s not found in workflow", node_id)
            return
        
        parts = field_path.split(".")
        obj = workflow[node_id]

        for idx, part in enumerate(parts[:-1]):
            if not isinstance(obj, dict) or part not in obj:
                traversed = ".".join(parts[: idx + 1])
                logger.warning(
                    "Workflow field path not present: node %s missing '%s' "
                    "(field=%s) — check workflow YAML parameter mapping",
                    node_id, traversed, field_path,
                )
                return
            obj = obj[part]

        if not isinstance(obj, dict):
            logger.warning(
                "Workflow field path not present: node %s parent of '%s' "
                "is %s, not dict (field=%s)",
                node_id, parts[-1], type(obj).__name__, field_path,
            )
            return

        if parts[-1] not in obj:
            # a misspelt field would be added beside the real one, which ComfyUI ignores
            logger.warning(
                "Workflow field path not present: node %s has no '%s' (field=%s) "
                "— check workflow YAML parameter mapping",
                node_id, parts[-1], field_path,
            )
            return

        obj[parts[-1]] = value

    async def _op_status(self, params: dict[str, Any]) -> dict[str, Any]:
        """Get job status."""
        prompt_id = params.get("prompt_id")
        if not prompt_id:
            # Note: _op_status is called from workflow() which handles status reporting
            # for this operation, so no status parameter needed here
            return {"error": "prompt_id is required"}
        
        # Get live status from ComfyUI (use the server that handled this job)
        job_client = await self._client_for_job(prompt_id, self.output_dir)
        live_status = await job_client.get_status(prompt_id)
        
        # Update tracker if status changed
        if live_status["status"] == "running":
            self.job_tracker.update_status(prompt_id, "running")
        elif live_status["status"] == "completed":
            self.job_tracker.update_status(prompt_id, "completed")
        elif live_status["status"] == "failed":
            error_msg = str(live_status.get("error", "Unknown error"))
            self.job_tracker.update_status(prompt_id, "failed", error_msg)
        
        # Get tracker data
        job = self.job_tracker.get_job(prompt_id)
        
        if job:
            return {
                "status": live_status["status"],
                "prompt_id": prompt_id,
                "workflow_id": job.get("workflow_id"),
                "workflow_name": job.get("workflow_name"),
                "submitted_at": job.get("submitted_at"),
                "started_at": job.get("started_at"),
                "completed_at": job.get("completed_at"),
                "duration_seconds": job.get("duration_seconds"),
                "error": live_status.get("error"),
                "position": live_status.get("position")
            }
        
        return live_status

    async def _op_wait_for_completion(self, params: dict[str, Any], status: Any) -> dict[str, Any]:
        """Wait synchronously until a job completes or times out.
        
        This operation polls the job status internally, eliminating the need
        for the agent to manually poll with wait + status operations.
        
        If include_content is True and the job completes successfully, this
        also retrieves outputs and includes multimodal content for LLM analysis.
        
        Unknown Job Detection:
        - If a job stays "unknown" (not in queue, not in history) for unknown_threshold_seconds,
          it's considered lost and marked as failed.
        - A server that cannot be asked is not a job it does not know: after the same time the answer is
          "unreachable" and nothing is recorded -- the panel and the startup sync settle the job once the
          server is back.
        """
        prompt_id = params.get("prompt_id")
        if not prompt_id:
            if status:
                await status.error("prompt_id is required")
            return {"error": "prompt_id is required"}
        
        # Timeout only from plugin config, not from tool params
        timeout = self.timeout
        # Clamp poll_interval to a sane lower bound: it is LLM-controlled and
        # nothing enforces the schema's minimum, so poll_interval=0 would busy-loop two HTTP
        # round-trips per iteration against ComfyUI for the full timeout window.
        try:
            poll_interval = max(1, int(params.get("poll_interval", 2)))
        except (TypeError, ValueError):
            poll_interval = 2
        try:
            include_content = bool_param(params, "include_content")
        except ValueError as e:
            if status:
                await status.error(str(e))
            return {"error": str(e)}
        refusal = bad_prefix(params.get("output_prefix", "comfy")) if include_content else None
        if refusal:
            if status:
                await status.error(refusal)
            return {"error": refusal}

        # Unknown status threshold - if job stays unknown for this long, fail early
        # Jobs should appear in queue within seconds of submission
        # Configurable via unknown_threshold_seconds in plugin config
        unknown_threshold = self.unknown_threshold
        
        import time
        start_time = time.time()
        first_unknown_time: float | None = None  # Track when we first saw "unknown"
        first_unreachable_time: float | None = None  # ... and when the server first could not be asked
        
        if status:
            await status.progress(f"Waiting for job {prompt_id} to complete (timeout: {timeout}s)")
        
        while True:
            # Check timeout
            elapsed = time.time() - start_time
            if elapsed >= timeout:
                if status:
                    await status.error(f"Job {prompt_id} timed out after {timeout}s")
                return {
                    "status": "timeout",
                    "prompt_id": prompt_id,
                    "elapsed_seconds": elapsed,
                    "message": f"Job did not complete within {timeout} seconds"
                }
            
            # Check cancellation
            cancellation_token = params.get("_cancellation_token")
            if cancellation_token and cancellation_token.is_cancelled:
                if status:
                    await status.error(f"Job {prompt_id} wait cancelled by user")
                return {
                    "status": "cancelled",
                    "prompt_id": prompt_id,
                    "elapsed_seconds": elapsed
                }
            
            # Get job status (use the server that handled this job)
            job_status = await (await self._client_for_job(prompt_id, self.output_dir)).get_status(prompt_id)
            current_status = job_status.get("status", "unknown")
            
            # An "unknown" with an error key (empty or not) is a server that could not be asked
            if current_status == "unknown" and "error" in job_status:
                first_unknown_time = None
                if first_unreachable_time is None:
                    first_unreachable_time = time.time()
                unreachable_duration = time.time() - first_unreachable_time
                if unreachable_duration >= unknown_threshold:
                    error_msg = (
                        f"The ComfyUI server of job {prompt_id} could not be asked for "
                        f"{int(unreachable_duration)}s: {job_status.get('error') or 'no answer'}"
                    )
                    if status:
                        await status.error(error_msg)
                    return {
                        "status": "unreachable",
                        "prompt_id": prompt_id,
                        "elapsed_seconds": elapsed,
                        "error": error_msg,
                        "hint": "The job may still be running. Ask operation='status' later; do not run it again yet.",
                    }
            # Track unknown status duration
            elif current_status == "unknown":
                first_unreachable_time = None
                if first_unknown_time is None:
                    first_unknown_time = time.time()
                    logger.debug("Job %s first seen as unknown", prompt_id)
                
                unknown_duration = time.time() - first_unknown_time
                
                # If job has been unknown for too long, it's lost
                if unknown_duration >= unknown_threshold:
                    error_msg = (
                        f"Job not found in ComfyUI queue or history after {int(unknown_duration)}s. "
                        f"The job may have been lost, rejected, or never received by ComfyUI."
                    )
                    if status:
                        await status.error(f"Job {prompt_id} lost: {error_msg}")
                    
                    # Update tracker
                    self.job_tracker.update_status(prompt_id, "failed", error_msg)
                    
                    return {
                        "status": "failed",
                        "prompt_id": prompt_id,
                        "elapsed_seconds": elapsed,
                        "unknown_duration": unknown_duration,
                        "error": error_msg
                    }
            else:
                # Job is known (pending/running/completed/failed) - reset unknown timer
                if first_unknown_time is not None:
                    logger.debug("Job %s found after being unknown for %.1fs", 
                                prompt_id, time.time() - first_unknown_time)
                first_unknown_time = None
                first_unreachable_time = None
            
            # Update status message periodically (every 10s)
            if status and int(elapsed) % 10 == 0:
                status_msg = f"Job {prompt_id}: {current_status}"
                if current_status == "unknown" and first_unknown_time:
                    unknown_dur = int(time.time() - first_unknown_time)
                    status_msg += f" (unknown for {unknown_dur}s/{unknown_threshold}s)"
                status_msg += f" (elapsed: {int(elapsed)}s, timeout in: {int(timeout - elapsed)}s)"
                await status.progress(status_msg)
            
            # Check if completed or failed
            if current_status == "completed":
                # recorded when it is seen: the panel's finish time and duration are the job's, not a later call's
                self.job_tracker.update_status(prompt_id, "completed")
                job_info = self.job_tracker.get_job(prompt_id)
                wf_name = job_info.get("workflow_name", "workflow") if job_info else "workflow"

                # If include_content, fetch results to get multimodal content
                if include_content:
                    result_params = {
                        "prompt_id": prompt_id,
                        "download": True,
                        "include_content": True,
                        "output_prefix": params.get("output_prefix", "comfy"),
                        "_session_id": params.get("_session_id")  # Pass through session_id for isolation
                    }
                    # The end line used to be published BEFORE this call, which
                    # runs with status=None: a failed fetch left the green line
                    # standing and never reported its own error.
                    result = await self._op_result(result_params, None)
                    result["elapsed_seconds"] = elapsed
                    if status:
                        if result.get("error"):
                            await status.error(
                                f"'{wf_name}' rendered ({int(elapsed)}s) but the "
                                f"results could not be fetched: {result['error']}")
                        else:
                            # total_files, not len(outputs): outputs is a dict
                            # of lists per category, so len() would count
                            # categories.
                            await status.end(
                                f"'{wf_name}' completed ({int(elapsed)}s), "
                                f"{result.get('total_files', 0)} output file(s)")
                    return result

                if status:
                    await status.end(f"'{wf_name}' completed ({int(elapsed)}s)")
                return {
                    "status": "completed",
                    "prompt_id": prompt_id,
                    "elapsed_seconds": elapsed
                }
            elif current_status == "failed":
                self.job_tracker.update_status(prompt_id, "failed", str(job_status.get("error", "Unknown error")))
                if status:
                    await status.error(f"Job {prompt_id} failed after {int(elapsed)}s")
                return {
                    "status": "failed",
                    "prompt_id": prompt_id,
                    "elapsed_seconds": elapsed,
                    "error": job_status.get("error", "Unknown error")
                }
            
            # Wait before next poll
            await asyncio.sleep(poll_interval)
        
        # Timeout reached (unreachable code but kept for completeness)
        if status:
            await status.error(f"Job {prompt_id} did not complete within {timeout}s")
        
        return {
            "status": "timeout",
            "prompt_id": prompt_id,
            "elapsed_seconds": elapsed,
            "error": f"Job did not complete within {timeout} seconds"
        }
