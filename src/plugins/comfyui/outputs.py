"""A finished job's outputs: collecting them, loading files for the model, the multimodal content."""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any

from agent_system.utils.multimodal_tool_content import attach_problem
from agent_system.utils.params import bool_param

from .base import bad_prefix, capped_text
from .maintenance import MaintenanceOps

logger = logging.getLogger(__name__)


class OutputOps(MaintenanceOps):
    """A finished job's outputs: collecting them, loading files for the model, the multimodal content."""

    async def _op_result(self, params: dict[str, Any], status: Any) -> dict[str, Any]:
        """Get job results."""
        prompt_id = params.get("prompt_id")
        if not prompt_id:
            if status:
                await status.error("prompt_id is required")
            return {"error": "prompt_id is required"}
        
        # Not params.get(): models send booleans as text too, and "false" is a true value.
        try:
            raw = params.get("download")    # left out or blank: the default, yes
            download = raw is None or (isinstance(raw, str) and not raw.strip()) \
                or bool_param(params, "download")
            include_content = bool_param(params, "include_content")
        except ValueError as e:
            if status:
                await status.error(str(e))
            return {"error": str(e)}
        output_prefix = params.get("output_prefix", "comfy")
        refusal = bad_prefix(output_prefix)
        if refusal:
            if status:
                await status.error(refusal)
            return {"error": refusal}
        
        # Resolve output directory with session isolation if configured
        session_id = params.get("_session_id")
        effective_output_dir = self._resolve_output_dir(session_id)
        
        if status:
            await status.progress(f"Fetching results for {prompt_id}")
        
        # Get history from ComfyUI (use the server that handled this job)
        job_client = await self._client_for_job(prompt_id, effective_output_dir)
        history = await job_client.get_history(prompt_id)

        if prompt_id not in history:
            # History only contains *completed* jobs. Distinguish "still running"
            # (job exists in queue, just not done yet — agent called result too
            # early) from genuinely "not found" (never queued or already cleared).
            live = await job_client.get_status(prompt_id)
            live_state = live.get("status", "unknown")
            if live_state == "unknown" and live.get("error"):
                # the server could not be asked (its queue or its history): the job may well be there, and "not
                # found" would send the agent to run it again
                msg = f"Results of job {prompt_id} could not be fetched: {live['error']}"
                hint = "The ComfyUI server that runs the job did not answer; ask again later."
            elif live_state in ("pending", "running"):
                msg = f"Job {prompt_id} is still {live_state}, result not available yet"
                hint = "Use operation='wait_for_completion' (with include_content=true) instead of polling result manually."
            elif live_state == "completed":
                # it reached the history between the two lookups
                msg = f"Job {prompt_id} has just finished"
                hint = "Call operation='result' again."
            elif live_state == "failed":
                msg = f"Job {prompt_id} failed: {live.get('error')}"
                hint = "Look at the error: run unchanged, the job will likely fail the same way."
            else:
                msg = f"Job {prompt_id} not found in queue or history"
                hint = "The job was never queued, was cleared, or the prompt_id is wrong."
            if status:
                await status.error(msg)
            return {
                "error": msg,
                "prompt_id": prompt_id,
                "live_status": live_state,
                "hint": hint,
            }
        
        job_data = history[prompt_id]
        
        # Check for errors
        if job_data.get("status", {}).get("status_str") == "error":
            self.job_tracker.update_status(
                prompt_id, "failed",
                str(job_data.get("status", {}).get("messages", []))
            )
            if status:
                await status.error(f"Job {prompt_id} failed")
            return {
                "status": "failed",
                "prompt_id": prompt_id,
                "error": job_data.get("status", {}).get("messages", [])
            }
        
        # Process outputs
        outputs: dict[str, list[dict[str, Any]]] = {
            "images": [],
            "audio": [],
            "video": [],
            "text": [],
            "other": []
        }

        def target(local_filename: str) -> Path:
            """Where an output is saved. The name comes from the server and the prefix: judged on the text before
            the file system is asked, as a '..' or a UNC path would write outside the output folder."""
            local_path = effective_output_dir / local_filename
            if not self._lexically_inside(str(local_path), [effective_output_dir]):
                raise ValueError(f"{local_filename!r} would be saved outside the output folder")
            return local_path

        for node_id, node_output in job_data.get("outputs", {}).items():
            # Process media outputs (images, audio, video, gifs)
            for output_type in ["images", "audio", "video", "gifs"]:
                if output_type in node_output:
                    for file_info in node_output[output_type]:
                        file_record: dict[str, Any] = {
                            "filename": file_info["filename"],
                            "subfolder": file_info.get("subfolder", ""),
                            "type": file_info.get("type", "output")
                        }

                        if download:
                            # Download file locally
                            try:
                                local_filename = f"{output_prefix}_{file_info['filename']}"
                                local_path = target(local_filename)
                                file_data = await job_client.get_file(
                                    file_info["filename"],
                                    file_info.get("subfolder", ""),
                                    file_info.get("type", "output")
                                )
                                local_path.parent.mkdir(parents=True, exist_ok=True)
                                local_path.write_bytes(file_data)
                                # Return filename only (relative to output_dir) for LLM/audio_ops compatibility
                                file_record["local_path"] = local_filename
                                # Store full path for multimodal content encoding
                                file_record["full_path"] = str(local_path)
                            except Exception as e:
                                logger.error("Failed to download %s: %s", file_info["filename"], e)
                                file_record["download_error"] = str(e)

                        # Categorize
                        if output_type == "images":
                            outputs["images"].append(file_record)
                        elif output_type == "audio":
                            outputs["audio"].append(file_record)
                        elif output_type in ["video", "gifs"]:
                            outputs["video"].append(file_record)
                        else:
                            outputs["other"].append(file_record)

            # Process text outputs (from ShowText, SaveText, etc.): a list of texts, or a single string
            text_data = node_output.get("text")
            if isinstance(text_data, list):
                texts = [(f"{output_prefix}_text_{node_id}_{idx}.txt", item if isinstance(item, str) else str(item))
                         for idx, item in enumerate(text_data)]
            elif isinstance(text_data, str):
                texts = [(f"{output_prefix}_text_{node_id}.txt", text_data)]
            else:
                texts = []
            for idx, (text_filename, text_content) in enumerate(texts):
                # the whole text lands in the file; the answer carries at most TEXT_CONTENT_MAX_CHARS of it
                text_record: dict[str, Any] = {**capped_text(text_content), "node_id": node_id, "index": idx}
                if download:
                    try:
                        local_path = target(text_filename)
                        local_path.parent.mkdir(parents=True, exist_ok=True)
                        local_path.write_text(text_content, encoding="utf-8")
                        # Return filename only (relative to output_dir) for LLM compatibility
                        text_record["local_path"] = text_filename
                        text_record["filename"] = text_filename
                        # Store full path for multimodal content encoding
                        text_record["full_path"] = str(local_path)
                    except Exception as e:
                        logger.error("Failed to save text output: %s", e)
                        text_record["save_error"] = str(e)
                outputs["text"].append(text_record)

        # Update tracker
        self.job_tracker.update_status(prompt_id, "completed")
        
        # Cleanup old files after job completion. Single-flight: if a
        # previous cleanup is still running, skip — otherwise a burst of
        # concurrent jobs spawns overlapping rglob walks competing on
        # the same filesystem. Store the reference so the loop can't GC
        # the task mid-walk.
        if self.cleanup_age_hours > 0 and (
            self._cleanup_task is None or self._cleanup_task.done()
        ):
            self._cleanup_task = asyncio.create_task(self._cleanup_old_files())
        
        # Store output paths: only what landed on disk (a file record's filename is the name on the SERVER).
        # A type whose outputs all lack a path is left out: an empty list would
        # tell operation='load' there are outputs to load. With nothing saved -- download=false -- the outputs an
        # earlier call saved stay recorded.
        output_paths = {
            k: paths for k, v in outputs.items()
            if (paths := [p for f in v if (p := f.get("local_path"))])
        }
        if output_paths:
            # merged per type: a type whose files all failed this time keeps what an earlier call saved
            recorded = (self.job_tracker.get_job(prompt_id) or {}).get("outputs")
            self.job_tracker.set_outputs(
                prompt_id, {**(recorded if isinstance(recorded, dict) else {}), **output_paths})
        
        if status:
            # Count what actually LANDED: a download failure only writes
            # save_error into the record, so the raw count could report three
            # files while none of them is on disk. And name the job.
            records = [r for files in outputs.values() for r in files]
            if download:
                # local_path is only set on the download path; without it
                # nothing was meant to land, so nothing can have failed.
                landed = sum(1 for r in records if r.get("local_path"))
                failed = len(records) - landed
                await status.end(
                    f"{landed} output file(s)"
                    + (f", {failed} failed to save" if failed else "")
                    + f" -- job {prompt_id}")
            else:
                await status.end(
                    f"{len(records)} output file(s) on the server -- job {prompt_id}")
        
        result: dict[str, Any] = {
            "status": "completed",
            "prompt_id": prompt_id,
            "outputs": outputs,
            "total_files": sum(len(v) for v in outputs.values())
        }
        
        # Include multimodal content for LLM analysis if requested
        if include_content:
            multimodal = self._build_multimodal_content(outputs)
            if multimodal:
                result["_multimodal_content"] = multimodal
        
        return result

    def _build_multimodal_content(self, outputs: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
        """Build multimodal content list from outputs for LLM analysis.
        
        Args:
            outputs: Dict with keys 'images', 'audio', 'video', 'text', 'other', each containing
                    file records with 'local_path', 'filename', 'content' (for text), etc.
        
        Returns:
            List of multimodal content items: [{type, path, mime_type, description}, ...]
        """
        multimodal: list[dict[str, Any]] = []
        
        # Map output types to content types
        type_mapping = {
            "images": "image",
            "audio": "audio",
            "video": "video",
        }
        
        for output_type, content_type in type_mapping.items():
            for file_record in outputs.get(output_type, []):
                # Use full_path for multimodal encoding (needs actual file system path)
                full_path = file_record.get("full_path")
                if full_path and (problem := attach_problem(full_path, content_type)):
                    file_record["not_attached"] = problem  # dropped silently otherwise
                elif full_path:
                    filename = file_record.get("filename", "")
                    mime_type = self._guess_mime_type(filename, content_type)
                    
                    multimodal.append({
                        "type": content_type,
                        "path": full_path,
                        "mime_type": mime_type,
                        "description": f"Generated {content_type}: {filename}"
                    })

        # Texts are not attached: their content is in outputs["text"] already, and only Gemini would read a text
        # attachment -- the OpenAI and Anthropic injections show a note in its place, Gemini got the text twice.
        return multimodal

    async def _op_load(self, params: dict[str, Any], status: Any) -> dict[str, Any]:
        """Load previously generated media for LLM analysis.
        
        This allows the LLM to view images, audio, or video that were generated
        earlier (e.g., from a previous job) without re-generating them.
        
        Can load by:
        - prompt_id: Load all outputs from a completed job
        - file_path: Load a specific file by path (absolute or relative to output_dir)
        - filename: Load by filename (searches in output_dir)
        
        Args:
            params: Must include one of: prompt_id, file_path, or filename
            status: Status reporter
            
        Returns:
            Dict with file info and _multimodal_content for LLM analysis
        """
        prompt_id = params.get("prompt_id")
        file_path = params.get("file_path")
        filename = params.get("filename")
        
        # Resolve output directory with session isolation if configured
        session_id = params.get("_session_id")
        effective_output_dir = self._resolve_output_dir(session_id)
        
        if not any([prompt_id, file_path, filename]):
            if status:
                await status.error("One of prompt_id, file_path, or filename is required")
            return {
                "error": "One of prompt_id, file_path, or filename is required",
                "hint": "Use prompt_id to load outputs from a job, or file_path/filename to load a specific file"
            }
        
        if status:
            await status.progress("Loading media for analysis...")
        
        multimodal: list[dict[str, Any]] = []
        loaded_files: list[dict[str, Any]] = []
        
        # Load by prompt_id - get all outputs from job
        if prompt_id:
            job = self.job_tracker.get_job(prompt_id)
            if not job:
                if status:
                    await status.error(f"Job not found: {prompt_id}")
                return {"error": f"Job not found: {prompt_id}"}
            
            outputs = job.get("outputs", {})
            if not outputs:
                if status:
                    await status.error(f"No outputs found for job {prompt_id}")
                return {
                    "error": f"No outputs found for job {prompt_id}",
                    "hint": "Job may not have completed yet. Use operation='result' first to download outputs."
                }
            
            for output_type, paths in outputs.items():
                content_type = {
                    "images": "image",
                    "audio": "audio",
                    "video": "video",
                    "text": "text"
                }.get(output_type)
                
                if not content_type:
                    continue
                
                for path in paths:
                    # Stored paths are bare filenames relative to the
                    # job's effective_output_dir (set_outputs persists
                    # `f"{output_prefix}_{filename}"`). Resolve against
                    # the output dir; otherwise Path(filename).exists()
                    # evaluates against the process CWD and never matches.
                    path_obj = effective_output_dir / path  # an absolute path (older rows) stays as it is
                    if not self._lexically_inside(str(path_obj), [effective_output_dir]):
                        logger.warning("Stored output path %s lies outside output dir %s; skipping",
                                       path_obj, effective_output_dir)
                        continue
                    # Defensive containment check — the stored local_path
                    # is server-set, but resolve anyway in case the output
                    # dir contains symlinks pointing elsewhere.
                    try:
                        resolved = path_obj.resolve()
                        resolved.relative_to(effective_output_dir.resolve())
                        path_obj = resolved
                    except (ValueError, OSError):
                        logger.warning(
                            "Stored output path %s escapes output dir %s; skipping",
                            path_obj, effective_output_dir,
                        )
                        continue
                    if path_obj.exists():
                        self._add_loaded(path_obj, content_type, f"Generated {content_type} from job {prompt_id}",
                                         loaded_files, multimodal)
        
        # Load by file_path or filename
        else:
            name = file_path or filename
            # SECURITY: file_path/filename are LLM-controlled. Refused on the joined path as written, before the
            # file system is asked anything: exists() or resolve() on a UNC path (\\host\share\x.png) makes
            # Windows authenticate to that host.
            if not self._lexically_inside(str(effective_output_dir / name), [effective_output_dir]):
                if status:
                    await status.error("File path escapes the output directory")
                return {
                    "error": "Invalid file path (outside the allowed output directory)",
                    "searched_in": str(effective_output_dir),
                }
            path_obj = effective_output_dir / name
            # a bare name not found at the top is looked for in the subfolders; a path is not hunted for (and rglob
            # raises on an anchored pattern)
            if not file_path and not path_obj.exists() and Path(filename).name == filename:
                matches = list(effective_output_dir.rglob(filename))
                if matches:
                    path_obj = matches[0]

            # contain the resolved path too: a link inside the output dir may point out of it
            try:
                path_obj = path_obj.resolve()
                path_obj.relative_to(effective_output_dir.resolve())
            except (ValueError, OSError):
                if status:
                    await status.error("File path escapes the output directory")
                return {
                    "error": "Invalid file path (outside the allowed output directory)",
                    "searched_in": str(effective_output_dir),
                }

            if not path_obj.is_file():  # a folder (file_path "." names the output directory) is no file to attach
                if status:
                    await status.error(f"File not found: {name}")
                return {
                    "error": f"File not found: {name}",
                    "searched_in": str(effective_output_dir),
                    "hint": "Provide a valid file path or use prompt_id to load job outputs"
                }
            
            content_type = self._get_content_type_from_path(path_obj)
            self._add_loaded(path_obj, content_type, f"Loaded {content_type}", loaded_files, multimodal)
        
        if not loaded_files:
            if status:
                await status.error("No valid media files found to load")
            return {"error": "No valid media files found to load"}
        
        too_large = [f for f in loaded_files if f.get("not_attached")]
        if status:
            await status.end(f"Loaded {len(loaded_files)} file(s)"
                             + (f", {len(too_large)} too large to attach" if too_large else ""))

        message = f"Loaded {len(loaded_files)} file(s). You can now analyze the content."
        if too_large:
            message += (f" {len(too_large)} of them are too large to attach and are not in front of you: "
                        + "; ".join(f["not_attached"] for f in too_large))
        result: dict[str, Any] = {
            "status": "success",
            "loaded_files": loaded_files,
            "count": len(loaded_files),
            "message": message,
        }
        if multimodal:
            result["_multimodal_content"] = multimodal
        return result

    def _add_loaded(
        self, path: Path, content_type: str, description: str,
        loaded_files: list[dict[str, Any]], multimodal: list[dict[str, Any]],
    ) -> None:
        """One loaded file: a text goes into the answer itself, anything else is attached.

        A text attachment reaches only Gemini -- the OpenAI and Anthropic injections put a note in its place -- so
        the content has to be in the JSON the model reads.
        """
        record: dict[str, Any] = {
            "path": str(path),
            "filename": path.name,
            "type": content_type,
            "size_bytes": path.stat().st_size,
        }
        if content_type == "text":
            try:
                record.update(capped_text(path.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError) as e:
                logger.warning("Failed to read text file %s: %s", path, e)
                record["read_error"] = str(e)
        else:
            # Over the limit a request carries, the attachment would be dropped
            # silently -- the answer says so instead of "you can now analyze".
            problem = attach_problem(path, content_type)
            if problem:
                record["not_attached"] = problem
            else:
                multimodal.append({
                    "type": content_type,
                    "path": str(path),
                    "mime_type": self._guess_mime_type(path.name, content_type),
                    "description": f"{description}: {path.name}",
                })
        loaded_files.append(record)
