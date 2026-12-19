"""Images a workflow needs on the ComfyUI server: resolving local sources and uploading them."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from agent_system.paths import resolve_data_path

from .base import ComfyUIBase
from .comfyui_client import ComfyUIClient

logger = logging.getLogger(__name__)


class UploadOps(ComfyUIBase):
    """Images a workflow needs on the ComfyUI server: resolving local sources and uploading them."""

    def _resolve_local_image_source(self, value: str) -> Path | None:
        """Resolve an LLM-provided image reference to a local file — safely.

        Accepts a path (absolute or CWD-relative) or a bare filename. Bare
        filenames are searched inside the upload_source_dirs allowlist (the
        plugin's own downloaded outputs live there), newest match wins —
        agents typically reference the file they just generated.

        Same security envelope as _op_upload_image: result must live inside
        upload_source_dirs and carry an allowed image extension. Returns None
        when nothing local matches (the value may simply be a filename that
        already exists in ComfyUI's input folder).
        """
        if not value or "\x00" in value or not self._upload_source_dirs:
            return None

        def _permitted(p: Path) -> bool:
            if not any(self._is_contained(p, root) for root in self._upload_source_dirs):
                return False
            if self._upload_image_extensions and p.suffix.lower() not in self._upload_image_extensions:
                return False
            return True

        raw = Path(value)
        candidates = [raw] if raw.is_absolute() else [raw, Path.cwd() / value]
        for candidate in candidates:
            # judged on the text first: resolve() or exists() on a UNC path makes Windows authenticate to its host
            if not self._lexically_inside(str(candidate), self._upload_source_dirs + self._upload_source_roots_as_named):
                continue
            try:
                resolved = candidate.resolve()
            except (OSError, RuntimeError):
                continue
            if resolved.exists() and resolved.is_file() and _permitted(resolved):
                return resolved

        # Bare filename: search the allowlisted roots (downloaded outputs,
        # image assets). Reject values with separators — those were paths
        # that simply don't exist, not names to hunt for.
        if raw.name != value:
            return None
        matches: list[Path] = []
        for root in self._upload_source_dirs:
            if not root.exists():
                continue
            try:
                matches.extend(p for p in root.rglob(value) if p.is_file() and _permitted(p.resolve()))
            except OSError as e:
                logger.debug("rglob failed under %s: %s", root, e)
        if not matches:
            return None
        return max(matches, key=lambda p: p.stat().st_mtime)

    async def _ensure_image_on_server(
        self, value: str, exec_client: "ComfyUIClient", status: Any
    ) -> str | None:
        """Auto-upload for LoadImage parameters — the structural fix for the
        recurring "Invalid image file" failures.

        Agents referenced freshly generated outputs by filename, but
        LoadImage only reads ComfyUI's INPUT folder — and even a dutiful
        manual upload_image lands on the PRIMARY server while execute picks
        the least-loaded one, so multi-server setups desynced. Uploading the
        locally downloaded copy to the server that will run THIS workflow
        removes both failure modes.

        Returns the server-side filename to inject, or None to leave the
        parameter untouched (e.g. already-uploaded input names).
        """
        local = self._resolve_local_image_source(value)
        if local is None:
            return None
        try:
            image_data = local.read_bytes()
        except OSError as e:
            logger.warning("Auto-upload: cannot read %s: %s", local, e)
            return None
        result = await exec_client.upload_image(
            image_data=image_data, filename=local.name, overwrite=True)
        if "error" in result:
            logger.warning("Auto-upload of %s failed: %s", local.name, result["error"])
            return None
        uploaded = result.get("name", local.name)
        if status:
            await status.progress(f"Auto-uploaded '{local.name}' to execution server")
        logger.info("Auto-uploaded %s -> '%s' for LoadImage parameter", local, uploaded)
        return uploaded

    async def _op_upload_image(self, params: dict[str, Any], status: Any) -> dict[str, Any]:
        """Upload a local image file to ComfyUI's input folder.

        The returned filename can be used as the ``reference_image`` (or
        ``image``) parameter in workflows that accept an input image
        (e.g. ``sdxl_img2img``, ``sdxl_ipadapter``).

        Args:
            params: Must contain ``file_path`` — path to the local image file.

        Returns:
            Dict with ``filename`` (ComfyUI-internal name) on success, or
            ``error`` on failure.
        """
        file_path_str = params.get("file_path")
        if not file_path_str:
            if status:
                await status.error("file_path is required for upload_image")
            return {"error": "file_path is required"}

        # SECURITY: file_path comes from the LLM. Constrain it to the
        # configured upload_source_dirs allowlist so the tool cannot be
        # tricked into reading arbitrary host files (e.g. /etc/passwd,
        # SSH keys, .env). Reject paths with null bytes outright.
        if "\x00" in file_path_str:
            err = "file_path contains null bytes"
            if status:
                await status.error(err)
            return {"error": err}

        if not self._upload_source_dirs:
            err = "upload_image disabled (no upload_source_dirs configured)"
            if status:
                await status.error(err)
            return {"error": err}

        # data/... lands in the data directory (agent_system/paths.py)
        raw = resolve_data_path(file_path_str)
        candidates = [raw] if raw.is_absolute() else [raw, Path.cwd() / raw]
        file_path: Path | None = None
        for candidate in candidates:
            # judged on the text first: resolve() or exists() on a UNC path makes Windows authenticate to its host
            if not self._lexically_inside(str(candidate), self._upload_source_dirs + self._upload_source_roots_as_named):
                continue
            try:
                resolved = candidate.resolve()
            except (OSError, RuntimeError):
                continue
            if not resolved.exists() or not resolved.is_file():
                continue
            if any(self._is_contained(resolved, root) for root in self._upload_source_dirs):
                file_path = resolved
                break

        if file_path is None:
            roots = ", ".join(str(r) for r in self._upload_source_dirs)
            err = (
                f"file_path {file_path_str!r} not found inside the configured "
                f"upload_source_dirs allowlist ({roots})"
            )
            if status:
                await status.error(err)
            return {"error": err}

        # Defense-in-depth: even if a non-image file (DB, .env, JSON
        # trace) sits inside an allowed root, refuse to upload it as
        # an "image". Closes the exfil window that a broad allowlist
        # would otherwise leave open.
        if self._upload_image_extensions:
            ext = file_path.suffix.lower()
            if ext not in self._upload_image_extensions:
                allowed_exts = ", ".join(sorted(self._upload_image_extensions))
                err = (
                    f"file_path {file_path.name!r} extension {ext!r} not in "
                    f"the allowed image extensions ({allowed_exts})"
                )
                if status:
                    await status.error(err)
                return {"error": err}

        try:
            image_data = file_path.read_bytes()
        except OSError as e:
            if status:
                await status.error(f"Cannot read file: {e}")
            return {"error": f"Cannot read file: {e}"}

        if status:
            await status.progress(f"Uploading {file_path.name} to ComfyUI…")

        result = await self.client.upload_image(
            image_data=image_data,
            filename=file_path.name,
            overwrite=True,
        )

        if "error" in result:
            if status:
                await status.error(f"Upload failed: {result['error']}")
            return result

        filename = result.get("name", file_path.name)
        if status:
            await status.end(f"Uploaded as '{filename}'")
        return {
            "status": "uploaded",
            "filename": filename,
            "subfolder": result.get("subfolder", ""),
            "message": f"Use filename='{filename}' as reference_image parameter in workflows",
        }

    # =========================================================================
    # Web UI
    # =========================================================================
