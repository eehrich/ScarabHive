"""Images and audio a call hands to the CLI: written into the run's worktree (agy) or passed as stream-json image
blocks (Claude Code).
"""
from __future__ import annotations

import base64
import io
import logging
from typing import Any, Optional


from . import cli_agy, cli_claude

logger = logging.getLogger(__name__)


def _convert_image_to_png(raw: bytes) -> Optional[bytes]:
    """Convert a non-Anthropic image format (e.g. BMP, TIFF) to PNG if Pillow is available."""
    try:
        from PIL import Image
        with Image.open(io.BytesIO(raw)) as img:
            buf = io.BytesIO()
            img.save(buf, format="PNG")
            return buf.getvalue()
    except Exception:  # noqa: BLE001
        return None


def _prepare_media(task: str, raw_media: Any, *, agy: bool,
                   media_id: str) -> tuple[str, list[tuple[str, bytes]], list[dict[str, str]]]:
    """Validate internal ``_media`` items and rewrite task placeholders for the target CLI.

    Returns ``(updated_task, agy_files, claude_images)``.
    """
    if not isinstance(raw_media, list) or not raw_media:
        return task, [], []
    from agent_system.utils.multimodal_tool_content import attach_limit_mb

    agy_files: list[tuple[str, bytes]] = []
    claude_images: list[dict[str, str]] = []
    replacements: list[tuple[str, str]] = []
    for index, item in enumerate(raw_media, start=1):
        if not isinstance(item, dict):
            continue
        kind = str(item.get("kind") or "").lower()
        if kind not in ("image", "audio"):
            continue
        item_id = str(item.get("id") or index)
        placeholder = f"<<MEDIA:{item_id}>>"
        mime_type = str(item.get("mime_type") or "").lower().split(";", 1)[0].strip()
        data = item.get("data")
        name = str(item.get("name") or "")
        if not mime_type or not isinstance(data, str) or not data:
            replacements.append((placeholder, f"[{kind} not passed on]"))
            continue
        try:
            raw = base64.b64decode(data)
        except Exception:  # noqa: BLE001
            replacements.append((placeholder, f"[{kind} could not be decoded]"))
            continue
        if len(raw) > attach_limit_mb(kind) * 1024 * 1024:
            replacements.append((placeholder, f"[{kind} exceeds size limit]"))
            continue
        if agy:
            filename = cli_agy.agy_media_filename(len(agy_files) + 1, mime_type, name)
            rel_path = f"{cli_agy.AGY_MEDIA_DIR}/{media_id}/{filename}"
            agy_files.append((filename, raw))
            verb = "view it" if kind == "image" else "listen to it"
            replacements.append((placeholder, f"[Attached {kind}: {rel_path} -- {verb} with read_file]"))
        else:
            if kind != "image":
                replacements.append((placeholder, f"[{kind} not passed on]"))
                continue
            if mime_type == "image/jpg":
                mime_type = "image/jpeg"
            if mime_type not in cli_claude.CLAUDE_IMAGE_MIMES:
                converted = _convert_image_to_png(raw)
                if converted is None:
                    replacements.append((placeholder, "[image format not supported]"))
                    continue
                raw = converted
                mime_type = "image/png"
            if len(raw) > cli_claude.CLAUDE_IMAGE_MAX_BYTES:
                replacements.append((placeholder, "[image exceeds size limit]"))
                continue
            claude_images.append({"media_type": mime_type, "data": base64.b64encode(raw).decode("ascii")})
            label = f" ({name})" if name else ""
            replacements.append((placeholder, f"[Attached image #{len(claude_images)}{label}]"))
    extra_notes: list[str] = []
    for placeholder, note in replacements:
        if placeholder in task:
            task = task.replace(placeholder, note)
        else:
            extra_notes.append(note)
    if extra_notes:
        task = f"{task}\n\n" + "\n".join(extra_notes)
    return task, agy_files, claude_images
