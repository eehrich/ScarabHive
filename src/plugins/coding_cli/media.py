"""Images and audio a call hands to the CLI: written into the run's worktree (agy) or passed as stream-json image
blocks (Claude Code).
"""
from __future__ import annotations

import base64
import logging
from typing import Any

from . import cli_agy

logger = logging.getLogger(__name__)


def _prepare_media(task: str, raw_media: Any, *, agy: bool,
                   media_id: str) -> tuple[str, list[tuple[str, bytes]], list[dict[str, str]]]:
    """Validate internal ``_media`` items and rewrite task placeholders for the target CLI.

    Returns ``(updated_task, agy_files, claude_images)``.
    """
    if not isinstance(raw_media, list) or not raw_media:
        return task, [], []
    from agent_system.llm.models import ContentPart, in_brackets
    from agent_system.utils.multimodal_media import CLAUDE_IMAGES, MediaLimits, attach_limit_mb, fit_part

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
        label = in_brackets(name)
        if not mime_type or not isinstance(data, str) or not data:
            replacements.append((placeholder, f"[{kind} not passed on{label}]"))
            continue
        try:
            raw = base64.b64decode(data)
        except Exception:  # noqa: BLE001
            replacements.append((placeholder, f"[{kind} could not be decoded{label}]"))
            continue
        if len(raw) > attach_limit_mb(kind) * 1024 * 1024:
            replacements.append((placeholder, f"[{kind} exceeds size limit{label}]"))
            continue
        if kind != "image" and not agy:
            replacements.append((placeholder, f"[{kind} not passed on{label}]"))
            continue
        fitted_note = None
        if kind == "image":
            # The API behind Claude Code fails the whole run over an image it does not take.
            image, fitted_note = fit_part(ContentPart("image", data=data, mime=mime_type),
                                          MediaLimits() if agy else CLAUDE_IMAGES)
            if image is None or not image.data:
                replacements.append((placeholder, f"[image not passed on: {fitted_note}{label}]"))
                continue
            data, mime_type = image.data, image.mime or mime_type
            raw = base64.b64decode(data)
        if agy:
            filename = cli_agy.agy_media_filename(len(agy_files) + 1, mime_type, name)
            rel_path = f"{cli_agy.AGY_MEDIA_DIR}/{media_id}/{filename}"
            agy_files.append((filename, raw))
            verb = "view it" if kind == "image" else "listen to it"
            replacements.append((placeholder, f"[Attached {kind}: {rel_path} -- {verb} with read_file]"))
        else:
            claude_images.append({"media_type": mime_type, "data": data})
            replacements.append((placeholder, " ".join(
                filter(None, [f"[Attached image #{len(claude_images)}{label}]", fitted_note]))))
    extra_notes: list[str] = []
    for placeholder, note in replacements:
        if placeholder in task:
            task = task.replace(placeholder, note)
        else:
            extra_notes.append(note)
    if extra_notes:
        task = f"{task}\n\n" + "\n".join(extra_notes)
    return task, agy_files, claude_images
