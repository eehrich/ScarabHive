"""media_ops tool server — move media between disk and the agent's context.

Both directions, because neither existed:

* ``load``  — audio_ops/comfyui/image_compose can only hand back media they
  produced themselves. This loads what is already on disk, via the same
  mechanism: a ``_multimodal_content`` entry in the tool result, which
  the agent's tool execution pops and attaches to the tool answer
  (``pop_multimodal_content`` in ``servers/agent/components/tool_call_contract.py``).
* ``list_context`` / ``save`` — media that arrived inline (base64) lives only
  in the conversation and is lost when the context is compacted. These two put
  it on disk under a name the agent chooses.

SECURITY: every path — the one read AND the one written — arrives verbatim from
LLM tool arguments. Unbounded, ``load`` is an arbitrary-file-read primitive
whose payload lands base64-encoded in the model context, and ``save`` an
arbitrary-file-write primitive. Both therefore route through ``_resolve()``,
which delegates to the shared ``agent_system.utils.path_sandbox`` — the same
boundary ``file_ops`` uses, so there is one interpretation of "inside
``allowed_directories``" rather than one per plugin. ``save`` declares itself
as a write, so a ``read_only`` sandbox refuses it without a second flag.
"""
from __future__ import annotations

import asyncio
import hashlib
import logging
import shutil
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from agent_system.llm.models import MEDIA_KINDS, read_part
from agent_system.paths import data_path, resolve_data_path
from agent_system.tools.schema_based import SchemaBasedToolServer
from agent_system.utils.fields import field_of
from agent_system.utils.multimodal_media import (
    DEFAULT_MAX_AUDIO_SIZE_MB,
    DEFAULT_MAX_IMAGE_SIZE_MB,
    attach_problem,
    extract_inline_media,
)
from agent_system.utils.params import as_bool, bool_param
from agent_system.utils.path_sandbox import BoundRoot, PathSandbox, PathSandboxDenied, remote_outside

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)

# Extension -> (multimodal type, mime type). Doubles as the allowlist: an
# extension that is not in here is refused. Deliberately explicit instead of
# mimetypes.guess_type(), which is registry-driven on Windows and has no notion
# of "is this something a model can look at".
MEDIA_TYPES: Dict[str, tuple[str, str]] = {
    ".png": ("image", "image/png"),
    ".jpg": ("image", "image/jpeg"),
    ".jpeg": ("image", "image/jpeg"),
    ".gif": ("image", "image/gif"),
    ".webp": ("image", "image/webp"),
    ".bmp": ("image", "image/bmp"),
    ".wav": ("audio", "audio/wav"),
    ".mp3": ("audio", "audio/mpeg"),
    ".ogg": ("audio", "audio/ogg"),
    ".flac": ("audio", "audio/flac"),
    ".m4a": ("audio", "audio/mp4"),
    ".aac": ("audio", "audio/aac"),
    ".mp4": ("video", "video/mp4"),
    ".webm": ("video", "video/webm"),
    ".avi": ("video", "video/avi"),
    ".mov": ("video", "video/quicktime"),
}


class MediaOpsServer(SchemaBasedToolServer):
    """Moves image/audio/video between disk and the conversation.

    Every path — read or written — must resolve inside ``allowed_directories``.
    """

    #: Tools whose disk access is confined to a caller-bound ``root`` (and refused without one under ``require_root``).
    _ROOT_TOOLS = frozenset({"load", "save", "share"})

    def __init__(self, name: str, system_config: "AgentSystemConfig",
                 server_config: "ToolServerConfig") -> None:
        super().__init__(name, system_config, server_config)

        # ONE mapping, read once. Config may arrive as top-level plugin keys
        # (ToolServerConfig extra="allow") or under a 'config:' sub-block; both are
        # merged here so neither style is swallowed silently.
        top_level = getattr(server_config, "model_extra", None) or {}
        sub = getattr(server_config, "config", None) or {}
        cfg = {**top_level, **sub}

        project_root = Path.cwd()
        self.max_file_size_mb: float = float(cfg.get("max_file_size_mb", 20))
        # Audio is loaded as a part: this much by default, at no more than this rate, channels kept.
        self.audio_clip_seconds: float = float(cfg.get("audio_clip_seconds", 60))
        self.audio_sample_rate: int = int(cfg.get("audio_sample_rate", 16000))
        # Deliberately NO self.project_root: the base lives in the sandbox. A
        # second attribute beside it can be set without taking effect — a test
        # walked straight past that and stayed green.

        load_only = cfg.get("load_only")
        # An empty text (an unset ${VAR}) counts as on, as for require_root: it must not open the other tools.
        self.load_only: bool = False if load_only is None else as_bool(load_only, True, name="load_only", strict=True)
        read_only = as_bool(cfg.get("read_only", False), name="read_only", strict=True) or self.load_only

        # The boundary itself is shared (agent_system.utils.path_sandbox) —
        # the same resolution file_ops uses, instead of two readings of one
        # idea. read_only belongs to that vocabulary: when set, this server
        # still loads but no longer writes anything back.
        # Only a missing key gets the default: an empty list allows nothing
        # (fail closed), it must not quietly become the data directory.
        roots = cfg.get("allowed_directories")
        self._sandbox = PathSandbox.from_config(
            [str(data_path())] if roots is None else roots,
            base=project_root,
            read_only=read_only,
        )

        # Shared per-call root confinement (same BoundRoot helper as file_ops).
        # When held to a root folder, relative paths start at that root and cannot escape it.
        def _validate_root(raw: str, must_exist: bool) -> Path:
            folder = self._sandbox.resolve(raw, allow_imagined_root=False)
            if must_exist and not folder.exists():
                raise FileNotFoundError(f"Path does not exist: {raw}")
            return folder

        self._bound_root = BoundRoot(
            server_name=name,
            require_root=cfg.get("require_root", False),
            validate_folder=_validate_root,
            make_held=lambda folder: PathSandbox(
                roots=(folder,),
                base=folder,
                read_only=self._sandbox.read_only,
                relocate_data=False,
            ),
            tool_noun="media tool",
            error_type="PermissionError",
            context_name=f"media_ops_held_{name}",
        )
        if self.require_root:
            logger.info("%s: require_root: only calls of a run held to a folder are answered", name)

        logger.info("MediaOpsServer '%s' initialized — roots=%s, max=%.1f MB, read_only=%s, load_only=%s, require_root=%s",
                    name, [str(r) for r in self._sandbox.roots], self.max_file_size_mb,
                    self._sandbox.read_only, self.load_only, self.require_root)

    @property
    def require_root(self) -> bool:
        return self._bound_root.require_root

    @require_root.setter
    def require_root(self, value: bool) -> None:
        self._bound_root.require_root = value

    @property
    def sandbox(self) -> PathSandbox:
        """The active sandbox: the folder the call's tool bindings hold it to, else the instance's."""
        return self._bound_root.current(self._sandbox)

    @sandbox.setter
    def sandbox(self, value: PathSandbox) -> None:
        self._sandbox = value

    def sandbox_of_the_run(self, tool: str = "save") -> PathSandbox:
        """The sandbox a call of *tool* works in, for pre-call hooks (file_checkpoints)."""
        return self._bound_root.for_run(tool, self._sandbox)

    async def call(self, tool: str, params: Dict[str, Any]) -> Any:
        """Confine load, save and share to ``params['_bound']['root']`` when bound, or refuse under ``require_root``."""
        method = self._get_method_name(tool)
        return await self._bound_root.call_with_root(
            params,
            lambda: super(MediaOpsServer, self).call(tool, params),
            enforce=method in self._ROOT_TOOLS,
        )

    def get_template_vars(self) -> Dict[str, Any]:
        """Feed schema.yaml so read_only hides `save` and load_only advertises `load` alone.

        Same pattern as file_ops: refusing at the boundary is correct but
        costs the model a turn on a tool it was offered and cannot use.
        """
        vars = super().get_template_vars()
        vars["read_only"] = self._sandbox.read_only
        vars["load_only"] = self.load_only
        vars["audio_clip_seconds"] = f"{self.audio_clip_seconds:g}"
        vars["audio_khz"] = f"{self.audio_sample_rate / 1000:g}"
        return vars

    @property
    def allowed_roots(self) -> list[Path]:
        """The resolved roots (for callers and tests that read them)."""
        return list(self.sandbox.roots)

    def _resolve(self, path: str, *, write: bool = False) -> Path:
        """Resolve `path` and assert it is inside a sandbox root.

        resolve() collapses ``..`` and follows symlinks, so both traversal and
        symlink escapes are caught. Raises PathSandboxDenied otherwise.
        """
        return self.sandbox.resolve(path, write=write)

    async def load(self, params: Dict[str, Any]) -> Dict[str, Any]:
        status = params.get("_status")
        path = params.get("path")
        if not path or not isinstance(path, str):
            return await _fail(status, "path is required (string)", "ValidationError")

        try:
            full = self._resolve(path)
        except PathSandboxDenied as e:
            return await _fail(status, str(e), "PermissionError")

        if not full.is_file():
            return await _fail(status, f"File not found: {full}", "FileNotFoundError")

        entry = MEDIA_TYPES.get(full.suffix.lower())
        if entry is None:
            return await _fail(
                status,
                f"Unsupported file type: {full.suffix or '(no extension)'}. "
                f"Supported extensions: {', '.join(sorted(MEDIA_TYPES))}",
                "UnsupportedMediaType",
            )
        content_type, mime_type = entry

        clip_info: Optional[Dict[str, Any]] = None
        if content_type == "audio":
            try:
                clip = await self._audio_clip(full, params.get("start"), params.get("duration"))
            except ValueError as e:
                return await _fail(status, str(e), "ValidationError")
            except RuntimeError as e:
                return await _fail(status, str(e), "ProcessingError")
            if clip is not None:
                if clip[0] != full:
                    mime_type = "audio/wav"
                full, clip_info = clip
        elif params.get("start") is not None or params.get("duration") is not None:
            return await _fail(status, "start and duration apply to audio only", "ValidationError")

        size_bytes = full.stat().st_size
        size_mb = size_bytes / (1024 * 1024)
        # The attachment is encoded per request by multimodal_media,
        # which silently drops a file above ITS limit: a larger configured
        # limit would answer "success" for a file the model never sees.
        limit_mb = min(self.max_file_size_mb,
                       DEFAULT_MAX_AUDIO_SIZE_MB if content_type == "audio"
                       else DEFAULT_MAX_IMAGE_SIZE_MB)
        if size_mb > limit_mb:
            return await _fail(
                status,
                f"File is too large for the context: {size_mb:.1f} MB "
                f"(limit {limit_mb:g} MB): {full}",
                "FileTooLarge",
            )

        # The encoder leaves out an image no vision API takes: "loaded" for
        # it would report a picture the model never sees.
        if content_type == "image" and (problem := attach_problem(full, "image")):
            return await _fail(status, problem, "UnsupportedMediaType")

        description = f"Loaded {content_type}: {full.name}"
        if clip_info:
            description = f"Loaded audio: {clip_info['source']} {clip_info['start']:g}-{clip_info['end']:g} s"
        if status:
            await status.end(
                f"{description} [{_fmt_size(size_bytes)}]",
                meta={"path": str(full)},
            )
        result: Dict[str, Any] = {
            "status": "success",
            "path": str(full),
            "type": content_type,
            "mime_type": mime_type,
            "size_mb": round(size_mb, 2),
            "_multimodal_content": [{
                "type": content_type,
                "path": str(full),
                "mime_type": mime_type,
                "description": description,
            }],
        }
        if clip_info:
            result["clip"] = {k: clip_info[k] for k in ("source", "start", "end", "total_seconds")}
            rest = clip_info["total_seconds"] - clip_info["end"]
            result["message"] = (
                f"Loaded {clip_info['start']:g}-{clip_info['end']:g} s of {clip_info['total_seconds']:g} s, "
                f"{clip_info['channels']} channel(s), {clip_info['rate']} Hz."
                + (f" {rest:g} s follow: start={clip_info['end']:g} loads the next part." if rest > 0.05 else ""))
        return result

    async def _audio_clip(self, source: Path, start: Any, duration: Any) -> Optional[tuple[Path, Dict[str, Any]]]:
        """The part of ``source`` to hear, as a WAV at no more than ``audio_sample_rate`` with the source's
        channels (stereo stays: where an instrument sits is part of the music), or None when there is no
        ffmpeg (the file then goes in whole, as before). A file that already fits goes in as it is.

        A whole render at 22 kHz stereo was megabytes per load; a few of them pushed a request over the
        byte limit, the context engineer evicted the older ones, and the model loaded them again --
        a loop of 73 loads in one run. A part of a minute at 16 kHz is a fraction of that.
        """
        for name, value in (("start", start), ("duration", duration)):
            if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))):
                raise ValueError(f"{name} must be a number of seconds")
        start_s = float(start or 0)
        if start_s < 0:
            raise ValueError("start must be 0 or more")
        dur_s = float(duration) if duration is not None else self.audio_clip_seconds
        if dur_s <= 0:
            raise ValueError("duration must be more than 0")
        if not (shutil.which("ffprobe") and shutil.which("ffmpeg")):
            if start is not None or duration is not None:
                raise RuntimeError("Cutting audio needs ffmpeg, which is not installed: load the whole file "
                                   "without start and duration.")
            return None

        probe = await _run(["ffprobe", "-v", "error", "-select_streams", "a:0",
                            "-show_entries", "stream=sample_rate,channels:format=duration",
                            "-of", "default=noprint_wrappers=1", str(source)])
        info = dict(line.split("=", 1) for line in probe.splitlines() if "=" in line)
        try:
            total = float(info["duration"])
            rate, channels = int(info["sample_rate"]), int(info["channels"])
        except (KeyError, ValueError):
            raise RuntimeError(f"Not readable as audio: {source.name}") from None
        if start_s >= total:
            raise ValueError(f"start {start_s:g} s is past the end: {source.name} is {total:g} s long")
        end_s = min(total, start_s + dur_s)
        whole = start_s == 0 and end_s == total
        if whole and rate <= self.audio_sample_rate:
            return source, {"rate": rate, "channels": channels, "source": source.name, "start": 0.0,
                            "end": round(total, 2), "total_seconds": round(total, 2)}
        rate = min(rate, self.audio_sample_rate)  # never upsample: it only adds bytes
        # A part above the attachment limit would be cut, then refused: say so before ffmpeg runs.
        limit_mb = min(self.max_file_size_mb, DEFAULT_MAX_AUDIO_SIZE_MB)
        max_seconds = limit_mb * 1024 * 1024 / (rate * channels * 2)
        if end_s - start_s > max_seconds:
            raise ValueError(f"A part of {end_s - start_s:g} s at {rate} Hz, {channels} channel(s) is over "
                             f"the {limit_mb:g} MB limit: take a duration of at most {int(max_seconds)} s.")

        st = source.stat()
        key = hashlib.sha256(f"{source}|{st.st_mtime_ns}|{st.st_size}|{start_s}|{end_s}|"
                             f"{rate}".encode()).hexdigest()[:12]
        # Same file, same part: the same clip path, so a second load is recognised as a duplicate.
        # ponytail: clips are never swept; they are small (64 KB/s stereo), add a TTL if the folder grows.
        clip = data_path("media_ops", "clips") / f"{source.stem}_{start_s:g}-{end_s:g}s_{key}.wav"
        if not clip.is_file():
            clip.parent.mkdir(parents=True, exist_ok=True)
            # Own temp name per call: two loads of the same part at once must not share one.
            tmp = clip.with_name(f"{clip.stem}.{uuid.uuid4().hex[:8]}.part.wav")
            try:
                await _run(["ffmpeg", "-v", "error", "-y", "-ss", f"{start_s}", "-t", f"{end_s - start_s}",
                            "-i", str(source), "-ar", str(rate),
                            "-c:a", "pcm_s16le", str(tmp)])
                try:
                    tmp.replace(clip)
                except OSError:
                    if not clip.is_file():  # another load did not win the race either
                        raise RuntimeError(f"Could not store the part of {source.name}") from None
            finally:
                tmp.unlink(missing_ok=True)
        return clip, {"rate": rate, "channels": channels, "source": source.name, "start": round(start_s, 2), "end": round(end_s, 2),
                      "total_seconds": round(total, 2)}

    def _live_messages(self, params: Dict[str, Any]) -> List[Any]:
        """Current conversation of the calling agent.

        Same access path as context_engineer's compact(): live messages first
        (they include the turn that is calling us), persisted session tracker
        as fallback. A missing agent/session is an error, never an empty list —
        "no media in context" and "we never looked" must not read alike.
        """
        agent = params.get("_agent")
        session_id = params.get("_session_id")
        if not agent or not session_id:
            raise LookupError(
                "Session context not available — this tool only works when "
                "called by an agent inside a session."
            )

        messages = None
        if hasattr(agent, "get_live_messages"):
            live = agent.get_live_messages(session_id)
            if isinstance(live, list):
                messages = live
        if not messages:
            tracker = getattr(agent, "_session_tracker", None)
            if tracker is None:
                raise LookupError(
                    f"No live messages for session {session_id} and the agent "
                    f"has no session tracker to fall back to."
                )
            messages = tracker.get_session_messages(session_id)
        return messages or []

    async def list_context(self, params: Dict[str, Any]) -> Dict[str, Any]:
        status = params.get("_status")
        if self.load_only:
            return await _fail(status, "Instance is configured as load_only; only load is allowed.", "PermissionError")
        try:
            entries = _context_media(self._live_messages(params))
        except LookupError as e:
            return await _fail(status, str(e), "SessionContextMissing")

        if status:
            await status.end(f"{len(entries)} media item(s) in context")
        return {
            "status": "success",
            "count": len(entries),
            "media": [{k: v for k, v in e.items() if not k.startswith("_")}
                      for e in entries],
        }

    async def save(self, params: Dict[str, Any]) -> Dict[str, Any]:
        status = params.get("_status")
        # First gate, before anything else: a read-only sandbox cannot be
        # talked into a write by any argument, and the model gets the reason
        # instead of a validation complaint about the arguments it supplied.
        if self.sandbox.read_only:
            return await _fail(
                status,
                f"Sandbox is read-only, refusing to write: {params.get('path')}",
                "PermissionError")

        media_id = params.get("id")
        target = params.get("path")
        if not media_id or not isinstance(media_id, str):
            return await _fail(status,
                               "id is required (string, from media_ops_list_context)",
                               "ValidationError")
        if not target or not isinstance(target, str):
            return await _fail(status, "path is required (string)", "ValidationError")

        try:
            entries = _context_media(self._live_messages(params))
        except LookupError as e:
            return await _fail(status, str(e), "SessionContextMissing")

        entry = next((e for e in entries if e["id"] == media_id), None)
        if entry is None:
            return await _fail(
                status,
                f"No media with id {media_id!r} in the current context. "
                f"Call media_ops_list_context for the current ids "
                f"({len(entries)} item(s) available).",
                "MediaNotFound",
            )
        if entry.get("error"):
            return await _fail(status,
                               f"Media {media_id} cannot be saved: {entry['error']}",
                               "MediaUnreadable")

        # Already a file on disk — hand back the path instead of copying it.
        if not entry["inline"]:
            if status:
                await status.end(f"Already on disk: {entry['path']} -- nothing written")
            return {
                "status": "success",
                "path": entry["path"],
                "copied": False,
                "message": "Already on disk — nothing was written.",
            }

        try:
            full = self._resolve(target, write=True)
        except PathSandboxDenied as e:
            return await _fail(status, str(e), "PermissionError")

        if full.suffix.lower() not in MEDIA_TYPES:
            return await _fail(
                status,
                f"Unsupported target extension: {full.suffix or '(none)'}. "
                f"Supported extensions: {', '.join(sorted(MEDIA_TYPES))}",
                "UnsupportedMediaType",
            )
        try:
            overwrite = bool_param(params, "overwrite")  # "false" as text is a true value in Python
        except ValueError as e:
            return await _fail(status, str(e), "ValidationError")
        if full.exists() and not overwrite:
            return await _fail(
                status,
                f"File already exists: {full}. Pass overwrite=true to replace it.",
                "FileExists",
            )

        full.parent.mkdir(parents=True, exist_ok=True)
        full.write_bytes(entry["_data"])
        logger.info("media_ops saved %s (%d bytes) -> %s",
                    media_id, len(entry["_data"]), full)
        if status:
            await status.end(
                f"Saved {entry['type']} -> {full.name} "
                f"({_fmt_size(len(entry['_data']))})",
                meta={"path": str(full)},
            )
        return {
            "status": "success",
            "path": str(full),
            "copied": True,
            "bytes": len(entry["_data"]),
            "type": entry["type"],
        }

    async def share(self, params: Dict[str, Any]) -> Dict[str, Any]:
        """Hand a file to the person: a copy kept with the session, served at an address the chat shows
        an image from and offers for download (agent_system/services/session_files.py). The model gets
        the Markdown to put in its answer."""
        from agent_system.services import session_files

        status = params.get("_status")
        if self.load_only:
            return await _fail(status, "Instance is configured as load_only; only load is allowed.", "PermissionError")
        path = params.get("path")
        if not path or not isinstance(path, str):
            return await _fail(status, "path is required (string)", "ValidationError")
        from agent_system.services.session_service import is_ephemeral_session
        session_id = params.get("_session_id")
        # an ephemeral session is never stored: nobody could open the link once the run is over
        if not session_id or is_ephemeral_session(session_id):
            return await _fail(status, "Only an agent in a stored session can hand a file to its person.",
                               "SessionContextMissing")
        try:
            full = self._resolve(path)
        except PathSandboxDenied as e:
            return await _fail(status, str(e), "PermissionError")
        if not full.is_file():
            return await _fail(status, f"File not found: {full}", "FileNotFoundError")
        entry = MEDIA_TYPES.get(full.suffix.lower())
        if entry is None:
            return await _fail(status, f"Unsupported file type: {full.suffix or '(no extension)'}. "
                                       f"Supported extensions: {', '.join(sorted(MEDIA_TYPES))}",
                               "UnsupportedMediaType")
        name = params.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            return await _fail(status, "name must be a non-empty string", "ValidationError")
        if name and Path(name).suffix.lower() != full.suffix.lower():
            name = f"{name}{full.suffix}"  # the name the person sees, the type it is
        try:
            url, copy = session_files.hand_over(session_files.default_root(), params.get("_user_id") or "anonymous",
                                                session_id, full, name)
        except (OSError, ValueError) as e:
            return await _fail(status, f"Could not hand the file over: {e}", "ShareFailed")
        label = copy.stem.replace("]", "")
        markdown = f"![{label}]({url})" if entry[0] == "image" else f"[{copy.name}]({url})"
        if status:
            await status.end(f"Handed over {copy.name} ({_fmt_size(copy.stat().st_size)})", meta={"url": url})
        return {
            "status": "success",
            "url": url,
            "markdown": markdown,
            "message": "Put the markdown into your answer as it is: the chat shows the image (or a link) there, "
                       "with a download. The person cannot open the path on the server.",
        }


def _media_id(payload: bytes | str) -> str:
    """Stable handle for a media item — same bytes (or same path) = same id.

    Position would be the cheaper key, but message indices shift under
    compaction between the list call and the save call.
    """
    raw = payload if isinstance(payload, bytes) else payload.encode("utf-8")
    return "m" + hashlib.sha256(raw).hexdigest()[:12]


def _entry(item: Any, msg_index: int, origin: str) -> Optional[Dict[str, Any]]:
    """One media item -> listing entry, or None if it carries no media.

    Inline entries keep the decoded bytes under ``_data`` for save(); the
    listing strips that.
    """
    kind = read_part(item).kind
    if kind not in MEDIA_KINDS:
        return None

    entry: Dict[str, Any] = {
        "type": kind,
        "message_index": msg_index,
        "origin": origin,
    }

    # Already on disk (MultimodalToolContent) — nothing to write later.
    path = field_of(item, "path")
    if path:
        p = Path(str(path))
        # Stat where the request reads it from (a stored data/... path lands in
        # the data directory) -- and never a host or device path: stat-ing
        # \\host\share signs in to that host with the user's credentials.
        on_disk = resolve_data_path(p)
        size = None
        if not remote_outside(str(on_disk), Path.cwd(), ()) and on_disk.is_file():
            size = on_disk.stat().st_size
        entry.update(
            id=_media_id(str(p)), path=str(p), inline=False,
            mime_type=field_of(item, "mime_type"), size_bytes=size,
        )
        return entry

    try:
        data, mime, name = extract_inline_media(item)
    except ValueError as e:
        # Corrupt payload: say so instead of dropping the item silently.
        entry.update(id=None, inline=True, error=f"undecodable base64: {e}")
        return entry
    if data is None:
        return None  # remote URL or text item — no bytes in the context

    entry.update(id=_media_id(data), inline=True, mime_type=mime,
                 name=name, size_bytes=len(data), _data=data)
    return entry


def _context_media(messages: Any) -> List[Dict[str, Any]]:
    """All media in the conversation, deduplicated by id, in message order.

    Media sits in TWO places per message: as an item in ``content`` (list form)
    and in ``multimodal_content`` (what a tool attached). Both are scanned.
    """
    entries: List[Dict[str, Any]] = []
    seen: set[str] = set()
    for idx, msg in enumerate(messages or []):
        content = field_of(msg, "content")
        candidates = list(content) if isinstance(content, list) else []
        items = [(c, "content") for c in candidates]
        items += [(m, "multimodal_content")
                  for m in (field_of(msg, "multimodal_content") or [])]
        for item, origin in items:
            entry = _entry(item, idx, origin)
            if entry is None:
                continue
            if entry["id"] and entry["id"] in seen:
                continue
            if entry["id"]:
                seen.add(entry["id"])
            entries.append(entry)
    return entries


#: ffprobe/ffmpeg on one clip; a stuck decoder must not hold the tool call forever.
_FFMPEG_SECONDS = 60


async def _run(cmd: List[str]) -> str:
    """Run ffmpeg or ffprobe; stdout on success, RuntimeError with the tail of stderr otherwise."""
    proc = await asyncio.create_subprocess_exec(
        *cmd, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
    try:
        out, err = await asyncio.wait_for(proc.communicate(), _FFMPEG_SECONDS)
    except asyncio.TimeoutError:
        proc.kill()
        await proc.wait()
        raise RuntimeError(f"{cmd[0]} took over {_FFMPEG_SECONDS} s and was stopped") from None
    if proc.returncode != 0:
        raise RuntimeError(f"{cmd[0]} failed: {err.decode(errors='replace')[-300:].strip()}")
    return out.decode(errors="replace")


def _fmt_size(n: int) -> str:
    """Human size for status lines -- '0.00 MB' for a 3 KB file says nothing."""
    return f"{n / 1048576:.1f} MB" if n >= 1048576 else f"{n / 1024:.1f} KB"


def _error(msg: str, kind: str) -> Dict[str, Any]:
    return {"status": "error", "error": msg, "error_type": kind}


async def _fail(status: Any, msg: str, kind: str) -> Dict[str, Any]:
    """Error result that also lands in the status stream.

    Without this the surrounding StatusScope closes with its default
    'completed' -- a denied load would read as a success in the CLI/WebUI.
    """
    if status:
        await status.error(msg, meta={"error_type": kind})
    return _error(msg, kind)


PLUGIN_FACTORY = MediaOpsServer
