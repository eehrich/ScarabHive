"""What every ComfyUI operation shares: configuration, the server pool and its load balancing, output directories, path containment, the web panel hooks."""

from __future__ import annotations

import asyncio
import logging
import ntpath
import os
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

from fastapi import APIRouter

from agent_system.paths import data_path
from agent_system.services.user_data import register_user_data_holder
from agent_system.tools.schema_based import SchemaBasedToolServer

from .comfyui_client import ComfyUIClient
from .job_tracker import ComfyUIJobTracker
from .web_endpoints import ComfyUIWebEndpoints

if TYPE_CHECKING:
    from agent_system.config import AgentSystemConfig, ToolServerConfig

logger = logging.getLogger(__name__)


# the most of a text an answer carries; the file keeps all of it
TEXT_CONTENT_MAX_CHARS = 100_000


def capped_text(text: str) -> dict[str, Any]:
    """A text for an answer: its content up to TEXT_CONTENT_MAX_CHARS, its size, and whether it was cut."""
    record: dict[str, Any] = {"content": text[:TEXT_CONTENT_MAX_CHARS], "size_bytes": len(text.encode("utf-8"))}
    if len(text) > TEXT_CONTENT_MAX_CHARS:
        record["truncated"] = True
    return record


def bad_prefix(prefix: Any) -> str | None:
    """Why an output_prefix is refused, or None. It becomes part of a file name: one plain name, no path."""
    if isinstance(prefix, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,64}", prefix):
        return None
    return f"output_prefix {prefix!r} must be 1 to 64 letters, digits, '_', '.' or '-'"


class ComfyUIBase(SchemaBasedToolServer):
    """What every ComfyUI operation shares: configuration, the server pool and its load balancing, output directories, path containment, the web panel hooks."""

    def __init__(
        self,
        name: str,
        system_config: "AgentSystemConfig",
        server_config: "ToolServerConfig"
    ) -> None:
        """Initialize ComfyUI server.
        
        Args:
            name: Plugin instance name
            system_config: System-wide configuration
            server_config: Plugin-specific configuration
        """
        super().__init__(name, system_config, server_config)
        
        # Server configuration - directly from server_config attributes
        self.host = getattr(server_config, 'host', "127.0.0.1")
        self.port = getattr(server_config, 'port', 8188)
        self.timeout = getattr(server_config, 'timeout_seconds', 300)
        # Threshold for detecting lost jobs (unknown status) - fail early if job stays unknown
        self.unknown_threshold = getattr(server_config, 'unknown_threshold_seconds', 60)
        self._lb_strategy = getattr(server_config, 'strategy', 'least_loaded') or 'least_loaded'

        # Build server list for load balancing.
        # If 'servers' list is configured, use it; otherwise fall back to single host/port.
        raw_servers = getattr(server_config, 'servers', None)
        if raw_servers and isinstance(raw_servers, list) and len(raw_servers) > 0:
            self._servers: list[dict[str, Any]] = [
                {"host": s["host"], "port": int(s.get("port", 8188))}
                for s in raw_servers
                if isinstance(s, dict) and "host" in s
            ]
            logger.info(
                "ComfyUI load balancing enabled: %d server(s) configured",
                len(self._servers),
            )
        else:
            self._servers = [{"host": self.host, "port": self.port}]
        
        # Output directory - supports {session_id} template for session isolation
        self._output_dir_template = str(getattr(server_config, 'output_dir', None) or data_path("comfyui", "outputs"))
        # Base output dir (without session_id substitution) for cleanup and fallback
        self._output_dir_base = Path(self._output_dir_template.replace("{session_id}", "").rstrip("/\\"))
        self._output_dir_base.mkdir(parents=True, exist_ok=True)
        # Legacy: self.output_dir for backward compatibility (uses base path)
        self.output_dir = self._output_dir_base
        self.cleanup_age_hours = int(getattr(server_config, 'cleanup_age_hours', 48))

        # upload_image security allowlist — list of absolute roots that
        # _op_upload_image is allowed to read from. LLM-controlled
        # file_path values are rejected if they don't resolve inside one
        # of these roots, preventing confused-deputy reads of arbitrary
        # host files. An empty list disables upload_image entirely.
        #
        # Default scope is INTENTIONALLY narrow — the plugin's own
        # output_dir (re-upload of generated images) and its data folder. The bare project ``data/``
        # tree contains databases (plugin databases, users.db, message_debugger
        # debugger.db, comfyui jobs.db, lessons_learned), agent traces,
        # and other non-image state. Setting the default to ``data/``
        # would re-open the confused-deputy class the allowlist was
        # introduced to close. Operators who need broader access opt in
        # explicitly via the ``upload_source_dirs`` config.
        raw_allowlist = getattr(server_config, 'upload_source_dirs', None)
        if raw_allowlist is None:
            raw_allowlist = [
                str(self._output_dir_base),
                str(data_path("comfyui")),
            ]
        # Normalise a string config to a single-entry list so a misset
        # YAML value (e.g. upload_source_dirs: "data/img") doesn't get
        # iterated character-by-character into a silently-empty list.
        if isinstance(raw_allowlist, (str, Path)):
            raw_allowlist = [raw_allowlist]
        self._upload_source_dirs: list[Path] = []
        # the roots as configured too: a file named through a link to a root is judged against these before the file
        # system is asked (see _lexically_inside)
        self._upload_source_roots_as_named: list[Path] = []
        for p in raw_allowlist:
            try:
                self._upload_source_dirs.append(Path(p).resolve())
                self._upload_source_roots_as_named.append(Path(os.path.abspath(p)))
            except (TypeError, OSError) as e:
                logger.warning(
                    "Skipping invalid comfyui.upload_source_dirs entry %r: %s", p, e,
                )

        # Permitted file extensions for upload_image (case-insensitive).
        # Defense-in-depth against exfil of non-image bytes (DB files,
        # JSON traces, .env, etc.) even if they sit inside an allowed
        # root. Override via server_config.upload_image_extensions.
        raw_exts = getattr(server_config, 'upload_image_extensions', None)
        if raw_exts is None:
            raw_exts = [".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp"]
        if isinstance(raw_exts, str):
            raw_exts = [raw_exts]
        self._upload_image_extensions: set[str] = {
            e.lower() if e.startswith(".") else f".{e.lower()}"
            for e in raw_exts
            if isinstance(e, str)
        }
        
        # Parse workflow configurations
        self.workflows: dict[str, dict[str, Any]] = {}
        self.workflow_files_dir = Path(getattr(server_config, 'workflow_files_dir', "config/comfyui_workflows"))
        
        for wf_config in getattr(server_config, 'workflows', []):
            wf_id = wf_config.get("id") if isinstance(wf_config, dict) else None
            if wf_id:
                self.workflows[wf_id] = wf_config
        
        # Initialize client (primary server — used for monitoring, fallback, upload_image)
        self.client = ComfyUIClient(
            host=self._servers[0]["host"],
            port=self._servers[0]["port"],
            output_dir=self.output_dir,
            timeout=float(self.timeout)
        )
        
        # Initialize job tracker
        db_path = self.output_dir.parent / "jobs.db"
        self.job_tracker = ComfyUIJobTracker(db_path)
        # the jobs of a deleted user's sessions go with the account (agent_system/services/user_data.py)
        register_user_data_holder(name, self)
        
        # Flag for lazy startup sync (will run on first tool call)
        self._startup_sync_done = False
        
        # Flag for cleanup task - will be started lazily when event loop is available
        self._cleanup_task_started = False
        # Strong reference to the running cleanup task so the event loop
        # doesn't GC it mid-execution (asyncio docs warn fire-and-forget
        # tasks can disappear, producing "Task was destroyed but it is
        # pending" warnings and partial cleanups).
        self._cleanup_task: asyncio.Task[int] | None = None
        
        logger.info(
            "ComfyUI plugin initialized: %s:%s with %d workflows",
            self.host, self.port, len(self.workflows)
        )

    # =========================================================================
    # Load-balancing helpers
    # =========================================================================

    # Health cache: maps "host:port" → time.monotonic() of last offline probe.
    # Servers are skipped for _HEALTH_CACHE_TTL seconds to avoid repeated
    # connection timeouts when a server is down.
    _health_cache: dict[str, float] = {}
    _HEALTH_CACHE_TTL = 60.0

    def _build_client(self, host: str, port: int, output_dir: Path) -> "ComfyUIClient":
        """Build a ComfyUIClient for the given server."""
        return ComfyUIClient(
            host=host,
            port=port,
            output_dir=output_dir,
            timeout=float(self.timeout),
        )

    async def _pick_client(self, output_dir: Path) -> "ComfyUIClient":
        """Return a client pointing at a ComfyUI server.

        Uses the ``strategy`` config (``least_loaded`` or ``random``).
        Offline servers are cached for 60s to avoid repeated probe timeouts.
        """
        if len(self._servers) == 1:
            return self.client

        import time
        now = time.monotonic()
        strategy = self._lb_strategy

        if strategy == "random":
            import random as _rng
            healthy = [
                s for s in self._servers
                if f"{s['host']}:{s.get('port', 8188)}" not in self._health_cache
                or (now - self._health_cache[f"{s['host']}:{s.get('port', 8188)}"]) >= self._HEALTH_CACHE_TTL
            ]
            if not healthy:
                healthy = list(self._servers)
            best_srv = _rng.choice(healthy)  # noqa: S311 -- jitter, order or load spread, not a secret
            logger.debug(
                "ComfyUI load balancer (random): selected %s:%s",
                best_srv["host"], best_srv.get("port", 8188),
            )
            return self._build_client(best_srv["host"], best_srv["port"], output_dir)

        # --- least_loaded strategy ---
        async def _probe(srv: dict[str, Any]) -> tuple[int, dict[str, Any]]:
            key = f"{srv['host']}:{srv.get('port', 8188)}"
            last_fail = self._health_cache.get(key)
            if last_fail is not None and (now - last_fail) < self._HEALTH_CACHE_TTL:
                return (999999, srv)
            try:
                probe = self._build_client(srv["host"], srv["port"], output_dir)
                info = await probe.ping()
                if info.get("status") != "online":
                    self._health_cache[key] = now
                    return (999999, srv)
                self._health_cache.pop(key, None)
                depth = info.get("queue_pending", 0) + info.get("queue_running", 0)
                return (depth, srv)
            except Exception:
                self._health_cache[key] = now
                return (999999, srv)

        results = await asyncio.gather(*[_probe(s) for s in self._servers])
        best_depth, best_srv = min(results, key=lambda x: x[0])

        if best_depth == 999999:
            logger.warning(
                "ComfyUI load balancer: all servers appear offline — "
                "falling back to primary %s:%s",
                self._servers[0]["host"], self._servers[0]["port"],
            )
            best_srv = self._servers[0]

        logger.debug(
            "ComfyUI load balancer: selected %s:%s (queue depth %s)",
            best_srv["host"], best_srv.get("port", 8188),
            best_depth if best_depth < 999999 else "offline",
        )
        return self._build_client(best_srv["host"], best_srv["port"], output_dir)

    async def _client_for_job(
        self, prompt_id: str, output_dir: Path
    ) -> "ComfyUIClient":
        """Return a client for the server that originally handled *prompt_id*.

        Looks up the ``server_url`` stored in the job tracker at submit-time.
        Falls back to the primary client if no record is found.
        """
        server_url = self.job_tracker.get_server_url(prompt_id)
        if server_url:
            try:
                # server_url is stored as "http://host:port"
                from urllib.parse import urlparse
                parsed = urlparse(server_url)
                return self._build_client(
                    parsed.hostname or self.host,
                    parsed.port or self.port,
                    output_dir,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to parse server_url %r for job %s: %s",
                    server_url, prompt_id, exc,
                )
        return self.client  # fallback: primary server

    def _resolve_output_dir(self, session_id: str | None = None) -> Path:
        """Resolve output directory, substituting {session_id} if present in template.
        
        This enables session-based isolation of output files. When multiple agents
        run concurrently, each gets its own subdirectory to avoid file conflicts.
        
        Args:
            session_id: Session ID to substitute into the path template.
                       If None and template contains {session_id}, returns base path.
        
        Returns:
            Resolved Path object with {session_id} substituted if applicable.
            
        Example:
            Template: "data/audio/temp/{session_id}"
            Session ID: "abc123"
            Result: Path("data/audio/temp/abc123")
        """
        if "{session_id}" not in self._output_dir_template:
            # No template - return base path
            return self._output_dir_base

        if not session_id:
            # Template exists but no session_id provided - use base path
            logger.debug("output_dir template contains {session_id} but no session_id provided, using base path")
            return self._output_dir_base

        # SECURITY: session_id is harness-supplied by convention, but a
        # tainted value (`..`, `..\Windows`, absolute path) would let
        # template substitution escape the configured output root and
        # turn every subsequent file write into an arbitrary-write
        # primitive. Reject anything that isn't a strict identifier
        # and fall back to the base dir.
        import re
        if not re.fullmatch(r"[A-Za-z0-9_\-]{1,64}", session_id):
            logger.warning(
                "Rejecting suspicious session_id %r; falling back to base output dir",
                session_id,
            )
            return self._output_dir_base

        # Substitute session_id into template
        resolved_path = Path(self._output_dir_template.replace("{session_id}", session_id))
        resolved_path.mkdir(parents=True, exist_ok=True)
        return resolved_path

    @staticmethod
    def _lexically_inside(path: str, roots: list[Path]) -> bool:
        """Is ``path`` inside one of ``roots``, judged on the text alone? Nothing here touches the file system.

        What follows the root is judged as Windows reads it on every system: a drive or a share there
        (``C:/x.png``, ``\\\\host\\share\\x.png``) is outside, also on Linux and macOS, where the same text names a
        folder ``C:`` or a file with backslashes in its name below the root."""
        try:
            target = os.path.normcase(os.path.abspath(path))
            for root in roots:
                base = os.path.normcase(os.path.abspath(root))
                try:
                    if os.path.commonpath([target, base]) == base:
                        return not ntpath.splitdrive(os.path.relpath(target, base))[0]
                except ValueError:  # another drive, or a UNC root against a drive
                    continue
        except (ValueError, TypeError):  # an embedded NUL
            return False
        return False

    @staticmethod
    def _is_contained(path: Path, root: Path) -> bool:
        """True if *path* (resolved) is inside *root* (resolved)."""
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    def _guess_mime_type(self, filename: str, content_type: str) -> str:
        """Guess MIME type from filename extension."""
        filename_lower = filename.lower()
        
        # Image types
        if filename_lower.endswith(".jpg") or filename_lower.endswith(".jpeg"):
            return "image/jpeg"
        elif filename_lower.endswith(".png"):
            return "image/png"
        elif filename_lower.endswith(".gif"):
            return "image/gif"
        elif filename_lower.endswith(".webp"):
            return "image/webp"
        # Audio types
        elif filename_lower.endswith(".mp3"):
            return "audio/mpeg"
        elif filename_lower.endswith(".wav"):
            return "audio/wav"
        elif filename_lower.endswith(".flac"):
            return "audio/flac"
        elif filename_lower.endswith(".ogg"):
            return "audio/ogg"
        # Video types
        elif filename_lower.endswith(".mp4"):
            return "video/mp4"
        elif filename_lower.endswith(".webm"):
            return "video/webm"
        elif filename_lower.endswith(".avi"):
            return "video/x-msvideo"
        
        # Default fallbacks
        defaults = {
            "image": "image/png",
            "audio": "audio/wav",
            "video": "video/mp4",
        }
        return defaults.get(content_type, "application/octet-stream")

    def _get_content_type_from_path(self, path: Path) -> str:
        """Determine content type from file extension."""
        suffix = path.suffix.lower()
        
        image_exts = {".jpg", ".jpeg", ".png", ".gif", ".webp", ".bmp", ".tiff"}
        audio_exts = {".mp3", ".wav", ".flac", ".ogg", ".m4a", ".aac"}
        video_exts = {".mp4", ".webm", ".avi", ".mov", ".mkv"}
        text_exts = {".txt", ".md", ".json", ".yaml", ".yml", ".xml", ".csv", ".log", ".html", ".htm"}
        
        if suffix in image_exts:
            return "image"
        elif suffix in audio_exts:
            return "audio"
        elif suffix in video_exts:
            return "video"
        elif suffix in text_exts:
            return "text"
        else:
            return "other"

    def get_web_router(self) -> APIRouter:
        return ComfyUIWebEndpoints(self).get_web_router()

    def get_static_assets(self) -> Path:
        """The panel's script and stylesheet, served under /plugins/<name>/static/."""
        return Path(__file__).parent / "static"

    async def remove_user_data(self, username: str, session_ids: list[str]) -> int:
        """Delete the jobs of a deleted user's sessions (prompts and parameters; kept by session only)."""
        return await asyncio.to_thread(self.job_tracker.remove_sessions, session_ids)

    async def has_session_data(self, session_id: str, user_id: str) -> bool:
        """Whether the panel opened on ``session_id`` lists a job: one of its own or of a session below it (a
        sub-agent's). Another user's session (an admin's view) is offered: finding its owner is a scan."""
        from agent_system import app_state
        sessions = getattr(app_state.session_service, "session_manager", None)
        if sessions is None or not sessions.belongs_to(user_id, session_id):
            return True  # cannot say: offered
        return self.job_tracker.has_jobs(await sessions.subtree_ids(user_id, session_id))
