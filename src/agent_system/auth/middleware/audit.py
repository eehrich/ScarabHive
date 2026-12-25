"""The security audit: every request (static files aside) to logs/security.log, the latest in memory."""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, TYPE_CHECKING

from fastapi import HTTPException, Request
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from agent_system.auth.enforcement import log_field
from agent_system.auth.middleware.endpoint_security import EndpointSecurityMiddleware
from agent_system.utils.logging import loggable_path, rotating_file_handler

if TYPE_CHECKING:
    from agent_system.config.models.auth import AuthConfig

logger = logging.getLogger(__name__)

#: What the audit log sorts a request into; static files are never kept.
AUDIT_CATEGORIES = ("plugin", "api", "agent", "auth", "admin", "tools", "debug", "health", "other")
#: Path prefix -> category; what fits none is "other". The chat starts its runs with POST /events and its commands
#: with POST /chat/command.
_CATEGORY_OF = (
    ("/plugins/", "plugin"), ("/api/", "api"), ("/run", "agent"), ("/events", "agent"), ("/chat/", "agent"),
    ("/static/", "static"), ("/favicon", "static"), ("/auth/", "auth"), ("/login", "auth"), ("/admin/", "admin"),
    ("/tools/", "tools"), ("/debug/", "debug"), ("/health", "health"),
)
AUDIT_STATUS_CLASSES = ("2xx", "3xx", "4xx", "5xx")
#: Where the Security Audit panel reads the log (api/admin_endpoints.py).
AUDIT_LOG_PATH = "/admin/security/audit"
AUDIT_LOGGER_NAME = "agent_system.security.audit"


def security_audit_logger() -> logging.Logger:
    """The writer of logs/security.log, shared by every auditor in the process.

    One handler per process: the endpoint audit and the plugin route audit both
    write here, and with a handler each every line would be there twice.
    """
    security_logger = logging.getLogger(AUDIT_LOGGER_NAME)
    if not security_logger.handlers:
        security_logger.setLevel(logging.INFO)
        security_logger.propagate = False
        handler = rotating_file_handler(Path("logs") / "security.log", logging.Formatter(
            "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))
        security_logger.addHandler(handler)
        logger.info("Security audit logger initialized: logs/security.log")
    return security_logger


class SecurityAuditMiddleware:
    """Logs every HTTP request (static files aside) and keeps the latest in memory for the Security Audit panel."""

    _instance: Optional["SecurityAuditMiddleware"] = None

    def __init__(
        self,
        app: ASGIApp,
        auth_config: "AuthConfig",
        enabled: bool = True,
        max_memory_entries: int = 1000,
    ):
        self.app = app
        self.enabled = enabled
        self._audit_log: List[Dict[str, Any]] = []
        self._max_memory_entries = max_memory_entries
        # The log names the account the request authenticates as -- a verified token
        # of an existing active account or a valid API key -- never a claim anyone can write.
        self._identity = EndpointSecurityMiddleware(app, auth_config)
        SecurityAuditMiddleware._instance = self

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self.enabled:
            await self.app(scope, receive, send)
            return

        path = scope.get("path", "")
        category = self._get_category(path)
        if category == "static":  # never kept (too noisy): not worth an account lookup either
            await self.app(scope, receive, send)
            return
        method = scope.get("method", "GET")
        client = scope.get("client")
        client_ip = client[0] if client else "unknown"
        response_status = 0
        # Before the route runs: a request that changes its own credentials (DELETE /auth/api-key)
        # is named by what it authenticated with. Reuse any lookup SessionRenewalMiddleware already did.
        identity = await self._identity.identify(scope)

        async def send_wrapper(message: Message) -> None:
            nonlocal response_status
            if message["type"] == "http.response.start":
                response_status = message.get("status", 0)
            await send(message)

        start_time = time.time()
        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            if not response_status:
                response_status = 500  # what the server error middleware outside answers
            raise
        finally:
            self._audit_access(
                path=path,
                method=method,
                user_id=identity[0] or "anonymous",
                client_ip=client_ip,
                status_code=response_status,
                duration_ms=(time.time() - start_time) * 1000,
                category=category,
                allowed=200 <= response_status < 400,
            )

    def _get_category(self, path: str) -> str:
        return next((category for prefix, category in _CATEGORY_OF if path.startswith(prefix)), "other")

    def _audit_access(
        self,
        path: str,
        method: str,
        user_id: str,
        client_ip: str,
        status_code: int,
        duration_ms: float,
        category: str,
        allowed: bool
    ) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "path": loggable_path(path),  # the Security Audit panel shows it
            "method": method,
            "user_id": user_id,
            "client_ip": client_ip,
            "status_code": status_code,
            "duration_ms": round(duration_ms, 2),
            "category": category,
            "allowed": allowed
        }

        # An open audit panel reads the log every few seconds: its answered reads
        # would push out of memory what it is there to show. The file keeps them.
        if not (allowed and method == "GET" and path == AUDIT_LOG_PATH):
            self._audit_log.append(entry)
            if len(self._audit_log) > self._max_memory_entries:
                self._audit_log = self._audit_log[-self._max_memory_entries:]

        status_str = "ALLOWED" if allowed else "DENIED"
        security_audit_logger().log(
            logging.INFO if allowed else logging.WARNING,
            f"{status_str} | {log_field(method)} {log_field(path)} | user={log_field(user_id)} | ip={log_field(client_ip)} | "
            f"status={status_code} | {duration_ms:.1f}ms | {category}"
        )

    def get_audit_log(
        self,
        category: Optional[str] = None,
        status_classes: Sequence[str] = (),
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        """The newest ``limit`` kept entries, newest first.

        Args:
            category: one of AUDIT_CATEGORIES; None for all
            status_classes: of AUDIT_STATUS_CLASSES; empty for all
        """
        return [
            entry for entry in reversed(self._audit_log)
            if (category is None or entry["category"] == category)
            and (not status_classes or self._status_class(entry["status_code"]) in status_classes)
        ][:limit]

    @staticmethod
    def _status_class(status_code: int) -> str:
        """A request left without an answer (0: the client went away) counts with the server errors, as the panel counts it."""
        return f"{status_code // 100}xx" if status_code else "5xx"

    @classmethod
    def get_instance(cls) -> Optional["SecurityAuditMiddleware"]:
        """The audit of the app this process built last; None without one."""
        return cls._instance


def security_audit_log(request: Request) -> SecurityAuditMiddleware:
    """The audit log this server keeps; 404 while it keeps none (authentication or audit off)."""
    auth = request.app.state.config.auth
    audit = SecurityAuditMiddleware.get_instance()
    if not (auth.enabled and auth.endpoint_security.audit_enabled) or audit is None:
        raise HTTPException(status_code=404, detail="The security audit log is off")
    return audit

