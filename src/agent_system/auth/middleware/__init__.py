"""The request guards around the routes, one module each; this package re-exports them.

Pure ASGI, not BaseHTTPMiddleware: that one costs every request more, and wraps streamed answers.

    endpoint_security.py  EndpointSecurityMiddleware (the endpoint_security rules)
    audit.py              SecurityAuditMiddleware, logs/security.log, the audit panel's log
    rate_limit.py         RateLimitMiddleware
    session_renewal.py    SessionRenewalMiddleware (a browser login in use gets a fresh cookie)
    headers.py            SecurityHeadersMiddleware
    setup.py              install_request_guards: all of them on an app, in their order
"""

from agent_system.auth.enforcement import (  # noqa: F401 -- re-exported
    ROLE_HIERARCHY,
    anonymous_may_reach,
    anonymous_meets_role,
    compile_endpoint_rules,
    first_matching_rule,
    log_field,
)
from agent_system.auth.middleware.audit import (
    AUDIT_CATEGORIES,
    AUDIT_LOG_PATH,
    AUDIT_LOGGER_NAME,
    AUDIT_STATUS_CLASSES,
    SecurityAuditMiddleware,
    security_audit_log,
    security_audit_logger,
)
from agent_system.auth.middleware.endpoint_security import IDENTITY_SCOPE_KEY, EndpointSecurityMiddleware
from agent_system.auth.middleware.headers import SecurityHeadersMiddleware
from agent_system.auth.middleware.rate_limit import RateLimitMiddleware
from agent_system.utils.logging import KeyInPathFilter, loggable_path  # noqa: F401 -- re-exported
from agent_system.auth.middleware.setup import configure_cors, configure_security_middleware

__all__ = [
    "AUDIT_CATEGORIES",
    "AUDIT_LOG_PATH",
    "AUDIT_LOGGER_NAME",
    "AUDIT_STATUS_CLASSES",
    "IDENTITY_SCOPE_KEY",
    "ROLE_HIERARCHY",
    "EndpointSecurityMiddleware",
    "RateLimitMiddleware",
    "SecurityAuditMiddleware",
    "SecurityHeadersMiddleware",
    "configure_cors",
    "configure_security_middleware",
    "log_field",
    "security_audit_log",
    "security_audit_logger",
]
