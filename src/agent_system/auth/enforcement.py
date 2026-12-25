"""What the rules of the config ask of a request: the ranking of the roles, the reading of
``auth.endpoint_security.rules`` and ``auth.anonymous_access``, and the enforcer the app's own routes ask.

EndpointSecurityMiddleware around the routes and the plugin routes' check (plugins/web_adapter.py) judge by the same
functions, so no two layers read one rule in two ways.
"""

from __future__ import annotations

import fnmatch
import logging
import re
from dataclasses import dataclass
from typing import Optional, TYPE_CHECKING, Any
from urllib.parse import quote

from fastapi import HTTPException, Request, status

if TYPE_CHECKING:
    from agent_system.config.models import AnonymousAccessConfig, AuthConfig, EndpointSecurityRule


logger = logging.getLogger(__name__)


# Role hierarchy: higher value = more permissions
ROLE_HIERARCHY = {
    "guest": 1,
    "user": 2,
    "admin": 3,
}

#: What a request is told (503) that cannot be judged because the account store cannot be read.
STORE_UNREADABLE_DETAIL = "The account store cannot be read right now; try again"


def log_field(value: Any) -> str:
    """A value a client chose, for a log line: percent-encoded.

    A decoded path (or a name) may carry a newline, which would forge the next line,
    or " | user=root", which would forge a field of this one. Normal path characters stay.
    """
    return quote(str(value), safe="/:@!$&'()*+,;=[]")


def role_rank(role: Any) -> int:
    """The role's rank in ROLE_HIERARCHY; 0 for anything that is not a known role.

    Takes a name ("Admin", " user") or a UserRole -- a str enum whose str() is
    "UserRole.ADMIN", so its value is what is ranked. Every role check ranks
    with this (the middleware, the enforcer, the agent gate, the plugin routes).
    """
    value = getattr(role, "value", role)
    if not isinstance(value, str):
        return 0
    return ROLE_HIERARCHY.get(value.strip().lower(), 0)


def meets_role(role: Any, min_role: Optional[str]) -> bool:
    """Whether ``role`` is ``min_role`` or above; no ``min_role`` asks for nothing.

    An unknown ``min_role`` is met by nobody, as in the agent gate (agent_access): it ranks 0, and a misspelt
    "admin" would let everyone in.
    """
    if not min_role:
        return True
    required = role_rank(min_role)
    return required > 0 and role_rank(role) >= required


#: The methods a rule or an allowed endpoint may name in front of its path.
_PATTERN_METHODS = ("GET", "POST", "PUT", "DELETE", "PATCH", "*")


def split_method_prefix(pattern: str) -> tuple[str, str]:
    """``(method, path_pattern)`` of an endpoint pattern such as "POST /run".

    Without a leading method this reads as ``("*", pattern)``; so does a
    leading word that is not one of _PATTERN_METHODS.
    """
    method = "*"
    path_pattern = pattern

    parts = pattern.split(" ", 1)
    if len(parts) == 2 and parts[0].upper() in _PATTERN_METHODS:
        method = parts[0].upper()
        path_pattern = parts[1]
    return method, path_pattern


def anonymous_may_reach(anonymous_access: "AnonymousAccessConfig", method: str, path: str) -> bool:
    """Whether ``anonymous_access`` lets a visitor without an account call ``method path``.

    An entry of ``allowed_endpoints`` names the method it opens ("GET /health"), or none or ``*`` for every method;
    the path is a glob.
    """
    if not anonymous_access.enabled:
        return False
    method = method.upper()
    for allowed in anonymous_access.allowed_endpoints:
        allowed_method, allowed_path = split_method_prefix(allowed.strip())
        if allowed_method != "*" and allowed_method != method:
            continue
        if fnmatch.fnmatchcase(path, allowed_path):  # as the router matches it, on every system
            return True
    return False


def anonymous_meets_role(min_role: Optional[str], default_role: Optional[str], anonymous_role: str) -> bool:
    """Whether a visitor ``anonymous_may_reach`` lets in meets the role the route asks for.

    The allowlist waives the sign-in and the role every route asks for by default
    (``default_role``: "user" for the app's routes, plugin_security.default_min_role
    for a plugin's) -- an entry would open nothing otherwise. It does not waive a
    stronger one that a rule, a plugin override or the plugin's type asks for, or
    "GET /*" would open the admin routes: such a role holds against the visitor's
    own (``anonymous_access.role``).
    """
    if not min_role:
        return True
    if 0 < role_rank(min_role) <= role_rank(default_role or "user"):
        return True
    return meets_role(anonymous_role, min_role)


def compile_endpoint_rules(
    rules: "list[EndpointSecurityRule]",
) -> list[tuple[re.Pattern, str, "EndpointSecurityRule"]]:
    """One ``(regex, method, rule)`` per rule, in config order."""
    compiled_rules: list[tuple[re.Pattern, str, "EndpointSecurityRule"]] = []

    for rule in rules:
        pattern = rule.pattern.strip()

        method, path_pattern = split_method_prefix(pattern)

        # The whole path has to match. "*" takes a "/" too, so "/x/*" covers everything below /x/.
        compiled_rules.append((re.compile(fnmatch.translate(path_pattern), re.IGNORECASE), method, rule))
    return compiled_rules


def first_matching_rule(
    compiled_rules: list[tuple[re.Pattern, str, "EndpointSecurityRule"]],
    method: str,
    path: str,
) -> Optional["EndpointSecurityRule"]:
    """The first rule, in config order, whose method and path match; None if none does.

    ``method`` is expected upper-case.
    """
    for compiled_pattern, rule_method, rule in compiled_rules:
        if rule_method != "*" and rule_method != method:
            continue

        if compiled_pattern.match(path):
            return rule
    return None


@dataclass
class EndpointPolicy:
    """What the rules ask of one request."""
    requires_auth: bool
    min_role: Optional[str]
    matched_pattern: Optional[str]  # None: no rule, the default policy


@dataclass
class AnonymousUser:
    """A visitor without a login, where ``anonymous_access`` is enabled: stands where a User would."""
    username: str = "anonymous"
    role: str = "guest"
    is_active: bool = True
    is_authenticated: bool = False
    id: Optional[int] = None
    client: str = "unknown"  # the address the request came from: what tells one anonymous caller from another
    
    @property
    def user_id(self) -> str:
        return "anonymous"


class EndpointSecurityEnforcer:
    """Judges requests by the rules of one ``AuthConfig``."""
    
    def __init__(self, auth_config: "AuthConfig"):
        self.config = auth_config
        self._compiled_patterns: list[tuple[re.Pattern, str, "EndpointSecurityRule"]] = []
        self._compile_patterns()
    
    def _compile_patterns(self) -> None:
        self._compiled_patterns = compile_endpoint_rules(self.config.endpoint_security.rules)
    
    def get_endpoint_policy(self, method: str, path: str) -> EndpointPolicy:
        """What the first matching rule asks of this method and path, or the default policy."""
        if not self.config.enabled:
            return EndpointPolicy(
                requires_auth=False,
                min_role=None,
                matched_pattern=None,
            )
        
        method = method.upper()
        
        rule = first_matching_rule(self._compiled_patterns, method, path)
        if rule is None and path.endswith("/"):
            # The router answers /login/ with a redirect to /login: whoever may open the page gets it.
            rule = first_matching_rule(self._compiled_patterns, method, path.rstrip("/") or "/")
        if rule is not None:
            requires_auth = rule.policy == "require_auth"
            return EndpointPolicy(
                requires_auth=requires_auth,
                min_role=rule.min_role if requires_auth else None,
                matched_pattern=rule.pattern,
            )
        
        default_requires_auth = self.config.endpoint_security.default_policy == "require_auth"
        return EndpointPolicy(
            requires_auth=default_requires_auth,
            min_role="user" if default_requires_auth else None,
            matched_pattern=None,
        )
    
    def is_endpoint_allowed_anonymous(self, method: str, path: str) -> bool:
        """``anonymous_may_reach`` for this config."""
        return anonymous_may_reach(self.config.anonymous_access, method, path)
    
    def validate_role(self, user: Any, min_role: Optional[str]) -> None:
        """403 unless ``user`` (a User or AnonymousUser) has the role; None asks for none."""
        if min_role is None:
            return
        
        user_role = getattr(user, 'role', 'guest')
        if not meets_role(user_role, min_role):
            logger.warning(
                f"Access denied: user role '{user_role}' < required '{min_role}'"
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required role: {min_role}",
            )
    
    def create_anonymous_user(self, request: Optional[Request] = None) -> AnonymousUser:
        """The visitor who sent ``request``, with the role ``anonymous_access.role``."""
        client = request.scope.get("client") if request is not None else None  # as the rate limiter reads it
        return AnonymousUser(role=self.config.anonymous_access.role, client=client[0] if client else "unknown")
    
    async def enforce_endpoint_security(
        self,
        request: Request,
        get_user_func,
    ) -> Optional[Any]:
        """The User who sent the request, an AnonymousUser where a visitor may, None where nobody is asked for.

        ``get_user_func``: async, takes the request; None or a 401 for nobody. Raises 401 without the login the
        endpoint asks for, 403 without its role, 503 if the account store cannot be read.
        """
        method = request.method
        # Not request.url.path: a URL is put together with the Host header, which the client writes.
        path = request.scope["path"]
        shown = log_field(path[:200])
        
        policy = self.get_endpoint_policy(method, path)
        
        logger.debug(
            f"[SECURITY] {method} {shown} - requires_auth={policy.requires_auth}, "
            f"min_role={policy.min_role}, pattern={policy.matched_pattern}"
        )
        
        # Also where no login is asked for: the run is the caller's then
        try:
            user = await get_user_func(request)
        except HTTPException as exc:
            if exc.status_code != status.HTTP_401_UNAUTHORIZED:
                raise
            user = None
        
        if not policy.requires_auth:
            if user is None and self.config.anonymous_access.enabled:
                return self.create_anonymous_user(request)
            return user
        
        if user is not None:
            self.validate_role(user, policy.min_role)
            return user
        
        if self.is_endpoint_allowed_anonymous(method, path):
            anonymous = self.create_anonymous_user(request)
            if not anonymous_meets_role(policy.min_role, "user", anonymous.role):
                logger.info(f"[SECURITY] Forbidden for anonymous access: {method} {shown} requires {policy.min_role}")
                raise HTTPException(
                    status_code=status.HTTP_403_FORBIDDEN,
                    detail=f"Insufficient permissions. Required role: {policy.min_role}",
                )
            return anonymous
        
        logger.info(f"[SECURITY] Unauthorized access attempt: {method} {shown}")
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Authentication required",
            headers={"WWW-Authenticate": "Bearer"},
        )


def has_role(user: Any, required_role: str) -> bool:
    """Whether ``user`` has at least this role; nobody (None) has none."""
    if user is None:
        return False
    
    return meets_role(getattr(user, 'role', 'guest'), required_role)
