"""The web side of plugins: what one may serve (``PluginWebInterface``), the registry that mounts it in the app, and who
may call it (``PluginEndpointSecurityEnforcer``, the ``auth.plugin_security`` of the config)."""

from __future__ import annotations

import fnmatch
import logging
from typing import Any, Awaitable, Callable, Dict, Optional, TYPE_CHECKING
from pathlib import Path
from abc import ABC

from fastapi import APIRouter, FastAPI, Request, Depends, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette import status

from agent_system.ui.resources import revalidated

if TYPE_CHECKING:
    from agent_system.config.models import AuthConfig

logger = logging.getLogger(__name__)


class PluginWebInterface(ABC):
    """Base interface for plugins with web capabilities"""
    
    def get_web_router(self) -> Optional[APIRouter]:
        """The plugin's routes; None when it has none."""
        return None
    
    def get_static_assets(self) -> Optional[Path]:
        """The folder served at ``/plugins/{name}/static/`` (JS, CSS, images); None when there is none.

        The plugin's own check does not cover it: its files go to whoever the app lets in, never put data there.
        """
        return None
    
    def get_security_config(self) -> Dict[str, Any]:
        """What the plugin asks of whoever calls its routes, whatever the config says (``auth.plugin_security``):

        - ``min_role``: the least role ("admin"); a rule in the config may ask for more, not for less.
        - ``accept_api_keys``: also take a user's API key (``Authorization: Bearer`` or ``X-API-Key``).

        A plugin whose method raises is not served.
        """
        return {}


class PluginEndpointSecurityEnforcer:
    """What the config asks of whoever calls a plugin's route: a rule for its path, else the plugin's override, else the
    default. Refused calls go to logs/security.log."""
    
    def __init__(self, auth_config: Optional["AuthConfig"] = None):
        self.auth_config = auth_config
        logger.info("PluginEndpointSecurityEnforcer initialized")
    
    def update_config(self, auth_config: "AuthConfig") -> None:
        """Update the auth configuration."""
        self.auth_config = auth_config
        logger.debug("PluginEndpointSecurityEnforcer config updated")
    
    def get_plugin_policy(self, plugin_name: str, path: str, method: str = "GET") -> Dict[str, Any]:
        """``requires_auth``, ``min_role`` and a ``description`` for a request to *path*, e.g. "/plugins/todo/panel"."""
        if not self.auth_config or not self.auth_config.enabled:
            return {
                "requires_auth": False,
                "min_role": None,
                "description": "Auth disabled"
            }
        
        plugin_security = self.auth_config.plugin_security
        
        # 1. Check endpoint-specific rules first (highest priority)
        for rule in plugin_security.endpoint_rules:
            pattern = rule.pattern
            if self._match_pattern(pattern, path, method):
                return {
                    "requires_auth": rule.policy == "require_auth",
                    "min_role": rule.min_role,
                    "description": rule.description or f"Matched rule: {pattern}"
                }
        
        # 2. Check plugin-specific overrides
        if override := plugin_security.plugin_overrides.get(plugin_name):
            return {
                "requires_auth": (override.policy or plugin_security.default_policy) == "require_auth",
                "min_role": override.min_role or plugin_security.default_min_role,
                "description": f"Plugin override for {plugin_name}"
            }
        
        # 3. Use global default
        return {
            "requires_auth": plugin_security.default_policy == "require_auth",
            "min_role": plugin_security.default_min_role,
            "description": "Default plugin security policy"
        }
    
    def _match_pattern(self, pattern: str, path: str, method: str) -> bool:
        """Whether a rule's pattern is about this request: a path ("/plugins/todo/panel") or a glob
        ("/plugins/*/admin/*"), either with a method in front ("POST /plugins/todo/*")."""
        pattern = pattern.strip()
        method = method.upper()
        
        # Imported here like every auth name in this module: the auth package
        # imports its database and security modules on first import.
        from agent_system.auth.enforcement import split_method_prefix
        pattern_method, pattern_path = split_method_prefix(pattern)
        
        if pattern_method != "*" and pattern_method != method:
            return False
        
        return fnmatch.fnmatchcase(path, pattern_path)  # as the router matches it, on every system
    
    def audit_denied(
        self,
        plugin_name: str,
        path: str,
        method: str,
        user_id: Optional[str],
        reason: str
    ) -> None:
        """Log a refused request to logs/security.log with the *reason*; ``user_id`` None: nobody signed in.

        Allowed requests are left to the app-wide audit, which logs every request.
        """
        if not self.auth_config or not self.auth_config.endpoint_security.audit_enabled:
            return
        
        from agent_system.auth.middleware import log_field, security_audit_logger

        security_audit_logger().warning(
            f"DENIED | {log_field(method)} {log_field(path)} | plugin={log_field(plugin_name)} "
            f"| user={log_field(user_id or 'anonymous')} | {reason}"  # the reason is this module's own text
        )


_plugin_security_enforcer: Optional[PluginEndpointSecurityEnforcer] = None


def get_plugin_security_enforcer() -> PluginEndpointSecurityEnforcer:
    """The process's enforcer."""
    global _plugin_security_enforcer
    if _plugin_security_enforcer is None:
        _plugin_security_enforcer = PluginEndpointSecurityEnforcer()
    return _plugin_security_enforcer


def init_plugin_security(auth_config: "AuthConfig") -> PluginEndpointSecurityEnforcer:
    """The process's enforcer, with this config from now on."""
    global _plugin_security_enforcer
    if _plugin_security_enforcer is None:
        _plugin_security_enforcer = PluginEndpointSecurityEnforcer(auth_config)
    else:
        _plugin_security_enforcer.update_config(auth_config)
    return _plugin_security_enforcer


class PluginWebRegistry:
    """Registry for plugin web capabilities"""
    
    def __init__(self):
        self.web_plugins: Dict[str, PluginWebInterface] = {}
        self.active_routers: Dict[str, APIRouter] = {}
        self.static_mounts: Dict[str, Path] = {}
        self.security_configs: Dict[str, Dict[str, Any]] = {}
        #: What each plugin whose routes are in an app asked for when they were mounted: they stay there and keep that
        #: guard, whatever becomes of the plugin.
        self.mounted_with: Dict[str, Dict[str, Any]] = {}
        logger.info("PluginWebRegistry initialized")
    
    def register_web_plugin(self, name: str, plugin) -> None:
        """Take in what *plugin* serves: a PluginWebInterface, or any object with some of its methods."""
        logger.info(f"Registering web capabilities for plugin: {name}")
        
        try:
            security_config = plugin.get_security_config() if hasattr(plugin, 'get_security_config') else {}
        except Exception:
            logger.exception("Plugin %s is not served: its get_security_config() failed, "
                             "and with it the role its routes ask for", name)
            self.unregister_web_plugin(name)
            return
        self.web_plugins[name] = plugin
        self.security_configs[name] = security_config or {}
        
        try:
            if hasattr(plugin, 'get_web_router'):
                router = plugin.get_web_router()
                if router:
                    self.active_routers[name] = router
                    logger.debug(f"Registered web router for plugin {name}")
        except Exception as e:
            logger.warning(f"Failed to get router for plugin {name}: {e}")
        
        try:
            if hasattr(plugin, 'get_static_assets'):
                static_path = plugin.get_static_assets()
                if static_path and static_path.exists():
                    self.static_mounts[name] = static_path
                    logger.debug(f"Registered static assets for plugin {name}: {static_path}")
        except Exception as e:
            logger.warning(f"Failed to get static assets for plugin {name}: {e}")
    
    def unregister_web_plugin(self, name: str) -> None:
        """Forget a plugin; routes already in an app stay there."""
        logger.info(f"Unregistering web capabilities for plugin: {name}")
        
        self.web_plugins.pop(name, None)
        self.active_routers.pop(name, None)
        self.static_mounts.pop(name, None)
        self.security_configs.pop(name, None)
    
    def get_security_config(self, plugin_name: str) -> Dict[str, Any]:
        """What the plugin's ``get_security_config()`` said; {} for one that is not registered."""
        return self.security_configs.get(plugin_name, {})
    
    def effective_policy(self, enforcer: PluginEndpointSecurityEnforcer, plugin_name: str, path: str,
                         method: str = "GET") -> Dict[str, Any]:
        """The enforcer's policy, raised to the role the plugin itself declares (``min_role``,
        :meth:`_declared`). The rules in the config match request paths, that is instance names: a second
        instance of an admin-only plugin would fall to the default role. A rule may ask for more, never for less."""
        from agent_system.auth.enforcement import meets_role

        policy = enforcer.get_plugin_policy(plugin_name, path, method)
        declared = self._declared(plugin_name).get("min_role")
        if not declared or not (enforcer.auth_config and enforcer.auth_config.enabled):
            return policy
        current = policy.get("min_role")
        if policy.get("requires_auth") and current and meets_role(current, declared):
            return policy
        return {"requires_auth": True, "min_role": declared,
                "description": f"{policy.get('description')}; the plugin type requires {declared}"}

    def _declared(self, plugin_name: str) -> Dict[str, Any]:
        """What the plugin asks of whoever calls its routes: said when they were mounted, else as it stands now."""
        return self.mounted_with.get(plugin_name, self.get_security_config(plugin_name))

    def _guard_for(self, plugin_name: str, security_enforcer: PluginEndpointSecurityEnforcer,
                   auth_config: "AuthConfig") -> Callable[[Request], Awaitable[Any]]:
        """The dependency on every route of one plugin: its role, its overrides and whether it takes API keys are the
        plugin's own, wherever its router puts the routes. The rules in the config match the path."""
        async def plugin_security_dependency(request: Request):
            path = request.url.path
            method = request.method
            
            # Get security policy
            policy = self.effective_policy(security_enforcer, plugin_name, path, method)
            
            if not policy["requires_auth"]:
                return None
            
            # Bearer header or access_token cookie, resolved by the core auth
            # dependency (access tokens only, bound to the account's id).
            # An API key only for a plugin that declares ``accept_api_keys`` in
            # its security config (openai_api: OpenAI clients send the key as the
            # Bearer value); every other plugin route stays tokens-only.
            user = None
            user_id = None
            try:
                from agent_system.auth.database import get_db
                from agent_system.auth.dependencies import bearer_scheme, get_optional_user
                from agent_system.auth.security import bearer_api_key

                credentials = await bearer_scheme(request)
                takes_keys = bool(self._declared(plugin_name).get("accept_api_keys"))
                if not takes_keys and credentials is not None and bearer_api_key(credentials.credentials):
                    found = None
                else:
                    found = await get_optional_user(request, credentials,
                                                    request.headers.get("X-API-Key") if takes_keys else None,
                                                    get_db())
                if found and found.is_active:
                    user = found
                    user_id = user.username
            except Exception as e:
                logger.warning(f"Plugin security auth check failed: {e}")
            
            # Check if user is authenticated
            min_role = policy.get("min_role")
            if user is None:
                # Check if anonymous access is allowed for this endpoint
                from agent_system.auth.enforcement import AnonymousUser, anonymous_may_reach, anonymous_meets_role
                anonymous_access = auth_config.anonymous_access
                if anonymous_may_reach(anonymous_access, method, path):
                    # Not before the role: the allowlist waives the sign-in and the default role,
                    # not one the plugin type, a rule or an override asks for above it.
                    if anonymous_meets_role(min_role, auth_config.plugin_security.default_min_role,
                                            anonymous_access.role):
                        return AnonymousUser(role=anonymous_access.role)
                    security_enforcer.audit_denied(
                        plugin_name, path, method, None,
                        f"Insufficient role for anonymous access: required {min_role}"
                    )
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"Insufficient permissions. Required role: {min_role}",
                    )
                
                security_enforcer.audit_denied(
                    plugin_name, path, method, None,
                    "Authentication required but no user found"
                )
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Authentication required for this plugin endpoint",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            
            # Check role if required
            if min_role:
                from agent_system.auth.enforcement import has_role
                if not has_role(user, min_role):
                    security_enforcer.audit_denied(
                        plugin_name, path, method, user_id,
                        f"Insufficient role: required {min_role}"
                    )
                    raise HTTPException(
                        status_code=status.HTTP_403_FORBIDDEN,
                        detail=f"Insufficient permissions. Required role: {min_role}",
                    )

            return user

        return plugin_security_dependency

    def apply_to_app(self, app: FastAPI, auth_config: Optional["AuthConfig"] = None) -> None:
        """Mount what the registered plugins serve; with sign-in on (``auth_config.enabled``) behind their guards."""
        logger.info("Applying plugin web capabilities to FastAPI app")

        security_enforcer = None
        if auth_config:
            security_enforcer = init_plugin_security(auth_config)
            logger.info("Plugin endpoint security enforcer initialized")
        
        for name, router in self.active_routers.items():
            try:
                # The check goes on the include, not on each route: it then covers a router the
                # plugin nested into its own as well (newer fastapi keeps one of those as a single
                # entry in router.routes, which has no dependencies of its own), and mounting the
                # same router twice does not stack it.
                if auth_config and auth_config.enabled:
                    app.include_router(router, tags=[f"plugin-{name}"],
                                       dependencies=[Depends(self._guard_for(name, security_enforcer, auth_config))])
                    logger.info(f"Mounted secured web router for plugin {name}")
                else:
                    app.include_router(router, tags=[f"plugin-{name}"])
                    logger.info(f"Mounted web router for plugin {name} (no auth)")
            except Exception as e:
                logger.error(f"Failed to mount router for plugin {name}: {e}")
                continue
            self.mounted_with[name] = dict(self.get_security_config(name))
            # Every process builds its plugins and asks them for their router; only the app's
            # serves it. A plugin that tells others its route is reachable (the MCP gateway's
            # grants) learns here that it is.
            mounted = getattr(self.web_plugins.get(name), "router_mounted", None)
            if callable(mounted):
                try:
                    mounted()
                except Exception:
                    logger.exception("Plugin %s failed on router_mounted", name)
        
        # A mount has no dependencies: only the app-wide rules (a signed-in user) hold for these files
        for name, path in self.static_mounts.items():
            try:
                mount_path = f"/plugins/{name}/static"
                files = StaticFiles(directory=str(path))
                # the cache rule /static has (build_app), so a panel script never outlives the kit it was written for
                revalidate = getattr(app.state, "revalidate_static", False)
                app.mount(mount_path, revalidated(files) if revalidate else files, name=f"plugin-{name}-static")
                logger.info(f"Mounted static assets for plugin {name} at {mount_path}")
            except Exception as e:
                logger.error(f"Failed to mount static files for plugin {name}: {e}")
        
        # Plugin security status: administrators only (without authentication there is one user, the owner)
        from agent_system.auth.dependencies import require_admin

        status_guard = [Depends(require_admin)] if auth_config and auth_config.enabled else []

        @app.get("/api/plugins/security/status", dependencies=status_guard)
        async def get_plugin_security_status():
            """Get current plugin security configuration status."""
            enforcer = get_plugin_security_enforcer()
            
            plugin_status = {}
            for name in self.mounted_with:
                policy = self.effective_policy(enforcer, name, f"/plugins/{name}/", "GET")
                plugin_status[name] = {
                    "has_router": True,
                    "has_static": name in self.static_mounts,
                    "security_policy": policy,
                    "plugin_security_config": self._declared(name),
                }
            
            return {
                "auth_enabled": auth_config.enabled if auth_config else False,
                "plugin_security_enabled": (
                    auth_config.enabled and 
                    auth_config.plugin_security.default_policy == "require_auth"
                ) if auth_config else False,
                "default_policy": auth_config.plugin_security.default_policy if auth_config else "allow_anonymous",
                "default_min_role": auth_config.plugin_security.default_min_role if auth_config else None,
                "audit_enabled": auth_config.endpoint_security.audit_enabled if auth_config else False,
                "plugins": plugin_status,
            }
        
        logger.info(f"Applied web capabilities for {len(self.web_plugins)} plugins")


#: The process's registry.
plugin_web_registry = PluginWebRegistry()