"""
Tests for plugin web adapter and registry
"""

import pytest
from pathlib import Path
from typing import Dict, Any, Optional
from fastapi import APIRouter, FastAPI
from fastapi.testclient import TestClient

from agent_system.plugins.web_adapter import (
    PluginWebInterface,
    PluginWebRegistry,
)


class MockWebPlugin(PluginWebInterface):
    """Mock plugin with web capabilities for testing"""
    
    def __init__(self, name: str, has_router: bool = True, has_static: bool = True):
        self.name = name
        self.has_router = has_router
        self.has_static = has_static

    def get_web_router(self) -> Optional[APIRouter]:
        if not self.has_router:
            return None
            
        router = APIRouter(prefix=f"/plugins/{self.name}")
        
        @router.get("/status")
        def plugin_status():
            return {"status": "ok", "plugin": self.name}
            
        return router
    
    def get_static_assets(self) -> Optional[Path]:
        if not self.has_static:
            return None
        # Return a mock path that exists (use current directory for testing)
        return Path.cwd()
    
    def get_security_config(self) -> Dict[str, Any]:
        return {"accept_api_keys": False}


class TestPluginWebInterface:
    """Test the PluginWebInterface base class"""
    
    def test_base_interface_defaults(self):
        """Test that base interface provides reasonable defaults"""
        
        class EmptyPlugin(PluginWebInterface):
            pass
        
        plugin = EmptyPlugin()
        
        assert plugin.get_web_router() is None
        assert plugin.get_static_assets() is None

        assert plugin.get_security_config() == {}


class TestPluginWebRegistry:
    """Test the PluginWebRegistry class"""
    
    @pytest.fixture
    def registry(self):
        """Create a clean registry for each test"""
        return PluginWebRegistry()
    
    @pytest.fixture
    def mock_plugin(self):
        """Create a mock plugin for testing"""
        return MockWebPlugin("test_plugin")
    
    def test_registry_initialization(self, registry):
        """Test registry initializes correctly"""
        assert len(registry.web_plugins) == 0
        assert len(registry.active_routers) == 0
        assert len(registry.static_mounts) == 0
        assert len(registry.security_configs) == 0
    
    def test_register_web_plugin(self, registry, mock_plugin):
        """Test registering a plugin with web capabilities"""
        registry.register_web_plugin("test", mock_plugin)
        
        assert "test" in registry.web_plugins
        assert "test" in registry.active_routers
        assert "test" in registry.static_mounts
        assert "test" in registry.security_configs
        
        assert registry.web_plugins["test"] == mock_plugin
    
    def test_register_plugin_no_router(self, registry):
        """Test registering a plugin without router"""
        plugin = MockWebPlugin("test", has_router=False)
        registry.register_web_plugin("test", plugin)
        
        assert "test" in registry.web_plugins
        assert "test" not in registry.active_routers
    
    def test_register_plugin_no_static(self, registry):
        """Test registering a plugin without static assets"""
        plugin = MockWebPlugin("test", has_static=False)
        registry.register_web_plugin("test", plugin)
        
        assert "test" in registry.web_plugins
        assert "test" not in registry.static_mounts
    
    def test_unregister_web_plugin(self, registry, mock_plugin):
        """Test unregistering a plugin"""
        registry.register_web_plugin("test", mock_plugin)
        assert "test" in registry.web_plugins
        
        registry.unregister_web_plugin("test")
        
        assert "test" not in registry.web_plugins
        assert "test" not in registry.active_routers
        assert "test" not in registry.static_mounts
        assert "test" not in registry.security_configs
    
    def test_get_security_config(self, registry, mock_plugin):
        """Test getting security config for a plugin"""
        registry.register_web_plugin("test", mock_plugin)
        
        assert registry.get_security_config("test") == mock_plugin.get_security_config()
        
        # Test non-existent plugin
        empty_config = registry.get_security_config("nonexistent")
        assert empty_config == {}
    
    def test_apply_to_app(self, registry):
        """Test applying web capabilities to FastAPI app"""
        app = FastAPI()
        
        # Register a plugin
        plugin = MockWebPlugin("test")
        registry.register_web_plugin("test", plugin)
        
        # Apply to app
        registry.apply_to_app(app)
        
        # Test that endpoints were added
        client = TestClient(app)
        
        # Test plugin endpoint
        response = client.get("/plugins/test/status")
        assert response.status_code == 200
        assert response.json() == {"status": "ok", "plugin": "test"}
        


def test_plugin_route_security_takes_only_access_tokens_of_the_account_they_were_issued_for(tmp_path, monkeypatch):
    from agent_system.auth import database, security
    from agent_system.auth.models import UserCreate, UserRole
    from agent_system.config.models import AuthConfig, PluginOverride

    users = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", users)
    monkeypatch.setattr(security, "SECRET_KEY", "test-only-secret-not-the-config-one")
    for name, role in [("root", UserRole.ADMIN), ("bob", UserRole.USER), ("gone", UserRole.ADMIN)]:
        users.create_user(UserCreate(username=name, email=f"{name}@example.com", password="correct-horse", role=role))
    auth = AuthConfig(enabled=True)
    auth.endpoint_security.audit_enabled = False
    auth.plugin_security.endpoint_rules = []
    auth.plugin_security.plugin_overrides = {"probe": PluginOverride(policy="require_auth", min_role="admin")}
    registry = PluginWebRegistry()
    registry.register_web_plugin("probe", MockWebPlugin("probe", has_static=False))
    app = FastAPI()
    registry.apply_to_app(app, auth)
    web = TestClient(app)

    def token(name, kind="access"):
        claims = {"sub": name, "user_id": users.get_user_by_username(name).id, "role": "admin"}
        return {"Authorization": "Bearer " + security.create_access_token(claims, token_type=kind)}

    gone = token("gone")
    users.delete_user(users.get_user_by_username("gone").id)
    users.create_user(UserCreate(username="gone", email="gone2@example.com", password="correct-horse", role=UserRole.ADMIN))
    answers = {
        "access token": web.get("/plugins/probe/status", headers=token("root")).status_code,
        "no token": web.get("/plugins/probe/status").status_code,
        "refresh token": web.get("/plugins/probe/status", headers=token("root", "refresh")).status_code,
        "user role": web.get("/plugins/probe/status", headers=token("bob")).status_code,
        "deleted account's token": web.get("/plugins/probe/status", headers=gone).status_code,
    }
    assert answers == {"access token": 200, "no token": 401, "refresh token": 401, "user role": 403,
                       "deleted account's token": 401}


class KeyTakingPlugin(MockWebPlugin):
    def get_security_config(self) -> Dict[str, Any]:
        return {"accept_api_keys": True}


@pytest.mark.parametrize("header", ["bearer", "x-api-key"])
def test_an_api_key_opens_only_plugins_that_accept_api_keys(tmp_path, monkeypatch, header):
    """openai_api takes the user's API key (OpenAI clients send it as the Bearer value); every other plugin
    route stays tokens-only, as it always was."""
    from agent_system.auth import database
    from agent_system.auth.models import UserCreate, UserRole
    from agent_system.config.models import AuthConfig

    users = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", users)
    alice = users.create_user(UserCreate(username="alice", email="alice@example.com", password="correct-horse",
                                         role=UserRole.USER))
    key = users.generate_user_api_key(alice.id)
    auth = AuthConfig(enabled=True)
    auth.endpoint_security.audit_enabled = False
    auth.plugin_security.endpoint_rules = []
    registry = PluginWebRegistry()
    registry.register_web_plugin("keyed", KeyTakingPlugin("keyed", has_static=False))
    registry.register_web_plugin("plain", MockWebPlugin("plain", has_static=False))
    app = FastAPI()
    registry.apply_to_app(app, auth)
    web = TestClient(app)
    sent = {"Authorization": f"Bearer {key}"} if header == "bearer" else {"X-API-Key": key}

    assert web.get("/plugins/keyed/status", headers=sent).status_code == 200
    assert web.get("/plugins/plain/status", headers=sent).status_code == 401
    assert web.get("/plugins/keyed/status", headers={"Authorization": "Bearer not-a-key"}).status_code == 401


class TestPluginWebIntegration:
    """Test integration with existing systems"""
    
    def test_global_registry_instance(self):
        """Test that global registry instance exists"""
        # The global instance should be available
        from agent_system.plugins.web_adapter import plugin_web_registry
        assert plugin_web_registry is not None
        assert isinstance(plugin_web_registry, PluginWebRegistry)

class WritablePlugin(MockWebPlugin):
    """A plugin route that answers GET and POST on one path."""

    def get_web_router(self) -> Optional[APIRouter]:
        router = APIRouter(prefix=f"/plugins/{self.name}")

        @router.get("/data")
        def read_data():
            return {"read": True}

        @router.post("/data")
        def write_data():
            return {"written": True}

        return router


def test_an_anonymous_endpoint_is_open_for_the_method_it_names_only(tmp_path, monkeypatch):
    """anonymous_access.allowed_endpoints names a method: "GET /plugins/probe/data" lets an anonymous
    visitor read, not write. The plugin layer read only the path of an entry, so behind an
    endpoint_security rule that leaves plugin routes to it, the same entry let an anonymous POST through."""
    from agent_system.auth import database
    from agent_system.config.models import AnonymousAccessConfig, AuthConfig

    monkeypatch.setattr(database, "_db", database.UserDatabase(tmp_path / "users.db"))
    auth = AuthConfig(enabled=True, anonymous_access=AnonymousAccessConfig(
        enabled=True, allowed_endpoints=["GET /plugins/probe/data"]))
    auth.endpoint_security.audit_enabled = False
    auth.plugin_security.endpoint_rules = []
    registry = PluginWebRegistry()
    registry.register_web_plugin("probe", WritablePlugin("probe", has_static=False))
    app = FastAPI()
    registry.apply_to_app(app, auth)
    web = TestClient(app)

    assert web.get("/plugins/probe/data").status_code == 200
    assert web.post("/plugins/probe/data").status_code == 401


class AdminOnlyPlugin(MockWebPlugin):
    """A plugin type that declares its role, as log_viewer and ssh_control do."""

    def get_security_config(self) -> Dict[str, Any]:
        return {"min_role": "admin"}


def test_an_anonymous_visitor_does_not_open_an_admin_only_plugin_type(tmp_path, monkeypatch):
    """With anonymous access on and an entry "GET /plugins/*", the plugin layer handed a guest the
    route before it looked at the role: admin-only plugin types (log_viewer, ssh_control) opened to
    anyone. The allowlist waives the sign-in and the default role; a role the plugin type, a rule or
    an override asks for above that still holds (403, audited)."""
    from agent_system.auth import database
    from agent_system.config.models import AnonymousAccessConfig, AuthConfig

    monkeypatch.setattr(database, "_db", database.UserDatabase(tmp_path / "users.db"))
    auth = AuthConfig(enabled=True, anonymous_access=AnonymousAccessConfig(
        enabled=True, allowed_endpoints=["GET /plugins/*"]))
    auth.endpoint_security.audit_enabled = False
    auth.plugin_security.endpoint_rules = []
    registry = PluginWebRegistry()
    registry.register_web_plugin("logs", AdminOnlyPlugin("logs", has_static=False))
    registry.register_web_plugin("public", MockWebPlugin("public", has_static=False))
    app = FastAPI()
    registry.apply_to_app(app, auth)
    web = TestClient(app)

    assert web.get("/plugins/public/status").status_code == 200
    assert web.get("/plugins/logs/status").status_code == 403


def _guarded(tmp_path, monkeypatch, plugins: dict[str, Any], **plugin_security: Any):
    """An app with sign-in on that serves ``plugins``, and the headers of its user "bob" and its admin "root"."""
    from agent_system.auth import database, security
    from agent_system.auth.models import UserCreate, UserRole
    from agent_system.config.models import AuthConfig

    users = database.UserDatabase(tmp_path / "users.db")
    monkeypatch.setattr(database, "_db", users)
    monkeypatch.setattr(security, "SECRET_KEY", "test-only-secret-not-the-config-one")
    auth = AuthConfig(enabled=True, plugin_security={"endpoint_rules": [], **plugin_security})
    auth.endpoint_security.audit_enabled = False
    registry = PluginWebRegistry()
    for name, plugin in plugins.items():
        registry.register_web_plugin(name, plugin)
    app = FastAPI()
    app.state.registry = registry
    registry.apply_to_app(app, auth)
    headers = {}
    for name, role in (("bob", UserRole.USER), ("root", UserRole.ADMIN)):
        user = users.create_user(UserCreate(username=name, email=f"{name}@example.com", password="correct-horse", role=role))
        claims = {"sub": name, "user_id": user.id, "role": role.value}
        headers[name] = {"Authorization": "Bearer " + security.create_access_token(claims, token_type="access")}
    return TestClient(app), headers


def test_a_plugin_s_role_guards_its_routes_wherever_they_are(tmp_path, monkeypatch):
    """The name in the URL is the router's choice: a prefix of its own, or another plugin's name."""
    class Elsewhere(AdminOnlyPlugin):
        def get_web_router(self) -> APIRouter:
            router = APIRouter()
            for path in ("/reports/data", "/plugins/open/data", "/api/plugins/data"):
                router.add_api_route(path, lambda: {"secret": True})
            return router

    web, headers = _guarded(tmp_path, monkeypatch, {
        "reports": Elsewhere("reports", has_static=False), "open": MockWebPlugin("open", has_static=False)})

    for path in ("/reports/data", "/plugins/open/data", "/api/plugins/data"):
        assert web.get(path, headers=headers["root"]).status_code == 200, path
        assert web.get(path, headers=headers["bob"]).status_code == 403, path
    assert web.get("/plugins/open/status", headers=headers["bob"]).status_code == 200


def test_an_override_holds_for_the_plugin_it_names_wherever_its_routes_are(tmp_path, monkeypatch):
    class Elsewhere(MockWebPlugin):
        def get_web_router(self) -> APIRouter:
            router = APIRouter()
            router.add_api_route("/reports/data", lambda: {"secret": True})
            return router

    web, headers = _guarded(tmp_path, monkeypatch, {"probe": Elsewhere("probe", has_static=False)},
                            plugin_overrides={"probe": {"policy": "require_auth", "min_role": "admin"}})

    assert web.get("/reports/data", headers=headers["root"]).status_code == 200
    assert web.get("/reports/data", headers=headers["bob"]).status_code == 403


def test_a_plugin_whose_security_config_fails_is_not_served(tmp_path, monkeypatch, caplog):
    class Broken(MockWebPlugin):
        def get_security_config(self) -> Dict[str, Any]:
            raise RuntimeError("no settings yet")

    web, headers = _guarded(tmp_path, monkeypatch, {"broken": Broken("broken"), "whole": MockWebPlugin("whole")})

    assert web.get("/plugins/whole/status", headers=headers["bob"]).status_code == 200
    assert web.get("/plugins/broken/status", headers=headers["root"]).status_code == 404
    assert any("broken" in r.getMessage() and r.levelname == "ERROR" for r in caplog.records)


@pytest.mark.parametrize("says", [RuntimeError("no settings any more"), {}, {"min_role": "user", "accept_api_keys": True}])
def test_routes_in_the_app_keep_the_role_they_were_mounted_with(tmp_path, monkeypatch, says):
    """A plugin registered again leaves its first routes where they are, and with them what they asked for."""
    plugin = AdminOnlyPlugin("logs", has_static=False)
    web, headers = _guarded(tmp_path, monkeypatch, {"logs": plugin})
    assert web.get("/plugins/logs/status", headers=headers["bob"]).status_code == 403

    def now() -> Dict[str, Any]:
        if isinstance(says, Exception):
            raise says
        return says

    plugin.get_security_config = now
    registry = web.app.state.registry
    registry.register_web_plugin("logs", plugin)

    assert web.get("/plugins/logs/status", headers=headers["bob"]).status_code == 403
    assert web.get("/plugins/logs/status", headers=headers["root"]).status_code == 200
    from agent_system.auth.database import get_db
    key = get_db().generate_user_api_key(get_db().get_user_by_username("root").id)
    assert web.get("/plugins/logs/status", headers={"X-API-Key": key}).status_code == 401
    shown = web.get("/api/plugins/security/status", headers=headers["root"]).json()["plugins"]
    assert shown["logs"]["security_policy"]["min_role"] == "admin"


def test_a_rule_reads_a_path_as_the_router_does_on_every_system(tmp_path, monkeypatch):
    """On Windows ``fnmatch`` ignores case: a rule for one plugin then held for another."""
    web, headers = _guarded(
        tmp_path, monkeypatch, {name: MockWebPlugin(name, has_static=False) for name in ("logs", "Logs")},
        endpoint_rules=[{"pattern": "/plugins/logs/*", "policy": "require_auth", "min_role": "admin"}])

    assert web.get("/plugins/logs/status", headers=headers["bob"]).status_code == 403
    assert web.get("/plugins/Logs/status", headers=headers["bob"]).status_code == 200
