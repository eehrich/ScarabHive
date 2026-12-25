"""Per-call root confinement (``bound_only: root``), ``require_root`` and ``load_only`` in media_ops.

Exercises the real path -- Agent.run_events, tool_bindings, MCP gateway pinning, and a real
MediaOpsServer sharing BoundRoot with file_ops -- against real PNG files on disk.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from agent_system.config.models import (
    AgentConfig,
    AgentSystemConfig,
    LLMModelConfig,
    LLMProfile,
    LLMSystemConfig,
    ToolConfig,
    ToolServerConfig,
)
from agent_system.config.settings import get_tool_server_config, load_settings
from agent_system.core.request_context import current_tool_bindings
from agent_system.llm.models import ChatMessage, ImageContent, ImageSource
from agent_system.servers.agent.server import Agent
from agent_system.tools.base import ToolServerRegistry
from plugins.media_ops.server import MediaOpsServer


def _png(path: Path, color: tuple[int, int, int], side: int = 8) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (side, side), color).save(path)
    return path.read_bytes()


def _call(call_id: str, name: str, **arguments: Any) -> dict[str, Any]:
    return {"id": call_id, "type": "function",
            "function": {"name": f"media_{name}", "arguments": json.dumps(arguments)}}


class _Model:
    """One round of tool calls, then an answer; keeps offered schemas and parsed tool results."""

    model = "test/model"

    def __init__(self, *calls: dict[str, Any]):
        self._calls = list(calls)
        self.requests: list[list[Any]] = []
        self.tools: list[Any] = []

    def supports_streaming(self):
        return True

    async def chat_tools_streaming(self, messages, tools, cancellation_token=None, status_scope=None):
        self.requests.append(list(messages))
        self.tools.append(tools)
        if len(self.requests) == 1 and self._calls:
            yield {"type": "final", "assistant": {"role": "assistant", "content": None, "tool_calls": self._calls}}
            return
        yield {"type": "final", "assistant": {"role": "assistant", "content": "done"}}

    def results(self) -> dict[str, dict[str, Any]]:
        return {m.tool_call_id: json.loads(m.content) for m in self.requests[1] if m.role == "tool"}


class _AgentWithInlineImage:
    """Minimal agent context holding one inline PNG for direct save() calls."""

    def __init__(self, session_id: str, raw: bytes) -> None:
        self._session_id = session_id
        b64 = base64.b64encode(raw).decode("ascii")
        self._messages = [
            ChatMessage(role="user", content=[
                ImageContent(type="image", name="shot.png",
                             source=ImageSource(type="base64", media_type="image/png", data=b64)),
            ])
        ]

    def get_live_messages(self, session_id: str):
        return self._messages if session_id == self._session_id else None


def _tree(tmp_path: Path) -> tuple[Path, Path, Path]:
    sandbox = tmp_path / "sandbox"
    run_a, run_b = sandbox / "run_a", sandbox / "run_b"
    _png(run_a / "shot.png", (10, 120, 200))
    _png(run_a / "sub" / "nested.png", (20, 140, 220))
    _png(run_a / "data" / "inside_data.png", (30, 160, 240))
    _png(run_b / "other.png", (200, 20, 20))
    return sandbox, run_a, run_b


def _server(sandbox: Path, **settings: Any) -> MediaOpsServer:
    cfg = ToolServerConfig(type="media_ops", enabled=True, config={
        "allowed_directories": [str(sandbox)],
        **settings,
    })
    return MediaOpsServer("media", AgentSystemConfig(), cfg)


async def _run(sandbox: Path, *calls, bindings=None, server=None, session="bound-media") -> _Model:
    registry = ToolServerRegistry()
    registry.register("media", server or _server(sandbox))
    llm_system = LLMSystemConfig(
        models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
        profiles={"normal": LLMProfile(model_ref="m")},
        default_profile="normal",
    )
    agent_config = AgentConfig(max_steps=4, llm_profile="normal", tools=ToolConfig(allowed=["media/*"]))
    agent = Agent(
        "bound_media_agent",
        AgentSystemConfig(llm_system=llm_system),
        ToolServerConfig(type="agent", enabled=True, agent_config=agent_config),
        registry,
    )
    model = _Model(*calls)
    agent.llm = model
    [event async for event in agent.run_events("go", session_id=session, tool_bindings=bindings)]
    return model


@pytest.fixture
def files_root(tmp_path: Path, monkeypatch):
    from agent_system.services import session_files

    root = tmp_path / "session_files"
    monkeypatch.setattr(session_files, "default_root", lambda: root)
    return root


class TestBoundRoot:
    async def test_relative_paths_start_at_root_and_escapes_are_refused(self, tmp_path, monkeypatch, files_root):
        """Relative paths resolve from the bound root (even a folder literally named data/), while absolute paths
        outside root, .. traversal, and symlinks out of root are refused for load, save, and share."""
        sandbox, run_a, run_b = _tree(tmp_path)
        # Ensure AGENT_DATA_DIR set elsewhere does NOT hijack relative "data/..." inside a bound root.
        monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "other_data_dir"))
        server = _server(sandbox)
        bound = {"_bound": {"root": str(run_a)}}

        # --- load ---
        assert (await server.call("media_load", {"path": "shot.png", **bound}))["status"] == "success"
        assert (await server.call("media_load", {"path": "sub/nested.png", **bound}))["status"] == "success"
        assert (await server.call("media_load", {"path": "data/inside_data.png", **bound}))["status"] == "success"
        assert (await server.call("media_load", {"path": str(run_a / "shot.png"), **bound}))["status"] == "success"

        for bad in (str(run_b / "other.png"), "../run_b/other.png", "sub/../../run_b/other.png", "~/shot.png"):
            res = await server.call("media_load", {"path": bad, **bound})
            assert res["status"] == "error" and res["error_type"] == "PermissionError", (bad, res)

        # --- share ---
        shared = await server.call(
            "media_share",
            {"path": "sub/nested.png", "_session_id": "s-1", "_user_id": "alice", **bound},
        )
        assert shared["status"] == "success", shared
        for bad in (str(run_b / "other.png"), "../run_b/other.png"):
            res = await server.call(
                "media_share",
                {"path": bad, "_session_id": "s-1", "_user_id": "alice", **bound},
            )
            assert res["status"] == "error" and res["error_type"] == "PermissionError", (bad, res)

        # --- save ---
        img_bytes = (run_a / "shot.png").read_bytes()
        agent = _AgentWithInlineImage("s-1", img_bytes)
        listed = await server.call("media_list_context", {"_agent": agent, "_session_id": "s-1"})
        media_id = listed["media"][0]["id"]

        saved = await server.call(
            "media_save",
            {"id": media_id, "path": "saved/out.png", "_agent": agent, "_session_id": "s-1", **bound},
        )
        assert saved["status"] == "success", saved
        assert (run_a / "saved" / "out.png").read_bytes() == img_bytes

        for bad in (str(run_b / "escape.png"), "../run_b/escape.png"):
            res = await server.call(
                "media_save",
                {"id": media_id, "path": bad, "_agent": agent, "_session_id": "s-1", **bound},
            )
            assert res["status"] == "error" and res["error_type"] == "PermissionError", (bad, res)
        assert not (run_b / "escape.png").exists()

    async def test_symlink_out_of_bound_root_is_refused(self, tmp_path, files_root):
        sandbox, run_a, run_b = _tree(tmp_path)
        link = run_a / "peek.png"
        dir_link = run_a / "escape_dir"
        try:
            link.symlink_to(run_b / "other.png")
            dir_link.symlink_to(run_b, target_is_directory=True)
        except (OSError, NotImplementedError) as exc:
            pytest.skip(f"cannot create symlinks here: {exc}")

        server = _server(sandbox)
        bound = {"_bound": {"root": str(run_a)}}

        res_load = await server.call("media_load", {"path": "peek.png", **bound})
        assert res_load["status"] == "error" and res_load["error_type"] == "PermissionError", res_load

        res_share = await server.call(
            "media_share",
            {"path": "peek.png", "_session_id": "s-1", "_user_id": "alice", **bound},
        )
        assert res_share["status"] == "error" and res_share["error_type"] == "PermissionError", res_share

        agent = _AgentWithInlineImage("s-1", (run_a / "shot.png").read_bytes())
        media_id = (await server.call("media_list_context", {"_agent": agent, "_session_id": "s-1"}))["media"][0]["id"]
        res_save = await server.call(
            "media_save",
            {"id": media_id, "path": "escape_dir/written.png", "_agent": agent, "_session_id": "s-1", **bound},
        )
        assert res_save["status"] == "error" and res_save["error_type"] == "PermissionError", res_save
        assert not (run_b / "written.png").exists()

    async def test_model_can_neither_see_nor_override_root(self, tmp_path):
        sandbox, run_a, run_b = _tree(tmp_path)
        model = await _run(
            sandbox,
            _call("in_rel", "load", path="shot.png"),
            _call("out_override", "load", path=str(run_b / "other.png"), _bound={"root": str(run_b)}),
            bindings={"media/*": {"root": str(run_a)}},
        )
        results = model.results()
        assert results["in_rel"]["status"] == "success", results["in_rel"]
        assert results["out_override"]["status"] == "error", results["out_override"]
        schemas = json.dumps(model.tools[0])
        assert model.tools[0] and '"root"' not in schemas and "_bound" not in schemas

    async def test_invalid_or_outside_root_refuses_calls(self, tmp_path):
        sandbox, run_a, _ = _tree(tmp_path)
        outside = tmp_path / "outside"
        outside.mkdir()
        _png(outside / "x.png", (1, 2, 3))
        server = _server(sandbox)

        for bad_root, expected in (
            (str(outside), "held to the folder"),
            (str(run_a / "shot.png"), "is no folder"),
            (str(sandbox / "missing_dir"), "held to the folder"),
            ("", "empty folder name"),
            ("   ", "empty folder name"),
            (None, "empty folder name"),
        ):
            res = await server.call("media_load", {"path": "shot.png", "_bound": {"root": bad_root}})
            assert res["status"] == "error" and res["error_type"] == "PermissionError", (bad_root, res)
            assert expected in res["error"], (bad_root, res)

    async def test_relative_data_root_follows_configured_data_dir(self, tmp_path, monkeypatch):
        data_dir = tmp_path / "agentdata"
        run_a = data_dir / "runs" / "ticket_1"
        run_b = data_dir / "runs" / "ticket_2"
        _png(run_a / "ui.png", (5, 5, 5))
        _png(run_b / "ui.png", (9, 9, 9))
        monkeypatch.setenv("AGENT_DATA_DIR", str(data_dir))

        cfg = ToolServerConfig(type="media_ops", enabled=True, config={"allowed_directories": ["data/runs"]})
        server = MediaOpsServer("media", AgentSystemConfig(), cfg)

        ok = await server.call("media_load", {"path": "ui.png", "_bound": {"root": "data/runs/ticket_1"}})
        assert ok["status"] == "success" and Path(ok["path"]) == (run_a / "ui.png").resolve(), ok
        denied = await server.call("media_load", {"path": "../ticket_2/ui.png", "_bound": {"root": "data/runs/ticket_1"}})
        assert denied["status"] == "error" and denied["error_type"] == "PermissionError", denied


class TestRequireRoot:
    @pytest.mark.parametrize("bound", [
        {},
        {"_bound": None},
        {"_bound": {}},
        {"_bound": "run_a"},
        {"_bound": {"folder": "run_a"}},
    ], ids=["missing", "none", "empty", "not_dict", "other_key"])
    async def test_load_save_share_refused_without_root(self, tmp_path, files_root, bound):
        sandbox, run_a, _ = _tree(tmp_path)
        server = _server(sandbox, require_root=True)
        agent = _AgentWithInlineImage("s-1", (run_a / "shot.png").read_bytes())

        for tool, args in (
            ("media_load", {"path": str(run_a / "shot.png")}),
            ("media_share", {"path": str(run_a / "shot.png"), "_session_id": "s-1", "_user_id": "alice"}),
            ("media_save", {"id": "m123", "path": str(run_a / "out.png"), "_agent": agent, "_session_id": "s-1"}),
        ):
            res = await server.call(tool, {**args, **bound})
            assert res["status"] == "error" and res["error_type"] == "PermissionError", (tool, res)
            assert "only for a run held to a folder" in res["error"], (tool, res)
        assert not files_root.exists() and not (run_a / "out.png").exists()

    async def test_two_concurrent_runs_stay_confined_to_their_own_root(self, tmp_path):
        sandbox, run_a, run_b = _tree(tmp_path)
        server = _server(sandbox, require_root=True)
        barrier = asyncio.Barrier(2)
        orig_load = server.load

        async def synced_load(params):
            if params["path"] in ("shot.png", "other.png"):
                await asyncio.wait_for(barrier.wait(), 10)
            return await orig_load(params)

        server.load = synced_load
        a_model, b_model = await asyncio.gather(
            _run(
                sandbox,
                _call("own", "load", path="shot.png"),
                _call("foreign", "load", path=str(run_b / "other.png")),
                bindings={"media/*": {"root": str(run_a)}},
                server=server,
                session="run-a",
            ),
            _run(
                sandbox,
                _call("own", "load", path="other.png"),
                _call("foreign", "load", path=str(run_a / "shot.png")),
                bindings={"media/*": {"root": str(run_b)}},
                server=server,
                session="run-b",
            ),
        )
        for model in (a_model, b_model):
            res = model.results()
            assert res["own"]["status"] == "success" and res["foreign"]["status"] == "error", res

    @pytest.mark.parametrize("written, on", [
        ("require_root: true", True),
        ("require_root: 'true'", True),
        ("require_root: ''", True),
        ("require_root: ${MEDIA_OPS_TEST_UNSET}", True),
        ("require_root: false", False),
        ("", False),
        ("require_root:", False),
    ], ids=["true", "text", "empty", "unset_var", "false", "omitted", "null"])
    async def test_require_root_from_yaml_config(self, tmp_path, monkeypatch, caplog, written, on):
        monkeypatch.delenv("MEDIA_OPS_TEST_UNSET", raising=False)
        sandbox, run_a, _ = _tree(tmp_path)
        (tmp_path / "config.yaml").write_text(
            "plugins:\n  servers:\n    media:\n      type: media_ops\n      enabled: true\n"
            f"      allowed_directories: ['{sandbox.as_posix()}']\n      {written}\n",
            encoding="utf-8",
        )
        config = load_settings(str(tmp_path / "config.yaml"))
        with caplog.at_level(logging.INFO, logger="plugins.media_ops.server"):
            server = MediaOpsServer("media", config, get_tool_server_config("media", config))
        assert server.require_root is on
        assert len([r for r in caplog.records if "only calls of a run held to a folder" in r.getMessage()]) == on
        res = await server.call("media_load", {"path": str(run_a / "shot.png")})
        assert (res["status"] == "error") is on, res

    def test_invalid_require_root_raises(self, tmp_path):
        with pytest.raises(ValueError, match="require_root"):
            _server(tmp_path, require_root="sometimes")

    async def test_mcp_gateway_pins_root_without_exposing_it(self, tmp_path):
        """End-to-end through the real MCP gateway: root is pinned by the grant, absent from tools/list,
        and confines media_load to the run folder."""
        from plugins.mcp_gateway import grants
        from plugins.mcp_gateway.gateway import Gateway

        sandbox, run_a, run_b = _tree(tmp_path)
        server = _server(sandbox, require_root=True, load_only=True)
        registry = ToolServerRegistry()
        registry.register("media", server)
        llm_system = LLMSystemConfig(
            models={"m": LLMModelConfig(provider="openai", model="m", api_key="fake")},
            profiles={"normal": LLMProfile(model_ref="m")},
            default_profile="normal",
        )
        agent_config = AgentConfig(max_steps=2, llm_profile="normal", tools=ToolConfig(allowed=["media/*"]))
        runner = Agent(
            "gw_runner",
            AgentSystemConfig(llm_system=llm_system),
            ToolServerConfig(type="agent", enabled=True, agent_config=agent_config),
            registry,
        )
        gw = Gateway("mcp_gateway", "gw_runner", 10000)
        grants.serve("mcp_gateway", True, "http://127.0.0.1:0/mcp")
        token = None
        try:
            token = grants.issue(
                "admin",
                ["media_*"],
                request_id="req-media-1",
                pinned={"media_*": {"root": str(run_a)}},
                session_id="s1",
                runner=runner,
            )
            grant = grants.lookup("mcp_gateway", token)
            listed = await gw.list_tools(grant)
            assert [t.name for t in listed.tools] == ["media_load"]
            assert "root" not in listed.tools[0].input_schema.get("properties", {})

            ok = await gw.call_tool(grant, "media_load", {"path": "shot.png"})
            assert not ok.is_error and "shot.png" in ok.content[0].text and len(ok.content) == 2, ok

            bad = await gw.call_tool(grant, "media_load", {"path": "../run_b/other.png"})
            assert bad.is_error and json.loads(bad.content[0].text)["status"] == "error" and len(bad.content) == 1, bad
        finally:
            if token is not None:
                grants.revoke(token)
            grants.serve("mcp_gateway", False)


class TestLoadOnlyAndHooks:
    async def test_load_only_offers_only_load_and_refuses_other_tools(self, tmp_path, files_root):
        sandbox, run_a, _ = _tree(tmp_path)
        server = _server(sandbox, load_only=True, require_root=True)
        assert [t["function"]["name"] for t in server.get_tools()] == ["media_load"]
        assert server.sandbox.read_only is True

        bound = {"_bound": {"root": str(run_a)}}
        assert (await server.call("media_load", {"path": "shot.png", **bound}))["status"] == "success"

        for blocked in ("media_list_context", "media_share", "media_save"):
            with pytest.raises(ValueError, match="not found"):
                await server.call(blocked, {**bound})

        # Direct Python method calls are also refused.
        assert (await server.save({}))["error_type"] == "PermissionError"
        assert (await server.share({"path": str(run_a / "shot.png")}))["error_type"] == "PermissionError"
        assert (await server.list_context({}))["error_type"] == "PermissionError"

    @pytest.mark.parametrize("written, on", [
        ("load_only: true", True),
        ("load_only: ''", True),
        ("load_only: ${MEDIA_OPS_TEST_UNSET}", True),
        ("load_only: false", False),
        ("load_only:", False),
        ("", False),
    ], ids=["true", "empty", "unset_var", "false", "null", "omitted"])
    def test_load_only_from_yaml_config(self, tmp_path, monkeypatch, written, on):
        monkeypatch.delenv("MEDIA_OPS_TEST_UNSET", raising=False)
        sandbox, _, _ = _tree(tmp_path)
        (tmp_path / "config.yaml").write_text(
            "plugins:\n  servers:\n    media:\n      type: media_ops\n      enabled: true\n"
            f"      allowed_directories: ['{sandbox.as_posix()}']\n      {written}\n",
            encoding="utf-8",
        )
        config = load_settings(str(tmp_path / "config.yaml"))
        server = MediaOpsServer("media", config, get_tool_server_config("media", config))
        offered = {t["function"]["name"] for t in server.get_tools()}
        assert (offered == {"media_load"}) is on, offered
        assert server.sandbox.read_only is on

    @pytest.mark.parametrize("written, on", [(True, True), ("", True), ("false", False), (False, False), (None, False)])
    def test_an_empty_read_only_does_not_offer_save(self, tmp_path, written, on):
        server = _server(tmp_path, read_only=written)
        assert ("media_save" not in {t["function"]["name"] for t in server.get_tools()}) is on
        assert server.sandbox.read_only is on

    def test_invalid_load_only_raises(self, tmp_path):
        with pytest.raises(ValueError, match="load_only"):
            _server(tmp_path, load_only="maybe")

    def test_sandbox_of_the_run_for_checkpoints_and_no_held_root_collision(self, tmp_path):
        sandbox, run_a, _ = _tree(tmp_path)
        server = _server(sandbox, require_root=True)
        # MediaOpsServer must not expose held_root() so project_instructions never mistakes a media folder for AGENTS.md root.
        assert not hasattr(server, "held_root")

        with pytest.raises(ValueError, match="held to no folder"):
            server.sandbox_of_the_run("save")

        token = current_tool_bindings.set({"media/*": {"root": str(run_a)}})
        try:
            sb = server.sandbox_of_the_run("save")
            assert sb.roots == (run_a.resolve(),)
            assert sb.resolve("sub/out.png", write=True) == (run_a / "sub" / "out.png").resolve()
        finally:
            current_tool_bindings.reset(token)
