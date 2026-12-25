import json

import yaml
from fastapi.testclient import TestClient


def test_http_append_consumed(tmp_path, monkeypatch):
    """Test HTTP append functionality against an isolated config and data directory."""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir()
    cfg_path = cfg_dir / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "name": "AppendTest",
        "version": "1.0.0",
        "auth": {"enabled": False},
        "session_archive": {"enabled": False},
        "plugins": {
            "plugin_dirs": [],
            "default_config": {
                "type": "agent",
                "enabled": True,
                "agent_config": {"llm_profile": "normal", "tools": {}},
            },
            "servers": {},
        },
        "network": {"host": "127.0.0.1", "port": 8000, "ssl_verify": True, "disable_cache": False},
        "logging": {"enabled": True, "level": "INFO"},
        "llm_system": {
            "models": {"gpt-4": {"provider": "openai", "model": "gpt-4"}},
            "profiles": {"normal": {"model_ref": "gpt-4"}},
            "default_profile": "normal",
        },
    }), encoding="utf-8")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("AGENT_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("AGENT_SESSION_STORAGE_PATH", str(tmp_path / "data" / "sessions"))

    from agent_system.app import build_app
    app = build_app(str(cfg_path))

    with TestClient(app) as client:
        task = "Integration initial task"
        with client.stream("GET", f"/events?task={task}") as resp:
            assert resp.status_code == 200
            request_id = None
            for line in resp.iter_lines():
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    payload = line[len("data:"):].strip()
                    ev = json.loads(payload)
                    if ev.get("type") == "start":
                        request_id = ev.get("request_id")
            assert request_id is not None

        # Wait briefly if the background job is still in its final session-save teardown.
        import time
        deadline = time.monotonic() + 5.0
        while True:
            append_resp = client.post(f"/events/{request_id}/append", json={"content": "Integration follow-up"})
            if append_resp.status_code != 409 or time.monotonic() >= deadline:
                break
            time.sleep(0.05)
        assert append_resp.status_code == 200, append_resp.text
