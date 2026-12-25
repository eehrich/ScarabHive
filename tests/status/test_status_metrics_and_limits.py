import httpx
import pytest
from agent_system.tools.status import StatusPhase, publish_status

pytestmark = pytest.mark.anyio


def _build_app_with_auth_disabled():
    """Build app (endpoint auth disabled by the autouse fixture in conftest.py)."""
    from agent_system.app import build_app
    return build_app()


@pytest.fixture(autouse=True)
def clean_status_env(monkeypatch):
    """Ensure status-related env vars are clean before each test."""
    # Remove any status auth env vars that might have been set
    for var in ["AGENT_STATUS_REQUIRE_AUTH", "AGENT_STATUS_TOKEN"]:
        monkeypatch.delenv(var, raising=False)
    yield


async def test_status_meta_counts_every_event():
    """Every event is numbered and delivered, a repeated one too: the bus holds nothing back."""
    app = _build_app_with_auth_disabled()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        before = (await client.get("/status/meta")).json()
        for message in ("same", "same", "other"):
            await publish_status("lim", message, phase=StatusPhase.PROGRESS)
        after = (await client.get("/status/meta")).json()
    assert after["sequence_counter"] - before["sequence_counter"] == 3
    assert after["handlers_count"] == len(after["handler_types"])


async def test_status_meta_auth(monkeypatch):
    monkeypatch.setenv("AGENT_STATUS_REQUIRE_AUTH", "1")
    monkeypatch.setenv("AGENT_STATUS_TOKEN", "secret123")
    app = _build_app_with_auth_disabled()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as client:
        r_fail = await client.get("/status/meta")
        assert r_fail.status_code == 401
        r_ok = await client.get("/status/meta", headers={"X-Status-Token": "secret123"})
        assert r_ok.status_code == 200