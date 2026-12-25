"""The API stops cleanly on SIGINT while a client holds a connection open.

Starts the real app (`python -m agent_system.app`) as a subprocess on a free
port with its own minimal configuration and its own temporary data directory,
so it never reads or writes the checkout's real config/ or data/.

The held connection is a request whose headers never finish, not an SSE
stream: every SSE endpoint of the API runs an agent, and a test must not
start real LLM runs.
"""

import http.client
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest
import yaml

STARTUP_TIMEOUT = 60.0  # measured: ~3 s; bounded well inside pytest.ini's 120 s
SHUTDOWN_TIMEOUT = 30.0
STOPPED_MARKER = "API Server STOPPED"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def _health_status(port: int) -> int | None:
    """Status of GET /health on the port, None while nothing answers there."""
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        connection.request("GET", "/health")
        response = connection.getresponse()
        response.read()
        return response.status
    except OSError:
        return None
    finally:
        connection.close()


def _tail(path: Path, lines: int = 40) -> str:
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-lines:])


def _wait_until_serving(server: subprocess.Popen, port: int, output: Path) -> None:
    deadline = time.monotonic() + STARTUP_TIMEOUT
    while time.monotonic() < deadline:
        if server.poll() is not None:
            pytest.fail(f"the API exited with {server.returncode} before it served "
                        f"port {port}:\n{_tail(output)}")
        if _health_status(port) == 200:
            return
        time.sleep(0.5)
    pytest.fail(f"the API did not answer /health on port {port} within "
                f"{STARTUP_TIMEOUT:.0f} s:\n{_tail(output)}")


def _accepted_by(server: subprocess.Popen, client: socket.socket) -> bool:
    """Whether the child holds the other end of this client's connection."""
    client_address = client.getsockname()[:2]
    return any(connection.raddr and tuple(connection.raddr)[:2] == client_address
               for connection in psutil.Process(server.pid).net_connections(kind="tcp"))


def _write_isolated_config(workdir: Path) -> Path:
    """Minimal self-contained config so the child never loads the checkout's real config/ or plugins."""
    cfg_dir = workdir / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (workdir / "logs").mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "config.yaml"
    cfg = {
        "name": "ShutdownTest",
        "version": "1.0.0",
        "paths": {"data_dir": str(workdir / "data")},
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
        "logging": {
            "enabled": True,
            "level": "INFO",
            "file_api": str(workdir / "logs" / "api.log"),
        },
        "llm_system": {
            "models": {"gpt-4": {"provider": "openai", "model": "gpt-4"}},
            "profiles": {"normal": {"model_ref": "gpt-4"}},
            "default_profile": "normal",
        },
    }
    cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return cfg_path


def _server_env(port: int, workdir: Path, config_path: Path) -> dict[str, str]:
    env = dict(os.environ)  # the root conftest's test-session marker included
    # PYTEST_CURRENT_TEST under a cwd containing "test" turns a plugin that fails
    # to build into a crash (runtime._in_test_cwd); the child is the app, not a test.
    env.pop("PYTEST_CURRENT_TEST", None)
    data_dir = workdir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    env.update(
        PORT=str(port),
        HOST="127.0.0.1",  # honoured by agent_system.app.run()
        AGENT_CONFIG_PATH=str(config_path),
        AGENT_DATA_DIR=str(data_dir),
        AGENT_SESSION_STORAGE_PATH=str(data_dir / "sessions"),
    )
    return env


def run_shutdown_check(scratch: Path) -> None:
    port = _free_port()
    workdir = scratch / "cwd"
    workdir.mkdir()
    config_path = _write_isolated_config(workdir)
    output = scratch / "api_output.log"
    with open(output, "wb") as sink:
        server = subprocess.Popen([sys.executable, "-m", "agent_system.app"],
                                  cwd=workdir, env=_server_env(port, workdir, config_path),
                                  stdout=sink, stderr=subprocess.STDOUT)
    client = None
    try:
        _wait_until_serving(server, port, output)

        client = socket.create_connection(("127.0.0.1", port), timeout=5)
        client.sendall(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n")  # no blank line: in flight
        deadline = time.monotonic() + 5
        while not _accepted_by(server, client):
            assert time.monotonic() < deadline, \
                f"the held connection is not one the API on port {port} accepted"
            time.sleep(0.1)

        server.send_signal(signal.SIGINT)
        try:
            returncode = server.wait(timeout=SHUTDOWN_TIMEOUT)
        except subprocess.TimeoutExpired:
            returncode = None
        if returncode is None:
            pytest.fail(f"the API did not stop within {SHUTDOWN_TIMEOUT:.0f} s of SIGINT "
                        f"with a client connected:\n{_tail(output)}")

        # uvicorn shuts down, re-raises the captured SIGINT and uvicorn.run()
        # swallows the KeyboardInterrupt: a clean stop exits 0. The marker is
        # logged once the lifespan shutdown (SSE streams, batch manager, tool
        # servers) has run through; a step that failed says so and goes on.
        assert returncode == 0, f"the API ended with {returncode}:\n{_tail(output)}"
        said = output.read_text(encoding="utf-8", errors="replace")
        assert STOPPED_MARKER in said, f"the lifespan shutdown did not finish:\n{_tail(output)}"
        assert "failed; going on" not in said, f"a step of the shutdown failed:\n{_tail(output)}"
    finally:
        if client is not None:
            client.close()
        if server.poll() is None:
            server.kill()
            server.wait(timeout=10)


@pytest.mark.skipif(sys.platform.startswith("win"),
                    reason="POSIX only: SIGINT cannot be sent to a child process on Windows")
def test_the_api_stops_cleanly_on_sigint_with_a_client_connected(tmp_path):
    run_shutdown_check(tmp_path)


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as scratch:
        run_shutdown_check(Path(scratch))
    print("Server shutdown test PASSED")
