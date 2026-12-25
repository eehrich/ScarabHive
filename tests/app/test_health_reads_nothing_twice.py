"""GET /health is asked by every open web UI tab every 30 s, and by monitors: the config is read every time but parsed
only when its text changed, and nothing is imported for the answer. A config whose top level is not a mapping answers
the defaults."""
from __future__ import annotations

import os
from types import SimpleNamespace

from agent_system.api import page_routes
from agent_system.utils import yaml_io


def _health(path):
    return page_routes.health(SimpleNamespace(config_path=path))


def _counted_parses(monkeypatch) -> list:
    parses = []
    parse = yaml_io.safe_load

    def counted(stream):
        parses.append(stream)
        return parse(stream)
    monkeypatch.setattr(yaml_io, "safe_load", counted)
    return parses


def test_an_unchanged_config_is_parsed_once(tmp_path, monkeypatch):
    parses = _counted_parses(monkeypatch)
    config = tmp_path / "config.yaml"
    config.write_text("name: probe-hive\nversion: 1.2.3\n", encoding="utf-8")
    for _ in range(3):
        answer = _health(config)
        assert (answer["status"], answer["name"], answer["version"]) == ("ok", "probe-hive", "1.2.3")
    assert len(parses) == 1


def test_an_edit_of_the_same_size_at_the_same_mtime_is_read_at_the_next_call(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("name: hive\nversion: 1.2.3\n", encoding="utf-8")
    assert _health(config)["version"] == "1.2.3"
    stat = config.stat()
    config.write_text("name: hive\nversion: 1.2.4\n", encoding="utf-8")
    os.utime(config, ns=(stat.st_atime_ns, stat.st_mtime_ns))   # a coarse clock: nothing about the file tells
    assert config.stat().st_size == stat.st_size
    assert _health(config)["version"] == "1.2.4"


def test_a_parse_that_failed_is_tried_again_on_the_unchanged_file(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("name: steady-hive\n", encoding="utf-8")
    parse, failed = yaml_io.safe_load, []

    def fails_once(stream):
        if not failed:
            failed.append(True)
            raise OSError("the file was busy")
        return parse(stream)
    monkeypatch.setattr(yaml_io, "safe_load", fails_once)
    assert _health(config)["name"] == "AgentSystem"
    assert _health(config)["name"] == "steady-hive"


def test_a_config_that_is_not_a_mapping_answers_the_defaults(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("- just\n- a list\n", encoding="utf-8")
    answer = _health(config)
    assert (answer["status"], answer["name"], answer["version"]) == ("ok", "AgentSystem", "unknown")


def test_a_broken_config_answers_the_defaults_and_is_read_again_once_fixed(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text("name: [unclosed\n", encoding="utf-8")
    assert (_health(config)["name"], _health(config)["version"]) == ("AgentSystem", "unknown")
    config.write_text("name: fixed-hive\n", encoding="utf-8")
    assert _health(config)["name"] == "fixed-hive"


def test_a_missing_config_answers_the_defaults(tmp_path):
    answer = _health(tmp_path / "gone.yaml")
    assert (answer["status"], answer["name"], answer["version"]) == ("ok", "AgentSystem", "unknown")


def test_the_answer_loads_no_library(tmp_path):
    """It named the versions of the model SDKs, and imported them for that: seconds, at the first tab's first look."""
    import subprocess
    import sys

    config = tmp_path / "config.yaml"
    config.write_text("name: x\n", encoding="utf-8")
    code = ("import sys; from types import SimpleNamespace; from agent_system.api import page_routes\n"
            "before = set(sys.modules); page_routes.health(SimpleNamespace(config_path=sys.argv[1]))\n"
            "print(sorted({m.partition('.')[0] for m in set(sys.modules) - before} & "
            "{'anthropic', 'openai', 'google', 'chromadb', 'httpx'}))")
    done = subprocess.run([sys.executable, "-c", code, str(config)], capture_output=True, text=True, timeout=300)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip().splitlines()[-1] == "[]", done.stdout


async def test_the_favicon_is_the_one_of_the_static_files(tmp_path, monkeypatch):
    """Looked for in the source tree, it was not found by an installed package."""
    monkeypatch.setattr(page_routes, "STATIC_DIR", tmp_path)
    (tmp_path / "favicon.ico").write_bytes(b"icon")
    answer = await page_routes.favicon()
    assert answer.path == tmp_path / "favicon.ico"
