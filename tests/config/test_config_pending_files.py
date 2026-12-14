"""layers.pending: the configuration read as a change would leave it, in this context only -- what a dry run judges
before a file another process reads changes."""
from __future__ import annotations

import threading
from pathlib import Path

from agent_system.config.layers import pending, read_layers


def _tree(tmp_path: Path) -> Path:
    (tmp_path / "config.yaml").write_text("includes:\n  - llm.yaml\n", encoding="utf-8")
    (tmp_path / "llm.yaml").write_text("llm_system:\n  default_profile: a\n", encoding="utf-8")
    return tmp_path / "config.yaml"


def test_a_pending_include_and_a_local_layer_not_there_yet_are_read_inside_the_block_only(tmp_path):
    cfg = _tree(tmp_path)
    files = {tmp_path / "llm.yaml": b"llm_system:\n  default_profile: b\n",
             tmp_path / "local.yaml": b"network:\n  port: 9999\n"}

    with pending(files):
        inside = read_layers(cfg)
    outside = read_layers(cfg)

    assert inside["llm_system"]["default_profile"] == "b" and inside["network"]["port"] == 9999
    assert outside["llm_system"]["default_profile"] == "a" and "network" not in outside
    assert not (tmp_path / "local.yaml").exists()


def test_another_thread_reads_the_files_as_they_are(tmp_path):
    cfg = _tree(tmp_path)
    seen = {}
    inside, done = threading.Event(), threading.Event()

    def other():
        inside.wait(5)
        seen["other"] = read_layers(cfg)["llm_system"]["default_profile"]
        done.set()

    worker = threading.Thread(target=other)
    worker.start()
    with pending({tmp_path / "llm.yaml": b"llm_system:\n  default_profile: b\n"}):
        inside.set()
        done.wait(5)
        seen["here"] = read_layers(cfg)["llm_system"]["default_profile"]
    worker.join(5)

    assert seen == {"other": "a", "here": "b"}
