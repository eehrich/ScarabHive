"""An unknown keyword on AgentConfig must be loud, not silent.

Pydantic's default is `extra='ignore'`. Under that default,
`AgentConfig(default_llm_profile="turbo")` dropped the keyword without a word
— `default_llm_profile` is a read-only property, not a field — and two plugins
built their LLM that way, running for months on a model nobody chose. The
misconfiguration was invisible precisely because nothing failed.

Measured before the switch: zero agent_config blocks in config/ or src/ carry
an unknown key, so no real deployment is refused. The 28 places that DID pass
unknown keywords were all test fixtures believing they configured something.
"""
from __future__ import annotations

import logging
import re
import sys
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).parents[2] / "src"))

from agent_system.config.models import AgentConfig
from agent_system.config.settings import load_settings


class TestUnknownKeysAreRejected:
    def test_the_historic_bug_now_fails_at_construction(self):
        with pytest.raises(ValidationError, match="default_llm_profile"):
            AgentConfig(default_llm_profile="turbo")

    def test_a_typo_fails_at_construction(self):
        with pytest.raises(ValidationError, match="llm_profil"):
            AgentConfig(llm_profil="turbo")

    def test_known_fields_still_work(self):
        """Counter-check: the rejections above must come from the unknown key,
        not from a model that rejects everything."""
        config = AgentConfig(llm_profile="turbo", max_steps=5)
        assert config.llm_profile == "turbo"
        assert config.default_llm_profile == "turbo", \
            "the property must keep deriving from llm_profile"

    def test_every_real_agent_yaml_still_loads(self):
        """The measurement that justified the switch, pinned: no shipped
        agent_config block carries an unknown key. If one ever should, this
        names the file instead of letting bootstrap explode."""
        rejected = []
        scanned = 0
        declaring: set[Path] = set()   # files whose TEXT declares an agent_config
        reached: set[Path] = set()     # files where the walk actually parsed one
        for root in ("config", "src"):
            for path in (Path(__file__).parents[2] / root).rglob("*.yaml"):
                if "docs" in path.parts:
                    continue
                try:
                    text = path.read_text(encoding="utf-8")
                except Exception:
                    continue
                if re.search(r"^\s*agent_config\s*:", text, re.M):
                    declaring.add(path)
                try:
                    data = yaml.safe_load(text)
                except Exception:
                    continue
                if isinstance(data, dict) and isinstance(data.get("tasks"), list) and isinstance(
                        data.get("agent"), str):
                    # An eval suite: its agent_config blocks are overlays, merged over an agent before they are
                    # validated (`key: null` removes an inherited one there) -- agent_eval's check_arms judges
                    # them merged, before a suite runs.
                    declaring.discard(path)
                    continue

                def walk(node):
                    nonlocal scanned
                    if isinstance(node, dict):
                        block = node.get("agent_config")
                        if isinstance(block, dict):
                            scanned += 1
                            reached.add(path)
                            try:
                                # Unknown FIELDS are this test's question. The
                                # profile keys of llm_params are not: they are
                                # judged against the agent's chains, and a file
                                # read on its own does not have them when the
                                # chain is inherited through `type:`. Judged
                                # here, a child keying its params to its
                                # parent's chain was rejected although the
                                # loader runs it correctly, and the only way to
                                # pass was a copy of the parent's chain, free to
                                # drift from it. They are judged where the chain
                                # is known: test_no_real_agent_has_a_stale_
                                # profile_key, through the real load path.
                                AgentConfig.model_validate(
                                    block, context={"drop_stale_llm_params": True})
                            except ValidationError as exc:
                                rejected.append(f"{path}: {exc}")
                        for value in node.values():
                            walk(value)
                    elif isinstance(node, list):
                        for value in node:
                            walk(value)

                walk(data)

        # The instrument checks itself against the repo instead of against a
        # number: every file that DECLARES an agent_config must also have been
        # parsed into one. A walk that stops descending, or a file that fails to
        # parse and is skipped, shows up here as a difference -- while agents
        # being added or deleted (a whole generation of agents went
        # on 04.09.2026, 207 blocks -> 124) does not age the test.
        assert declaring, "no agent_config anywhere in config/ or src/ — the scan went blind"
        assert declaring == reached, (
            "the scan did not reach every file that declares an agent_config:\n  "
            + "\n  ".join(str(p) for p in sorted(declaring ^ reached)))
        assert scanned >= len(declaring), f"{scanned} blocks from {len(declaring)} files"
        assert not rejected, "\n".join(rejected)


def load(tmp_path, data):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    return load_settings(str(path))


@pytest.mark.parametrize("entry, named", [
    ({"agent_config": {"tools": {"allowed": ["*"], "block": ["terminal/*"]}}}, "agent_config.tools.block"),
    ({"agent_config": {"hooks": {"enabeld": False}}}, "agent_config.hooks.enabeld"),
    ({"agent_config": {"timeouts": {"session_lock_timout": 1.0}}}, "agent_config.timeouts.session_lock_timout"),
    ({"agent_config": {"reasoning_loop": {"repetition_treshold": 0.9}}}, "agent_config.reasoning_loop.repetition_treshold"),
    ({"agent_config": {"skills": {"allways": ["house-style"]}}}, "agent_config.skills.allways"),
    ({"metadata": {"visibility": "ui", "min_rol": "admin"}}, "metadata.min_rol"),
])
def test_a_typo_in_a_nested_block_fails_the_start(tmp_path, entry, named):
    """Dropped without a word, ``block:`` was an agent without a blocklist and ``min_rol:`` one without a gate."""
    with pytest.raises(ValidationError, match=re.escape(f"plugins.servers.helper.{named}\n")):
        load(tmp_path, {"plugins": {"servers": {"helper": {"type": "basic_agent", **entry}}}})


def test_a_typo_in_an_external_servers_tools_fails_the_start(tmp_path):
    with pytest.raises(ValidationError, match=re.escape("external_servers.remote_servers.probe.tools.block\n")):
        load(tmp_path, {"external_servers": {"remote_servers": {"probe": {
            "url": "https://mcp.example.com", "tools": {"block": ["delete"]}}}}})


def test_a_timeout_a_release_took_out_is_named_once_and_costs_no_start(tmp_path, caplog, monkeypatch):
    monkeypatch.setattr("agent_system.config.models.retired._named", set())
    timeouts = {"status_queue_put_timeout": 5.0, "session_lock_timeout": 7.0}

    with caplog.at_level(logging.WARNING):
        servers = load(tmp_path, {"plugins": {"servers": {
            name: {"type": "basic_agent", "agent_config": {"timeouts": timeouts}} for name in ("one", "two")}}}).plugins.servers

    assert [server.agent_config.timeouts.session_lock_timeout for server in servers.values()] == [7.0, 7.0]
    assert caplog.text.count("status_queue_put_timeout") == 1, caplog.text
