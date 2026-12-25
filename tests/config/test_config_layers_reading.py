"""How layers.py reads its files: an include named by an ABSOLUTE glob (outside the config directory) loads -- it
used to fail on relative_to -- and the master, an include and the local layer are all read the same way
(read_config_text: UTF-8 with or without a BOM, or UTF-16 with one)."""
from __future__ import annotations

import logging
from pathlib import Path

import pytest

from agent_system.config.settings import config_files, load_settings

SERVER = "plugins:\n  servers:\n    {name}:\n      type: basic_agent\n      description: {text}\n"


def test_an_absolute_glob_include_outside_the_config_directory_loads(tmp_path: Path):
    config_dir, elsewhere = tmp_path / "config", tmp_path / "elsewhere"
    config_dir.mkdir()
    elsewhere.mkdir()
    (elsewhere / "extra.yaml").write_text(SERVER.format(name="far", text="from afar"), encoding="utf-8")
    master = config_dir / "config.yaml"
    master.write_text(f"includes:\n  - '{(elsewhere / '*.yaml').as_posix()}'\n", encoding="utf-8")

    assert [path.resolve() for path in config_files(str(master))] == [
        master.resolve(), (elsewhere / "extra.yaml").resolve()]
    assert load_settings(str(master)).plugins.servers["far"].description == "from afar"


def test_a_relative_template_is_relative_to_the_file_that_writes_it_in_the_master_too(tmp_path: Path, monkeypatch):
    """`./prompts/x.md` in the master stayed as written and was opened from the process's start folder; in an
    include and in the local layer it was the file's own folder all along."""
    template = "      agent_config:\n        system_template: ./prompts/x.md\n"
    (tmp_path / "config/agents").mkdir(parents=True)
    master = tmp_path / "config/config.yaml"
    master.write_text("includes:\n  - agents/*.yaml\n" + SERVER.format(name="in_master", text="m") + template, encoding="utf-8")
    (tmp_path / "config/agents/extra.yaml").write_text(
        SERVER.format(name="in_include", text="i") + template, encoding="utf-8")
    monkeypatch.chdir(tmp_path)  # not the config folder: a path left relative would point here

    servers = load_settings(str(master)).plugins.servers

    assert Path(servers["in_master"].agent_config.system_template) == (tmp_path / "config/prompts/x.md").resolve()
    assert Path(servers["in_include"].agent_config.system_template) == (tmp_path / "config/agents/prompts/x.md").resolve()


def test_master_and_include_are_read_as_the_local_layer_is(tmp_path: Path):
    """A BOM in the master, UTF-16 in an include: what PowerShell 5.1 writes, read as the local layer always was."""
    master = tmp_path / "config.yaml"
    master.write_bytes(b"\xef\xbb\xbf" + "includes:\n  - extra.yaml\n".encode("utf-8"))
    (tmp_path / "extra.yaml").write_bytes(SERVER.format(name="wide", text="from utf16").encode("utf-16"))

    assert load_settings(str(master)).plugins.servers["wide"].description == "from utf16"


def _tree(folder: Path, files: dict[str, str]) -> str:
    """*files* below *folder*; returns the path of its config.yaml."""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return str(folder / "config.yaml")


MODEL = "llm_system:\n  models:\n    {0}:\n      provider: openai\n      model: {0}\n  profiles:\n    p_{0}:\n      model_ref: {0}\n"
REMOTE = "external_servers:\n  remote_servers:\n    {0}:\n      url: http://{0}.example\n"


@pytest.mark.parametrize("where", ["include", "local layer"])
@pytest.mark.parametrize("section, name, entries, found", [
    ("plugins", "servers", SERVER.replace("{name}", "{0}").replace("{text}", "x"), lambda c: c.plugins.servers),
    ("llm_system", "models", MODEL, lambda c: c.llm_system.models),
    ("llm_system", "profiles", MODEL, lambda c: c.llm_system.profiles),
    ("external_servers", "remote_servers", REMOTE, lambda c: c.external_servers.remote_servers),
])
def test_a_file_whose_entries_are_all_commented_out_deletes_none_of_the_others(tmp_path, where, section, name, entries,
                                                                              found):
    empty = f"{section}:\n  {name}:\n    # {name}: nothing here for now\n"
    files = {"config.yaml": "includes: [one.yaml, two.yaml, three.yaml]\n",
             "one.yaml": entries.format("alpha"), "two.yaml": "{}\n", "three.yaml": entries.format("gamma")}
    files["two.yaml" if where == "include" else "local.yaml"] = empty

    entries_found = sorted(found(load_settings(_tree(tmp_path, files))))

    assert [e.removeprefix("p_") for e in entries_found] == ["alpha", "gamma"]


def test_a_list_where_entries_belong_is_refused_by_name(tmp_path):
    master = _tree(tmp_path, {"config.yaml": "includes: [one.yaml, two.yaml]\n",
                              "one.yaml": SERVER.format(name="alpha", text="x"), "two.yaml": "plugins:\n  servers: []\n"})

    with pytest.raises(ValueError, match=r"two\.yaml.*plugins\.servers"):
        load_settings(master)


def test_external_servers_of_two_files_are_all_there(tmp_path):
    master = _tree(tmp_path, {"config.yaml": "includes: [one.yaml, two.yaml]\n", "one.yaml": REMOTE.format("alpha"),
                              "two.yaml": REMOTE.format("beta") + "  cache:\n    tool_list_ttl: 12.5\n"})

    external = load_settings(master).external_servers

    assert sorted(external.remote_servers) == ["alpha", "beta"] and external.cache.tool_list_ttl == 12.5


def test_a_file_named_like_the_llm_file_leaves_the_models_alone(tmp_path):
    master = _tree(tmp_path, {"config.yaml": "includes: [llm.yaml, agents/*.yaml]\n", "llm.yaml": MODEL.format("alpha"),
                              "agents/research_llm.yaml": SERVER.format(name="research", text="x")})

    config = load_settings(master)

    assert list(config.llm_system.models) == ["alpha"] and "research" in config.plugins.servers


def test_an_empty_section_in_the_master_leaves_the_includes_theirs(tmp_path):
    """Every line under `plugins:` commented out: the first include with that section failed on the null."""
    master = _tree(tmp_path, {"config.yaml": "includes: [one.yaml]\nplugins:\nllm_system:\n",
                              "one.yaml": SERVER.format(name="alpha", text="x") + MODEL.format("m")})

    config = load_settings(master)

    assert "alpha" in config.plugins.servers and "m" in config.llm_system.models


def test_models_at_the_top_level_of_an_include_are_named_as_read_by_nothing(tmp_path, caplog):
    entry = "models: {{m: {{provider: openai, model: x}}}}\n{}"
    files = {"config.yaml": "includes: [llm.yaml]\n", "llm.yaml": entry.format("profiles: {p: {model_ref: m}}\n")}

    assert load_settings(_tree(tmp_path, files)).llm_system is None

    [said] = [record.getMessage() for record in caplog.records if "llm_system" in record.getMessage()]
    assert "llm.yaml" in said and "models" in said and "profiles" in said


def test_an_empty_item_among_the_includes_is_none_and_a_number_is_refused(tmp_path):
    files = {"config.yaml": "includes:\n  - one.yaml\n  -\n", "one.yaml": SERVER.format(name="alpha", text="x")}
    assert "alpha" in load_settings(_tree(tmp_path, files)).plugins.servers

    files["config.yaml"] = "includes: one.yaml\n"  # a single name without its dash
    assert "alpha" in load_settings(_tree(tmp_path, files)).plugins.servers

    files["config.yaml"] = "includes:\n  - one.yaml\n  - 5\n"
    with pytest.raises(ValueError, match=r"config\.yaml.*5"):
        load_settings(_tree(tmp_path, files))


def test_a_project_folder_with_brackets_in_its_name_loads_its_agents(tmp_path):
    """To a glob, `[2]` is a set of characters: joined onto the folder, the pattern matched nothing, without a word."""
    master = _tree(tmp_path / "hive [2]", {"config.yaml": "includes:\n  - agents/*.yaml\n",
                                           "agents/one.yaml": SERVER.format(name="alpha", text="x")})

    assert "alpha" in load_settings(master).plugins.servers


def test_a_skipped_file_leaves_nothing_behind_and_is_a_problem_of_the_start(tmp_path, monkeypatch, caplog):
    """A file a glob matched and that does not load is left out as a whole -- half of it would be an agent without
    the settings beside it -- and the System panel names it."""
    from agent_system.runtime import Runtime

    monkeypatch.setattr("agent_system.plugins.discover_all_plugins", lambda **_: {})
    master = _tree(tmp_path, {"config.yaml": "includes:\n  - agents/*.yaml\nlogging:\n  level: INFO\n",
                              "agents/good.yaml": SERVER.format(name="good", text="x"),
                              "agents/half.yaml": SERVER.format(name="half", text="x") + "logging: 5\n",
                              "agents/typo.yaml": "plugins:\n  servers: [\n"})

    with caplog.at_level(logging.ERROR):
        config = load_settings(master)

    assert list(config.plugins.servers) == ["good"]
    problems = Runtime(config).problems
    assert [name for name in ("half.yaml", "typo.yaml") if any(name in p for p in problems)] == ["half.yaml", "typo.yaml"]
