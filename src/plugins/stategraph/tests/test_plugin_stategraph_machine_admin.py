"""Keeping machines in order: a machine the author made can be deleted again, and every machine has a folder.

A saved machine lived forever: nothing removed it but a hand in the file system. And the list grew flat --
examples, a plugin's machines and the author's own side by side. Delete takes the version the author saw
(no blind delete) and only what belongs to the machine alone; the folder is the machine's ``group`` or where
it comes from.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from plugins.stategraph.model.loader import SnapshotSources, load_tree
from plugins.stategraph.store import MachineStore, VersionConflict, machine_dirs, version_of

MACHINE = "stategraph: 1\nid: {id}\ninitial: a\nstates:\n  a:\n    type: final\n"


def store_with(tmp_path: Path) -> tuple[MachineStore, Path, Path]:
    own, shipped = tmp_path / "data", tmp_path / "shipped"
    own.mkdir()
    shipped.mkdir()
    return MachineStore([str(own), str(shipped)], [str(own)], base=tmp_path), own, shipped


def test_delete_removes_the_machine_its_layout_and_the_module_it_is_given(tmp_path):
    store, own, _ = store_with(tmp_path)
    (own / "m.yaml").write_text(MACHINE.format(id="m"), encoding="utf-8")
    (own / "m.layout.json").write_text("{}", encoding="utf-8")
    (own / "m.py").write_text("def f():\n    return 1\n", encoding="utf-8")
    (own / "other.yaml").write_text(MACHINE.format(id="other"), encoding="utf-8")

    removed = store.delete("m", expected_version=version_of(MACHINE.format(id="m")), companion=own / "m.py")

    assert sorted(Path(p).name for p in removed) == ["m.layout.json", "m.py", "m.yaml"]
    assert sorted(p.name for p in own.iterdir()) == ["other.yaml"]
    assert store.find("m") is None


def test_delete_takes_only_the_version_the_author_saw(tmp_path):
    store, own, _ = store_with(tmp_path)
    (own / "m.yaml").write_text(MACHINE.format(id="m"), encoding="utf-8")

    with pytest.raises(VersionConflict):
        store.delete("m", expected_version="an older version")

    assert (own / "m.yaml").is_file()


def test_delete_refuses_a_machine_outside_the_writable_roots_and_removes_nothing(tmp_path):
    store, own, shipped = store_with(tmp_path)
    (shipped / "ex.yaml").write_text(MACHINE.format(id="ex"), encoding="utf-8")
    (own / "m.yaml").write_text(MACHINE.format(id="m"), encoding="utf-8")
    (shipped / "shared.py").write_text("x = 1\n", encoding="utf-8")

    with pytest.raises(PermissionError):
        store.delete("ex", expected_version=version_of(MACHINE.format(id="ex")))
    with pytest.raises(PermissionError):  # a module outside the writable root: checked before anything goes
        store.delete("m", expected_version=version_of(MACHINE.format(id="m")), companion=shipped / "shared.py")

    assert (shipped / "ex.yaml").is_file() and (own / "m.yaml").is_file() and (shipped / "shared.py").is_file()


def service_over(tmp_path: Path, *files: tuple[str, str], writable: tuple[str, ...] = ("own",)):
    """The plugin's service over an own root (writable) and a plugin's machines/ folder (shipped, read-only unless
    ``writable`` names it too)."""
    import types

    from plugins.stategraph.engine.journal import RunStore
    from plugins.stategraph.engine.runner import RunManager
    from plugins.stategraph.service import StateGraphService

    own, shipped = tmp_path / "data", tmp_path / "some_plugin" / "machines"
    own.mkdir()
    shipped.mkdir(parents=True)
    for where, name, text in files:
        (own if where == "own" else shipped).joinpath(name).write_text(text, encoding="utf-8")
    runs = RunStore(tmp_path / "runs.db")
    server = types.SimpleNamespace(name="stategraph", system_config=None, runner_agent="r", inject_params={},
                                   machines=MachineStore([str(own), str(shipped)],
                                                         [str({"own": own, "shipped": shipped}[w]) for w in writable],
                                                         base=tmp_path),
                                   run_store=runs, run_manager=RunManager(runs), agents_of=lambda machine_id: [],
                                   runner_for=lambda machine_id: ("r", None))
    return StateGraphService(server), own, shipped


def with_python(machine_id: str, module: str) -> str:
    return MACHINE.format(id=machine_id).replace("initial: a\n", f"python: {module}\ninitial: a\n")


def test_the_list_names_each_machines_folder(tmp_path):
    service, _, _ = service_over(tmp_path, ("own", "mine.yaml", MACHINE.format(id="mine")),
                                 ("own", "grouped.yaml", MACHINE.format(id="grouped") + "group: Team/v2\n"),
                                 ("shipped", "example.yaml", MACHINE.format(id="example")))

    groups = {m["id"]: m["group"] for m in service.list_machines()}

    assert groups == {"mine": "My machines", "grouped": "Team/v2", "example": "some_plugin"}


def test_the_list_reads_each_files_head_and_loads_no_machine(tmp_path):
    """Loading a machine with its imports and validating it costs a few dozen machines seconds: the panel's list
    must not wait for that, and needs only what the heads say."""
    head = 'title: "The review"\ndescription: Reads it twice\ngroup: Team/v2\n'
    service, _, _ = service_over(tmp_path, ("own", "review.yaml", MACHINE.format(id="review") + head),
                                 ("own", "broken.yaml", "stategraph: 1\nid: [unclosed\n"),
                                 ("own", "odd.yaml", MACHINE.format(id="odd") + "title: [not, text]\n"))

    def no_load(*args, **kwargs):
        raise AssertionError("the list loaded a machine")

    service.store.load = no_load

    listed = {m["id"]: (m["title"], m["description"], m["group"]) for m in service.list_machines()}

    assert listed == {"review": ("The review", "Reads it twice", "Team/v2"), "broken": ("", "", "My machines"),
                      "odd": ("", "", "My machines")}
    assert not any("valid" in m for m in service.list_machines()), "the cheap list claims a check it did not make"


@pytest.mark.parametrize("head", [
    "title: Yes\ndescription: On\ngroup: off\n",  # YAML 1.1 bools, 1.2 text
    "title: 0o17\ndescription: 1_000\ngroup: 12:30\n",  # 1.1 and 1.2 disagree on what is an int
    "title: true\ndescription: null\ngroup: !!str 3\n",
    "title: 1e3\ndescription: .5\ngroup: ~\n",
    "%YAML 1.1\n---\ntitle: Yes\ndescription: '7'\ngroup: n\n",
])
def test_the_lists_head_reads_its_scalars_as_the_loader_does(tmp_path, head):
    """The head was read by PyYAML's YAML 1.1 rules, the machine by ruamel's 1.2: ``title: Yes`` listed no title
    while the machine opened showed one."""
    service, _, _ = service_over(tmp_path, ("own", "m.yaml", head + MACHINE.format(id="m")))

    listed = service.list_machines()[0]
    loaded = service.store.load("m").root_file.doc  # what ruamel, the loader, read

    assert loaded is not None
    for key in ("title", "description", "group"):
        assert ((key in listed and listed[key] == loaded[key]) if isinstance(loaded.get(key), str)
                else listed[key] in ("", "My machines")), (key, listed[key], loaded.get(key))


def test_a_head_of_yaml_1_1_bools_is_text(tmp_path):
    service, _, _ = service_over(tmp_path, ("own", "m.yaml", "title: Yes\ndescription: On\ngroup: off\n"
                                            + MACHINE.format(id="m")))

    listed = service.list_machines()[0]

    assert (listed["title"], listed["description"], listed["group"]) == ("Yes", "On", "off")


def test_a_head_libyaml_refuses_is_read_by_the_pure_parser(tmp_path, monkeypatch):
    """libyaml refuses some inputs the pure parser reads: such a file still lists its title."""
    import yaml

    from plugins.stategraph import machine_head

    real = machine_head._head_loader

    class Refusing(yaml.SafeLoader):
        def get_single_node(self):
            raise yaml.YAMLError("libyaml said no")

    def head_loader(version, *, fast):
        return Refusing if fast else real(version, fast=False)

    monkeypatch.setattr(machine_head, "_head_loader", head_loader)
    service, _, _ = service_over(tmp_path, ("own", "m.yaml", MACHINE.format(id="m") + "title: Kept\ngroup: G\n"))

    listed = service.list_machines()[0]

    assert (listed["title"], listed["group"]) == ("Kept", "G")


def test_the_checks_count_each_machines_problems_and_a_broken_one_hides_no_other(tmp_path):
    importing = MACHINE.format(id="importing").replace("initial: a\n", "imports:\n  gone: missing\ninitial: a\n")
    service, _, _ = service_over(tmp_path, ("own", "fine.yaml", MACHINE.format(id="fine")),
                                 ("own", "importing.yaml", importing),
                                 ("own", "unreadable.yaml", MACHINE.format(id="unreadable")))
    load = service.store.load

    def load_or_fail(machine_id, **kwargs):
        if machine_id == "unreadable":
            raise OSError("the disk said no")
        return load(machine_id, **kwargs)

    service.store.load = load_or_fail

    checks = service.machine_checks()
    listed = {m["id"]: m for m in service.list_machines(checked=True)}

    assert checks["fine"] == {"valid": True, "errors": 0, "warnings": 0}
    assert checks["importing"]["valid"] is False and checks["importing"]["errors"] >= 1
    assert checks["unreadable"] == {"valid": False, "errors": 1, "warnings": 0, "error": "OSError: the disk said no"}
    assert {machine_id: {key: entry[key] for key in checks[machine_id]} for machine_id, entry in listed.items()} \
        == checks, "the tool's checked list says what the checks say"


def test_a_shipped_folder_made_writable_keeps_its_plugins_folder(tmp_path):
    service, _, _ = service_over(tmp_path, ("own", "mine.yaml", MACHINE.format(id="mine")),
                                 ("shipped", "example.yaml", MACHINE.format(id="example")),
                                 writable=("own", "shipped"))

    listed = {m["id"]: (m["group"], m["writable"]) for m in service.list_machines()}

    assert listed == {"mine": ("My machines", True), "example": ("some_plugin", True)}


async def test_the_catalogs_examples_are_the_shipped_machines_writable_or_not(tmp_path):
    from agent_system.config.models import AgentSystemConfig

    from plugins.stategraph.server import StateGraphServer
    from plugins.stategraph.tests.stategraph_testkit import tool_config

    own, shipped = tmp_path / "machines", tmp_path / "some_plugin" / "machines"
    shipped.mkdir(parents=True)
    server = StateGraphServer("stategraph", AgentSystemConfig.model_validate({}),
                              tool_config(tmp_path, machine_dirs=[str(own), str(shipped)],
                                          writable_machine_dirs=[str(own), str(shipped)]))
    (own / "mine.yaml").write_text(MACHINE.format(id="mine"), encoding="utf-8")
    (shipped / "example.yaml").write_text(MACHINE.format(id="example"), encoding="utf-8")
    try:
        examples = server._catalog()["examples"]
    finally:
        await server.stop_plugin()

    assert examples == ["example"]


def test_delete_through_the_service_removes_a_module_only_this_machine_uses(tmp_path):
    service, own, _ = service_over(
        tmp_path, ("own", "solo.yaml", with_python("solo", "solo.py")), ("own", "solo.py", "x = 1\n"),
        ("own", "a.yaml", with_python("a", "shared.py")), ("own", "b.yaml", with_python("b", "shared.py")),
        ("own", "shared.py", "y = 2\n"))
    version = lambda machine_id: service.get_machine(machine_id)["versions"][f"{machine_id}.yaml"]  # noqa: E731

    solo = service.delete_machine("solo", version("solo"))
    shared = service.delete_machine("a", version("a"))

    assert solo == {"deleted": "solo", "files": ["solo.yaml", "solo.py"], "kept_module": None}
    assert shared == {"deleted": "a", "files": ["a.yaml"], "kept_module": "shared.py"}
    assert sorted(p.name for p in own.iterdir()) == ["b.yaml", "shared.py"]


def test_delete_through_the_service_refuses_an_imported_a_shipped_and_a_changed_machine(tmp_path):
    from plugins.stategraph.service import ServiceError

    importer = MACHINE.format(id="host").replace("initial: a\n", "imports: {part: ./part.yaml}\ninitial: a\n")
    service, own, shipped = service_over(tmp_path, ("own", "part.yaml", MACHINE.format(id="part")),
                                         ("own", "host.yaml", importer),
                                         ("shipped", "example.yaml", MACHINE.format(id="example")))

    refused = {}
    for machine_id, seen in (("part", version_of(MACHINE.format(id="part"))),
                             ("example", version_of(MACHINE.format(id="example"))), ("host", "stale")):
        with pytest.raises(ServiceError) as caught:
            service.delete_machine(machine_id, seen)
        refused[machine_id] = (caught.value.status, caught.value.message)

    assert refused["part"][0] == 409 and "imported by host" in refused["part"][1]
    assert refused["example"][0] == 403 and refused["host"][0] == 409
    assert sorted(p.name for p in own.iterdir()) == ["host.yaml", "part.yaml"] and (shipped / "example.yaml").exists()


def test_a_new_module_whose_name_a_file_has_already_is_named_not_called_a_change(tmp_path):
    """The panel's module button writes <id>.py as new; an earlier module left there is not "the file changed"."""
    from plugins.stategraph.service import ServiceError

    service, own, _ = service_over(tmp_path, ("own", "m.yaml", MACHINE.format(id="m")), ("own", "m.py", "old = 1\n"))
    versions = service.get_machine("m")["versions"]

    with pytest.raises(ServiceError) as caught:
        service.save_machine("m", {"m.yaml": with_python("m", "m.py"), "m.py": "new = 2\n"}, versions)
    saved = service.save_machine("m", {"m.yaml": with_python("m", "m.py")}, versions)  # the panel's "use it"

    assert caught.value.status == 409 and caught.value.message.startswith("m.py exists already"), caught.value.message
    assert (own / "m.py").read_text(encoding="utf-8") == "old = 1\n"
    assert set(saved["versions"]) == {"m.yaml"} and "m.py" in service.get_machine("m")["files"]


@pytest.mark.parametrize("group, folder", [("Team / v2", "Team/v2"), ("/a//b/", "a/b"), ("", "")])
def test_a_machines_group_is_its_folder_path(group, folder):
    text = MACHINE.format(id="m") + f"group: {group!r}\n"
    tree = load_tree("/m/m.yaml", SnapshotSources({"/m/m.yaml": text}))

    assert not tree.problems, tree.problems
    assert tree.root_file.spec.group == folder


@pytest.mark.parametrize("written", ["./own", ["", "./own"]], ids=["bare", "with a blank entry"])
def test_the_machine_folders_open_no_more_than_the_folder_meant(tmp_path, written):
    """Read letter by letter ``./own`` holds ``.``, and a blank entry (an unset ${VAR}) reads as one: the whole
    project would be a writable machine root."""
    from plugins.stategraph.tests.stategraph_testkit import tool_config

    (tmp_path / "own").mkdir()
    (tmp_path / "src").mkdir()
    store = MachineStore(*machine_dirs(tool_config(tmp_path, machine_dirs=written, writable_machine_dirs=written)),
                         base=tmp_path)
    assert store.is_writable(tmp_path / "own" / "m.yaml") and store.inside_roots(tmp_path / "own" / "m.yaml")
    assert not store.is_writable(tmp_path / "src" / "m.yaml") and not store.inside_roots(tmp_path / "src" / "m.py")
    assert store.base_dir("new") == tmp_path / "own"
