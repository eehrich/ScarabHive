"""The optional Windows sandbox (agent_system/utils/windows_sandbox.py): what can be judged without an account.

Nothing here sets a sandbox up: that takes an administrator and changes the machine. The calls that would are
replaced, and the state lies in a temporary ProgramData.
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import pytest

from agent_system.utils import process_sandbox as ps
from agent_system.utils import windows_sandbox as ws
from agent_system.utils import windows_sandbox_starter as starter
from agent_system.utils.process_sandbox import ProcessSandbox
from agent_system.utils.sandbox_core import SandboxUnavailable

pytestmark = pytest.mark.skipif(os.name != "nt", reason="paths and security descriptors of Windows")

PREFIX = "S-1-5-21-111-222-333"

#: These change rights on folders of their own below tmp_path; not on a machine whose owner did not say so.
changes_rights = pytest.mark.skipif(not os.environ.get("AGENTSYSTEM_TEST_ACLS"), reason="set AGENTSYSTEM_TEST_ACLS=1")


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A host with two projects set up, on paper."""
    monkeypatch.setenv("ProgramData", str(tmp_path / "ProgramData"))
    for name in ("alpha/inner", "beta", "shared", "loose", "config"):
        (tmp_path / name).mkdir(parents=True)
    monkeypatch.setattr(ws, "private_places", lambda: {str(tmp_path / "config"): False})
    ps.reset_backend_cache()
    state = ws.State(
        starter.VERSION, PREFIX, "server", "S-1-5-21-9-9-9-500", "scarab-x", "S-1-5-21-9-9-9-600",
        [ws.Project(1, str(tmp_path / "alpha"), [str(tmp_path / "shared")], [], "scarab-x-1", "S-1-5-21-9-9-9-1001", True, True),
         ws.Project(2, str(tmp_path / "beta"), [], [], "scarab-x-2", "S-1-5-21-9-9-9-1002", True, True)],
        {str(tmp_path / "alpha"): ["scarab-x-not-1", "S-1-5-21-9-9-9-701"]}, {str(tmp_path / "config"): False},
        python="py-1")
    # the folders here are this user's; TestRefusals has the real check
    monkeypatch.setattr(ws, "_require_an_administrators", lambda place: None)
    ws.state_dir().mkdir(parents=True)
    state.save()
    yield tmp_path, state
    ps.reset_backend_cache()


def _terminal(folder: Path, **block) -> ProcessSandbox:
    return ProcessSandbox.from_config(block or None, base=folder, default="auto")


class TestOptional:
    @pytest.fixture(autouse=True)
    def _nothing_set_up(self, tmp_path, monkeypatch):
        monkeypatch.setenv("ProgramData", str(tmp_path / "none"))
        ps.reset_backend_cache()
        yield
        ps.reset_backend_cache()

    def test_without_a_setup_commands_run_as_before(self, tmp_path):
        sandbox = _terminal(tmp_path)
        assert sandbox.confine(["x"]).argv == ("x",)
        assert sandbox.describe_for_model() == ""
        assert not (tmp_path / "none").exists()

    def test_the_note_is_no_warning(self, tmp_path, caplog, monkeypatch):
        monkeypatch.setattr(ps, "_warned", set())
        note = _terminal(tmp_path).unconfined_because
        assert "optional" in note
        with caplog.at_level("INFO"):
            ps.warn_once(note)
        assert [record.levelname for record in caplog.records if note in record.getMessage()] == ["INFO"]

    def test_a_mode_that_was_asked_for_is_refused_and_names_the_command(self, tmp_path):
        with pytest.raises(SandboxUnavailable, match="agent-cli sandbox setup"):
            _terminal(tmp_path, mode="workspace-write").confine(["x"])


class TestWhichProject:
    def test_the_innermost_project_is_taken(self, machine):
        root, state = machine
        inner = ws.Project(3, str(root / "alpha" / "inner"), [], [], "scarab-x-3", "S-1-5-21-9-9-9-1003")
        state.projects.append(inner)
        assert ws.project_of(state, root / "alpha" / "inner") is inner
        assert ws.project_of(state, root / "alpha").number == 1

    def test_a_name_that_only_begins_alike_is_another_folder(self, machine):
        root, state = machine
        (root / "alphabet").mkdir()
        assert ws.project_of(state, root / "alphabet") is None

    def test_a_further_folder_must_belong_to_the_project(self, machine):
        root, state = machine
        assert ws.project_of(state, root / "alpha", [root / "shared"]).number == 1
        assert ws.project_of(state, root / "beta", [root / "shared"]) is None


class TestRefusals:
    def test_once_set_up_an_unknown_workspace_is_refused_by_default(self, machine):
        root, _ = machine
        sandbox = _terminal(root / "loose")
        assert sandbox.confines
        with pytest.raises(SandboxUnavailable) as refused:
            sandbox.confine(["x"])
        assert f'agent-cli sandbox setup "{root / "loose"}"' in str(refused.value)

    def test_the_command_for_a_further_folder_keeps_the_ones_there_are(self, machine):
        root, state = machine
        with pytest.raises(SandboxUnavailable) as refused:
            _terminal(root / "alpha", writable_roots=[str(root / "shared"), str(root / "loose")]).confine(["x"])
        assert f'{state.projects[0].setup} --write "{root / "loose"}"\n' in str(refused.value)

    def test_off_stays_off(self, machine):
        root, _ = machine
        assert ProcessSandbox.from_config(None, base=root / "loose", default="off").confine(["x"]).argv == ("x",)

    def test_a_state_that_does_not_read_is_no_way_out(self, machine):
        root, _ = machine
        (ws.state_dir() / "state.json").write_text("{", encoding="utf-8")
        ps.reset_backend_cache()
        with pytest.raises(SandboxUnavailable, match="does not read"):
            _terminal(root / "alpha").confine(["x"])

    def test_a_state_any_user_could_have_made_is_not_followed(self, machine, monkeypatch):
        """Everybody may make folders in ProgramData, and the state names the program the server starts."""
        root, _ = machine
        monkeypatch.undo()
        monkeypatch.setenv("ProgramData", str(root / "ProgramData"))
        if ws.read_security(root, 1) == "O:BA":
            pytest.skip("run by an elevated administrator: the folders here are an administrator's")
        with pytest.raises(ws.SandboxSetupError, match="not made by an administrator"):
            ws.load_state()

    def test_a_setup_that_is_under_way_or_broke_off(self, machine):
        """Its account may not be shut out everywhere yet."""
        root, state = machine
        state.projects[0].ready = False
        state.save()
        with pytest.raises(SandboxUnavailable, match="broke off"):
            _terminal(root / "alpha").confine(["x"])
        assert _terminal(root / "beta").confine(["x"])

    def test_a_git_directory_behind_a_junction(self, machine, monkeypatch):
        """A command may make one, to any folder; the locks would go there."""
        import _winapi
        root, _ = machine
        monkeypatch.setattr(ws, "add_entries", lambda *a: pytest.fail("changed the rights behind it"))
        _winapi.CreateJunction(str(root / "config"), str(root / "alpha" / ".git"))
        (root / "config" / "config").write_text("", encoding="utf-8")
        with pytest.raises(SandboxUnavailable, match="is a link"):
            _terminal(root / "alpha").confine(["x"])

    def test_a_private_place_that_was_not_closed(self, machine, monkeypatch):
        root, _ = machine
        monkeypatch.setattr(ws, "private_places", lambda: {str(root / "config"): False, str(root / "loose"): True})
        with pytest.raises(SandboxUnavailable, match="not closed to the"):
            _terminal(root / "alpha").confine(["x"])
        assert any("not closed to the" in line for line in ws.problems(ws.load_state()))

    def test_a_setup_of_another_version(self, machine):
        root, state = machine
        replace(state, version=starter.VERSION + 1).save()
        with pytest.raises(SandboxUnavailable, match="another version"):
            _terminal(root / "alpha").confine(["x"])

    @pytest.mark.parametrize("block, named", [({"mode": "read-only"}, "read-only"),
                                              ({"network_access": False}, "network_access"),
                                              ({"readable_roots": ["."]}, "readable_roots")])
    def test_what_it_cannot_do_is_refused_and_the_model_told(self, machine, block, named):
        root, _ = machine
        sandbox = _terminal(root / "alpha", **block)
        with pytest.raises(SandboxUnavailable, match=named):
            sandbox.confine(["x"])
        assert "refused" in sandbox.describe_for_model() and named in sandbox.describe_for_model()


class TestTheCommand:
    def _spec(self, argv) -> dict:
        return json.loads(argv[4])

    def test_the_launcher_is_the_administrators_copy_and_isolated(self, machine):
        root, state = machine
        argv = _terminal(root / "alpha").confine(["bash", "-c", "echo 'a b'"]).argv
        python = ws.state_dir() / "py-1"
        assert argv[:4] == (str(python / "scarab-sandbox.exe"), "-I", str(python / "starter.py"), "launch")
        assert argv[5:] == ("bash", "-c", "echo 'a b'")
        assert self._spec(argv)["account"] == "scarab-x-1"

    def test_the_token_names_this_project_only(self, machine):
        root, state = machine
        sids = self._spec(_terminal(root / "beta").confine(["x"]).argv)["sids"]
        assert state.project_sid(state.projects[1]) in sids
        assert state.project_sid(state.projects[0]) not in sids

    @pytest.mark.parametrize("writable", [True, False])
    def test_the_mark_that_closes_git(self, machine, writable):
        root, state = machine
        sids = self._spec(_terminal(root / "alpha", git_writable=writable).confine(["x"]).argv)["sids"]
        assert (state.without_git in sids) is not writable

    def test_nothing_of_the_command_steers_the_launcher(self, machine):
        """It runs as the server's user; `python -I` follows __PYVENV_LAUNCHER__ into any folder."""
        root, _ = machine
        given = {"myVar": "1", "__PYVENV_LAUNCHER__": r"E:\x\python.exe", "PATH": "p", "long": "x" * 70000}
        env = _terminal(root / "alpha").confine(["x"]).environment(given)
        own = {name for name in env if not name.startswith("SCARAB_COMMAND_ENV_")}
        assert own == {"SystemRoot", "SystemDrive", "PATH"} and env["PATH"] != "p"
        assert max(map(len, env.values())) < 32767
        with pytest.MonkeyPatch.context() as patch:
            for name, value in env.items():
                patch.setenv(name, value)
            assert starter._joined("SCARAB_COMMAND_ENV_") == given, "Windows would have made it MYVAR"

    def test_the_launcher_refuses_to_start_without_the_commands_environment(self):
        with pytest.raises(starter.Failed):
            starter._joined("SCARAB_NOT_THERE_")

    def test_the_repository_of_the_project_is_locked_for_a_terminal_below_it(self, machine, monkeypatch):
        root, state = machine
        (root / "alpha" / ".git" / "hooks").mkdir(parents=True)
        locked = {}
        monkeypatch.setattr(ws, "add_entries", lambda path, entries: locked.update({Path(path): entries}))
        _terminal(root / "alpha" / "inner").confine(["x"])
        assert set(locked) == {root / "alpha" / ".git", root / "alpha" / ".git" / "hooks"}
        # nor may it be moved away, also by a command that may write it
        assert f"(D;;SD;;;{PREFIX}-1001)" in locked[root / "alpha" / ".git"]

    def test_the_folders_on_the_way_to_a_named_git_directory_stay_too(self, machine):
        root, state = machine
        (root / "alpha" / "deep" / "bare").mkdir(parents=True)
        (root / "alpha" / ".git").write_text("gitdir: deep/bare\n", encoding="utf-8")
        locks = ws._git_locks(state, state.projects[0], root / "alpha")
        assert set(locks) == {root / "alpha" / ".git", root / "alpha" / "deep", root / "alpha" / "deep" / "bare"}

    def test_the_model_is_told_what_holds(self, machine):
        root, _ = machine
        note = _terminal(root / "alpha").describe_for_model()
        assert str(root / "alpha") in note and "Windows account" in note and "refused" not in note

    def test_the_passwords_are_private_to_the_file_tools(self, machine):
        from agent_system.utils.path_sandbox import is_secret, might_be_private
        assert not is_secret(ws.keys_dir() / "scarab-x-1"), "nothing was set up there"
        ws.keys_dir().mkdir()
        assert is_secret(ws.keys_dir() / "scarab-x-1")
        assert might_be_private("keys")


class TestEntries:
    DACL = ("D:PAI(D;;FA;;;BG)(A;OICI;FA;;;BA)(A;;0x1200a9;;;S-1-5-21-111-222-3334-1)"
            "(XA;;FX;;;S-1-1-0;(@User.Title == \"a (b)\"))(A;OICIID;0x1301bf;;;AU)")

    def test_added_in_the_order_windows_needs_and_taken_out_again(self, machine):
        _, state = machine
        entries = [f"(D;OICI;FA;;;{state.group_sid})", f"(A;OICI;0x1301bf;;;{PREFIX}-1001)"]
        added = ws.with_entries(self.DACL, state.owns, entries)
        aces = ws._ACE.findall(added)
        kinds = [(ws._denies(ace), "ID" in ws._flags(ace)) for ace in aces]
        assert kinds == [(True, False), (True, False), (False, False), (False, False), (False, False), (False, False),
                         (False, True)]
        assert set(entries) <= set(aces)
        assert ws.with_entries(added, state.owns, []) == self.DACL

    def test_anothers_entries_are_not_ours(self, machine):
        _, state = machine
        assert not any(state.owns(ace) for ace in ws._ACE.findall(self.DACL))

    def test_what_a_folder_had_before_stays(self, machine):
        """`icacls /grant <server>:(OI)(CI)F` writes the very entry setup does."""
        root, state = machine
        folder, entry = str(root / "config"), f"(A;OICI;FA;;;{state.server_sid})"
        state.kept[folder] = [entry]
        assert state.entries(folder) == [f"(D;OINPIO;FA;;;{state.group_sid})", entry]
        state.kept[str(root / "alpha")] = [entry]
        assert state.entries(str(root / "alpha")).count(entry) == 1

    def test_an_empty_list(self, machine):
        _, state = machine
        assert ws.with_entries("D:", state.owns, ["(A;;FA;;;BA)"]) == "D:(A;;FA;;;BA)"

    @changes_rights
    def test_a_real_folder_is_changed_and_changed_back(self, machine):
        """Entries of SIDs that belong to nobody: the folder's own rights stay, what is below inherits."""
        root, state = machine
        folder = root / "loose"
        (folder / "file").write_text("x", encoding="utf-8")
        before, below = ws.read_dacl(folder), ws.read_dacl(folder / "file")
        entry = f"(A;OICI;0x1200a9;;;{PREFIX}-1001)"
        assert ws.set_entries(state, folder, [entry])
        assert f"{PREFIX}-1001" in ws.read_dacl(folder / "file")
        assert not ws.set_entries(state, folder, [entry]), "the same entries again are no change"
        assert ws.set_entries(state, folder, [])
        for path, rights in ((folder, before), (folder / "file", below)):
            assert ws._ACE.findall(ws.read_dacl(path)) == ws._ACE.findall(rights)

    def test_a_folder_shuts_out_the_others_and_lets_its_own_write(self, machine):
        root, state = machine
        entries = state.entries(str(root / "alpha"))
        assert "(D;OICI;FA;;;S-1-5-21-9-9-9-701)" in entries
        assert any(e.startswith("(A;") and e.endswith(";;;S-1-5-21-9-9-9-1001)") for e in entries)
        assert not any("S-1-5-21-9-9-9-1002" in e for e in entries)

    def test_a_private_place_that_is_a_projects_folder_too_carries_both(self, machine):
        root, state = machine
        state.private[str(root / "alpha")] = False
        entries = state.entries(str(root / "alpha"))
        assert f"(D;OINPIO;FA;;;{state.group_sid})" in entries and "(D;OICI;FA;;;S-1-5-21-9-9-9-701)" in entries

    @changes_rights
    def test_a_lock_takes_no_entry_away(self, machine):
        root, _ = machine
        ws.add_entries(root / "loose", [f"(D;;SD;;;{PREFIX}-1001)"])
        ws.add_entries(root / "loose", [f"(D;;SD;;;{PREFIX}-1002)"])
        assert all(f"{PREFIX}-100{n}" in ws.read_dacl(root / "loose") for n in (1, 2))

    @changes_rights
    def test_git_is_locked_before_a_command(self, machine):
        root, state = machine
        hooks = root / "alpha" / ".git" / "hooks"
        hooks.mkdir(parents=True)
        (hooks.parent / "config").write_text("", encoding="utf-8")
        _terminal(root / "alpha").confine(["x"])
        assert "(D;OICI;" in ws.read_dacl(hooks.parent) and state.without_git in ws.read_dacl(hooks.parent)
        for path in (hooks, hooks.parent / "config"):
            denied = [a for a in ws._ACE.findall(ws.read_dacl(path)) if ws._denies(a) and "ID" not in ws._flags(a)]
            assert {ws._sid_of(a) for a in denied} == {f"{PREFIX}-1001", "S-1-5-21-9-9-9-1001"}


class TestFolders:
    def test_folders_that_get_no_rights(self, tmp_path):
        assert "whole drive" in ws.refused_folder(Path(tmp_path.anchor))
        assert "profile" in ws.refused_folder(Path.home())
        assert "Windows" in ws.refused_folder(Path(os.environ["SystemRoot"]) / "System32")
        assert "not a folder" in ws.refused_folder(tmp_path / "none")
        assert ws.refused_folder(tmp_path) == ""

    def test_a_private_folder_is_no_project(self, machine, monkeypatch):
        root, _ = machine
        monkeypatch.setattr(ws, "_secrets_dir", lambda: root / "config")
        with pytest.raises(ws.SandboxSetupError, match="private folder"):
            ws.checked_folders([str(root / "config")])


class TestChanges:
    """Setup and remove with the calls that need an administrator stood in for."""

    @pytest.fixture
    def calls(self, machine, monkeypatch):
        calls: list = []
        for name in ("_add_account", "_add_group", "_remove_group", "_set_members", "_remove_account", "_end_commands", "_deny_logons",
                     "_own_folder", "_install_python", "_make_home", "set_entries", "add_entries"):
            monkeypatch.setattr(ws, name, lambda *a, _name=name, **k: calls.append((_name, *a)))
        monkeypatch.setattr(ws, "account_sid", lambda name: "S-1-5-21-9-9-9-500" if name == "server" else
                            f"S-1-5-21-9-9-9-{sum(map(ord, name))}")
        monkeypatch.setattr(ws, "read_dacl", lambda path: "D:")
        return calls

    def test_the_command_a_message_names_keeps_the_folders(self, machine):
        root, state = machine
        assert state.projects[0].setup == f'agent-cli sandbox setup "{root / "alpha"}" --write "{root / "shared"}"'
        state.projects[0].ready = False
        assert any(state.projects[0].setup in line for line in ws.problems(state))

    def test_one_projects_repository_does_not_stop_the_others(self, machine, calls, capsys):
        import _winapi
        root, _ = machine
        _winapi.CreateJunction(str(root / "config"), str(root / "beta" / ".git"))
        state = ws.set_up(str(root / "alpha"), [str(root / "shared")], [], "server")
        assert all(project.ready for project in state.projects) and "is a link" in capsys.readouterr().out

    def test_a_repository_its_project_closed_does_not_stop_the_others(self, machine, calls, monkeypatch, capsys):
        """A command may change the rights of what it made: then an administrator cannot read them either."""
        root, _ = machine
        hooks = root / "beta" / ".git" / "hooks"
        hooks.mkdir(parents=True)
        real = Path.exists

        def closed(path, *_, **__):
            if ".git" in str(path):
                raise ws.SandboxSetupError("error 5")

        def exists(path, **options):
            if path.name == ".git":
                raise PermissionError(5, "closed")
            return real(path, **options)
        monkeypatch.setattr(ws, "add_entries", closed)
        monkeypatch.setattr(ws, "set_entries", lambda state, path, *a: closed(path))
        state = ws.set_up(str(root / "alpha"), [str(root / "shared")], [], "server")
        assert all(project.ready for project in state.projects)
        monkeypatch.setattr(Path, "exists", exists)
        left = ws.remove(str(root / "beta"))
        assert [(project.number, project.ready) for project in left.projects] == [(1, True)]
        assert "LEFT: error 5" in capsys.readouterr().out

    def test_what_broke_off_is_repeated_with_the_folders_asked_for(self, machine, calls, monkeypatch):
        root, _ = machine

        def full(state):
            raise OSError("disk full")
        monkeypatch.setattr(ws, "_install_python", full)
        with pytest.raises(OSError):
            ws.set_up(str(root / "beta"), [str(root / "loose")], [], "server")
        assert f'--write "{root / "loose"}"' in ws.load_state().projects[1].setup

    def test_a_folder_in_another_project_is_not_taken_from_it(self, machine, calls):
        root, state = machine
        inner = str(root / "alpha" / "inner")
        with pytest.raises(ws.SandboxSetupError, match="would lose it"):
            ws.set_up(str(root / "beta"), [inner], [], "server")
        state.projects[0].writable.append(inner)
        state.save()
        assert ws.set_up(str(root / "beta"), [inner], [], "server").projects[1].ready
        with pytest.raises(ws.SandboxSetupError, match="would lose it"):
            ws.set_up(str(root / "alpha"), [], [], "server")

    def test_a_project_in_another_is_allowed(self, machine, calls):
        root, state = machine
        ws.keys_dir().mkdir()
        replace(state, last=2).save()
        assert len(ws.set_up(str(root / "alpha" / "inner"), [], [], "server").projects) == 3

    def test_a_group_is_named_before_it_is_made(self, machine, calls, monkeypatch):
        root, _ = machine

        def broken(name):
            if "-not-" in name:
                raise ws.SandboxSetupError("no")
            return "S-1-5-21-9-9-9-500"
        with monkeypatch.context() as patch:
            patch.setattr(ws, "account_sid", broken)
            with pytest.raises(ws.SandboxSetupError):
                ws.set_up(str(root / "beta"), [], [], "server")
        name = ws.load_state().shut_out[str(root / "shared")][0]
        calls.clear()
        ws.remove(None)
        assert ("_remove_group", name) in calls and ("_remove_account", "scarab-x-1") in calls

    def test_a_group_left_half_made_is_finished(self, machine, calls):
        root, state = machine
        state.shut_out[str(root / "beta")] = ["scarab-x-not-7", ""]
        state.save()
        assert ws.set_up(str(root / "beta"), [], [], "server").shut_out[str(root / "beta")][1].startswith("S-1-")

    def test_a_first_setup_that_broke_off_can_be_removed(self, machine, calls):
        root, state = machine
        replace(state, projects=[], shut_out={}, group_sid="", private={}).save()
        assert ws.remove(None) is None
        assert ("_remove_account", "scarab-x-1") in calls, "made, but not in the state yet"
        assert "_set_members" not in [name for name, *_ in calls] and not ws.state_dir().exists()

    def test_removing_one_does_not_finish_another_that_broke_off(self, machine, calls):
        root, state = machine
        state.projects[0].made, state.projects[0].ready = False, False
        state.projects.append(ws.Project(3, str(root / "loose"), [], [], "scarab-x-3", "S-1-5-21-9-9-9-1003", True, True))
        state.save()
        left = ws.remove(str(root / "beta"))
        assert [(project.number, project.ready) for project in left.projects] == [(1, False), (3, True)]
        assert {a for name, *rest in calls if name == "_end_commands" for a in rest} >= {"scarab-x-1", "scarab-x-3"}

    def test_a_folder_one_project_reads_is_no_other_projects(self, machine, calls):
        root, state = machine
        state.projects[1].readable = [str(root / "loose")]
        state.save()
        with pytest.raises(ws.SandboxSetupError, match="overlaps"):
            ws.set_up(str(root / "loose"), [], [], "server")

    def test_a_group_that_is_gone_is_not_named_any_more(self, machine, calls, monkeypatch):
        """Else a setup that takes the folder up again would count on it."""
        root, state = machine
        state.shut_out[str(root / "beta")] = ["scarab-x-not-2", "S-1-5-21-9-9-9-702"]
        state.shut_out[str(root / "shared")] = ["scarab-x-not-3", "S-1-5-21-9-9-9-703"]
        state.save()

        def remove_group(name):
            if name == "scarab-x-not-3":
                raise ws.SandboxSetupError("no")
        monkeypatch.setattr(ws, "_remove_group", remove_group)
        with pytest.raises(ws.SandboxSetupError):
            ws.remove(str(root / "alpha"))
        assert str(root / "alpha") not in ws.load_state().shut_out

    def test_the_lock_of_a_repository_further_down_goes_too(self, machine):
        root, _ = machine
        (root / "alpha" / "inner" / ".git" / "hooks").mkdir(parents=True)
        inner = root / "alpha" / "inner" / ".git"
        assert {inner, inner / "hooks"} <= set(ws._locked_below(str(root / "alpha")))


class TestDeleting:
    def test_read_only_files_go_and_links_are_not_followed(self, tmp_path):
        import _winapi
        for name in ("gone/objects", "stays"):
            (tmp_path / name).mkdir(parents=True)
            (tmp_path / name / "file").write_text("x", encoding="utf-8")
        (tmp_path / "gone" / "objects" / "file").chmod(0o400)
        _winapi.CreateJunction(str(tmp_path / "stays"), str(tmp_path / "gone" / "link"))
        _winapi.CreateJunction(str(tmp_path / "stays"), str(tmp_path / "link"))
        ws._delete(tmp_path / "gone")
        ws._delete(tmp_path / "link")
        assert [entry.name for entry in tmp_path.iterdir()] == ["stays"] and (tmp_path / "stays" / "file").exists()


class TestTheStarter:
    def test_the_command_gets_its_own_home_whatever_the_server_or_the_model_set(self):
        given = {"Path": "p", "Temp": "E:\\x", "userprofile": "C:\\Users\\someone", "FOO": "1", "=C:": "C:\\"}
        env = starter.command_environment(given, r"C:\home\1")
        assert env["Path"] == "p" and env["FOO"] == "1"
        assert env["TEMP"] == env["TMP"] == r"C:\home\1\tmp"
        assert env["HOMEDRIVE"] + env["HOMEPATH"] == env["USERPROFILE"] == env["HOME"] == r"C:\home\1"
        assert len({name.upper() for name in env}) == len(env) and "=C:" not in env

    def test_it_needs_nothing_but_the_standard_library(self):
        """It runs from a Python without this package."""
        import ast
        import sys
        tree = ast.parse(Path(starter.__file__).read_text(encoding="utf-8"))
        names = {alias.name.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.Import)
                 for alias in node.names}
        names |= {node.module.split(".")[0] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
        assert names <= set(sys.stdlib_module_names)


class TestCommandLine:
    def _run(self, monkeypatch, *argv, admin=False):
        from agent_system.cli_utils.commands.sandbox import run_sandbox_command
        monkeypatch.setattr("agent_system.cli_utils.commands.sandbox.load_settings", lambda path: None)
        monkeypatch.setattr(ws, "is_administrator", lambda: admin)
        monkeypatch.setattr(ws, "set_up", lambda *a, **k: pytest.fail("changed something"))
        monkeypatch.setattr(ws, "remove", lambda *a, **k: pytest.fail("changed something"))
        return run_sandbox_command(list(argv))

    def test_without_an_administrator_it_shows_the_plan_and_changes_nothing(self, machine, monkeypatch, capsys):
        root, _ = machine
        assert self._run(monkeypatch, "setup", str(root / "loose"), "--yes") == 1
        shown = capsys.readouterr()
        assert str(root / "loose") in shown.out and "Nothing was changed" in shown.err

    def test_it_names_the_folders_that_lose_their_rights(self, machine, monkeypatch, capsys):
        root, _ = machine
        assert self._run(monkeypatch, "setup", str(root / "alpha")) == 1
        assert f"no rights any more on {root / 'shared'}" in capsys.readouterr().out
        assert self._run(monkeypatch, "setup", str(root / "alpha"), "--write", str(root / "shared")) == 1
        assert "no rights any more" not in capsys.readouterr().out

    def test_it_asks_before_it_changes(self, machine, monkeypatch):
        root, _ = machine
        monkeypatch.setattr("builtins.input", lambda _: "")
        assert self._run(monkeypatch, "setup", str(root / "loose"), admin=True) == 1
        assert self._run(monkeypatch, "remove", "--all", admin=True) == 1

    def test_setup_and_status_read_the_configuration_named_before_them(self, machine, monkeypatch):
        """It names private places; undoing must work with a broken one too."""
        from agent_system import agent_cli
        read = []
        for argv in (["--config", "other.yaml", "sandbox", "status"], ["sandbox", "remove"]):
            monkeypatch.setattr("sys.argv", ["agent-cli", *argv])
            monkeypatch.setattr("agent_system.cli_utils.commands.sandbox.load_settings", read.append)
            with pytest.raises(SystemExit):
                agent_cli.main()
        assert len(read) == 1 and read[0].endswith("other.yaml")

    def test_remove_needs_one_aim(self, machine, monkeypatch):
        assert self._run(monkeypatch, "remove", admin=True) == 2

    def test_status_names_the_projects_and_what_is_missing(self, machine, monkeypatch, capsys):
        root, _ = machine
        assert self._run(monkeypatch, "status") == 1
        shown = capsys.readouterr().out
        assert str(root / "beta") in shown and "lost rights" in shown
