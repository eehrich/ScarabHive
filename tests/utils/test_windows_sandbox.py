"""The optional Windows sandbox (agent_system/utils/windows_sandbox.py): what can be judged without an account.

Nothing here sets a sandbox up: that takes an administrator and changes the machine. The calls that would are
replaced, and the state lies in a temporary ProgramData.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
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
#: the account of the project alpha
ALPHA = "S-1-5-21-9-9-9-1001"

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
    # what setup would have done: the entry on config/, the accounts and their passwords
    real = ws.read_dacl
    monkeypatch.setattr(ws, "read_dacl", lambda path: real(path) + (
        f"(D;OINPIO;FA;;;{state.group_sid})" if Path(path) == tmp_path / "config" else ""))
    monkeypatch.setattr(ws, "_is_gone", lambda project: False)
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

    def test_a_link_in_the_place_of_a_project_leads_to_no_other(self, machine):
        """A command of the outer project can move a folder above the inner one, and put a link where that lay."""
        import _winapi
        root, state = machine
        beta = root / "alpha" / "customers" / "beta"
        beta.mkdir(parents=True)
        state.projects.append(ws.Project(3, str(beta), [], [], "scarab-x-3", "S-1-5-21-9-9-9-1003", True, True))
        state.save()
        ui = root / "alpha" / "ui"
        ui.mkdir()
        beta.parent.rename(root / "alpha" / "old")
        beta.parent.mkdir()
        _winapi.CreateJunction(str(ui), str(beta))
        assert ws.project_of(state, ui).number == 1
        with pytest.raises(SandboxUnavailable, match="leads out of it"):
            _terminal(beta).confine(["x"])
        with pytest.raises(ws.SandboxSetupError, match="now leads to"):
            ws.checked_folders([str(beta)])

    def test_a_folder_of_the_project_behind_a_link_in_it(self, machine):
        """A data directory on another disk, say, linked into the project and named with --write."""
        import _winapi
        root, _ = machine
        _winapi.CreateJunction(str(root / "shared"), str(root / "alpha" / "data"))
        terminal = _terminal(root / "alpha", writable_roots=[str(root / "alpha" / "data")])
        state = ws.load_state()
        assert terminal.linked and ws._checked_project(state, terminal).number == 1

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

    def test_a_state_behind_a_junction_is_not_followed(self, machine, monkeypatch):
        """Whoever made it may lead it to another folder later."""
        import _winapi
        root, _ = machine
        monkeypatch.undo()
        monkeypatch.setenv("ProgramData", str(root / "Other"))
        monkeypatch.setattr(ws, "read_security", lambda path, part: "O:BA" if part == 1 else "D:P(A;;FA;;;BA)")
        (root / "Other").mkdir()
        _winapi.CreateJunction(str(root / "ProgramData" / "ScarabHive"), str(root / "Other" / "ScarabHive"))
        with pytest.raises(ws.SandboxSetupError, match="not made by an administrator"):
            ws.load_state()

    def test_a_state_any_user_could_have_made_is_not_followed(self, machine, monkeypatch):
        """Everybody may make folders in ProgramData, and the state names the program the server starts."""
        root, _ = machine
        monkeypatch.undo()
        monkeypatch.setenv("ProgramData", str(root / "ProgramData"))
        if ws.read_security(root, 1) == "O:BA":
            pytest.skip("run by an elevated administrator: the folders here are an administrator's")
        with pytest.raises(ws.SandboxSetupError, match="not made by an administrator"):
            ws.load_state()

    @pytest.mark.parametrize("dacl, taken", [
        ("D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;;0x1200a9;;;AU)", True),
        ("D:PAI(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;0x1200a9;;;S-1-5-21-1-2-3-4)(A;;0x1200a0;;;S-1-5-21-1-2-3-5)", True),
        ("D:P(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)(A;OICI;FA;;;OW)", True),  # a setup broke off right after os.mkdir
        ("D:PAI(A;OICI;FA;;;SY)(A;OICI;0x1301bf;;;IU)", '/remove:g "*S-1-5-4"'),  # Users\\Public\\Documents
        ("D:P(A;OICI;FA;;;BA)(A;OICIIO;GA;;;AU)", '/remove:g "*S-1-5-11"'),
        ("D:P(A;OICI;FA;;;BA)(A;;QQ;;;AU)", '/remove:g "*S-1-5-11"'),
        ("D:AI(A;OICIID;FA;;;BA)", '/inheritance:r /grant:r "*S-1-5-18:(OI)(CI)F" "*S-1-5-32-544:(OI)(CI)F"'), ("D:NO_ACCESS_CONTROL", "not made by an administrator")])
    def test_a_folder_of_the_system_that_others_write_is_no_setups(self, machine, monkeypatch, dacl, taken):
        root, _ = machine
        monkeypatch.undo()
        monkeypatch.setattr(ws, "read_security", lambda path, part: "O:SY" if part == 1 else dacl)
        if taken is True:
            ws._require_an_administrators(root)
        else:  # with the way to close it: to delete the state would leave the accounts and entries it names
            with pytest.raises(ws.SandboxSetupError, match=re.escape(taken)):
                ws._require_an_administrators(root)

    def test_a_private_place_made_anew_is_open(self, machine, monkeypatch):
        """Deleted and made again by the server, the folder has none of the entries setup gave it."""
        root, _ = machine
        monkeypatch.setattr(ws, "read_dacl", lambda path: "D:AI(A;OICIID;FA;;;BA)")
        with pytest.raises(SandboxUnavailable, match="not closed to the"):
            _terminal(root / "alpha").confine(["x"])

    def test_a_private_place_moved_behind_a_link_is_open(self, machine, monkeypatch):
        import _winapi
        root, state = machine
        state.private[str(root / "data")] = True
        state.save()
        _winapi.CreateJunction(str(root / "loose"), str(root / "data"))
        monkeypatch.setattr(ws, "private_places", lambda: {os.path.realpath(root / "data"): True})
        with pytest.raises(SandboxUnavailable, match="not closed to the"):
            _terminal(root / "alpha").confine(["x"])

    @pytest.mark.parametrize("allowed", [True, False])
    def test_a_private_file_saved_anew_is_closed_again_before_the_command(self, machine, monkeypatch, allowed):
        """An editor that replaces .env takes the entry along: the server gives it back, or refuses where it may not."""
        root, state = machine
        env = root / ".env"
        env.write_text("KEY=1", encoding="utf-8")
        closed, read = set(), ws.read_dacl
        monkeypatch.setattr(ws, "private_places", lambda: {str(root / "config"): False, str(env): False})
        monkeypatch.setattr(ws, "_private_file_entries", lambda: [str(env)])
        monkeypatch.setattr(ws, "read_dacl", lambda path: read(path) + "".join(closed) * (str(path) == str(env)))

        def add_entries(path, entries):
            if str(path) == str(env):
                if not allowed:
                    raise ws.SandboxSetupError("not yours")
                closed.update(entries)
        monkeypatch.setattr(ws, "add_entries", add_entries)
        if allowed:
            assert _terminal(root / "alpha").confine(["x"])
        else:
            with pytest.raises(SandboxUnavailable, match="not closed to the"):
                _terminal(root / "alpha").confine(["x"])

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
        env = _terminal(root / "alpha").confine(["x"], env=given).env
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

    def test_a_gitfile_may_not_be_pointed_elsewhere(self, machine):
        root, state = machine
        (root / "alpha" / "bare").mkdir()
        (root / "alpha" / ".git").write_text("gitdir: bare\n", encoding="utf-8")
        locks = ws._git_locks(state, state.projects[0], root / "alpha")
        assert locks[root / "alpha" / ".git"] == [f"(D;;{ws._WRITES};;;{sid})" for sid in (f"{PREFIX}-1001", ALPHA)]

    def test_what_the_git_locks_say(self, machine):
        root, state = machine
        hooks = root / "alpha" / ".git" / "hooks"
        hooks.mkdir(parents=True)
        (hooks.parent / "config").write_text("", encoding="utf-8")
        locks, sids = ws._git_locks(state, state.projects[0], root / "alpha"), (f"{PREFIX}-1001", ALPHA)
        assert locks[hooks.parent] == [f"(D;OICI;{ws._WRITES};;;{state.without_git})",
                                       *(f"(D;;SD;;;{sid})" for sid in sids)]
        assert locks[hooks] == [f"(D;OICI;{ws._WRITES};;;{sid})" for sid in sids]
        assert locks[hooks.parent / "config"] == [f"(D;;{ws._WRITES};;;{sid})" for sid in sids]

    def test_a_git_directory_named_as_a_folder_to_write_is_refused(self, machine):
        root, _ = machine
        (root / "shared" / ".git").mkdir()
        with pytest.raises(SandboxUnavailable, match="git directory in writable_roots"):
            _terminal(root / "alpha", writable_roots=[str(root / "shared" / ".git")]).confine(["x"])

    def test_the_memory_limit_reaches_the_launcher(self, machine, monkeypatch):
        from agent_system import process_limits
        monkeypatch.setattr(process_limits, "memory_limit_bytes", lambda: 12345)
        assert self._spec(_terminal(machine[0] / "alpha").confine(["x"]).argv)["memory"] == 12345

    def test_the_model_is_told_what_holds(self, machine):
        root, _ = machine
        note = _terminal(root / "alpha").describe_for_model()
        assert str(root / "alpha") in note and "Windows account" in note and "refused" not in note

    def test_the_model_is_told_of_the_whole_project_below_it(self, machine):
        """The account's rights are the project's: "only under src" was not true."""
        root, _ = machine
        (root / "alpha" / "src").mkdir()
        note = _terminal(root / "alpha" / "src").describe_for_model()
        assert f"only under {root / 'alpha'}, {root / 'shared'} and in" in note

    def test_the_setup_command_names_the_configuration_in_use(self, machine, monkeypatch):
        """Run without it, setup closes the private places of the other configuration, and the refusal comes back."""
        root, state = machine
        monkeypatch.setenv("AGENT_CONFIG_PATH", str(root / "etc" / "config.yaml"))
        assert state.projects[0].setup.startswith(f'agent-cli --config "{root / "etc" / "config.yaml"}" sandbox setup "')
        with pytest.raises(SandboxUnavailable, match="--config"):
            _terminal(root / "loose").confine(["x"])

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
        aces = ws._aces(added)
        kinds = [(ws._denies(ace), "ID" in ws._flags(ace)) for ace in aces]
        assert kinds == [(True, False), (True, False), (False, False), (False, False), (False, False), (False, False),
                         (False, True)]
        assert set(entries) <= set(aces)
        assert ws.with_entries(added, state.owns, []) == self.DACL

    def test_entries_with_conditions(self):
        """A command can put any on a file it made, and an administrator's setup reads them."""
        deep = '(XA;;FX;;;WD;(((@User.a == ")(") && (((@User.b)))) || (@User.c)))'
        assert ws._aces(f"D:AI(A;;FA;;;BA){deep}(A;;FR;;;AU)") == ["(A;;FA;;;BA)", deep, "(A;;FR;;;AU)"]
        for broken in ("D:(A;;FA;;;BA", 'D:(XA;;FX;;;WD;(@User.a == ")))', "D:(A;;FA;;;BA))("):
            with pytest.raises(ws.SandboxSetupError, match="does not read"):
                ws._aces(broken)

    def test_the_built_in_administrator_by_either_name(self):
        """Windows writes its SID as two letters; an entry for it was then never found again."""
        sid = ws._sid_of("(A;;FA;;;LA)")
        assert sid.startswith("S-1-5-21-") and sid.endswith("-500")
        assert ws._normal(f"(A;OICI;FA;;;{sid})") == ws._normal("(A;OICI;FA;;;LA)")

    def test_the_folders_to_a_project_in_another_may_not_be_moved(self, machine):
        root, state = machine
        inner = root / "alpha" / "customers" / "beta"
        state.projects.append(ws.Project(3, str(inner), [], [], "scarab-x-3", "S-1-5-21-9-9-9-1003"))
        assert state.on_the_way(state.projects[0]) == [str(inner.parent)] and not state.on_the_way(state.projects[1])
        stays = {f"(D;;SD;;;{sid})" for sid in ("S-1-5-21-9-9-9-1001", f"{PREFIX}-1001")}
        assert set(state.entries(str(inner.parent))) == stays
        assert stays < set(state.entries(str(root / "alpha"))), "nor its own folder"

    @pytest.mark.parametrize("dacl, is_open", [
        ("D:(A;;FR;;;BU)", True), ("D:P(A;;FA;;;WD)", True), ("D:(A;;GR;;;AU)", True),
        ("D:NO_ACCESS_CONTROL", True), ("D:(A;;FR;;;S-1-5-113)", True),  # no list at all; a local account
        ("D:(A;;KR;;;AU)", True),  # letters for the keys of the registry, which Windows writes for the same rights
        ("D:(A;ID;FR;;;BU)", False), ("D:P(A;;FA;;;SY)(A;;FA;;;S-1-5-21-1-2-3-4)", False),
        ("D:(A;;0x100;;;WD)", False), ("D:(D;;FR;;;WD)", False)])
    def test_a_files_own_entry_for_every_user_opens_it(self, machine, monkeypatch, dacl, is_open):
        root, state = machine
        file = root / "config" / "local.env"
        file.write_text("KEY=1", encoding="utf-8")
        monkeypatch.setattr(ws, "read_dacl", lambda path: dacl)
        assert bool(ws._open_files([str(root / "config")])) is is_open
        (root / "config" / "closed").write_text("", encoding="utf-8")

        def read(path):
            if Path(path).name == "closed":  # to whoever asks; it does not hide the others
                raise ws.SandboxSetupError("error 5")
            return dacl
        monkeypatch.setattr(ws, "read_dacl", read)
        assert bool(ws._open_files([str(root / "config")])) is is_open
        (root / "config" / "closed").unlink()
        assert any("icacls" in line for line in ws.problems(state)) is is_open

    def test_anothers_entries_are_not_ours(self, machine):
        _, state = machine
        assert not any(state.owns(ace) for ace in ws._aces(self.DACL))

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

    def test_the_same_entries_are_written_again_only_where_asked_for(self, machine, monkeypatch):
        """Writing them is what has Windows pass them on to a file that was moved there."""
        root, state = machine
        entry, written = f"(A;OICI;0x1200a9;;;{state.group_sid})", []
        monkeypatch.setattr(ws, "read_dacl", lambda path: f"D:{entry}")
        monkeypatch.setattr(ws, "_write_security", lambda path, sddl, *a, **k: written.append(sddl))
        assert not ws.set_entries(state, root, [entry]) and not written
        assert ws.set_entries(state, root, [entry], again=True) and written == [f"D:{entry}"]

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
            assert ws._aces(ws.read_dacl(path)) == ws._aces(rights)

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

    def test_a_lock_adds_and_takes_nothing(self, machine, monkeypatch):
        written = []
        monkeypatch.setattr(ws, "read_dacl", lambda path: "D:(D;;SD;;;S-1-5-21-1-2-3-4)(A;;FA;;;BA)")
        monkeypatch.setattr(ws, "_write_security", lambda path, sddl, what: written.append(sddl))
        ws.add_entries(machine[0], ["(D;;SD;;;S-1-5-21-1-2-3-5)"])
        assert written == ["D:(D;;SD;;;S-1-5-21-1-2-3-5)(D;;SD;;;S-1-5-21-1-2-3-4)(A;;FA;;;BA)"]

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
            denied = [a for a in ws._aces(ws.read_dacl(path)) if ws._denies(a) and "ID" not in ws._flags(a)]
            assert {ws._sid_of(a) for a in denied} == {f"{PREFIX}-1001", "S-1-5-21-9-9-9-1001"}


class TestFolders:
    def test_folders_that_get_no_rights(self, tmp_path):
        assert "whole drive" in ws.refused_folder(Path(tmp_path.anchor))
        assert "profile" in ws.refused_folder(Path.home())
        assert "keys" in ws.refused_folder(Path.home() / "AppData" / "Local")
        assert "Windows" in ws.refused_folder(Path(os.environ["SystemRoot"]) / "System32")
        assert "not a folder" in ws.refused_folder(tmp_path / "none")
        assert ws.refused_folder(tmp_path) == ""

    def test_another_users_profile_is_refused_too(self, tmp_path, monkeypatch):
        """The administrator who sets up is often another one than the server's user."""
        (tmp_path / "other" / ".ssh").mkdir(parents=True)
        monkeypatch.setattr(ws, "_profiles", lambda: [tmp_path / "other"])
        assert "profile" in ws.refused_folder(tmp_path) and "keys" in ws.refused_folder(tmp_path / "other" / ".ssh")

    def test_every_profile_of_the_machine_is_known(self):
        assert os.path.normcase(Path.home()) in map(os.path.normcase, ws._profiles()[1:])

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
            monkeypatch.setattr(ws, name, lambda *a, _name=name, **k: calls.append((_name, *a, *(["again"] * k.get("again", 0)))))
        monkeypatch.setattr(ws, "account_sid", lambda name: "S-1-5-21-9-9-9-500" if name == "server" else
                            f"S-1-5-21-9-9-9-{sum(map(ord, name))}")
        monkeypatch.setattr(ws, "_user_sid", ws.account_sid)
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
        monkeypatch.setattr(ws, "set_entries", lambda state, path, *a, **k: closed(path))
        state = ws.set_up(str(root / "alpha"), [str(root / "shared")], [], "server")
        assert all(project.ready for project in state.projects)
        monkeypatch.setattr(Path, "exists", exists)
        left = ws.remove(str(root / "beta"))
        assert [(project.number, project.ready) for project in left.projects] == [(1, True)]
        assert "LEFT: error 5" in capsys.readouterr().out

    def test_the_state_is_saved_while_a_command_reads_it(self, machine):
        """Windows does not replace a file somebody has open; setup broke off there."""
        _, state = machine
        reader = (ws.state_dir() / "state.json").open(encoding="utf-8")
        with pytest.raises(PermissionError):
            os.replace(ws.state_dir() / "state.json", ws.state_dir() / "other")
        threading.Timer(0.03, reader.close).start()
        state.version += 1
        state.save()
        assert ws.load_state().version == state.version

    def test_a_state_that_does_not_save_is_no_folders_fault(self, machine, calls, monkeypatch):
        """It went as LEFT, and the entries were set without the state naming them."""
        root, _ = machine
        monkeypatch.setattr(ws, "_look_through", lambda *a: monkeypatch.setattr(ws.State, "save", full))

        def full(state):
            raise OSError("disk full")
        with pytest.raises(OSError, match="disk full"):
            ws.set_up(str(root / "beta"), [], [], "server")
        assert "set_entries" not in [name for name, *_ in calls]

    def test_a_python_that_does_not_run_from_a_copy_is_not_taken(self, machine, monkeypatch):
        import subprocess
        _, state = machine
        monkeypatch.setattr(ws, "_own_folder", lambda path, entries: path.mkdir())
        for name in ("copyfile", "copytree"):
            monkeypatch.setattr(ws.shutil, name, lambda *a, **k: None)
        monkeypatch.setattr(ws.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(
            command, 1, stderr="no DLL"))
        with pytest.raises(ws.SandboxSetupError, match="no DLL"):
            ws._install_python(state)
        assert ws.load_state().python == "py-1" and not list(ws.state_dir().glob("py-*"))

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
            if "-not-" in name and name != "scarab-x-not-1":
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
        assert {sid for name, *rest in calls if name == "_end_commands" for sid in rest[0]} >= {
            "S-1-5-21-9-9-9-1001", "S-1-5-21-9-9-9-1003"}

    def test_no_command_runs_while_the_folders_change(self, machine, calls, monkeypatch):
        root, state = machine
        seen = []
        monkeypatch.setattr(ws, "set_entries", lambda *a, **k: seen.append(
            ([p.ready for p in ws.load_state().projects], [sids for name, *rest in calls if name == "_end_commands"
                                                           for sids in rest])))
        ws.set_up(str(root / "alpha"), [str(root / "shared")], [], "server")
        assert seen and all(at == ([False, False], [[ALPHA, state.projects[1].account_sid]]) for at in seen)

    def test_the_rights_of_the_project_are_written_even_where_they_are_right(self, machine, calls):
        """Windows then passes them on, also to what somebody moved into the folder with the rights of another."""
        root, _ = machine
        ws.set_up(str(root / "beta"), [], [], "server")
        assert {str(rest[1]) for name, *rest in calls if name == "set_entries" and rest[-1] == "again"} == {
            str(root / "beta")}

    def test_the_folders_above_the_state_are_mended_by_every_setup(self, machine, calls):
        """Closed by hand they keep the server out as well."""
        root, _ = machine
        ws.set_up(str(root / "beta"), [], [], "server")
        mended = {rest[0]: rest[1] for name, *rest in calls if name == "_own_folder"}
        assert ws._sid_of(mended[ws.state_dir().parent]) == ws._sid_of(mended[ws.state_dir().parent.parent]) == "S-1-5-11"

    def test_what_a_project_gives_up_or_gets_anew_is_looked_through_again(self, machine, calls, monkeypatch):
        """What it made in the folder it gave up stayed its own; so did all in a project whose setup broke off."""
        root, state = machine
        state.projects[1].writable = [str(root / "shared")]
        state.looked = [str(root / name) for name in ("alpha", "shared", "beta")]
        state.save()
        with monkeypatch.context() as patch:
            patch.setattr(ws, "_install_python", lambda state: pytest.fail("broke off", pytrace=False))
            with pytest.raises(pytest.fail.Exception):
                ws.set_up(str(root / "beta"), [], [], "server")
        assert ws.load_state().looked == [str(root / "alpha")]
        ws.remove(str(root / "alpha"))
        assert ws.load_state().looked == []

    def test_a_folder_that_stays_an_accounts_stops_its_project(self, machine, calls, monkeypatch):
        root, _ = machine
        monkeypatch.setattr(ws, "_look_through", lambda state, say: [str(root / "shared")])
        assert [project.ready for project in ws.set_up(str(root / "beta"), [], [], "server").projects] == [False, True]

    def test_a_folder_that_now_leads_elsewhere_gets_no_rights(self, machine, calls, capsys):
        import _winapi
        root, _ = machine
        (root / "shared").rmdir()
        _winapi.CreateJunction(str(root / "loose"), str(root / "shared"))
        state = ws.set_up(str(root / "beta"), [], [], "server")
        assert "LEFT ALONE" in capsys.readouterr().out
        assert [project.ready for project in state.projects] == [False, True], "a folder of its own is not as set up"
        assert str(root / "shared") not in {str(rest[1]) for name, *rest in calls if name == "set_entries"}

    def test_the_accounts_may_not_sign_in_and_are_shut_out_of_each_others_folders(self, machine, calls):
        root, _ = machine
        state = ws.set_up(str(root / "beta"), [], [], "server")
        assert ("_deny_logons", state.group_sid, True) in calls
        members = {rest[0]: rest[1] for name, *rest in calls if name == "_set_members"}
        assert members["scarab-x"] == ["scarab-x-1", "scarab-x-2"], "whom the private places are closed to"
        shut_out = {folder: members[group] for folder, (group, _) in state.shut_out.items()}
        assert shut_out == {str(root / "alpha"): ["scarab-x-2"], str(root / "shared"): ["scarab-x-2"],
                            str(root / "beta"): ["scarab-x-1"]}

    def test_the_private_places_are_closed_at_every_setup(self, machine, calls):
        root, state = machine
        state.private = {}
        state.save()
        ws.set_up(str(root / "beta"), [], [], "server")
        closed = [rest[2] for name, *rest in calls if name == "set_entries" and rest[1] == str(root / "config")]
        assert closed and closed[0][0].startswith("(D;OINPIO;FA;;;")

    def test_a_setup_under_another_configuration_leaves_the_others_places_closed(self, machine, calls, monkeypatch):
        root, state = machine
        gone = str(root / "gone.env")   # a file that is no more: nothing to keep closed
        state.private = {str(root / "loose"): True, gone: False}
        state.save()
        ws.set_up(str(root / "beta"), [], [], "server")
        assert set(ws.load_state().private) == {str(root / "loose"), str(root / "config")}

    def test_only_the_server_reads_the_passwords(self, machine, calls):
        root, state = machine
        ws.keys_dir().mkdir()
        replace(state, last=2).save()
        ws.set_up(str(root / "loose"), [], [], "server")
        entries = [rest[1] for name, *rest in calls if name == "_own_folder" and rest[0] == ws.keys_dir()]
        assert entries and all([ws._sid_of(ace) for ace in ws._aces(entry)] == [state.server_sid] for entry in entries)

    def test_the_folders_above_the_state_are_only_read_by_others(self, machine, monkeypatch):
        made = []
        monkeypatch.setattr(ws, "_own_folder", lambda path, entries: made.append(entries))
        monkeypatch.setattr(ws, "account_sid", lambda name: "S-1-5-21-9-9-9-500")
        monkeypatch.setattr(ws.State, "save", lambda self: None)
        monkeypatch.setenv("ProgramData", str(machine[0] / "fresh"))
        ws._begin("server", "S-1-5-21-9-9-9-500", lambda line: None)
        assert [ws._writers_beside_administrators(f"D:P{entries}") for entries in made] == [(False, [])] * 3

    def test_nobody_but_an_administrator_writes_the_sandboxs_python(self, machine, monkeypatch):
        import subprocess
        made = []
        monkeypatch.setattr(ws, "_own_folder", lambda path, entries: (path.mkdir(), made.append(entries)))
        for name in ("copyfile", "copytree"):
            monkeypatch.setattr(ws.shutil, name, lambda *a, **k: None)
        monkeypatch.setattr(ws.subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, 0))
        ws._install_python(machine[1])
        assert [ws._writers_beside_administrators(f"D:P{entries}") for entries in made] == [(False, [])]

    def test_a_home_is_its_projects_alone(self, machine, monkeypatch):
        _, state = machine
        made = {}
        monkeypatch.setattr(ws, "_own_folder", lambda path, entries: (
            path.mkdir(parents=True, exist_ok=True), made.update({path: entries})))
        monkeypatch.setattr(ws.shutil, "which", lambda name: None)
        ws._make_home(state, state.projects[0])
        entries = made[ws.state_dir() / "home" / "1.new"]
        assert {ws._sid_of(ace) for ace in ws._aces(entries)} == {ALPHA, f"{PREFIX}-1001", state.server_sid}

    def test_a_folder_nobody_can_change_stops_only_its_project(self, machine, calls, monkeypatch, capsys):
        root, _ = machine

        def closed(path):
            if Path(path) == root / "beta":
                raise ws.SandboxSetupError("error 5")
            return "D:"
        monkeypatch.setattr(ws, "read_dacl", closed)
        state = ws.set_up(str(root / "alpha"), [str(root / "shared")], [], "server")
        assert [(project.number, project.ready) for project in state.projects] == [(1, True), (2, False)]
        assert "LEFT: error 5" in capsys.readouterr().out
        left = ws.remove(str(root / "beta"))
        assert left.projects[0].ready and left.released == [str(root / "beta")], "the next run tries again"
        with pytest.raises(ws.SandboxSetupError, match="is removed, but its entries stayed on .*beta"):
            ws.remove(None)
        assert not ws.state_dir().exists()

    def test_a_private_place_nobody_can_close_stops_all(self, machine, calls, monkeypatch):
        root, _ = machine

        def closed(path):
            if Path(path) == root / "config":
                raise ws.SandboxSetupError("error 5")
            return "D:"
        monkeypatch.setattr(ws, "read_dacl", closed)
        with pytest.raises(ws.SandboxSetupError, match="error 5"):
            ws.set_up(str(root / "alpha"), [], [], "server")
        assert not any(project.ready for project in ws.load_state().projects)

    def test_a_folder_on_the_way_is_let_go_with_the_project(self, machine, calls):
        root, state = machine
        inner = root / "alpha" / "customers" / "beta"
        inner.mkdir(parents=True)
        ws.keys_dir().mkdir()
        replace(state, last=2).save()
        assert ws.set_up(str(inner), [], [], "server").ways == [str(inner.parent)]
        calls.clear()
        assert ws.remove(str(inner)).ways == []
        assert [list(rest[2]) for name, *rest in calls if name == "set_entries" and rest[1] == str(inner.parent)] == [[]]

    def test_a_project_whose_account_is_gone_is_made_anew(self, machine, calls, monkeypatch, capsys):
        """Deleted by hand, or by a removal that broke off: setting the members of its groups then fails for good."""
        root, state = machine
        ws.keys_dir().mkdir()
        replace(state, last=2).save()
        monkeypatch.setattr(ws, "_is_gone", lambda project: project.number in (1, 2))
        assert any("scarab-x-1 or its password is gone" in line for line in ws.problems(state))
        after = ws.set_up(str(root / "beta"), [], [], "server")
        assert [(project.number, project.root, project.ready) for project in after.projects] == [
            (3, str(root / "beta"), True)]
        assert {"S-1-5-21-9-9-9-1001", "S-1-5-21-9-9-9-1002"} <= set(after.retired)
        assert f"Set it up again: {state.projects[0].setup}" in capsys.readouterr().out

    def test_a_group_that_is_gone_is_made_again(self, machine, calls):
        root, _ = machine
        after = ws.set_up(str(root / "beta"), [], [], "server")
        assert ("_add_group", "scarab-x") in [call[:2] for call in calls]
        assert after.group_sid != "S-1-5-21-9-9-9-600" and "S-1-5-21-9-9-9-600" in after.retired
        assert ("_deny_logons", "S-1-5-21-9-9-9-600", False) in calls, "the policy named it for good"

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


class TestLookingThrough:
    """What an account may still open in a folder it is shut out of. Only the writing is stood in for."""

    SERVER, ALPHAS, BETAS = "S-1-5-21-9-9-9-500", ALPHA, "S-1-5-21-9-9-9-1002"

    @pytest.fixture
    def rights(self, machine, monkeypatch):
        """Path -> its owner and entries; all others are the server's and inherit."""
        rights: dict[str, str] = {}
        real = ws.read_security

        def name(path):
            return str(path).removeprefix("\\\\?\\")

        def read(path, part, itself=False):
            assert real(path, part, itself)  # there, and readable so
            owner, _, dacl = rights.get(name(path), f"O:{self.SERVER}D:AI(A;ID;FA;;;BA)").partition("D:")
            return {1: owner, 4: f"D:{dacl}", 5: f"{owner}D:{dacl}"}[part]

        def write(path, sddl, information, itself=False):
            from agent_system.utils.path_sandbox import is_link
            assert itself or information & 1 == 0 and not is_link(path), "through a link"
            owner, _, dacl = read(path, 5, True).partition("D:")
            new_owner, _, new = sddl.partition("D:")
            rights[name(path)] = f"{new_owner if information & 1 else owner}D:{new if information & 4 else dacl}"
            if information & 0x20000000:
                rights["inherits again"] = name(path)
        monkeypatch.setattr(ws, "read_security", read)
        monkeypatch.setattr(ws, "_write_security", write)
        return rights

    def _look(self, state, said=None):
        return ws._look_through(state, (said if said is not None else []).append)

    def test_what_another_projects_command_made_becomes_the_servers(self, machine, rights):
        """An owner may always change the rights of a file, also those that shut it out."""
        root, state = machine
        for name in ("theirs", "own", "persons"):
            (root / "beta" / name).write_text("x", encoding="utf-8")
        rights.update({str(root / "beta" / "theirs"): f"O:{self.ALPHAS}D:AI(A;ID;FA;;;BA)",
                       str(root / "beta" / "own"): f"O:{self.BETAS}D:AI(A;ID;FA;;;BA)",
                       str(root / "beta" / "persons"): "O:BAD:AI(A;ID;FA;;;BA)"})
        self._look(state)
        assert [rights[str(root / "beta" / name)][2:].partition("D:")[0] for name in ("theirs", "own", "persons")] == [
            self.SERVER, self.BETAS, "BA"]

    @pytest.mark.parametrize("sid, stays", [
        (ALPHA, False), (f"{PREFIX}-1001", False), (f"{PREFIX}-1", False), ("S-1-5-21-9-9-9-600", False),
        (BETAS, True), (f"{PREFIX}-1002", True), (SERVER, True), ("S-1-5-21-7-7-7-1007", True)])
    def test_an_entry_that_lets_another_account_in_goes(self, machine, rights, sid, stays):
        """Set on the file itself it comes before the inherited one that shuts the account out."""
        root, state = machine
        (root / "beta" / "file").write_text("x", encoding="utf-8")
        given = f"(D;;SD;;;{ALPHA})(A;;FA;;;{sid})(A;ID;FA;;;BA)"
        rights[str(root / "beta" / "file")] = f"O:{self.SERVER}D:AI{given}"
        self._look(state)
        left = rights[str(root / "beta" / "file")].partition("D:AI")[2]
        assert left == (given if stays else given.replace(f"(A;;FA;;;{sid})", ""))

    def test_a_project_that_was_alone_is_looked_through_with_the_second(self, machine, rights):
        root, state = machine
        for folder in ("alpha", "beta"):
            (root / folder / "open").write_text("x", encoding="utf-8")
            rights[str(root / folder / "open")] = f"O:{self.SERVER}D:AI(A;;FR;;;WD)"
        said: list[str] = []
        self._look(state, said)
        assert {str(root / "alpha"), str(root / "beta")} <= {line.removeprefix("looking through ") for line in said}
        assert sum(line.startswith("OPEN") for line in said) == 2
        said.clear()
        self._look(state, said)
        assert not said, "once"

    def test_neither_a_projects_folder_nor_one_on_the_way_to_it_is_an_accounts(self, machine, rights):
        """Its owner takes the entry off that keeps it from being moved away, and puts another in its place."""
        root, state = machine
        inner = root / "alpha" / "customers" / "beta"
        inner.mkdir(parents=True)
        state.projects.append(ws.Project(3, str(inner), [], [], "scarab-x-3", "S-1-5-21-9-9-9-1003"))
        (inner / "file").write_text("x", encoding="utf-8")
        rights.update({str(folder): f"O:{ALPHA}D:AI" for folder in (inner, inner.parent, root / "alpha", root / "alpha" / "inner")})
        rights[str(inner / "file")] = "O:S-1-5-21-9-9-9-1003D:AI"
        self._look(state)
        assert rights[str(inner / "file")] == "O:S-1-5-21-9-9-9-1003D:AI", "no other project's, though it lies in one"
        assert not any("customers\\beta" in path for path in ws._everything_in(str(root), [str(inner).upper()], print))
        assert [rights[str(folder)][2:].partition("D:")[0] for folder in (
            inner, inner.parent, root / "alpha", root / "alpha" / "inner")] == [self.SERVER] * 3 + [ALPHA]

    def test_a_link_is_changed_itself_and_not_followed(self, machine, rights):
        """icacls went through a junction and made all behind it the server's."""
        import _winapi
        root, state = machine
        (root / "loose" / "file").write_text("x", encoding="utf-8")
        _winapi.CreateJunction(str(root / "loose"), str(root / "beta" / "link"))
        _winapi.CreateJunction(str(root / "beta"), str(root / "beta" / "round"))
        rights.update({str(root / path): f"O:{ALPHA}D:AI" for path in ("loose", "loose/file", "beta/link", "beta/link/file")})
        self._look(state)
        assert {path for path, value in rights.items() if value.startswith(f"O:{self.SERVER}D")} == {
            str(root / "beta" / "link")}

    def test_what_cannot_be_changed_is_named_and_looked_at_again(self, machine, rights, monkeypatch):
        root, state = machine
        (root / "alpha" / "file").write_text("x", encoding="utf-8")
        rights[str(root / "alpha" / "file")] = f"O:{self.BETAS}D:AI"

        def closed(path, *_, **__):
            raise ws.SandboxSetupError(f"could not change the rights of {path}: error 5")
        monkeypatch.setattr(ws, "_write_security", closed)
        said: list[str] = []
        self._look(state, said)
        assert any(line.startswith("LEFT: 1 ") and str(root / "alpha" / "file") in line for line in said)
        assert state.looked == [str(root / "shared"), str(root / "beta")]
        assert ws.not_looked_through(state) == [str(root / "alpha")]
        rights[str(root / "beta")] = f"O:{ALPHA}D:AI"
        assert self._look(state) == [str(root / "beta")]

    def test_a_folder_that_does_not_list_is_named(self, machine, rights, monkeypatch):
        root, state = machine
        (root / "beta" / "closed").mkdir()
        scandir, used = os.scandir, []

        def closed(path):
            if str(path).endswith("closed"):
                raise PermissionError(5, "denied", str(path))
            return scandir(path)
        monkeypatch.setattr(os, "scandir", closed)
        monkeypatch.setattr(ws, "_use_privileges", lambda *names: used.extend(names))
        said: list[str] = []
        self._look(state, said)
        assert any(line.startswith("LEFT: 1 ") and "closed" in line for line in said)
        assert str(root / "beta") not in state.looked and used == ["SeBackupPrivilege", "SeRestorePrivilege"]

    @pytest.mark.parametrize("name", ["evil.", "deep"])
    def test_a_name_windows_does_not_open_as_written_is_no_way_out(self, machine, rights, name):
        """It counted as gone meanwhile."""
        root, state = machine
        folder = ws._verbatim(str(root / "beta" / (name if name == "evil." else "\\".join(["d" * 60] * 5))))
        os.makedirs(folder)
        try:
            with open(rf"{folder}\file", "w"):
                pass
            rights[f"{folder}\\file".removeprefix("\\\\?\\")] = f"O:{ALPHA}D:AI"
            said: list[str] = []
            self._look(state, said)
            assert [value for path, value in rights.items() if path.endswith("file")] == [f"O:{self.SERVER}D:AI"]
            assert not any(line.startswith("LEFT") for line in said)
        finally:
            shutil.rmtree(ws._verbatim(str(root / "beta")))

    def test_a_file_moved_here_from_another_project_is_this_ones(self, machine, rights):
        """It brings the entry that shuts all others out of there, and the account of that project in."""
        root, state = machine
        (root / "beta" / "moved").write_text("x", encoding="utf-8")
        kept = f"(D;;{ws._WRITES};;;{PREFIX}-2)(A;;FA;;;BA)"
        rights[str(root / "beta" / "moved")] = (
            f"O:{self.SERVER}D:P(D;;FA;;;{state.shut_out[str(root / 'alpha')][1]}){kept}(A;;0x1301bf;;;{ALPHA})")
        self._look(state)
        assert rights[str(root / "beta" / "moved")] == f"O:{self.SERVER}D:P{kept}"
        assert rights["inherits again"] == str(root / "beta" / "moved"), "it stopped, as a file moved here may have"

    @pytest.mark.parametrize("owner, after", [(ALPHA, "D:"), (SERVER, "D:NO_ACCESS_CONTROL")])
    def test_a_file_without_any_list_is_open(self, machine, rights, owner, after):
        root, state = machine
        (root / "beta" / "file").write_text("x", encoding="utf-8")
        rights[str(root / "beta" / "file")] = f"O:{owner}D:NO_ACCESS_CONTROL"
        said: list[str] = []
        self._look(state, said)
        assert rights[str(root / "beta" / "file")] == f"O:{self.SERVER}{after}"
        assert any(line.startswith("OPEN: 1 ") for line in said) == (owner == self.SERVER)

    def test_a_folder_that_leads_elsewhere_or_is_gone_is_passed_over(self, machine, rights):
        import _winapi
        root, state = machine
        (root / "loose" / "file").write_text("x", encoding="utf-8")
        for name in ("shared", "beta"):
            (root / name).rmdir()
        _winapi.CreateJunction(str(root / "loose"), str(root / "shared"))
        rights.update({str(root / "shared"): f"O:{ALPHA}D:AI", str(root / "shared" / "file"): f"O:{self.BETAS}D:AI"})
        given, said = dict(rights), []
        assert self._look(state, said) == [] and rights == given
        assert said == [f"looking through {root / 'alpha'}"] and state.looked == [str(root / "alpha")]

    @pytest.mark.parametrize("itself", [True, False])
    def test_what_windows_is_told_to_write(self, machine, monkeypatch, itself):
        """All but the last call is for real; that one would change rights."""
        import ctypes
        import _winapi
        root, _ = machine
        link = root / "beta" / "link"
        _winapi.CreateJunction(str(root / "loose"), str(link))
        a, k, written, opened = ws._advapi32(), ws._kernel32(), [], []

        def write(at, kind, information, owner, group, dacl, sacl):
            written.append((at, kind, information, ws._text(a.ConvertSidToStringSidW, owner), group, bool(dacl.value), sacl))
            return 0

        class Stub:
            def __init__(self, real, **stood_in):
                self.__dict__.update(stood_in, _real=real)

            def __getattr__(self, name):
                return getattr(self._real, name)
        by_name, by_handle = (write, None) if not itself else (None, write)
        stub = Stub(a, SetNamedSecurityInfoW=by_name, SetSecurityInfo=by_handle)
        monkeypatch.setattr(ws, "_advapi32", lambda: stub)
        monkeypatch.setattr(ws, "_kernel32", lambda: Stub(
            k, CreateFileW=lambda *args: opened.append((args, k.CreateFileW(*args))) or opened[-1][1]))
        ws._write_security(link, f"O:{ALPHA}D:(A;;FA;;;BA)", 5, itself=itself)
        assert written == [(opened[0][1] if itself else str(link), 1, 5, ALPHA, None, True, None)]
        if itself:
            (path, access, share, _, how, flags, _), handle = opened[0]
            # WRITE_OWNER and WRITE_DAC; the link and not what it leads to, a folder too
            assert (path, access & 0xC0000, how, flags & 0x02200000) == (str(link), 0xC0000, 3, 0x02200000)
            assert handle != ctypes.c_void_p(-1).value and share == 7

    def test_a_link_is_read_as_itself(self, tmp_path):
        """For real: its rights, not those of what it leads to."""
        import _winapi
        _winapi.CreateJunction(os.environ["SystemRoot"], str(tmp_path / "link"))
        ours = ws.read_security(tmp_path, 1)
        assert ws.read_security(tmp_path / "link", 1, itself=True) == ours != ws.read_security(os.environ["SystemRoot"], 1)
        with pytest.raises(ws.SandboxSetupError) as gone:
            ws.read_security(tmp_path / "gone", 1, itself=True)
        assert gone.value.code == 2

    def test_a_privilege_is_switched_on(self):
        """One every user holds, switched off. For real, in a process of its own."""
        import subprocess
        import sys
        code = ("import subprocess; from agent_system.utils import windows_sandbox as ws\n"
                "def on(): return subprocess.run(['whoami', '/priv', '/fo', 'csv', '/nh'], capture_output=True).stdout\n"
                "before = on(); ws._use_privileges('SeIncreaseWorkingSetPrivilege', 'SeDebugPrivilege'); print(before != on())")
        env = {**os.environ, "PYTHONPATH": os.pathsep.join(filter(None, sys.path))}
        done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        assert done.stdout.strip() == "True", done.stderr


class TestAccounts:
    def test_the_processes_of_an_account_are_found_and_ended(self, monkeypatch):
        import subprocess
        import sys
        mine = ws._user_sid(os.environ["USERNAME"])
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
        try:
            assert child.pid in ws._processes_of([mine]) and not ws._processes_of(["S-1-5-21-1-2-3-4"])
            # only this one: the account is the one the tests run as
            monkeypatch.setattr(ws, "_processes_of", lambda sids: [child.pid] if child.poll() is None else [])
            used = []
            monkeypatch.setattr(ws, "_use_privileges", lambda *names: used.append(names))
            ws._end_commands(["S-1-5-21-1-2-3-4"])
            assert used == [("SeDebugPrivilege",)]
            assert child.poll() is not None
        finally:
            child.kill()

    def test_the_server_runs_as_a_user(self):
        assert ws._user_sid(os.environ["USERNAME"]).startswith("S-1-")
        with pytest.raises(ws.SandboxSetupError, match="not a user"):
            ws._user_sid("SYSTEM")

    def test_an_account_of_the_sandbox_is_asked_for_on_this_computer(self, monkeypatch):
        """A name alone goes on to the domain: out of reach, removing an account that is gone failed for good."""
        asked = []
        monkeypatch.setattr(ws, "_look_up", lambda name: asked.append(name) or ("S-1-0", 1))
        ws.account_sid("scarab-x-1")
        assert asked[0].upper() == rf"{os.environ['COMPUTERNAME']}\scarab-x-1".upper()

    def test_an_account_that_is_not_there(self, machine, monkeypatch):
        """Asked for real, unlike in the fixture."""
        _, state = machine
        monkeypatch.undo()
        monkeypatch.setattr(ws, "keys_dir", lambda: machine[0])
        assert ws._is_gone(state.projects[0]), "no password"
        (machine[0] / "scarab-x-1").write_text("x", encoding="utf-8")
        assert ws._is_gone(state.projects[0]), "no account"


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
        env = starter.command_environment(given, r"C:\home\1", "scarab-x-1")
        assert env["Path"] == "p" and env["FOO"] == "1"
        assert env["TEMP"] == env["TMP"] == r"C:\home\1\tmp"
        assert env["HOMEDRIVE"] + env["HOMEPATH"] == env["USERPROFILE"] == env["HOME"] == r"C:\home\1"
        assert len({name.upper() for name in env}) == len(env) and "=C:" not in env

    def test_the_command_goes_by_the_accounts_name_not_the_servers(self):
        """Without one, Python's getpass.getuser() fails and %USERNAME% is an empty path component."""
        given = {"UserName": "someone", "USERDOMAIN": "CORP", "ComputerName": "HOST"}
        env = starter.command_environment(given, r"C:\home\1", "scarab-x-1")
        assert (env["USERNAME"], env["USERDOMAIN"]) == ("scarab-x-1", "HOST")
        assert not {"someone", "CORP"} & set(env.values())

    def test_an_environment_too_large_for_the_sign_in_does_not_blame_the_account(self):
        assert "scarab-x-1" in starter._sign_in_failed("scarab-x-1", starter._SIGN_IN_LIMIT)
        too_large = starter._sign_in_failed("scarab-x-1", starter._SIGN_IN_LIMIT + 1)
        assert "environment" in too_large and "scarab-x-1" not in too_large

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

    @pytest.mark.parametrize("ready, released, said", [(True, [], "Done."), (False, [], "are refused"),
                                                       (True, ["C:\\left"], "stayed on C:\\left")])
    def test_what_did_not_go_well_is_said_at_the_end(self, machine, monkeypatch, capsys, ready, released, said):
        """It said Done over a project whose commands are all refused, and a script went on."""
        from agent_system.cli_utils.commands import sandbox
        root, state = machine
        state.projects[1].ready, state.released = ready, released
        monkeypatch.setattr(sandbox, "load_settings", lambda path: None)
        monkeypatch.setattr(ws, "is_administrator", lambda: True)
        for name in ("set_up", "remove"):
            monkeypatch.setattr(ws, name, lambda *a, **k: state)
        monkeypatch.setattr(ws, "not_looked_through", lambda state: [])
        for argv in (["setup", str(root / "beta"), "--yes"], ["remove", str(root / "loose"), "--yes"]):
            assert sandbox.run_sandbox_command(argv) == (said != "Done.")
            shown = "".join(capsys.readouterr())
            assert said in shown and ("Done." in shown) == (said == "Done.")
        state.projects[1].ready, state.released = True, []
        monkeypatch.setattr(ws, "not_looked_through", lambda state: ["C:\\open"])
        assert sandbox.run_sandbox_command(["setup", str(root / "beta"), "--yes"]) == 1
        assert "may open files in C:\\open" in capsys.readouterr().err

    def test_it_asks_before_it_changes(self, machine, monkeypatch):
        root, _ = machine
        monkeypatch.setattr("builtins.input", lambda _: "")
        assert self._run(monkeypatch, "setup", str(root / "loose"), admin=True) == 1
        assert self._run(monkeypatch, "remove", "--all", admin=True) == 1

    def test_setup_and_status_read_the_configuration_named_before_them(self, machine, monkeypatch):
        """It names private places; undoing must work with a broken one too."""
        from agent_system import agent_cli
        monkeypatch.setenv("AGENT_CONFIG_PATH", "")   # --config sets it for the process: taken back after the test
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


def test_delete_does_not_follow_nested_junction(tmp_path, monkeypatch):
    import _winapi
    from agent_system.utils import path_sandbox

    target = tmp_path / "target"
    target.mkdir()
    (target / "keep.txt").write_text("untouched", encoding="utf-8")

    home = tmp_path / "home"
    (home / "sub").mkdir(parents=True)
    junc = home / "sub" / "junc"
    try:
        _winapi.CreateJunction(str(target), str(junc))
    except OSError:
        junc.mkdir(exist_ok=True)
        (junc / "inside.txt").write_text("keep", encoding="utf-8")
        real_is_link = path_sandbox.is_link
        seen = []
        monkeypatch.setattr(
            path_sandbox, "is_link",
            lambda p: True if os.path.normcase((p.path if isinstance(p, os.DirEntry) else str(p)).removeprefix("\\\\?\\")) == os.path.normcase(str(junc)) else real_is_link(p),
        )

        def drop_link(p):
            seen.append(p)
            assert (junc / "inside.txt").read_text(encoding="utf-8") == "keep"
            (junc / "inside.txt").unlink()
            os.rmdir(junc)

        monkeypatch.setattr(path_sandbox, "_remove_link", drop_link)
        ws._delete(home)
        assert not home.exists() and len(seen) == 1
        return

    ws._delete(home)
    assert not home.exists()
    assert (target / "keep.txt").read_text(encoding="utf-8") == "untouched"


def test_private_places_includes_installation_env_and_symlinked_config_target(tmp_path, monkeypatch):
    from agent_system.utils import path_sandbox

    root = tmp_path / "install"
    (root / "config").mkdir(parents=True)
    (root / "data" / "sessions").mkdir(parents=True)
    env_file = root / ".env"
    env_file.write_text("SECRET=1\n", encoding="utf-8")

    external_dir = tmp_path / "ext"
    external_dir.mkdir()
    external_env = external_dir / "real.env"
    external_env.write_text("KEY=secret\n", encoding="utf-8")
    cfg_link = root / "config" / "local.env"
    try:
        os.symlink(external_env, cfg_link)
    except OSError:
        cfg_link = None

    monkeypatch.setattr(path_sandbox, "PROJECT_ROOT", root)
    monkeypatch.setattr(path_sandbox, "private_places", lambda: (
        root / "config", root / "data" / "users.db", (root / "data" / "sessions",)))
    monkeypatch.setattr(path_sandbox, "private_files", lambda: ())
    monkeypatch.setattr(path_sandbox, "handed_on_places", lambda: ((), ()))

    places = ws.private_places()
    assert places.get(os.path.realpath(env_file)) is False
    if cfg_link is not None:
        assert places.get(os.path.realpath(external_env)) is False

    # Symlink to a subdirectory inside config/ (not covered by OINPIO on config/) must also be included
    sub_env = root / "config" / "sub" / "nested.env"
    sub_env.parent.mkdir(parents=True)
    sub_env.write_text("NESTED=1\n", encoding="utf-8")
    monkeypatch.setattr(path_sandbox, "_names_in", lambda p: ["nested_link.env"] if p == root / "config" else [])
    monkeypatch.setattr(path_sandbox, "is_link", lambda p: Path(p) == root / "config" / "nested_link.env")
    real_realpath = os.path.realpath
    monkeypatch.setattr(
        os.path, "realpath",
        lambda p: str(sub_env) if Path(p) == root / "config" / "nested_link.env" else real_realpath(p),
    )
    places2 = ws.private_places()
    assert places2.get(str(sub_env)) is False


def test_file_level_private_entry_is_checked_by_not_closed_and_state_entries(machine, monkeypatch):
    root, state = machine
    env_file = root / ".env"
    env_file.write_text("TOKEN=abc\n", encoding="utf-8")
    state.private[str(env_file)] = False
    assert f"(D;;FA;;;{state.group_sid})" in state.entries(str(env_file))

    monkeypatch.setattr(ws, "private_places", lambda: {str(root / "config"): False, str(env_file): False})
    assert str(env_file) in ws._not_closed(state)

    real_read = ws.read_dacl
    monkeypatch.setattr(ws, "read_dacl", lambda path: real_read(path) + (
        f"(D;;FA;;;{state.group_sid})" if Path(path) == env_file else ""))
    assert ws._not_closed(state) == ""
