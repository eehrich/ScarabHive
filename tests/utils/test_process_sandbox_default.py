"""The default a terminal gets without a sandbox mode, and WSL interop, which no cage holds.

``processes.sandbox: auto`` confines where the host can and otherwise runs the
command unconfined while saying what is missing -- a default that refused
every command would leave Windows and most containers without a terminal.
A mode the configuration names is never downgraded.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from agent_system.config.settings import load_settings
from agent_system.utils import sandbox_bwrap, sandbox_core
from agent_system.utils import process_sandbox as ps
from agent_system.utils.process_sandbox import ProcessSandbox, configured_default, default_mode


@pytest.fixture
def linux_with(monkeypatch):
    """A Linux host whose backend probe found *backend* (None: nothing usable, for *problem*)."""
    def install(backend, problem=""):
        monkeypatch.setattr(ps, "_host", lambda: "linux")
        monkeypatch.setattr(ps, "_select_backend", lambda: backend)
        monkeypatch.setattr(sandbox_core, "_backend_problem", problem)
    return install


class TestDefaultMode:
    def test_auto_confines_where_a_full_backend_holds(self, linux_with):
        linux_with(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap"))
        assert default_mode("auto") == ("workspace-write", "")

    def test_auto_without_a_backend_runs_unconfined_and_names_what_is_missing(self, linux_with):
        linux_with(None, "bwrap is not installed (looked for /usr/bin/bwrap); install bubblewrap")
        mode, missing = default_mode("auto")
        assert mode == "danger-full-access"
        assert "bwrap is not installed" in missing and "processes.sandbox: off" in missing

    def test_auto_on_macos_runs_unconfined_and_says_so(self, monkeypatch):
        monkeypatch.setattr(ps, "_host", lambda: "macos")
        monkeypatch.setattr(ps, "_select_backend", lambda: pytest.fail("no probe where the default does not confine"))
        mode, missing = default_mode("auto")
        assert mode == "danger-full-access" and "macOS" in missing

    def test_auto_on_windows_confines_only_once_it_was_set_up(self, monkeypatch, tmp_path):
        monkeypatch.setattr(ps, "_host", lambda: "windows")
        monkeypatch.setenv("ProgramData", str(tmp_path))
        ps.reset_backend_cache()
        mode, missing = default_mode("auto")
        assert mode == "danger-full-access" and "optional" in missing and "agent-cli sandbox setup" in missing
        monkeypatch.setattr(ps, "_select_backend", lambda: object())
        assert default_mode("auto") == ("workspace-write", "")
        ps.reset_backend_cache()

    def test_off_is_unconfined_without_a_word(self, linux_with):
        linux_with(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap"))
        assert default_mode("off") == ("danger-full-access", "")

    def test_an_unknown_setting_does_not_load(self):
        with pytest.raises(ValueError, match="processes.sandbox"):
            default_mode("of")


class TestFromConfig:
    def test_a_block_without_a_mode_takes_the_default(self, linux_with, tmp_path):
        linux_with(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap"))
        sandbox = ProcessSandbox.from_config({"workspace_root": str(tmp_path)}, base=tmp_path, default="auto")
        assert (sandbox.mode, sandbox.unconfined_because) == ("workspace-write", "")

    def test_the_default_that_cannot_confine_carries_what_is_missing(self, linux_with, tmp_path):
        linux_with(None, "bwrap is not installed")
        sandbox = ProcessSandbox.from_config(None, base=tmp_path, default="auto")
        assert sandbox.mode == "danger-full-access"
        assert "bwrap is not installed" in sandbox.unconfined_because

    def test_a_named_mode_is_not_the_default(self, linux_with, tmp_path):
        linux_with(None, "bwrap is not installed")
        sandbox = ProcessSandbox.from_config({"mode": "danger-full-access"}, base=tmp_path, default="auto")
        assert (sandbox.mode, sandbox.unconfined_because) == ("danger-full-access", "")

    def test_readable_roots_without_a_mode_ask_for_confinement_even_when_the_default_is_off(self, tmp_path):
        sandbox = ProcessSandbox.from_config({"readable_roots": ["docs"]}, base=tmp_path, default="off")
        assert sandbox.mode == "workspace-write"

    def test_a_named_confining_mode_is_kept_where_no_backend_holds(self, linux_with, tmp_path):
        """Never downgraded: no backend means the command is refused, not run unconfined."""
        linux_with(None, "bwrap is not installed")
        sandbox = ProcessSandbox.from_config({"mode": "workspace-write"}, base=tmp_path, default="off")
        assert (sandbox.mode, sandbox.unconfined_because) == ("workspace-write", "")
        with pytest.raises(sandbox_core.SandboxUnavailable):
            sandbox.confine(["true"])

    @pytest.mark.parametrize("setting, mode", [("off", "danger-full-access"), ("auto", "workspace-write")])
    def test_without_a_default_the_installation_config_decides(self, linux_with, monkeypatch, tmp_path,
                                                                setting, mode):
        linux_with(sandbox_bwrap._Bubblewrap("/usr/bin/bwrap"))
        monkeypatch.setattr(ps, "configured_default", lambda: setting)
        assert ProcessSandbox.from_config(None, base=tmp_path).mode == mode


class TestConfiguredDefault:
    def write(self, folder: Path, master: str, local: str | None = None) -> Path:
        (folder / "config.yaml").write_text(master, encoding="utf-8")
        if local is not None:
            (folder / "local.yaml").write_text(local, encoding="utf-8")
        return folder / "config.yaml"

    def test_unset_is_auto(self, tmp_path):
        assert configured_default(self.write(tmp_path, "processes:\n  memory_limit_gb: 20\n")) == "auto"

    def test_the_master_sets_it(self, tmp_path):
        assert configured_default(self.write(tmp_path, "processes:\n  sandbox: 'off'\n")) == "off"

    def test_local_yaml_wins_over_the_master(self, tmp_path):
        path = self.write(tmp_path, "processes:\n  sandbox: 'off'\n", "processes:\n  sandbox: auto\n")
        assert configured_default(path) == "auto"

    def test_an_include_cannot_turn_it_off(self, tmp_path):
        (tmp_path / "plugin.yaml").write_text("processes:\n  sandbox: 'off'\n", encoding="utf-8")
        assert configured_default(self.write(tmp_path, "includes: [plugin.yaml]\n")) == "auto"

    def test_a_config_that_does_not_read_keeps_the_stricter_default(self, tmp_path):
        assert configured_default(tmp_path / "missing.yaml") == "auto"

    @pytest.mark.parametrize("written, setting", [("off", "off"), ("on", "auto")])
    def test_an_unquoted_yaml_boolean_reads_as_the_setting(self, tmp_path, written, setting):
        """YAML 1.1 reads off/on as booleans; the hint itself says to write processes.sandbox: off."""
        path = self.write(tmp_path, f"processes:\n  sandbox: {written}\n")
        assert configured_default(path) == setting
        assert load_settings(str(path)).processes.sandbox == setting

    def test_the_loaded_config_shows_what_an_include_cannot_set(self, tmp_path):
        (tmp_path / "plugin.yaml").write_text("processes:\n  sandbox: 'off'\n  memory_limit_gb: 3\n",
                                              encoding="utf-8")
        processes = load_settings(str(self.write(tmp_path, "includes: [plugin.yaml]\n"))).processes
        assert (processes.sandbox, processes.memory_limit_gb) == ("auto", 3)

    def test_an_eval_suites_layer_cannot_set_it_either(self, tmp_path, monkeypatch):
        """The suite's runs read configured_default (master and local.yaml), so the model must not differ."""
        from agent_system.config import layers
        monkeypatch.setattr(layers, "process_layer", {"processes": {"sandbox": "off", "memory_limit_gb": 3}})
        path = self.write(tmp_path, "processes:\n  memory_limit_gb: 20\n")
        processes = load_settings(str(path)).processes
        assert (processes.sandbox, processes.memory_limit_gb) == ("auto", 3)
        assert configured_default(path) == "auto"

    def test_the_include_schema_does_not_offer_it(self):
        import json
        part = json.loads((Path(__file__).parents[2] / "schemas" / "config-part.schema.json").read_text("utf-8"))
        processes = part["$defs"]["ProcessesConfig"]["properties"]
        assert "memory_limit_gb" in processes and "sandbox" not in processes


class TestWslInterop:
    def kernel(self, tmp_path, monkeypatch, release: str, handlers: dict[str, str] | None):
        (tmp_path / "osrelease").write_text(release, encoding="utf-8")
        binfmt = tmp_path / "binfmt_misc"
        binfmt.mkdir()
        if handlers is not None:  # None: binfmt_misc not mounted, the folder empty
            (binfmt / "status").write_text("enabled\n", encoding="utf-8")
            (binfmt / "register").write_text("", encoding="utf-8")
            for name, text in handlers.items():
                (binfmt / name).write_text(text, encoding="utf-8")
        monkeypatch.setattr(sandbox_bwrap, "_OSRELEASE", tmp_path / "osrelease")
        monkeypatch.setattr(sandbox_bwrap, "_BINFMT_MISC", binfmt)

    INTEROP = "enabled\ninterpreter /init\nflags: PF\noffset 0\nmagic 4d5a\n"

    def test_interop_on_is_named_with_the_way_out(self, tmp_path, monkeypatch):
        self.kernel(tmp_path, monkeypatch, "6.18.58.1-microsoft-standard-WSL2", {"WSLInterop": self.INTEROP})
        assert "[interop] enabled=false" in sandbox_bwrap._wsl_interop()

    def test_a_disabled_handler_is_not_interop(self, tmp_path, monkeypatch):
        self.kernel(tmp_path, monkeypatch, "6.18.58.1-microsoft-standard-WSL2",
                    {"WSLInterop": self.INTEROP.replace("enabled", "disabled", 1)})
        assert sandbox_bwrap._wsl_interop() == ""

    def test_wsl_without_the_handler_is_not_interop(self, tmp_path, monkeypatch):
        self.kernel(tmp_path, monkeypatch, "6.18.58.1-microsoft-standard-WSL2", {})
        assert sandbox_bwrap._wsl_interop() == ""

    def test_wsl_whose_handlers_cannot_be_seen_counts_as_interop(self, tmp_path, monkeypatch):
        self.kernel(tmp_path, monkeypatch, "6.18.58.1-microsoft-standard-WSL2", None)
        assert sandbox_bwrap._wsl_interop()

    def test_an_ordinary_kernel_is_not_wsl(self, tmp_path, monkeypatch):
        self.kernel(tmp_path, monkeypatch, "6.8.0-49-generic", None)
        assert sandbox_bwrap._wsl_interop() == ""

    def test_interop_on_leaves_no_backend(self, monkeypatch):
        """Before bwrap is even looked for: the probe would pass, and the cage would not hold."""
        monkeypatch.setattr(sandbox_core, "_backend_problem", "")  # restored afterwards; the probe sets it
        monkeypatch.setattr(sandbox_bwrap, "_wsl_interop", lambda: "this is WSL with Windows interop on")
        monkeypatch.setattr(sandbox_bwrap, "_BWRAP_PLACES", ())  # past the check, the probe would name a missing bwrap
        assert sandbox_bwrap._probe_bubblewrap() is None
        assert sandbox_core._backend_problem == "this is WSL with Windows interop on"
