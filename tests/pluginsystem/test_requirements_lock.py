"""requirements/lock.txt pins what an installation needs, and everything that installs uses it.

A dependency added to a plugin.toml, core.txt or an extra and not locked would be installed at whatever version is
newest that day; a pin outside the range asked for would stop pip. Both fail here, for every supported Python and
platform.
"""
import importlib.util
import re
from pathlib import Path

import pytest
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[2]
FIX = "run: python scripts/lock_requirements.py"

PLATFORMS = [
    {"sys_platform": "win32", "os_name": "nt", "platform_system": "Windows", "platform_machine": "AMD64"},
    {"sys_platform": "linux", "os_name": "posix", "platform_system": "Linux", "platform_machine": "x86_64"},
    {"sys_platform": "darwin", "os_name": "posix", "platform_system": "Darwin", "platform_machine": "arm64"},
    {"sys_platform": "darwin", "os_name": "posix", "platform_system": "Darwin", "platform_machine": "x86_64"},
]
ENVIRONMENTS = [
    {"python_version": version, "python_full_version": f"{version}.0", "implementation_name": "cpython",
     "platform_python_implementation": "CPython", "extra": "", **platform}
    for version in ("3.12", "3.13", "3.14") for platform in PLATFORMS]


def _script():
    spec = importlib.util.spec_from_file_location("lock_requirements", ROOT / "scripts" / "lock_requirements.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _requirements(lines) -> list[Requirement]:
    bare = (line.split(" #", 1)[0].strip() for line in lines)
    return [Requirement(line) for line in bare if line and not line.startswith(("#", "-"))]


def _read(path: Path) -> list[Requirement]:
    return _requirements(path.read_text(encoding="utf-8").splitlines())


def test_every_needed_package_is_pinned_once_at_a_fitting_version():
    script = _script()
    pins = _read(script.OUT_FILE)
    assert pins
    for pin in pins:
        assert [spec.operator for spec in pin.specifier] == ["=="], f"{pin} is no pin; {FIX}"
    asked = [(name, req) for name in script.INPUTS for req in _read(ROOT / name)]
    asked += [("pyproject.toml", req) for req in _requirements(script.extra_requirements())]
    asked += [("PLATFORM_LIMITS", req) for req in _requirements(script.PLATFORM_LIMITS)]
    problems = set()
    for env in ENVIRONMENTS:
        where = f"Python {env['python_version']} on {env['sys_platform']} {env['platform_machine']}"
        here: dict[str, list[str]] = {}
        for pin in pins:
            if pin.marker is None or pin.marker.evaluate(env):
                here.setdefault(canonicalize_name(pin.name), []).append(next(iter(pin.specifier)).version)
        problems |= {f"{where}: {name} is pinned {len(found)} times" for name, found in here.items() if len(found) > 1}
        for source, req in asked:
            if req.marker is not None and not req.marker.evaluate(env):
                continue
            found = here.get(canonicalize_name(req.name))
            if not found:
                problems.add(f"{where}: {source} asks for {req}, which is not in the lock")
            elif not req.specifier.contains(found[0], prereleases=True):
                problems.add(f"{where}: {source} asks for {req}, the lock has {found[0]}")
    assert not problems, "\n".join([*sorted(problems), FIX])


@pytest.mark.parametrize("path", ["install.sh", "install.ps1", "Dockerfile", ".github/workflows/ci.yml"])
def test_whatever_installs_takes_the_lock(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    code = "\n".join(line for line in text.splitlines() if not line.lstrip().startswith("#"))
    assert re.search(r"requirements/lock\.txt", code), f"{path} installs without requirements/lock.txt"


def test_the_script_keeps_the_pins_and_a_failed_run_leaves_the_lock(tmp_path, monkeypatch):
    script = _script()
    lock = tmp_path / "requirements" / "lock.txt"
    lock.parent.mkdir()
    lock.write_text("old==1.0\n", encoding="utf-8")
    ran, answer = [], {"rc": 0}

    def compile_(command, cwd):
        out = Path(command[command.index("-o") + 1])
        ran.append((command, out.read_text(encoding="utf-8")))
        out.write_text("new==2.0\n", encoding="utf-8")
        return type("Done", (), {"returncode": answer["rc"]})()

    monkeypatch.setattr(script, "OUT_FILE", lock)
    monkeypatch.setattr(script.shutil, "which", lambda name: "uv")
    monkeypatch.setattr(script.subprocess, "run", compile_)
    monkeypatch.setattr(script, "_project", lambda: {
        "requires-python": ">=3.12,<3.15", "optional-dependencies": {"dev": ["a"], "test": ["b"], "gpu": ["c"]}})
    monkeypatch.setattr(script, "ROOT", tmp_path)

    assert script.main(["urllib3"]) == 0
    command, given = ran[0]
    assert given == "old==1.0\n"  # uv keeps the pins it finds in the output file
    assert "--universal" in command and command[command.index("--python-version") + 1] == "3.12"
    assert command[command.index("--upgrade-package") + 1] == "urllib3" and "--upgrade" not in command
    assert lock.read_text(encoding="utf-8") == script.HEADER + "new==2.0\n"

    answer["rc"] = 1
    lock.write_text("old==1.0\n", encoding="utf-8")
    assert script.main(["--latest"]) == 1 and "--upgrade" in ran[1][0]
    assert lock.read_text(encoding="utf-8") == "old==1.0\n"
