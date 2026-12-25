"""safe_git.check_repo_config_includes finds a remote include wherever git would, before git starts."""
import os
import subprocess
from pathlib import Path

import pytest

from agent_system.utils.safe_git import (
    GitRefused, Setting, _config_settings, check_repo_config_includes, repository_commands,
)

REMOTE = "//127.0.0.1/none/evil.cfg"
INCLUDE = f"[include]\n\tpath = {REMOTE}\n"


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    folder = tmp_path / "repo"
    subprocess.run(["git", "init", "-q", str(folder)], check=True)
    return folder


def add(repo: Path, text: str) -> None:
    with (repo / ".git" / "config").open("a", encoding="utf-8", newline="") as config:
        config.write(text)


@pytest.mark.parametrize("text", [
    INCLUDE,
    INCLUDE.replace("\n", "\r\n"),
    f"# a note \\\n{INCLUDE}",
    f'[include]\n\tfoo = "a\u0085[core]"\n\tpath = {REMOTE}\n',
    f'[include] path = "{REMOTE}" ; note\n',
    "[include]\n\tpath = //127.0.0.1/none/\\\nevil.cfg\n",
    f'[includeIf "gitdir:**"]\n\tpath = {REMOTE}\n',
    f'[includeIf \r"gitdir:**"]\n\tpath = {REMOTE}\n',
    f"[include]\n\tpath = {REMOTE}\\",
    f"[include]\n\tpath = :(optional){REMOTE}\n",
], ids=["plain", "crlf", "comment with a backslash", "other line ends", "one line", "continued", "conditional",
        "return before the quote", "backslash at the end", "optional"])
def test_a_remote_include_is_refused_however_it_is_written(repo, text):
    add(repo, text)
    with pytest.raises(GitRefused, match="another machine"):
        check_repo_config_includes(repo)


@pytest.mark.parametrize("named", ["~/more.inc", "more.inc"])
def test_a_remote_include_behind_a_local_one_is_refused(repo, tmp_path, named):
    add(repo, f"[include]\n\tpath = {named}\n")
    place = tmp_path / "home" if named.startswith("~") else repo / ".git"
    (place / "more.inc").write_text(INCLUDE, encoding="utf-8")
    with pytest.raises(GitRefused, match="another machine"):
        check_repo_config_includes(repo)


def test_the_repository_git_settles_on_is_the_one_looked_at(repo):
    """git passes over an empty .git and goes on further up; a bare repository has none."""
    inner = repo / "sub"
    (inner / ".git").mkdir(parents=True)
    bare = repo / "bare"
    subprocess.run(["git", "init", "-q", "--bare", str(bare)], check=True)
    for folder in (inner, bare):
        check_repo_config_includes(folder)

    with (bare / "config").open("a", encoding="utf-8") as config:
        config.write(INCLUDE)
    with pytest.raises(GitRefused):
        check_repo_config_includes(bare)
    check_repo_config_includes(inner)
    add(repo, INCLUDE)
    with pytest.raises(GitRefused):
        check_repo_config_includes(inner)


def test_a_repository_further_up_that_git_does_not_read_is_no_reason(repo):
    inner = repo / "inner"
    subprocess.run(["git", "init", "-q", str(inner)], check=True)
    add(repo, INCLUDE)
    check_repo_config_includes(inner)


def test_a_file_included_by_two_names_is_looked_at_under_both(repo, tmp_path):
    """Its relative includes count from the name it was reached by."""
    git = repo / ".git"
    (git / "a" / "real").mkdir(parents=True)
    (git / "b").mkdir()
    (git / "a" / "real" / "x.inc").write_text("[include]\n\tpath = ../next.inc\n", encoding="utf-8")
    (git / "a" / "next.inc").write_text("", encoding="utf-8")
    (git / "b" / "next.inc").write_text(INCLUDE, encoding="utf-8")
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(git / "a" / "real"), str(git / "b" / "link"))
        add(repo, "[include]\n\tpath = a/real/x.inc\n\tpath = b/link/x.inc\n")
        with pytest.raises(GitRefused, match="another machine"):
            check_repo_config_includes(repo)


@pytest.mark.parametrize("value, refused", [("//host/share/x", True), (":(optional)//host/share/x", True),
                                            (":(optional)local.ignore", False)])
def test_an_ignore_file_on_another_machine_is_switched_off(value, refused):
    found = repository_commands([Setting("local", "core.excludesfile", value)])
    assert bool(found) is refused


def test_remote_outside_refuses_unc_under_posix_root():
    """On Linux base.anchor is '/' -- posixpath.commonpath(['//host/share/x', '/']) == '/',
    which must not treat a UNC path as lying inside the local POSIX root."""
    from agent_system.utils.path_sandbox import remote_outside

    assert remote_outside(REMOTE, Path("/tmp/repo/.git"), [Path("/")]) is True
    assert remote_outside("//host/share/repo/sub.cfg", Path("/tmp"), [Path("//host/share/repo")]) is False
    assert remote_outside("//other/share/repo/sub.cfg", Path("/tmp"), [Path("//host/share/repo")]) is True


def test_the_settings_are_read_as_git_reads_them(tmp_path):
    text = ('[core]\n\tbare = false # no \\\n[Remote "Or\\"igin"]\n\tURL = "a  b" c  ; note\n\tprune\n'
            '\tfetch = x\\\ny\\tz\n[a.B]\nk=1\n[user] name = \\"q\\"\n')
    file = tmp_path / "config"
    file.write_text(text, encoding="utf-8", newline="")
    listed = subprocess.run(["git", "config", "--file", str(file), "--list", "-z"], capture_output=True, check=True)
    expected = [tuple(entry.split("\n", 1)) for entry in listed.stdout.decode().split("\0") if "\n" in entry]
    assert len(expected) == 5, "fixture: git reads the file"
    assert list(_config_settings(text)) == expected
