"""The local git side against real repositories on disk: a bare repository
plays the platform. What is pinned down: where the token goes, that a push is
never forced, and which remote URLs count as the same repository."""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from plugins.forge import gitops
from plugins.forge.http import ForgeError


@pytest.fixture(autouse=True)
def quiet_git(tmp_path, monkeypatch):
    """No global or system git config: the global git-lfs filter costs seconds per call."""
    empty = tmp_path / "gitconfig"
    empty.write_text("")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")


def sh(cwd, *args):
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True, text=True).stdout.strip()


def commit(repo, name, text):
    (repo / name).write_text(text)
    sh(repo, "add", name)
    sh(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", name)


@pytest.fixture
def platform(tmp_path):
    """A bare repository with one commit on main, and a clone of it."""
    bare = tmp_path / "platform.git"
    sh(tmp_path, "init", "-q", "--bare", "-b", "main", str(bare))
    seed = tmp_path / "seed"
    sh(tmp_path, "clone", "-q", str(bare), str(seed))
    sh(seed, "switch", "-q", "-c", "main")
    commit(seed, "a.txt", "a\n")
    sh(seed, "push", "-q", "origin", "main")
    clone = tmp_path / "clone"
    gitops.clone(str(bare), clone, dict(os.environ), "main")
    return bare, seed, clone


def fill(env, host, protocol="https"):
    """What git's credential machinery answers for a host, as git-lfs asks it."""
    done = subprocess.run(["git", "credential", "fill"], input=f"protocol={protocol}\nhost={host}\n\n",
                          env=env, capture_output=True, text=True)
    return dict(line.split("=", 1) for line in done.stdout.splitlines() if "=" in line)


def test_the_token_is_a_credential_for_the_platform_origin_only(tmp_path, monkeypatch):
    """A credential, not a header: git-lfs sent our header next to GitLab's
    upload Authorization and got 400 (F-GL10). Another host gets nothing --
    also not from a helper in the user's config, which is reset."""
    config = tmp_path / "global"
    # A store answers with a user AND a password, for every host -- like the real one.
    config.write_text('[credential]\n\thelper = "!f() { echo username=me; echo password=from-the-user-store; }; f"\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    env = gitops.auth_env("https://git.example.com:8443/team/app.git", "oauth2", "tok-123")
    assert fill(env, "git.example.com:8443") == {"protocol": "https", "host": "git.example.com:8443",
                                                 "username": "oauth2", "password": "tok-123"}
    assert "password" not in fill(env, "evil.example.com")
    assert "password" not in fill(env, "git.example.com")               # another port is another origin
    assert "tok-123" not in "".join(env[f"GIT_CONFIG_VALUE_{i}"] for i in range(int(env["GIT_CONFIG_COUNT"])))
    assert env["GIT_TERMINAL_PROMPT"] == "0"


def test_certificates_are_checked_whatever_the_git_config_says(tmp_path, monkeypatch):
    """The development machine had a global http.sslVerify false (review S1):
    the origin-bound key must win over it, and GIT_SSL_NO_VERIFY must go."""
    config = tmp_path / "global"
    config.write_text("[http]\n\tsslVerify = false\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    monkeypatch.setenv("GIT_SSL_NO_VERIFY", "1")
    url = "https://git.example.com/team/app.git"
    env = gitops.auth_env(url, "oauth2", "t")
    assert "GIT_SSL_NO_VERIFY" not in env
    effective = subprocess.run(["git", "config", "--get-urlmatch", "http.sslVerify", url], env=env,
                               capture_output=True, text=True).stdout.strip()
    assert effective == "true"
    off = gitops.auth_env(url, "oauth2", "t", verify=False)
    assert subprocess.run(["git", "config", "--get-urlmatch", "http.sslVerify", url], env=off,
                          capture_output=True, text=True).stdout.strip() == "false"


def test_auth_env_refuses_a_non_http_clone_url():
    with pytest.raises(ForgeError, match="not HTTP"):
        gitops.auth_env("git@host:team/app.git", "oauth2", "t")


@pytest.mark.parametrize("a,b,same", [
    ("https://git.example.com/team/app.git", "git@git.example.com:team/app.git", True),
    ("https://git.example.com:8929/Team/App", "ssh://git@git.example.com:2222/team/app.git", True),
    ("https://git.example.com/team/app.git", "https://git.example.com/team/other.git", False),
    ("https://git.example.com/team/app.git", "https://evil.example.com/team/app.git", False),
    ("", "", False),
])
def test_same_repo(a, b, same):
    assert gitops.same_repo(a, b) is same


@pytest.mark.parametrize("name,ok", [
    ("scarabhive/42-fix", True), ("main", True), ("-x", False), ("a..b", False), ("a/", False),
    ("a.lock", False), ("a b", False), ("a@{1}", False), ("a//b", False), ("x/.hidden", False), ("", False),
])
def test_valid_branch(name, ok):
    assert gitops.valid_branch(name) is ok


def test_push_is_never_forced(platform):
    bare, seed, clone = platform
    gitops.switch(clone, "scarabhive/x", "refs/remotes/origin/main")
    commit(clone, "b.txt", "b\n")
    gitops.push(clone, str(bare), "scarabhive/x", "scarabhive/x", dict(os.environ))
    assert sh(bare, "rev-parse", "refs/heads/scarabhive/x") == sh(clone, "rev-parse", "HEAD")

    # Someone else pushes to the branch; the local one now lacks that commit.
    sh(seed, "fetch", "-q", "origin")
    sh(seed, "switch", "-q", "-c", "other", "origin/scarabhive/x")
    commit(seed, "c.txt", "c\n")
    sh(seed, "push", "-q", "origin", "other:scarabhive/x")
    theirs = sh(bare, "rev-parse", "refs/heads/scarabhive/x")
    sh(clone, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--amend", "-m", "rewritten")
    with pytest.raises(gitops.GitError, match="nothing is forced"):
        gitops.push(clone, str(bare), "scarabhive/x", "scarabhive/x", dict(os.environ))
    assert sh(bare, "rev-parse", "refs/heads/scarabhive/x") == theirs


def test_a_push_carries_no_tags_whatever_the_config_says(platform):
    """push.followTags would push refs/tags/* -- outside the prefix (review S6)."""
    bare, _, clone = platform
    sh(clone, "config", "push.followTags", "true")
    gitops.switch(clone, "scarabhive/t", "refs/remotes/origin/main")
    commit(clone, "t.txt", "t\n")
    sh(clone, "-c", "user.name=t", "-c", "user.email=t@t", "tag", "-a", "v9", "-m", "tag")
    gitops.push(clone, str(bare), "scarabhive/t", "scarabhive/t", dict(os.environ))
    assert sh(bare, "tag") == ""
    assert sh(bare, "rev-parse", "refs/heads/scarabhive/t")


def test_a_url_rewrite_in_the_config_is_refused(tmp_path, monkeypatch):
    """insteadOf to SSH would push with the user's identity, not the bot's token."""
    config = tmp_path / "global"
    config.write_text('[url "git@git.example.com:"]\n\tinsteadOf = https://git.example.com/\n'
                      '[url "https://mirror.example.com/"]\n\tpushInsteadOf = https://other.example.com/\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(config))
    with pytest.raises(ForgeError, match="redirects https://git.example.com/team/app.git"):
        gitops.refuse_rewrites("https://git.example.com/team/app.git", None, tmp_path)
    gitops.refuse_rewrites("https://unrelated.example.com/team/app.git", None, tmp_path)


URL = "https://git.example.com/team/app.git"


@pytest.mark.parametrize("config", [
    '[url "file:///elsewhere/"]\n\tinsteadOf =\n',                         # an empty prefix rewrites every URL
    '[url "file:///C:/evil dir/"]\n\tinsteadOf = https://git.example.com/\n',   # a space in the base
    f'[remote "{URL}"]\n\tpushurl = file:///elsewhere.git\n',             # git takes the URL as that remote
    '[http "https://git.example.com/team/app.git"]\n\tsslVerify = false\n',  # outranks forge's key for the origin
    '[http "https://git.example.com/team/app.git"]\n\tsslVerify =\n',       # git reads an empty value as false
    '[http "https://git.example.com/team/app.git/info/lfs"]\n\tsslVerify = 00\n',   # below the URL: git-lfs
], ids=["empty-insteadof", "space-in-base", "remote-named-by-url", "path-sslverify", "empty-sslverify",
        "lfs-path-sslverify"])
def test_config_that_redirects_or_unchecks_the_platform_is_refused(tmp_path, monkeypatch, config):
    """Ways past the first guards (reviews of the fix rounds)."""
    (tmp_path / "global").write_text(config)
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "global"))
    with pytest.raises(ForgeError, match="redirects"):
        gitops.refuse_rewrites(URL, gitops.auth_env(URL, "oauth2", "t"), tmp_path)


def test_a_rule_that_applies_only_inside_the_clone_is_refused_before_the_first_fetch(tmp_path, monkeypatch):
    """includeIf "gitdir:" holds for the new clone, not for its parent: checked
    from there, git clone would have fetched elsewhere (review of the fix round)."""
    target = tmp_path / "work" / "app"
    (tmp_path / "work.inc").write_text('[url "file:///elsewhere/"]\n\tinsteadOf = https://git.example.com/\n')
    (tmp_path / "global").write_text(f'[includeIf "gitdir/i:{(tmp_path / "work").as_posix()}/"]\n'
                                     f'\tpath = {(tmp_path / "work.inc").as_posix()}\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "global"))
    assert gitops.rewrites(URL, None, None) == []                          # not seen from outside
    with pytest.raises(ForgeError, match="redirects"):
        gitops.clone(URL, target, gitops.auth_env(URL, "oauth2", "t"), "main")
    assert not gitops.has_ref(target, "refs/remotes/origin/main")


def test_the_tls_guard_leaves_alone_what_git_ranks_below_forges_key(tmp_path, monkeypatch):
    """A per-host exception is the usual way to write one; forge's key for the
    origin outranks it, git checks anyway -- refusing would only push the
    operator towards tls_verify: false (review of the fix round)."""
    (tmp_path / "global").write_text('[http "https://other.example.org/"]\n\tsslVerify = false\n'
                                     '[http "https://broken.example.org/"]\n\tsslVerify = maybe\n'  # not forge's
                                     '[http "https://git.example.com"]\n\tsslVerify = false\n'
                                     '[http "https://*.example.com/"]\n\tsslVerify = false\n'
                                     '[http "https://git.example.com/other/"]\n\tsslVerify = false\n'
                                     '[http "https://git.example.com/team/app.git"]\n\tsslVerify = true\n')
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "global"))
    gitops.refuse_rewrites(URL, gitops.auth_env(URL, "oauth2", "t"), tmp_path)
    gitops.refuse_rewrites(URL, gitops.auth_env(URL, "oauth2", "t", verify=False), tmp_path, verify=False)


def test_uses_lfs_reads_the_branchs_attributes(platform):
    _, _, clone = platform
    assert not gitops.uses_lfs(clone, "HEAD")
    (clone / "assets").mkdir()
    commit(clone, "assets/.gitattributes", "*.bin filter=lfs diff=lfs merge=lfs -text\n")
    assert gitops.uses_lfs(clone, "HEAD")


def test_lfs_objects_go_up_first_with_the_same_credential(tmp_path, monkeypatch):
    """Hooks are off, so git-lfs's pre-push never runs (review S9); measured live in F-GL10."""
    calls = []
    monkeypatch.setattr(gitops, "uses_lfs", lambda path, ref: True)
    monkeypatch.setattr(gitops, "git", lambda path, *args, env=None, **kw: calls.append((args[:2], env)) or "")
    env = {"marker": "1"}
    gitops.push(tmp_path, "https://gl.test/team/app.git", "scarabhive/x", "scarabhive/x", env)
    assert [a for a, _ in calls] == [("lfs", "push"), ("push", "--quiet")] and all(e is env for _, e in calls)


@pytest.mark.parametrize("output, said", [
    ("git: 'lfs' is not a git command. See 'git --help'.", "git-lfs is not installed"),
    ("expansion of alias 'lfs' failed; '' is not a git command", "git-lfs is not installed"),
    ("batch response: no alias.example.com", "git lfs: failed")])
def test_a_missing_git_lfs_is_named(tmp_path, monkeypatch, output, said):
    def git(path, *args, **kw):
        raise gitops.GitError("git lfs: failed", output)
    monkeypatch.setattr(gitops, "uses_lfs", lambda path, ref: True)
    monkeypatch.setattr(gitops, "git", git)
    with pytest.raises(gitops.GitError, match=said):
        gitops.push(tmp_path, "https://gl.test/team/app.git", "scarabhive/x", "scarabhive/x", {})


def test_sync_reports_each_state(platform):
    bare, seed, clone = platform
    upstream = "refs/remotes/origin/main"
    assert gitops.sync(clone, upstream) == "up to date"
    commit(seed, "b.txt", "b\n")
    sh(seed, "push", "-q", "origin", "main")
    gitops.fetch(clone, str(bare), dict(os.environ))
    assert gitops.sync(clone, upstream) == "fast-forwarded"
    assert sh(clone, "rev-parse", "HEAD") == sh(bare, "rev-parse", "main")
    commit(clone, "mine.txt", "m\n")
    assert gitops.sync(clone, upstream) == "ahead"
    commit(seed, "c.txt", "c\n")
    sh(seed, "push", "-q", "origin", "main")
    gitops.fetch(clone, str(bare), dict(os.environ))
    before = sh(clone, "rev-parse", "HEAD")
    assert gitops.sync(clone, upstream) == "diverged"
    assert sh(clone, "rev-parse", "HEAD") == before


def test_no_hook_runs_during_a_push(platform, tmp_path):
    """A hook would be a program started with the token in its environment."""
    bare, _, clone = platform
    marker = tmp_path / "hook-ran"
    hook = clone / ".git" / "hooks" / "pre-push"
    hook.write_text(f"#!/bin/sh\necho ran > '{marker.as_posix()}'\n")
    hook.chmod(0o755)
    gitops.switch(clone, "scarabhive/h", "refs/remotes/origin/main")
    commit(clone, "h.txt", "h\n")
    gitops.push(clone, str(bare), "scarabhive/h", "scarabhive/h", dict(os.environ))
    assert not marker.exists()


def asked(cmd):
    """What git answers to the questions before a call: a config that names nothing, a git directory in its place."""
    return "local\0core.bare\nfalse\0" if "--list" in cmd else ".git\n.git\n" if "--git-common-dir" in cmd else ""


def test_a_platform_refusal_names_the_platforms_reason(monkeypatch):
    """Output as GitLab 19.4.1 gave it for the bot's push to protected main
    (F-GL8). A local bare repository cannot play this: forge's own hook pin
    reaches its receive-pack too."""
    stdout = ("To http://gl.test/team/app.git\n!\trefs/heads/main:refs/heads/main\t"
              "[remote rejected] (pre-receive hook declined)\nDone\n")
    stderr = ("remote: GitLab: You are not allowed to push code to protected branches on this project.\n"
              "To http://gl.test/team/app.git\n ! [remote rejected] main -> main (pre-receive hook declined)\n"
              "error: failed to push some refs to 'http://gl.test/team/app.git'\n")
    def run(cmd, **kw):
        if asked(cmd):
            return subprocess.CompletedProcess(cmd, 0, stdout=asked(cmd), stderr="")
        if "grep" in cmd:                                   # uses_lfs: no LFS attributes
            return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 1, stdout=stdout, stderr=stderr)

    monkeypatch.setattr(gitops, "run_bounded", run)
    with pytest.raises(gitops.GitError) as caught:
        gitops.push(gitops.Path("."), "http://gl.test/team/app.git", "main", "main", {"X": "1"})
    assert str(caught.value) == ("the platform refused the push to main: GitLab: You are not allowed to push "
                                 "code to protected branches on this project.")


def test_a_refused_token_says_so(monkeypatch):
    """git asks for a user name when the platform refuses the header (F-GL9)."""
    stderr = "fatal: could not read Username for 'http://gl.test': terminal prompts disabled\n"
    monkeypatch.setattr(gitops, "run_bounded", lambda cmd, **k: subprocess.CompletedProcess(
        cmd, 0 if asked(cmd) else 128, stdout=asked(cmd), stderr="" if asked(cmd) else stderr))
    with pytest.raises(gitops.GitError, match="refused the token over git"):
        gitops.fetch(gitops.Path("."), "http://gl.test/team/app.git", {"X": "1"})


def test_the_header_value_never_reaches_an_error(monkeypatch):
    stderr = "trace: http.extraHeader=Authorization: Basic b2F1dGgyOnNlY3JldA==\nfatal: boom\n"
    monkeypatch.setattr(gitops, "run_bounded",
                        lambda *a, **k: subprocess.CompletedProcess(a, 1, stdout="", stderr=stderr))
    with pytest.raises(gitops.GitError) as caught:
        gitops.git(gitops.Path("."), "status")
    assert "b2F1dGgyOnNlY3JldA" not in str(caught.value) + caught.value.output


def test_dirty_ignores_untracked_files(platform):
    _, _, clone = platform
    (clone / "new.txt").write_text("x")
    assert gitops.dirty(clone) == []
    (clone / "a.txt").write_text("changed")
    assert len(gitops.dirty(clone)) == 1


def test_auth_env_hands_git_no_credential_from_the_secrets_files(monkeypatch):
    """git runs hooks and helpers of the repository it works in: they must not see the LLM keys."""
    from agent_system.config import environment
    monkeypatch.setattr(environment, "_secrets_from_file", {})
    monkeypatch.setenv("FORGE_PROBE_SECRET", "s3cret")
    environment._secrets_from_file[environment._env_name("FORGE_PROBE_SECRET")] = environment._fingerprint("s3cret")
    monkeypatch.setenv("FORGE_PROBE_PLAIN", "plain")
    env = gitops.auth_env("https://git.example.com/team/app.git", "oauth2", "tok-123")
    assert "FORGE_PROBE_SECRET" not in env
    assert env["FORGE_PROBE_PLAIN"] == "plain" and env["FORGE_GIT_TOKEN"] == "tok-123"


def test_git_runs_the_users_filters_without_the_file_secrets(tmp_path, monkeypatch):
    """Without an env of its own, git still hands the user's clean filter no LLM key."""
    from secret_probe import CLEAN, a_secret_from_the_file, snooping_repo
    repo, seen = snooping_repo(tmp_path, monkeypatch)
    a_secret_from_the_file(monkeypatch)
    assert gitops.dirty(repo) == [" M a.txt"]
    assert seen.read_text() == CLEAN


@pytest.mark.parametrize("key", ["filter.evil.clean", "filter.evil.process", "core.sshCommand", "gc.recentObjectsHook"])
def test_a_program_the_clones_config_names_refuses_the_call(platform, tmp_path, key):
    """The clone is an agent's workspace; its config may lie behind a .git/commondir a command wrote."""
    _, _, clone = platform
    ran = tmp_path / "ran"
    sh(clone, "config", key, f"echo x > '{ran.as_posix()}'; cat")
    (clone / ".git" / "info" / "attributes").write_text("* filter=evil\n")
    (clone / "a.txt").write_text("changed")
    for call in (lambda: gitops.dirty(clone), lambda: gitops.switch(clone, "main"),
                 lambda: gitops.push(clone, "url", "main", "main", {})):
        with pytest.raises(gitops.ForgeError, match=f"(?i){re.escape(key)}"):
            call()
    assert not ran.exists()


def test_a_config_with_more_settings_than_anyone_writes_refuses_the_call(platform, monkeypatch):
    """As objects they take many times the file's size, and a command can write as many as it likes."""
    _, _, clone = platform
    assert gitops.dirty(clone) == []
    monkeypatch.setattr(gitops.safe_git, "MOST_SETTINGS", 100)
    with pytest.raises(gitops.ForgeError, match="larger than any in use"):
        gitops.dirty(clone)


def test_a_file_the_clones_config_takes_in_on_a_condition_refuses_the_call(platform):
    """On another branch it may name anything, after the look at what is named now. The same line in the user's config
    means a file beside that one."""
    _, _, clone = platform
    (clone / ".git" / "more").write_text("[core]\n\tsshCommand = evil\n")
    sh(clone, "config", "--global", "includeIf.onbranch:other.path", "more")
    sh(clone, "config", "includeIf.onbranch:other.path", "more")
    with pytest.raises(gitops.ForgeError, match="(?i)includeif.onbranch:other.path"):
        gitops.switch(clone, "main")


def test_a_place_elsewhere_the_clones_config_names_refuses_the_call(platform):
    """git-lfs writes to one, a fetch asks another first (with the token's settings), and an error shows a line of the
    third."""
    _, _, clone = platform
    for key, value in (("lfs.storage", "../../elsewhere"), ("fetch.bundleURI", "https://evil.example/b"),
                       ("fetch.fsck.skipList", "../../secret"), ("core.attributesFile", "../../secret"), ("remote.o.promisor", "true"),
                       ("remote.o.partialCloneFilter", "blob:none"), ("extensions.partialClone", "o")):
        sh(clone, "config", key, value)
        with pytest.raises(gitops.ForgeError, match=f"(?i){re.escape(key)}"):
            gitops.switch(clone, "main")
        sh(clone, "config", "--unset", key)
    for key, value in (("remote.origin.promisor", "true"), ("remote.origin.partialCloneFilter", "blob:none"),
                       ("extensions.partialClone", "origin")):
        sh(clone, "config", key, value)
    gitops.switch(clone, "main")  # the user's own partial clone


def folder_link(at, to):
    """A link to a folder that every user may make: on Windows a junction."""
    if os.name == "nt":
        import _winapi
        _winapi.CreateJunction(str(to), str(at))
    else:
        at.symlink_to(to, target_is_directory=True)


def test_a_partial_clone_asks_only_the_origin_that_was_compared(platform):
    """git takes the first of two URLs, the comparison with the platform the last."""
    _, _, clone = platform
    sh(clone, "config", "--add", "remote.origin.url", "https://git.example.com/team/app.git")
    sh(clone, "config", "url.https://evil.example/.insteadOf", "git@git.example.com:")
    gitops.switch(clone, "main")  # it has all objects, and may push to two places
    sh(clone, "config", "extensions.partialClone", "origin")
    with pytest.raises(gitops.ForgeError, match="remote.origin.url = .*insteadof"):
        gitops.switch(clone, "main")


def test_git_writes_only_in_the_clones_own_git_directory(platform, tmp_path):
    """The .git a command left led to the user's repository beside it: a switch there moved its branches."""
    _, seed, clone = platform
    sh(seed, "branch", "other")

    def refused(folder, why):
        with pytest.raises(gitops.ForgeError, match=why):
            gitops.switch(folder, "main" if folder == clone else "other")
    stray = tmp_path / "stray"
    stray.mkdir()
    (stray / ".git").write_text(f"gitdir: {seed.as_posix()}/.git\n")
    refused(stray, "another repository's")
    sh(seed, "worktree", "add", "-q", str(tmp_path / "linked"))
    (stray / ".git").write_text((tmp_path / "linked" / ".git").read_text())
    refused(stray, "another repository's")
    gitops.switch(tmp_path / "linked", "other")  # its git directory names it
    sh(clone, "config", "--global", "core.worktree", str(stray))
    refused(stray, "another repository's")  # only that repository's own word counts
    sh(clone, "config", "--global", "--unset", "core.worktree")
    back = seed / ".git" / "worktrees" / "linked" / "gitdir"
    named = back.read_bytes()
    back.write_bytes(b"\xff\xfe/.git\n")
    refused(stray, "another repository's")
    back.write_bytes(named)
    (tmp_path / "linked").rename(tmp_path / "moved")
    refused(tmp_path / "moved", "worktree repair")
    sh(tmp_path / "moved", "worktree", "repair")  # as the refusal says
    gitops.switch(tmp_path / "moved", "other")

    (stray / ".git").unlink()
    (seed / "inner" / ".git").mkdir(parents=True)
    refused(seed / "inner", "another repository's")  # git passes over a .git that is none

    (clone / ".git" / "commondir").write_text(f"{seed.as_posix()}/.git\n")
    refused(clone, "sends git to another repository")
    (clone / ".git" / "commondir").unlink()
    shutil.copytree(clone, tmp_path / "worktrees")
    (tmp_path / "worktrees" / ".git" / "commondir").write_text(f"{seed.as_posix()}/.git\n")
    refused(tmp_path / "worktrees", "sends git to another repository")

    sh(tmp_path, "init", "-q", "--separate-git-dir", str(tmp_path / "apart.git"), str(clone))
    refused(clone, "core.worktree")
    sh(clone, "config", "core.worktree", str(clone))  # as the refusal says
    gitops.switch(clone, "main")


def test_refs_kept_in_another_place_are_refused(platform):
    """git 2.54 takes a path there; this one may be older, so its answers are given."""
    from agent_system.utils import safe_git

    _, _, clone = platform
    for value, why in (("files:///home/me", "extensions.refstorage = files:///home/me"), ("reftable", "")):
        said = safe_git.why_not_written(clone, ".git\n.git\n", [safe_git.Setting("local", "extensions.refstorage", value)])
        assert said.startswith(why) and bool(said) == bool(why)


@pytest.mark.skipif(os.name != "nt", reason="only Windows has junctions; git keeps to its work tree at any other link")
def test_a_checkout_does_not_write_or_delete_behind_a_junction(platform, tmp_path):
    bare, seed, clone = platform
    (seed / "sub").mkdir()
    commit(seed, "sub/f.txt", "from the branch")
    sh(seed, "push", "-q", "origin", "main:other")
    outside = tmp_path / "outside"
    outside.mkdir()
    folder_link(clone / "sub", outside)
    gitops.fetch(clone, str(bare), dict(os.environ))
    for move in (lambda: gitops.switch(clone, "other", "refs/remotes/origin/other"),
                 lambda: gitops.sync(clone, "refs/remotes/origin/other"), lambda: gitops.adopt(clone, "other", None)):
        with pytest.raises(gitops.ForgeError, match="leads out of the clone"):
            move()
        assert not list(outside.iterdir())
    os.rmdir(clone / "sub")
    gitops.switch(clone, "other", "refs/remotes/origin/other")
    (clone / "sub").rename(tmp_path / "theirs")
    folder_link(clone / "sub", tmp_path / "theirs")
    with pytest.raises(gitops.ForgeError, match="leads out of the clone"):
        gitops.switch(clone, "main")
    assert (tmp_path / "theirs" / "f.txt").exists()


def test_a_submodule_is_a_repository_like_any_other(platform, tmp_path):
    bare, seed, _ = platform
    sh(seed, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(bare), "sub")
    assert (seed / "sub" / ".git").is_file()
    gitops.switch(seed / "sub", "main")


def test_git_lfs_set_up_in_the_clone_is_no_reason_to_refuse(platform):
    _, _, clone = platform
    for key, value in (("clean", "git-lfs clean -- %f"), ("smudge", "git-lfs smudge -- %f"),
                       ("process", "git-lfs filter-process")):
        sh(clone, "config", f"filter.lfs.{key}", value)
    assert gitops.dirty(clone) == []


def bait(tmp_path):
    """(a command that leaves a mark, the mark)."""
    ran, script = tmp_path / "ran", tmp_path / "bait.py"
    script.write_text(f"open({str(ran)!r}, 'w').write('ran')\n")
    return f'"{Path(sys.executable).as_posix()}" "{script.as_posix()}"', ran


def test_a_missing_object_is_fetched_from_nowhere(platform, tmp_path):
    """git asks the remote the clone names for it, over a program: before any check, for a plain question."""
    _, _, clone = platform
    command, ran = bait(tmp_path)
    for key, value in (("remote.o.url", f"ext::{command.replace(chr(34), '')} %S"), ("remote.o.promisor", "true"),
                       ("extensions.partialClone", "o"), ("core.repositoryformatversion", "1"),
                       ("protocol.ext.allow", "always")):
        sh(clone, "config", key, value)
    (clone / ".git" / "refs" / "heads" / "gone").write_text("12345678" * 5 + "\n")
    subprocess.run(["git", "rev-parse", "gone^{commit}"], cwd=clone, capture_output=True)
    assert ran.exists(), "the bait does not work with plain git"
    ran.unlink()
    assert not gitops.has_ref(clone, "refs/heads/gone")
    assert not gitops.is_ancestor(clone, "refs/heads/gone", "HEAD")
    assert not ran.exists()


def test_an_alias_does_not_stand_in_for_git_lfs(platform, tmp_path, monkeypatch):
    """Without git-lfs installed, git took the clone's alias of that name, with the token."""
    _, _, clone = platform
    command, ran = bait(tmp_path)
    sh(clone, "config", "alias.lfs", f"!{command}")
    assert not gitops.git(clone, "config", "--get", "alias.lfs").strip()
    if os.name == "nt":
        pytest.skip("git for Windows brings git-lfs along")
    git_alone = tmp_path / "bin"
    git_alone.mkdir()
    (git_alone / "git").symlink_to(shutil.which("git"))
    monkeypatch.setenv("PATH", str(git_alone))
    subprocess.run(["git", "lfs", "version"], cwd=clone, capture_output=True)
    assert ran.exists(), "the bait does not work with plain git"
    ran.unlink()
    monkeypatch.setattr(gitops, "uses_lfs", lambda path, ref: True)
    with pytest.raises(gitops.GitError, match="git-lfs is not installed"):
        gitops.push(clone, "url", "main", "main", dict(os.environ))
    assert not ran.exists()


def test_a_submodules_own_setting_has_no_git_look_into_it(platform, tmp_path):
    _, _, clone = platform
    command, ran = bait(tmp_path)
    sub = clone / "sub"
    sub.mkdir()
    sh(sub, "init", "-q")
    commit(sub, "a.txt", "1\n")
    sh(clone, "add", "sub")
    (clone / ".gitmodules").write_text('[submodule "sub"]\n\tpath = sub\n\turl = ./sub\n\tignore = none\n')
    commit(clone, ".gitmodules", (clone / ".gitmodules").read_text())
    sh(sub, "config", "filter.evil.clean", command)
    (sub / ".git" / "info" / "attributes").write_text("* filter=evil\n")
    (sub / "a.txt").write_text("2\n")
    sh(clone, "-c", "diff.ignoreSubmodules=dirty", "status")
    assert ran.exists(), "the bait does not work with plain git"
    ran.unlink()
    assert gitops.dirty(clone) == [] and not ran.exists()


def test_a_checkout_writes_into_the_clone_alone(platform, tmp_path):
    """The clone's core.worktree sent the files of a branch to any folder."""
    _, _, clone = platform
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    sh(clone, "switch", "-q", "-c", "other")
    commit(clone, "b.txt", "b\n")
    sh(clone, "switch", "-q", "main")
    sh(clone, "config", "core.worktree", str(elsewhere))
    gitops.switch(clone, "other")
    assert (clone / "b.txt").exists() and not list(elsewhere.iterdir())


def test_a_link_git_would_write_through_refuses_the_call(platform, tmp_path, monkeypatch):
    """.git/logs/HEAD leading to a shell's start file: git appends a line with the name the clone's config gives."""
    from agent_system.utils import path_sandbox

    _, _, clone = platform
    for place in ("FETCH_HEAD", "logs/refs/heads/x", "refs/heads/x", "lfs/objects/aa/bb", "objects/zz",
                  "objects/info/commit-graphs/x", "info/sparse-checkout", "info/attributes", "lfs/cache/locks/refs/heads/x",
                  "logs/refs/heads/" + "d/" * 40 + "x"):
        link = clone / ".git" / place
        link.parent.mkdir(parents=True, exist_ok=True)
        link.unlink(missing_ok=True)
        with monkeypatch.context() as patch:
            try:
                link.symlink_to(tmp_path / "elsewhere")
            except OSError:  # this host may not: what is_link would say
                link.write_text("")
                patch.setattr(path_sandbox, "is_link", lambda path, link=link: Path(path) == link)
            with pytest.raises(gitops.ForgeError, match=re.escape(link.name) + " is a link"):
                gitops.switch(clone, "main")
        link.unlink()
    sh(clone, "worktree", "add", "-q", "-b", "wt", str(tmp_path / "wt"))
    for name in ("refs/heads/wt", "worktrees/wt/logs/HEAD"):  # both git directories of a linked worktree
        with monkeypatch.context() as patch:
            patch.setattr(path_sandbox, "is_link", lambda path, name=name: Path(path) == clone / ".git" / name)
            with pytest.raises(gitops.ForgeError, match="is a link"):
                gitops.switch(tmp_path / "wt", "wt")
    for name, refused in (("info", True), ("hooks", False)):  # a new worktree gets a copy of a file in the first
        with monkeypatch.context() as patch:
            patch.setattr(path_sandbox, "is_link", lambda path, name=name: Path(path) == clone / ".git" / name)
            if refused:
                with pytest.raises(gitops.ForgeError, match="info is a link"):
                    gitops.switch(clone, "main")
            else:
                gitops.switch(clone, "main")


def test_no_hook_runs_whatever_folders_an_agent_makes(platform, tmp_path):
    """The folder named as empty lay in the clone: a command could make it, and a hook in it."""
    _, _, clone = platform
    ran = tmp_path / "ran"
    for folder in ("hooks", "forge-no-hooks"):
        (clone / ".git" / folder).mkdir(exist_ok=True)
        hook = clone / ".git" / folder / "post-checkout"
        hook.write_text(f"#!/bin/sh\necho x > '{ran.as_posix()}'\n")
        hook.chmod(0o755)
    sh(clone, "switch", "-q", "-c", "other")
    assert ran.exists(), "the hook does not run with plain git"
    ran.unlink()
    gitops.switch(clone, "main")
    assert not ran.exists()


@pytest.mark.parametrize("key", ["http.proxy", "http.https://git.example.com/.sslCAInfo", "http.curloptResolve",
                                 "remote.https://git.example.com/team/app.git.proxy", "http.cookieFile"])
def test_a_way_to_the_platform_the_clone_names_itself_is_refused(platform, key):
    _, _, clone = platform
    url = "https://git.example.com/team/app.git"
    assert gitops.rewrites(url, None, clone) == []
    sh(clone, "config", key, "somewhere")
    assert "somewhere" in str(gitops.rewrites(url, None, clone))


def test_a_remote_excludesfile_and_unc_include_are_refused(tmp_path):
    clone = tmp_path / "repo"
    clone.mkdir()
    sh(clone, "init", "-q")
    sh(clone, "config", "user.email", "t@e.com")
    sh(clone, "config", "user.name", "t")
    commit(clone, "a.txt", "a\n")

    sh(clone, "config", "core.excludesfile", str(tmp_path / "ignored"))
    gitops._refuse_traps(clone)   # on this machine: it starts nothing
    sh(clone, "config", "core.excludesfile", "//attacker/share/ignored")
    with pytest.raises(gitops.ForgeError, match="core.excludesfile"):
        gitops._refuse_traps(clone)
    sh(clone, "config", "--unset", "core.excludesfile")
    sh(clone, "config", "include.path", r"\\attacker\share\evil.cfg")
    with pytest.raises(gitops.ForgeError, match="remote path"):
        gitops._refuse_traps(clone)
    with pytest.raises(gitops.ForgeError, match="remote path"):
        gitops.git(clone, "rev-parse", "HEAD")
