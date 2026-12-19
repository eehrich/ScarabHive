"""The git worktree a run works in: made, seeded, committed and removed, without the repository's hooks,
and the secret values its files must not carry into a commit."""
from __future__ import annotations

import contextlib
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable, NamedTuple, Optional, Sequence

import yaml

from agent_system.config.settings import _secrets_file_entries, without_file_secrets
from agent_system.utils import proctree as _proctree
from agent_system.utils import yaml_io

# Secret values an excluded file holds: a .env line's value, a YAML key named like one.
_SECRET_KEY = re.compile(r"(?i)secret|password|passwd|token|api[_-]?key|private[_-]?key")


MIN_SECRET_CHARS = 8


class GitError(RuntimeError):
    pass


def git(cwd: Path, *args: str, timeout: float = 120, pinned: Sequence[str] = (), stdin: Optional[str] = None,
        ok: tuple[int, ...] = (0,)) -> str:
    try:
        # No credential from the secrets files: the worktree's filters run in git.
        done = _proctree.run_bounded(["git", *pinned, *args], cwd=cwd, timeout=timeout, input=stdin or "",
                                     env=without_file_secrets())
    except OSError as exc:
        raise GitError(f"git {args[0]}: {exc}") from exc
    except subprocess.TimeoutExpired as exc:
        # subprocess.run kills git alone and then waits for its pipes: a filter
        # or hook git started holds them open, and the timeout bounded nothing.
        raise GitError(f"git {args[0]}: timed out after {timeout:g} s") from exc
    proc, stdout, stderr = done, done.stdout, done.stderr
    if proc.returncode not in ok:
        raise GitError(f"git {args[0]}: {(stderr or stdout).strip()[:300]}")
    return stdout


class Worktree(NamedTuple):
    base: str
    git_dir: str
    hidden: list[str]


def make_worktree(repo: Path, path: Path, branch: str, exclude: Iterable[str]) -> Worktree:
    """A fresh worktree of the repo's HEAD on a new branch. Excluded files are
    taken out of it and hidden from git, so they are neither readable there nor
    committed as deleted (measured 22.09.) -- and so is every other file that
    holds one of the secret values they carry: a key copied into a doc or a
    test would be readable otherwise."""
    quiet = _no_hooks(path)
    base = git(repo, "rev-parse", "HEAD", pinned=quiet).strip()
    path.parent.mkdir(parents=True, exist_ok=True)
    git(repo, "worktree", "add", "-q", "-b", branch, str(path), base, pinned=quiet)
    # Written by git a moment ago; the .git file in the worktree is the run's to rewrite.
    git_dir = git(path, "rev-parse", "--absolute-git-dir", pinned=quiet).strip()
    excluded = {t for rel in exclude for t in git(path, "ls-files", "-z", "--", rel, pinned=quiet).split("\0")
                if t}
    values = set()
    for rel in {*excluded, *exclude}:
        for source in (repo / rel, path / rel):
            values |= secret_values(source)
    hidden = sorted(excluded)
    if values:
        # On stdin, never as arguments: a command line is visible to every process.
        found = git(path, "grep", "-l", "-z", "-I", "-F", "-f", "-", stdin="\n".join(sorted(values)) + "\n",
                    ok=(0, 1), pinned=quiet)
        hidden = sorted(excluded | {f for f in found.split("\0") if f})
    if hidden:
        # One call for all: an excluded folder holds thousands of files, and a git process each took some
        # 50 ms on Windows -- over two minutes for 2700 files (measured 12.11.2026).
        git(path, "update-index", "--skip-worktree", "-z", "--stdin", stdin="\0".join(hidden) + "\0",
            pinned=quiet)
    for tracked in hidden:
        (path / tracked).unlink(missing_ok=True)
    return Worktree(base, git_dir, hidden)


def seed_worktree(repo: Path, path: Path, folders: Iterable[str]) -> None:
    """Untracked folders of the repo copied into a fresh worktree (it holds only what is committed): a
    caller's files for the run to read, set by code only (files a caller hands the run), never by the
    config. The caller keeps them out of git (info/exclude): commit_all's add would take them along."""
    for rel in folders:
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"seed {rel!r}: a folder inside the repository")
        source = repo / rel
        if source.is_dir() and not source.is_symlink():
            shutil.copytree(source, path / rel, dirs_exist_ok=True)


def remove_worktree(repo: Path, path: Path, branch: str) -> None:
    """Takes back what make_worktree made for a run that never started, as far as it got. Only this
    worktree's entry -- `remove --force` drops it even when the folder is gone (measured, git 2.36): a
    repo-wide prune would drop the entries of the owner's own worktrees whose folder is missing just now
    (an unmounted drive). Forced twice: an add that timed out was killed holding its "initializing" lock,
    which one --force does not lift. A remove that ran out of time was killed with the worktree's .git file
    already deleted (on NTFS it deletes in name order): git then refuses the rest ("validation failed"), and
    prune keeps a locked one -- the worktree and then its branch stayed (git's answers measured, the stop
    read off such a leftover, 12.11.2026). Then its own entry goes by hand: the one whose gitdir names this
    folder, which is this run's own, named by its id. The hand path would take a merely locked one too;
    twice forced, git does that itself, and git's internals are touched only where git refuses."""
    try:
        git(repo, "worktree", "remove", "--force", "--force", str(path), pinned=_no_hooks(path))
    except GitError:
        _drop_worktree_entry(repo, path)
    try:
        git(repo, "branch", "-D", branch, pinned=_no_hooks(path))
    except GitError:
        pass


def _drop_worktree_entry(repo: Path, path: Path) -> None:
    """The entry of the worktree at *path* in the repo's worktrees folder, and the folder itself. Compared
    resolved: git writes the gitdir resolved (links, a subst drive), the data folder may sit behind one."""
    def same(a: str | Path) -> str:
        return os.path.normcase(os.path.realpath(a))
    with contextlib.suppress(GitError, OSError):
        common = Path(git(repo, "rev-parse", "--git-common-dir").strip())
        for entry in (common if common.is_absolute() else Path(repo) / common).joinpath("worktrees").iterdir():
            with contextlib.suppress(OSError):
                # relative where git writes it so (worktree.useRelativePaths): to the entry's own folder
                gitdir = entry / (entry / "gitdir").read_text(encoding="utf-8").strip()
                if same(gitdir.parent) == same(path):
                    shutil.rmtree(entry)
    shutil.rmtree(path, ignore_errors=True)


def secret_values(path: Path) -> set[str]:
    """What an excluded file keeps secret: every value of a .env file, the
    string values of secret-named keys in a YAML file. Short ones would hide
    half the repository and are no key."""
    found: set[str] = set()
    if path.name.endswith(".env"):
        # read as the loader reads it (a BOM, UTF-16, a line in another encoding), every line: a key rotated by
        # a second line of the same name is the live one wherever the last line wins
        try:
            # the loader strips `"` and then `'`; `KEY='"v"'` keeps the inner quotes there -- the key is v either way
            found = {form for _, value in _secrets_file_entries(path) for form in (value, value.strip("'\""))}
        except OSError:
            return set()
        return {v for v in found if len(v) >= MIN_SECRET_CHARS and "\n" not in v and "${" not in v}
    try:
        text = path.read_text(encoding="utf-8")
    except (OSError, ValueError):
        return set()
    if path.suffix in (".yaml", ".yml"):
        try:
            _secret_leaves(yaml_io.safe_load(text), found)
        except yaml.YAMLError:
            return set()
    return {v for v in found if len(v) >= MIN_SECRET_CHARS and "\n" not in v and "${" not in v}


def _secret_leaves(node: Any, found: set[str]) -> None:
    if isinstance(node, dict):
        for key, value in node.items():
            if isinstance(value, str) and _SECRET_KEY.search(str(key)):
                found.add(value)
            _secret_leaves(value, found)
    elif isinstance(node, list):
        for value in node:
            _secret_leaves(value, found)


def _no_hooks(path: Path) -> list[str]:
    """No hook and no fsmonitor of the repository a worktree is made from or taken back to: they would run
    programs in this process, with its keys (a post-checkout hook ran at `worktree add`, measured). A workdir
    from a pattern is any repository someone put into its folder. Filters a repository's config names still
    run (git's smudge on checkout); nothing here can stop those."""
    return ["-c", f"core.hooksPath={path.parent / '.coding_cli-no-hooks'}", "-c", "core.fsmonitor=false"]


def _pinned(path: Path, git_dir: str) -> list[str]:
    """ScarabHive's own git in a worktree a run wrote to: the git directory
    named at its creation, not the .git file the run could rewrite, and no hook
    or fsmonitor -- they would run programs in this process, with its keys."""
    return ["--git-dir", git_dir, "--work-tree", str(path),
            "-c", f"core.hooksPath={Path(git_dir) / 'coding_cli-no-hooks'}", "-c", "core.fsmonitor=false"]


def commit_all(path: Path, git_dir: str, message: str) -> Optional[str]:
    """Everything the run left, as one commit on its branch; None when it left nothing."""
    pinned = _pinned(path, git_dir)
    git(path, "add", "-A", pinned=pinned)
    if not git(path, "diff", "--cached", "--name-only", pinned=pinned).strip():
        return None
    git(path, "commit", "-q", "-m", message, pinned=pinned)
    return git(path, "rev-parse", "HEAD", pinned=pinned).strip()


def changes(path: Path, git_dir: str, base: str, limit: int = 100) -> list[str]:
    """The branch against its base, one "M<TAB>src/x.py" per file, plus what is not committed."""
    pinned = _pinned(path, git_dir)
    lines = [ln for ln in git(path, "diff", "--name-status", base, "HEAD", pinned=pinned).splitlines() if ln]
    lines += [f"uncommitted {ln}" for ln in git(path, "status", "--porcelain", pinned=pinned).splitlines() if ln]
    return lines[:limit] + ([f"... {len(lines) - limit} more"] if len(lines) > limit else [])
